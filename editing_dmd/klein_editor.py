"""Native FLUX.2 Klein 4-step multi-edit inference core.

Implements EDITING_DMD_DESIGN.md sections 5 and 6 -- the multi-edit rollout and
no-VAE-roundtrip reference propagation -- for INFERENCE ONLY (fully
`no_grad`, no exit-step `t`/`exit_step_idx` selection, no gradient control, no
score-model wrappers). The Self-Forcing gradient-control rollout (section 5's
exit-step mechanics) is a separate module, `editing_dmd.self_forcing_rollout`,
which reuses `_prepare_edit_inputs` and `klein_transformer_step` from here
rather than duplicating them; DMD/fake_score/real_score/LoRA/training loops
remain out of scope for both modules (see EDITING_DMD_DESIGN.md section 12).

This module does not reimplement FLUX-specific tensor math. It drives a real
`Flux2KleinPipeline` instance and reuses its own helper methods (prompt
encoding, latent packing, position-ID construction, VAE reference encoding),
adding only the orchestration needed to:

  1. run one edit's native step trajectory and expose the *raw* final packed
     latent (the stock pipeline's `__call__` always routes its return value
     through an un-normalize/unpatchify/VAE-decode sequence meant for
     user-facing output; we need the intermediate latent instead), and
  2. feed that raw latent directly into the next edit's reference-conditioning
     path, without a VAE decode/encode roundtrip.

Grounded against (read directly, not assumed):
  diffusers/pipelines/flux2/pipeline_flux2_klein.py       (Flux2KleinPipeline)
  diffusers/models/transformers/transformer_flux2.py      (Flux2Transformer2DModel)
  diffusers/schedulers/scheduling_flow_match_euler_discrete.py

CHECKPOINT-CLASS CORRECTION: this module previously targeted
`Flux2KleinKVPipeline` (its KV-cache-optimized reference-conditioning API:
first-step `kv_cache_mode="extract"`, later steps `kv_cache_mode="cached"`,
a `num_ref_tokens` argument). That was wrong for this experiment: reading
`model_index.json` for both `black-forest-labs/FLUX.2-klein-4B` (generator)
and `black-forest-labs/FLUX.2-klein-base-4B` (real/fake score) shows both
declare `_class_name: "Flux2KleinPipeline"` -- the plain, non-KV pipeline.
`Flux2KleinKVPipeline` is a real, separate class in diffusers==0.38.0, but
it is not what these checkpoints are. This module now targets
`Flux2KleinPipeline` instead: every step recomputes a full forward pass over
`[latents, ref_tokens]` concatenated fresh (no cross-step cache), and the
transformer's `kv_cache`/`kv_cache_mode` arguments (which exist on the shared
`Flux2Transformer2DModel.forward` signature but are unused unless a caller
opts into the KV path) are simply never passed.

The two checkpoints' declared `is_distilled` values also line up with
EDITING_DMD_DESIGN.md section 3's generator/score split:
`FLUX.2-klein-4B` (generator) declares `is_distilled: true`;
`FLUX.2-klein-base-4B` (real/fake score) does not set it, so it defaults to
`Flux2KleinPipeline.__init__`'s `is_distilled=False`. Since
`do_classifier_free_guidance = guidance_scale > 1 and not is_distilled`, the
generator checkpoint this module drives always has that False, so the stock
pipeline's negative-prompt/CFG branch never executes for it -- this module
only ever implements the single unconditional transformer call per step,
matching that specific checkpoint's actual code path, not the general case.

Written against the diffusers==0.38.0 source; scripts/verify/ checks it against real weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import PIL.Image
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import (
    compute_empirical_mu,
    retrieve_timesteps,
)

from editing_dmd import fibo_editor


@dataclass
class EditState:
    """Everything needed to use one edit's output as the next edit's reference,
    without ever leaving the model's internal latent space.

    latents: packed (1, N, C) tensor, in the same patchified / batch-norm
        normalized space `Flux2KleinPipeline._encode_vae_image` produces for
        a real reference image. This is the pipeline's denoising-loop
        `latents` tensor, taken immediately after the loop's last
        `scheduler.step()` call -- before the pipeline's own un-normalize /
        unpatchify / vae.decode sequence, which is not applied here.
    spatial_shape: (C, H, W) of the corresponding *unpacked* latent. Tracked
        explicitly (rather than recovered generically) because we know it
        exactly -- we chose it ourselves via `prepare_latents` -- and
        `_pack_latents` is a plain reshape/permute with no information loss,
        so recovering it needs no scatter/ids machinery.
    """

    latents: torch.Tensor
    spatial_shape: tuple[int, int, int]


@dataclass
class EditResult:
    state: EditState
    image: PIL.Image.Image | None  # only populated if decode_for_inspection=True


@dataclass
class _EditSetup:
    """Everything one edit's denoising loop needs, computed once up front.

    Carries no gradient-relevant state of its own (prompt embeddings,
    reference tokens, fresh noise, and the timestep/sigma schedule are all
    plain forward-computed values) -- shared verbatim between
    `run_single_edit` (always no_grad) and
    `editing_dmd.self_forcing_rollout.run_self_forcing_edit` (no_grad except
    at one selected step), so this setup logic exists exactly once.
    """

    prompt_embeds: torch.Tensor
    text_ids: torch.Tensor
    ref_tokens: torch.Tensor
    ref_ids: torch.Tensor
    latents: torch.Tensor
    latent_ids: torch.Tensor
    spatial_shape: tuple[int, int, int]
    timesteps: torch.Tensor
    joint_attention_kwargs: dict | None


def _unpack_spatial(packed: torch.Tensor, spatial_shape: tuple[int, int, int]) -> torch.Tensor:
    """Exact inverse of `Flux2KleinPipeline._pack_latents`.

    `_pack_latents` does `(B,C,H,W).reshape(B,C,H*W).permute(0,2,1)`. Its
    inverse is `.permute(0,2,1).reshape(B,C,H,W)` -- valid precisely because we
    already know (H,W) from having produced `packed` ourselves; no ids-based
    scatter (`_unpack_latents_with_ids`) is required. (`_pack_latents` is
    identical between `Flux2KleinPipeline` and `Flux2KleinKVPipeline` --
    both are literal copies of `Flux2Pipeline._pack_latents` -- so this
    inverse is unaffected by which pipeline class drives the loop.)
    """
    b = packed.shape[0]
    c, h, w = spatial_shape
    return packed.permute(0, 2, 1).reshape(b, c, h, w)


def reference_from_edit_state(pipe, state: EditState) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (ref_tokens, ref_ids) for the *next* edit directly from a prior
    edit's output state -- no vae.encode / vae.decode call.

    ref_tokens: identical values to `state.latents`. No transform needed: the
        denoising loop's `latents` and `_encode_vae_image`'s output already
        live in the same packed / patchified / batch-norm-normalized space
        (verified by reading both code paths).

    ref_ids: NOT reusable from the generation-time `latent_ids`, even though
        the values need no transform. `_prepare_latent_ids` assigns the
        generation-target tokens a fixed time-coordinate T=0, while
        `_prepare_image_ids` assigns the i-th *reference* image T = 10 + 10*i
        -- a deliberate RoPE-level distinction between "the image currently
        being generated" and "reference context". So `ref_ids` must always be
        (re)computed via `_prepare_image_ids`, which needs the spatial
        (1,C,H,W) form to read off (H,W) -- hence the cheap unpack above.

    `_prepare_latent_ids` / `_prepare_image_ids` are identical between
    `Flux2KleinPipeline` and `Flux2KleinKVPipeline` (both literal copies of
    `Flux2Pipeline`'s versions), so this reasoning and this function's body
    are unaffected by the KV -> non-KV pipeline retargeting.
    """
    spatial = _unpack_spatial(state.latents, state.spatial_shape)
    ref_ids = pipe._prepare_image_ids([spatial])
    return state.latents, ref_ids.to(state.latents.device)


def pixel_size_from_spatial(pipe, spatial_shape: tuple[int, int, int]) -> tuple[int, int]:
    """(height, width) in pixels of an edit whose latent has `spatial_shape`.
    Klein's spatial shape is post-2x2-packing; Fibo's is the raw VAE latent."""
    if fibo_editor.is_fibo_pipe(pipe):
        return fibo_editor.pixel_size(pipe, spatial_shape)
    _, h, w = spatial_shape
    return h * pipe.vae_scale_factor * 2, w * pipe.vae_scale_factor * 2


def _derive_klein_dimensions(pipe, image: PIL.Image.Image) -> tuple[int, int, PIL.Image.Image]:
    """Reproduce `Flux2KleinPipeline.__call__`'s image-size handling
    (as read from source, step "4. process images"), so a standalone
    reference image is resized/cropped the same way the stock pipeline
    would.
    """
    pipe.image_processor.check_image_input(image)

    image_width, image_height = image.size
    if image_width * image_height > 1024 * 1024:
        image = pipe.image_processor._resize_to_target_area(image, 1024 * 1024)
        image_width, image_height = image.size

    multiple_of = pipe.vae_scale_factor * 2
    image_width = (image_width // multiple_of) * multiple_of
    image_height = (image_height // multiple_of) * multiple_of
    image = pipe.image_processor.preprocess(
        image, height=image_height, width=image_width, resize_mode="crop"
    )
    return image_height, image_width, image


@torch.no_grad()
def _prepare_edit_inputs(
    pipe,
    instruction: str,
    *,
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    height: int | None = None,
    width: int | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
) -> _EditSetup:
    """Shared no-grad setup for one edit: prompt encoding, reference-token
    construction (a real image via `prepare_image_latents`, or the
    no-VAE-roundtrip path via `reference_from_edit_state`), fresh generation
    noise, and the native 4-step timestep/sigma schedule -- structurally
    mirroring `Flux2KleinPipeline.__call__`'s own setup (as read from
    source), steps "3" through "6".

    Exactly one of `reference_image` (edit 1, a real image) or
    `reference_state` (edit e>1, a prior edit's raw output) must be given. In
    the latter case `height`/`width` must be supplied (carried forward from
    edit 1) since there is no PIL image to derive them from.

    Decorated `@torch.no_grad()` directly (not just relying on callers) since
    none of this setup is ever meant to carry a gradient, regardless of the
    autograd context a caller happens to be in.
    """
    if fibo_editor.is_fibo_pipe(pipe):
        return fibo_editor.prepare_edit_inputs(
            pipe, instruction, reference_image=reference_image, reference_state=reference_state,
            height=height, width=width, num_inference_steps=num_inference_steps, generator=generator,
        )
    if (reference_image is None) == (reference_state is None):
        raise ValueError("pass exactly one of reference_image / reference_state")

    device = pipe._execution_device

    prompt_embeds, text_ids = pipe.encode_prompt(prompt=instruction, device=device)

    if reference_state is not None:
        if height is None or width is None:
            raise ValueError("height/width must be carried forward when using reference_state")
        ref_tokens, ref_ids = reference_from_edit_state(pipe, reference_state)
    else:
        image_height, image_width, processed = _derive_klein_dimensions(pipe, reference_image)
        height, width = image_height, image_width
        ref_tokens, ref_ids = pipe.prepare_image_latents(
            images=[processed],
            batch_size=1,
            generator=generator,
            device=device,
            dtype=pipe.vae.dtype,
        )

    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=generator,
    )
    # `prepare_latents` packs internally; recover the pre-pack spatial shape
    # the same way it derived it (`height = 2*(height // (vsf*2))`, then
    # `shape[..., height//2, width//2]`, which simplifies to `height //
    # (vsf*2)`), so we can unpack losslessly later.
    latent_height = int(height) // (pipe.vae_scale_factor * 2)
    latent_width = int(width) // (pipe.vae_scale_factor * 2)
    spatial_shape = (num_channels_latents * 4, latent_height, latent_width)

    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    image_seq_len = latents.shape[1]
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
    timesteps, _ = retrieve_timesteps(
        pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu,
    )
    pipe.scheduler.set_begin_index(0)

    # `pipe.attention_kwargs` reads `pipe._attention_kwargs`, which the stock
    # `__call__` only ever assigns to itself (never in `__init__`); since we
    # never invoke the stock `__call__`, that attribute may not exist yet on a
    # freshly loaded pipeline. `getattr(..., None)` reproduces the same value
    # (`None`) the stock pipeline uses whenever a caller passes no
    # `attention_kwargs`, without depending on `__call__` having run first.
    joint_attention_kwargs = getattr(pipe, "_attention_kwargs", None)

    return _EditSetup(
        prompt_embeds=prompt_embeds,
        text_ids=text_ids,
        ref_tokens=ref_tokens,
        ref_ids=ref_ids,
        latents=latents,
        latent_ids=latent_ids,
        spatial_shape=spatial_shape,
        timesteps=timesteps,
        joint_attention_kwargs=joint_attention_kwargs,
    )


def klein_transformer_step(
    pipe,
    latents: torch.Tensor,
    t: torch.Tensor,
    ref_tokens: torch.Tensor,
    ref_ids: torch.Tensor,
    latent_ids: torch.Tensor,
    prompt_embeds: torch.Tensor,
    text_ids: torch.Tensor,
    joint_attention_kwargs: dict | None,
) -> torch.Tensor:
    """One `Flux2Transformer2DModel` forward pass for one Klein denoising
    step, exactly mirroring `Flux2KleinPipeline.__call__`'s per-step body (as
    read from source): concatenate `[generation tokens, reference tokens]`
    fresh, run the transformer, and slice its output back down to the
    generated-token positions.

    Deliberately touches no autograd context (no `torch.no_grad()` /
    `torch.enable_grad()` here) and does not advance the scheduler --
    whichever grad mode is active when this is called is what the forward
    pass runs under, and the caller decides when to call
    `pipe.scheduler.step(...)`. That's what lets `run_single_edit` (always
    no_grad) and `editing_dmd.self_forcing_rollout.run_self_forcing_edit`
    (no_grad except at one selected step) share this single implementation
    instead of duplicating it.
    """
    if fibo_editor.is_fibo_pipe(pipe):
        # Fibo: ref_tokens = context latents, text_ids = prompt mask (see fibo_editor).
        return fibo_editor.fibo_transformer_step(pipe, latents, t, ref_tokens, prompt_embeds, text_ids)
    timestep = t.expand(latents.shape[0]).to(latents.dtype)

    # Generation tokens first, reference tokens second -- matches the stock
    # pipeline's `torch.cat([latents, image_latents], dim=1)`, and fixes the
    # output slice below to `noise_pred[:, :latents.size(1)]`.
    latent_model_input = torch.cat([latents, ref_tokens], dim=1).to(pipe.transformer.dtype)
    latent_image_ids = torch.cat([latent_ids, ref_ids], dim=1)

    with pipe.transformer.cache_context("cond"):
        noise_pred = pipe.transformer(
            hidden_states=latent_model_input,
            timestep=timestep / 1000,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            joint_attention_kwargs=joint_attention_kwargs,
            return_dict=False,
        )[0]

    # The transformer's output covers the full concatenated sequence
    # (generation + reference tokens, in that order); only the leading
    # `latents.size(1)` positions correspond to the tokens actually being
    # generated -- matches the stock pipeline's
    # `noise_pred[:, : latents.size(1) :]`.
    return noise_pred[:, : latents.size(1)]


@torch.no_grad()
def run_single_edit(
    pipe,
    instruction: str,
    *,
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    height: int | None = None,
    width: int | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    decode_for_inspection: bool = False,
) -> EditResult:
    """Run Klein's native `num_inference_steps`-step trajectory for one edit.

    Exactly one of `reference_image` (edit 1, a real image) or
    `reference_state` (edit e>1, a prior edit's raw output) must be given. In
    the latter case `height`/`width` must be supplied (carried forward from
    edit 1) since there is no PIL image to derive them from.

    Structurally mirrors `Flux2KleinPipeline.__call__`'s denoising loop (as
    read from source), with two deliberate differences: (a) the reference can
    come from `EditState` instead of only a PIL image, and (b) the return
    value is always the raw packed final latent -- the pipeline's own
    un-normalize/unpatchify/vae.decode sequence is applied only if
    `decode_for_inspection=True`, purely for human inspection, and never
    feeds back into propagation.

    Unlike the stock `__call__`, this loop always has a reference (one of
    `reference_image`/`reference_state` is required), so it always takes the
    stock pipeline's `image_latents is not None` branch: on *every* step,
    `hidden_states` is `[latents, ref_tokens]` concatenated fresh (generation
    tokens first, reference tokens second). There is no cross-step KV cache
    here: the reference tokens are recomputed as part of the same full
    forward pass every step, exactly as `Flux2KleinPipeline.__call__` does
    (it has no KV-cache path at all).
    """
    setup = _prepare_edit_inputs(
        pipe,
        instruction,
        reference_image=reference_image,
        reference_state=reference_state,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )

    latents = setup.latents
    for t in setup.timesteps:
        noise_pred = klein_transformer_step(
            pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
            setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
        )
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    state = EditState(latents=latents, spatial_shape=setup.spatial_shape)

    image_out = None
    if decode_for_inspection:
        image_out = _decode_state_to_pil(pipe, state)

    return EditResult(state=state, image=image_out)


def _decode_state_to_pil(pipe, state: EditState) -> PIL.Image.Image:
    """Decode an EditState to a viewable image, for diagnostics only.

    This is the ONLY place a VAE decode happens in this module, and it is
    never used to build the next edit's reference -- only to let a human look
    at an intermediate result.
    """
    if fibo_editor.is_fibo_pipe(pipe):
        return fibo_editor.decode_latents_to_pil(pipe, state.latents)
    spatial = _unpack_spatial(state.latents, state.spatial_shape)

    latents_bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(spatial.device, spatial.dtype)
    latents_bn_std = torch.sqrt(
        pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps
    ).to(spatial.device, spatial.dtype)
    spatial = spatial * latents_bn_std + latents_bn_mean
    spatial = pipe._unpatchify_latents(spatial)

    image = pipe.vae.decode(spatial, return_dict=False)[0]
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


@torch.no_grad()
def run_multi_edit_rollout(
    pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    decode_all: bool = False,
    vae_roundtrip: bool = False,
) -> list[EditResult]:
    """Inference-only multi-edit rollout (EDITING_DMD_DESIGN.md section 1/5,
    without the training-time exit-step `t` / gradient logic from section 5,
    which belongs to a later implementation stage).

    Edit 1 is conditioned on `initial_image` (a real image, VAE-encoded once).
    By default (`vae_roundtrip=False`), edit e>1 is conditioned on edit
    (e-1)'s raw output state directly -- no VAE roundtrip between edits,
    matching section 6. Passing `vae_roundtrip=True` is an explicit ablation
    of that design choice (training uses it only under `--vae-roundtrip`,
    the same hand-off in `self_forcing_rollout`): edit e>1 is instead
    conditioned on edit (e-1)'s DECODED image, run back through the same
    real-image reference path edit 1 uses (`prepare_image_latents` via
    `reference_image=`), so every edit after the first pays a lossy VAE
    decode+encode. This forces `decode_for_inspection=True` on every edit
    (not just the last/`decode_all`-requested ones), since each edit's
    decoded image becomes the next edit's input, not only a diagnostic.

    Unlike the training-time rollout (`editing_dmd.self_forcing_rollout.
    run_self_forcing_rollout`, which keeps EDITING_DMD_DESIGN.md section 2's
    `E <= 20` bound -- it is coupled to the shared-`t`/DMD-loss training
    setup), this function has no such requirement: it is inference-only,
    never touches `t`/`tau`/gradients, and is used exclusively for
    qualitative validation snapshots, where a deliberately longer chain
    (e.g. to observe drift/degradation behavior beyond the training scope)
    is a legitimate use, not a misuse. Only `len(instructions) >= 1` is
    enforced.
    """
    if len(instructions) < 1:
        raise ValueError("expected at least 1 instruction")

    results: list[EditResult] = []
    height = width = None
    reference_image = initial_image
    reference_state: EditState | None = None

    for i, instruction in enumerate(instructions):
        is_last = i == len(instructions) - 1
        use_reference_image = vae_roundtrip or reference_state is None
        result = run_single_edit(
            pipe,
            instruction,
            reference_image=reference_image if use_reference_image else None,
            reference_state=None if use_reference_image else reference_state,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            generator=generator,
            decode_for_inspection=decode_all or is_last or vae_roundtrip,
        )
        results.append(result)

        if height is None:
            # derived inside run_single_edit for the first (real-image) edit;
            # recover it from the state we just built so later edits reuse it
            height, width = pixel_size_from_spatial(pipe, result.state.spatial_shape)

        if vae_roundtrip:
            reference_image = result.image
            reference_state = None
        else:
            reference_state = result.state
            reference_image = None

    return results
