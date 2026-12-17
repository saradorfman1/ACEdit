"""Anchor-conditioning ablation of the generator's Self-Forcing rollout
(`editing_dmd.self_forcing_rollout`).

EDITING_DMD_DESIGN.md section 5 conditions the generator on exactly one
reference per edit:

    I_e = G(reference=I_{e-1}, text=c_e)

This ablation studies conditioning the generator on TWO references instead:
the immediately previous edit's output (same as before) AND a fixed "anchor"
-- the original image `I_0` -- on every edit, including edit 1 (where the
two references happen to be the same image, encoded independently at two
distinct RoPE positions -- see `_dual_reference_tokens`):

    I_e = G(reference=[I_{e-1}, I_0], text=c_e)

Everything else is unchanged from the main rollout: one shared `exit_step_idx`
across edits, the same gradient-control boundary (grad enabled at exactly the
selected step, detached continuation for non-final edits), and the same
`entry_type`-dependent resolved-history bookkeeping for `h_e` (used only by
the score models -- `editing_dmd.dmd_loss`/`editing_dmd.fake_score_loss`,
reused UNCHANGED by `ablations.anchor_conditioning.losses`). The real/fake
score models' own conditioning is completely untouched by this ablation: they
still see `(I_0, h_e)` with a single reference, exactly as
`editing_dmd.score_wrapper.run_score_step` already implements.

Reuses `editing_dmd.klein_editor`'s already-verified plumbing
(`EditState`, `_derive_klein_dimensions`, `_unpack_spatial`,
`klein_transformer_step`) rather than duplicating any FLUX-specific tensor
math. `klein_transformer_step` in particular needs NO changes to support two
reference images: it already just concatenates whatever `ref_tokens`/`ref_ids`
it is given onto the generation tokens, so a longer, dual-reference token
sequence flows through it exactly like today's single-reference one does.

The one piece of `editing_dmd.klein_editor` that DOES need a different
implementation is reference-token *construction* itself
(`_prepare_edit_inputs`'s single-reference branch) -- it exposes no
injection point for a second reference, so this module duplicates that one
function's setup body (`_prepare_edit_inputs_anchor`), and
`editing_dmd.self_forcing_rollout.run_self_forcing_edit`'s loop
(`run_self_forcing_edit_anchor`) to call it, plus the outer rollout loop
(`run_self_forcing_rollout_anchor`) to precompute and thread the anchor
reference through every edit. `editing_dmd.self_forcing_rollout`'s own
`EditRolloutEntry`/`SelfForcingRolloutResult` dataclasses are reused verbatim
(they only carry the rollout's outputs, not its reference scheme).

Also provides the INFERENCE-ONLY counterpart of the above -- `run_single_edit_anchor`/
`run_multi_edit_rollout_anchor`, the dual-reference analogs of
`editing_dmd.klein_editor.run_single_edit`/`run_multi_edit_rollout` (always
`no_grad`, no exit-step `t`/gradient control). This exists so that VALIDATION
(`ablations.anchor_conditioning.train_anchor`'s `--validation-manifest`
chains, and baseline validation) exercises the SAME dual-reference
conditioning the generator is actually trained with -- passing
`run_multi_edit_rollout` (single-reference) as `rollout_fn` to
`scripts/train_editing_dmd.py`'s `run_validation`/`run_baseline_validation`
would silently validate a different model behavior than what training
optimizes, which is exactly the train/inference mismatch
EDITING_DMD_DESIGN.md section 5 already warns against for the ORIGINAL
single-reference design (never feeding `I_e_t` forward) -- the same
principle applies here to the reference *scheme* itself, not just which
tensor is used.
"""

from __future__ import annotations

import random

import numpy as np
import PIL.Image
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

from editing_dmd.dataset import NO_OP_INSTRUCTION, VALID_ENTRY_TYPES
from editing_dmd.klein_editor import (
    EditResult,
    EditState,
    _decode_state_to_pil,
    _derive_klein_dimensions,
    _unpack_spatial,
    klein_transformer_step,
)
from editing_dmd.self_forcing_rollout import EditRolloutEntry, SelfForcingRolloutResult


def _encode_anchor_reference(
    pipe, initial_image: PIL.Image.Image, *, generator: torch.Generator | None = None,
):
    """VAE-encode `I_0` exactly once into `(anchor_tokens, anchor_spatial_shape,
    height, width)`, reused UNCHANGED as the anchor half of every edit's dual
    reference in a rollout -- `I_0` never changes across edits, so re-encoding
    it per edit would be wasted work, not a behavior difference.

    `height`/`width` are also returned since they are derived from `I_0` here
    exactly as `editing_dmd.klein_editor._prepare_edit_inputs` derives them
    for edit 1 -- reusing them lets every edit (including edit 1) skip a
    redundant `_derive_klein_dimensions` call for the same image.
    """
    device = pipe._execution_device
    image_height, image_width, processed = _derive_klein_dimensions(pipe, initial_image)
    anchor_tokens, _ = pipe.prepare_image_latents(
        images=[processed], batch_size=1, generator=generator, device=device, dtype=pipe.vae.dtype,
    )
    num_channels_latents = pipe.transformer.config.in_channels // 4
    latent_height = image_height // (pipe.vae_scale_factor * 2)
    latent_width = image_width // (pipe.vae_scale_factor * 2)
    anchor_spatial_shape = (num_channels_latents * 4, latent_height, latent_width)
    return anchor_tokens, anchor_spatial_shape, image_height, image_width


def _dual_reference_tokens(
    pipe,
    recent_tokens: torch.Tensor,
    recent_spatial_shape: tuple[int, int, int],
    anchor_tokens: torch.Tensor,
    anchor_spatial_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine the "recent edit" and "anchor" (`I_0`) references into one
    `(ref_tokens, ref_ids)` pair, the same way
    `Flux2KleinPipeline.prepare_image_latents` combines a multi-image list:
    token sequences concatenated in order, position ids computed JOINTLY via
    `pipe._prepare_image_ids` so the two references get distinct RoPE
    time-coordinates (recent: T=10, anchor: T=20 -- `_prepare_image_ids`'s
    `scale + scale * i` convention for the i-th list entry). Never reuses a
    solo-image `ref_ids` computation for either half (that would give both
    references the same T=10 coordinate, losing the "recent vs. anchor"
    distinction the model needs to tell them apart).

    `recent_tokens`/`anchor_tokens` are already packed `(1, N, C)` tensors
    (`editing_dmd.klein_editor.EditState.latents`, or
    `prepare_image_latents`'s own return value) -- unpacked here only to
    recover the `(1, C, H, W)` spatial form `_prepare_image_ids` needs, via
    the same lossless `_unpack_spatial` inverse `reference_from_edit_state`
    already uses.
    """
    recent_spatial = _unpack_spatial(recent_tokens, recent_spatial_shape)
    anchor_spatial = _unpack_spatial(anchor_tokens, anchor_spatial_shape)
    ref_ids = pipe._prepare_image_ids([recent_spatial, anchor_spatial]).to(recent_tokens.device)
    ref_tokens = torch.cat([recent_tokens, anchor_tokens], dim=1)
    return ref_tokens, ref_ids


class _AnchorEditSetup:
    """Everything one edit's denoising loop needs, computed once up front --
    the dual-reference counterpart of `editing_dmd.klein_editor._EditSetup`.
    """

    __slots__ = (
        "prompt_embeds", "text_ids", "ref_tokens", "ref_ids", "latents", "latent_ids",
        "spatial_shape", "timesteps", "joint_attention_kwargs",
    )

    def __init__(
        self, prompt_embeds, text_ids, ref_tokens, ref_ids, latents, latent_ids,
        spatial_shape, timesteps, joint_attention_kwargs,
    ):
        self.prompt_embeds = prompt_embeds
        self.text_ids = text_ids
        self.ref_tokens = ref_tokens
        self.ref_ids = ref_ids
        self.latents = latents
        self.latent_ids = latent_ids
        self.spatial_shape = spatial_shape
        self.timesteps = timesteps
        self.joint_attention_kwargs = joint_attention_kwargs


@torch.no_grad()
def _prepare_edit_inputs_anchor(
    pipe,
    instruction: str,
    *,
    anchor_tokens: torch.Tensor,
    anchor_spatial_shape: tuple[int, int, int],
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    height: int | None = None,
    width: int | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
) -> _AnchorEditSetup:
    """`editing_dmd.klein_editor._prepare_edit_inputs`'s setup, with the
    reference-token construction replaced by the dual (recent, anchor)
    scheme this ablation studies (module docstring). Prompt encoding, fresh
    generation noise, and the native 4-step timestep/sigma schedule are all
    reproduced unchanged -- `_prepare_edit_inputs` exposes no injection point
    for the reference construction alone, so this duplicates its full setup
    body rather than the couple of lines that actually differ.

    Exactly one of `reference_image` (edit 1, a real image) or
    `reference_state` (edit e>1, a prior edit's raw output) supplies the
    "recent" half of the dual reference; `anchor_tokens`/`anchor_spatial_shape`
    (always `I_0`, precomputed once by `_encode_anchor_reference`) supply the
    other half on every edit, including edit 1.
    """
    if (reference_image is None) == (reference_state is None):
        raise ValueError("pass exactly one of reference_image / reference_state")

    device = pipe._execution_device
    prompt_embeds, text_ids = pipe.encode_prompt(prompt=instruction, device=device)

    num_channels_latents = pipe.transformer.config.in_channels // 4

    if reference_state is not None:
        if height is None or width is None:
            raise ValueError("height/width must be carried forward when using reference_state")
        recent_tokens, recent_spatial_shape = reference_state.latents, reference_state.spatial_shape
    else:
        image_height, image_width, processed = _derive_klein_dimensions(pipe, reference_image)
        height, width = image_height, image_width
        recent_tokens, _ = pipe.prepare_image_latents(
            images=[processed], batch_size=1, generator=generator, device=device, dtype=pipe.vae.dtype,
        )
        recent_spatial_shape = (
            num_channels_latents * 4,
            image_height // (pipe.vae_scale_factor * 2),
            image_width // (pipe.vae_scale_factor * 2),
        )

    ref_tokens, ref_ids = _dual_reference_tokens(
        pipe, recent_tokens, recent_spatial_shape, anchor_tokens, anchor_spatial_shape,
    )

    latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=generator,
    )
    latent_height = int(height) // (pipe.vae_scale_factor * 2)
    latent_width = int(width) // (pipe.vae_scale_factor * 2)
    spatial_shape = (num_channels_latents * 4, latent_height, latent_width)

    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    image_seq_len = latents.shape[1]
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)
    pipe.scheduler.set_begin_index(0)

    joint_attention_kwargs = getattr(pipe, "_attention_kwargs", None)

    return _AnchorEditSetup(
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


def run_self_forcing_edit_anchor(
    pipe,
    instruction: str,
    *,
    anchor_tokens: torch.Tensor,
    anchor_spatial_shape: tuple[int, int, int],
    exit_step_idx: int,
    is_final_edit: bool,
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    height: int | None = None,
    width: int | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    e: int = 1,
    history: list[str] | None = None,
) -> EditRolloutEntry:
    """`editing_dmd.self_forcing_rollout.run_self_forcing_edit`, with the
    dual (recent, anchor) reference construction from this module instead of
    `editing_dmd.klein_editor._prepare_edit_inputs`'s single reference.
    Gradient-control structure (no_grad before/after the selected step,
    `enable_grad` exactly at it, detach-and-continue for non-final edits) is
    reproduced identically -- see that function's docstring for the full
    rationale, unchanged here.
    """
    if not (0 <= exit_step_idx < num_inference_steps):
        raise ValueError(
            f"exit_step_idx={exit_step_idx} out of range for a {num_inference_steps}-step schedule"
        )

    setup = _prepare_edit_inputs_anchor(
        pipe,
        instruction,
        anchor_tokens=anchor_tokens,
        anchor_spatial_shape=anchor_spatial_shape,
        reference_image=reference_image,
        reference_state=reference_state,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )

    latents = setup.latents
    I_e_t = None
    t_exit = None
    sigma_exit = None

    for i, t in enumerate(setup.timesteps):
        is_exit = i == exit_step_idx
        grad_ctx = torch.enable_grad() if is_exit else torch.no_grad()
        with grad_ctx:
            noise_pred = klein_transformer_step(
                pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
                setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
            )
            if is_exit:
                sigma_t = pipe.scheduler.sigmas[i].to(latents.dtype)
                I_e_t = latents - sigma_t * noise_pred
                t_exit = t
                sigma_exit = sigma_t
                if is_final_edit:
                    break
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        if is_exit:
            latents = latents.detach()
            break

    if is_final_edit:
        I_e_state = None
    else:
        with torch.no_grad():
            for i in range(exit_step_idx + 1, len(setup.timesteps)):
                t = setup.timesteps[i]
                noise_pred = klein_transformer_step(
                    pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
                    setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
                )
                latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            I_e_state = EditState(latents=latents.detach(), spatial_shape=setup.spatial_shape)

    return EditRolloutEntry(
        e=e,
        instruction=instruction,
        history=list(history) if history is not None else [instruction],
        exit_step_idx=exit_step_idx,
        t=t_exit,
        sigma_t=sigma_exit,
        I_e_t=I_e_t,
        I_e=I_e_state,
        spatial_shape=setup.spatial_shape,
    )


def run_self_forcing_rollout_anchor(
    pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    exit_step_idx: int | None = None,
    entry_type: str | None = None,
) -> SelfForcingRolloutResult:
    """`editing_dmd.self_forcing_rollout.run_self_forcing_rollout`, with
    every edit's generator conditioned on TWO references -- the immediately
    previous edit's output (or `I_0` itself for edit 1) AND `I_0` as a fixed
    anchor (module docstring) -- instead of one. `h_e` bookkeeping
    (`entry_type`-dependent resolved-history exception, EDITING_DMD_DESIGN.md
    section 7) is reproduced verbatim from the original rollout: it is
    consumed only by the score models later (unaffected by this ablation),
    never by the generator itself, which -- exactly as in the original --
    only ever sees its own current instruction `c_e` as text conditioning.

    `I_0` is VAE-encoded exactly once, up front, via
    `_encode_anchor_reference`, and that same `(anchor_tokens,
    anchor_spatial_shape)` pair is passed unchanged into every edit.

    `len(instructions) <= 20` per EDITING_DMD_DESIGN.md section 2, same as
    the original rollout.
    """
    if entry_type is not None and entry_type not in VALID_ENTRY_TYPES:
        raise ValueError(f"entry_type must be one of {sorted(VALID_ENTRY_TYPES)} or None, got {entry_type!r}")
    if not (1 <= len(instructions) <= 20):
        raise ValueError("expected 1-20 instructions per EDITING_DMD_DESIGN.md section 2")

    if exit_step_idx is None:
        exit_step_idx = random.randint(0, num_inference_steps - 1)
    elif not (0 <= exit_step_idx < num_inference_steps):
        raise ValueError(
            f"exit_step_idx={exit_step_idx} out of range for a {num_inference_steps}-step schedule"
        )

    anchor_tokens, anchor_spatial_shape, height, width = _encode_anchor_reference(
        pipe, initial_image, generator=generator,
    )

    entries: list[EditRolloutEntry] = []
    reference_image = initial_image
    reference_state: EditState | None = None
    history: list[str] = []

    for e, instruction in enumerate(instructions, start=1):
        is_final_edit = e == len(instructions)
        if entry_type == "no-op":
            history = [instruction]
        elif entry_type == "cycle":
            history = [instruction] if e % 2 == 1 else [NO_OP_INSTRUCTION]
        else:
            history = history + [instruction]

        entry = run_self_forcing_edit_anchor(
            pipe,
            instruction,
            anchor_tokens=anchor_tokens,
            anchor_spatial_shape=anchor_spatial_shape,
            exit_step_idx=exit_step_idx,
            is_final_edit=is_final_edit,
            reference_image=reference_image if reference_state is None else None,
            reference_state=reference_state,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            generator=generator,
            e=e,
            history=history,
        )
        entries.append(entry)

        # Section 5: never use I_e_t as the next edit's "recent" reference --
        # only the detached, fully-denoised I_e. The anchor half never
        # changes, regardless.
        reference_state = entry.I_e
        reference_image = None

    return SelfForcingRolloutResult(exit_step_idx=exit_step_idx, entries=entries)


@torch.no_grad()
def run_single_edit_anchor(
    pipe,
    instruction: str,
    *,
    anchor_tokens: torch.Tensor,
    anchor_spatial_shape: tuple[int, int, int],
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    height: int | None = None,
    width: int | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    decode_for_inspection: bool = False,
) -> EditResult:
    """`editing_dmd.klein_editor.run_single_edit`'s dual-reference
    counterpart -- the full native `num_inference_steps`-step trajectory,
    entirely under `no_grad`, no exit-step/gradient control, conditioned on
    `(recent, anchor)` exactly like `run_self_forcing_edit_anchor`'s
    generator forward passes are during training (module docstring). Decoding
    (`_decode_state_to_pil`, reused unmodified from `editing_dmd.klein_editor`
    -- it only depends on the state's packed latents, not how they were
    produced) happens only if `decode_for_inspection=True`, never feeding
    back into propagation.
    """
    setup = _prepare_edit_inputs_anchor(
        pipe,
        instruction,
        anchor_tokens=anchor_tokens,
        anchor_spatial_shape=anchor_spatial_shape,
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


@torch.no_grad()
def run_multi_edit_rollout_anchor(
    pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    decode_all: bool = False,
    vae_roundtrip: bool = False,
) -> list[EditResult]:
    """`editing_dmd.klein_editor.run_multi_edit_rollout`'s dual-reference
    counterpart, matching its exact call signature and return type so it can
    be passed as `rollout_fn=run_multi_edit_rollout_anchor` to
    `scripts/train_editing_dmd.py`'s `run_validation`/`run_baseline_validation`/
    `make_validation_callback` -- see `ablations.anchor_conditioning.
    train_anchor` for the entrypoint that does this. This is what makes
    validation exercise the SAME dual-reference conditioning training uses
    (module docstring).

    `I_0` is VAE-encoded exactly once (`_encode_anchor_reference`), reused as
    the anchor half of every edit's dual reference. The "recent" half follows
    `run_multi_edit_rollout`'s own `vae_roundtrip` semantics exactly: by
    default (`vae_roundtrip=False`), edit e>1's recent reference is edit
    (e-1)'s raw `EditState` (no VAE roundtrip, EDITING_DMD_DESIGN.md
    section 6 -- matching training exactly); `vae_roundtrip=True` is an
    explicit ablation where the recent reference is instead edit (e-1)'s
    DECODED image, run back through the real-image reference path -- for
    comparison only, exactly as in the original. The anchor half is
    unaffected by `vae_roundtrip` either way: it is always `I_0`, encoded
    directly, never round-tripped (there is nothing to round-trip -- `I_0` is
    already a real image).

    Only `len(instructions) >= 1` is enforced (inference-only, no
    `E<=20` bound -- see `run_multi_edit_rollout`'s own docstring for why).
    """
    if len(instructions) < 1:
        raise ValueError("expected at least 1 instruction")

    anchor_tokens, anchor_spatial_shape, height, width = _encode_anchor_reference(
        pipe, initial_image, generator=generator,
    )

    results: list[EditResult] = []
    reference_image = initial_image
    reference_state: EditState | None = None

    for i, instruction in enumerate(instructions):
        is_last = i == len(instructions) - 1
        use_reference_image = vae_roundtrip or reference_state is None
        result = run_single_edit_anchor(
            pipe,
            instruction,
            anchor_tokens=anchor_tokens,
            anchor_spatial_shape=anchor_spatial_shape,
            reference_image=reference_image if use_reference_image else None,
            reference_state=None if use_reference_image else reference_state,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            generator=generator,
            decode_for_inspection=decode_all or is_last or vae_roundtrip,
        )
        results.append(result)

        if vae_roundtrip:
            reference_image = result.image
            reference_state = None
        else:
            reference_state = result.state
            reference_image = None

    return results
