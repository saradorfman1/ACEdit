"""Side-experiment addition: a CFG-enabled variant of
`editing_dmd.klein_editor`'s multi-edit rollout, for comparing the TEACHER
model (`black-forest-labs/FLUX.2-klein-base-4B`, non-distilled) against
itself with real classifier-free guidance -- matching diffusers' own
`Flux2KleinPipeline.__call__` default behavior exactly as read from
`site-packages/diffusers/pipelines/flux2/pipeline_flux2_klein.py`:
`do_classifier_free_guidance = guidance_scale > 1 and not is_distilled`,
default `guidance_scale=4.0`, a negative prompt of `""` encoded via
`encode_prompt`, and `noise_pred = neg_noise_pred + guidance_scale *
(noise_pred - neg_noise_pred)`.

`editing_dmd.klein_editor.klein_transformer_step` deliberately implements
only the single unconditional forward pass (see its own module docstring) --
a correct choice for the distilled generator, where CFG is ignored
regardless, but not "a proper run" of the non-distilled base/teacher model.

This is a NEW, separate module -- no existing code is modified. It reuses
`klein_editor`'s unmodified pieces (`_prepare_edit_inputs`,
`klein_transformer_step`, `EditState`, `EditResult`, `_decode_state_to_pil`)
rather than duplicating their tensor math: CFG is achieved simply by calling
the existing `klein_transformer_step` TWICE per denoising step (once with the
real prompt embeddings, once with the `""` negative prompt's embeddings) and
combining the two outputs per the formula above.

Side-experiment scope only: not integrated into training, not used by
`scripts/infer_baseline.py` / `scripts/infer_from_checkpoint.py`.
"""

from __future__ import annotations

import PIL.Image
import torch

from editing_dmd.klein_editor import (
    EditResult,
    EditState,
    _decode_state_to_pil,
    _prepare_edit_inputs,
    klein_transformer_step,
)


@torch.no_grad()
def run_single_edit_cfg(
    pipe,
    instruction: str,
    *,
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    height: int | None = None,
    width: int | None = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 4.0,
    generator: torch.Generator | None = None,
    decode_for_inspection: bool = False,
) -> EditResult:
    """Same contract as `klein_editor.run_single_edit`, but with real
    classifier-free guidance: a second, negative (`""`) prompt forward pass
    at every step, combined via `neg + guidance_scale * (cond - neg)` --
    exactly diffusers' own `Flux2KleinPipeline.__call__` formula.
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

    device = pipe._execution_device
    negative_prompt_embeds, negative_text_ids = pipe.encode_prompt(prompt="", device=device)

    latents = setup.latents
    for t in setup.timesteps:
        noise_pred = klein_transformer_step(
            pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
            setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
        )
        neg_noise_pred = klein_transformer_step(
            pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
            negative_prompt_embeds, negative_text_ids, setup.joint_attention_kwargs,
        )
        noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    state = EditState(latents=latents, spatial_shape=setup.spatial_shape)

    image_out = None
    if decode_for_inspection:
        image_out = _decode_state_to_pil(pipe, state)

    return EditResult(state=state, image=image_out)


@torch.no_grad()
def run_multi_edit_rollout_cfg(
    pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 50,
    guidance_scale: float = 4.0,
    generator: torch.Generator | None = None,
    decode_all: bool = False,
    vae_roundtrip: bool = False,
) -> list[EditResult]:
    """CFG-enabled counterpart of `klein_editor.run_multi_edit_rollout` --
    identical propagation logic (`vae_roundtrip` toggles raw-latent vs.
    decoded-image conditioning between edits); the only difference is that
    every edit's denoising loop runs via `run_single_edit_cfg` instead of
    `klein_editor.run_single_edit`.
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
        result = run_single_edit_cfg(
            pipe,
            instruction,
            reference_image=reference_image if use_reference_image else None,
            reference_state=None if use_reference_image else reference_state,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            decode_for_inspection=decode_all or is_last or vae_roundtrip,
        )
        results.append(result)

        if height is None:
            _, h, w = result.state.spatial_shape
            height = h * pipe.vae_scale_factor * 2
            width = w * pipe.vae_scale_factor * 2

        if vae_roundtrip:
            reference_image = result.image
            reference_state = None
        else:
            reference_state = result.state
            reference_image = None

    return results
