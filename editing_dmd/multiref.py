"""Multi-reference conditioning for the paper's conditioning ablations, run on the STAC recipe with prompts that
tell the model which image is which. FLUX.2 Klein only. Every mode is opt-in; the defaults reproduce
EDITING_DMD_DESIGN.md exactly.

Student side (`--student-refs`, the generator's own conditioning, so training AND inference use it):
  * "prev"    (default) one reference, I_(e-1) (I_0 at edit 1), text = c_e. Not handled here.
  * "anchor"  references [I_0, I_(e-1)] (both I_0 at edit 1), text ANCHOR_PROMPT: the "Student sees source image"
              arm.
Score side (`--score-history prev`, the "Teacher sees previous image" arm): from edit 2 on the teacher AND the
auxiliary editor see [I_0, I_(e-1)] with `prevref_score_prompt(h_e)`; edit 1 keeps the default single-I_0 call.
CFG's negative branch drops only the text, as on the default path.

References are packed latent states concatenated in order, with the pipeline's own multi-image RoPE ids
(`_prepare_image_ids`: the i-th reference at T = 10 + 10 i, each on its own (H, W) grid), exactly as
`Flux2KleinPipeline.prepare_image_latents` builds them for a list of images. I_0 goes through the same
`prepare_image_latents` call edit 1 uses (deterministic: Klein's VAE encode is argmax). The same module serves
inference (`scripts/run_edival10.py --student-refs anchor`).
"""

from __future__ import annotations

import dataclasses

import PIL.Image
import torch

from editing_dmd.klein_editor import (
    EditResult,
    EditState,
    _decode_state_to_pil,
    _derive_klein_dimensions,
    _prepare_edit_inputs,
    _unpack_spatial,
    klein_transformer_step,
)

STUDENT_REFS_MODES = ("prev", "anchor")
SCORE_HISTORY_MODES = ("i0", "prev")

ANCHOR_PROMPT = "Image 1 is the original picture. Image 2 is the current picture. Edit image 2: {c}"
PREVREF_PROMPT = ("Image 1 is the original picture. Image 2 shows the result of the edits so far. "
                  "Starting from image 1, apply these edits: {h}")


def anchor_student_prompt(c_e: str) -> str:
    return ANCHOR_PROMPT.format(c=c_e)


def prevref_score_prompt(h_e: list[str]) -> str:
    from editing_dmd.score_wrapper import cumulative_instruction_prompt
    return PREVREF_PROMPT.format(h=cumulative_instruction_prompt(h_e))


def score_I0_state(score_history: str, vae_roundtrip: bool, pipe, initial_image: PIL.Image.Image) -> EditState | None:
    """I_0 as a reference state for `--score-history prev`, encoded once per rollout; None on the default path."""
    if score_history not in SCORE_HISTORY_MODES:
        raise ValueError(f"score_history must be one of {SCORE_HISTORY_MODES}, got {score_history!r}")
    if score_history == "i0":
        return None
    if vae_roundtrip:
        raise ValueError("score_history 'prev' references the latent I_(e-1); it does not combine with vae_roundtrip")
    return encode_image_state(pipe, initial_image)


def score_refs_kwargs(score_history: str, I_0_state: EditState | None, entries, entry) -> dict:
    """`run_score_step` kwargs for edit `entry.e`: {} on the default path and at edit 1; under 'prev' the references
    [I_0, I_(e-1)] (the COMPLETED previous edit the generator conditioned on, never its x0 estimate) and the
    labelled prompt."""
    if score_history == "i0" or entry.e == 1:
        return {}
    prev = entries[entry.e - 2].I_e
    if prev is None:
        raise ValueError(f"edit {entry.e - 1} has no completed state to use as a reference")
    return {"references": [I_0_state, prev], "prompt": prevref_score_prompt(entry.history)}


def pixel_size(pipe, state: EditState) -> tuple[int, int]:
    _, h, w = state.spatial_shape
    return h * pipe.vae_scale_factor * 2, w * pipe.vae_scale_factor * 2


@torch.no_grad()
def encode_image_state(pipe, image: PIL.Image.Image, *, generator: torch.Generator | None = None) -> EditState:
    """A real image as a packed reference state, through the same `prepare_image_latents` call edit 1 uses."""
    image_height, image_width, processed = _derive_klein_dimensions(pipe, image)
    tokens, _ = pipe.prepare_image_latents(
        images=[processed], batch_size=1, generator=generator, device=pipe._execution_device, dtype=pipe.vae.dtype,
    )
    channels = pipe.transformer.config.in_channels // 4 * 4
    m = pipe.vae_scale_factor * 2
    return EditState(latents=tokens, spatial_shape=(channels, image_height // m, image_width // m))


def references_to_tokens(pipe, states: list[EditState]) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = states[-1].latents.dtype
    spatials = [_unpack_spatial(s.latents, s.spatial_shape) for s in states]
    ref_ids = pipe._prepare_image_ids(spatials)
    ref_tokens = torch.cat([s.latents.to(dtype) for s in states], dim=1)
    return ref_tokens, ref_ids.to(ref_tokens.device)


@torch.no_grad()
def prepare_edit_inputs_refs(pipe, prompt: str, references: list[EditState], *, height: int, width: int,
                             num_inference_steps: int = 4, generator: torch.Generator | None = None):
    """`klein_editor._prepare_edit_inputs` with a list of references: its own setup (prompt encoding, fresh noise,
    schedule -- the same RNG draws as the single-reference path) on the last reference, then the reference tokens
    replaced by the whole list."""
    setup = _prepare_edit_inputs(pipe, prompt, reference_state=references[-1], height=height, width=width,
                                 num_inference_steps=num_inference_steps, generator=generator)
    ref_tokens, ref_ids = references_to_tokens(pipe, references)
    return dataclasses.replace(setup, ref_tokens=ref_tokens, ref_ids=ref_ids)


class StudentHistory:
    """What the generator has seen so far in one rollout ("anchor"), and the references + prompt for its next edit."""

    def __init__(self, pipe, initial_image: PIL.Image.Image):
        self.pipe = pipe
        self.I0 = encode_image_state(pipe, initial_image)
        self.height, self.width = pixel_size(pipe, self.I0)
        self.current: EditState | None = None  # I_(e-1) at full resolution (latent hand-off); None before edit 1

    def inputs(self, c_e: str) -> tuple[list[EditState], str]:
        current = self.current if self.current is not None else self.I0
        return [self.I0, current], anchor_student_prompt(c_e)

    def push(self, state: EditState) -> None:
        self.current = state


@torch.no_grad()
def run_multi_edit_rollout_refs(pipe, initial_image: PIL.Image.Image, instructions: list[str], *, student_refs: str,
                                num_inference_steps: int = 4,
                                generator: torch.Generator | None = None, decode_all: bool = False,
                                vae_roundtrip: bool = False) -> list[EditResult]:
    """Inference rollout for a --student-refs model: `klein_editor.run_multi_edit_rollout`'s call shape and latent
    hand-off, with the multi-reference conditioning the model was trained with."""
    if vae_roundtrip:
        raise NotImplementedError("multi-reference rollouts hand off latents only")
    if len(instructions) < 1:
        raise ValueError("expected at least 1 instruction")
    if student_refs != "anchor":
        raise ValueError(f"multi-reference inference rollouts handle student_refs 'anchor', got {student_refs!r}")
    hist = StudentHistory(pipe, initial_image)
    results: list[EditResult] = []
    for i, instruction in enumerate(instructions):
        is_last = i == len(instructions) - 1
        refs, prompt = hist.inputs(instruction)
        setup = prepare_edit_inputs_refs(pipe, prompt, refs, height=hist.height, width=hist.width,
                                         num_inference_steps=num_inference_steps, generator=generator)
        latents = setup.latents
        for t in setup.timesteps:
            noise_pred = klein_transformer_step(
                pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
                setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
            )
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        state = EditState(latents=latents, spatial_shape=setup.spatial_shape)
        image = _decode_state_to_pil(pipe, state) if (decode_all or is_last) else None
        results.append(EditResult(state=state, image=image))
        if not is_last:
            hist.push(state)
    return results


def rollout_fn_for(student_refs: str):
    """A `run_multi_edit_rollout`-shaped function for validation and inference."""
    def rollout(pipe, initial_image, instructions, **kw):
        return run_multi_edit_rollout_refs(pipe, initial_image, instructions, student_refs=student_refs, **kw)
    return rollout
