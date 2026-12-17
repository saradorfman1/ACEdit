"""Self-Forcing rollout mechanics for FLUX.2 Klein multi-edit training
(EDITING_DMD_DESIGN.md section 5, section 12 stage 4).

Implements ONLY the gradient-controlled rollout structure described in
section 5: sample one shared `exit_step_idx` per rollout
(`same_step_across_blocks=true`, matching the original Self-Forcing repo --
see section 11), run each edit's native 4-step trajectory with gradients
enabled at exactly that one step, and -- for non-final edits -- continue to a
detached final packed latent that becomes the next edit's no-VAE-roundtrip
reference.

Explicitly OUT OF SCOPE here (see EDITING_DMD_DESIGN.md section 12, stages
6-9): DMD, fake_score, real_score, LoRA, optimizers, training loops. `tau`
(the future, independently-sampled DMD noise timestep -- section 8) is
reserved terminology and deliberately does not appear anywhere in this
module; nothing here samples or uses a noise timestep beyond the generator's
own native `exit_step_idx` / `t`.

Terminology (as specified):
  e             -- edit index, 1-indexed
  exit_step_idx -- integer index selecting one of the native schedule's
                   transformer evaluations (0 <= exit_step_idx < num_inference_steps)
  t             -- timesteps[exit_step_idx], the actual numerical generator
                   diffusion timestep
  sigma_t       -- scheduler.sigmas[exit_step_idx], the scheduler sigma
                   corresponding to that same step
  h_e           -- cumulative instruction history [c_1, ..., c_e] (bookkeeping
                   only in this module -- never fed to the generator, which
                   per section 5 receives only the current instruction `c_e`)

Reuses the already-verified inference plumbing in `editing_dmd.klein_editor`
(`_prepare_edit_inputs`, `klein_transformer_step`, `reference_from_edit_state`,
`EditState`) rather than duplicating any of it. The only new logic here is
(a) where the `torch.no_grad()` / `torch.enable_grad()` boundary falls across
one edit's 4 native steps, and (b) exit-step-sharing and cumulative-
instruction bookkeeping across the edits in one rollout.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import PIL.Image
import torch

from editing_dmd.dataset import NO_OP_INSTRUCTION, VALID_ENTRY_TYPES, validate_aggregated_instructions
from editing_dmd.multiref import STUDENT_REFS_MODES, StudentHistory, prepare_edit_inputs_refs
from editing_dmd.klein_editor import (
    EditState, _decode_state_to_pil, _prepare_edit_inputs, klein_transformer_step, pixel_size_from_spatial,
)


@dataclass
class EditRolloutEntry:
    """Everything needed to inspect one edit's Self-Forcing rollout step, and
    (for DMD, later) to supervise it.

    `I_e_t` intentionally keeps its autograd graph attached -- it is the
    tensor DMD supervision will eventually attach to. `I_e` (when present) is
    always fully detached: it is the next edit's reference, never a
    supervision target itself.
    """

    e: int  # 1-indexed edit number within the rollout
    instruction: str  # c_e -- the current edit's own instruction
    history: list[str]  # h_e -- score text: cumulative, type-resolved, or one explicit aggregate
    exit_step_idx: int
    t: torch.Tensor  # timesteps[exit_step_idx] -- the actual numerical diffusion timestep
    sigma_t: torch.Tensor  # scheduler.sigmas[exit_step_idx] at the same step
    I_e_t: torch.Tensor  # x0 estimate at the selected step -- GRADIENT-ATTACHED
    I_e: EditState | None  # detached final packed latent; None only when e == E
    spatial_shape: tuple[int, int, int]  # unpacked (C, H, W) shape shared by I_e_t and I_e


@dataclass
class SelfForcingRolloutResult:
    exit_step_idx: int  # sampled once, shared across every edit in this rollout
    entries: list[EditRolloutEntry]


def run_self_forcing_edit(
    pipe,
    instruction: str,
    *,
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
    references: list[EditState] | None = None,
    prompt: str | None = None,
) -> EditRolloutEntry:
    """Run one edit's native 4-step trajectory with gradients enabled at
    exactly `exit_step_idx` (EDITING_DMD_DESIGN.md section 5).

    Setup (prompt encoding, reference tokens, fresh noise, the timestep/sigma
    schedule) is delegated verbatim to
    `editing_dmd.klein_editor._prepare_edit_inputs`, which is itself
    `@torch.no_grad()`. Steps before `exit_step_idx` then run under
    `torch.no_grad()` here too (advancing the scheduler normally). At
    `exit_step_idx`, the transformer runs with gradients enabled if the
    CALLER has them enabled (the DMD loss); under an outer `no_grad()` (the
    fake-score loss, which detaches `I_e_t`) no graph is built, and

        I_e_t = x_t - sigma_t * velocity_pred

    is computed and retained with its graph intact -- `x_t` is `latents` as
    of the top of this same iteration (the scheduler has not advanced past
    this step yet), `sigma_t = scheduler.sigmas[exit_step_idx]`.

    If `is_final_edit`: stop immediately after retaining `I_e_t` -- no
    `scheduler.step()` call and no later native steps, since no later edit
    ever needs a completed `I_E` (section 5, "For e == E").

    Otherwise: advance the scheduler once more using the selected step's own
    prediction, immediately detach that continuation state, then run every
    remaining native step under `torch.no_grad()` to obtain the final packed
    latent, detached again before being wrapped as `I_e` (section 5, "For e <
    E"). `I_e` is exactly what `reference_from_edit_state` (already verified
    in design stage 12.2) expects as the next edit's no-VAE-roundtrip
    reference -- never `I_e_t`.
    """
    if not (0 <= exit_step_idx < num_inference_steps):
        raise ValueError(
            f"exit_step_idx={exit_step_idx} out of range for a "
            f"{num_inference_steps}-step schedule"
        )

    if references is not None:  # --student-refs anchor (editing_dmd.multiref): several references, own text
        setup = prepare_edit_inputs_refs(
            pipe, prompt, references, height=height, width=width,
            num_inference_steps=num_inference_steps, generator=generator,
        )
    else:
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
    I_e_t = None
    t_exit = None
    sigma_exit = None

    # The exit step carries a graph only when the CALLER has grad enabled
    # (DMD loss). Under an outer no_grad (fake-score loss, which detaches
    # I_e_t anyway) building it only wasted memory: one full-transformer
    # graph per edit, kept alive by the returned entries -- enough to OOM a
    # 20B model. Values and RNG use are identical either way.
    exit_grad = torch.is_grad_enabled()
    for i, t in enumerate(setup.timesteps):
        is_exit = i == exit_step_idx
        grad_ctx = torch.enable_grad() if (is_exit and exit_grad) else torch.no_grad()
        with grad_ctx:
            noise_pred = klein_transformer_step(
                pipe, latents, t, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
                setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
            )
            if is_exit:
                # x_t is `latents` as of *entering* this iteration -- grab
                # sigma_t and compute the x0 estimate before scheduler.step
                # (below) overwrites `latents` with x_{t-1}.
                sigma_t = pipe.scheduler.sigmas[i].to(latents.dtype)
                I_e_t = latents - sigma_t * noise_pred
                t_exit = t
                sigma_exit = sigma_t
                if is_final_edit:
                    # Section 5, "For e == E": stop immediately -- no
                    # scheduler.step, no continuation, no later edit ever
                    # consumes a completed I_E.
                    break
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        if is_exit:
            # Non-final edit: the selected step's own scheduler-advanced
            # prediction is the continuation state. Detach it immediately
            # (section 5), then fall through to run the rest under no_grad.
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


def run_self_forcing_rollout(
    pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    exit_step_idx: int | None = None,
    entry_type: str | None = None,
    aggregated_instructions: list[str] | None = None,
    vae_roundtrip: bool = False,
    student_refs: str = "prev",
) -> SelfForcingRolloutResult:
    """Run a full E-edit Self-Forcing rollout (EDITING_DMD_DESIGN.md section
    5).

    One `exit_step_idx` is sampled and shared across every edit in this
    rollout (`same_step_across_blocks=true` in the original Self-Forcing
    repo -- section 11); pass an explicit value for reproducibility/testing,
    otherwise one is sampled uniformly from `range(num_inference_steps)`.

    Edit `e` is conditioned on the real `initial_image` for `e=1`, otherwise
    on the detached final `I_e` of edit `e-1`, via the no-VAE-roundtrip path
    (design stage 12.2). Each edit's *generator* text conditioning is only
    its own current instruction `c_e` -- it never receives `h_e` (section 5),
    regardless of `entry_type`.

    `h_e` (`entry.history`), the score-model conditioning built here purely
    as bookkeeping (never fed to the generator), depends on `entry_type`
    (EDITING_DMD_DESIGN.md section 7's resolved-history exception):

    * `None`/`"cumulative"` (default): `h_e = [c_1, ..., c_e]`, the full
      cumulative instruction history -- unchanged, original behavior.
    * `"no-op"`: `h_e = [c_e]` -- every edit resolves to the single current
      (no-op) instruction, never the growing list, since every `c_e` in a
      no-op manifest entry is already the same instruction.
    * `"cycle"`: `h_e = [c_e]` when `e` is odd (the "add" instruction in
      effect) and `h_e = [editing_dmd.dataset.NO_OP_INSTRUCTION]` when `e` is
      even -- NOT `[c_e]` (which would be the "remove" instruction text) --
      because the net effect of an even number of add/remove edits is no
      change from the original image, and the resolved instruction reflects
      that net effect, not the raw local instruction.

    Explicit `aggregated_instructions`, when supplied, override the above
    history rules: score history at edit e is exactly [aggregated_instructions[e-1]].
    Each prompt describes the net target relative to the original image.
    Generator instructions and reference propagation are unaffected.

    len(instructions) must be <= 20, per the design's edit-count bound.

    `vae_roundtrip=True` (an ablation of section 6, default off) hands each
    completed edit to the next one through pixels instead of its latent:
    `I_e` is decoded to a PIL image exactly as inference does
    (`klein_editor._decode_state_to_pil`, uint8 via the pipeline's image
    processor) and edit e+1 re-encodes it through the real-image reference
    path edit 1 uses -- the same handoff as `klein_editor.
    run_multi_edit_rollout(vae_roundtrip=True)`, i.e. the eval "roundtrip"
    cells. No gradient crosses turns either way; `I_e_t` and the score
    conditioning (`I_0`, `h_e`) are unchanged.

    `student_refs` (default "prev" = the above) = "anchor": the generator's
    references and text come from `editing_dmd.multiref.StudentHistory` --
    [I_0, I_(e-1)] with a prompt that labels the images. The hand-off stays
    the latent state; `h_e` is unchanged.
    """
    if entry_type is not None and entry_type not in VALID_ENTRY_TYPES:
        raise ValueError(f"entry_type must be one of {sorted(VALID_ENTRY_TYPES)} or None, got {entry_type!r}")
    if not (1 <= len(instructions) <= 20):
        raise ValueError("expected 1-20 instructions per EDITING_DMD_DESIGN.md section 2")
    if aggregated_instructions is not None:
        validate_aggregated_instructions(aggregated_instructions, len(instructions), location="rollout")
    if student_refs not in STUDENT_REFS_MODES:
        raise ValueError(f"student_refs must be one of {STUDENT_REFS_MODES}, got {student_refs!r}")
    if student_refs != "prev" and vae_roundtrip:
        raise ValueError("student_refs other than 'prev' hands off latents; it does not combine with vae_roundtrip")
    student = None
    if student_refs != "prev":
        with torch.no_grad():
            student = StudentHistory(pipe, initial_image)

    if exit_step_idx is None:
        exit_step_idx = random.randint(0, num_inference_steps - 1)
    elif not (0 <= exit_step_idx < num_inference_steps):
        raise ValueError(
            f"exit_step_idx={exit_step_idx} out of range for a "
            f"{num_inference_steps}-step schedule"
        )

    entries: list[EditRolloutEntry] = []
    height = width = None
    reference_image = initial_image
    reference_state: EditState | None = None
    history: list[str] = []

    for e, instruction in enumerate(instructions, start=1):
        is_final_edit = e == len(instructions)
        if aggregated_instructions is not None:
            history = [aggregated_instructions[e - 1]]
        elif entry_type == "no-op":
            history = [instruction]
        elif entry_type == "cycle":
            history = [instruction] if e % 2 == 1 else [NO_OP_INSTRUCTION]
        else:
            history = history + [instruction]

        if student is not None:
            refs, prompt = student.inputs(instruction)
            entry = run_self_forcing_edit(
                pipe,
                instruction,
                exit_step_idx=exit_step_idx,
                is_final_edit=is_final_edit,
                height=student.height,
                width=student.width,
                num_inference_steps=num_inference_steps,
                generator=generator,
                e=e,
                history=history,
                references=refs,
                prompt=prompt,
            )
            entries.append(entry)
            if entry.I_e is not None:
                with torch.no_grad():
                    student.push(entry.I_e)
            continue
        entry = run_self_forcing_edit(
            pipe,
            instruction,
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

        if height is None:
            height, width = pixel_size_from_spatial(pipe, entry.spatial_shape)

        # Section 5: never use I_e_t as the next edit's reference -- only the
        # detached, fully-denoised I_e. For a non-final edit this is always
        # set; for the final edit there is no next edit to feed it to.
        if vae_roundtrip and entry.I_e is not None:
            with torch.no_grad():
                reference_image = _decode_state_to_pil(pipe, entry.I_e)
            reference_state = None
        else:
            reference_state = entry.I_e
            reference_image = None

    return SelfForcingRolloutResult(exit_step_idx=exit_step_idx, entries=entries)
