"""Minimal training-step module for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 12, stage 9's optimizer/step slice only).

Implements ONLY:
  * two separate `torch.optim.AdamW` optimizers, one over generator LoRA
    parameters, one over fake_score LoRA parameters (`make_optimizers`),
    with configurable per-model betas and a shared weight decay;
  * one training iteration (`run_training_step`) that performs the two
    already-verified updates, each via its own fresh Self-Forcing rollout,
    now with optional per-model gradient-norm clipping and reporting:

        1. optional generator update:
             generator_optimizer.zero_grad()
             dmd_result = compute_dmd_loss(...)      -- fresh rollout #1
             dmd_result.loss.backward()
             measure total grad norm, clip if generator_max_grad_norm is set
             generator_optimizer.step()

        2. fake-score update (always):
             fake_score_optimizer.zero_grad()
             fake_score_result = compute_fake_score_loss(...)  -- fresh rollout #2
             fake_score_result.loss.backward()
             measure total grad norm, clip if fake_score_max_grad_norm is set
             fake_score_optimizer.step()

Explicitly OUT OF SCOPE here (EDITING_DMD_DESIGN.md section 12, stage 9's
remaining pieces / stage 10): the multi-step training loop, an
update-ratio/alternation policy (only the `update_generator: bool` switch
that a future ratio policy could call this with), LR schedulers, EMA,
checkpoint saving/loading, validation, a logging framework, and dataset
construction/iteration. `compute_dmd_loss`, `compute_fake_score_loss`, and
the LoRA attach/freeze helpers are reused completely unmodified -- this
module adds no new loss math or gradient-control logic of its own, only
optimizer plumbing and the two-call sequencing above.

`run_training_step`'s only interface addition beyond the original two-call
sequencing is the optional `generator_image`/`generator_instructions`
keyword pair: when a caller supplies them, the generator update uses that
sample instead of `initial_image`/`instructions` (which remain the
fake-score update's sample, always). Both default to `None`, in which case
the generator update falls back to `initial_image`/`instructions` -- byte-
for-byte the original single-sample behavior every existing caller (and
test) already relies on. This is the minimal change needed to let
`editing_dmd.dataset_training_loop` give the generator update an
independent dataset draw without altering this function's existing
positional contract.

Separate fresh rollouts, no reuse between the two losses: `compute_dmd_loss`
and `compute_fake_score_loss` are each self-contained -- every call
internally runs its own `run_self_forcing_rollout` from scratch (fresh
initial noise, freshly and independently sampled `tau`/`eps` per edit -- see
those modules' own docstrings). `run_training_step` calls them as two
independent top-level calls; it never runs one rollout and feeds its result
into both losses, so `I_e_t`, noise, `tau`, and autograd graphs are never
shared between the generator update and the fake-score update.

Gradient ownership carries over unchanged from the underlying losses
(EDITING_DMD_DESIGN.md sections 9-10): the generator optimizer's `.step()`
can only move parameters `compute_dmd_loss`'s surrogate loss actually
populated a gradient on -- which is exactly the generator's LoRA parameters
(never fake_score/real_score, never generator base weights, since those are
frozen and never entered as a trainable parameter in `generator_optimizer`
to begin with). Symmetrically for the fake-score optimizer. `real_score` is
never given an optimizer and never appears in `compute_fake_score_loss` at
all, so it is structurally unreachable by either update.

No perturbation hacks: unlike the earlier diagnostic-only scripts (which
had to nudge a freshly LoRA-attached, still-zero-delta fake_score with tiny
noise purely to make a single isolated DMD-loss diagnostic's gradient
non-zero for testing), an actual training iteration's fake-score update
uses only `compute_fake_score_loss`'s real, unmodified gradient and a real
`AdamW.step()` -- the divergence between fake_score and real_score after
training is a genuine, gradient-driven consequence of running real
iterations, never an injected shortcut.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import PIL.Image
import torch

from editing_dmd.dataset import validate_aggregated_instructions
from editing_dmd.dmd_loss import DMDLossResult, compute_dmd_loss
from editing_dmd.fake_score_loss import FakeScoreLossResult, compute_fake_score_loss


def make_optimizers(
    generator_pipe,
    fake_score_pipe,
    *,
    generator_lr: float,
    fake_score_lr: float,
    generator_betas: tuple[float, float] = (0.9, 0.999),
    fake_score_betas: tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 0.01,
    fake_stac_lr_mult: float = 1.0,
) -> tuple[torch.optim.AdamW, torch.optim.AdamW]:
    """Two separate `AdamW` optimizers, one over `generator_pipe.transformer`'s
    currently-trainable (LoRA) parameters, one over `fake_score_pipe.
    transformer`'s -- each optimizer only ever sees the parameter set that
    was trainable (`requires_grad=True`) at the moment this is called, which
    is exactly the LoRA parameters `editing_dmd.lora_setup.attach_lora`
    leaves trainable, plus an optional registered fake edit-count embedding
    attached before this call. Learning rates are
    plain explicit arguments -- no scheduler.

    `generator_betas`/`fake_score_betas`/`weight_decay` default to `AdamW`'s
    own defaults, so omitting them reproduces this function's original
    behavior exactly. A production launcher selects experiment-specific
    values explicitly; this utility does not.
    """
    generator_lora_params = [p for p in generator_pipe.transformer.parameters() if p.requires_grad]
    fake_score_lora_params = [p for p in fake_score_pipe.transformer.parameters() if p.requires_grad]

    if not generator_lora_params:
        raise ValueError("generator_pipe.transformer has no trainable parameters -- call attach_lora first")
    if not fake_score_lora_params:
        raise ValueError("fake_score_pipe.transformer has no trainable parameters -- call attach_lora first")

    generator_optimizer = torch.optim.AdamW(
        generator_lora_params, lr=generator_lr, betas=generator_betas, weight_decay=weight_decay,
    )
    # STAC tokens + MLPs (editing_dmd.stac_conditioning) train at fake_stac_lr_mult x the fake LR, in their own
    # param group AFTER the LoRA group (param_groups[0] stays the logged fake LR); same betas / weight decay.
    stac_ids = {id(p) for n, p in fake_score_pipe.transformer.named_parameters()
                if n.startswith("stac_conditioner.") and p.requires_grad}
    fake_groups = [{"params": [p for p in fake_score_lora_params if id(p) not in stac_ids]}]
    if stac_ids:
        fake_groups.append({"params": [p for p in fake_score_lora_params if id(p) in stac_ids],
                            "lr": fake_score_lr * fake_stac_lr_mult})
    fake_score_optimizer = torch.optim.AdamW(
        fake_groups, lr=fake_score_lr, betas=fake_score_betas, weight_decay=weight_decay,
    )
    return generator_optimizer, fake_score_optimizer


def _clip_and_measure_grad_norm(optimizer: torch.optim.Optimizer, max_norm: float | None) -> float:
    """Total L2 gradient norm over exactly `optimizer`'s own parameters,
    measured before clipping; clips in place iff `max_norm` is given. Never
    touches any parameter not owned by `optimizer`.
    """
    params = [p for group in optimizer.param_groups for p in group["params"]]
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm if max_norm is not None else math.inf)
    return float(total_norm)


@dataclass
class TrainingStepResult:
    dmd_result: DMDLossResult | None  # None when update_generator=False
    fake_score_result: FakeScoreLossResult
    generator_updated: bool
    generator_grad_norm: float | None  # None when update_generator=False
    fake_score_grad_norm: float


def run_training_step(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    update_generator: bool = True,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    generator_image: PIL.Image.Image | None = None,
    generator_instructions: list[str] | None = None,
    generator_max_grad_norm: float | None = None,
    fake_score_max_grad_norm: float | None = None,
    sample_type: str | None = None,
    generator_sample_type: str | None = None,
    real_guidance_scale: float = 1.0,
    aggregated_instructions: list[str] | None = None,
    generator_aggregated_instructions: list[str] | None = None,
    vae_roundtrip: bool = False,
    score_history: str = "i0",
    student_refs: str = "prev",
) -> TrainingStepResult:
    """One training iteration: an optional generator DMD update, followed by
    a fake-score update, each through its own fresh Self-Forcing rollout
    (see module docstring for the exact ordering and gradient-ownership
    argument).

    `generator_max_grad_norm`/`fake_score_max_grad_norm`: optional per-model
    clip thresholds, applied only to that model's own optimizer parameters
    (never the other model's). `None` (the default) measures the total L2
    gradient norm without clipping, preserving the update exactly. Both
    reported norms (`TrainingStepResult.generator_grad_norm`/
    `fake_score_grad_norm`) are the norm BEFORE clipping, as plain Python
    floats.

    `update_generator` is a plain switch, not a policy: this function does
    not decide how often the generator should update relative to fake_score
    -- a future update-ratio scheduler calls this with `update_generator`
    already resolved for the current iteration.

    `initial_image`/`instructions` are always the fake-score update's sample
    (fake-score always runs). `generator_image`/`generator_instructions` are
    an OPTIONAL separate sample for the generator update -- when BOTH are
    omitted (both default `None`), the generator update falls back to
    `initial_image`/`instructions`, exactly reproducing this function's
    original one-sample-for-both behavior. This is the minimal interface
    change needed to let a dataset-backed caller (see
    `editing_dmd.dataset_training_loop`) give the generator update an
    independent dataset draw from the fake-score update's, without changing
    this function's existing positional/keyword contract for any caller that
    still passes a single sample.

    `generator_image` and `generator_instructions` must be supplied together
    or both omitted -- raises `ValueError` if exactly one is given, since
    independently falling back on a per-field basis could silently combine
    one sample's image with a different sample's instructions.

    `aggregated_instructions` belongs to the primary (fake-score) sample.
    With a separate generator sample, its DMD rollout uses only
    `generator_aggregated_instructions`; aggregates are never borrowed from
    the primary sample. Without a separate sample, both losses use the
    primary aggregates. None preserves cumulative/type-resolved conditioning.

    `sample_type`/`generator_sample_type` (EDITING_DMD_DESIGN.md section 7's
    resolved-history exception, `editing_dmd.dataset.Sample.type`): the
    fake-score update always resolves its rollout's history using
    `sample_type` (the `initial_image`/`instructions` sample's own type).
    The generator update resolves using `generator_sample_type` when a
    separate `generator_image`/`generator_instructions` sample was supplied,
    otherwise it falls back to `sample_type` -- exactly mirroring
    `dmd_image`/`dmd_instructions`'s own fallback, since falling back means
    the generator update is using the very same sample as the fake-score
    update. `generator_sample_type` is ignored (never consulted) when
    `generator_image`/`generator_instructions` are omitted.

    `real_guidance_scale` is forwarded unchanged to `compute_dmd_loss`
    (classifier-free guidance on the real score only -- see that module's
    docstring); it has no effect on the fake-score update, which never
    evaluates real score. The default `1.0` is unguided.
    """
    if (generator_image is None) != (generator_instructions is None):
        raise ValueError(
            "generator_image and generator_instructions must be supplied together or both omitted "
            f"(got generator_image={'set' if generator_image is not None else 'None'}, "
            f"generator_instructions={'set' if generator_instructions is not None else 'None'})"
        )
    if generator_aggregated_instructions is not None and generator_image is None:
        raise ValueError("generator_aggregated_instructions requires a separate generator sample")
    if aggregated_instructions is not None:
        validate_aggregated_instructions(aggregated_instructions, len(instructions), location="fake-score sample")
    if generator_aggregated_instructions is not None:
        validate_aggregated_instructions(
            generator_aggregated_instructions, len(generator_instructions), location="generator sample",
        )
    for name, limit in (
        ("generator_max_grad_norm", generator_max_grad_norm),
        ("fake_score_max_grad_norm", fake_score_max_grad_norm),
    ):
        if limit is not None and not (math.isfinite(limit) and limit > 0):
            raise ValueError(f"{name} must be finite and > 0, got {limit}")

    dmd_result: DMDLossResult | None = None
    generator_grad_norm: float | None = None

    if update_generator:
        dmd_image = generator_image if generator_image is not None else initial_image
        dmd_instructions = generator_instructions if generator_instructions is not None else instructions
        dmd_entry_type = generator_sample_type if generator_image is not None else sample_type
        dmd_aggregated = generator_aggregated_instructions if generator_image is not None else aggregated_instructions
        generator_optimizer.zero_grad(set_to_none=True)
        dmd_result = compute_dmd_loss(
            generator_pipe, fake_score_pipe, real_score_pipe, dmd_image, dmd_instructions,
            num_inference_steps=num_inference_steps, generator=generator, entry_type=dmd_entry_type,
            real_guidance_scale=real_guidance_scale,
            aggregated_instructions=dmd_aggregated,
            vae_roundtrip=vae_roundtrip,
            score_history=score_history, student_refs=student_refs,
        )
        dmd_result.loss.backward()
        generator_grad_norm = _clip_and_measure_grad_norm(generator_optimizer, generator_max_grad_norm)
        generator_optimizer.step()

    fake_score_optimizer.zero_grad(set_to_none=True)
    fake_score_result = compute_fake_score_loss(
        generator_pipe, fake_score_pipe, initial_image, instructions,
        num_inference_steps=num_inference_steps, generator=generator, entry_type=sample_type,
        aggregated_instructions=aggregated_instructions,
        vae_roundtrip=vae_roundtrip,
        score_history=score_history, student_refs=student_refs,
    )
    fake_score_result.loss.backward()
    fake_score_grad_norm = _clip_and_measure_grad_norm(fake_score_optimizer, fake_score_max_grad_norm)
    fake_score_optimizer.step()

    return TrainingStepResult(
        dmd_result=dmd_result,
        fake_score_result=fake_score_result,
        generator_updated=update_generator,
        generator_grad_norm=generator_grad_norm,
        fake_score_grad_norm=fake_score_grad_norm,
    )
