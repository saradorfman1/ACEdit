"""Minimal multi-step training loop for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 12, stage 9's loop slice).

Implements ONLY: running `editing_dmd.training_step.run_training_step` once
per step for `num_steps`, a `generator_update_every`-step generator-update
schedule, simple stdout + JSONL logging, and periodic checkpointing via
`editing_dmd.checkpointing.save_checkpoint`.

Explicitly OUT OF SCOPE here (EDITING_DMD_DESIGN.md section 12, stage 9's
remaining pieces / stage 10): EMA, validation, distributed training, a
dataset pipeline, a config system, experiment tracking (W&B etc.), and
automatic resume -- `editing_dmd.checkpointing.load_checkpoint` exists as a
standalone helper, but this loop never calls it itself. This module still
takes one fixed `(initial_image, instructions)` sample for the whole run --
a dataset-backed entry point that draws a fresh sample per step lives
separately, in `editing_dmd.dataset_training_loop`, which reuses this
module's `StepLogEntry`, `_log_step`, and `_maybe_save_checkpoint` rather
than duplicating them; this module and its existing tests are otherwise
untouched.

Generator scheduling: `update_generator = (step % generator_update_every ==
0)`, computed HERE, entirely outside `run_training_step` -- by design
this policy stays out of the training-step implementation, and
`editing_dmd/training_step.py` is reused completely unmodified (it already
exposes exactly the `update_generator: bool` switch this policy needs and
was designed around). `step` is the absolute step index (including any
`start_step` offset), so the cadence is stable across a future resume rather
than restarting relative to wherever a run happens to begin.

`run_training_step`, `compute_dmd_loss`, and `compute_fake_score_loss` are
reused completely unmodified: this module adds no new loss math, gradient
control, or optimizer logic of its own -- only iteration, logging, and
checkpoint-call sequencing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import PIL.Image
import torch

from editing_dmd.checkpointing import save_checkpoint
from editing_dmd.training_step import run_training_step


@dataclass
class StepLogEntry:
    """One step's logged record (EDITING_DMD_DESIGN.md section 12 stage 9
    diagnostic: "step index; whether generator updated; DMD loss if
    present; fake-score loss; current learning rates"; plus each model's
    pre-clip gradient norm).
    """

    step: int
    generator_updated: bool
    dmd_loss: float | None  # None on steps where the generator did not update
    fake_score_loss: float
    generator_grad_norm: float | None  # None on steps where the generator did not update
    fake_score_grad_norm: float
    generator_lr: float
    fake_score_lr: float


def _log_step(entry: StepLogEntry, log_file) -> None:
    """Print one step's log line to stdout, and append it as JSON to
    `log_file` if given (a still-open file object, or `None`). Factored out
    of `run_training_loop` so `editing_dmd.dataset_training_loop`'s loop can
    reuse the exact same logging behavior instead of duplicating it.
    """
    print(
        f"step={entry.step} generator_updated={entry.generator_updated} "
        f"dmd_loss={entry.dmd_loss} fake_score_loss={entry.fake_score_loss:.6e} "
        f"generator_grad_norm={entry.generator_grad_norm} fake_score_grad_norm={entry.fake_score_grad_norm:.6e} "
        f"generator_lr={entry.generator_lr} fake_score_lr={entry.fake_score_lr}"
    )
    if log_file is not None:
        log_file.write(json.dumps(asdict(entry)) + "\n")
        log_file.flush()


def _maybe_save_checkpoint(
    step: int,
    save_every: int | None,
    checkpoint_dir: str | Path | None,
    generator_pipe,
    fake_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    run_state_fn=None,
) -> None:
    """Save a checkpoint at `checkpoint_dir/step_{step}.pt` iff both
    `save_every` and `checkpoint_dir` are given and `step` lands on a
    `save_every` boundary. Factored out of `run_training_loop` for the same
    reason as `_log_step`. `run_state_fn`, if given, is called only when a
    checkpoint is written, and its dict is stored as the checkpoint's
    `run_state`.
    """
    if save_every and checkpoint_dir is not None and (step + 1) % save_every == 0:
        checkpoint_path = Path(checkpoint_dir) / f"step_{step}.pt"
        save_checkpoint(
            checkpoint_path, step, generator_pipe, fake_score_pipe,
            generator_optimizer, fake_score_optimizer,
            run_state=run_state_fn() if run_state_fn is not None else None,
        )
        print(f"saved checkpoint: {checkpoint_path}")


def run_training_loop(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_steps: int,
    generator_update_every: int = 1,
    save_every: int | None = None,
    checkpoint_dir: str | Path | None = None,
    log_path: str | Path | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    start_step: int = 0,
    generator_max_grad_norm: float | None = None,
    fake_score_max_grad_norm: float | None = None,
) -> list[StepLogEntry]:
    """Run `num_steps` training iterations, one `run_training_step` call
    each. Every step performs the fake-score update; a generator update
    happens exactly on steps where `step % generator_update_every == 0`
    (`step` absolute, starting at `start_step`).

    `generator_max_grad_norm`/`fake_score_max_grad_norm` are forwarded
    unchanged into every `run_training_step` call -- this loop does no
    clipping or validation of its own; `run_training_step` remains the sole
    implementation and validation point (see its docstring). Defaults
    (`None`) preserve the original unclipped behavior.

    Logging: one line to stdout per step, plus one JSON line appended to
    `log_path` if given (created, with parent directories, if it doesn't
    exist -- opened in append mode so a later loop invocation never clobbers
    an earlier run's log).

    Checkpointing: if both `save_every` and `checkpoint_dir` are given, a
    checkpoint (`editing_dmd.checkpointing.save_checkpoint` -- generator/
    fake_score LoRA weights + optimizer states + step, never base weights)
    is written to `checkpoint_dir/step_{step}.pt` every `save_every` steps
    (evaluated on the absolute step count, i.e. after `save_every` steps
    have completed since the start of numbering, not since `start_step`).

    Returns every step's `StepLogEntry`, in order, for the caller/tests to
    inspect directly (in addition to the stdout/file logging).
    """
    log_entries: list[StepLogEntry] = []

    log_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a")

    try:
        for i in range(num_steps):
            step = start_step + i
            update_generator = (step % generator_update_every == 0)

            result = run_training_step(
                generator_pipe, fake_score_pipe, real_score_pipe,
                generator_optimizer, fake_score_optimizer,
                initial_image, instructions,
                update_generator=update_generator,
                num_inference_steps=num_inference_steps,
                generator=generator,
                generator_max_grad_norm=generator_max_grad_norm,
                fake_score_max_grad_norm=fake_score_max_grad_norm,
            )

            dmd_loss_value = result.dmd_result.loss.item() if result.dmd_result is not None else None
            fake_score_loss_value = result.fake_score_result.loss.item()

            entry = StepLogEntry(
                step=step,
                generator_updated=update_generator,
                dmd_loss=dmd_loss_value,
                fake_score_loss=fake_score_loss_value,
                generator_grad_norm=result.generator_grad_norm,
                fake_score_grad_norm=result.fake_score_grad_norm,
                generator_lr=generator_optimizer.param_groups[0]["lr"],
                fake_score_lr=fake_score_optimizer.param_groups[0]["lr"],
            )
            log_entries.append(entry)

            _log_step(entry, log_file)
            _maybe_save_checkpoint(
                step, save_every, checkpoint_dir, generator_pipe, fake_score_pipe,
                generator_optimizer, fake_score_optimizer,
            )
    finally:
        if log_file is not None:
            log_file.close()

    return log_entries
