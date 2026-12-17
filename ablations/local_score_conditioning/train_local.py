"""Runnable entrypoint for the local-score-conditioning ablation.

Reuses `scripts/train_editing_dmd.py`'s `main()` entirely (CLI parsing,
dataset/model loading, LoRA setup, optimizers, W&B, checkpoint/validation
callbacks, baseline validation) by rebinding that module's own
`run_training` name to `run_training_local` before calling it -- `main()`
looks up `run_training` in its module's globals at call time, so this swaps
only the training-loop call, without copying that ~800-line script or
touching the tracked file. `run_training_local` therefore keeps
`base.run_training`'s exact signature (including `start_iteration`, so
`--resume-from` works here too); `test_train_local_runs_through_base_main`
runs this swap through `base.main` to catch any drift. The two pieces that
DO need local re-sequencing (`run_training_step`, `run_dataset_training_loop`)
are duplicated below exactly as far as needed to call
`ablations.local_score_conditioning.losses`' local-conditioning losses
instead of `editing_dmd.dmd_loss`/
`editing_dmd.fake_score_loss` -- neither original exposes a loss-function
injection point.

Usage:
    python ablations/local_score_conditioning/train_local.py \\
        --manifest path/to/manifest.jsonl \\
        --output-dir runs/local_score_conditioning \\
        --num-iterations 1000
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
from editing_dmd.dataset_training_loop import (  # noqa: E402
    DatasetStepLogEntry,
    _log_dataset_step,
    generator_updates_through,
    make_schedule_draw_fn,
)
from editing_dmd.training_loop import _maybe_save_checkpoint  # noqa: E402
from editing_dmd.training_step import TrainingStepResult, _clip_and_measure_grad_norm  # noqa: E402

from losses import compute_dmd_loss_local, compute_fake_score_loss_local  # noqa: E402

import train_editing_dmd as base  # noqa: E402


def run_training_step_local(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    initial_image,
    instructions: list[str],
    *,
    update_generator: bool = True,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    generator_image=None,
    generator_instructions: list[str] | None = None,
    generator_max_grad_norm: float | None = None,
    fake_score_max_grad_norm: float | None = None,
) -> TrainingStepResult:
    """`training_step.run_training_step`'s sequencing, calling the local-
    conditioning losses. Separate fresh rollouts, gradient ownership,
    clipping, and the `generator_image`/`generator_instructions` fallback
    contract are all unchanged.
    """
    if (generator_image is None) != (generator_instructions is None):
        raise ValueError(
            "generator_image and generator_instructions must be supplied together or both omitted"
        )
    for name, limit in (
        ("generator_max_grad_norm", generator_max_grad_norm),
        ("fake_score_max_grad_norm", fake_score_max_grad_norm),
    ):
        if limit is not None and not (math.isfinite(limit) and limit > 0):
            raise ValueError(f"{name} must be finite and > 0, got {limit}")

    dmd_result = None
    generator_grad_norm = None

    if update_generator:
        dmd_image = generator_image if generator_image is not None else initial_image
        dmd_instructions = generator_instructions if generator_instructions is not None else instructions
        generator_optimizer.zero_grad(set_to_none=True)
        dmd_result = compute_dmd_loss_local(
            generator_pipe, fake_score_pipe, real_score_pipe, dmd_image, dmd_instructions,
            num_inference_steps=num_inference_steps, generator=generator,
        )
        dmd_result.loss.backward()
        generator_grad_norm = _clip_and_measure_grad_norm(generator_optimizer, generator_max_grad_norm)
        generator_optimizer.step()

    fake_score_optimizer.zero_grad(set_to_none=True)
    fake_score_result = compute_fake_score_loss_local(
        generator_pipe, fake_score_pipe, initial_image, instructions,
        num_inference_steps=num_inference_steps, generator=generator,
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


def run_dataset_training_loop_local(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    dataset,
    *,
    num_iterations: int,
    data_seed: int,
    fake_score_warmup_steps: int = 0,
    generator_update_every: int = 1,
    save_every: int | None = None,
    checkpoint_dir=None,
    log_path=None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    start_iteration: int = 0,
    generator_max_grad_norm: float | None = None,
    fake_score_max_grad_norm: float | None = None,
    on_iteration_end=None,
    checkpoint_run_state=None,
) -> list[DatasetStepLogEntry]:
    """`dataset_training_loop.run_dataset_training_loop`'s schedule/draw/
    logging/checkpoint sequencing (including its `start_iteration` draw-order
    continuation and `checkpoint_run_state`), calling `run_training_step_local`.
    """
    if num_iterations < 0:
        raise ValueError(f"num_iterations must be >= 0, got {num_iterations}")
    if generator_update_every < 1:
        raise ValueError(f"generator_update_every must be >= 1, got {generator_update_every}")
    if fake_score_warmup_steps < 0:
        raise ValueError(f"fake_score_warmup_steps must be >= 0, got {fake_score_warmup_steps}")

    draw = make_schedule_draw_fn(
        dataset, data_seed, start_iteration=start_iteration,
        fake_score_warmup_steps=fake_score_warmup_steps, generator_update_every=generator_update_every,
    )
    log_entries: list[DatasetStepLogEntry] = []

    log_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a")

    try:
        for i in range(num_iterations):
            iteration = start_iteration + i
            update_generator = (
                iteration >= fake_score_warmup_steps
                and (iteration - fake_score_warmup_steps) % generator_update_every == 0
            )

            fake_sample = draw()
            generator_image = None
            generator_instructions = None
            if update_generator:
                generator_sample = draw()
                generator_image = generator_sample.image
                generator_instructions = generator_sample.instructions

            result = run_training_step_local(
                generator_pipe, fake_score_pipe, real_score_pipe,
                generator_optimizer, fake_score_optimizer,
                fake_sample.image, fake_sample.instructions,
                update_generator=update_generator,
                num_inference_steps=num_inference_steps,
                generator=generator,
                generator_image=generator_image,
                generator_instructions=generator_instructions,
                generator_max_grad_norm=generator_max_grad_norm,
                fake_score_max_grad_norm=fake_score_max_grad_norm,
            )

            fake_score_updates = iteration + 1
            generator_updates = generator_updates_through(
                iteration,
                fake_score_warmup_steps=fake_score_warmup_steps, generator_update_every=generator_update_every,
            )

            dmd_loss_value = result.dmd_result.loss.item() if result.dmd_result is not None else None
            fake_score_loss_value = result.fake_score_result.loss.item()

            entry = DatasetStepLogEntry(
                iteration=iteration,
                fake_score_updates=fake_score_updates,
                generator_updates=generator_updates,
                generator_updated=update_generator,
                dmd_loss=dmd_loss_value,
                fake_score_loss=fake_score_loss_value,
                generator_grad_norm=result.generator_grad_norm,
                fake_score_grad_norm=result.fake_score_grad_norm,
                generator_lr=generator_optimizer.param_groups[0]["lr"],
                fake_score_lr=fake_score_optimizer.param_groups[0]["lr"],
            )
            log_entries.append(entry)

            _log_dataset_step(entry, log_file)
            _maybe_save_checkpoint(
                iteration, save_every, checkpoint_dir, generator_pipe, fake_score_pipe,
                generator_optimizer, fake_score_optimizer, run_state_fn=checkpoint_run_state,
            )
            if on_iteration_end is not None:
                on_iteration_end(entry)
    finally:
        if log_file is not None:
            log_file.close()

    return log_entries


def run_training_local(
    args, dataset, generator_pipe, fake_score_pipe, real_score_pipe,
    generator_optimizer, fake_score_optimizer, rollout_generator, output_dir,
    on_iteration_end=None,
    start_iteration: int = 0,
    run_state_fn=None,
):
    # The local-conditioning losses do not implement real-score CFG; refuse
    # rather than silently train unguided when the flag asks for guidance.
    if args.real_guidance_scale != 1.0:
        raise ValueError(
            "--real-guidance-scale is not supported by the local-score-conditioning ablation "
            f"(got {args.real_guidance_scale})"
        )
    return run_dataset_training_loop_local(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        dataset,
        num_iterations=args.num_iterations - start_iteration,
        data_seed=args.data_seed,
        fake_score_warmup_steps=args.fake_score_warmup_steps,
        generator_update_every=args.generator_update_every,
        num_inference_steps=args.num_inference_steps,
        generator=rollout_generator,
        generator_max_grad_norm=args.generator_max_grad_norm,
        fake_score_max_grad_norm=args.fake_score_max_grad_norm,
        save_every=args.save_every,
        checkpoint_dir=Path(output_dir) / "checkpoints",
        log_path=Path(output_dir) / "train_log.jsonl",
        start_iteration=start_iteration,
        on_iteration_end=on_iteration_end,
        checkpoint_run_state=run_state_fn,
    )


def main(argv: list[str] | None = None) -> None:
    base.refuse_rollout_ablations(base.parse_args(argv), "The local-score ablation")
    if base.parse_args(argv).score_prompt_mode == "aggregated":
        raise ValueError(
            "The local-score ablation uses local prompts and previous-image references; "
            "use scripts/train_editing_dmd.py for --score-prompt-mode aggregated"
        )
    base.run_training = run_training_local
    base.main(argv, trainer="train_local")


if __name__ == "__main__":
    main()
