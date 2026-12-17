"""Runnable entrypoint for the anchor-conditioning ablation.

Reuses `scripts/train_editing_dmd.py`'s building blocks (CLI parsing,
dataset/model loading, LoRA setup, optimizers, W&B, checkpoint/validation
callbacks, baseline validation) UNCHANGED, without touching that tracked
file, but does NOT delegate to its `main()` wholesale the way
`ablations.local_score_conditioning.train_local` does for `run_training`:
`run_validation`/`run_baseline_validation`/`make_validation_callback` accept
a `rollout_fn` keyword (defaulting to `editing_dmd.klein_editor.
run_multi_edit_rollout`), but that default is bound once, when
`scripts/train_editing_dmd.py` is first imported -- `base.main()`'s own
calls to those three functions never pass `rollout_fn` explicitly, so
rebinding a module-level name after import (the `run_training` trick) cannot
reach it. `main_anchor` below is therefore `base.main`'s body, reproduced
with `rollout_fn=run_multi_edit_rollout_anchor` (this ablation's dual-
reference inference rollout, `ablations.anchor_conditioning.rollout`)
explicitly threaded into all three validation call sites, so validation
(both the periodic milestones and the pre-training/`generator_updates=0`
baselines) exercises the SAME dual-reference conditioning the generator is
actually trained with -- see `rollout.py`'s module docstring for why that
match matters. Every other line of `base.main()`'s body -- arg parsing,
model loading, LoRA setup, optimizer/checkpoint/W&B wiring, and the
`--resume-from` steps (`base.prepare_resume`/`restore_resume`/
`restore_resume_rng`/`run_resume_check_validation`) -- is called via
`base.<name>` unchanged, never reimplemented.

The two pieces that also need local re-sequencing for training itself
(`run_training_step`, `run_dataset_training_loop`) are duplicated below,
matching the CURRENT `editing_dmd.training_step`/
`editing_dmd.dataset_training_loop` (including their
`sample_type`/`generator_sample_type`/`entry_type` threading for
EDITING_DMD_DESIGN.md section 7's resolved-history exception -- needed here
because this ablation is meant to run against all three manifest `type`s:
"cumulative" (default/untyped), "no-op", "cycle"), except calling
`ablations.anchor_conditioning.losses`' anchor-conditioned losses instead of
`editing_dmd.dmd_loss`/`editing_dmd.fake_score_loss`.

Usage:
    python ablations/anchor_conditioning/train_anchor.py \\
        --manifest path/to/manifest.jsonl \\
        --output-dir runs/anchor_conditioning \\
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

from losses import compute_dmd_loss_anchor, compute_fake_score_loss_anchor  # noqa: E402
from rollout import run_multi_edit_rollout_anchor  # noqa: E402

import train_editing_dmd as base  # noqa: E402

TRAINER = "train_anchor"  # recorded in config.json and run_state; a resume must match it


def run_training_step_anchor(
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
    sample_type: str | None = None,
    generator_sample_type: str | None = None,
    real_guidance_scale: float = 1.0,
) -> TrainingStepResult:
    """`editing_dmd.training_step.run_training_step`'s sequencing, calling
    the anchor-conditioning losses. Separate fresh rollouts, gradient
    ownership, clipping, the `generator_image`/`generator_instructions`
    fallback contract, and the `sample_type`/`generator_sample_type` ->
    `entry_type` resolved-history threading, and `real_guidance_scale`
    forwarding are all unchanged from the current
    `editing_dmd.training_step.run_training_step`.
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
        dmd_entry_type = generator_sample_type if generator_image is not None else sample_type
        generator_optimizer.zero_grad(set_to_none=True)
        dmd_result = compute_dmd_loss_anchor(
            generator_pipe, fake_score_pipe, real_score_pipe, dmd_image, dmd_instructions,
            num_inference_steps=num_inference_steps, generator=generator, entry_type=dmd_entry_type,
            real_guidance_scale=real_guidance_scale,
        )
        dmd_result.loss.backward()
        generator_grad_norm = _clip_and_measure_grad_norm(generator_optimizer, generator_max_grad_norm)
        generator_optimizer.step()

    fake_score_optimizer.zero_grad(set_to_none=True)
    fake_score_result = compute_fake_score_loss_anchor(
        generator_pipe, fake_score_pipe, initial_image, instructions,
        num_inference_steps=num_inference_steps, generator=generator, entry_type=sample_type,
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


def run_dataset_training_loop_anchor(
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
    real_guidance_scale: float = 1.0,
    checkpoint_run_state=None,
) -> list[DatasetStepLogEntry]:
    """`editing_dmd.dataset_training_loop.run_dataset_training_loop`'s
    schedule/draw/logging/checkpoint sequencing (including its
    `start_iteration` draw-order continuation and `checkpoint_run_state`),
    calling `run_training_step_anchor`, including forwarding each draw's own
    `Sample.type` as `sample_type`/`generator_sample_type` -- unchanged from
    the current `run_dataset_training_loop`.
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
            generator_sample_type = None
            if update_generator:
                generator_sample = draw()
                generator_image = generator_sample.image
                generator_instructions = generator_sample.instructions
                generator_sample_type = generator_sample.type

            result = run_training_step_anchor(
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
                sample_type=fake_sample.type,
                generator_sample_type=generator_sample_type,
                real_guidance_scale=real_guidance_scale,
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


def run_training_anchor(
    args, dataset, generator_pipe, fake_score_pipe, real_score_pipe,
    generator_optimizer, fake_score_optimizer, rollout_generator, output_dir,
    on_iteration_end=None,
    start_iteration: int = 0,
    run_state_fn=None,
):
    return run_dataset_training_loop_anchor(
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
        real_guidance_scale=args.real_guidance_scale,
        checkpoint_run_state=run_state_fn,
    )


def main_anchor(argv: list[str] | None = None) -> None:
    """`base.main`'s body, reproduced (never reimplemented -- every step
    below calls straight into `base.<name>`) with `rollout_fn=
    run_multi_edit_rollout_anchor` threaded into all three validation call
    sites and `run_training_anchor` called directly in place of `base.
    run_training` -- see module docstring for why `base.main()` cannot be
    reused wholesale here the way `train_local.py` reuses it for
    `run_training` alone.
    """
    args = base.parse_args(argv)
    if args.score_prompt_mode == "aggregated":
        raise ValueError(
            "The anchor-conditioning ablation does not implement aggregated score prompts; "
            "use scripts/train_editing_dmd.py for --score-prompt-mode aggregated"
        )
    base.refuse_rollout_ablations(args, "The anchor-conditioning ablation")
    base.validate_args(args)
    resume = base.prepare_resume(args, argv, trainer=TRAINER)

    dataset = base.build_dataset(args.manifest, args.num_edits)
    manifest_sha256 = base._file_sha256(args.manifest)
    validation_num_edits = args.validation_num_edits if args.validation_num_edits is not None else args.num_edits
    validation_dataset = base.build_validation_dataset(args.validation_manifest, validation_num_edits)

    has_noop_examples = validation_dataset is not None and any(
        validation_dataset[i].type == "no-op" for i in range(len(validation_dataset))
    )
    preservation_models = base.load_preservation_models() if has_noop_examples else None

    start_iteration = resume.start_iteration if resume is not None else 0

    output_dir = Path(args.output_dir)
    dtype = torch.bfloat16

    config = base.build_config(args, dtype, base.GENERATOR_BETAS, base.FAKE_SCORE_BETAS)
    config["trainer"] = TRAINER
    if resume is not None:
        config.update(resume.config_fields())
    base.save_config(output_dir, config, filename=base.run_config_filename(output_dir, resume))
    base.print_startup_summary(args, dtype)
    print(f"data_seed={args.data_seed} rollout_seed={args.rollout_seed}")

    base.seed_everything(args.rollout_seed)
    base._require_cuda()

    wandb_run, wandb_module = base.maybe_start_wandb(args, config, output_dir)
    try:
        generator_pipe, fake_score_pipe, real_score_pipe = base.load_pipes(
            args.generator_model, args.fake_score_model, args.real_score_model, device="cuda", dtype=dtype,
        )

        if args.baseline_validation and validation_dataset is not None:
            # Must run BEFORE setup_trainability/attach_lora below -- this is
            # only a true no-LoRA baseline while generator_pipe.transformer
            # is still the plain pretrained model.
            print("running pre-training no-LoRA baseline validation (anchor-conditioned)...")
            base.run_baseline_validation(
                generator_pipe, validation_dataset, output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                rollout_fn=run_multi_edit_rollout_anchor,
            )
            print("baseline validation complete")

        lora_settings = base.LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
        base.setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings)
        base.print_and_assert_trainable_summary(generator_pipe, fake_score_pipe, real_score_pipe)

        if has_noop_examples and start_iteration == 0:
            # One-time generator_updates=0 baseline, through the exact same
            # dual-reference rollout every later milestone uses below --
            # see base.main()'s own comment for the full rationale, unchanged
            # here beyond rollout_fn.
            print("running generator_updates=0 preservation baseline validation (anchor-conditioned)...")
            base.run_validation(
                generator_pipe, validation_dataset, generator_updates=0, output_dir=output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                iteration=0, preservation_models=preservation_models, rollout_fn=run_multi_edit_rollout_anchor,
            )
            print("generator_updates=0 baseline complete")

        generator_optimizer, fake_score_optimizer = base.make_optimizers(
            generator_pipe, fake_score_pipe,
            generator_lr=args.generator_lr, fake_score_lr=args.fake_score_lr,
            generator_betas=base.GENERATOR_BETAS, fake_score_betas=base.FAKE_SCORE_BETAS,
            weight_decay=args.weight_decay,
        )

        if resume is not None:
            base.restore_resume(
                resume, args, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
            )
            base.finish_resume_milestone(
                resume, args, generator_pipe, validation_dataset, output_dir,
                validation_num_edits=validation_num_edits, wandb_run=wandb_run, wandb_module=wandb_module,
                preservation_models=preservation_models, rollout_fn=run_multi_edit_rollout_anchor,
            )
            if args.resume_check_validation:
                base.run_resume_check_validation(
                    resume, generator_pipe, validation_dataset, output_dir,
                    num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                    preservation_models=preservation_models, rollout_fn=run_multi_edit_rollout_anchor,
                )

        rollout_generator = base._make_rollout_generator(args.rollout_seed)
        run_state_fn = base.make_run_state_fn(
            args, rollout_generator, manifest_sha256=manifest_sha256, trainer=TRAINER,
        )
        checkpoint_callback = base.make_generator_update_checkpoint_callback(
            args.save_generator_updates, Path(output_dir) / "checkpoints",
            generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
            run_state_fn=run_state_fn,
        )
        validation_callback = None
        if validation_dataset is not None:
            validation_callback = base.make_validation_callback(
                generator_pipe, validation_dataset, args.validation_generator_updates, output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                preservation_models=preservation_models, rollout_fn=run_multi_edit_rollout_anchor,
            )
        if resume is not None:
            base.restore_resume_rng(resume, rollout_generator)
        wandb_callback = base.make_wandb_callback(wandb_run) if wandb_run is not None else None
        on_iteration_end = base._combine_callbacks(wandb_callback, checkpoint_callback, validation_callback)
        run_training_anchor(
            args, dataset, generator_pipe, fake_score_pipe, real_score_pipe,
            generator_optimizer, fake_score_optimizer, rollout_generator, output_dir,
            on_iteration_end=on_iteration_end, start_iteration=start_iteration, run_state_fn=run_state_fn,
        )

        base.save_final_checkpoint(
            output_dir, args.num_iterations - start_iteration, start_iteration=start_iteration,
            generator_pipe=generator_pipe, fake_score_pipe=fake_score_pipe,
            generator_optimizer=generator_optimizer, fake_score_optimizer=fake_score_optimizer,
            run_state=run_state_fn(),
        )
    finally:
        if wandb_module is not None:
            wandb_module.finish()


def main(argv: list[str] | None = None) -> None:
    main_anchor(argv)


if __name__ == "__main__":
    main()
