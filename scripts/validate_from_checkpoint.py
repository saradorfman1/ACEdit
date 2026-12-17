"""Standalone post-hoc validation: run a fixed validation manifest through
EITHER a saved training checkpoint OR the plain (no-LoRA) base generator,
without running (or resuming) any training.

Built for a concrete need this doesn't currently support any other way:
looking at a DIFFERENT/longer validation manifest than the one a training
run used for its own periodic validation, against checkpoints that run
already saved -- `scripts/train_editing_dmd.py` only ever validates against
the manifest given at its own launch time, and (by design, see its own
docstring) has no resume/re-validate mode.

Reuses `scripts/train_editing_dmd.py`'s already-tested pieces completely
unmodified: `load_pipes`, `setup_trainability`, `make_optimizers`,
`build_validation_dataset`, `run_validation`, `run_baseline_validation`,
`maybe_start_wandb`. This script adds no new loss/rollout/checkpoint logic
of its own, only CLI parsing, orchestration, and (for --checkpoint mode)
`editing_dmd.checkpointing.read_checkpoint`/`restore_checkpoint`
(attaching the fake score's STAC conditioner first when the checkpoint has one).

Two mutually exclusive modes:

  --baseline
      No LoRA is ever attached to generator_pipe -- a true no-LoRA
      baseline, both propagation modes (no_roundtrip/vae_roundtrip), same
      as scripts/train_editing_dmd.py's --baseline-validation.

  --checkpoint PATH --generator-updates N
      LoRA is attached to generator_pipe/fake_score_pipe (matching
      --lora-rank/--lora-alpha/--lora-dropout, which MUST match what the
      checkpoint was trained with), the checkpoint's LoRA + optimizer state
      is loaded via editing_dmd.checkpointing.load_checkpoint, then
      run_validation runs normally (no_roundtrip only, matching training's
      own periodic validation) under label `generator_update_{N:04d}`.
      `--generator-updates` is supplied explicitly (not parsed from the
      checkpoint filename) so the output directory name is always exactly
      what the caller intended.

Usage:
    python scripts/validate_from_checkpoint.py \\
        --validation-manifest path/to/manifest.jsonl --validation-num-edits 20 \\
        --output-dir runs/exp1/post_hoc_validation \\
        --baseline

    python scripts/validate_from_checkpoint.py \\
        --validation-manifest path/to/manifest.jsonl --validation-num-edits 20 \\
        --output-dir runs/exp1/post_hoc_validation \\
        --checkpoint runs/exp1/checkpoints/generator_update_0050.pt --generator-updates 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.checkpointing import read_checkpoint, restore_checkpoint  # noqa: E402
from editing_dmd.stac_conditioning import attach_stac  # noqa: E402
from editing_dmd.lora_setup import LoraSettings  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_editing_dmd import (  # noqa: E402
    GENERATOR_BETAS,
    FAKE_SCORE_BETAS,
    _require_cuda,
    build_validation_dataset,
    load_pipes,
    make_optimizers,
    pipeline_class_for,
    maybe_start_wandb,
    run_baseline_validation,
    run_validation,
    setup_trainability,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--validation-num-edits", type=int, required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--fake-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--real-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--model-family", choices=["klein", "fibo"], default="klein",
                        help="The checkpoint's training --model-family (fibo: Bria Fibo 2.0, diffusers>=0.42).")
    parser.add_argument("--num-inference-steps", type=int, default=4)

    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="No-LoRA baseline (both propagation modes).")
    mode.add_argument("--checkpoint", default=None, help="Path to a saved training checkpoint (.pt).")
    parser.add_argument(
        "--generator-updates", type=int, default=None,
        help="Required with --checkpoint; labels the output subdirectory (generator_update_NNNN).",
    )

    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline"], default="online")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.checkpoint is not None and args.generator_updates is None:
        raise ValueError("--generator-updates is required together with --checkpoint")
    if args.validation_num_edits < 1:
        raise ValueError(f"--validation-num-edits must be >= 1, got {args.validation_num_edits}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_args(args)

    output_dir = Path(args.output_dir)
    dtype = torch.bfloat16

    validation_dataset = build_validation_dataset(args.validation_manifest, args.validation_num_edits)
    _require_cuda()

    config = dict(vars(args))
    config["dtype"] = str(dtype)
    wandb_run, wandb_module = maybe_start_wandb(args, config, output_dir)
    try:
        family_kwargs = {"pipeline_cls": pipeline_class_for(args.model_family)} if args.model_family != "klein" else {}
        generator_pipe, fake_score_pipe, real_score_pipe = load_pipes(
            args.generator_model, args.fake_score_model, args.real_score_model, device="cuda", dtype=dtype,
            **family_kwargs,
        )

        if args.baseline:
            print("running no-LoRA baseline validation...")
            run_baseline_validation(
                generator_pipe, validation_dataset, output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
            )
            print("baseline validation complete")
        else:
            lora_settings = LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
            setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings)
            checkpoint = read_checkpoint(args.checkpoint)
            if "fake_score_stac_state_dict" in checkpoint:
                # A STAC run's fake score carries the conditioner (`--fake-stac-conditions`); it
                # must exist before the optimizers are built for the checkpoint to load.
                attach_stac(fake_score_pipe.transformer, checkpoint["fake_score_stac_conditions"],
                            num_tokens=checkpoint["fake_score_stac_num_tokens"])

            generator_optimizer, fake_score_optimizer = make_optimizers(
                generator_pipe, fake_score_pipe,
                generator_lr=1.0, fake_score_lr=1.0,  # never stepped -- only load_checkpoint touches these
                generator_betas=GENERATOR_BETAS, fake_score_betas=FAKE_SCORE_BETAS, weight_decay=0.0,
            )

            loaded = restore_checkpoint(
                checkpoint, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
            )
            print(f"loaded checkpoint {args.checkpoint!r}: step={loaded.step}")

            print(f"running validation at generator_updates={args.generator_updates}...")
            run_validation(
                generator_pipe, validation_dataset, args.generator_updates, output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                iteration=loaded.step,
            )
            print("validation complete")
    finally:
        if wandb_module is not None:
            wandb_module.finish()


if __name__ == "__main__":
    main()
