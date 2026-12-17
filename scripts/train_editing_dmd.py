"""Minimal single-GPU training entrypoint for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 12, stage 10's first real entrypoint) --
connects the already-implemented, already-verified components (dataset,
LoRA setup, optimizers, gradient clipping, the dataset-backed training loop,
checkpointing) into one real single-GPU run against actual FLUX.2 Klein
checkpoints.

Explicitly OUT OF SCOPE here: a larger validation set, automatic resume,
EMA, an LR scheduler, distributed training,
Accelerate/FSDP, dataset generation, and a SLURM script. Every piece this
script calls (`EditManifestDataset`, `attach_lora`/`freeze_completely`,
`make_optimizers`, `run_dataset_training_loop`, `save_checkpoint`) is reused
completely unmodified -- this module adds no new loss/checkpoint logic of
its own, only CLI parsing, validation, model loading (mirroring
`scripts/verify/verify_training_loop.py`'s GPU-verified component-sharing
pattern), orchestration, W&B scalar logging, milestone checkpoints, and
fixed qualitative + preservation validation.

W&B logging (`--wandb-project`, off by default), milestone checkpoints
(`--save-generator-updates`), fixed qualitative validation
(`--validation-manifest`, off unless given), and the pre-training no-LoRA
baseline validation (`--baseline-validation`, off unless given) are the only
exceptions to "reused unmodified": all four are wired in here via
`run_dataset_training_loop`'s generic `on_iteration_end` callback (composed
with `_combine_callbacks`) or, for the baseline, a direct call before
`attach_lora` -- never adding checkpoint/logging/validation policy to
`editing_dmd/`. No `wandb.login`/API-key handling -- the environment must
already be authenticated (e.g. `WANDB_API_KEY`) when `--wandb-project` is
used. Validation logs the horizontal `chain.png` preview per example (with
an instruction caption), never raw scalars, tables, model parameters, or
per-edit tensors beyond that image -- EXCEPT preservation metrics (see
below), which are the one intentional scalar exception.

Preservation metrics (`editing_dmd.preservation_metrics`, CLIP/LPIPS/SSIM
between an example's original image and every step of its decoded edit
chain): computed automatically inside `run_validation` for every manifest
entry whose `"type"` is `"no-op"` (EDITING_DMD_DESIGN.md's manifest `type`
field, `editing_dmd.dataset.VALID_ENTRY_TYPES`) -- entirely off, including
never loading CLIP/LPIPS weights, when `--validation-manifest` contains no
such entry. Fine-grained rows append to
`<output_dir>/validation/preservation_metrics.jsonl`; the per-edit-index and
aggregate summary merges into the same W&B log call as the LAST example's
`chain.png` upload for that validation point (never a separate `wandb_run
.log` at the same step). One extra validation point runs automatically at
`generator_updates=0` (the zero-init-LoRA/pretrained-generator baseline),
gated on both `has_noop_examples` and this being a fresh run -- never on a
resumed run, to avoid a mislabeled/duplicate `generator_updates=0` point.

Manual resume (`--resume-from`): continue a run from one of its own
checkpoints (both LoRAs, both optimizer states, and the absolute iteration
`step` it was saved at). `--num-iterations` stays the TOTAL absolute
iteration count, so the continuation runs iterations `step + 1 ..
num_iterations - 1`; the dataset draw order is advanced to where an
uninterrupted run would be (`count_data_draws`), and the log counters are
absolute.

  * Every setting outside `RESUME_MAY_CHANGE` (paths, milestones, logging,
    the resume flags) must equal the original run's, as must the training
    entrypoint -- read from the checkpoint's `run_state` or, for an older
    checkpoint, from the `config.json` of the run directory holding it. The
    manifest is compared by content, models by repo and snapshot revision
    (launchers pass per-job HF cache paths). Name a deliberate change -- a
    new LR, a guidance scale -- with `--resume-allow-change SETTING`; any
    other difference is an error unless `--resume-ignore-mismatch`. Both
    record what differed in the resume's config.
  * `--generator-lr`/`--fake-score-lr`/`--weight-decay` left off the
    command line keep the checkpoint's values, so a resume launcher that
    forgets them cannot silently change the LR.
  * Checkpoints written by this script carry every random stream's state
    (`capture_rng_state`), which a resume restores: it continues the same
    streams, matching an uninterrupted run up to GPU nondeterminism. An
    older checkpoint without it restarts them from `--rollout-seed`.
  * Nothing in `--output-dir` is overwritten: a `config.json` already there
    is kept (the resume writes `config_resume_<start_iteration>.json`), a
    directory already holding checkpoints or validation milestones past the
    checkpoint is refused unless `--resume-move-later` moves them into
    `superseded_after_step_<step>/`, and `train_log.jsonl`/
    `preservation_metrics.jsonl` rows past the checkpoint (iterations the
    interrupted job ran after it) are always moved there, so nothing is
    logged twice.
  * If the interrupted job saved a milestone checkpoint but died before
    that milestone's validation finished, the resume renders it into
    `validation/` first. `--resume-check-validation` re-renders the
    checkpoint's milestone under `<output-dir>/resume_check/`, for
    comparison with the original images.

`editing_dmd.klein_editor.run_multi_edit_rollout` gained one additive,
default-off parameter for this: `vae_roundtrip: bool = False`, an explicit
ablation of section 6's no-VAE-roundtrip propagation, used only by
`run_baseline_validation`'s second pass -- every existing call site (this
script's `run_validation`, and every test) is untouched since it never
passes the new kwarg and the default preserves the exact prior behavior.

Usage:
    python scripts/train_editing_dmd.py \\
        --manifest path/to/manifest.jsonl \\
        --output-dir runs/exp1 \\
        --num-iterations 1000
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import PIL.Image
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.checkpointing import (  # noqa: E402
    LoadedCheckpoint,
    capture_rng_state,
    read_checkpoint,
    restore_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from editing_dmd.dataset import EditManifestDataset  # noqa: E402
from editing_dmd.dataset_training_loop import (  # noqa: E402
    DatasetStepLogEntry,
    generator_updates_through,
    run_dataset_training_loop,
)
from editing_dmd.klein_editor import run_multi_edit_rollout  # noqa: E402
from editing_dmd.lora_setup import (  # noqa: E402
    LoraSettings,
    attach_lora,
    freeze_completely,
    trainable_parameter_summary,
)
from editing_dmd.preservation_metrics import (  # noqa: E402
    PreservationModels,
    compute_preservation_metrics,
    load_preservation_models,
)
from editing_dmd.training_step import make_optimizers  # noqa: E402

GENERATOR_BETAS = (0.0, 0.999)
FAKE_SCORE_BETAS = (0.0, 0.999)
VALIDATION_SEED_BASE = 0  # per-example seed = VALIDATION_SEED_BASE + example_index, recreated every validation point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-iterations", type=int, required=True)

    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--fake-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--real-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument(
        "--model-family", choices=["klein", "fibo"], default="klein",
        help="klein: FLUX.2 Klein (Flux2KleinPipeline). fibo: Bria Fibo 2.0 (BriaFibo2Pipeline, "
        "diffusers>=0.42); pair with a VGL manifest from scripts/fibo/build_vgl_chain_manifest.py "
        "and --score-prompt-mode aggregated.",
    )
    parser.add_argument(
        "--num-edits", type=int, default=5,
        help=(
            "Training chain length E (1-20). A generator update keeps every edit's grad-enabled "
            "graph until its single DMD backward, so its activation memory grows linearly with E."
        ),
    )
    parser.add_argument(
        "--score-prompt-mode", choices=["cumulative", "aggregated", "naive_concat"], default="cumulative",
        help="Score conditioning: type-resolved cumulative history, explicit aggregated targets, or naive concatenation of all local instructions.",
    )
    parser.add_argument("--fake-stac-conditions", nargs="+", choices=["gen_step", "edit"], default=None,
                        help="FLUX.2 Klein and Fibo 2.0: step-aware critic (arXiv 2610.42135, App. F.3) -- per condition, N learned "
                             "tokens offset by a 2-layer SiLU MLP of the value's 256-dim sinusoid, appended to the FAKE "
                             "score's text sequence. gen_step = generator exit-step schedule level (sigma*1000), "
                             "edit = 1-based edit index. Real score / generator unchanged.")
    parser.add_argument("--fake-stac-num-tokens", type=int, default=4, help="N tokens per STAC condition (paper: 4)")
    parser.add_argument("--fake-stac-lr-mult", type=float, default=20.0,
                        help="STAC parameters' LR as a multiple of --fake-score-lr (the STAC paper uses 20 for FLUX.2; our FLUX.2 Klein 9B model was trained with 10, our Fibo 2.0 model with 20)")
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--fake-score-warmup-steps", type=int, default=5)
    parser.add_argument("--generator-update-every", type=int, default=5)
    parser.add_argument("--generator-lr", type=float, default=2e-5)
    parser.add_argument("--fake-score-lr", type=float, default=4e-6)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--generator-max-grad-norm", type=float, default=10.0)
    parser.add_argument("--fake-score-max-grad-norm", type=float, default=10.0)
    parser.add_argument(
        "--real-guidance-scale", type=float, default=1.0,
        help=(
            "Classifier-free guidance scale for the REAL score in the generator DMD loss "
            "(diffusers' Klein convention: v_neg + g * (v_cond - v_neg), negative prompt \"\", "
            "same I_0 reference). 1.0 (default) = unguided. Fake score is never guided. "
            "See EDITING_DMD_DESIGN.md section 9."
        ),
    )
    parser.add_argument(
        "--vae-roundtrip", action="store_true",
        help=(
            "Ablation of EDITING_DMD_DESIGN.md section 6 (default off): training rollouts hand each completed edit to "
            "the next through pixels (VAE decode to a uint8 image, then re-encode as the next reference), exactly as "
            "klein_editor.run_multi_edit_rollout(vae_roundtrip=True) does at inference. Validation is unchanged."
        ),
    )
    parser.add_argument(
        "--score-history", choices=["i0", "prev"], default="i0",
        help=(
            "Conditioning ablation (editing_dmd.multiref, default off): 'prev' gives the teacher AND the auxiliary "
            "editor [I_0, I_(e-1)] from edit 2 on, with a prompt that labels the two images."
        ),
    )
    parser.add_argument(
        "--student-refs", choices=["prev", "anchor"], default="prev",
        help=(
            "Conditioning ablation (editing_dmd.multiref, default 'prev' = I_(e-1) only): 'anchor' = the generator "
            "sees [I_0, I_(e-1)] with a prompt that labels the two images. Validation uses the same conditioning."
        ),
    )
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--rollout-seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--resume-checkpoint", dest="resume_from", default=None,
                        help="Alias of --resume-from (the flag name the paper runs' launchers use).")
    parser.add_argument(
        "--save-generator-updates", type=int, nargs="+",
        default=[1, 2, 5, 10, 15, 20, 30, 40, 50],
    )

    parser.add_argument("--validation-manifest", default=None)
    parser.add_argument(
        "--validation-num-edits", type=int, default=None,
        help=(
            "Instruction-chain length required of every --validation-manifest entry. "
            "Defaults to --num-edits when omitted. Independent of --num-edits and NOT "
            "capped at 20 -- unlike training (EDITING_DMD_DESIGN.md section 2's E<=20 "
            "bound), validation is inference-only and a longer chain is a legitimate "
            "way to look at drift/degradation behavior beyond the training scope."
        ),
    )
    parser.add_argument(
        "--validation-generator-updates", type=int, nargs="+",
        default=[1, 2, 5, 10, 15, 20, 30, 40, 50],
    )
    parser.add_argument(
        "--baseline-validation", action="store_true",
        help=(
            "Before any LoRA is attached, run the validation chains once through "
            "the plain --generator-model as loaded (a true no-LoRA baseline), both "
            "with the normal no-VAE-roundtrip propagation and with an explicit "
            "VAE-roundtrip ablation. Requires --validation-manifest."
        ),
    )

    parser.add_argument(
        "--resume-from", default=None,
        help=(
            "Checkpoint (.pt) written by this script to continue from; see the module "
            "docstring. --num-iterations is the TOTAL absolute iteration count."
        ),
    )
    parser.add_argument(
        "--resume-allow-change", nargs="+", default=None, metavar="SETTING",
        help=(
            "Settings this resume deliberately changes from the original run (e.g. generator_lr, "
            "real_guidance_scale), recorded in its config. Any other difference is an error."
        ),
    )
    parser.add_argument(
        "--resume-ignore-mismatch", action="store_true",
        help=(
            "Resume even if settings differ from the original run's, or cannot be checked; "
            "what differed is recorded in the resume's config."
        ),
    )
    parser.add_argument(
        "--resume-move-later", action="store_true",
        help=(
            "If --output-dir already holds checkpoints or validation milestones past the "
            "checkpoint, move them into superseded_after_step_<step>/ instead of refusing."
        ),
    )
    parser.add_argument(
        "--resume-check-validation", action="store_true",
        help=(
            "After loading --resume-from, re-render the checkpoint's own milestone under "
            "<output-dir>/resume_check/ to compare with the original run. Requires "
            "--validation-manifest."
        ),
    )

    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline"], default="online")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def explicit_settings(argv: list[str] | None) -> set[str]:
    """The settings given on the command line `argv` (default `sys.argv`),
    as opposed to left at their defaults -- which argparse alone cannot tell
    apart from an explicit value equal to the default."""
    parser = build_parser()
    for action in parser._actions:
        action.default = argparse.SUPPRESS
    namespace, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return set(vars(namespace))


def _require(name: str, condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"--{name.replace('_', '-')} {message}")


def validate_args(args: argparse.Namespace) -> None:
    """Raise `ValueError` on any invalid numeric argument. Called before
    touching the dataset or loading any model.
    """
    _require("num_iterations", args.num_iterations >= 0, f"must be >= 0, got {args.num_iterations}")
    _require("num_edits", 1 <= args.num_edits <= 20, f"must be between 1 and 20, got {args.num_edits}")
    _require("fake_stac_num_tokens", args.fake_stac_num_tokens >= 1, "must be >= 1")
    _require("fake_stac_lr_mult", math.isfinite(args.fake_stac_lr_mult) and args.fake_stac_lr_mult > 0, "must be > 0")
    multiref = getattr(args, "score_history", "i0") != "i0" or getattr(args, "student_refs", "prev") != "prev"
    _require("score_history", getattr(args, "score_history", "i0") == "i0" or args.score_prompt_mode == "cumulative",
             "'prev' labels the cumulative instruction history; it was never built for aggregated or naive_concat "
             "score prompts")
    _require("vae_roundtrip", not getattr(args, "vae_roundtrip", False)
             or getattr(args, "model_family", "klein") == "klein",
             "is implemented for FLUX.2 Klein only")
    _require("score_history/student_refs", not multiref or getattr(args, "model_family", "klein") == "klein",
             "the multi-reference conditioning ablations are implemented for FLUX.2 Klein only")
    _require("score_history/student_refs", not (multiref and getattr(args, "vae_roundtrip", False)),
             "the multi-reference ablations hand off latents; they do not combine with --vae-roundtrip")
    if getattr(args, "model_family", "klein") == "fibo":
        _require("score_prompt_mode", args.score_prompt_mode == "aggregated",
                 "Fibo VGL manifests carry one JSON score prompt per edit; use --score-prompt-mode aggregated")
    _require(
        "validation_num_edits", args.validation_num_edits is None or args.validation_num_edits >= 1,
        f"must be >= 1, got {args.validation_num_edits}",
    )
    _require(
        "num_inference_steps", args.num_inference_steps == 4,
        f"must be 4 for this experiment entrypoint, got {args.num_inference_steps}",
    )
    _require(
        "fake_score_warmup_steps", args.fake_score_warmup_steps >= 0,
        f"must be >= 0, got {args.fake_score_warmup_steps}",
    )
    _require(
        "generator_update_every", args.generator_update_every >= 1,
        f"must be >= 1, got {args.generator_update_every}",
    )
    for name, lr in (("generator_lr", args.generator_lr), ("fake_score_lr", args.fake_score_lr)):
        _require(name, math.isfinite(lr) and lr > 0, f"must be finite and > 0, got {lr}")
    for name, val in (("lora_rank", args.lora_rank), ("lora_alpha", args.lora_alpha)):
        _require(name, val > 0, f"must be > 0, got {val}")
    _require("lora_dropout", 0.0 <= args.lora_dropout < 1.0, f"must be in [0, 1), got {args.lora_dropout}")
    _require(
        "weight_decay", math.isfinite(args.weight_decay) and args.weight_decay >= 0,
        f"must be finite and >= 0, got {args.weight_decay}",
    )
    for name, val in (
        ("generator_max_grad_norm", args.generator_max_grad_norm),
        ("fake_score_max_grad_norm", args.fake_score_max_grad_norm),
    ):
        _require(name, math.isfinite(val) and val > 0, f"must be finite and > 0, got {val}")
    _require(
        "real_guidance_scale", math.isfinite(args.real_guidance_scale) and args.real_guidance_scale >= 1.0,
        f"must be finite and >= 1.0, got {args.real_guidance_scale}",
    )
    _require(
        "save_every", args.save_every is None or args.save_every >= 1,
        f"must be None or >= 1, got {args.save_every}",
    )
    _require(
        "save_generator_updates", all(v > 0 for v in args.save_generator_updates),
        f"must all be > 0, got {args.save_generator_updates}",
    )
    _require(
        "save_generator_updates", len(set(args.save_generator_updates)) == len(args.save_generator_updates),
        f"must be unique, got {args.save_generator_updates}",
    )
    _require(
        "validation_generator_updates", all(v > 0 for v in args.validation_generator_updates),
        f"must all be > 0, got {args.validation_generator_updates}",
    )
    _require(
        "validation_generator_updates",
        len(set(args.validation_generator_updates)) == len(args.validation_generator_updates),
        f"must be unique, got {args.validation_generator_updates}",
    )
    _require(
        "baseline_validation", not args.baseline_validation or args.validation_manifest is not None,
        "requires --validation-manifest",
    )
    _require(
        "resume_from", args.resume_from is None or Path(args.resume_from).is_file(),
        f"must be an existing checkpoint file, got {args.resume_from}",
    )
    _require(
        "resume_from", args.resume_from is None or not args.baseline_validation,
        "cannot be combined with --baseline-validation (the no-LoRA baseline belongs to the original run)",
    )
    for flag in ("resume_ignore_mismatch", "resume_move_later", "resume_allow_change"):
        _require(flag, not getattr(args, flag) or args.resume_from is not None, "requires --resume-from")
    checked = (set(vars(args)) | {"trainer"}) - RESUME_MAY_CHANGE
    for key in _allowed_changes(args):
        _require("resume_allow_change", key in checked, f"names {key!r}, which is not a setting a resume checks")
    _require(
        "resume_check_validation",
        not args.resume_check_validation or (args.resume_from is not None and args.validation_manifest is not None),
        "requires --resume-from and --validation-manifest",
    )


def build_dataset(manifest_path: str, num_edits: int, *, score_prompt_mode: str = "cumulative") -> EditManifestDataset:
    """Construct and minimally validate the dataset before any model is
    loaded: `EditManifestDataset.__init__` itself raises `ManifestFormatError`
    on a malformed manifest; emptiness is checked here; only the FIRST
    example is accessed (to fail clearly on a missing image) -- every other
    image loads lazily during training, never eagerly here.
    """
    dataset = EditManifestDataset(
        manifest_path, num_edits=num_edits,
        require_aggregated_instructions=score_prompt_mode == "aggregated",
    )
    if len(dataset) == 0:
        raise ValueError(f"manifest {manifest_path!r} contains no examples")
    dataset[0]
    return dataset


def build_validation_dataset(validation_manifest: str | None, num_edits: int) -> EditManifestDataset | None:
    """`None` (validation disabled) if `--validation-manifest` is omitted.
    Otherwise a small FIXED qualitative set -- however many examples the
    manifest contains (must be non-empty), never a larger eval split and
    never sampled/subset. `num_edits` here is `--validation-num-edits` when
    given, else `--num-edits` -- independent of the training manifest's edit
    count (see `--validation-num-edits`'s help). Every example is accessed
    once here (image opened, not cached -- just discarded) so a
    missing/corrupt validation image fails clearly before any model loads,
    not mid-training.
    """
    if validation_manifest is None:
        return None
    dataset = EditManifestDataset(validation_manifest, num_edits=num_edits)
    if len(dataset) == 0:
        raise ValueError(f"--validation-manifest {validation_manifest!r} contains no examples")
    for i in range(len(dataset)):
        dataset[i]
    return dataset


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for scripts/train_editing_dmd.py (no CPU fallback); "
            "torch.cuda.is_available() is False"
        )


def pipeline_class_for(model_family: str):
    if model_family == "fibo":
        from diffusers import BriaFibo2Pipeline  # diffusers>=0.42 only

        return BriaFibo2Pipeline
    return Flux2KleinPipeline


def load_pipes(
    generator_model: str,
    fake_score_model: str,
    real_score_model: str,
    device: str,
    dtype: torch.dtype,
    pipeline_cls=Flux2KleinPipeline,
):
    """Load the three pipelines onto `device`/`dtype`, enabling gradient
    checkpointing on each transformer. Mirrors the GPU-verified pattern in
    `scripts/verify/verify_training_loop.py::_load_pipes`: when fake-score and
    real-score model IDs are equal, fake-score reuses real-score's `vae`/
    `text_encoder` instead of loading its own copies. `pipeline_cls` is
    injectable for testing without downloading real checkpoints.
    """
    generator_pipe = pipeline_cls.from_pretrained(generator_model, torch_dtype=dtype).to(device)
    generator_pipe.transformer.enable_gradient_checkpointing()

    real_score_pipe = pipeline_cls.from_pretrained(real_score_model, torch_dtype=dtype).to(device)
    real_score_pipe.transformer.enable_gradient_checkpointing()

    if fake_score_model == real_score_model:
        fake_score_pipe = pipeline_cls.from_pretrained(
            fake_score_model, torch_dtype=dtype,
            vae=real_score_pipe.vae, text_encoder=real_score_pipe.text_encoder,
        ).to(device)
    else:
        fake_score_pipe = pipeline_cls.from_pretrained(fake_score_model, torch_dtype=dtype).to(device)
    fake_score_pipe.transformer.enable_gradient_checkpointing()

    return generator_pipe, fake_score_pipe, real_score_pipe


def setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings: LoraSettings) -> None:
    """Attach LoRA to generator/fake_score, freeze real_score completely,
    explicitly freeze every pipe's VAE/text-encoder, and set train/eval mode.
    """
    attach_lora(generator_pipe.transformer, lora_settings)
    attach_lora(fake_score_pipe.transformer, lora_settings)
    freeze_completely(real_score_pipe.transformer)

    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        pipe.vae.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)

    generator_pipe.transformer.train()
    fake_score_pipe.transformer.train()
    real_score_pipe.transformer.eval()


def print_and_assert_trainable_summary(generator_pipe, fake_score_pipe, real_score_pipe) -> None:
    gen_trainable, gen_total, gen_pct = trainable_parameter_summary(generator_pipe.transformer)
    fake_trainable, fake_total, fake_pct = trainable_parameter_summary(fake_score_pipe.transformer)
    real_trainable, real_total, real_pct = trainable_parameter_summary(real_score_pipe.transformer)
    print(f"generator:  {gen_trainable}/{gen_total} trainable ({gen_pct:.4f}%)")
    print(f"fake_score: {fake_trainable}/{fake_total} trainable ({fake_pct:.4f}%)")
    print(f"real_score: {real_trainable}/{real_total} trainable ({real_pct:.4f}%)")
    assert gen_trainable > 0, "generator has no trainable parameters"
    assert fake_trainable > 0, "fake_score has no trainable parameters"
    assert real_trainable == 0, "real_score must have zero trainable parameters"


def seed_everything(seed: int) -> None:
    """Seed Python `random`, torch's CPU RNG, and all CUDA RNGs. The dataset
    loop's own `data_seed` is entirely separate (see
    `editing_dmd.dataset_training_loop`) and is never touched here.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _make_rollout_generator(seed: int, device: str = "cuda") -> torch.Generator:
    """The rollout/noise `torch.Generator`, entirely separate from
    `data_seed`/`seed_everything` (see `editing_dmd.dataset_training_loop`).
    A separate helper so tests can inject a non-CUDA device.
    """
    return torch.Generator(device=device).manual_seed(seed)


def _current_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=5, check=True,
        )
        return result.stdout.strip()
    except Exception:  # noqa: BLE001 -- best-effort only, "when available"
        return None


def build_config(
    args: argparse.Namespace, dtype: torch.dtype,
    generator_betas: tuple[float, float], fake_score_betas: tuple[float, float],
) -> dict:
    """Resolved CLI settings plus dtype/betas/git commit -- no credentials,
    environment dumps, or machine-specific cache paths.
    """
    config = dict(vars(args))
    config["dtype"] = str(dtype)
    config["generator_betas"] = list(generator_betas)
    config["fake_score_betas"] = list(fake_score_betas)
    config["git_commit"] = _current_git_commit()
    return config


def save_config(output_dir: Path, config: dict, filename: str = "config.json") -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / filename
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    return config_path


def print_startup_summary(args: argparse.Namespace, dtype: torch.dtype) -> None:
    """Print every resolved hyperparameter before model loading, so a wrong
    value is visible before any GPU allocation begins.
    """
    print("=== editing_dmd training run ===")
    for key, value in sorted(vars(args).items()):
        print(f"  {key}={value}")
    print(f"  dtype={dtype}")


def maybe_start_wandb(args: argparse.Namespace, config: dict, output_dir: str | Path, wandb_module=None):
    """W&B is disabled unless `--wandb-project` is given -- returns
    `(None, None)` in that case. When enabled, initializes ONE run (project/
    entity/name/mode, the already-resolved `config`, `dir=output_dir`) and
    returns `(run, wandb_module)`. Never calls `wandb.login` or touches API
    keys -- the environment must already be authenticated. `wandb_module` is
    injectable so tests never import the real package or touch the network.
    """
    if args.wandb_project is None:
        return None, None
    if wandb_module is None:
        import wandb as wandb_module
    run = wandb_module.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        mode=args.wandb_mode,
        config=config,
        dir=str(output_dir),
    )
    return run, wandb_module


def make_wandb_callback(run, time_fn=time.perf_counter):
    """Build an `on_iteration_end` callback that logs one `run.log(...,
    step=entry.iteration)` call per iteration: schedule/loss/grad-norm/lr
    scalars, wall-clock seconds since the previous call, and CUDA memory (if
    available) -- generator-only fields are included only when
    `entry.generator_updated`, never as a fabricated 0/None. No images,
    tables, model parameters, or per-edit tensors.
    """
    last_time = time_fn()

    def on_iteration_end(entry: DatasetStepLogEntry) -> None:
        nonlocal last_time
        now = time_fn()
        iteration_seconds = now - last_time
        last_time = now

        metrics = {
            "iteration": entry.iteration,
            "fake_score_updates": entry.fake_score_updates,
            "generator_updates": entry.generator_updates,
            "generator_updated": int(entry.generator_updated),
            "fake_score_loss": entry.fake_score_loss,
            "fake_score_grad_norm": entry.fake_score_grad_norm,
            "fake_score_lr": entry.fake_score_lr,
            "iteration_seconds": iteration_seconds,
        }
        if entry.generator_updated:
            metrics["dmd_loss"] = entry.dmd_loss
            metrics["generator_grad_norm"] = entry.generator_grad_norm
            metrics["generator_lr"] = entry.generator_lr
        if torch.cuda.is_available():
            gib = 1024**3
            metrics["cuda_memory_allocated_gib"] = torch.cuda.memory_allocated() / gib
            metrics["cuda_memory_reserved_gib"] = torch.cuda.memory_reserved() / gib
            metrics["cuda_memory_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / gib

        run.log(metrics, step=entry.iteration)

    return on_iteration_end


def make_generator_update_checkpoint_callback(
    milestones,
    checkpoint_dir: str | Path,
    generator_pipe, fake_score_pipe,
    generator_optimizer, fake_score_optimizer,
    run_state_fn=None,
):
    """Build an `on_iteration_end` callback that saves
    `checkpoints/generator_update_{count:04d}.pt` (existing `save_checkpoint`
    format) the moment `entry.generator_updates` first reaches one of
    `milestones` -- gated on `entry.generator_updated` so a fake-only
    iteration can never trigger a save, even if its (unchanged)
    `generator_updates` count happens to equal a milestone. `step` is
    `entry.iteration` (the absolute outer iteration), never the
    generator-update count. `run_state_fn` (`make_run_state_fn`), if given,
    supplies the checkpoint's `run_state`.
    """
    milestone_set = set(milestones)

    def on_iteration_end(entry: DatasetStepLogEntry) -> None:
        if not entry.generator_updated or entry.generator_updates not in milestone_set:
            return
        path = Path(checkpoint_dir) / f"generator_update_{entry.generator_updates:04d}.pt"
        save_checkpoint(
            path, entry.iteration, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
            run_state=run_state_fn() if run_state_fn is not None else None,
        )
        print(f"saved generator-update checkpoint: {path} (generator_updates={entry.generator_updates}, "
              f"step={entry.iteration})")

    return on_iteration_end


def _combine_callbacks(*callbacks):
    """Compose optional `on_iteration_end` callbacks into one, dropping any
    `None`s; returns `None` if nothing is active.
    """
    active = [cb for cb in callbacks if cb is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def combined(entry: DatasetStepLogEntry) -> None:
        for cb in active:
            cb(entry)

    return combined


def _make_validation_generator(example_index: int, device: str = "cuda") -> torch.Generator:
    """Fixed per-example seed, freshly built (never advanced/reused) at
    every validation point -- never the training rollout generator.
    """
    return torch.Generator(device=device).manual_seed(VALIDATION_SEED_BASE + example_index)


def _horizontal_chain_image(images: list[PIL.Image.Image]) -> PIL.Image.Image:
    """Paste `images` left-to-right at their native resolution -- no
    resizing or recompression (matches the separately saved full-res files).
    """
    total_width = sum(img.width for img in images)
    max_height = max(img.height for img in images)
    chain = PIL.Image.new("RGB", (total_width, max_height))
    x = 0
    for img in images:
        chain.paste(img, (x, 0))
        x += img.width
    return chain


def _append_preservation_jsonl(path: Path, rows: list[dict]) -> None:
    """Append one JSON object per row to `path` (fine-grained record: one
    row per validation point x no-op example x edit index). Never
    overwrites -- every validation point's rows accumulate across the run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


_PRESERVATION_METRIC_KEYS = (("clip_similarity", "clip"), ("lpips", "lpips"), ("ssim", "ssim"))


def _preservation_wandb_summary(rows: list[dict]) -> dict:
    """Aggregate fine-grained preservation `rows` (from ONE validation
    point, across every no-op example) into W&B scalars: the mean across
    no-op examples at EVERY edit index (`preservation/{clip,lpips,ssim}/
    edit_XX`, including `edit_00` -- original vs. itself, the CLIP~=1/
    LPIPS~=0/SSIM~=1 sanity check), plus a `mean_over_edits` and
    `final_edit` summary computed over edit indices >= 1 only (edit 0 is
    the trivial sanity check and would flatter those two numbers).
    """
    by_edit_index: dict[int, list[dict]] = {}
    for row in rows:
        by_edit_index.setdefault(row["edit_index"], []).append(row)
    max_edit_index = max(by_edit_index)

    summary: dict[str, float] = {}
    for edit_index, edit_rows in sorted(by_edit_index.items()):
        for metric_key, wandb_key in _PRESERVATION_METRIC_KEYS:
            summary[f"preservation/{wandb_key}/edit_{edit_index:02d}"] = (
                sum(row[metric_key] for row in edit_rows) / len(edit_rows)
            )

    non_baseline_rows = [row for row in rows if row["edit_index"] >= 1]
    final_rows = by_edit_index[max_edit_index]
    for metric_key, wandb_key in _PRESERVATION_METRIC_KEYS:
        if non_baseline_rows:
            summary[f"preservation/{wandb_key}/mean_over_edits"] = (
                sum(row[metric_key] for row in non_baseline_rows) / len(non_baseline_rows)
            )
        summary[f"preservation/{wandb_key}/final_edit"] = (
            sum(row[metric_key] for row in final_rows) / len(final_rows)
        )
    return summary


def run_validation(
    generator_pipe,
    validation_dataset: EditManifestDataset,
    generator_updates: int,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 4,
    wandb_run=None,
    wandb_module=None,
    iteration: int | None = None,
    rollout_fn=run_multi_edit_rollout,
    device: str = "cuda",
    preservation_models: PreservationModels | None = None,
) -> None:
    """Run every fixed chain in `validation_dataset` through the CURRENT
    generator, sequentially (one example at a time, to keep peak memory
    low). Puts the generator transformer in eval mode for the duration and
    restores its prior mode afterward, even on failure. Saves every
    full-resolution decoded image plus a native-resolution `chain.png`
    preview per example; uploads only `chain.png` to W&B (if enabled), at
    `step=iteration` -- the same step the scalar metrics for this iteration
    were logged at, so the image never overwrites or drops them.

    Preservation metrics (`preservation_models`, `None` unless the
    validation set contains a "no-op" example -- see
    `editing_dmd.dataset.VALID_ENTRY_TYPES`): for every example whose
    `sample.type == "no-op"`, CLIP/LPIPS/SSIM are computed between the
    ORIGINAL image and every step of the already-decoded chain (edit index
    0 = original vs. itself, a sanity check; 1..N = each successive edit),
    reusing this function's own rollout output -- no extra generation.
    `preservation_models.on_device(device)` is entered once for the whole
    call (not per example), so weights spend the least possible time off
    CPU. Fine-grained rows go to
    `<output_dir>/validation/preservation_metrics.jsonl` (append-only).
    The per-edit-index/aggregate summary is merged into the LAST example's
    existing W&B log call rather than issued as a separate `wandb_run.log`
    at the same step, to avoid any same-step multi-commit ambiguity.
    """
    was_training = generator_pipe.transformer.training
    generator_pipe.transformer.eval()
    try:
        validation_dir = Path(output_dir) / "validation" / f"generator_update_{generator_updates:04d}"
        preservation_rows: list[dict] = []
        preservation_context = (
            preservation_models.on_device(device) if preservation_models is not None else contextlib.nullcontext()
        )
        with preservation_context:
            for example_index in range(len(validation_dataset)):
                sample = validation_dataset[example_index]
                example_dir = validation_dir / f"example_{example_index + 1:02d}"
                example_dir.mkdir(parents=True, exist_ok=True)

                example_generator = _make_validation_generator(example_index, device=device)
                results = rollout_fn(
                    generator_pipe, sample.image, sample.instructions,
                    num_inference_steps=num_inference_steps, generator=example_generator, decode_all=True,
                )

                sample.image.save(example_dir / "original.png")
                chain_images = [sample.image]
                for i, result in enumerate(results, start=1):
                    result.image.save(example_dir / f"edit_{i:02d}.png")
                    chain_images.append(result.image)

                chain_image = _horizontal_chain_image(chain_images)
                chain_image.save(example_dir / "chain.png")

                if preservation_models is not None and sample.type == "no-op":
                    for edit_index, edited_image in enumerate(chain_images):
                        # Fibo renders at its native ~1 MP whatever the input size (Klein keeps
                        # the input size), so compare against the original at the output's size.
                        reference = sample.image
                        if reference.size != edited_image.size:
                            reference = reference.resize(edited_image.size, PIL.Image.LANCZOS)
                        metrics = compute_preservation_metrics(preservation_models, reference, edited_image)
                        preservation_rows.append({
                            "generator_updates": generator_updates,
                            "iteration": iteration,
                            "example_index": example_index,
                            "edit_index": edit_index,
                            **metrics,
                        })

                if wandb_run is not None:
                    caption = " -> ".join(sample.instructions)
                    log_payload = {
                        f"validation/example_{example_index + 1:02d}": wandb_module.Image(chain_image, caption=caption),
                    }
                    if example_index == len(validation_dataset) - 1 and preservation_rows:
                        log_payload.update(_preservation_wandb_summary(preservation_rows))
                    wandb_run.log(log_payload, step=iteration)

        if preservation_rows:
            _append_preservation_jsonl(Path(output_dir) / "validation" / "preservation_metrics.jsonl", preservation_rows)
    finally:
        generator_pipe.transformer.train(was_training)


BASELINE_VALIDATION_MODES = (("no_roundtrip", False), ("vae_roundtrip", True))


def run_baseline_validation(
    generator_pipe,
    validation_dataset: EditManifestDataset,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 4,
    wandb_run=None,
    wandb_module=None,
    rollout_fn=run_multi_edit_rollout,
    device: str = "cuda",
) -> None:
    """One-time pre-training baseline: run every fixed chain in
    `validation_dataset` through `generator_pipe` exactly as loaded from
    `--generator-model` -- call this BEFORE `attach_lora` ever touches it, so
    it is a true no-LoRA baseline rather than relying on LoRA's zero-init
    behavior.

    Each example is run through `rollout_fn` twice, from the SAME
    per-example seed (`_make_validation_generator`, freshly recreated for
    each of the two runs so neither draw depends on run order):

      * "no_roundtrip" (`vae_roundtrip=False`): the same reference
        propagation used throughout training (EDITING_DMD_DESIGN.md section 6).
      * "vae_roundtrip" (`vae_roundtrip=True`): an explicit ablation, edit
        e>1 conditioned on edit (e-1)'s DECODED image instead -- comparison
        only, never used for training or later validation points.

    Output layout mirrors `run_validation`'s, under
    `<output_dir>/validation/baseline_no_lora/<mode>/example_XX/`. Puts the
    generator transformer in eval mode for the duration and restores its
    prior mode afterward, even on failure. Logs both chains to W&B (if
    enabled) at `step=0`, under keys distinct from every later validation
    point (`validation/example_XX`) and from each other.
    """
    was_training = generator_pipe.transformer.training
    generator_pipe.transformer.eval()
    try:
        baseline_dir = Path(output_dir) / "validation" / "baseline_no_lora"
        for mode, vae_roundtrip in BASELINE_VALIDATION_MODES:
            mode_dir = baseline_dir / mode
            for example_index in range(len(validation_dataset)):
                sample = validation_dataset[example_index]
                example_dir = mode_dir / f"example_{example_index + 1:02d}"
                example_dir.mkdir(parents=True, exist_ok=True)

                example_generator = _make_validation_generator(example_index, device=device)
                results = rollout_fn(
                    generator_pipe, sample.image, sample.instructions,
                    num_inference_steps=num_inference_steps, generator=example_generator,
                    decode_all=True, vae_roundtrip=vae_roundtrip,
                )

                sample.image.save(example_dir / "original.png")
                chain_images = [sample.image]
                for i, result in enumerate(results, start=1):
                    result.image.save(example_dir / f"edit_{i:02d}.png")
                    chain_images.append(result.image)

                chain_image = _horizontal_chain_image(chain_images)
                chain_image.save(example_dir / "chain.png")

                if wandb_run is not None:
                    caption = " -> ".join(sample.instructions)
                    wandb_run.log(
                        {
                            f"validation/baseline_no_lora/{mode}/example_{example_index + 1:02d}":
                                wandb_module.Image(chain_image, caption=caption),
                        },
                        step=0,
                    )
    finally:
        generator_pipe.transformer.train(was_training)


def make_validation_callback(
    generator_pipe,
    validation_dataset: EditManifestDataset,
    milestones,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 4,
    wandb_run=None,
    wandb_module=None,
    rollout_fn=run_multi_edit_rollout,
    device: str = "cuda",
    preservation_models: PreservationModels | None = None,
):
    """Build an `on_iteration_end` callback that runs `run_validation` the
    moment `entry.generator_updates` first reaches one of `milestones` --
    gated on `entry.generator_updated` exactly like
    `make_generator_update_checkpoint_callback`, so a fake-only iteration can
    never trigger validation.
    """
    milestone_set = set(milestones)

    def on_iteration_end(entry: DatasetStepLogEntry) -> None:
        if not entry.generator_updated or entry.generator_updates not in milestone_set:
            return
        run_validation(
            generator_pipe, validation_dataset, entry.generator_updates, output_dir,
            num_inference_steps=num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
            iteration=entry.iteration, rollout_fn=rollout_fn, device=device,
            preservation_models=preservation_models,
        )

    return on_iteration_end


def refuse_rollout_ablations(args: argparse.Namespace, trainer: str) -> None:
    """For trainers with their own training loop (ablations/anchor_conditioning, ablations/local_score_conditioning):
    the rollout ablation flags are implemented by this script's loop only, so refuse them rather than record them in
    config.json and silently train without them."""
    given = [flag for flag, on in (("--vae-roundtrip", getattr(args, "vae_roundtrip", False)),
                                   ("--score-history", getattr(args, "score_history", "i0") != "i0"),
                                   ("--student-refs", getattr(args, "student_refs", "prev") != "prev")) if on]
    if given:
        raise ValueError(f"{trainer} does not implement {', '.join(given)}; use scripts/train_editing_dmd.py")


def validation_rollout_fn(args: argparse.Namespace):
    """The inference rollout validation uses: the default one, or (--student-refs anchor) the same
    multi-reference conditioning the generator is trained with (editing_dmd.multiref)."""
    if getattr(args, "student_refs", "prev") == "prev":
        return run_multi_edit_rollout
    from editing_dmd.multiref import rollout_fn_for
    return rollout_fn_for(args.student_refs)


def run_training(
    args: argparse.Namespace,
    dataset,
    generator_pipe, fake_score_pipe, real_score_pipe,
    generator_optimizer, fake_score_optimizer,
    rollout_generator,
    output_dir: str | Path,
    on_iteration_end=None,
    start_iteration: int = 0,
    run_state_fn=None,
):
    """Forward the resolved schedule/seed/clipping/logging/checkpoint
    settings into `run_dataset_training_loop`, unchanged; `on_iteration_end`
    (the optional W&B callback) is forwarded as-is. `start_iteration > 0`
    (a resume) runs only the remaining `args.num_iterations - start_iteration`
    iterations; the loop advances the draw order past the ones already done.
    Periodic `--save-every` checkpoints store `run_state_fn()` (`main`'s
    `make_run_state_fn`, shared with the milestone and final checkpoints)."""
    return run_dataset_training_loop(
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
        score_prompt_mode=args.score_prompt_mode,
        checkpoint_run_state=run_state_fn,
        vae_roundtrip=getattr(args, "vae_roundtrip", False),
        score_history=getattr(args, "score_history", "i0"),
        student_refs=getattr(args, "student_refs", "prev"),
    )


def save_final_checkpoint(
    output_dir: str | Path,
    num_iterations: int,
    start_iteration: int,
    generator_pipe, fake_score_pipe,
    generator_optimizer, fake_score_optimizer,
    run_state: dict | None = None,
) -> Path | None:
    """Save `checkpoints/final.pt` at the last completed absolute iteration
    index. `num_iterations=0` ran no iterations at all, so no step index is
    valid -- skip with an explicit message rather than writing a misleading
    checkpoint.
    """
    if num_iterations == 0:
        print("num_iterations=0: no training iterations ran; skipping final checkpoint")
        return None
    final_step = start_iteration + num_iterations - 1
    final_path = Path(output_dir) / "checkpoints" / "final.pt"
    save_checkpoint(
        final_path, final_step, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
        run_state=run_state,
    )
    print(f"saved final checkpoint: {final_path} (step={final_step})")
    return final_path


# --- resume ------------------------------------------------------------------

# Settings a --resume-from continuation may change freely: where output goes,
# what gets saved, validated and logged, and the resume flags themselves.
# Every OTHER setting must equal the original run's unless it is named in
# --resume-allow-change -- including any flag added later, so a new arm's
# switch can never silently drop on resume.
RESUME_MAY_CHANGE = frozenset({
    "output_dir", "num_iterations", "rollout_seed", "save_every", "save_generator_updates",
    "validation_manifest", "validation_num_edits", "validation_generator_updates", "baseline_validation",
    "wandb_project", "wandb_entity", "wandb_run_name", "wandb_mode",
    "resume_from", "resume_allow_change", "resume_ignore_mismatch", "resume_move_later", "resume_check_validation",
})
# Inherited from the checkpoint's optimizer param groups when the command line
# omits them; given explicitly and different, they are a change like any other.
_OPTIMIZER_SETTINGS = ("generator_lr", "fake_score_lr", "weight_decay")
_MODEL_SETTINGS = ("generator_model", "fake_score_model", "real_score_model")
DEFAULT_TRAINER = "train_editing_dmd"


def _allowed_changes(args: argparse.Namespace) -> set[str]:
    return {key.lstrip("-").replace("-", "_") for key in (args.resume_allow_change or ())}


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_run_state_fn(args: argparse.Namespace, rollout_generator, *, manifest_sha256: str, trainer: str = DEFAULT_TRAINER):
    """The zero-argument callable every checkpoint save point calls for its
    `run_state`: this run's resolved settings (all of `vars(args)`), which
    entrypoint trained it, the sha256 of the manifest the dataset read
    (hashed by the caller at startup, so a later edit to the file cannot be
    recorded as what this run trained on) and, captured at save time, every
    random stream (`capture_rng_state`).
    """
    settings = dict(vars(args))

    def run_state() -> dict:
        return {
            "settings": settings, "trainer": trainer, "manifest_sha256": manifest_sha256,
            "rng": capture_rng_state(rollout_generator),
        }

    return run_state


@dataclass
class ResumeState:
    """What `prepare_resume` read from `--resume-from`, before any model loads."""

    path: str
    checkpoint: dict | None  # the whole checkpoint, read once; dropped by restore_resume
    step: int
    start_iteration: int
    generator_updates: int
    rng_state: dict | None  # None for a checkpoint saved before run_state existed
    reference: str | None  # where the original run's settings were read from
    same_run_dir: bool  # the checkpoint is <output_dir>/checkpoints/<file>
    changes: dict  # differences from the original run named in --resume-allow-change
    ignored: dict  # differences let through by --resume-ignore-mismatch
    inherited: dict  # optimizer settings taken from the checkpoint because the CLI omitted them
    explicit_weight_decay: bool
    moved: dict  # what was moved into superseded_after_step_<step>/ (`_set_aside_later_results`)

    def config_fields(self) -> dict:
        return {
            "resume_step": self.step,
            "resume_start_iteration": self.start_iteration,
            "resume_generator_updates": self.generator_updates,
            "resume_reference": self.reference,
            "resume_changes": self.changes,
            "resume_mismatches_ignored": self.ignored,
            "resume_inherited": self.inherited,
            "resume_moved": self.moved,
            "resume_rng_restored": self.rng_state is not None,
        }


def _run_dir_of(checkpoint_path: str | Path) -> Path:
    """`<run>` for `<run>/checkpoints/<file>.pt`. Made absolute WITHOUT
    following symlinks: a checkpoint fetched with `hf_hub_download` is a
    symlink into the cache's blobs/, and the run's config.json sits next to
    the link, not the blob."""
    return Path(os.path.abspath(checkpoint_path)).parent.parent


def _resume_reference(checkpoint: dict, checkpoint_path: str) -> tuple[dict | None, str | None, str | None, str | None, str | None]:
    """The original run's (settings, trainer, manifest sha256, git commit,
    where they came from): the checkpoint's own `run_state`, else the
    `config.json` of the run directory holding it, else all `None`."""
    run_state = checkpoint.get("run_state")
    if run_state is not None:
        return (
            run_state["settings"], run_state.get("trainer", DEFAULT_TRAINER), run_state.get("manifest_sha256"),
            None, "checkpoint run_state",
        )
    config_path = _run_dir_of(checkpoint_path) / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        return config, config.get("trainer", DEFAULT_TRAINER), None, config.get("git_commit"), str(config_path)
    return None, None, None, None, None


_HF_SNAPSHOT_PATH = re.compile(r"models--([^/]+)--([^/]+)/snapshots/([^/]+)")


def _model_identity(value: str) -> tuple[str, str | None]:
    """(identity, snapshot revision or None) for a `--*-model` value.
    Launchers pass a repo id or a path into an HF-cache snapshot whose cache
    root is per job (weights download node-local), so a snapshot path is
    identified by its `org/name` and revision, never by the path. Any other
    local directory (a fine-tune, a merged model) is identified by its full
    absolute path, so it never matches a hub model that shares its name."""
    match = _HF_SNAPSHOT_PATH.search(value)
    if match:
        return f"{match.group(1)}/{match.group(2)}", match.group(3)
    if os.path.isabs(value) or value.startswith(".") or Path(value).exists():
        return f"path:{os.path.abspath(value)}", None
    return value, None


def _same_model(original: str, current: str) -> bool:
    """Same identity, and the same snapshot revision when both name one."""
    (identity, revision), (current_identity, current_revision) = _model_identity(original), _model_identity(current)
    return identity == current_identity and (
        revision is None or current_revision is None or revision == current_revision
    )


def _repo_path(path: str) -> tuple[str, str] | None:
    """(repo top level, `path` relative to it) for a file inside a git work tree."""
    file = Path(path).resolve()
    try:
        top = subprocess.run(
            ["git", "-C", str(file.parent), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return top, file.relative_to(Path(top).resolve()).as_posix()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _git_blob_sha256(path: str, commit: str | None, *, original: str | None = None) -> str | None:
    """sha256 of `path` as committed at `commit` in the git repo holding it;
    `None` when that cannot be read (no commit, path gone, not tracked).
    With `original`, `path` is a file of THIS checkout looked up only if
    `original` (the run's recorded manifest, e.g. in another user's clone)
    ends with the same repo-relative path."""
    if not commit:
        return None
    located = _repo_path(path)
    if located is None:
        return None
    top, relative = located
    if original is not None and not Path(original).as_posix().endswith("/" + relative):
        return None
    try:
        blob = subprocess.run(
            ["git", "-C", top, "show", f"{commit}:{relative}"], capture_output=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return hashlib.sha256(blob).hexdigest()


def _manifest_difference(
    original: str, original_sha256: str | None, original_commit: str | None, current: str,
) -> dict | None:
    """`None` when `current` has the content the original run trained on:
    its sha256 from `run_state`, or for an older checkpoint the original path
    as committed at the original run's `git_commit` -- read from the clone it
    was in, else from this checkout at the same repo-relative path (a run
    trained in another clone, e.g. the paper models). A path comparison alone
    would pass a manifest edited in place. Unknown content is a difference."""
    expected = (original_sha256 or _git_blob_sha256(original, original_commit)
                or _git_blob_sha256(current, original_commit, original=original))
    if expected is None:
        return {"original": original, "now": current, "note": "the original content is not recorded"}
    if expected != _file_sha256(current):
        return {"original": original, "now": current, "note": "content differs"}
    return None


def _checkpoint_optimizer_settings(checkpoint: dict) -> dict:
    generator_group = checkpoint["generator_optimizer_state_dict"]["param_groups"][0]
    fake_score_group = checkpoint["fake_score_optimizer_state_dict"]["param_groups"][0]
    return {
        "generator_lr": generator_group["lr"],
        "fake_score_lr": fake_score_group["lr"],
        "weight_decay": generator_group["weight_decay"],
    }


def _checkpoint_step(path: Path) -> int:
    # mmap: reads the pickle, not the tensors
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["step"]


def _later_results(output_dir: Path, resume_path: str, step: int, generator_updates: int) -> list[Path]:
    """Checkpoints and validation milestones in `output_dir` past the resume
    point -- a resume would overwrite them."""
    later = []
    for path in sorted((output_dir / "checkpoints").glob("*.pt")):
        match = re.fullmatch(r"generator_update_(\d+)\.pt|step_(\d+)\.pt|final\.pt", path.name)
        if match is None or os.path.abspath(path) == os.path.abspath(resume_path):
            continue
        if match.group(1) is not None:
            beyond = int(match.group(1)) > generator_updates
        elif match.group(2) is not None:
            beyond = int(match.group(2)) > step
        else:
            beyond = _checkpoint_step(path) > step
        if beyond:
            later.append(path)
    for path in sorted((output_dir / "validation").glob("generator_update_*")):
        match = re.fullmatch(r"generator_update_(\d+)", path.name)
        if match and path.is_dir() and int(match.group(1)) > generator_updates:
            later.append(path)
    return later


# The append-only logs, and which field places a row before or after the
# resume point (compared with the checkpoint's step / generator-update count).
_RESUME_LOGS = (("train_log.jsonl", "iteration", "step"), ("validation/preservation_metrics.jsonl", "generator_updates", "updates"))


def _set_aside_later_results(output_dir: Path, step: int, generator_updates: int, later: list[Path]) -> dict:
    """Move `later` (`_later_results`) and the append-only log rows past the
    resume point into `<output_dir>/superseded_after_step_<step>/`, keeping
    their relative paths -- nothing is deleted. The rows come from iterations
    the interrupted job ran after its last checkpoint; left in place, the
    resume would log the same iterations a second time."""
    limits = {"step": step, "updates": generator_updates}
    row_moves = []
    for relative, field, limit in _RESUME_LOGS:
        path = output_dir / relative
        if not path.is_file():
            continue
        keep, past = [], []
        for line in path.read_text().splitlines():
            if line.strip():
                (past if json.loads(line)[field] > limits[limit] else keep).append(line)
        if past:
            row_moves.append((relative, path, keep, past))
    if not later and not row_moves:
        return {}

    aside = output_dir / f"superseded_after_step_{step:06d}"
    suffix = 1
    while aside.exists():
        suffix += 1
        aside = output_dir / f"superseded_after_step_{step:06d}_{suffix}"
    moved = {"to": aside.name, "paths": [], "rows": {}}
    for path in later:
        target = aside / path.relative_to(output_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        moved["paths"].append(str(path.relative_to(output_dir)))
    for relative, path, keep, past in row_moves:
        target = aside / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(line + "\n" for line in past))
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text("".join(line + "\n" for line in keep))
        os.replace(tmp_path, path)
        moved["rows"][relative] = len(past)
    return moved


def prepare_resume(
    args: argparse.Namespace, argv: list[str] | None = None, *, trainer: str = DEFAULT_TRAINER,
) -> ResumeState | None:
    """Read `--resume-from` once, before any dataset image or model loads,
    and check the continuation (`None` for a fresh run):

      * `--num-iterations` (the total) must go past the checkpoint.
      * `--generator-lr`/`--fake-score-lr`/`--weight-decay` left off the
        command line (`argv`) take the checkpoint's values -- written back
        into `args`, so the config records what actually trains.
      * Every other setting outside `RESUME_MAY_CHANGE`, and the training
        entrypoint (`trainer`), must equal the original run's
        (`_resume_reference`); a missing key there is compared with its
        default. Differences named in `--resume-allow-change` are recorded,
        any other is an error unless `--resume-ignore-mismatch`.
      * Results in `--output-dir` past the checkpoint are refused unless
        `--resume-move-later`; log rows past it are always set aside
        (`_set_aside_later_results`).
    """
    if args.resume_from is None:
        return None
    checkpoint = read_checkpoint(args.resume_from, map_location="cpu")
    step = checkpoint["step"]
    _require(
        "num_iterations", args.num_iterations > step + 1,
        f"must exceed the resumed checkpoint's next iteration {step + 1}, got {args.num_iterations}",
    )

    explicit = explicit_settings(argv)
    differences, inherited = {}, {}
    for key, saved in _checkpoint_optimizer_settings(checkpoint).items():
        now = getattr(args, key)
        if key not in explicit:
            if now != saved:
                inherited[key] = saved
            setattr(args, key, saved)
        elif now != saved:
            differences[key] = {"original": saved, "now": now}

    original, original_trainer, manifest_sha256, git_commit, reference = _resume_reference(checkpoint, args.resume_from)
    if original is None:
        differences["unchecked"] = {"note": "the checkpoint has no run_state and its run directory has no config.json"}
    else:
        defaults = build_parser()
        for key, now in sorted(vars(args).items()):
            if key in RESUME_MAY_CHANGE or key in _OPTIMIZER_SETTINGS:
                continue
            was = original.get(key, defaults.get_default(key))
            if key == "manifest":
                difference = _manifest_difference(was, manifest_sha256, git_commit, now)
            elif key in _MODEL_SETTINGS:
                difference = None if _same_model(was, now) else {"original": was, "now": now}
            else:
                difference = None if was == now else {"original": was, "now": now}
            if difference is not None:
                differences[key] = difference
        if original_trainer != trainer:
            differences["trainer"] = {"original": original_trainer, "now": trainer}

    allowed = _allowed_changes(args)
    changes = {key: value for key, value in differences.items() if key in allowed}
    blocking = {key: value for key, value in differences.items() if key not in allowed}
    if blocking and not args.resume_ignore_mismatch:
        raise ValueError(
            f"--resume-from {args.resume_from}: this continuation differs from the original run "
            f"(checked against {reference or 'nothing'}): {blocking}. Repeat the original run's flags, name "
            "deliberate changes with --resume-allow-change SETTING, or pass --resume-ignore-mismatch."
        )

    generator_updates = generator_updates_through(
        step, fake_score_warmup_steps=args.fake_score_warmup_steps, generator_update_every=args.generator_update_every,
    )
    output_dir = Path(args.output_dir)
    later = _later_results(output_dir, args.resume_from, step, generator_updates)
    if later and not args.resume_move_later:
        names = [str(path.relative_to(output_dir)) for path in later]
        raise ValueError(
            f"--output-dir {output_dir} already holds {len(later)} results past this checkpoint "
            f"(step {step}, generator_updates {generator_updates}): {names[:5]}. Resuming would overwrite them. "
            "Resume from the latest checkpoint, use a new --output-dir, or pass --resume-move-later to move "
            f"them into superseded_after_step_{step:06d}/."
        )
    moved = _set_aside_later_results(output_dir, step, generator_updates, later)

    run_state = checkpoint.get("run_state")
    return ResumeState(
        path=args.resume_from,
        checkpoint=checkpoint,
        step=step,
        start_iteration=step + 1,
        generator_updates=generator_updates,
        rng_state=run_state.get("rng") if run_state is not None else None,
        reference=reference,
        same_run_dir=_run_dir_of(args.resume_from) == Path(os.path.abspath(output_dir)),
        changes=changes,
        ignored=blocking,
        inherited=inherited,
        explicit_weight_decay="weight_decay" in explicit,
        moved=moved,
    )


def run_config_filename(output_dir: str | Path, resume: ResumeState | None) -> str:
    """`config.json`, unless a resume writes into a directory that already
    has one -- the original run's record, which is kept."""
    if resume is not None and (Path(output_dir) / "config.json").exists():
        return f"config_resume_{resume.start_iteration:06d}.json"
    return "config.json"


def restore_resume(
    resume: ResumeState,
    args: argparse.Namespace,
    generator_pipe, fake_score_pipe,
    generator_optimizer, fake_score_optimizer,
) -> LoadedCheckpoint:
    """Load the checkpoint `prepare_resume` read onto the pipes/optimizers
    (strictly -- see `editing_dmd.checkpointing.load_lora_state_dict`).
    `Optimizer.load_state_dict` restores the checkpoint's hyperparameters;
    the learning rates are then set from `args` (which `prepare_resume` set
    to the checkpoint's own unless the CLI gave them), and weight decay only
    when the CLI gave it. Drops the checkpoint dict to free host memory.
    """
    loaded = restore_checkpoint(
        resume.checkpoint, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
    )
    resume.checkpoint = None
    for optimizer, lr in ((generator_optimizer, args.generator_lr), (fake_score_optimizer, args.fake_score_lr)):
        for group in optimizer.param_groups:
            group["lr"] = lr
            if resume.explicit_weight_decay:
                group["weight_decay"] = args.weight_decay
    if len(fake_score_optimizer.param_groups) > 1:  # the STAC group trains at its own multiple (make_optimizers)
        fake_score_optimizer.param_groups[1]["lr"] = args.fake_score_lr * args.fake_stac_lr_mult
    print(
        f"resumed from {resume.path}: step={loaded.step} generator_updates={resume.generator_updates}; "
        f"continuing at iteration {resume.start_iteration} of {args.num_iterations}"
    )
    for key, value in resume.inherited.items():
        print(f"  {key}={value}: the checkpoint's, as the command line did not give it")
    for key, change in resume.changes.items():
        print(f"  {key}: {change} (--resume-allow-change)")
    if resume.ignored:
        print(f"  WARNING: --resume-ignore-mismatch: {resume.ignored}")
    if resume.moved:
        print(f"  moved results past the checkpoint into {resume.moved['to']}/: {resume.moved}")
    return loaded


def restore_resume_rng(resume: ResumeState, rollout_generator) -> None:
    """Continue the checkpoint's random streams; call right before training,
    after anything else that might draw. A checkpoint saved without them
    leaves the streams seeded from `--rollout-seed`."""
    if resume.rng_state is None:
        print("  checkpoint has no RNG state: random streams restart from --rollout-seed")
        return
    restore_rng_state(resume.rng_state, rollout_generator)


def finish_resume_milestone(
    resume: ResumeState,
    args: argparse.Namespace,
    generator_pipe,
    validation_dataset: EditManifestDataset | None,
    output_dir: str | Path,
    *,
    validation_num_edits: int,
    wandb_run=None,
    wandb_module=None,
    preservation_models: PreservationModels | None = None,
    rollout_fn=run_multi_edit_rollout,
) -> bool:
    """Render the checkpoint's own validation milestone into `validation/` if
    the interrupted job did not finish it. A milestone checkpoint is saved
    BEFORE that milestone's validation runs, so a job killed in between
    leaves `validation/generator_update_NNNN` partial or missing -- and the
    resume starts after it. Only for a resume into the checkpoint's own run
    directory, from the iteration that reached the milestone. Returns
    whether it rendered.
    """
    updates = resume.generator_updates
    if (
        validation_dataset is None or not resume.same_run_dir or updates == 0
        or updates not in args.validation_generator_updates
        or generator_updates_through(
            resume.step - 1,
            fake_score_warmup_steps=args.fake_score_warmup_steps, generator_update_every=args.generator_update_every,
        ) == updates
    ):
        return False
    milestone_dir = Path(output_dir) / "validation" / f"generator_update_{updates:04d}"
    complete = all(
        (milestone_dir / f"example_{i + 1:02d}" / f"edit_{validation_num_edits:02d}.png").is_file()
        for i in range(len(validation_dataset))
    )
    rows_path = Path(output_dir) / "validation" / "preservation_metrics.jsonl"
    if complete and preservation_models is not None:
        complete = rows_path.is_file() and any(
            json.loads(line)["generator_updates"] == updates for line in rows_path.read_text().splitlines() if line.strip()
        )
    if complete:
        return False
    print(f"milestone generator_updates={updates} was not finished by the interrupted run: rendering it...")
    run_validation(
        generator_pipe, validation_dataset, updates, output_dir,
        num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
        iteration=resume.step, rollout_fn=rollout_fn, preservation_models=preservation_models,
    )
    return True


def run_resume_check_validation(
    resume: ResumeState,
    generator_pipe,
    validation_dataset: EditManifestDataset,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 4,
    wandb_run=None,
    wandb_module=None,
    preservation_models: PreservationModels | None = None,
    rollout_fn=run_multi_edit_rollout,
) -> None:
    """`--resume-check-validation`: re-render the checkpoint's own milestone
    under `<output_dir>/resume_check/`, never over the original run's
    `validation/` images or into its `preservation_metrics.jsonl`. Skipped
    for a checkpoint taken before the first generator update: that point is
    the original run's generator_updates=0 baseline.
    """
    if resume.generator_updates == 0:
        print("resume-check validation skipped: the checkpoint predates the first generator update")
        return
    print(f"running resume-check validation at generator_updates={resume.generator_updates}...")
    run_validation(
        generator_pipe, validation_dataset, resume.generator_updates, Path(output_dir) / "resume_check",
        num_inference_steps=num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
        iteration=resume.step, rollout_fn=rollout_fn, preservation_models=preservation_models,
    )


def main(argv: list[str] | None = None, *, trainer: str = DEFAULT_TRAINER) -> None:
    """`trainer` names the entrypoint (`train_local` reuses this function)
    in config.json and every checkpoint's `run_state`."""
    args = parse_args(argv)
    validate_args(args)
    resume = prepare_resume(args, argv, trainer=trainer)

    dataset = build_dataset(args.manifest, args.num_edits, score_prompt_mode=args.score_prompt_mode)
    manifest_sha256 = _file_sha256(args.manifest)
    validation_num_edits = args.validation_num_edits if args.validation_num_edits is not None else args.num_edits
    validation_dataset = build_validation_dataset(args.validation_manifest, validation_num_edits)

    # has_noop_examples gates BOTH loading the (otherwise unused) CLIP/LPIPS
    # weights and the generator_updates=0 baseline validation below -- a
    # validation manifest with no "no-op" entries must never load these
    # models or add an extra full validation pass.
    has_noop_examples = validation_dataset is not None and any(
        validation_dataset[i].type == "no-op" for i in range(len(validation_dataset))
    )
    preservation_models = load_preservation_models() if has_noop_examples else None

    # A fresh run starts at iteration 0; --resume-from continues right after
    # the checkpoint's absolute iteration (its `step`), so the
    # generator_updates=0 baseline below stays gated to fresh runs only.
    start_iteration = resume.start_iteration if resume is not None else 0

    output_dir = Path(args.output_dir)
    dtype = torch.bfloat16

    config = build_config(args, dtype, GENERATOR_BETAS, FAKE_SCORE_BETAS)
    config["trainer"] = trainer
    if resume is not None:
        config.update(resume.config_fields())
    save_config(output_dir, config, filename=run_config_filename(output_dir, resume))
    print_startup_summary(args, dtype)
    print(f"data_seed={args.data_seed} rollout_seed={args.rollout_seed}")

    seed_everything(args.rollout_seed)
    _require_cuda()

    wandb_run, wandb_module = maybe_start_wandb(args, config, output_dir)
    try:
        # Klein keeps load_pipes' default pipeline class (call unchanged).
        family_kwargs = {"pipeline_cls": pipeline_class_for(args.model_family)} if args.model_family != "klein" else {}
        generator_pipe, fake_score_pipe, real_score_pipe = load_pipes(
            args.generator_model, args.fake_score_model, args.real_score_model, device="cuda", dtype=dtype,
            **family_kwargs,
        )

        if args.baseline_validation and validation_dataset is not None:
            # Must run BEFORE setup_trainability/attach_lora below -- this is
            # only a true no-LoRA baseline while generator_pipe.transformer
            # is still the plain pretrained model.
            print("running pre-training no-LoRA baseline validation...")
            run_baseline_validation(
                generator_pipe, validation_dataset, output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
            )
            print("baseline validation complete")

        lora_settings = LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
        setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings)
        if args.fake_stac_conditions:  # BEFORE make_optimizers (own param group at --fake-stac-lr-mult x fake LR)
            from editing_dmd.stac_conditioning import attach_stac
            stac = attach_stac(fake_score_pipe.transformer, args.fake_stac_conditions, num_tokens=args.fake_stac_num_tokens)
            print(f"fake-score STAC: conditions={stac.conditions} tokens/condition={stac.num_tokens} "
                  f"params={sum(p.numel() for p in stac.parameters())} lr={args.fake_score_lr * args.fake_stac_lr_mult}")
        print_and_assert_trainable_summary(generator_pipe, fake_score_pipe, real_score_pipe)

        if has_noop_examples and start_iteration == 0:
            # One-time generator_updates=0 baseline: LoRA is zero-init right
            # after attach_lora, so this is the pretrained-generator's own
            # preservation behavior, through the exact same run_validation
            # path every later milestone uses (never the separate no-LoRA
            # --baseline-validation mechanism above). Gated on
            # start_iteration == 0 so a resumed run never repeats/mislabels
            # this point or duplicates its JSONL/W&B rows.
            print("running generator_updates=0 preservation baseline validation...")
            run_validation(
                generator_pipe, validation_dataset, generator_updates=0, output_dir=output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                iteration=0, preservation_models=preservation_models, rollout_fn=validation_rollout_fn(args),
            )
            print("generator_updates=0 baseline complete")

        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe,
            generator_lr=args.generator_lr, fake_score_lr=args.fake_score_lr,
            generator_betas=GENERATOR_BETAS, fake_score_betas=FAKE_SCORE_BETAS, weight_decay=args.weight_decay,
            fake_stac_lr_mult=args.fake_stac_lr_mult,
        )

        if resume is not None:
            restore_resume(resume, args, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)
            finish_resume_milestone(
                resume, args, generator_pipe, validation_dataset, output_dir,
                validation_num_edits=validation_num_edits, wandb_run=wandb_run, wandb_module=wandb_module,
                preservation_models=preservation_models, rollout_fn=validation_rollout_fn(args),
            )
            if args.resume_check_validation:
                run_resume_check_validation(
                    resume, generator_pipe, validation_dataset, output_dir,
                    num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                    preservation_models=preservation_models, rollout_fn=validation_rollout_fn(args),
                )

        rollout_generator = _make_rollout_generator(args.rollout_seed)
        run_state_fn = make_run_state_fn(args, rollout_generator, manifest_sha256=manifest_sha256, trainer=trainer)
        checkpoint_callback = make_generator_update_checkpoint_callback(
            args.save_generator_updates, Path(output_dir) / "checkpoints",
            generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
            run_state_fn=run_state_fn,
        )
        validation_callback = None
        if validation_dataset is not None:
            validation_callback = make_validation_callback(
                generator_pipe, validation_dataset, args.validation_generator_updates, output_dir,
                num_inference_steps=args.num_inference_steps, wandb_run=wandb_run, wandb_module=wandb_module,
                preservation_models=preservation_models, rollout_fn=validation_rollout_fn(args),
            )
        if resume is not None:
            restore_resume_rng(resume, rollout_generator)
        # wandb callback built LAST, immediately before run_training: model
        # loading, LoRA setup, optimizer creation, and rollout-generator
        # creation must all complete first, so the first logged
        # iteration_seconds measures the first training iteration, not setup.
        wandb_callback = make_wandb_callback(wandb_run) if wandb_run is not None else None
        on_iteration_end = _combine_callbacks(wandb_callback, checkpoint_callback, validation_callback)
        run_training(
            args, dataset, generator_pipe, fake_score_pipe, real_score_pipe,
            generator_optimizer, fake_score_optimizer, rollout_generator, output_dir,
            on_iteration_end=on_iteration_end, start_iteration=start_iteration, run_state_fn=run_state_fn,
        )

        save_final_checkpoint(
            output_dir, args.num_iterations - start_iteration, start_iteration=start_iteration,
            generator_pipe=generator_pipe, fake_score_pipe=fake_score_pipe,
            generator_optimizer=generator_optimizer, fake_score_optimizer=fake_score_optimizer,
            run_state=run_state_fn(),
        )
    finally:
        if wandb_module is not None:
            wandb_module.finish()


if __name__ == "__main__":
    main()
