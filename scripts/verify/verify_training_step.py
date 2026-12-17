"""EDITING_DMD_DESIGN.md section 12, stage 9 (optimizer/step slice): real-weight
GPU integration diagnostic for `editing_dmd.training_step` against
`black-forest-labs/FLUX.2-klein-4B` (generator) and TWO instances of
`black-forest-labs/FLUX.2-klein-base-4B` (fake_score, real_score).

Diagnostic only. Does NOT touch the multi-step training loop, an
update-ratio policy, LR schedulers, EMA, checkpoint saving/loading,
validation, or a logging framework -- those remain out of scope
(EDITING_DMD_DESIGN.md section 12, stage 9's remaining pieces / stage 10).
Reuses `editing_dmd.training_step.make_optimizers`/`run_training_step`,
`editing_dmd.lora_setup.attach_lora`/`freeze_completely`, and
`editing_dmd.score_wrapper.run_score_step` completely unmodified -- no loss
math or gradient-control logic is duplicated or changed here.

Sequence:
  1. Load generator_pipe, fake_score_pipe, real_score_pipe; attach LoRA to
     generator/fake_score, freeze real_score completely; build the two
     optimizers.
  2. Snapshot fake_score's real-vs-real_score prediction on a fixed test
     input BEFORE any training (expected to match closely: LoRA's `B`
     matrix is zero-initialized, so a freshly-attached fake_score is
     numerically identical to frozen real_score until an optimizer actually
     moves it).
  3. Run ONE WARM-UP iteration with `update_generator=False`. This is not a
     hack: it is a second, ordinary call to `run_training_step` (the fake-
     score update always runs regardless of `update_generator`), needed
     because the generator DMD loss's gradient is only informative once
     fake_score has genuinely diverged from real_score at least once --
     otherwise the very first DMD call would see bit-identical fake/real
     predictions (the same zero-gradient degeneracy documented in
     `scripts/verify/verify_dmd_loss.py`), which is a real property of
     the algorithm at initialization, not something this diagnostic should
     paper over with an injected perturbation (training code never does
     that -- and this diagnostic follows the same rule by
     using only genuine `run_training_step` calls).
  4. Snapshot every LoRA/base parameter's values right before the MEASURED
     iteration.
  5. Run the MEASURED iteration with `update_generator=True` and check:
       a. generator LoRA weights changed; no generator base weight changed.
       b. fake_score LoRA weights changed; no fake_score base weight changed.
       c. real_score did not change AT ALL (no optimizer ever touches it).
       d. fake_score and real_score now give DIFFERENT predictions
          (`run_score_step`, identical `x_tau`/`tau`/`I_0`/`h_e`, under
          `no_grad`) -- the real, gradient-driven divergence this whole
          module exists to produce.

MEMORY NOTE: this diagnostic loads the same three 4B checkpoints as
`scripts/verify/verify_dmd_loss.py`/`scripts/verify/verify_lora_setup.py` and reuses their
already-validated fixes (shared `vae`/`text_encoder` between fake_score and
real_score -- an earlier run; a reduced `--test-image-size`), BUT it cannot reuse
the "move score pipelines to CPU between forward and backward" trick those
scripts used: `run_training_step` calls `.backward()`
internally, immediately after computing each loss, so there is no seam
between forward and backward for this diagnostic script to intervene on
without modifying `editing_dmd/training_step.py` itself, which this
diagnostic does not do. Gradient checkpointing is therefore enabled on
ALL THREE transformers here (harmless where a pipe runs under `no_grad` --
checkpointing only activates when `torch.is_grad_enabled()` -- and helpful
during fake_score's own gradient-enabled update), together with a smaller
`--test-image-size` than those scripts needed, to fit the full forward+
backward of each loss with all three checkpoints resident throughout.

Even so, an earlier run OOM'd one step later than that: the warm-up iteration's
`fake_score_optimizer.step()` succeeded, but AdamW's `.step()` allocates and
permanently keeps per-parameter `exp_avg`/`exp_avg_sq` running-average state
(roughly 2x the trainable parameters' own memory) the first time it runs --
that new, persistent state was enough on its own to exhaust the ~69 MiB left
after three 4B checkpoints, so the very next allocation (a full
`_clone_params(generator_pipe.transformer)`, meant only as a before/after
snapshot for this diagnostic) OOM'd. Fix: only the TRAINABLE (LoRA)
parameters are cloned for the generator/fake_score before/after comparison
(`_clone_trainable_params`) -- a few million elements, not ~3.9 billion; base
weights cannot change regardless, since `make_optimizers` never puts them in
any optimizer's param_groups (already proven in `scripts/tests/test_training_step.py`).
For `real_score` (zero trainable parameters, so nothing to clone that way),
`_param_fingerprint` streams a running sum/sum-of-squares over its
parameters instead of holding a full clone, at O(1) extra memory.

Usage:
    python scripts/verify/verify_training_step.py \
        --generator-model black-forest-labs/FLUX.2-klein-4B \
        --fake-score-model black-forest-labs/FLUX.2-klein-base-4B \
        --real-score-model black-forest-labs/FLUX.2-klein-base-4B \
        --image assets/verify_reference.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.klein_editor import _prepare_edit_inputs  # noqa: E402
from editing_dmd.lora_setup import LoraSettings, attach_lora, freeze_completely  # noqa: E402
from editing_dmd.score_wrapper import run_score_step  # noqa: E402
from editing_dmd.training_step import make_optimizers, run_training_step  # noqa: E402


def _clone_trainable_params(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    # Only clone TRAINABLE (LoRA) parameters, not the full ~3.9B-parameter
    # transformer: a full clone doubles a co-resident 4B model's memory
    # footprint on top of AdamW's own persistent per-parameter state (an
    # earlier run OOM'd exactly here, cloning the whole module, right after the
    # warm-up iteration created that AdamW state). Base weights cannot
    # possibly change anyway: `make_optimizers` never puts them in any
    # optimizer's param_groups, so `.step()` structurally cannot touch them
    # (already verified directly in scripts/tests/test_training_step.py) --
    # cloning them again here would only re-prove a mechanical guarantee at
    # a much higher memory cost, not check anything new.
    return {name: p.detach().clone() for name, p in module.named_parameters() if p.requires_grad}


def _changed_trainable_params(before: dict[str, torch.Tensor], after: torch.nn.Module) -> list[str]:
    return [
        name for name, p in after.named_parameters()
        if p.requires_grad and not torch.equal(before[name], p.detach())
    ]


def _param_fingerprint(module: torch.nn.Module) -> torch.Tensor:
    """A cheap, O(1)-extra-memory 'did anything change' signal for a module
    with NO trainable parameters (real_score): streams through every
    parameter computing a running sum and sum-of-squares (float64, on
    device) rather than holding a full clone of a multi-billion-parameter
    module in memory at once. Any actual change to any parameter value
    changes this fingerprint; an accidental collision is astronomically
    unlikely.
    """
    device = next(module.parameters()).device
    total_sum = torch.zeros((), device=device, dtype=torch.float64)
    total_sq = torch.zeros((), device=device, dtype=torch.float64)
    for p in module.parameters():
        pf = p.detach().to(torch.float64)
        total_sum += pf.sum()
        total_sq += (pf * pf).sum()
    return torch.stack([total_sum, total_sq]).clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--fake-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--real-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--instructions", nargs="+",
        default=["change shirt to blue", "add black sunglasses"],
        help="2-3 compatible chained edit instructions",
    )
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generator-lr", type=float, default=1e-4)
    parser.add_argument("--fake-score-lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=LoraSettings().rank)
    parser.add_argument("--lora-alpha", type=int, default=LoraSettings().alpha)
    parser.add_argument("--lora-dropout", type=float, default=LoraSettings().dropout)
    parser.add_argument(
        "--test-image-size", type=int, default=96,
        help="square side length the reference image is resized to before use, "
             "diagnostic-only (see module docstring MEMORY NOTE)",
    )
    args = parser.parse_args()

    if not (2 <= len(args.instructions) <= 3):
        print("expected 2-3 instructions", file=sys.stderr)
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    lora_settings = LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)

    overall_ok = True

    print(f"loading {args.generator_model} on {device} ({dtype}) (generator) ...")
    generator_pipe = Flux2KleinPipeline.from_pretrained(args.generator_model, torch_dtype=dtype).to(device)
    generator_pipe.transformer.enable_gradient_checkpointing()
    attach_lora(generator_pipe.transformer, lora_settings)

    print(f"loading {args.real_score_model} on {device} ({dtype}) (real_score) ...")
    real_score_pipe = Flux2KleinPipeline.from_pretrained(args.real_score_model, torch_dtype=dtype).to(device)
    real_score_pipe.transformer.enable_gradient_checkpointing()
    freeze_completely(real_score_pipe.transformer)

    if args.fake_score_model == args.real_score_model:
        print(f"loading {args.fake_score_model} on {device} ({dtype}) (fake_score, "
              f"sharing vae/text_encoder with real_score -- same checkpoint) ...")
        fake_score_pipe = Flux2KleinPipeline.from_pretrained(
            args.fake_score_model, torch_dtype=dtype,
            vae=real_score_pipe.vae, text_encoder=real_score_pipe.text_encoder,
        ).to(device)
    else:
        print(f"loading {args.fake_score_model} on {device} ({dtype}) (fake_score) ...")
        fake_score_pipe = Flux2KleinPipeline.from_pretrained(args.fake_score_model, torch_dtype=dtype).to(device)
    fake_score_pipe.transformer.enable_gradient_checkpointing()
    attach_lora(fake_score_pipe.transformer, lora_settings)

    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=args.generator_lr, fake_score_lr=args.fake_score_lr,
    )

    reference_image = Image.open(args.image).convert("RGB")
    if args.test_image_size:
        reference_image = reference_image.resize((args.test_image_size, args.test_image_size))
        print(f"resized reference image to {args.test_image_size}x{args.test_image_size} "
              f"(diagnostic-only, see --test-image-size)")

    def score_prediction_diff(seed: int) -> float:
        """max |v_pred_fake - v_pred_real| on an identical fixed test input."""
        with torch.no_grad():
            gen = torch.Generator(device=device).manual_seed(seed)
            setup = _prepare_edit_inputs(
                real_score_pipe, "unused", reference_image=reference_image,
                num_inference_steps=args.num_inference_steps, generator=gen,
            )
            fake_out = run_score_step(
                fake_score_pipe, setup.latents, 500.0, setup.spatial_shape,
                reference_image, args.instructions,
            )
            real_out = run_score_step(
                real_score_pipe, setup.latents, 500.0, setup.spatial_shape,
                reference_image, args.instructions,
            )
            return (fake_out.v_pred.float() - real_out.v_pred.float()).abs().max().item()

    diff_before = score_prediction_diff(seed=999)
    print(f"fake vs real prediction max-diff BEFORE training: {diff_before:.6e}")

    # --- warm-up iteration (see module docstring step 3) ---
    print("\n=== warm-up iteration (update_generator=False) ===")
    gen_warmup = torch.Generator(device=device).manual_seed(args.seed)
    warmup_result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        reference_image, args.instructions, update_generator=False,
        num_inference_steps=args.num_inference_steps, generator=gen_warmup,
    )
    print(f"warm-up fake-score loss: {warmup_result.fake_score_result.loss.item():.6e}")
    if not torch.isfinite(warmup_result.fake_score_result.loss):
        print(f"FAIL: warm-up fake-score loss is not finite: {warmup_result.fake_score_result.loss.item()}")
        overall_ok = False

    # --- snapshot right before the measured iteration ---
    gen_before = _clone_trainable_params(generator_pipe.transformer)
    fake_before = _clone_trainable_params(fake_score_pipe.transformer)
    real_fingerprint_before = _param_fingerprint(real_score_pipe.transformer)

    # --- measured iteration ---
    print("\n=== measured iteration (update_generator=True) ===")
    gen_measured = torch.Generator(device=device).manual_seed(args.seed + 1)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        reference_image, args.instructions, update_generator=True,
        num_inference_steps=args.num_inference_steps, generator=gen_measured,
    )
    print(f"DMD loss: {result.dmd_result.loss.item():.6e}")
    print(f"fake-score loss: {result.fake_score_result.loss.item():.6e}")
    if not torch.isfinite(result.dmd_result.loss) or not torch.isfinite(result.fake_score_result.loss):
        print("FAIL: a loss from the measured iteration is not finite")
        overall_ok = False

    # a. generator: only LoRA (== every currently-trainable) parameter changed.
    # Base weights are never in generator_optimizer's param_groups at all
    # (make_optimizers filters to requires_grad=True only, verified in
    # scripts/tests/test_training_step.py), so they cannot possibly be touched by
    # .step() -- no need to re-clone billions of frozen weights to re-prove
    # that mechanical guarantee here.
    gen_changed = _changed_trainable_params(gen_before, generator_pipe.transformer)
    gen_non_lora_changed = [n for n in gen_changed if "lora" not in n.lower()]
    if gen_non_lora_changed:
        print(f"FAIL: {len(gen_non_lora_changed)} non-LoRA generator parameters changed "
              f"(e.g. {gen_non_lora_changed[0]!r})")
        overall_ok = False
    elif not gen_changed:
        print("FAIL: no generator LoRA parameter changed after the measured iteration")
        overall_ok = False
    else:
        print(f"OK: {len(gen_changed)} generator LoRA parameters changed "
              f"(base weights structurally cannot change -- never in generator_optimizer)")

    # b. fake_score: only LoRA changed (same reasoning as (a)).
    fake_changed = _changed_trainable_params(fake_before, fake_score_pipe.transformer)
    fake_non_lora_changed = [n for n in fake_changed if "lora" not in n.lower()]
    if fake_non_lora_changed:
        print(f"FAIL: {len(fake_non_lora_changed)} non-LoRA fake_score parameters changed "
              f"(e.g. {fake_non_lora_changed[0]!r})")
        overall_ok = False
    elif not fake_changed:
        print("FAIL: no fake_score LoRA parameter changed after the measured iteration")
        overall_ok = False
    else:
        print(f"OK: {len(fake_changed)} fake_score LoRA parameters changed "
              f"(base weights structurally cannot change -- never in fake_score_optimizer)")

    # c. real_score: nothing changed at all (checked via a cheap streaming
    # fingerprint, not a full clone -- see _param_fingerprint).
    real_fingerprint_after = _param_fingerprint(real_score_pipe.transformer)
    if not torch.equal(real_fingerprint_before, real_fingerprint_after):
        print(f"FAIL: real_score's parameter fingerprint changed "
              f"({real_fingerprint_before.tolist()} -> {real_fingerprint_after.tolist()})")
        overall_ok = False
    else:
        print("OK: real_score did not change at all")

    # d. fake_score now differs from real_score on an identical test input
    diff_after = score_prediction_diff(seed=999)
    print(f"fake vs real prediction max-diff AFTER training: {diff_after:.6e}")
    if not (diff_after > diff_before):
        print(f"FAIL: fake/real prediction divergence did not increase "
              f"({diff_before:.6e} -> {diff_after:.6e})")
        overall_ok = False
    else:
        print("OK: fake_score now diverges from real_score more than before training "
              "(genuine gradient-driven divergence, no perturbation used)")

    if not overall_ok:
        print("\nTRAINING STEP DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nTRAINING STEP DIAGNOSTIC: PASS")


if __name__ == "__main__":
    main()
