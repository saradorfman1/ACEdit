"""EDITING_DMD_DESIGN.md section 12, stage 9 (LoRA-only slice): real-weight
GPU diagnostic for `editing_dmd.lora_setup` against `black-forest-labs/FLUX.2-klein-4B`
(generator) and TWO instances of `black-forest-labs/FLUX.2-klein-base-4B`
(fake_score, real_score).

Diagnostic only. Does NOT touch optimizers, LR schedulers, EMA, checkpoint
saving, alternating generator/fake-score updates, or the training loop --
those remain out of scope (EDITING_DMD_DESIGN.md section 12, stage 9 proper).
Reuses `editing_dmd.lora_setup.attach_lora`/`freeze_completely`, and reuses
`editing_dmd.dmd_loss.compute_dmd_loss` / `editing_dmd.fake_score_loss.
compute_fake_score_loss` completely unmodified -- no loss math is duplicated
or changed here; only which parameters are trainable changes.

Setup:
  * generator_pipe.transformer: `attach_lora` (frozen base + trainable LoRA)
  * fake_score_pipe.transformer: `attach_lora` (frozen base + trainable LoRA)
  * real_score_pipe.transformer: `freeze_completely` (zero trainable params)

Reports (section 12 stage 9 diagnostic item 8): trainable parameter count and
percentage for generator and fake_score.

Then, in two phases (mirroring `scripts/verify/verify_dmd_loss.py` /
`scripts/verify/verify_fake_score_loss.py`'s own memory-fit techniques exactly, not
new ones):

  Phase 1 -- generator DMD loss (`compute_dmd_loss`, EDITING_DMD_DESIGN.md
  section 9): checks that after `backward()`, ONLY generator LoRA parameters
  received a non-zero gradient (never generator base weights, never any
  fake_score/real_score parameter, LoRA or base).

  Phase 2 -- fake-score loss (`compute_fake_score_loss`, section 10): checks
  that after `backward()`, ONLY fake_score LoRA parameters received a
  non-zero gradient (never fake_score base weights, never any generator
  parameter).

MEMORY NOTE: this diagnostic loads the same three 4B checkpoints as
`scripts/verify/verify_dmd_loss.py` and hits the exact same memory ceiling, so it
reuses that script's already-validated fixes verbatim: sharing
`real_score_pipe.vae`/`.text_encoder` into `fake_score_pipe` (same
checkpoint, frozen submodules -- an earlier run), `enable_gradient_checkpointing()`
on the generator transformer, a reduced `--test-image-size`, and moving the
score pipelines to CPU (`+ torch.cuda.empty_cache()`) after each loss's
forward pass but before that loss's `backward()` -- valid here
for the same reason: neither score network sits on either loss's backward
graph. Also reused: perturbing `fake_score_pipe`'s LoRA weights with tiny
noise before the DMD-loss phase -- LoRA's `B` matrix is
zero-initialized by construction (`init_lora_weights="gaussian"` only
randomizes `A`), so a freshly LoRA-attached fake_score is numerically
IDENTICAL to the frozen real_score until touched, which would make the DMD
`grad` exactly zero and this diagnostic's "non-zero gradient" check
meaningless rather than informative.

Usage:
    python scripts/verify/verify_lora_setup.py \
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
from editing_dmd.dmd_loss import compute_dmd_loss  # noqa: E402
from editing_dmd.fake_score_loss import compute_fake_score_loss  # noqa: E402
from editing_dmd.lora_setup import (  # noqa: E402
    LoraSettings,
    attach_lora,
    freeze_completely,
    trainable_parameter_summary,
)


def _named_grads(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.grad for name, p in module.named_parameters() if p.grad is not None}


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
    parser.add_argument("--lora-rank", type=int, default=LoraSettings().rank)
    parser.add_argument("--lora-alpha", type=int, default=LoraSettings().alpha)
    parser.add_argument("--lora-dropout", type=float, default=LoraSettings().dropout)
    parser.add_argument(
        "--test-image-size", type=int, default=128,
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
    attach_lora(fake_score_pipe.transformer, lora_settings)

    # Diagnostic-only perturbation of fake_score's freshly-attached LoRA
    # weights (see module docstring MEMORY NOTE): LoRA's B matrix is
    # zero-initialized, so without this, fake_score's forward pass is
    # numerically identical to real_score's until real training happens.
    print("perturbing fake_score_pipe's LoRA weights with tiny noise (diagnostic-only, "
          "simulates a post-training-step divergence -- see module docstring)")
    with torch.no_grad():
        for name, p in fake_score_pipe.transformer.named_parameters():
            if "lora" in name.lower():
                p.add_(torch.randn_like(p) * 1e-3)

    reference_image = Image.open(args.image).convert("RGB")
    if args.test_image_size:
        reference_image = reference_image.resize((args.test_image_size, args.test_image_size))
        print(f"resized reference image to {args.test_image_size}x{args.test_image_size} "
              f"(diagnostic-only, see --test-image-size)")

    # --- item 8: trainable parameter count/percentage ---
    gen_trainable, gen_total, gen_pct = trainable_parameter_summary(generator_pipe.transformer)
    fake_trainable, fake_total, fake_pct = trainable_parameter_summary(fake_score_pipe.transformer)
    real_trainable, real_total, real_pct = trainable_parameter_summary(real_score_pipe.transformer)
    print(f"generator:  trainable={gen_trainable:,} / total={gen_total:,} ({gen_pct:.4f}%)")
    print(f"fake_score: trainable={fake_trainable:,} / total={fake_total:,} ({fake_pct:.4f}%)")
    print(f"real_score: trainable={real_trainable:,} / total={real_total:,} ({real_pct:.4f}%)")
    if real_trainable != 0:
        print(f"FAIL: real_score has {real_trainable} trainable parameters, expected 0")
        overall_ok = False
    else:
        print("OK: real_score has zero trainable parameters")

    # =====================================================================
    # Phase 1: generator DMD loss -- only generator LoRA params get gradient
    # =====================================================================
    print("\n=== phase 1: generator DMD loss ===")
    gen = torch.Generator(device=device).manual_seed(args.seed)
    dmd_result = compute_dmd_loss(
        generator_pipe, fake_score_pipe, real_score_pipe, reference_image, args.instructions,
        num_inference_steps=args.num_inference_steps, generator=gen,
    )
    print(f"DMD loss: {dmd_result.loss.item():.6e}")
    if not torch.isfinite(dmd_result.loss):
        print(f"FAIL: DMD loss is not finite: {dmd_result.loss.item()}")
        overall_ok = False

    # Diagnostic-only memory fit (see module docstring MEMORY NOTE): neither
    # score network sits on the DMD loss's backward path.
    fake_score_pipe.to("cpu")
    real_score_pipe.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()

    try:
        dmd_result.loss.backward()
        print("OK: DMD loss.backward() completed")
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: DMD loss.backward() raised {exc!r}")
        overall_ok = False

    gen_grads = _named_grads(generator_pipe.transformer)
    non_lora_gen_grads = {name: g for name, g in gen_grads.items() if "lora" not in name.lower()}
    lora_gen_grads = {name: g for name, g in gen_grads.items() if "lora" in name.lower()}
    if non_lora_gen_grads:
        print(f"FAIL: {len(non_lora_gen_grads)} non-LoRA generator parameters received a gradient "
              f"(e.g. {next(iter(non_lora_gen_grads))!r})")
        overall_ok = False
    elif not lora_gen_grads or not any(torch.any(g != 0) for g in lora_gen_grads.values()):
        print("FAIL: no non-zero gradient found on any generator LoRA parameter")
        overall_ok = False
    else:
        print(f"OK: {len(lora_gen_grads)} generator LoRA parameters received a gradient, "
              f"0 non-LoRA generator parameters did")

    for label, pipe in [("fake_score_pipe", fake_score_pipe), ("real_score_pipe", real_score_pipe)]:
        leaked = _named_grads(pipe.transformer)
        if leaked:
            print(f"FAIL: {len(leaked)} {label}.transformer parameters unexpectedly received a "
                  f"gradient from the DMD loss (e.g. {next(iter(leaked))!r})")
            overall_ok = False
        else:
            print(f"OK: no {label}.transformer parameter received a gradient from the DMD loss")

    # =====================================================================
    # Phase 2: fake-score loss -- only fake_score LoRA params get gradient
    # =====================================================================
    print("\n=== phase 2: fake-score loss ===")
    generator_pipe.transformer.zero_grad(set_to_none=True)
    fake_score_pipe.to(device)
    fake_score_pipe.transformer.zero_grad(set_to_none=True)

    gen2 = torch.Generator(device=device).manual_seed(args.seed)
    fake_result = compute_fake_score_loss(
        generator_pipe, fake_score_pipe, reference_image, args.instructions,
        num_inference_steps=args.num_inference_steps, generator=gen2,
    )
    print(f"fake-score loss: {fake_result.loss.item():.6e}")
    if not torch.isfinite(fake_result.loss):
        print(f"FAIL: fake-score loss is not finite: {fake_result.loss.item()}")
        overall_ok = False

    try:
        fake_result.loss.backward()
        print("OK: fake-score loss.backward() completed")
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: fake-score loss.backward() raised {exc!r}")
        overall_ok = False

    fake_grads = _named_grads(fake_score_pipe.transformer)
    non_lora_fake_grads = {name: g for name, g in fake_grads.items() if "lora" not in name.lower()}
    lora_fake_grads = {name: g for name, g in fake_grads.items() if "lora" in name.lower()}
    if non_lora_fake_grads:
        print(f"FAIL: {len(non_lora_fake_grads)} non-LoRA fake_score parameters received a gradient "
              f"(e.g. {next(iter(non_lora_fake_grads))!r})")
        overall_ok = False
    elif not lora_fake_grads or not any(torch.any(g != 0) for g in lora_fake_grads.values()):
        print("FAIL: no non-zero gradient found on any fake_score LoRA parameter")
        overall_ok = False
    else:
        print(f"OK: {len(lora_fake_grads)} fake_score LoRA parameters received a gradient, "
              f"0 non-LoRA fake_score parameters did")

    gen_leaked = _named_grads(generator_pipe.transformer)
    if gen_leaked:
        print(f"FAIL: {len(gen_leaked)} generator_pipe.transformer parameters unexpectedly received "
              f"a gradient from the fake-score loss (e.g. {next(iter(gen_leaked))!r})")
        overall_ok = False
    else:
        print("OK: no generator_pipe.transformer parameter received a gradient from the fake-score loss")

    if not overall_ok:
        print("\nLORA SETUP DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nLORA SETUP DIAGNOSTIC: PASS")


if __name__ == "__main__":
    main()
