"""EDITING_DMD_DESIGN.md section 12, stage 8: real-weight GPU diagnostic for
`editing_dmd.dmd_loss` on `black-forest-labs/FLUX.2-klein-4B` (generator) and
TWO instances of `black-forest-labs/FLUX.2-klein-base-4B` (fake_score,
real_score).

Diagnostic only. Does NOT touch optimizers, LoRA setup, EMA, checkpointing,
the alternating training loop, or fake-score training -- those remain out of
scope (EDITING_DMD_DESIGN.md section 12, stage 9). Reuses
`compute_dmd_loss` as-is; no loss logic is duplicated here.

Runs one small rollout (2-3 chained edits) at a reduced resolution, computes
the generator DMD loss, and checks:

  1. the loss is finite (no NaN/Inf).
  2. `loss.backward()` completes without error.
  3. at least one generator transformer parameter receives a non-zero
     gradient (the only path in is `I_e_t` -- section 9).
  4. no fake_score transformer parameter receives any gradient (`grad is
     None`).
  5. no real_score transformer parameter receives any gradient (`grad is
     None`).

MEMORY NOTE: this diagnostic loads THREE separate 4B-param checkpoints
(generator + fake_score + real_score) -- strictly more memory pressure than
`scripts/verify/verify_fake_score_loss.py`'s two-checkpoint case, which already
needed a reduced resolution and gradient checkpointing to fit a single 46GB
L40s (see that script's module docstring, an earlier run). A small
`--test-image-size` and `enable_gradient_checkpointing()` on the generator
transformer (the one carrying the only live backward graph in this loss --
fake_score/real_score run entirely under `no_grad`, so checkpointing them
would save nothing) were applied pre-emptively, but an earlier run still OOM'd
during the plain `from_pretrained`/`.to(device)` weight-loading of the third
pipeline -- before any forward pass ran at all: three full pipelines each
carry their own VAE + Qwen3 text-encoder copy, and that alone exceeded 44.53
GiB. Fix: fake_score and real_score are always the same checkpoint (section
3) and never train their VAE/text encoder, so `fake_score_pipe` reuses
`real_score_pipe.vae`/`.text_encoder` directly (`from_pretrained(vae=...,
text_encoder=...)`) instead of loading a second physical copy of each --
correct, not just memory-convenient, since those two submodules are frozen
and identical either way. Only each pipeline's `transformer` (`generator`,
`fake_score`, `real_score`) is ever a distinct object, which is exactly what
LoRA training will eventually need to diverge.

That fix got the forward pass through (an earlier run: loss was finite), but
`loss.backward()` then OOM'd with only ~40 MiB free. Since both score
networks are evaluated entirely under `no_grad` (section 9), neither sits on
the loss's backward path at all, so this diagnostic frees their GPU memory
(`.to("cpu")` + `torch.cuda.empty_cache()`) after the forward pass but before
calling `backward()` -- correct, not just a memory trick, since the loss's
only live graph is rooted at `generator_pipe.transformer` via `I_e_t`.

With backward() fixed, an earlier run revealed a separate, genuine numerical
fact rather than a bug: fake_score and real_score, loaded from the identical
untrained checkpoint, produce bit-identical `x0` predictions, so `grad` (and
the whole surrogate loss) is exactly zero -- correct DMD behavior with no
divergence between the two networks, but indistinguishable from a broken
gradient path by a "non-zero gradient" check. This diagnostic therefore
perturbs `fake_score_pipe.transformer`'s weights with tiny in-memory noise
(the checkpoint on disk is untouched) to simulate the post-training-step
divergence this loss actually exists to produce a gradient from.

Usage:
    python scripts/verify/verify_dmd_loss.py \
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

    print(f"loading {args.generator_model} on {device} ({dtype}) (generator) ...")
    generator_pipe = Flux2KleinPipeline.from_pretrained(args.generator_model, torch_dtype=dtype).to(device)
    # Diagnostic-only memory fit for three co-resident 4B checkpoints on a
    # single GPU (see module docstring MEMORY NOTE). Only the generator
    # carries a live backward graph in this loss, so only it needs
    # checkpointing (precedented by the original Self-Forcing repo's own
    # `self.generator.enable_gradient_checkpointing()`).
    generator_pipe.transformer.enable_gradient_checkpointing()

    print(f"loading {args.real_score_model} on {device} ({dtype}) (real_score) ...")
    real_score_pipe = Flux2KleinPipeline.from_pretrained(args.real_score_model, torch_dtype=dtype).to(device)

    if args.fake_score_model == args.real_score_model:
        # Diagnostic-only memory fit for three co-resident 4B checkpoints on
        # a single GPU (see module docstring MEMORY NOTE, an earlier run: loading
        # a THIRD full pipeline -- its own separate VAE + Qwen3 text encoder
        # copy -- OOM'd before any forward pass even ran). fake_score and
        # real_score are, per EDITING_DMD_DESIGN.md section 3, always loaded
        # from the identical checkpoint and neither's VAE/text encoder is
        # ever trained (only the transformer eventually diverges once
        # fake-score LoRA training begins -- section 10, not yet
        # implemented), so it is correct, not just convenient, to share
        # those two frozen submodules between the two pipeline instances
        # instead of loading a second physical copy of each.
        print(f"loading {args.fake_score_model} on {device} ({dtype}) (fake_score, "
              f"sharing vae/text_encoder with real_score -- same checkpoint) ...")
        fake_score_pipe = Flux2KleinPipeline.from_pretrained(
            args.fake_score_model, torch_dtype=dtype,
            vae=real_score_pipe.vae, text_encoder=real_score_pipe.text_encoder,
        ).to(device)
    else:
        print(f"loading {args.fake_score_model} on {device} ({dtype}) (fake_score) ...")
        fake_score_pipe = Flux2KleinPipeline.from_pretrained(args.fake_score_model, torch_dtype=dtype).to(device)

    if args.fake_score_model == args.real_score_model:
        # Diagnostic-only perturbation (an earlier run: with fake_score and
        # real_score bit-identical -- as they always are before any
        # fake-score training step -- pred_fake_x0 == pred_real_x0 exactly,
        # so `grad` (and hence the whole surrogate loss) is exactly zero
        # everywhere. That is correct DMD behavior, not a bug: with no
        # divergence there is genuinely no distribution-matching signal.
        # backward() through an all-zero loss legitimately produces all-zero
        # (not missing) generator gradients, which check 3 below cannot
        # distinguish from a broken gradient path. Nudge fake_score's
        # transformer with tiny noise here -- in memory only, the checkpoint
        # on disk is untouched -- to simulate the post-training-step
        # divergence this loss actually exists to produce a gradient from,
        # so the "generator receives a non-zero gradient" check is
        # meaningful.
        print("perturbing fake_score_pipe.transformer with tiny noise (diagnostic-only, "
              "simulates post-training divergence from real_score -- see module docstring)")
        with torch.no_grad():
            for p in fake_score_pipe.transformer.parameters():
                p.add_(torch.randn_like(p) * 1e-3)

    reference_image = Image.open(args.image).convert("RGB")
    if args.test_image_size:
        reference_image = reference_image.resize((args.test_image_size, args.test_image_size))
        print(f"resized reference image to {args.test_image_size}x{args.test_image_size} "
              f"(diagnostic-only, see --test-image-size)")

    overall_ok = True

    gen = torch.Generator(device=device).manual_seed(args.seed)
    result = compute_dmd_loss(
        generator_pipe, fake_score_pipe, real_score_pipe, reference_image, args.instructions,
        num_inference_steps=args.num_inference_steps, generator=gen,
    )

    print(f"exit_step_idx={result.rollout.exit_step_idx}")
    for edit_loss in result.edit_losses:
        print(f"  edit {edit_loss.e}: tau={edit_loss.tau.item():.1f} "
              f"sigma={edit_loss.sigma.item():.6f} "
              f"grad_norm={edit_loss.grad.float().norm().item():.6e} "
              f"loss={edit_loss.loss.item():.6e}")

    # check 1: finite loss
    if not torch.isfinite(result.loss):
        print(f"FAIL: overall loss is not finite: {result.loss.item()}")
        overall_ok = False
    else:
        print(f"OK: overall loss is finite: {result.loss.item():.6e}")

    # Diagnostic-only memory fit (an earlier run: the forward pass itself
    # succeeded -- loss was finite -- but backward() then OOM'd with only
    # ~40 MiB free after three 4B pipelines' weights were resident).
    # Neither score network sits on the loss's backward path at all (both
    # were evaluated entirely under no_grad -- section 9), so it is correct,
    # not just convenient, to free their GPU memory before calling
    # backward(): the loss's only live graph is rooted at
    # generator_pipe.transformer via I_e_t.
    fake_score_pipe.to("cpu")
    real_score_pipe.to("cpu")
    if device == "cuda":
        torch.cuda.empty_cache()

    # check 2: backward completes
    try:
        result.loss.backward()
        print("OK: loss.backward() completed")
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: loss.backward() raised {exc!r}")
        overall_ok = False

    # check 3: at least one generator parameter received a non-zero gradient
    gen_grads = [p.grad for p in generator_pipe.transformer.parameters() if p.grad is not None]
    if not gen_grads or not any(torch.any(g != 0) for g in gen_grads):
        print("FAIL: no non-zero gradient found on generator_pipe.transformer parameters")
        overall_ok = False
    else:
        print(f"OK: {len(gen_grads)} generator_pipe.transformer parameters received a gradient")

    # checks 4-5: neither score network received any gradient
    for label, pipe in [("fake_score_pipe", fake_score_pipe), ("real_score_pipe", real_score_pipe)]:
        leaked = [(name, p.grad) for name, p in pipe.transformer.named_parameters() if p.grad is not None]
        if leaked:
            print(f"FAIL: {len(leaked)} {label}.transformer parameters unexpectedly received a "
                  f"gradient (e.g. {leaked[0][0]!r})")
            overall_ok = False
        else:
            print(f"OK: no {label}.transformer parameter received a gradient")

    if not overall_ok:
        print("\nDMD LOSS DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nDMD LOSS DIAGNOSTIC: PASS")


if __name__ == "__main__":
    main()
