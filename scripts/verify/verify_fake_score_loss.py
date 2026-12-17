"""EDITING_DMD_DESIGN.md section 12, stage 7: real-weight GPU diagnostic for
`editing_dmd.fake_score_loss` on `black-forest-labs/FLUX.2-klein-4B`
(generator) and `black-forest-labs/FLUX.2-klein-base-4B` (fake_score).

Diagnostic only. Does NOT touch the generator DMD loss (section 9), real
score, LoRA, optimizers, or a training loop -- those remain out of scope
(EDITING_DMD_DESIGN.md section 12, stages 8-9). Reuses
`compute_fake_score_loss` as-is; no loss logic is duplicated here.

Runs one small rollout (2-3 chained edits) at a reduced resolution, computes
the fake-score loss, and checks:

  1. the loss is finite (no NaN/Inf).
  2. `loss.backward()` completes without error.
  3. at least one fake-score transformer parameter receives a non-zero
     gradient.
  4. no generator transformer parameter receives any gradient (`grad is
     None`) -- the generator rollout is fully detached from this loss, as
     required by section 10.

MEMORY NOTE: a gradient-enabled forward pass
through a full 4B-param transformer at native 1024x1024 resolution OOMs a
single 46GB L40s; this diagnostic loads TWO 4B checkpoints (generator +
fake_score) and additionally keeps a live autograd graph through the
fake-score call for `backward()`, so it resizes the reference image the same
way `verify_self_forcing_rollout.py` does (`--test-image-size`,
diagnostic-only). An earlier run showed that even at 256x256 with only one of
the two 4B models gradient-enabled, two co-resident 4B transformers plus
retained fake-score activations still OOM a single L40s (44.51/44.53 GiB in
use, mid-block). Fix, diagnostic-only, precedented by the original
Self-Forcing repo itself (`model/base.py`:
`self.fake_score.enable_gradient_checkpointing()`): enable gradient
checkpointing on `fake_score_pipe.transformer` only (the one actually
carrying a backward graph here) and reduce `--test-image-size` further. No
change to `editing_dmd/fake_score_loss.py` or `editing_dmd/score_wrapper.py`
-- this is a memory-fitting technique for a single-GPU diagnostic, not a
correctness concern.

Usage:
    python scripts/verify/verify_fake_score_loss.py \
        --generator-model black-forest-labs/FLUX.2-klein-4B \
        --fake-score-model black-forest-labs/FLUX.2-klein-base-4B \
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
from editing_dmd.fake_score_loss import compute_fake_score_loss  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--fake-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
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
    print(f"loading {args.fake_score_model} on {device} ({dtype}) (fake_score) ...")
    fake_score_pipe = Flux2KleinPipeline.from_pretrained(args.fake_score_model, torch_dtype=dtype).to(device)
    # Diagnostic-only memory fit for two co-resident 4B checkpoints on a
    # single GPU (see module docstring MEMORY NOTE, an earlier run) -- precedented
    # by the original Self-Forcing repo's own fake_score gradient checkpointing.
    fake_score_pipe.transformer.enable_gradient_checkpointing()

    reference_image = Image.open(args.image).convert("RGB")
    if args.test_image_size:
        reference_image = reference_image.resize((args.test_image_size, args.test_image_size))
        print(f"resized reference image to {args.test_image_size}x{args.test_image_size} "
              f"(diagnostic-only, see --test-image-size)")

    overall_ok = True

    gen = torch.Generator(device=device).manual_seed(args.seed)
    result = compute_fake_score_loss(
        generator_pipe, fake_score_pipe, reference_image, args.instructions,
        num_inference_steps=args.num_inference_steps, generator=gen,
    )

    print(f"exit_step_idx={result.rollout.exit_step_idx}")
    for edit_loss in result.edit_losses:
        print(f"  edit {edit_loss.e}: tau'={edit_loss.tau_prime.item():.1f} "
              f"sigma={edit_loss.sigma.item():.6f} loss={edit_loss.loss.item():.6e}")

    # check 1: finite loss
    if not torch.isfinite(result.loss):
        print(f"FAIL: overall loss is not finite: {result.loss.item()}")
        overall_ok = False
    else:
        print(f"OK: overall loss is finite: {result.loss.item():.6e}")

    # check 2: backward completes
    try:
        result.loss.backward()
        print("OK: loss.backward() completed")
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: loss.backward() raised {exc!r}")
        overall_ok = False

    # check 3: at least one fake-score parameter received a non-zero gradient
    fake_grads = [p.grad for p in fake_score_pipe.transformer.parameters() if p.grad is not None]
    if not fake_grads or not any(torch.any(g != 0) for g in fake_grads):
        print("FAIL: no non-zero gradient found on fake_score_pipe.transformer parameters")
        overall_ok = False
    else:
        print(f"OK: {len(fake_grads)} fake_score_pipe.transformer parameters received a gradient")

    # check 4: no generator parameter received a gradient
    generator_grads = [
        (name, p.grad) for name, p in generator_pipe.transformer.named_parameters() if p.grad is not None
    ]
    if generator_grads:
        print(f"FAIL: {len(generator_grads)} generator_pipe.transformer parameters unexpectedly "
              f"received a gradient (e.g. {generator_grads[0][0]!r}) -- generator rollout is not fully detached")
        overall_ok = False
    else:
        print("OK: no generator_pipe.transformer parameter received a gradient (rollout fully detached)")

    if not overall_ok:
        print("\nFAKE-SCORE LOSS DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nFAKE-SCORE LOSS DIAGNOSTIC: PASS")


if __name__ == "__main__":
    main()
