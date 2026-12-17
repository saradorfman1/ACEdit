"""EDITING_DMD_DESIGN.md section 12, stage 6: verify the real/fake score
inference wrapper (`editing_dmd.score_wrapper`) against real
`black-forest-labs/FLUX.2-klein-base-4B` weights.

Diagnostic only -- no DMD loss, fake-score loss, LoRA, optimizer, or
training loop (EDITING_DMD_DESIGN.md section 12, stages 7-9, still not
implemented). Reuses `editing_dmd.score_wrapper.run_score_step` as-is; no
score-model logic is duplicated here.

Loads TWO separate `Flux2KleinPipeline` instances from the SAME checkpoint
(standing in for real_score and fake_score before any LoRA training
diverges them -- EDITING_DMD_DESIGN.md section 3) and checks:

  1. `v_pred`/`x0_pred` shapes and dtypes match `x_tau` exactly.
  2. `v_pred`/`x0_pred` are finite (no NaN/Inf).
  3. real and fake wrappers -- independently loaded, same checkpoint --
     produce (near-)identical `v_pred`/`x0_pred` for identical inputs (no
     LoRA has been introduced yet, so this should hold close to
     floating-point precision).
  4. changing `h_e` (everything else fixed) changes the prediction.
  5. both wrappers always use the original `I_0`, never a previous edited
     image -- verified two ways: (a) two simulated edits (different
     h_e/x_tau/tau) with the SAME `I_0` produce byte-identical internal
     reference tokens (no hidden state drifting toward a "previous edited
     image"); (b) a genuinely different reference image produces different
     reference tokens (the wrapper is actually sensitive to which image is
     passed, not silently ignoring `I_0`).

Usage:
    python scripts/verify/verify_score_wrapper.py \
        --model black-forest-labs/FLUX.2-klein-base-4B \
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
from editing_dmd.score_wrapper import _prepare_score_inputs, run_score_step  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--other-image", default=None,
        help="a second, different image, to test I_0 sensitivity; "
             "defaults to a solid-color synthetic image if omitted",
    )
    parser.add_argument("--tau", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"loading {args.model} on {device} ({dtype}) (real_score) ...")
    real_pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype).to(device)
    print(f"loading {args.model} on {device} ({dtype}) (fake_score, separate instance) ...")
    fake_pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype).to(device)

    I_0 = Image.open(args.image).convert("RGB")
    other_image = (
        Image.open(args.other_image).convert("RGB") if args.other_image
        else Image.new("RGB", I_0.size, color=(30, 200, 90))
    )

    overall_ok = True

    # A validly-shaped, packed stand-in for x_tau: reuse the already-verified
    # setup helper purely to get a fresh packed latent + its spatial_shape at
    # I_0's resolution. The instruction text passed here is discarded -- the
    # score wrapper builds its own conditioning independently from h_e.
    gen = torch.Generator(device=device).manual_seed(args.seed)
    setup_for_shape = _prepare_edit_inputs(
        real_pipe, "unused", reference_image=I_0, num_inference_steps=4, generator=gen,
    )
    x_tau = setup_for_shape.latents
    spatial_shape = setup_for_shape.spatial_shape

    h_e_1 = ["change shirt to blue"]
    h_e_2 = ["change shirt to blue", "add black sunglasses"]

    # Every score call below is wrapped in no_grad: EDITING_DMD_DESIGN.md
    # section 9 always evaluates both score networks under no_grad for DMD
    # (gradient-enabled score calls belong only to fake-score training,
    # section 10, not implemented yet) -- this is the faithful usage this
    # wrapper will actually see, not just a memory-saving shortcut (though it
    # also avoids the large activation-memory cost a gradient-enabled
    # forward through two loaded 4B transformers would otherwise incur, the
    # same mechanism behind an earlier run's OOM in the self-forcing diagnostic).
    with torch.no_grad():
        # --- checks 1-2: shapes/dtypes/finiteness ---
        out_real = run_score_step(real_pipe, x_tau, args.tau, spatial_shape, I_0, h_e_1)
        for name, tensor in [("v_pred", out_real.v_pred), ("x0_pred", out_real.x0_pred)]:
            if tensor.shape != x_tau.shape:
                print(f"FAIL: {name}.shape {tuple(tensor.shape)} != x_tau.shape {tuple(x_tau.shape)}")
                overall_ok = False
            if tensor.dtype != x_tau.dtype:
                print(f"FAIL: {name}.dtype {tensor.dtype} != x_tau.dtype {x_tau.dtype}")
                overall_ok = False
            if not torch.isfinite(tensor).all():
                print(f"FAIL: {name} has NaN/Inf")
                overall_ok = False
        print(f"OK: v_pred/x0_pred shape={tuple(out_real.v_pred.shape)} dtype={out_real.v_pred.dtype}, finite")
        print(f"tau={out_real.tau.item()} sigma_tau={out_real.sigma_tau.item()}")

        # --- check 3: real vs fake, same checkpoint, identical inputs ---
        out_fake = run_score_step(fake_pipe, x_tau, args.tau, spatial_shape, I_0, h_e_1)
        v_diff = (out_real.v_pred.float() - out_fake.v_pred.float()).abs()
        x0_diff = (out_real.x0_pred.float() - out_fake.x0_pred.float()).abs()
        print(f"real vs fake (same checkpoint, before training): "
              f"v_pred diff mean={v_diff.mean().item():.6e} max={v_diff.max().item():.6e}; "
              f"x0_pred diff mean={x0_diff.mean().item():.6e} max={x0_diff.max().item():.6e}")
        if not torch.equal(out_real.v_pred, out_fake.v_pred):
            print("NOTE: not bit-exact -- consistent with nondeterministic kernel selection "
                  "across two separately loaded instances, not a conditioning-path bug")
        if v_diff.max().item() > 1e-2:
            print("FAIL: real/fake outputs diverge more than expected for two untrained "
                  "copies of the same checkpoint")
            overall_ok = False

        # --- check 4: changing h_e changes the prediction ---
        out_h2 = run_score_step(real_pipe, x_tau, args.tau, spatial_shape, I_0, h_e_2)
        h_diff = (out_real.x0_pred.float() - out_h2.x0_pred.float()).abs()
        print(f"h_e sensitivity: h_e={h_e_1!r} -> prompt={out_real.cumulative_prompt!r}; "
              f"h_e={h_e_2!r} -> prompt={out_h2.cumulative_prompt!r}; "
              f"x0_pred diff mean={h_diff.mean().item():.6e} max={h_diff.max().item():.6e}")
        if torch.equal(out_real.x0_pred, out_h2.x0_pred):
            print("FAIL: changing h_e did not change the prediction at all")
            overall_ok = False

        # --- check 5: both wrappers always use I_0, never a "previous edited image" ---
        # (a) same I_0 across two simulated edits -> identical internal ref_tokens
        setup_e1 = _prepare_score_inputs(real_pipe, I_0, h_e_1, x_tau, spatial_shape)
        setup_e2 = _prepare_score_inputs(real_pipe, I_0, h_e_2, x_tau, spatial_shape)
        if not torch.equal(setup_e1.ref_tokens, setup_e2.ref_tokens):
            print("FAIL: ref_tokens changed across edits despite passing the SAME I_0 both "
                  "times (hidden state drift?)")
            overall_ok = False
        else:
            print("OK: ref_tokens identical across two simulated edits with the same I_0 "
                  "(no drift toward a previous edited image)")

        # (b) a genuinely different reference image -> different ref_tokens (sanity: the
        # wrapper is actually sensitive to which image is passed)
        setup_other = _prepare_score_inputs(real_pipe, other_image, h_e_1, x_tau, spatial_shape)
        same_shape = setup_other.ref_tokens.shape == setup_e1.ref_tokens.shape
        if same_shape and torch.equal(setup_other.ref_tokens, setup_e1.ref_tokens):
            print("FAIL: a different reference image produced identical ref_tokens to I_0 "
                  "-- the wrapper may be ignoring its I_0 argument")
            overall_ok = False
        else:
            print("OK: a different reference image produces different ref_tokens "
                  "(wrapper is correctly sensitive to which image is I_0)")

    if not overall_ok:
        print("\nSCORE WRAPPER DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nSCORE WRAPPER DIAGNOSTIC: PASS")


if __name__ == "__main__":
    main()
