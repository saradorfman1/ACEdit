"""EDITING_DMD_DESIGN.md section 12, stage 2: verify the latent/reference
representation and no-VAE-roundtrip propagation described in section 6.

Runs edit 1 on a real image, then builds the reference for edit 2 two ways:

  (a) no-roundtrip: `editing_dmd.klein_editor.reference_from_edit_state`,
      reusing edit 1's raw packed latent directly.
  (b) roundtrip: decode edit 1's state to a PIL image, then run it back
      through `pipe.prepare_image_latents` exactly as a fresh reference image
      would be -- i.e. what section 6 says NOT to do between edits.

Reports:
  - whether (a)'s ref_tokens/ref_ids shapes and dtypes match (b)'s
    (confirms the representations are structurally interchangeable, per the
    reading of `_encode_vae_image` / the denoising loop's `latents`),
  - the numerical gap between (a) and (b)'s ref_tokens (expected to be
    non-zero -- (b) goes through a lossy VAE decode+encode that (a) skips by
    construction -- this quantifies how much the shortcut changes vs. a true
    roundtrip, not whether it "matches"),
  - the resulting edit-2 output images from each path, for visual comparison.

Usage:
    python scripts/verify/verify_reference_latent_propagation.py \
        --model /path/to/FLUX.2-klein-base-4B \
        --image /path/to/reference.png \
        --instruction1 "change shirt to blue" \
        --instruction2 "add black sunglasses"

Requirements: as in verify_klein_native_inference.py's header.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.klein_editor import (  # noqa: E402
    reference_from_edit_state,
    run_single_edit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction1", default="change shirt to blue")
    parser.add_argument("--instruction2", default="add black sunglasses")
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="verify_reference_propagation_out")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"loading {args.model} on {device} ({dtype}) ...")
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe = pipe.to(device)

    reference_image = Image.open(args.image).convert("RGB")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Edit 1
    gen1 = torch.Generator(device=device).manual_seed(args.seed)
    result1 = run_single_edit(
        pipe,
        args.instruction1,
        reference_image=reference_image,
        num_inference_steps=args.num_inference_steps,
        generator=gen1,
        decode_for_inspection=True,
    )
    result1.image.save(out_dir / "edit1_output.png")
    _, latent_h, latent_w = result1.state.spatial_shape
    height = latent_h * pipe.vae_scale_factor * 2
    width = latent_w * pipe.vae_scale_factor * 2

    # Reference path (a): no roundtrip
    ref_tokens_a, ref_ids_a = reference_from_edit_state(pipe, result1.state)

    # Reference path (b): roundtrip through pixels
    _, _, processed_edit1 = _preprocess_like_pipeline(pipe, result1.image)
    ref_tokens_b, ref_ids_b = pipe.prepare_image_latents(
        images=[processed_edit1],
        batch_size=1,
        generator=torch.Generator(device=device).manual_seed(args.seed),
        device=device,
        dtype=pipe.vae.dtype,
    )

    print("--- representation check ---")
    print(f"ref_tokens shapes: no-roundtrip={tuple(ref_tokens_a.shape)} "
          f"roundtrip={tuple(ref_tokens_b.shape)} dtypes: "
          f"{ref_tokens_a.dtype} vs {ref_tokens_b.dtype}")
    print(f"ref_ids shapes:    no-roundtrip={tuple(ref_ids_a.shape)} "
          f"roundtrip={tuple(ref_ids_b.shape)} dtypes: "
          f"{ref_ids_a.dtype} vs {ref_ids_b.dtype}")

    if ref_tokens_a.shape == ref_tokens_b.shape:
        diff = (ref_tokens_a.float() - ref_tokens_b.float()).abs()
        print(f"ref_tokens diff (no-roundtrip vs roundtrip): "
              f"mean={diff.mean().item():.4f} max={diff.max().item():.4f}")
        print("non-zero is expected -- (b) passes through a lossy VAE "
              "decode+encode that (a) skips; this number quantifies that gap")
    else:
        print("SHAPE MISMATCH -- investigate before trusting either path")

    if not torch.equal(ref_ids_a, ref_ids_b):
        print("NOTE: ref_ids differ between paths -- inspect before assuming "
              "this is only floating-point noise (ids should be exact integers)")

    # Edit 2, run both ways, for a visual/quantitative comparison downstream
    gen2a = torch.Generator(device=device).manual_seed(args.seed + 1)
    result2_no_roundtrip = run_single_edit(
        pipe,
        args.instruction2,
        reference_state=result1.state,
        height=height,
        width=width,
        num_inference_steps=args.num_inference_steps,
        generator=gen2a,
        decode_for_inspection=True,
    )
    result2_no_roundtrip.image.save(out_dir / "edit2_no_roundtrip.png")

    gen2b = torch.Generator(device=device).manual_seed(args.seed + 1)
    result2_roundtrip = run_single_edit(
        pipe,
        args.instruction2,
        reference_image=result1.image,
        num_inference_steps=args.num_inference_steps,
        generator=gen2b,
        decode_for_inspection=True,
    )
    result2_roundtrip.image.save(out_dir / "edit2_roundtrip.png")

    import numpy as np

    a = np.asarray(result2_no_roundtrip.image, dtype=np.float32)
    b = np.asarray(result2_roundtrip.image, dtype=np.float32)
    if a.shape == b.shape:
        diff = np.abs(a - b)
        print(f"edit-2 output pixel diff (no-roundtrip vs roundtrip): "
              f"mean={diff.mean():.4f} max={diff.max():.4f} (0-255 scale)")

    print(f"outputs written to {out_dir}/")


def _preprocess_like_pipeline(pipe, image):
    from editing_dmd.klein_editor import _derive_klein_dimensions

    return _derive_klein_dimensions(pipe, image)


if __name__ == "__main__":
    main()
