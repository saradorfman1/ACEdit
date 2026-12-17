"""Side-experiment sanity check: run the manifest through the STOCK,
unmodified `Flux2KleinPipeline`, exactly as shown in diffusers' own usage
example, looped manually over each example's edit chain (feeding each edit's
output image back in as the next edit's `image=` input -- the VAE-roundtrip
version, since `pipe(...)` always decodes to and re-encodes from a PIL
image).

Deliberately standalone: no imports from any other file in this repo (not
even `editing_dmd.dataset`'s manifest parser) -- just `torch`, `diffusers`,
`PIL`, and stdlib `json`, so there is no other custom code left in the loop
to doubt while using this as the bug-isolation reference for
`editing_dmd/klein_editor_cfg.py` (see that module's docstring, and
`scripts/infer_baseline_cfg.py`, for the CFG-enabled rollout this is
sanity-checking against).

Usage:
    python scripts/infer_baseline_diffusers_blackbox.py \\
        --manifest path/to/manifest.jsonl --num-edits 20 \\
        --output-dir runs/baseline_diffusers_blackbox
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-edits", type=int, required=True)
    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0, help="Base seed; example i uses seed + i.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    device = "cuda"
    dtype = torch.bfloat16

    pipe = Flux2KleinPipeline.from_pretrained(args.generator_model, torch_dtype=dtype)
    pipe.enable_model_cpu_offload()  # save some VRAM by offloading the model to CPU
    print(f"loaded {args.generator_model!r}")

    with open(args.manifest) as f:
        examples = [json.loads(line) for line in f if line.strip()]

    output_dir = Path(args.output_dir)
    for example_index, example in enumerate(examples):
        instructions = example["instructions"][: args.num_edits]
        current_image = Image.open(Path(args.manifest).parent / example["image"]).convert("RGB")  # relative to the manifest (absolute stays)

        example_dir = output_dir / f"example_{example_index + 1:02d}"
        example_dir.mkdir(parents=True, exist_ok=True)
        current_image.save(example_dir / "original.png")

        chain_images = [current_image]
        generator = torch.Generator(device=device).manual_seed(args.seed + example_index)
        for i, instruction in enumerate(instructions, start=1):
            current_image = pipe(
                image=current_image,
                prompt=instruction,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                generator=generator,
            ).images[0]
            current_image.save(example_dir / f"edit_{i:02d}.png")
            chain_images.append(current_image)

        widths, heights = zip(*(img.size for img in chain_images))
        chain_image = Image.new("RGB", (sum(widths), max(heights)))
        x = 0
        for img in chain_images:
            chain_image.paste(img, (x, 0))
            x += img.width
        chain_image.save(example_dir / "chain.png")

        print(f"example {example_index + 1}/{len(examples)} done")

    print("black-box inference complete")


if __name__ == "__main__":
    main()
