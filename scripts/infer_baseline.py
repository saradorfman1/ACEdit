"""Standalone no-LoRA baseline inference: run a fixed manifest through the
plain, pretrained FLUX.2 Klein generator exactly as loaded from
`--generator-model`, with no LoRA ever attached and no checkpoint ever
loaded.

Sibling to `scripts/infer_from_checkpoint.py` (never modified by this
module), for the "what does the untrained/base model do on this manifest"
comparison case -- unlike that script, there is no `--checkpoint` argument,
no LoRA setup, and no generator-only checkpoint loader here at all, only
model loading, CLI parsing, and orchestration.

Reuses, completely unmodified: `editing_dmd.klein_editor.run_multi_edit_rollout`
(both propagation modes -- see `--vae-roundtrip` below),
`scripts/train_editing_dmd.py`'s `build_dataset`/`_horizontal_chain_image`/
`_require_cuda`, and `scripts/infer_from_checkpoint.py`'s `load_generator_pipe`
(generator-only pipeline construction) and `_per_example_generator`
(deterministic per-example seeding).

`--vae-roundtrip` (default off) is forwarded directly to
`run_multi_edit_rollout`'s own `vae_roundtrip` kwarg -- an explicit ablation
of the normal no-VAE-roundtrip propagation (EDITING_DMD_DESIGN.md section 6):
edit e>1 conditioned on edit (e-1)'s DECODED image instead of its raw output
state. See `run_multi_edit_rollout`'s own docstring for the full behavior;
this script adds no propagation logic of its own, only forwards the flag.

Usage:
    python scripts/infer_baseline.py \\
        --manifest path/to/manifest.jsonl --num-edits 20 \\
        --output-dir runs/baseline_no_lora
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.dataset import EditManifestDataset  # noqa: E402
from editing_dmd.klein_editor import run_multi_edit_rollout  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_from_checkpoint import _per_example_generator, load_generator_pipe  # noqa: E402
from train_editing_dmd import (  # noqa: E402
    _horizontal_chain_image,
    _require_cuda,
    build_dataset,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-edits", type=int, required=True)

    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Base seed; example i uses seed + i.")
    parser.add_argument(
        "--vae-roundtrip", action="store_true",
        help="Forwarded directly to run_multi_edit_rollout's vae_roundtrip kwarg. Default: off.",
    )
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    """Raise on any invalid argument, before touching the dataset or loading
    any model.
    """
    if args.num_edits < 1:
        raise ValueError(f"--num-edits must be >= 1, got {args.num_edits}")
    if args.num_inference_steps < 1:
        raise ValueError(f"--num-inference-steps must be >= 1, got {args.num_inference_steps}")


def run_baseline_inference(
    generator_pipe,
    dataset: EditManifestDataset,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 4,
    seed: int = 0,
    vae_roundtrip: bool = False,
    rollout_fn=run_multi_edit_rollout,
    device: str = "cuda",
) -> None:
    """Run every example in `dataset` through `generator_pipe` exactly as
    loaded -- no LoRA, no checkpoint -- sequentially (one example at a time,
    to keep peak memory low). `vae_roundtrip` is forwarded verbatim to
    `rollout_fn`. Puts the generator transformer in eval mode for the
    duration and restores its prior mode afterward, even on failure. Saves
    `original.png`, every `edit_XX.png`, and a native-resolution `chain.png`
    per example under `<output_dir>/example_XX/`.
    """
    was_training = generator_pipe.transformer.training
    generator_pipe.transformer.eval()
    try:
        output_dir = Path(output_dir)
        for example_index in range(len(dataset)):
            sample = dataset[example_index]
            example_dir = output_dir / f"example_{example_index + 1:02d}"
            example_dir.mkdir(parents=True, exist_ok=True)

            example_generator = _per_example_generator(seed, example_index, device=device)
            results = rollout_fn(
                generator_pipe, sample.image, sample.instructions,
                num_inference_steps=num_inference_steps, generator=example_generator, decode_all=True,
                vae_roundtrip=vae_roundtrip,
            )

            sample.image.save(example_dir / "original.png")
            chain_images = [sample.image]
            for i, result in enumerate(results, start=1):
                result.image.save(example_dir / f"edit_{i:02d}.png")
                chain_images.append(result.image)

            chain_image = _horizontal_chain_image(chain_images)
            chain_image.save(example_dir / "chain.png")
    finally:
        generator_pipe.transformer.train(was_training)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_args(args)

    dataset = build_dataset(args.manifest, args.num_edits)
    output_dir = Path(args.output_dir)
    dtype = torch.bfloat16

    _require_cuda()

    generator_pipe = load_generator_pipe(args.generator_model, device="cuda", dtype=dtype)
    print(f"loaded plain generator {args.generator_model!r} (no LoRA, no checkpoint)")

    print(f"running baseline inference on {len(dataset)} example(s)... (vae_roundtrip={args.vae_roundtrip})")
    run_baseline_inference(
        generator_pipe, dataset, output_dir,
        num_inference_steps=args.num_inference_steps, seed=args.seed, vae_roundtrip=args.vae_roundtrip,
    )
    print("baseline inference complete")


if __name__ == "__main__":
    main()
