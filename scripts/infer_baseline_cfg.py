"""Side-experiment addition: standalone no-LoRA baseline inference, like
`scripts/infer_baseline.py`, but with real classifier-free guidance --
`editing_dmd.klein_editor_cfg.run_multi_edit_rollout_cfg` instead of
`editing_dmd.klein_editor.run_multi_edit_rollout` -- for a "proper run" of
the non-distilled TEACHER model (`black-forest-labs/FLUX.2-klein-base-9B`),
matching diffusers' own default `guidance_scale=4.0` CFG behavior.

New file; does not modify `scripts/infer_baseline.py` or any other existing
code (see `editing_dmd/klein_editor_cfg.py`'s module docstring for why CFG
needed new code at all: `editing_dmd.klein_editor.klein_transformer_step`
deliberately implements only the unconditional forward pass).

Reuses, completely unmodified: `editing_dmd.klein_editor_cfg.
run_multi_edit_rollout_cfg`, `scripts/train_editing_dmd.py`'s
`build_dataset`/`_horizontal_chain_image`/`_require_cuda`, and
`scripts/infer_from_checkpoint.py`'s `load_generator_pipe` /
`_per_example_generator`.

Usage:
    python scripts/infer_baseline_cfg.py \\
        --manifest path/to/manifest.jsonl --num-edits 20 \\
        --generator-model black-forest-labs/FLUX.2-klein-base-9B \\
        --num-inference-steps 50 --guidance-scale 4.0 \\
        --output-dir runs/baseline_cfg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.dataset import EditManifestDataset  # noqa: E402
from editing_dmd.klein_editor_cfg import run_multi_edit_rollout_cfg  # noqa: E402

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

    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument(
        "--guidance-scale", type=float, default=4.0,
        help="Matches diffusers' Flux2KleinPipeline.__call__ default. Forwarded to "
        "run_multi_edit_rollout_cfg's guidance_scale kwarg.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base seed; example i uses seed + i.")
    parser.add_argument(
        "--vae-roundtrip", action="store_true",
        help="Forwarded directly to run_multi_edit_rollout_cfg's vae_roundtrip kwarg. Default: off.",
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


def run_baseline_inference_cfg(
    generator_pipe,
    dataset: EditManifestDataset,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 50,
    guidance_scale: float = 4.0,
    seed: int = 0,
    vae_roundtrip: bool = False,
    rollout_fn=run_multi_edit_rollout_cfg,
    device: str = "cuda",
) -> None:
    """CFG-enabled counterpart of `infer_baseline.run_baseline_inference` --
    identical orchestration, just calls `rollout_fn` with `guidance_scale`.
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
                num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                generator=example_generator, decode_all=True, vae_roundtrip=vae_roundtrip,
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

    print(
        f"running CFG baseline inference on {len(dataset)} example(s)... "
        f"(guidance_scale={args.guidance_scale}, vae_roundtrip={args.vae_roundtrip})"
    )
    run_baseline_inference_cfg(
        generator_pipe, dataset, output_dir,
        num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale,
        seed=args.seed, vae_roundtrip=args.vae_roundtrip,
    )
    print("CFG baseline inference complete")


if __name__ == "__main__":
    main()
