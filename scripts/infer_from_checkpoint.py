"""Standalone inference: run a fixed manifest through a trained Editing-DMD
generator checkpoint, saving every original/edit/chain image, without
touching training/validation state at all.

Unlike `scripts/validate_from_checkpoint.py` (which loads generator AND
fake_score AND real_score, plus both optimizers, because
`editing_dmd.checkpointing.load_checkpoint` requires all of them), this
script loads ONLY the generator pipeline and only its
`generator_lora_state_dict` -- no fake_score/real_score pipe is ever
constructed, and no optimizer is ever constructed or touched. This is
therefore a plain inference entrypoint, not a training-adjacent validation
tool: there is no wandb logging, no `generator_updates` milestone label, and
no baseline (no-LoRA) mode.

Reuses, completely unmodified: `editing_dmd.dataset.EditManifestDataset`
(via `scripts/train_editing_dmd.py`'s already-tested `build_dataset`),
`editing_dmd.lora_setup.attach_lora`/`LoraSettings`,
`editing_dmd.klein_editor.run_multi_edit_rollout` (the no-VAE-roundtrip
multi-edit inference path), and `scripts/train_editing_dmd.py`'s
`_horizontal_chain_image`/`_require_cuda`. This module adds no new
loss/rollout/LoRA logic of its own, only a generator-only checkpoint loader,
CLI parsing, and orchestration.

Usage:
    python scripts/infer_from_checkpoint.py \\
        --checkpoint runs/exp1/checkpoints/generator_update_0050.pt \\
        --manifest path/to/manifest.jsonl --num-edits 20 \\
        --output-dir runs/exp1/inference/generator_update_0050
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.checkpointing import load_lora_state_dict  # noqa: E402
from editing_dmd.dataset import EditManifestDataset  # noqa: E402
from editing_dmd.klein_editor import run_multi_edit_rollout  # noqa: E402
from editing_dmd.lora_setup import LoraSettings, attach_lora  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_editing_dmd import (  # noqa: E402
    _horizontal_chain_image,
    _require_cuda,
    build_dataset,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Path to a saved training checkpoint (.pt).")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-edits", type=int, required=True)

    parser.add_argument("--model-family", choices=("flux2", "klein", "fibo"), default="flux2",
                        help="flux2 (or klein, training's name) or fibo: FIBO 2.0 (BriaFibo2Pipeline, the FIBO environment); its manifest's instructions are "
                             "VGL prompts (scripts/fibo/build_vgl_chain_manifest.py)")
    parser.add_argument("--generator-model", default=None,
                        help="default: black-forest-labs/FLUX.2-klein-9B, or briaai/Fibo-2.0-edit-turbo for fibo")
    parser.add_argument("--max-sequence-length", type=int, default=8192,
                        help="fibo only: the text encoder's window (the pipeline's default 4096 truncates long VGL prompts)")
    parser.add_argument("--num-inference-steps", type=int, default=4)

    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)

    parser.add_argument("--seed", type=int, default=0, help="Base seed; example i uses seed + i.")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    """Raise on any invalid argument, before touching the dataset or loading
    any model -- checked here rather than left to argparse/downstream so a
    bad value fails clearly and immediately.
    """
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"--checkpoint {args.checkpoint!r} does not exist")
    if args.num_edits < 1:
        raise ValueError(f"--num-edits must be >= 1, got {args.num_edits}")
    if args.num_inference_steps < 1:
        raise ValueError(f"--num-inference-steps must be >= 1, got {args.num_inference_steps}")
    if args.lora_rank <= 0:
        raise ValueError(f"--lora-rank must be > 0, got {args.lora_rank}")
    if args.lora_alpha <= 0:
        raise ValueError(f"--lora-alpha must be > 0, got {args.lora_alpha}")
    if not (0.0 <= args.lora_dropout < 1.0):
        raise ValueError(f"--lora-dropout must be in [0, 1), got {args.lora_dropout}")


def load_generator_pipe(
    generator_model: str, device: str, dtype: torch.dtype, pipeline_cls=Flux2KleinPipeline,
):
    """Load ONLY the generator pipeline -- no fake_score/real_score pipe is
    ever constructed. `pipeline_cls` is injectable for testing without
    downloading real checkpoints.
    """
    return pipeline_cls.from_pretrained(generator_model, torch_dtype=dtype).to(device)


@dataclass
class LoadedGeneratorCheckpoint:
    step: int


def load_generator_checkpoint(
    path: str, generator_pipe, *, map_location=None,
) -> LoadedGeneratorCheckpoint:
    """Load ONLY `generator_lora_state_dict` from a checkpoint written by
    `editing_dmd.checkpointing.save_checkpoint` -- `fake_score_lora_state_dict`
    and both optimizer state dicts are ignored entirely, and neither a
    fake_score pipe nor any optimizer is ever constructed here.
    `generator_pipe` must already have `attach_lora` applied (the "default"
    adapter must already exist -- this restores an existing adapter's
    values, it does not create a new one).

    `weights_only=True`: checkpoints hold only tensors, numbers, strings and
    containers, so loading one (e.g. downloaded) runs no pickled code. The LoRA
    load is strict (`load_lora_state_dict`): keys that do not match the
    adapter raise instead of leaving the zero-init LoRA, i.e. the base
    model, to be evaluated.
    """
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    load_lora_state_dict(generator_pipe.transformer, checkpoint["generator_lora_state_dict"], name="generator")
    return LoadedGeneratorCheckpoint(step=checkpoint["step"])


def _per_example_generator(seed: int, example_index: int, device: str = "cuda") -> torch.Generator:
    """Deterministic per-example seed (`seed + example_index`), freshly
    built for every example -- never advanced/reused across examples.
    """
    return torch.Generator(device=device).manual_seed(seed + example_index)


def run_inference(
    generator_pipe,
    dataset: EditManifestDataset,
    output_dir: str | Path,
    *,
    num_inference_steps: int = 4,
    seed: int = 0,
    rollout_fn=run_multi_edit_rollout,
    device: str = "cuda",
) -> None:
    """Run every example in `dataset` through `generator_pipe`, sequentially
    (one example at a time, to keep peak memory low), using the no-VAE-
    roundtrip multi-edit inference path. Puts the generator transformer in
    eval mode for the duration and restores its prior mode afterward, even
    on failure. Saves `original.png`, every `edit_XX.png`, and a
    native-resolution `chain.png` per example under
    `<output_dir>/example_XX/`.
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

    if args.model_family == "fibo":
        from diffusers import BriaFibo2Pipeline
        generator_pipe = load_generator_pipe(args.generator_model or "briaai/Fibo-2.0-edit-turbo", device="cuda",
                                             dtype=dtype, pipeline_cls=BriaFibo2Pipeline)
        generator_pipe.tokenizer_max_length = args.max_sequence_length
    else:
        generator_pipe = load_generator_pipe(args.generator_model or "black-forest-labs/FLUX.2-klein-9B",
                                             device="cuda", dtype=dtype)
    lora_settings = LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)
    attach_lora(generator_pipe.transformer, lora_settings)

    # map_location="cpu": the checkpoint also contains fake_score_lora_state_dict
    # and both optimizer state dicts, which are never read here (see
    # load_generator_checkpoint) but would otherwise still be deserialized
    # straight onto the GPU by default -- forcing CPU here means the unused
    # state never touches GPU memory at all.
    loaded = load_generator_checkpoint(args.checkpoint, generator_pipe, map_location="cpu")
    print(f"loaded generator checkpoint {args.checkpoint!r}: step={loaded.step}")

    print(f"running inference on {len(dataset)} example(s)...")
    run_inference(
        generator_pipe, dataset, output_dir,
        num_inference_steps=args.num_inference_steps, seed=args.seed,
    )
    print("inference complete")


if __name__ == "__main__":
    main()
