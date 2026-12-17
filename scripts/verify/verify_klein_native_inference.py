"""EDITING_DMD_DESIGN.md section 12, stage 1: verify/reproduce native Klein
4-step inference.

Confirms that `editing_dmd.klein_editor.run_single_edit` reproduces the same
output as the stock `Flux2KleinPipeline.__call__`, by running both on the
same reference image / instruction / seed and comparing the decoded images.
This is the core sanity check for the custom denoising loop before trusting it
for anything else.

NOTE ON CHECKPOINT: this script defaults to whatever local FLUX.2 Klein
checkpoint is available (see --model below) purely to exercise the pipeline
*mechanics* (loop structure, packing, position IDs, reference-token
concatenation) -- it does not have to be the distilled
`black-forest-labs/FLUX.2-klein-4B` generator checkpoint named in
EDITING_DMD_DESIGN.md section 3. That checkpoint is not yet cached anywhere
accessible from this environment; fetch it separately before running anything
that depends on its specific weights (e.g. actual edit quality, not just loop
correctness).

Usage:
    python scripts/verify/verify_klein_native_inference.py \
        --model /path/to/FLUX.2-klein-base-4B \
        --image /path/to/reference.png \
        --instruction "add black sunglasses"

Requires: torch, diffusers (with Flux2 support), transformers, a real
FLUX.2 Klein checkpoint, and enough compute to run one forward pass per step
(GPU strongly recommended).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.klein_editor import run_single_edit  # noqa: E402

# editing_dmd/klein_editor.py is written against this pipeline class's
# reference-conditioning API. Do not assume a checkpoint actually declares it
# -- check (see inspect_checkpoint / EXPECTED_PIPELINE_CLASS below). Both
# checkpoints named in EDITING_DMD_DESIGN.md section 3
# (`black-forest-labs/FLUX.2-klein-4B` and
# `black-forest-labs/FLUX.2-klein-base-4B`) were confirmed (by reading their
# model_index.json) to declare this class, not the separate
# `Flux2KleinKVPipeline`.
EXPECTED_PIPELINE_CLASS = "Flux2KleinPipeline"


def inspect_checkpoint(model_id_or_path: str) -> dict:
    """Read model_index.json / transformer config / scheduler config directly
    from the checkpoint -- independent of whichever pipeline class we choose
    to load it with -- and report what the checkpoint itself declares.

    Only fetches these three small JSON files (not the model weights), so it
    can run, and fail fast, before committing to a full (large, slow) pipeline
    load.
    """

    def _load(filename: str) -> dict:
        local = Path(model_id_or_path) / filename
        path = local if local.is_file() else Path(hf_hub_download(repo_id=model_id_or_path, filename=filename))
        return json.loads(path.read_text())

    def _distill_keys(config: dict) -> dict:
        return {k: v for k, v in config.items() if "distill" in k.lower()}

    model_index = _load("model_index.json")
    transformer_config = _load("transformer/config.json")
    scheduler_config = _load("scheduler/scheduler_config.json")

    return {
        "pipeline_class": model_index.get("_class_name"),
        "transformer_class": transformer_config.get("_class_name"),
        "scheduler_class": scheduler_config.get("_class_name"),
        "transformer_distill_keys": _distill_keys(transformer_config),
        "scheduler_distill_keys": _distill_keys(scheduler_config),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local path or HF repo id for a FLUX.2 Klein checkpoint")
    parser.add_argument("--image", required=True, help="path to a reference PNG/JPEG")
    parser.add_argument("--instruction", default="add black sunglasses")
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="verify_klein_native_out")
    args = parser.parse_args()

    print(f"inspecting checkpoint config for {args.model} (config files only, no weights) ...")
    report = inspect_checkpoint(args.model)
    for key, value in report.items():
        print(f"  {key}: {value}")

    if report["pipeline_class"] != EXPECTED_PIPELINE_CLASS:
        print(
            f"STOP: checkpoint declares pipeline class '{report['pipeline_class']}', "
            f"not '{EXPECTED_PIPELINE_CLASS}'. editing_dmd/klein_editor.py assumes "
            f"{EXPECTED_PIPELINE_CLASS}'s reference-conditioning API and has "
            f"not been validated against this checkpoint's actual pipeline class."
        )
        sys.exit(1)

    if not report["transformer_distill_keys"] and not report["scheduler_distill_keys"]:
        print(
            "NOTE: no config key containing 'distill' found in transformer/ or "
            "scheduler/ config -- confirm separately whether this checkpoint is "
            "really the distilled generator rather than assuming it from its name."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"loading {args.model} on {device} ({dtype}) ...")
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe = pipe.to(device)

    reference_image = Image.open(args.image).convert("RGB")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Path A: stock pipeline __call__ ---
    gen_a = torch.Generator(device=device).manual_seed(args.seed)
    stock_out = pipe(
        image=reference_image,
        prompt=args.instruction,
        num_inference_steps=args.num_inference_steps,
        generator=gen_a,
        output_type="pil",
    )
    stock_image = stock_out.images[0]
    stock_image.save(out_dir / "stock_pipeline_output.png")

    # --- Path B: our run_single_edit ---
    gen_b = torch.Generator(device=device).manual_seed(args.seed)
    result = run_single_edit(
        pipe,
        args.instruction,
        reference_image=reference_image,
        num_inference_steps=args.num_inference_steps,
        generator=gen_b,
        decode_for_inspection=True,
    )
    result.image.save(out_dir / "custom_loop_output.png")

    # --- Compare ---
    import numpy as np

    a = np.asarray(stock_image, dtype=np.float32)
    b = np.asarray(result.image, dtype=np.float32)
    if a.shape != b.shape:
        print(f"SHAPE MISMATCH: stock={a.shape} custom={b.shape} -- investigate before trusting run_single_edit")
    else:
        diff = np.abs(a - b)
        print(f"pixel diff: mean={diff.mean():.4f} max={diff.max():.4f} (0-255 scale)")
        print("small (near-zero) diff is expected: same seed, same math, "
              "different code path for the final unpack/decode step")

    print(f"outputs written to {out_dir}/")


if __name__ == "__main__":
    main()
