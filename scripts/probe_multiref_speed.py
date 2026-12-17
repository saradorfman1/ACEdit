"""Time and peak memory of one training iteration per conditioning arm (editing_dmd.multiref), on the paper's STAC
recipe (2x LR), with the models loaded once: for each arm one generator-update iteration (DMD rollout with grad + fake update)
and one fake-only iteration, on a 10-edit training sample. Per student update (R=5) the cost is about one generator
iteration plus four fake-only ones. An arm that runs out of memory is reported and skipped.

    python scripts/probe_multiref_speed.py --manifest <train manifest> [--arms prev,anchor,prevref]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_editing_dmd import build_dataset, load_pipes, setup_trainability  # noqa: E402
from editing_dmd.lora_setup import LoraSettings  # noqa: E402
from editing_dmd.stac_conditioning import attach_stac  # noqa: E402
from editing_dmd.training_step import make_optimizers, run_training_step  # noqa: E402

ARMS = {
    "prev": {},
    "anchor": {"student_refs": "anchor"},
    "prevref": {"score_history": "prev"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--arms", default="prev,anchor,prevref")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dtype = torch.bfloat16
    gen, fake, real = load_pipes("black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/FLUX.2-klein-base-9B",
                                 "black-forest-labs/FLUX.2-klein-base-9B", device="cuda", dtype=dtype)
    setup_trainability(gen, fake, real, LoraSettings(rank=16, alpha=16, dropout=0.0))
    attach_stac(fake.transformer, ["gen_step", "edit"], num_tokens=4)
    gopt, fopt = make_optimizers(gen, fake, generator_lr=4e-5, fake_score_lr=8e-6, generator_betas=(0.0, 0.999),
                                 fake_score_betas=(0.0, 0.999), weight_decay=0.01, fake_stac_lr_mult=10)
    sample = build_dataset(args.manifest, 10)[0]
    rows = []
    for name in args.arms.split(","):  # an arm may repeat (e.g. prev last again: the first one includes warm-up)
        kw = ARMS[name]
        row = {"arm": name, **kw}
        for update_generator in (True, False):
            key = "gen_iter" if update_generator else "fake_iter"
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            try:
                run_training_step(gen, fake, real, gopt, fopt, sample.image, sample.instructions,
                                  update_generator=update_generator, num_inference_steps=4,
                                  generator=torch.Generator(device="cuda").manual_seed(0),
                                  generator_max_grad_norm=10.0, fake_score_max_grad_norm=10.0,
                                  sample_type=sample.type, generator_sample_type=sample.type,
                                  real_guidance_scale=2.0, **kw)
                torch.cuda.synchronize()
                row[key + "_s"] = round(time.time() - t0, 1)
            except torch.cuda.OutOfMemoryError:
                row[key + "_s"] = "OOM"
            row[key + "_peak_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)  # allocated, binary GiB
            gopt.zero_grad(set_to_none=True); fopt.zero_grad(set_to_none=True)
        if isinstance(row.get("gen_iter_s"), float) and isinstance(row.get("fake_iter_s"), float):
            row["min_per_update"] = round((row["gen_iter_s"] + 4 * row["fake_iter_s"]) / 60, 2)
        print(json.dumps(row), flush=True)
        rows.append(row)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
