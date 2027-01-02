"""Generate the synthetic counterpart of each prepared DOCCI image from its caption.

For every image in `manifests/docci/real_images.jsonl` (the 1000 main picks
plus the reserve, so a later swap never needs a regeneration), this renders
its DOCCI caption with FLUX.2 Klein text-to-image at the real image's exact
size (1152x864 / 864x1152). Settings match the 96-image synthetic
training set: the distilled FLUX.2-klein-9B, 28 steps, guidance
4.0 (a no-op on the distilled checkpoint, kept only to record the same
settings), batch size 1. Each image's seed is its DOCCI number
(`train_01255` -> 1255), so any single image can be regenerated alone.

Sharding: `--num-shards N --shard-index i` takes every N-th image starting
at i (interleaved, so shards get an even landscape/portrait mix). Existing
outputs are skipped, so an interrupted or failed shard can simply be rerun.
Per-shard records go to `<output-dir>/records/shard_XXX.jsonl`; `--merge`
combines them into `manifests/docci/synth_images.jsonl` once all shards are
done.

Usage (one process per shard, e.g. a SLURM array):

    python scripts/generate_docci_synthetic.py --num-shards 25 --shard-index $SLURM_ARRAY_TASK_ID
    python scripts/generate_docci_synthetic.py --merge
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCCI = ROOT / "manifests" / "docci"
MODEL = "black-forest-labs/FLUX.2-klein-9B"


def load_jobs(real_images: Path, selection: Path) -> list[dict]:
    captions = {}
    for line in selection.open():
        row = json.loads(line)
        captions[row["example_id"]] = row["caption"]
    jobs = []
    for line in real_images.open():
        row = json.loads(line)
        jobs.append({**row, "caption": captions[row["example_id"]], "seed": int(row["example_id"].split("_")[1])})
    return sorted(jobs, key=lambda j: j["example_id"])


def generate(args: argparse.Namespace) -> None:
    import torch
    from diffusers import Flux2KleinPipeline

    jobs = load_jobs(args.real_images, args.selection)[args.shard_index::args.num_shards]
    out_dir = args.output_dir / "images"
    rec_dir = args.output_dir / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (out_dir / f"{j['example_id']}.png").exists()]
    print(f"Shard {args.shard_index}/{args.num_shards}: {len(jobs)} images, {len(todo)} to generate", flush=True)

    rec_path = rec_dir / f"shard_{args.shard_index:03d}.jsonl"
    if todo:
        pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        for i, job in enumerate(todo, start=1):
            t0 = time.time()
            image = pipe(
                prompt=job["caption"],
                height=job["height"],
                width=job["width"],
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                generator=torch.Generator(device="cpu").manual_seed(job["seed"]),
            ).images[0]
            path = out_dir / f"{job['example_id']}.png"
            image.save(path.with_suffix(".tmp.png"))
            path.with_suffix(".tmp.png").rename(path)
            print(f"  {i}/{len(todo)} {job['example_id']} {job['width']}x{job['height']} {time.time() - t0:.1f}s", flush=True)

    # Rewrite the shard's records from what is on disk, so reruns stay consistent.
    with rec_path.open("w") as f:
        for job in jobs:
            path = out_dir / f"{job['example_id']}.png"
            if path.exists():
                f.write(json.dumps({
                    "example_id": job["example_id"],
                    "bucket": job["bucket"],
                    "reserve": job["reserve"],
                    "image": manifest_relative(path, args.synth_index),
                    "width": job["width"],
                    "height": job["height"],
                    "seed": job["seed"],
                    "model": args.model,
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }) + "\n")


def merge(args: argparse.Namespace) -> None:
    expected = {j["example_id"] for j in load_jobs(args.real_images, args.selection)}
    rows = {}
    for rec in sorted((args.output_dir / "records").glob("shard_*.jsonl")):
        for line in rec.open():
            row = json.loads(line)
            rows[row["example_id"]] = row
    missing = sorted(expected - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} images not generated yet, e.g. {missing[:5]}; rerun the failed shards")
    with args.synth_index.open("w") as f:
        for eid in sorted(rows):
            f.write(json.dumps(rows[eid]) + "\n")
    print(f"Wrote {len(rows)} records to {args.synth_index}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real-images", type=Path, default=DOCCI / "real_images.jsonl")
    p.add_argument("--selection", type=Path, default=DOCCI / "selection.jsonl")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/docci_subset/synth")
    p.add_argument("--synth-index", type=Path, default=DOCCI / "synth_images.jsonl")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--num-inference-steps", type=int, default=28)
    p.add_argument("--guidance-scale", type=float, default=4.0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--merge", action="store_true", help="Combine per-shard records into --synth-index.")
    args = p.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit(f"--shard-index must be in [0, {args.num_shards - 1}]")
    merge(args) if args.merge else generate(args)


if __name__ == "__main__":
    main()
