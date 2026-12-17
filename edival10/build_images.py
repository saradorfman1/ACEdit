"""Rebuild the 250 EdiVal-10 source photos from the public GEdit-Bench release (MIT license).

Each photo is GEdit-Bench's `input_image_raw`, numbered over the English rows after de-duplicating identical raw
images (md5 of the bytes, in shard order; `gedit_index` in edival10.jsonl), then EXIF-transposed, converted to RGB,
center-cropped to a square and resized to 1024x1024 with LANCZOS. Every rebuilt photo is checked against
sources.sha256 (sha256 of its RGB pixel bytes), so a PIL difference fails loudly instead of silently changing the
benchmark input.

    hf download stepfun-ai/GEdit-Bench --repo-type dataset --local-dir <G>      # <G> then holds data-*.arrow
    python edival10/build_images.py --gedit <G>                                 # writes edival10/images/<id>.png

Pillow 10.4, 11.3 and 12.2 reproduce every photo; Pillow 13 resizes 68 of them differently and the check fails.
"""
import argparse
import glob
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pyarrow as pa
import PIL
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent


def pixel_sha(img):
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gedit", required=True, help="directory with GEdit-Bench's data-*.arrow")
    ap.add_argument("--out", default=str(HERE / "images"))
    args = ap.parse_args(argv)
    chains = [json.loads(line) for line in open(HERE / "edival10.jsonl")]
    want = {name: sha for sha, name in (line.split() for line in open(HERE / "sources.sha256"))}
    need = {c["gedit_index"] for c in chains}

    raw_by_n, seen = {}, set()
    shards = sorted(glob.glob(os.path.join(args.gedit, "data-*.arrow")))
    if not shards:
        raise SystemExit(f"no data-*.arrow under {args.gedit}")
    for shard in shards:
        for rec in pa.ipc.open_stream(shard).read_all().to_pylist():
            if rec["instruction_language"] != "en":
                continue
            raw = rec["input_image_raw"]["bytes"]
            md5 = hashlib.md5(raw).hexdigest()
            if md5 in seen:
                continue
            seen.add(md5)
            if len(seen) - 1 in need:
                raw_by_n[len(seen) - 1] = raw

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = []
    for c in chains:
        dst = out / f"{c['id']}.png"
        if not dst.exists():
            with Image.open(io.BytesIO(raw_by_n[c["gedit_index"]])) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                ImageOps.fit(img, (1024, 1024), Image.LANCZOS).save(dst)
        if pixel_sha(Image.open(dst)) != want[dst.name]:
            bad.append(dst.name)
    if bad:
        raise SystemExit(f"{len(bad)} photos differ from the benchmark's pixels, e.g. {bad[:3]}; "
                         f"do not evaluate on them (Pillow {PIL.__version__}; use Pillow < 13, or download edival10_images.zip)")
    print(f"{len(chains)} photos in {out}, all pixel-identical to the benchmark")
    return 0


if __name__ == "__main__":
    sys.exit(main())
