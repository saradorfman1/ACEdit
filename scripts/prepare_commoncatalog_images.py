"""Fetch and resize the selected CommonCatalog images (see `select_commoncatalog.py`).

CommonCatalog stores image bytes inside its parquet files, in row groups
("blocks") of a fixed ~135 MB. This reads only the `jpg` and `photoid`
columns of each block that holds a selected image -- one block read per
block, however many picks it holds -- and keeps just the selected rows, so
the ~50 GB streamed is never written to disk. Each kept JPEG is saved
untouched under `<data-dir>/raw/` and center-cropped/resized to 1152x864 or
864x1152 PNG under `<data-dir>/real/` (`ImageOps.fit`: a 3:2 source loses
~11% of its long side). Orientation is taken after EXIF transposition; when
it disagrees with the stored width/height the target is swapped and the row
is marked `exif_rotated`.

Many Flickr photos were uploaded sideways with no EXIF orientation to undo
it (about 1 in 10 here). `--rotations` (`manifests/commoncatalog/
rotations.jsonl`, one `{example_id, top, reason}` per sideways image, from a
visual review; `top` is where the scene's top currently points: left,
right or down) rotates those upright before cropping, which can swap the
target orientation.

Writes `manifests/commoncatalog/real_images.jsonl` (example_id, bucket,
reserve, image path, size, sha256 of the PNG, exif_rotated, rotation).
Re-running skips images already present -- an interrupted run only reads
the blocks that are still missing -- except that a PNG whose rotation
changed since the last run is regenerated.

Usage:

    python scripts/prepare_commoncatalog_images.py --data-dir data/commoncatalog_subset
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
REPO = "common-canvas/commoncatalog-cc-by"
SIZES = ((1152, 864), (864, 1152))
# Where the scene's top points -> the transpose that makes it upright.
ROTATIONS = {"left": Image.Transpose.ROTATE_270, "right": Image.Transpose.ROTATE_90, "down": Image.Transpose.ROTATE_180}


def fetch_block(fs, path: str, row_group: int, wanted: dict[int, Path], retries: int = 4) -> None:
    """Write each wanted photo's JPEG bytes (keyed by photoid) from one block to its destination."""
    import pyarrow.parquet as pq

    for attempt in range(retries):
        try:
            f = pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}"))
            table = f.read_row_group(row_group, columns=["photoid", "jpg"])
            break
        except Exception as e:  # Hub 429s and dropped connections
            if attempt == retries - 1:
                raise
            print(f"  retry {path}#{row_group}: {e}", file=sys.stderr)
            time.sleep(30 * (attempt + 1))
    for photoid, jpg in zip(table.column("photoid").to_pylist(), table.column("jpg").to_pylist()):
        dest = wanted.get(photoid)
        if dest is None:
            continue
        data = jpg["bytes"] if isinstance(jpg, dict) else jpg
        dest.with_suffix(".part").write_bytes(data)
        dest.with_suffix(".part").rename(dest)
    missing = [pid for pid, dest in wanted.items() if not dest.exists()]
    if missing:
        raise SystemExit(f"{path}#{row_group}: photoids {missing} not found in the block")


def resize(src: Path, dest: Path, top: str | None) -> tuple[int, int]:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if top:
            im = im.transpose(ROTATIONS[top])
        size = SIZES[im.height > im.width]
        ImageOps.fit(im, size, method=Image.LANCZOS).save(dest, format="PNG")
    return size


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", type=Path, default=ROOT / "manifests" / "commoncatalog" / "selection.jsonl")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "manifests" / "commoncatalog" / "real_images.jsonl")
    p.add_argument("--rotations", type=Path, default=ROOT / "manifests" / "commoncatalog" / "rotations.jsonl")
    p.add_argument("--workers", type=int, default=4, help="Parallel block reads; the Hub rate-limits (429) above ~16.")
    args = p.parse_args()

    from huggingface_hub import HfFileSystem

    selection = [json.loads(line) for line in args.selection.open()]
    raw_dir, real_dir = args.data_dir / "raw", args.data_dir / "real"
    raw_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    blocks = collections.defaultdict(dict)
    for row in selection:
        dest = raw_dir / f"{row['example_id']}.jpg"
        if not dest.exists():
            blocks[(row["file"], row["row_group"])][row["photoid"]] = dest
    print(f"{len(selection)} images, {len(blocks)} blocks to read", file=sys.stderr)
    fs = HfFileSystem()
    done = 0

    def run(item):
        nonlocal done
        (path, rg), wanted = item
        fetch_block(fs, path, rg, wanted)
        done += 1
        if done % 25 == 0:
            print(f"  read {done}/{len(blocks)} blocks", file=sys.stderr)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, sorted(blocks.items())))

    rotations = {}
    if args.rotations.exists():
        rotations = {r["example_id"]: r["top"] for r in map(json.loads, args.rotations.open())}
        unknown = set(rotations) - {row["example_id"] for row in selection}
        bad = {t for t in rotations.values() if t not in ROTATIONS}
        if unknown or bad:
            raise SystemExit(f"{args.rotations}: unknown example_ids {sorted(unknown)[:5]} / tops {sorted(bad)}")
    previous = {r["example_id"]: r.get("rotation") for r in map(json.loads, args.output.open())} if args.output.exists() else {}

    rows = []
    for i, row in enumerate(selection, start=1):
        src, dest = raw_dir / f"{row['example_id']}.jpg", real_dir / f"{row['example_id']}.png"
        top = rotations.get(row["example_id"])
        if dest.exists() and previous.get(row["example_id"]) == top:
            with Image.open(dest) as im:
                width, height = im.size
        else:
            width, height = resize(src, dest, top)
        rows.append({
            "example_id": row["example_id"],
            "bucket": row["bucket"],
            "reserve": row["reserve"],
            "image": manifest_relative(dest, args.output),
            "width": width,
            "height": height,
            "exif_rotated": top is None and (width, height) != (row["target_width"], row["target_height"]),
            "rotation": top,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        })
        if i % 200 == 0:
            print(f"  resized {i}/{len(selection)}", file=sys.stderr)

    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} images to {real_dir} and index {args.output} "
          f"({sum(r['exif_rotated'] for r in rows)} EXIF-rotated, {sum(bool(r['rotation']) for r in rows)} rotated upright)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
