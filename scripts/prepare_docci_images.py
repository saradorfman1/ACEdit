"""Fetch and resize the selected DOCCI images (see `select_docci.py`).

DOCCI distributes its images only as one ~7.6 GB tarball in unsorted order,
so this streams the whole archive once and keeps just the selected
`example_id`s -- the tarball itself is never written to disk. Each kept
image is saved untouched under `<data-dir>/raw/` and resized to the target
size recorded in the selection (1152x864 or 864x1152: exact 4:3, ~1 MP,
multiples of 16 so the Klein pipeline does no further cropping) as PNG
under `<data-dir>/real/`. Sources that are a pixel off 4:3 (e.g. 2048x1535)
get the minimal center crop from `ImageOps.fit`.

Writes `manifests/docci/real_images.jsonl` (example_id, bucket, reserve,
image path, size, sha256 of the PNG). Re-running skips images already
present, so an interrupted download only needs the missing ones.

Usage:

    python scripts/prepare_docci_images.py --data-dir data/docci_subset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
TAR_URL = "https://storage.googleapis.com/docci/data/docci_images.tar.gz"


def stream_selected(tar_url: str, wanted: dict[str, Path]) -> None:
    """Copy each wanted archive member (keyed by its basename) to its destination path."""
    remaining = {name: dest for name, dest in wanted.items() if not dest.exists()}
    if not remaining:
        return
    print(f"Streaming {tar_url} for {len(remaining)} images", file=sys.stderr)
    with urllib.request.urlopen(tar_url) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
        seen = 0
        for member in tar:
            seen += 1
            if seen % 2000 == 0:
                print(f"  scanned {seen} members, {len(remaining)} still wanted", file=sys.stderr)
            dest = remaining.pop(Path(member.name).name, None) if member.isfile() else None
            if dest is None:
                continue
            # Write to a fixed destination chosen by us; the member's own path is never used.
            tmp = dest.with_suffix(".part")
            with tar.extractfile(member) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.rename(dest)
            if not remaining:
                break
    if remaining:
        raise SystemExit(f"{len(remaining)} selected images not found in the archive, e.g. {sorted(remaining)[:5]}")


def resize_to_target(src: Path, dest: Path, width: int, height: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if (im.width >= im.height) != (width >= height):
            raise ValueError(f"{src.name}: orientation {im.size} does not match target {width}x{height}")
        ImageOps.fit(im, (width, height), method=Image.LANCZOS).save(dest, format="PNG")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", type=Path, default=ROOT / "manifests" / "docci" / "selection.jsonl")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "manifests" / "docci" / "real_images.jsonl")
    p.add_argument("--tar-url", default=TAR_URL)
    args = p.parse_args()

    selection = [json.loads(line) for line in args.selection.open()]
    raw_dir, real_dir = args.data_dir / "raw", args.data_dir / "real"
    raw_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)

    stream_selected(args.tar_url, {row["image_file"]: raw_dir / row["image_file"] for row in selection})

    rows = []
    for i, row in enumerate(selection, start=1):
        dest = real_dir / f"{row['example_id']}.png"
        if not dest.exists():
            resize_to_target(raw_dir / row["image_file"], dest, row["target_width"], row["target_height"])
        rows.append({
            "example_id": row["example_id"],
            "bucket": row["bucket"],
            "reserve": row["reserve"],
            "image": manifest_relative(dest, args.output),
            "width": row["target_width"],
            "height": row["target_height"],
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        })
        if i % 200 == 0:
            print(f"  resized {i}/{len(selection)}", file=sys.stderr)

    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(rows)} images to {real_dir} and index {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
