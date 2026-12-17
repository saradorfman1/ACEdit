"""Build the CommonCatalog CC-BY candidate pool, from metadata only (no image bytes).

CommonCatalog (common-canvas/commoncatalog-cc-by, 14.6M YFCC Flickr photos,
CC BY) is stored as ~5,600 parquet files of ~4 GB, partitioned by
`least_dim_range` and `aspect_ratio_bucket` (height-width, e.g. `13-18` is a
4:3 landscape). Inside a file, each row group ("block", ~114 images) is
roughly sorted by photo id, i.e. upload time; uploaders are well mixed
within a block. Image bytes are fetched per block, so the later download
cost is set by how many blocks the final picks touch.

Sampling, to keep the pool close to the eligible distribution:

* eligible partitions: short side >= 768 and a 4:3..3:2 aspect (either
  orientation), so a center crop to 1152x864 / 864x1152 trims at most ~11%;
* `--num-blocks` files are drawn without replacement, weighted by their size
  in bytes, and one random block is read from each. Blocks are a fixed
  ~135 MB, so a file's byte size is proportional to its number of blocks and
  every block is equally likely; a block then holds more rows the lower its
  resolution (~400 at 768-1024 vs ~47 at 2048-4096), which makes every image
  equally likely. (Weighting by row count would over-sample low-res files
  ~3x.) One block per file spreads the pool over upload time;
* each row is filtered again on its own width/height.

Inputs (`--cache-dir`): `tree.json` ([path, bytes] per parquet file) and
`rowcounts.json` ({path: num_rows}); both are fetched once from the Hub if
missing.

Writes `<cache-dir>/pool.jsonl` (one row per candidate: block, photo id,
uploader, BLIP2 caption, title, tags, user description, size, attribution
fields) and `manifests/commoncatalog/pool_blocks.json` (the sampled blocks and
summary counts, enough to rebuild the pool).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "common-canvas/commoncatalog-cc-by"
MIN_SHORT_SIDE = 768
ASPECT_RANGE = (1.25, 1.56)  # long/short; 4:3 = 1.333, 3:2 = 1.5
ELIGIBLE_LEAST_DIM = ("768-1024", "1024-2048", "2048-4096", "4096+")
ELIGIBLE_ASPECT = ("13-18", "13-19", "18-13", "19-13", "7-9", "9-7")
COLUMNS = ["photoid", "uid", "unickname", "title", "usertags", "caption", "blip2_caption", "width", "height",
           "datetaken", "licensename", "licenseurl", "pageurl", "sha256"]


def hub_fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def parquet(fs, path: str):
    import pyarrow.parquet as pq

    return pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}"))


def load_index(cache_dir: Path, fs, workers: int) -> dict[str, int]:
    tree_path, counts_path = cache_dir / "tree.json", cache_dir / "rowcounts.json"
    if not tree_path.exists():
        from huggingface_hub import HfApi

        files = [f for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True) if f.path.endswith(".parquet")]
        tree_path.write_text(json.dumps([[f.path, f.size] for f in files]))
    tree = json.loads(tree_path.read_text())
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
    todo = [p for p, _ in tree if counts.get(p, -1) < 0]
    if todo:
        print(f"  reading {len(todo)} parquet footers for row counts", file=sys.stderr)

        def rows(p):
            try:
                return p, parquet(fs, p).metadata.num_rows
            except Exception:
                return p, -1

        with ThreadPoolExecutor(workers) as ex:
            counts.update(dict(ex.map(rows, todo)))
        counts_path.write_text(json.dumps(counts))
    return counts


def partition(path: str) -> tuple[str, str]:
    m = re.match(r"\d/least_dim_range=([^/]+)/aspect_ratio_bucket=([^/]+)/", path)
    return m[1], m[2]


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", urllib.parse.unquote_plus(text or "")).strip()


def read_block(fs, path: str, seed: int) -> tuple[dict, list[dict]]:
    f = parquet(fs, path)
    rg = random.Random(f"{seed}:{path}").randrange(f.metadata.num_row_groups)
    rows = f.read_row_group(rg, columns=COLUMNS).to_pylist()
    block = {"file": path, "row_group": rg, "rows": len(rows)}
    out = []
    for i, r in enumerate(rows):
        w, h = r["width"], r["height"]
        if min(w, h) < MIN_SHORT_SIDE or not ASPECT_RANGE[0] <= max(w, h) / min(w, h) <= ASPECT_RANGE[1]:
            continue
        out.append({
            "photoid": r["photoid"], "file": path, "row_group": rg, "row": i,
            "uid": r["uid"], "unickname": clean(r["unickname"]),
            "blip2_caption": r["blip2_caption"], "title": clean(r["title"]),
            "usertags": clean(r["usertags"]), "description": clean(r["caption"])[:500],
            "width": w, "height": h, "datetaken": str(r["datetaken"]),
            "licensename": r["licensename"], "licenseurl": r["licenseurl"], "pageurl": r["pageurl"],
            "sha256": r["sha256"],
        })
    block["eligible"] = len(out)
    return block, out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "commoncatalog")
    p.add_argument("--blocks-out", type=Path, default=ROOT / "manifests" / "commoncatalog" / "pool_blocks.json")
    p.add_argument("--num-blocks", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6, help="Parallel Hub reads; the Hub rate-limits (429) above ~16.")
    args = p.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    fs = hub_fs()
    counts = load_index(args.cache_dir, fs, args.workers)
    sizes = dict(map(tuple, json.loads((args.cache_dir / "tree.json").read_text())))
    eligible = sorted(p for p, n in counts.items()
                      if n > 0 and partition(p)[0] in ELIGIBLE_LEAST_DIM and partition(p)[1] in ELIGIBLE_ASPECT)
    print(f"{len(eligible)} eligible files, {sum(counts[p] for p in eligible):,} rows", file=sys.stderr)

    # Byte-weighted sampling without replacement (Efraimidis-Spirakis keys).
    rng = random.Random(args.seed)
    files = sorted(eligible, key=lambda p: rng.random() ** (1 / sizes[p]), reverse=True)[:args.num_blocks]

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(lambda f: read_block(fs, f, args.seed), files))
    blocks = [b for b, _ in results]
    pool = [r for _, rows in results for r in rows]

    with (args.cache_dir / "pool.jsonl").open("w") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    uploaders = collections.Counter(r["uid"] for r in pool)
    summary = {
        "seed": args.seed, "num_blocks": len(blocks), "rows_read": sum(b["rows"] for b in blocks), "pool": len(pool),
        "uploaders": len(uploaders), "max_per_uploader": max(uploaders.values()),
        "least_dim": dict(collections.Counter(partition(r["file"])[0] for r in pool)),
        "aspect_bucket": dict(collections.Counter(partition(r["file"])[1] for r in pool)),
        "portrait": sum(r["height"] > r["width"] for r in pool),
    }
    args.blocks_out.parent.mkdir(parents=True, exist_ok=True)
    args.blocks_out.write_text(json.dumps({"summary": summary, "blocks": blocks}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
