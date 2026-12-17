"""Turn the DOCCI selection plus a list of dropped images into the final 1000-image set.

Inputs:
* `manifests/docci/selection.jsonl` -- main picks and the reserve (`select_docci.py`).
* `manifests/docci/real_images.jsonl` -- prepared image paths (`prepare_docci_images.py`).
* `manifests/docci/drops.jsonl` -- one `{"example_id", "reason"}` per dropped main
  pick, appended to by hand or by later checks (near-duplicates, synthetic
  fidelity, instruction verification). Reserves may be listed too, to keep
  them from being promoted.
* `manifests/docci/duplicate_report.json` (optional) -- reserves in a flagged
  near-duplicate pair with any kept image are never promoted.

Each dropped main pick is replaced by the next unused reserve of the same
bucket (reserves in file order), or of `--fallback-bucket` when its bucket
has none left (food has no reserve: DOCCI's food supply is exhausted).

Writes `manifests/docci/real_1000.jsonl`: example_id, bucket, image, width,
height, caption, and `replaces` for promoted reserves.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_paths import manifest_relative, resolve_image  # noqa: E402
DOCCI = ROOT / "manifests" / "docci"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", type=Path, default=DOCCI / "selection.jsonl")
    p.add_argument("--real-images", type=Path, default=DOCCI / "real_images.jsonl")
    p.add_argument("--drops", type=Path, default=DOCCI / "drops.jsonl")
    p.add_argument("--duplicate-report", type=Path, default=DOCCI / "duplicate_report.json")
    p.add_argument("--output", type=Path, default=DOCCI / "real_1000.jsonl")
    p.add_argument("--fallback-bucket", default="indoor")
    args = p.parse_args()

    selection = read_jsonl(args.selection)
    images = {r["example_id"]: r for r in read_jsonl(args.real_images)}
    dropped = {r["example_id"]: r["reason"] for r in read_jsonl(args.drops)}
    unknown = set(dropped) - {s["example_id"] for s in selection}
    if unknown:
        raise SystemExit(f"drops list unknown example_ids: {sorted(unknown)}")

    kept = [s for s in selection if not s["reserve"] and s["example_id"] not in dropped]
    reserves = collections.defaultdict(list)
    for s in selection:
        if s["reserve"] and s["example_id"] not in dropped:
            reserves[s["bucket"]].append(s)

    dup_pairs = []
    if args.duplicate_report.exists():
        dup_pairs = [(d["a"], d["b"]) for d in json.loads(args.duplicate_report.read_text())["internal_pairs"]]

    def conflicts(candidate: str, kept_ids: set[str]) -> bool:
        return any((a == candidate and b in kept_ids) or (b == candidate and a in kept_ids) for a, b in dup_pairs)

    final = [dict(s) for s in kept]
    kept_ids = {s["example_id"] for s in kept}
    for s in selection:
        if s["reserve"] or s["example_id"] not in dropped:
            continue
        for bucket in (s["bucket"], args.fallback_bucket):
            pool = [r for r in reserves[bucket] if not conflicts(r["example_id"], kept_ids)]
            if pool:
                promoted = pool[0]
                reserves[bucket].remove(promoted)
                final.append({**promoted, "replaces": s["example_id"]})
                kept_ids.add(promoted["example_id"])
                print(f"{s['example_id']} ({s['bucket']}: {dropped[s['example_id']]}) -> {promoted['example_id']} ({bucket})", file=sys.stderr)
                break
        else:
            print(f"WARNING: no reserve left to replace {s['example_id']} ({s['bucket']})", file=sys.stderr)

    missing = [s["example_id"] for s in final if s["example_id"] not in images]
    if missing:
        raise SystemExit(f"{len(missing)} final images not prepared yet, e.g. {missing[:5]}")
    with args.output.open("w") as f:
        for s in sorted(final, key=lambda s: s["example_id"]):
            img = images[s["example_id"]]
            row = {"example_id": s["example_id"], "bucket": s["bucket"], "image": manifest_relative(resolve_image(img["image"], args.real_images), args.output),
                   "width": img["width"], "height": img["height"], "caption": s["caption"]}
            if "replaces" in s:
                row["replaces"] = s["replaces"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(final)} images to {args.output}: {dict(collections.Counter(s['bucket'] for s in final))}", file=sys.stderr)


if __name__ == "__main__":
    main()
