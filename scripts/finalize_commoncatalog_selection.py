"""Turn the CommonCatalog selection, its drops and the Qwen captions into the final 1000-image set.

Inputs (all under `manifests/commoncatalog/`):
* `selection.jsonl` -- main picks and the reserve (`select_commoncatalog.py`).
* `real_images.jsonl` -- prepared PNGs (`prepare_commoncatalog_images.py`).
* `captions.jsonl` -- Qwen2.5-VL QC verdicts and dense captions
  (`caption_commoncatalog.py --merge`).
* `drops.jsonl` -- one `{example_id, reason}` per dropped image (main or
  reserve): orientation with no clear up, and the visual check of every image
  that Qwen's QC or the contact-sheet review flagged (watermarks, borders,
  non-photos, unusable, NSFW). Later checks (synthetic fidelity, instruction
  verification) append here too.

The duplicate report (`duplicate_report.json`) is not read: its one internal
pair (pHash distance 10, CLIP cosine 0.29) was checked and is not a duplicate,
and there are no GEdit-Bench hits.

Each dropped main pick is replaced by the next unused reserve of its bucket
(the first reserve before the extra one, each in file order), or of
`--fallback-bucket` when its bucket has none left.

Writes `real_1000.jsonl`: example_id, bucket, image, width, height, caption,
face_prominent (Qwen QC; keep these out of paper figures -- CC BY does not
cover the consent of the people shown), Flickr attribution (photoid,
unickname, pageurl, licensename, licenseurl) and `replaces` for promoted
reserves.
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
MANIFESTS = ROOT / "manifests" / "commoncatalog"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", type=Path, default=MANIFESTS / "selection.jsonl")
    p.add_argument("--real-images", type=Path, default=MANIFESTS / "real_images.jsonl")
    p.add_argument("--captions", type=Path, default=MANIFESTS / "captions.jsonl")
    p.add_argument("--drops", type=Path, default=MANIFESTS / "drops.jsonl")
    p.add_argument("--output", type=Path, default=MANIFESTS / "real_1000.jsonl")
    p.add_argument("--fallback-bucket", default="urban")
    args = p.parse_args()

    selection = read_jsonl(args.selection)
    images = {r["example_id"]: r for r in read_jsonl(args.real_images)}
    captions = {r["example_id"]: r for r in read_jsonl(args.captions)}
    dropped = {r["example_id"]: r["reason"] for r in read_jsonl(args.drops)}
    unknown = set(dropped) - {s["example_id"] for s in selection}
    if unknown:
        raise SystemExit(f"drops list unknown example_ids: {sorted(unknown)}")

    final = [dict(s) for s in selection if not s["reserve"] and s["example_id"] not in dropped]
    reserves = collections.defaultdict(list)
    for s in sorted(selection, key=lambda s: s.get("reserve_round", 1)):  # first reserve before the extra one
        if s["reserve"] and s["example_id"] not in dropped:
            reserves[s["bucket"]].append(s)
    for s in selection:
        if s["reserve"] or s["example_id"] not in dropped:
            continue
        for bucket in (s["bucket"], args.fallback_bucket):
            if reserves[bucket]:
                promoted = reserves[bucket].pop(0)
                final.append({**promoted, "replaces": s["example_id"]})
                print(f"{s['example_id']} ({s['bucket']}: {dropped[s['example_id']][:60]}) -> {promoted['example_id']} ({bucket})",
                      file=sys.stderr)
                break
        else:
            print(f"WARNING: no reserve left to replace {s['example_id']} ({s['bucket']})", file=sys.stderr)

    missing = [s["example_id"] for s in final if s["example_id"] not in images or s["example_id"] not in captions]
    if missing:
        raise SystemExit(f"{len(missing)} final images not prepared or captioned yet, e.g. {missing[:5]}")
    with args.output.open("w") as f:
        for s in sorted(final, key=lambda s: s["example_id"]):
            img, cap = images[s["example_id"]], captions[s["example_id"]]
            row = {"example_id": s["example_id"], "bucket": s["bucket"], "image": manifest_relative(resolve_image(img["image"], args.real_images), args.output),
                   "width": img["width"], "height": img["height"], "caption": cap["caption"],
                   "face_prominent": cap["qc"]["face_prominent"],
                   **{k: s[k] for k in ("photoid", "unickname", "pageurl", "licensename", "licenseurl")}}
            if "replaces" in s:
                row["replaces"] = s["replaces"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(final)} images to {args.output}: {dict(collections.Counter(s['bucket'] for s in final))}; "
          f"reserve left: { {b: len(v) for b, v in reserves.items()} }", file=sys.stderr)


if __name__ == "__main__":
    main()
