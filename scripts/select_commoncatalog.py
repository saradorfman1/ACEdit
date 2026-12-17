"""Select ~1000 balanced CommonCatalog images (plus a reserve) from the labelled candidate pool.

Inputs:
* `<cache-dir>/pool.jsonl` -- candidates from `build_commoncatalog_pool.py`.
* `manifests/commoncatalog/labels.jsonl` -- one label per candidate that was
  sent for labelling: `{photoid, bucket, text_dominant, vehicle_focus,
  face_prominent, non_photo, nsfw_risk, classifier}`. Labels come from Claude
  Sonnet subagents reading each candidate's BLIP2 caption, title and tags
  (`--merge-labels DIR` builds the file from the agents' `labels_*.tsv`).
  Not every pool row is labelled: every candidate whose caption/title hit a
  food or animal keyword was sent, plus a random 8,000 of the rest, so the
  two rare buckets have enough supply without labelling the whole pool.

Selection, per bucket, in a seeded random order:
* drop `non_photo`, `nsfw_risk` and bucket `other`;
* at most `--max-per-uploader` images per Flickr uploader across the whole
  set (Flickr users post bursts of near-identical shots);
* global caps on `vehicle_focus` and `text_dominant` images;
* no per-block cap: blocks are a fixed byte size, so low-res blocks hold more
  rows, and capping picks per block would under-sample low-res images.
Main picks for every bucket come first, then the reserve (`--reserve-frac`
per bucket), smallest bucket supply first so it gets first claim on the
shared caps. `--extra-reserve` adds a second reserve pass afterwards
(`reserve_round` 2), sized from the drops actually seen, without changing any
earlier pick: it was needed because the edit-instruction step drops sparse
scenes (mostly nature and indoor close-ups) at 15-25%, far above the 10%
reserve. `face_prominent` is kept as a flag (CC BY does not cover the
consent of people shown; use it to keep faces out of paper figures).

Writes `manifests/commoncatalog/selection.jsonl` and `selection_summary.json`.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from data_paths import repo_relative  # noqa: E402
MANIFESTS = ROOT / "manifests" / "commoncatalog"
BUCKETS = ("people", "groups_events", "urban", "nature", "indoor", "animals", "food", "other")
FLAGS = ("text_dominant", "vehicle_focus", "face_prominent", "non_photo", "nsfw_risk")
DEFAULT_TARGETS = {"people": 200, "groups_events": 150, "urban": 150, "nature": 150, "indoor": 150,
                   "animals": 100, "food": 100}
TARGET_SIZE = {"landscape": (1152, 864), "portrait": (864, 1152)}


def merge_labels(tsv_dir: Path, out: Path, classifier: str) -> None:
    rows, seen = [], set()
    for path in sorted(tsv_dir.glob("labels_*.tsv")):
        if ".part" in path.name:
            continue
        for rec in csv.reader(path.open(), delimiter="\t"):
            if not rec or rec[0] in seen:
                continue
            photoid, bucket, *flags = rec
            if bucket not in BUCKETS or len(flags) != len(FLAGS) or any(f not in "01" for f in flags):
                raise SystemExit(f"{path.name}: bad label line {rec}")
            seen.add(photoid)
            rows.append({"photoid": int(photoid), "bucket": bucket, **{k: f == "1" for k, f in zip(FLAGS, flags)},
                         "classifier": classifier})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in sorted(rows, key=lambda r: r["photoid"]):
            f.write(json.dumps(r) + "\n")
    print(f"Merged {len(rows)} labels into {out}: {dict(collections.Counter(r['bucket'] for r in rows))}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=Path, default=ROOT / ".cache" / "commoncatalog")
    p.add_argument("--labels", type=Path, default=MANIFESTS / "labels.jsonl")
    p.add_argument("--merge-labels", type=Path, metavar="DIR", help="Build --labels from DIR/labels_*.tsv first.")
    p.add_argument("--classifier", default="claude-sonnet subagents (BLIP2 caption + title + tags)")
    p.add_argument("--output", type=Path, default=MANIFESTS / "selection.jsonl")
    p.add_argument("--targets", default=",".join(f"{k}={v}" for k, v in DEFAULT_TARGETS.items()))
    p.add_argument("--reserve-frac", type=float, default=0.10)
    p.add_argument("--extra-reserve", default="",
                   help="Per-bucket counts (bucket=n,...) for a second reserve, picked after the first one.")
    p.add_argument("--max-per-uploader", type=int, default=2)
    p.add_argument("--max-vehicle", type=int, default=60)
    p.add_argument("--max-text-dominant", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.merge_labels:
        merge_labels(args.merge_labels, args.labels, args.classifier)
    targets = {k: int(v) for k, v in (kv.split("=") for kv in args.targets.split(","))}
    unknown = set(targets) - set(BUCKETS)
    if unknown:
        raise SystemExit(f"unknown buckets {sorted(unknown)}; choose from {BUCKETS}")

    pool = {r["photoid"]: r for r in map(json.loads, (args.cache_dir / "pool.jsonl").open())}
    labels = [json.loads(l) for l in args.labels.open()]
    missing = [l["photoid"] for l in labels if l["photoid"] not in pool]
    if missing:
        raise SystemExit(f"{len(missing)} labels not in the pool, e.g. {missing[:5]}")
    cands = [{**pool[l["photoid"]], **l} for l in labels if not (l["non_photo"] or l["nsfw_risk"]) and l["bucket"] in targets]

    rng = random.Random(args.seed)
    by_bucket = collections.defaultdict(list)
    for c in sorted(cands, key=lambda c: c["photoid"]):
        by_bucket[c["bucket"]].append(c)
    for members in by_bucket.values():
        rng.shuffle(members)

    selected, used = [], set()
    per_uploader = collections.Counter()
    flag_counts = collections.Counter()
    caps = {"vehicle_focus": args.max_vehicle, "text_dominant": args.max_text_dominant}

    def ok(c: dict) -> bool:
        return (c["photoid"] not in used and per_uploader[c["uid"]] < args.max_per_uploader
                and not any(c[f] and flag_counts[f] >= cap for f, cap in caps.items()))

    extra = {k: int(v) for k, v in (kv.split("=") for kv in args.extra_reserve.split(","))} if args.extra_reserve else {}
    # Pass 0: main picks; pass 1: the reserve; pass 2: an extra reserve added later. Each pass
    # runs after the previous one is complete, so adding pass 2 leaves passes 0 and 1 unchanged.
    for round_ in (0, 1, 2):
        for bucket in sorted(targets, key=lambda b: len(by_bucket[b])):
            want = (targets[bucket], math.ceil(targets[bucket] * args.reserve_frac), extra.get(bucket, 0))[round_]
            got = 0
            for c in by_bucket[bucket]:
                if got == want:
                    break
                if ok(c):
                    used.add(c["photoid"])
                    per_uploader[c["uid"]] += 1
                    flag_counts.update(f for f in caps if c[f])
                    selected.append({**c, "reserve": round_ > 0, "reserve_round": round_})
                    got += 1
            if got < want:
                print(f"WARNING: bucket {bucket!r} (pass {round_}) filled {got}/{want}", file=sys.stderr)

    with args.output.open("w") as f:
        for c in sorted(selected, key=lambda c: c["photoid"]):
            w, h = TARGET_SIZE["portrait" if c["height"] > c["width"] else "landscape"]
            f.write(json.dumps({
                "example_id": f"cc_{c['photoid']}", "photoid": c["photoid"], "bucket": c["bucket"], "reserve": c["reserve"],
                "reserve_round": c["reserve_round"],
                **{k: c[k] for k in FLAGS[:3]},
                "file": c["file"], "row_group": c["row_group"], "row": c["row"],
                "source_width": c["width"], "source_height": c["height"], "target_width": w, "target_height": h,
                "uid": c["uid"], "unickname": c["unickname"], "pageurl": c["pageurl"],
                "licensename": c["licensename"], "licenseurl": c["licenseurl"],
                "blip2_caption": c["blip2_caption"], "title": c["title"], "usertags": c["usertags"],
            }, ensure_ascii=False) + "\n")

    def counts(rows):
        return dict(collections.Counter(r["bucket"] for r in rows))

    main_rows = [s for s in selected if not s["reserve"]]
    summary = {
        "candidates_labelled": len(labels), "eligible_after_filters": len(cands),
        "supply": {b: len(by_bucket[b]) for b in targets}, "main": counts(main_rows),
        "reserve": counts([s for s in selected if s["reserve"]]),
        "flags_main": {f: sum(s[f] for s in main_rows) for f in FLAGS[:3]},
        "portrait_main": sum(s["height"] > s["width"] for s in main_rows),
        "blocks_touched": len({(s["file"], s["row_group"]) for s in selected}),
        "uploaders": len({s["uid"] for s in selected}),
        "args": {k: repo_relative(v) for k, v in vars(args).items()},
    }
    args.output.with_name("selection_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
