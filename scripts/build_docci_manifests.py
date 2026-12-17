"""Build the DOCCI training manifests (real and synthetic arms) from the checked instructions.

Inputs:
* `manifests/docci/real_1000.jsonl` -- the final images (`finalize_docci_selection.py`; 1000
  minus any dropped picks that had no clean reserve to replace them).
* `manifests/docci/synth_images.jsonl` -- their synthetic counterparts (`generate_docci_synthetic.py`).
* `manifests/docci/instructions.jsonl` -- 10 edit instructions per image, the same for both
  arms, written from the DOCCI caption and both images and checked against both
  (`verify_docci_instructions.py`).

Every instruction list is validated against the fixed slot structure (slots 1-5 one each
of Add/Change/Replace/Remove/Make, slots 6-10 Change/Add/Remove/Replace/Make, every Make
with "significantly"), matching the existing 96-image set. Instructions never override
each other, so the manifests are plain (no `aggregated_instructions`).

Writes, in the training-manifest format (`image`, `instructions`, plus `example_id` and
`bucket` for traceability; the loader ignores extra keys):
* `train_real.jsonl`, `train_synth.jsonl`: the full set
* `train_real_96.jsonl`, `train_synth_96.jsonl`: a fixed, bucket-proportional
  96-image subset of it (same ids in both arms), for the size comparison with
  the existing 96-image set.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from data_paths import manifest_relative, resolve_image  # noqa: E402

DOCCI = ROOT / "manifests" / "docci"
VERBS = {"Add", "Change", "Replace", "Remove", "Make"}
FIXED_SLOTS = ["Change", "Add", "Remove", "Replace", "Make"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def structure_errors(instructions: list[str]) -> list[str]:
    if len(instructions) != 10:
        return [f"{len(instructions)} instructions"]
    verbs = [s.split()[0] for s in instructions]
    errors = []
    if set(verbs[:5]) != VERBS:
        errors.append(f"slots 1-5 verbs {verbs[:5]}")
    if verbs[5:] != FIXED_SLOTS:
        errors.append(f"slots 6-10 verbs {verbs[5:]}")
    errors += [f"Make without 'significantly': {s!r}" for s in instructions if s.startswith("Make") and "significantly" not in s]
    return errors


def subset(rows: list[dict], size: int, seed: int) -> list[dict]:
    """Bucket-proportional sample (largest-remainder rounding), deterministic."""
    by_bucket = collections.defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)
    quota = {b: size * len(v) / len(rows) for b, v in by_bucket.items()}
    counts = {b: int(q) for b, q in quota.items()}
    for b in sorted(quota, key=lambda b: counts[b] - quota[b])[: size - sum(counts.values())]:
        counts[b] += 1
    rng = random.Random(seed)
    picked = [r for b in sorted(by_bucket) for r in rng.sample(by_bucket[b], counts[b])]
    return sorted(picked, key=lambda r: r["example_id"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", type=Path, default=DOCCI / "real_1000.jsonl")
    p.add_argument("--synth-images", type=Path, default=DOCCI / "synth_images.jsonl")
    p.add_argument("--instructions", type=Path, default=DOCCI / "instructions.jsonl")
    p.add_argument("--output-dir", type=Path, default=DOCCI)
    p.add_argument("--subset-size", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    final = read_jsonl(args.final)
    synth = {r["example_id"]: r["image"] for r in read_jsonl(args.synth_images)}
    instructions = {r["example_id"]: r["instructions"] for r in read_jsonl(args.instructions)}
    problems = {}
    for r in final:
        eid = r["example_id"]
        if eid not in instructions:
            problems[eid] = ["no instructions"]
        elif eid not in synth:
            problems[eid] = ["no synthetic image"]
        elif errors := structure_errors(instructions[eid]):
            problems[eid] = errors
    if problems:
        raise SystemExit(f"{len(problems)} images not ready, e.g. {dict(list(problems.items())[:5])}")

    sets = {"": final, f"_{args.subset_size}": subset(final, args.subset_size, args.seed)}
    for suffix, rows in sets.items():
        for arm in ("real", "synth"):
            path = args.output_dir / f"train_{arm}{suffix}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w") as f:
                for r in rows:
                    src = (resolve_image(r["image"], args.final) if arm == "real"
                           else resolve_image(synth[r["example_id"]], args.synth_images))
                    image = manifest_relative(src, path)  # paths are relative to the manifest holding them
                    f.write(json.dumps({"image": image, "instructions": instructions[r["example_id"]],
                                        "example_id": r["example_id"], "bucket": r["bucket"]}, ensure_ascii=False) + "\n")
            print(f"{path}: {len(rows)} images {dict(collections.Counter(r['bucket'] for r in rows))}")


if __name__ == "__main__":
    main()
