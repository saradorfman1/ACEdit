"""Apply a rewrite round to an instruction file.

usage: merge_rewrites.py <base.jsonl> <rewrite_dir> <out.jsonl>

For every rewritten image: the structure must still be valid, and every slot that was
not asked to change (not in `failed`, and no writer conflict note on the image) must be
copied character for character; violations are reported and the original line is kept.
A `drop` mark is carried over.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from build_docci_manifests import structure_errors

base_path, rdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = {r["example_id"]: r for r in map(json.loads, base_path.open())}
jobs = {}
for p in sorted(rdir.glob("in_*.jsonl")):
    for line in p.open():
        j = json.loads(line)
        jobs[j["example_id"]] = j
new = {}
for p in sorted(rdir.glob("out_*.jsonl")):
    for line in p.open():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        new[r["example_id"]] = r
missing = sorted(set(jobs) - set(new))
applied, rejected = 0, []
for eid, r in new.items():
    if eid not in jobs:
        rejected.append((eid, "not in this round's input"))
        continue
    j = jobs[eid]
    errs = structure_errors(r.get("instructions", []))
    allowed = {f["slot"] for f in j["failed"]}
    if "writer_note" in j:
        allowed = set(range(1, 11))  # conflict notes may need any slot
    changed = {i + 1 for i, (a, b) in enumerate(zip(j["instructions"], r.get("instructions", []))) if a != b}
    if errs:
        rejected.append((eid, f"structure: {errs}"))
        continue
    if changed - allowed:
        rejected.append((eid, f"changed slots {sorted(changed - allowed)} that were not to be rewritten"))
        continue
    row = {"example_id": eid, "instructions": r["instructions"]}
    if r.get("drop"):
        row["drop"] = r["drop"]
    rows[eid] = row
    applied += 1
with out.open("w") as f:
    for eid in sorted(rows):
        f.write(json.dumps(rows[eid], ensure_ascii=False) + "\n")
print(f"{applied} rewrites applied, {len(rejected)} rejected, {len(missing)} not yet written, "
      f"{sum('drop' in r for r in rows.values())} marked drop -> {out}")
for eid, why in rejected:
    print("  rejected", eid, why)
