"""Accept one rewrite that merge_rewrites.py rejected, after a manual review.

usage: accept_rewrite.py <instructions.jsonl> <rewrite_dir> <example_id>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from build_docci_manifests import structure_errors

path, rdir, eid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
new = None
for p in sorted(rdir.glob("out_*.jsonl")):
    for line in p.open():
        r = json.loads(line)
        if r["example_id"] == eid:
            new = r
assert new and not structure_errors(new["instructions"]), "missing or malformed rewrite"
rows = [json.loads(l) for l in path.open()]
for r in rows:
    if r["example_id"] == eid:
        r.clear()
        r.update({"example_id": eid, "instructions": new["instructions"], **({"drop": new["drop"]} if new.get("drop") else {})})
with path.open("w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("accepted", eid)
