"""Combine pilot + full-run agent outputs into one instruction file (complete, well-formed lines only)."""
import json
import sys
from pathlib import Path

W = Path(".cache/docci_instr")
out = Path(sys.argv[1])
rows = {}
for path in [W / "pilot_v2.jsonl", *sorted((W / "full").glob("out_*.jsonl"))]:
    for line in path.open():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line still being written
        if len(r.get("instructions", [])) == 10:
            rows[r["example_id"]] = r
with out.open("w") as f:
    for eid in sorted(rows):
        f.write(json.dumps(rows[eid], ensure_ascii=False) + "\n")
print(f"{len(rows)} images -> {out}")
