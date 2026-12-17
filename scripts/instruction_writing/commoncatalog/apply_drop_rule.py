"""Apply the DOCCI drop rule after rewrite round 2 and record instruction-stage drops.

Rule (same as DOCCI): drop an image if a writer marked it "drop" or if it still has >= 2
Qwen-failed instructions; keep images with exactly 1 failure (about half of Qwen's
failures are false positives). Reserves are promoted only when fully clean (no failure,
no drop mark), so they are also listed in drops.jsonl otherwise. The two sideways
photos (manual_flags.json) are dropped too.

Writes manifests/commoncatalog/instructions.jsonl and instruction_checks.jsonl (final
versions) and appends the drops to manifests/commoncatalog/drops.jsonl.
"""
import collections
import json
import shutil
from pathlib import Path

M = Path("manifests/commoncatalog")
W = Path(".cache/cc_instr")
ins = {r["example_id"]: r for r in map(json.loads, (W / "instructions_round2.jsonl").open())}
chk = {r["example_id"]: r for r in map(json.loads, (W / "checks_round2.jsonl").open())}
sel = {r["example_id"]: r for r in map(json.loads, (M / "selection.jsonl").open())}
final = {r["example_id"] for r in map(json.loads, (M / "real_1000.jsonl").open())}
sideways = set(json.loads((W / "manual_flags.json").read_text())["sideways"])

def failures(eid):
    c = chk.get(eid)
    if not c or c["instructions"] != ins[eid]["instructions"]:
        return None
    return sum(not x["pass"] for x in c["results"])

new_drops = {}
for eid, r in ins.items():
    nf = failures(eid)
    if eid in sideways:
        new_drops[eid] = "real photo stored sideways (missed by the orientation review)"
    elif r.get("drop"):
        new_drops[eid] = f"edit instructions: writer could not fit 10 valid edits ({r['drop'][:120]})"
    elif nf is None:
        raise SystemExit(f"{eid}: no check for its final instructions")
    elif nf >= 2:
        new_drops[eid] = f"edit instructions: {nf} instructions still fail the Qwen check after 2 rewrites"
    elif sel[eid]["reserve"] and nf >= 1:
        new_drops[eid] = "reserve not promoted: 1 instruction still fails the Qwen check"

rows = [json.loads(l) for l in (M / "drops.jsonl").open()]
have = {r["example_id"] for r in rows}
for eid, why in sorted(new_drops.items()):
    if eid not in have:
        rows.append({"example_id": eid, "reason": why})
with (M / "drops.jsonl").open("w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with (M / "instructions.jsonl").open("w") as f:
    for eid in sorted(ins):
        f.write(json.dumps({"example_id": eid, "instructions": ins[eid]["instructions"]}, ensure_ascii=False) + "\n")
shutil.copy(W / "checks_round2.jsonl", M / "instruction_checks.jsonl")

kinds = collections.Counter(("final" if e in final else "reserve", w.split(":")[0]) for e, w in new_drops.items())
print(len(new_drops), "instruction-stage drops:", dict(kinds))
kept1 = sum(1 for e in ins if e not in new_drops and failures(e) == 1)
print("kept with exactly 1 failing instruction:", kept1)
