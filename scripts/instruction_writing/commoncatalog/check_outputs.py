"""Check writer outputs: ids match their input part, slot structure, and a keyword scan for text edits."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from build_docci_manifests import structure_errors

W = Path(".cache/cc_instr/full")
TEXT = re.compile(r"\b(letters?|lettering|text|words?|numbers?|digits?|logo|label|graffiti|writing|written|reads?|sign's)\b", re.I)
total = 0
for out in sorted(W.glob("out_*.jsonl")):
    k = out.stem.split("_")[1]
    want = [json.loads(l)["example_id"] for l in (W / f"in_{k}.jsonl").open()]
    rows = [json.loads(l) for l in out.open() if l.strip()]
    got = [r["example_id"] for r in rows]
    bad_ids = sorted(set(got) - set(want))
    dups = len(got) - len(set(got))
    errs = {r["example_id"]: structure_errors(r["instructions"]) for r in rows}
    errs = {e: v for e, v in errs.items() if v}
    notes = sum("note" in r for r in rows)
    total += len(set(got) & set(want))
    print(f"part {k}: {len(set(got) & set(want))}/{len(want)} done, foreign ids {bad_ids}, dups {dups}, "
          f"structure errors {errs}, notes {notes}")
    for r in rows:
        for i, s in enumerate(r["instructions"], 1):
            if TEXT.search(s):
                print(f"    text? {r['example_id']} slot {i}: {s}")
print("total done", total)
