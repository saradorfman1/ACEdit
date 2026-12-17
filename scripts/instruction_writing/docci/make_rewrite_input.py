"""Build rewrite inputs: final-1000 images with Qwen-failed slots, text-edit slots, or a writer's note admitting an edit conflict.

usage: make_rewrite_input.py <instructions.jsonl> <checks.jsonl> <out_dir> <num_parts>
"""
import json
import re
import sys
from pathlib import Path

W = Path(".cache/docci_instr")
D = Path("manifests/docci")
ins_path, chk_path, out_dir, parts = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
first_round = "--later-round" not in sys.argv  # text edits and writer notes were handled in round 1

# Instructions that edit text itself (found by keyword scan + manual review of round 0).
TEXT_EDITS = {"train_00657": [4], "train_01690": [2, 6, 9], "train_03546": [4], "train_04376": [10],
              "train_05169": [4], "train_07905": [3]}
CONFLICT = re.compile(r"(rules? [^:]*\b2\b|conflict|overlap|removed in slot|replaces? .* that|broken)", re.I)

final = {json.loads(l)["example_id"] for l in (D / "real_1000.jsonl").open()}
sel = {r["example_id"]: r for r in map(json.loads, (D / "selection.jsonl").open())}
rows = {r["example_id"]: r for r in map(json.loads, ins_path.open())}
checks = {r["example_id"]: r for r in map(json.loads, chk_path.open())}

jobs = []
for eid in sorted(final):
    r = rows[eid]
    if r.get("drop"):
        continue
    failed = []
    chk = checks.get(eid)
    if chk and chk["instructions"] == r["instructions"]:
        for i, x in enumerate(chk["results"]):
            if not x["pass"]:
                failed.append({"slot": i + 1, "instruction": x["instruction"],
                               "checker": {k: x[k]["reason"] for k in ("real", "synth") if not (x[k]["present"] and x[k]["unambiguous"])}})
    for slot in TEXT_EDITS.get(eid, []) if first_round else []:
        if all(f["slot"] != slot for f in failed):
            failed.append({"slot": slot, "instruction": r["instructions"][slot - 1],
                           "checker": {"reviewer": "edits text/lettering, which rule 4 forbids"}})
    note = r.get("note", "")
    conflict = bool(note and CONFLICT.search(note))
    if failed or conflict:
        job = {"example_id": eid, "caption": sel[eid]["caption"],
               "real_thumb": str(W / f"thumbs/{eid}_real.jpg"), "synth_thumb": str(W / f"thumbs/{eid}_synth.jpg"),
               "instructions": r["instructions"], "failed": sorted(failed, key=lambda f: f["slot"])}
        if conflict:
            job["writer_note"] = note
        jobs.append(job)

out_dir.mkdir(parents=True, exist_ok=True)
for k in range(parts):
    with (out_dir / f"in_{k:02d}.jsonl").open("w") as f:
        for j in jobs[k::parts]:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
print(f"{len(jobs)} images, {sum(len(j['failed']) for j in jobs)} failed slots, "
      f"{sum('writer_note' in j for j in jobs)} with a conflict note, "
      f"{sum('writer_note' in j and not j['failed'] for j in jobs)} note-only")
