"""Build rewrite inputs: images with Qwen-failed slots, hand-flagged slots, or a writer's note admitting an edit conflict.

Adapted from .cache/docci_instr/make_rewrite_input.py (DOCCI): covers every image with
instructions (the final 1000 and the clean reserve, so promoted reserves are as clean as
the rest), captions come from the Qwen captions, and hand-flagged slots come from
manual_flags.json (conflicts writers reported but did not note; matched by a phrase of
the instruction) instead of a hard-coded dict. Sideways images in manual_flags.json are
skipped: they are re-prepared or dropped, not rewritten.

usage: make_rewrite_input.py <instructions.jsonl> <checks.jsonl> <out_dir> <num_parts> [--later-round]
"""
import json
import re
import sys
from pathlib import Path

W = Path(".cache/cc_instr")
M = Path("manifests/commoncatalog")
ins_path, chk_path, out_dir, parts = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
first_round = "--later-round" not in sys.argv  # hand flags and writer notes are handled in round 1

CONFLICT = re.compile(r"(rules? [^:]*\b2\b|conflict|overlap|removed in slot|replaces? .* that|broken)", re.I)
flags = json.loads((W / "manual_flags.json").read_text())
sideways = set(flags["sideways"])
caps = {r["example_id"]: r["caption"] for r in map(json.loads, (M / "captions.jsonl").open())}
rows = {r["example_id"]: r for r in map(json.loads, ins_path.open())}
checks = {r["example_id"]: r for r in map(json.loads, chk_path.open())} if chk_path.exists() else {}

jobs = []
for eid in sorted(rows):
    r = rows[eid]
    if r.get("drop") or eid in sideways:
        continue
    failed = []
    chk = checks.get(eid)
    if chk and chk["instructions"] == r["instructions"]:
        for i, x in enumerate(chk["results"]):
            if not x["pass"]:
                failed.append({"slot": i + 1, "instruction": x["instruction"],
                               "checker": {k: x[k]["reason"] for k in ("real", "synth") if not (x[k]["present"] and x[k]["unambiguous"])}})
    manual = flags["conflict"].get(eid) if first_round else flags.get("conflict_round2", {}).get(eid)
    if manual:
        for i, s in enumerate(r["instructions"], 1):
            if manual["match"].lower() in s.lower() and all(f["slot"] != i for f in failed):
                failed.append({"slot": i, "instruction": s, "checker": {"reviewer": manual["reason"]}})
    note = r.get("note", "") if first_round else ""
    conflict = bool(note and CONFLICT.search(note))
    if failed or conflict:
        job = {"example_id": eid, "caption": caps[eid],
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
