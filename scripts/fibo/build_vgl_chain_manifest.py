"""Precompute chain-consistent Fibo 2.0 VGL prompts for an Editing-DMD manifest.

Fibo 2.0 reads structured VGL JSON prompts written by Bria's prompt upsampler
(`bria_vgl`). Here bria_vgl's exact Caption/Refine prompts run on a local VLM
(scripts/fibo/local_vgl_upsampler.py, default Qwen/Qwen3.5-9B -- the upsampler
of every committed Fibo manifest), once, and are stored in a new manifest, so
training never calls an upsampler.

Chain consistency (text-only after the first caption):

    V_0 = create(Caption(image=I_0))                       # describe I_0 once
    V_e = modify(Refine(prompt=c_e, input_vgl=V_{e-1}))    # e = 1..E

`Refine` is told to change only the fields the instruction affects and to copy
every other field verbatim, so attributes from earlier edits persist and
untouched content never gets re-described from scratch.

Output manifest fields (one JSONL line per source entry):
  image                    unchanged
  instructions             generator prompt for edit e: Fibo's edit format,
                           {"structured_caption": V_e, "edit_instruction": c_e}
  aggregated_instructions  score prompt for edit e (conditioned on I_0):
                           {"structured_caption": V_e,
                            "edit_instruction": "c_1. c_2. ... c_e."}
                           -- use with --score-prompt-mode aggregated
  source_instructions      the original c_1..c_E (provenance)
  vgl_chain                [V_0, ..., V_E] (provenance)

Every step is cached under --cache-dir keyed by its full input, so a rerun
resumes. A consistency report (JSON + summary on
stdout) flags, per chain: steps that REVERT a field to a value from before the
previous step (an earlier edit undone), objects that vanish without a removal
instruction, and steps that change nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vgl_checks import dropped_objects, is_identity  # noqa: E402


def compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=False)


def cumulative_text(instructions: list[str]) -> str:
    return ". ".join(c.strip().rstrip(".") for c in instructions) + "."


def consistency_report(chain: list[dict], instructions: list[str]) -> dict:
    """Mechanical drift checks across a VGL chain (no LLM judgement)."""
    issues = []
    keys = sorted({k for v in chain for k in v if k != "objects"})
    for e in range(1, len(chain)):
        prev, cur, instr = chain[e - 1], chain[e], instructions[e - 1]
        changed = [k for k in keys if prev.get(k) != cur.get(k)]
        prev_objs, cur_objs = prev.get("objects", []), cur.get("objects", [])
        if prev_objs != cur_objs:
            changed.append("objects")
        if is_identity(instr):
            if changed:
                issues.append({"edit": e, "kind": "identity_changed", "fields": changed, "instruction": instr})
            continue
        if not changed:
            issues.append({"edit": e, "kind": "no_change", "instruction": instr})
        # Reverts: a field returns to a value it held at some step < e-1 while
        # differing from step e-1 -- an earlier edit being undone.
        for k in keys:
            if cur.get(k) != prev.get(k):
                for j in range(e - 1):
                    if chain[j].get(k) == cur.get(k) and chain[j].get(k) != chain[j + 1].get(k):
                        issues.append({"edit": e, "kind": "revert", "field": k, "to_step": j, "instruction": instr})
                        break
        # Objects vanished without a removal instruction (vgl_checks: matched by
        # description or whole-object similarity, so swaps that keep the count are caught).
        for o in dropped_objects(prev, cur, instr):
            issues.append({
                "edit": e, "kind": "object_dropped", "instruction": instr,
                "object": (o.get("description") or "")[:80],
                "n_before": len(prev_objs), "n_after": len(cur_objs),
            })
    return {"issues": issues, "n_objects": [len(v.get("objects", [])) for v in chain]}


def run_local_vgl(args, entries, resolve) -> dict[int, list[dict]]:
    """Step-synchronous batched chains on the local VLM: caption every I_0,
    then refine every chain's edit 1, edit 2, ... Each step is cached to
    <cache-dir>/<model>/step_XX.json keyed by (image hash, instructions so far),
    so an interrupted job resumes at step granularity."""
    from local_vgl_upsampler import LocalVGL as Upsampler
    model_id = args.local_model

    root = Path(args.cache_dir) / model_id.replace("/", "--")
    root.mkdir(parents=True, exist_ok=True)
    keys = []
    for e in entries:
        image_hash = hashlib.sha256(resolve(e["image"]).read_bytes()).hexdigest()
        keys.append(image_hash)
    vlm = None
    chains = {i: [] for i in range(len(entries))}
    unapplied_log: list[dict] = []
    unapplied_path = Path(args.output_manifest + ".unapplied_edits.json")
    for step in range(args.num_edits + 1):
        path = root / f"step_{step:02d}.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        step_keys = [
            hashlib.sha256((keys[i] + "|" + "\n".join(entries[i]["instructions"][:step])).encode()).hexdigest()
            for i in range(len(entries))
        ]
        todo = [i for i in range(len(entries)) if step_keys[i] not in cache]
        if todo and vlm is None:
            vlm = Upsampler(model_id)
        t0 = time.time()
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b : b + args.batch_size]
            if step == 0:
                images = []
                for i in batch:
                    with Image.open(resolve(entries[i]["image"])) as im:
                        images.append(im.convert("RGB"))
                outs = vlm.caption(images)
            else:
                instr = [entries[i]["instructions"][step - 1] for i in batch]
                model_idx = [j for j, c in enumerate(instr) if not is_identity(c)]
                outs = [chains[i][-1] for i in batch]  # identity edits: copy V_{e-1} verbatim
                if model_idx:
                    model_outs, unapplied = vlm.refine([(chains[batch[j]][-1], instr[j]) for j in model_idx])
                    for j, out in zip(model_idx, model_outs):
                        outs[j] = out
                    for u in unapplied:
                        i = batch[model_idx[u]]
                        print(f"  UNAPPLIED step {step} entry {i}: {instr[model_idx[u]]}", flush=True)
            for i, out in zip(batch, outs):
                if out is None:
                    sys.exit(f"step {step}: entry {i} produced no parseable JSON after retries "
                             "(finished steps are cached; resubmit to resume)")
                cache[step_keys[i]] = out
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, ensure_ascii=False))
            tmp.replace(path)
        for i in range(len(entries)):
            chains[i].append(cache[step_keys[i]])
            # Derived from the chains (not this run's retries) so cached steps count on resume.
            if step > 0 and chains[i][-1] == chains[i][-2] and not is_identity(entries[i]["instructions"][step - 1]):
                unapplied_log.append({"entry": i, "edit": step, "instruction": entries[i]["instructions"][step - 1]})
        print(f"step {step}/{args.num_edits}: {len(todo)} generated, {len(entries) - len(todo)} cached "
              f"({time.time() - t0:.0f}s)", flush=True)
        unapplied_path.parent.mkdir(parents=True, exist_ok=True)
        unapplied_path.write_text(json.dumps(unapplied_log, indent=1, ensure_ascii=False))
    print(f"edits {model_id} could not apply after retries: {len(unapplied_log)} -> {unapplied_path}")
    return chains


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-manifest", required=True)
    p.add_argument("--num-edits", type=int, default=10)
    p.add_argument("--cache-dir", default="outputs/fibo2/vgl_cache")
    p.add_argument("--report", default=None, help="Defaults to <output-manifest>.consistency.json")
    p.add_argument("--limit", type=int, default=None, help="Only the first N entries (smoke test)")
    p.add_argument("--local-model", default="Qwen/Qwen3.5-9B",
                   help="HF VLM that runs bria_vgl's Caption/Refine prompts (scripts/fibo/local_vgl_upsampler.py)")
    p.add_argument("--batch-size", type=int, default=16, help="VLM generation batch size")
    args = p.parse_args()

    manifest = Path(args.manifest)
    entries = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        entries = entries[: args.limit]
    for i, entry in enumerate(entries):
        if len(entry["instructions"]) < args.num_edits:
            sys.exit(f"entry {i} has {len(entry['instructions'])} < {args.num_edits} instructions")

    def resolve(path: str) -> Path:
        path = Path(path)
        return path if path.is_absolute() else manifest.parent / path

    chains = run_local_vgl(args, entries, resolve)
    upsampler = f"bria_vgl-prompts:{args.local_model}"

    out = Path(args.output_manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    with out.open("w") as f:
        for i, entry in enumerate(entries):
            chain = chains[i]
            src = entry["instructions"][: args.num_edits]
            gen = [compact({"structured_caption": chain[e], "edit_instruction": src[e - 1]}) for e in range(1, len(chain))]
            score = [
                compact({"structured_caption": chain[e], "edit_instruction": cumulative_text(src[:e])})
                for e in range(1, len(chain))
            ]
            row = {k: v for k, v in entry.items() if k not in {"instructions", "aggregated_instructions"}}
            row.update(
                instructions=gen, aggregated_instructions=score, source_instructions=src, vgl_chain=chain,
                upsampler=upsampler,
            )
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            report[i] = {"image": entry["image"], **consistency_report(chain, src)}

    report_path = Path(args.report or str(out) + ".consistency.json")
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    counts: dict[str, int] = {}
    for r in report.values():
        for issue in r["issues"]:
            counts[issue["kind"]] = counts.get(issue["kind"], 0) + 1
    n_steps = len(entries) * args.num_edits
    print(f"wrote {out} ({len(entries)} entries); report {report_path}")
    print(f"consistency issues over {n_steps} steps: {counts or 'none'}")


if __name__ == "__main__":
    main()
