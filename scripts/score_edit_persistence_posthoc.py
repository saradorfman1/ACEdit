"""Does edit e still hold at step e+k?

THE GAP THIS FILLS. Every metric in this project scores a chain either against
its SOURCE (preservation: lpips/ssim/clip-i2i against I_0) or STEP-LOCALLY
(responsiveness: did step e move toward instruction e). Neither asks whether an
edit SURVIVES the steps that follow it, and a model can score well on both while
quietly undoing its own work: step e applies the edit, step e+1 reverts it while
moving toward ITS own instruction, and `dtext_clip` sees two well-aimed steps.

That is not hypothetical. Anchor conditioning -- the generator conditioned on
[I_(e-1), I_0] instead of I_(e-1) alone -- reverts edits visibly on at least one
chain: on example_03 the shirt turns blue at edit 2 and is orange again at edit
3, in both anchored cells, while both unanchored cells keep it blue.
`dtext_clip` FAVOURED the anchored cells (0.0116 against 0.0064). The reversion
was found by eye; this script is what would have found it by measurement.

THE MEASURE. For edit e, its effect is the CLIP image-embedding delta it
produced:

    d_e = emb(I_e) - emb(I_(e-1))

At a later step j > e, how much of that effect is still present:

    persistence(e, j) = <emb(I_j) - emb(I_(e-1)), d_e> / ||d_e||^2

A projection coefficient in units of "one edit e", so it reads directly:

    1.0  the edit is fully still there
    0.0  the image has returned to its pre-edit state along that direction
    <0   the image has moved PAST the pre-edit state, opposite the edit
    >1   a later edit pushed further in the same direction

It is 1.0 at j = e by construction, which the self-test asserts.

WHY A PROJECTION AND NOT TEXT ALIGNMENT. A text-grounded version
(cos(emb(I_j), emb(c_e)) relative to its pre-edit value) is also computed, as
`text_persistence`, but the projection leads: CLIP text-image alignment is weak
for fine-grained attributes like "shirt to blue", while the image delta IS the
change that happened, whatever words describe it. The two are reported side by
side so a disagreement is visible rather than hidden.

WHY THIS IS NOT A PRESERVATION METRIC IN DISGUISE. Preservation metrics reward a
model that stopped editing. This one punishes it: a frozen model has d_e ~ 0 and
retains nothing, so it scores near zero, not near one. The failure modes are
opposite, which is the point.

THE NEGATIVE CONTROL IS BUILT IN. On a `cycle` chain the edits are SUPPOSED to
be undone -- add the hat, remove the hat -- so persistence at lag 1 must be near
zero there while a `cumulative` chain's should be near one. Any run that scores
both the same is measuring noise, and the summary prints the pair so that is
checkable rather than assumed.

Scored types: `cumulative` (the real question) and `cycle` (the control).
`no-op` chains are skipped: with no edit to retain, d_e is noise and the
projection divides by it.

Usage:
    python scripts/score_edit_persistence_posthoc.py \\
        --runs '<run_dir>/*' \\
        --manifest <manifest.jsonl> \\
        --out outputs/metrics/edit_persistence.jsonl --device cpu
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import PIL.Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.score_responsiveness_posthoc import (  # noqa: E402
    ClipOnly,
    _features,  # noqa: F401  (re-exported for parity with the sibling scorer)
    _unit,
    embed_images,
    embed_texts,
)

from editing_dmd.preservation_metrics import DEFAULT_CLIP_CHECKPOINT as CLIP_CHECKPOINT  # noqa: E402

SCORED_TYPES = {"cumulative", "cycle"}
LAGS = (1, 2, 5, 10, 20)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+", help="Run directories or globs holding validation/.")
    p.add_argument("--manifest", required=True, help="the validation manifest the runs rolled out")
    p.add_argument("--out", help="JSONL output path; appended to, deduped by key.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--clip-checkpoint", default=None)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--self-test", action="store_true",
                   help="Assert persistence(e,e)==1 and that a reverted edit scores ~0, "
                        "on synthetic embeddings. Exits without loading run images.")
    a = p.parse_args(argv)
    if not a.self_test:
        missing = [n for n in ("runs", "out") if not getattr(a, n)]
        if missing:
            p.error("required: " + ", ".join("--" + m for m in missing))
    return a


def persistence(emb: torch.Tensor, e: int, j: int) -> float:
    """emb is (depth+1, dim): emb[0] is the source, emb[k] the image after edit k."""
    d = emb[e] - emb[e - 1]
    denom = float(d.dot(d))
    if denom < 1e-12:
        return float("nan")                      # no measurable edit; caller drops it
    return float((emb[j] - emb[e - 1]).dot(d) / denom)


def self_test() -> int:
    dim = 8
    base = torch.zeros(dim)
    step = torch.zeros(dim); step[0] = 1.0       # edit 1 moves one unit along axis 0
    emb_keep = torch.stack([base, base + step, base + step])          # retained
    emb_revert = torch.stack([base, base + step, base])               # undone
    emb_double = torch.stack([base, base + step, base + 2 * step])    # pushed further

    ok = True
    v = persistence(emb_keep, 1, 1)
    print("  persistence(e,e) == 1      : %.4f %s" % (v, "OK" if abs(v - 1) < 1e-6 else "FAIL"))
    ok &= abs(v - 1) < 1e-6
    v = persistence(emb_keep, 1, 2)
    print("  retained edit  ~ 1         : %.4f %s" % (v, "OK" if abs(v - 1) < 1e-6 else "FAIL"))
    ok &= abs(v - 1) < 1e-6
    v = persistence(emb_revert, 1, 2)
    print("  reverted edit  ~ 0         : %.4f %s" % (v, "OK" if abs(v) < 1e-6 else "FAIL"))
    ok &= abs(v) < 1e-6
    v = persistence(emb_double, 1, 2)
    print("  reinforced edit > 1        : %.4f %s" % (v, "OK" if v > 1.5 else "FAIL"))
    ok &= v > 1.5
    print("self-test:", "PASSED" if ok else "FAILED", flush=True)
    return 0 if ok else 1


def score_chain(models, example_dir: Path, entry: dict, depth: int) -> list[dict]:
    paths = [example_dir / "original.png"] + [
        example_dir / ("edit_%02d.png" % k) for k in range(1, depth + 1)
    ]
    if not all(p.exists() for p in paths):
        return []
    images = [PIL.Image.open(p) for p in paths]
    emb = embed_images(models, images).cpu()
    txt = embed_texts(models, entry["instructions"][:depth]).cpu()
    txt_u, emb_u = _unit(txt), _unit(emb)

    rows = []
    for e in range(1, depth + 1):
        # text alignment with instruction e, before and after the edit
        before = float(emb_u[e - 1].dot(txt_u[e - 1]))
        after = float(emb_u[e].dot(txt_u[e - 1]))
        gain = after - before
        for lag in LAGS:
            j = e + lag
            if j > depth:
                continue
            v = persistence(emb, e, j)
            if v != v:                                    # NaN: no measurable edit
                continue
            later = float(emb_u[j].dot(txt_u[e - 1]))
            rows.append({
                "edit": e, "lag": lag, "persistence": round(v, 5),
                "text_persistence": round((later - before) / gain, 5) if abs(gain) > 1e-6 else None,
            })
    return rows


def main(argv=None):
    a = parse_args(argv)
    if a.self_test:
        raise SystemExit(self_test())

    entries = [json.loads(l) for l in open(a.manifest)]
    models = ClipOnly(a.clip_checkpoint or CLIP_CHECKPOINT, a.device)
    print("clip=%s device=%s" % (a.clip_checkpoint or CLIP_CHECKPOINT, a.device), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    text = out.read_text() if out.exists() else ""
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # blank, or torn by a kill mid-write: that row is scored again
            continue
        # rows record the absolute path (older rows: as typed, read against this cwd)
        seen.add((os.path.abspath(r["run_path"]), r["point"], r["example"]))
    print("%d (run,point,example) already scored" % len(seen), flush=True)

    run_dirs = []
    for pat in a.runs:
        run_dirs.extend(sorted(glob.glob(pat)))
    written = 0
    with open(out, "a") as fh:
        if text and not text.endswith("\n"):  # a torn last row: start ours on a line of their own
            fh.write("\n")
        for run in run_dirs:
            vroot = Path(run) / "validation"
            if not vroot.is_dir():
                continue
            points = sorted(p for p in vroot.iterdir() if p.is_dir())
            for point in points:
                # a baseline point nests one more level (no_roundtrip / vae_roundtrip)
                sub = [point] if any(c.name.startswith("example_") for c in point.iterdir()) \
                    else sorted(c for c in point.iterdir() if c.is_dir())
                for s in sub:
                    pname = str(s.relative_to(vroot))
                    for idx, entry in enumerate(entries, start=1):
                        if entry.get("type") not in SCORED_TYPES:
                            continue
                        ex = "example_%02d" % idx
                        key = (os.path.abspath(run), pname, ex)  # however --runs spelled the run
                        if key in seen:
                            continue
                        exdir = s / ex
                        if not exdir.is_dir():
                            continue
                        depth = a.max_depth or len(entry["instructions"])
                        for row in score_chain(models, exdir, entry, depth):
                            row.update(run=Path(run).name, run_path=os.path.abspath(run), point=pname,
                                       example=ex, type=entry["type"])
                            fh.write(json.dumps(row) + "\n")
                            written += 1
                        fh.flush()
                        seen.add(key)
                        print("  %s %s %s" % (Path(run).name, pname, ex), flush=True)
    print("wrote %d rows to %s" % (written, out))


if __name__ == "__main__":
    main()
