"""Post-hoc preservation / responsiveness scoring over validation PNGs that
already exist on disk -- no training, no rollout, no GPU re-run of any
experiment.

This is the metric half of the repo's deliberate split (see
EDITING_DMD_DESIGN.md and `editing_dmd/preservation_metrics.py`): validation
writes only images, and metrics are applied afterwards so the metric can
change without re-running a single GPU job. `scripts/train_editing_dmd.py`
computes preservation metrics *during* training for "no-op" entries only;
every run that predates that wiring has the images but no numbers. This
script produces those numbers for any run directory, old or new.

WHAT IT SCORES, AND WHY THE MANIFEST `type` FIELD IS THE WHOLE POINT

`editing_dmd.dataset` parses an optional per-entry `type` (`no-op`, `cycle`,
`cumulative`). The 20-edit validation manifest carries it, so the images on
disk are already partitioned by probe shape, and each shape supports a
different claim:

* `no-op` -- every instruction is "keep the image exactly as it is". Holding
  still IS the correct behavior, so CLIP-i2i / LPIPS / SSIM against the
  original measure exactly what they should. The usual objection to a
  preservation metric ("it rewards a model that stopped editing") does not
  apply, because not editing is the instruction.

* `cycle` -- a strictly alternating instruction pair (e.g. add a hat /
  remove the hat). This is the one probe here that separates "preserved the
  image" from "ignored the instruction" WITHOUT a text-conditioned metric,
  because the separation comes from the probe's construction rather than
  from the measurement: after an even number of steps the chain should be
  back at ~the original ("return" steps), and after an odd number it should
  differ from the original in one specific way ("edit" steps). A model that
  quit editing scores near-perfectly on the return steps and ALSO
  near-perfectly on the edit steps -- so the `return` - `edit` gap, not the
  preservation level, is the responsiveness signal. A gap at ~0 means the
  model is ignoring the instructions no matter how good its preservation
  looks.

* `cumulative` -- genuinely accumulating edits, where distance from the
  original is supposed to grow and a preservation metric is confounded
  exactly as the standing objection says. SKIPPED by default;
  `--include-cumulative` computes it anyway, tagged `role="cumulative"`, for
  inspection only. Do not rank checkpoints by it.

Which examples are which is read from the manifest every run -- example
indices are never hardcoded, so re-typing or extending the manifest changes
what gets scored with no edit here.

METRICS

Delegated verbatim to `editing_dmd.preservation_metrics
.compute_preservation_metrics` (CLIP image-image cosine similarity, LPIPS,
SSIM) -- deliberately NOT reimplemented or fed resized images, so a number
here is comparable to one `run_validation` logs for a new run. LPIPS in
particular is run at the images' native 1024x1024 (that module refuses a
silent resize), which is what dominates the runtime.

THE COLOUR-CAST DIAGNOSTIC IS NOT A DRIFT SCORE

Each row also carries `cast_r/g/b`: the mean signed per-channel offset
(edited minus original, in 0-255 units). This exists ONLY to check whether a
change in LPIPS/SSIM is a flat global colour shift rather than structural
drift -- a known failure of this pipeline's outputs, and the reason the
earlier pixel-difference measure was rejected outright as a drift score.
Nothing here ranks, sorts, or selects checkpoints by it, and neither should
any caller: it is a confound check on the three real metrics.

BASELINE REFERENCES

`baseline_no_lora/no_roundtrip` is the untrained editor on the same chain --
the honest "is training helping at all" reference. `baseline_no_lora/
vae_roundtrip` is the same thing with `run_multi_edit_rollout`'s
`vae_roundtrip=True`, i.e. decoding and re-encoding between edits instead of
propagating latents.

That second one is an ABLATION OF THE PROPAGATION CHOICE, not a floor. It is
tempting to read it as "the best any model could do given the autoencoder",
but measurement says otherwise: at 20 edits the roundtripping baseline is
WORSE than the plain one (LPIPS 0.573 vs 0.552, SSIM 0.323 vs 0.349), so
repeated encode/decode is itself a drift source and nothing here is bounded
below by it. Read it as evidence for the no-VAE-roundtrip design, not as a
limit on what training can achieve.

Usage:
    python scripts/score_preservation_posthoc.py \\
        --runs 'outputs/eval_rollout_length/L*_seed0' \\
                outputs/eval_rollout_length/baseline \\
        --manifest manifests/val/val_manifest_20edit.jsonl \\
        --out outputs/metrics/preservation_posthoc.jsonl \\
        --device cuda

Re-running with the same `--out` resumes: rows already present are skipped
(keyed by run/point/example/step), so an interrupted sweep continues instead
of recomputing. `--summary-only` recomputes the aggregates from an existing
JSONL without loading CLIP or LPIPS at all.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import PIL.Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from editing_dmd.dataset import VALID_ENTRY_TYPES, load_manifest  # noqa: E402

# The house convention for reading a run: average the last four milestones
# rather than trusting any single checkpoint. Drift is non-monotone in
# training time, so "the last one" is not "the best one".
HOUSE_WINDOW = (70, 80, 90, 100)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--runs", nargs="+", default=None,
        help="Run directories (each containing validation/), or globs over them. "
             "Required unless --summary-only, which reads --out and needs no runs.",
    )
    parser.add_argument("--manifest", default="manifests/val/val_manifest_20edit.jsonl")
    parser.add_argument("--out", default="outputs/metrics/preservation_posthoc.jsonl")
    parser.add_argument("--device", default="cpu", help="cpu or cuda (LPIPS/CLIP only).")
    parser.add_argument(
        "--types", nargs="+", default=["no-op", "cycle"],
        choices=sorted(VALID_ENTRY_TYPES),
        help="Manifest entry types to score. Default: no-op and cycle.",
    )
    parser.add_argument(
        "--include-cumulative", action="store_true",
        help="Also score 'cumulative' entries (confounded -- inspection only).",
    )
    parser.add_argument(
        "--milestones", nargs="+", type=int, default=None,
        help="Only these generator updates (default: every one found).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Stop after this many comparisons -- for benchmarking.",
    )
    parser.add_argument("--summary-only", action="store_true",
                        help="Re-aggregate an existing --out file; loads no models.")
    parser.add_argument("--summary-out", default=None,
                        help="Where to write the summary JSON (default: --out with _summary.json).")
    return parser.parse_args(argv)


def cycle_return_steps(instructions: list[str], depth: int) -> set[int] | None:
    """For a strictly alternating two-instruction cycle, the set of 1-based
    edit steps that should land back at ~the original image (the even ones).

    Returns None if the chain is NOT strictly alternating, rather than
    guessing a parity that would silently mislabel every row: a cycle whose
    instructions do not alternate has no well-defined "return" step, and the
    caller downgrades it instead of inventing one.
    """
    if len(instructions) < 2:
        return None
    if not all(instructions[i] == instructions[i % 2] for i in range(len(instructions))):
        return None
    if instructions[0] == instructions[1]:
        return None
    return {d for d in range(1, depth + 1) if d % 2 == 0}


def typed_examples(manifest_path: str, wanted: set[str]) -> list[dict]:
    """Manifest entries whose `type` is in `wanted`, tagged with the
    `example_NN` directory name validation writes for them.

    The directory name is positional -- `run_validation` enumerates the
    manifest in file order and names the Nth entry `example_{N:02d}` (1-based)
    -- so the index comes from the manifest's own ordering, never from a
    hardcoded list of which examples are no-ops.
    """
    entries = load_manifest(manifest_path)
    out = []
    for index, entry in enumerate(entries, start=1):
        if entry.type in wanted:
            out.append({
                "example": f"example_{index:02d}",
                "type": entry.type,
                "instructions": list(entry.instructions),
            })
    return out


def discover_points(run_dir: Path) -> list[tuple[str, int | None, Path]]:
    """The (label, generator_update, directory) triples to score in a run.

    Milestone directories carry their update count; baseline directories
    carry None, since "no-LoRA" and "VAE roundtrip" are not at any training
    step. A run with no validation/ directory yields nothing rather than
    raising -- run lists are globbed and may include unrelated directories.
    """
    validation = run_dir / "validation"
    if not validation.is_dir():
        return []
    points: list[tuple[str, int | None, Path]] = []
    for d in sorted(validation.glob("generator_update_*")):
        if d.is_dir():
            points.append((d.name, int(d.name.rsplit("_", 1)[-1]), d))
    baseline_root = validation / "baseline_no_lora"
    if baseline_root.is_dir():
        for d in sorted(p for p in baseline_root.iterdir() if p.is_dir()):
            points.append((f"baseline_no_lora/{d.name}", None, d))
    return points


def chain_depth(example_dir: Path) -> int:
    """How many edit_NN.png steps this example actually has on disk.

    Read rather than assumed: a milestone that was interrupted mid-chain has
    fewer, and scoring should cover what exists instead of failing on the
    first missing file.
    """
    return len(list(example_dir.glob("edit_*.png")))


def cast_offsets(original: PIL.Image.Image, edited: PIL.Image.Image) -> dict[str, float]:
    """Mean signed per-channel offset, edited minus original, in 0-255 units.

    A CONFOUND DIAGNOSTIC on the three real metrics -- never a drift score.
    See this module's docstring.
    """
    a = np.asarray(original.convert("RGB"), dtype=np.float32)
    b = np.asarray(edited.convert("RGB"), dtype=np.float32)
    delta = b.reshape(-1, 3).mean(axis=0) - a.reshape(-1, 3).mean(axis=0)
    return {
        "cast_r": float(delta[0]),
        "cast_g": float(delta[1]),
        "cast_b": float(delta[2]),
        "cast_absmax": float(np.abs(delta).max()),
    }


def row_key(row: dict) -> tuple:
    """Resume identity. Keyed on the run PATH, not its basename: two run
    directories can share a name (outputs/rollout_length/L1 vs
    outputs/eval_rollout_length/L1_seed0 do not, but nothing enforces it),
    and a collision there would silently skip real work.
    """
    return (row.get("run_path", row["run"]), row["point"], row["example"], row["step"])


def load_existing(out_path: Path) -> tuple[list[dict], set[tuple]]:
    """Rows already computed, so an interrupted sweep resumes.

    A malformed trailing line (an interrupted write) is dropped rather than
    aborting the run -- the row it represents is simply recomputed.
    """
    if not out_path.exists():
        return [], set()
    rows, keys = [], set()
    for line in out_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows.append(row)
        keys.add(row_key(row))
    return rows, keys


def role_for(entry_type: str, step: int, return_steps: set[int] | None) -> str:
    """What this step is supposed to look like -- the label the aggregates
    group by.

    `hold`: a no-op step, should equal the original.
    `return` / `edit`: a cycle step that should be back at the original, or
    should differ from it.
    `cycle_unaligned`: a cycle whose instructions do not strictly alternate,
    so no parity claim is made.
    `cumulative`: distance from the original is expected to grow; confounded.
    """
    if entry_type == "no-op":
        return "hold"
    if entry_type == "cycle":
        if return_steps is None:
            return "cycle_unaligned"
        return "return" if step in return_steps else "edit"
    return "cumulative"


def score(args: argparse.Namespace) -> list[dict]:
    from editing_dmd.preservation_metrics import (
        compute_preservation_metrics,
        load_preservation_models,
    )

    wanted = set(args.types)
    if args.include_cumulative:
        wanted.add("cumulative")
    examples = typed_examples(args.manifest, wanted)
    if not examples:
        raise SystemExit(f"{args.manifest}: no entries of type {sorted(wanted)}")

    run_dirs: list[Path] = []
    for pattern in args.runs:
        matched = sorted(glob.glob(pattern))
        if not matched:
            print(f"warning: --runs pattern matched nothing: {pattern}", file=sys.stderr)
        run_dirs.extend(Path(m) for m in matched)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, done = load_existing(out_path)
    if done:
        print(f"resuming: {len(done)} rows already in {out_path}", flush=True)

    print(f"loading CLIP + LPIPS onto {args.device} ...", flush=True)
    models = load_preservation_models()

    written = 0
    started = time.time()
    with models.on_device(args.device), out_path.open("a") as sink:
        for run_dir in run_dirs:
            points = discover_points(run_dir)
            if not points:
                print(f"warning: no validation/ under {run_dir}", file=sys.stderr)
                continue
            for label, update, point_dir in points:
                if args.milestones is not None and update not in args.milestones:
                    continue
                for spec in examples:
                    example_dir = point_dir / spec["example"]
                    original_path = example_dir / "original.png"
                    if not original_path.exists():
                        continue
                    depth = chain_depth(example_dir)
                    if depth == 0:
                        continue
                    return_steps = (
                        cycle_return_steps(spec["instructions"], depth)
                        if spec["type"] == "cycle" else None
                    )
                    # One decode of the original per example dir, reused for
                    # every step in its chain.
                    original = PIL.Image.open(original_path).convert("RGB")
                    for step in range(1, depth + 1):
                        key = (str(run_dir), label, spec["example"], step)
                        if key in done:
                            continue
                        edited_path = example_dir / f"edit_{step:02d}.png"
                        if not edited_path.exists():
                            continue
                        edited = PIL.Image.open(edited_path).convert("RGB")
                        metrics = compute_preservation_metrics(models, original, edited)
                        row = {
                            "run": run_dir.name,
                            "run_path": str(run_dir),
                            "point": label,
                            "update": update,
                            "example": spec["example"],
                            "type": spec["type"],
                            "step": step,
                            "depth": depth,
                            "role": role_for(spec["type"], step, return_steps),
                            **metrics,
                            **cast_offsets(original, edited),
                        }
                        sink.write(json.dumps(row) + "\n")
                        sink.flush()
                        rows.append(row)
                        done.add(key)
                        written += 1
                        if written % 50 == 0:
                            rate = written / max(time.time() - started, 1e-9)
                            print(f"  {written} rows  ({rate:.2f}/s)  "
                                  f"{run_dir.name} {label} {spec['example']}", flush=True)
                        if args.limit is not None and written >= args.limit:
                            elapsed = time.time() - started
                            print(f"--limit {args.limit} reached in {elapsed:.1f}s "
                                  f"({written / max(elapsed, 1e-9):.2f} rows/s)", flush=True)
                            return rows
    elapsed = time.time() - started
    print(f"wrote {written} new rows in {elapsed:.1f}s "
          f"({written / max(elapsed, 1e-9):.2f}/s)" if written else "no new rows to write", flush=True)
    return rows


def _mean(values: list[float]) -> float | None:
    return float(statistics.fmean(values)) if values else None


def dedupe(rows: list[dict]) -> list[dict]:
    """Collapse rows that share a `row_key`, keeping the last occurrence.

    Needed because the same `--out` file can legitimately be written by two
    jobs at once -- the intended pattern when a run is queued on a scarce
    partition and simultaneously on a preemptible one, so whichever starts
    first wins. Both start from the same resume set, so a brief overlap
    produces duplicate keys; their metric values agree except for
    cross-device float drift, but a duplicate would still be counted twice
    in a mean. Line-level appends are atomic, so no row is ever torn.
    """
    unique: dict[tuple, dict] = {}
    for row in rows:
        unique[row_key(row)] = row
    return list(unique.values())


def summarize(rows: list[dict]) -> dict:
    """Aggregate to one record per (run, point), plus a house-window record
    per run averaging the last four milestones.

    Rows are deduplicated by `row_key` first -- see `dedupe`. A run is its
    PATH, as in `row_key`: two run directories with the same basename stay
    two records (each carries `run_path`; `run` is the basename for display).

    `responsiveness_gap` is `clip_similarity[return] - clip_similarity[edit]`
    on the cycle probe: how much more the even (should-be-restored) steps
    look like the original than the odd (should-be-edited) steps do. At ~0
    the model is ignoring the instruction; a preservation level alone cannot
    tell you that.
    """
    rows = dedupe(rows)
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row.get("run_path", row["run"]), row["point"], row["update"])
        for metric in ("clip_similarity", "lpips", "ssim", "cast_absmax"):
            buckets[key][f"{row['role']}::{metric}"].append(row[metric])

    def record(run_path: str, point: str, update: int | None, acc: dict[str, list[float]]) -> dict:
        rec = {"run": Path(run_path).name, "run_path": run_path, "point": point, "update": update,
               "n": sum(len(v) for k, v in acc.items() if k.endswith("::clip_similarity"))}
        for role in ("hold", "return", "edit", "cumulative", "cycle_unaligned"):
            for metric in ("clip_similarity", "lpips", "ssim", "cast_absmax"):
                values = acc.get(f"{role}::{metric}")
                if values:
                    rec[f"{role}_{metric}"] = _mean(values)
        if "return_clip_similarity" in rec and "edit_clip_similarity" in rec:
            rec["responsiveness_gap"] = rec["return_clip_similarity"] - rec["edit_clip_similarity"]
        return rec

    per_point = [record(run_path, point, update, acc)
                 for (run_path, point, update), acc in sorted(
                     buckets.items(), key=lambda kv: (kv[0][0], kv[0][2] is None, kv[0][2] or 0))]

    house: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (run_path, _point, update), acc in buckets.items():
        if update in HOUSE_WINDOW:
            for name, values in acc.items():
                house[run_path][name].extend(values)
    per_house = [record(run_path, f"house_window_{'_'.join(map(str, HOUSE_WINDOW))}", None, acc)
                 for run_path, acc in sorted(house.items())]

    return {"per_point": per_point, "house_window": per_house,
            "house_window_milestones": list(HOUSE_WINDOW), "rows": len(rows)}


def print_summary(summary: dict) -> None:
    paths: dict[str, set] = defaultdict(set)
    for rec in summary["per_point"]:
        paths[rec["run"]].add(rec["run_path"])
    same_name = {name for name, run_paths in paths.items() if len(run_paths) > 1}

    def table(records: list[dict], title: str) -> None:
        if not records:
            return
        print(f"\n=== {title} ===")
        head = (f"{'run':<14}{'point':<28}{'n':>5}"
                f"{'hold_clip':>11}{'hold_lpips':>11}{'hold_ssim':>10}"
                f"{'ret_clip':>10}{'edit_clip':>10}{'gap':>8}{'cast':>7}")
        print(head)
        print("-" * len(head))
        for rec in records:
            def fmt(key: str, width: int, digits: int = 4) -> str:
                value = rec.get(key)
                return f"{value:>{width}.{digits}f}" if value is not None else f"{'-':>{width}}"
            run = rec["run_path"] if rec["run"] in same_name else rec["run"]  # basenames collide: show the path
            print(f"{run:<13} {rec['point']:<28}{rec['n']:>5}"
                  f"{fmt('hold_clip_similarity', 11)}{fmt('hold_lpips', 11)}"
                  f"{fmt('hold_ssim', 10)}{fmt('return_clip_similarity', 10)}"
                  f"{fmt('edit_clip_similarity', 10)}{fmt('responsiveness_gap', 8)}"
                  f"{fmt('hold_cast_absmax', 7, 2)}")

    table(summary["per_point"], "per checkpoint")
    table(summary["house_window"],
          f"house window (updates {', '.join(map(str, summary['house_window_milestones']))})")
    print("\nhold_* = no-op probes (holding still is correct -- higher clip/ssim, lower lpips is better)")
    print("ret/edit_clip + gap = cycle probe; gap ~ 0 means the model is ignoring the instructions")
    print("cast = mean |per-channel offset| on no-op steps, a CONFOUND CHECK on lpips/ssim, not a drift score")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.summary_only:
        rows, _ = load_existing(Path(args.out))
        if not rows:
            raise SystemExit(f"{args.out}: nothing to summarize")
    else:
        if not args.runs:
            raise SystemExit("--runs is required unless --summary-only is given")
        rows = score(args)
    summary = summarize(rows)
    summary_path = Path(args.summary_out or str(Path(args.out)).replace(".jsonl", "") + "_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print_summary(summary)
    print(f"\nrows: {summary['rows']}  summary: {summary_path}")


if __name__ == "__main__":
    main()
