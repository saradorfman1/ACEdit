"""Post-hoc TEXT-CONDITIONED responsiveness scoring over validation PNGs that
already exist on disk -- the measurement this repo has never had.

WHY THIS EXISTS

Every metric in `score_preservation_posthoc.py` is image-to-image: CLIP-i2i,
LPIPS, SSIM all compare the edited image to the original, and all three reward
a model that quit editing. The repo's one existing defence is structural rather
than measured -- the `cycle` probe's `return` minus `edit` gap, which separates
"preserved" from "ignored" by construction. That gap sat within +/-0.015 of zero
for all nine grid arms, E9 and E3src included, so it distinguished nothing and
every checkpoint decision stayed a judgement by eye.

This script measures obedience directly, from the instruction text, and like the
rest of the metric half it touches no GPU job: it reads the PNGs validation
already wrote. Same CLIP checkpoint as the preservation metrics
(`openai/clip-vit-base-patch32`, via `load_preservation_models`), so numbers
here sit in the same embedding space as the CLIP-i2i column next to them.

WHAT IT MEASURES, PER CHAIN TYPE

`cycle` -- instructions strictly alternate between two opposites ("Add a red hat
  to the astronaut on the right." / "Remove the hat from the astronaut on the
  right."). That pair defines a real semantic axis with no captions required:

      t_dir  = normalise(emb_txt(odd instruction) - emb_txt(even instruction))
      i_dir  = normalise(emb_img(I_k) - emb_img(I_(k-1)))
      s_k    = cos(i_dir, t_dir) * (+1 on an odd step, -1 on an even step)

  `dir_clip` is the mean of s_k. Positive means the image moves the way the
  instruction names AND reverses when the instruction reverses -- obedience.
  Zero means the image is not tracking the instruction at all. Negative means it
  moves against it. This is CLIP directional similarity in its honest form: the
  text direction comes from two real instructions, not from captions invented
  here.

`cumulative` -- each instruction is unique, so there is no opposite to subtract.
  Instead ask whether each edit made the image match its OWN instruction better
  than the previous image did:

      d_k = cos(emb_img(I_k), emb_txt(instr_k)) - cos(emb_img(I_(k-1)), emb_txt(instr_k))

  `dtext_clip` is the mean of d_k. Positive means each step moved toward what it
  was told to do.

`no-op` -- SKIPPED. "Keep the image exactly as it is" has no semantic direction,
  and preservation already measures that case correctly, which is the one thing
  the standing objection does not apply to.

`edit_magnitude` is recorded for every chain: the mean L2 norm of the raw,
UNNORMALISED CLIP image delta between consecutive steps. It exists to separate
the two ways `dir_clip` can land near zero -- a model making no change at all
(magnitude ~0) and a model making large changes uncorrelated with the
instruction (magnitude large). Read them together or not at all: a directional
cosine computed on a delta of length zero is noise, and this is the column that
tells you so.

WHAT THIS DOES NOT FIX

A high `dir_clip` says the image moved as instructed; it says nothing about
drift. Read it ALONGSIDE preservation, never instead of it -- the pair is the
point, since either number alone is satisfiable by a degenerate model. CLIP is
also weak at counting, spatial relations and identity, so treat a difference of
a few thousandths as noise and look at the trend across checkpoints instead.

Usage:
    python scripts/score_responsiveness_posthoc.py \\
        --runs '<run_dir>/*' \\
        --manifest manifests/val/val_manifest_20edit.jsonl \\
        --out outputs/metrics/responsiveness_posthoc.jsonl \\
        --device cuda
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from editing_dmd.preservation_metrics import DEFAULT_CLIP_CHECKPOINT  # noqa: E402

from score_preservation_posthoc import (  # noqa: E402
    chain_depth,
    discover_points,
    typed_examples,
)

SCORED_TYPES = {"cycle", "cumulative"}


class ClipOnly:
    """CLIP alone, deliberately NOT via `load_preservation_models`.

    That loader also builds LPIPS, which this script never calls; on a small
    shared machine the extra network was enough to get the process OOM-killed. The
    checkpoint constant is still imported from `preservation_metrics`, so the
    embedding space stays identical to the CLIP-i2i column these numbers sit
    next to -- that is the part that has to match, not the loader.
    """

    def __init__(self, checkpoint: str, device: str):
        from transformers import CLIPModel, CLIPProcessor

        self.clip_model = CLIPModel.from_pretrained(checkpoint)
        self.clip_model.eval()
        self.clip_model.requires_grad_(False)
        self.clip_model.to(device)
        self.clip_processor = CLIPProcessor.from_pretrained(checkpoint)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", nargs="+",
                   help="Run directories or globs; each is expected to hold validation/.")
    p.add_argument("--manifest", default="manifests/val/val_manifest_20edit.jsonl")
    p.add_argument("--out", help="JSONL output path; appended to, deduped by key.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--clip-checkpoint", default=None,
                   help="Override the CLIP checkpoint. Leave unset to match the preservation "
                        "metrics exactly -- a different checkpoint makes the two incomparable.")
    p.add_argument("--max-depth", type=int, default=None,
                   help="Score only the first N edits of each chain (default: all on disk).")
    p.add_argument("--self-test", action="store_true",
                   help="Check the embedders and the sign convention on synthetic inputs, then "
                        "exit. Cheap, and it fails in seconds where a wrong extraction would "
                        "otherwise produce a full run of plausible-looking nonsense.")
    args = p.parse_args(argv)
    # --runs/--out are required for scoring but meaningless for --self-test,
    # which loads the model, checks the sign convention and exits.
    if not args.self_test:
        missing = [n for n in ("runs", "out") if not getattr(args, n)]
        if missing:
            p.error("the following arguments are required: " + ", ".join("--" + m for m in missing))
    return args


def self_test(models) -> int:
    """Does a red square embed nearer to 'red' than to 'blue', and does the
    directional statistic get its SIGN right?

    The second half is the part worth testing. `dir_clip` is only meaningful if
    a change toward what the text names scores positive, and a metric with a
    flipped sign would still produce numbers that look entirely reasonable.
    """
    red = PIL.Image.new("RGB", (224, 224), (220, 40, 40))
    blue = PIL.Image.new("RGB", (224, 224), (40, 40, 220))
    img = _unit(embed_images(models, [red, blue]))
    txt = _unit(embed_texts(models, ["a red square", "a blue square"]))

    ok = True
    r_r, r_b = float(img[0] @ txt[0]), float(img[0] @ txt[1])
    b_b, b_r = float(img[1] @ txt[1]), float(img[1] @ txt[0])
    print(f"  red image:  'red' {r_r:+.4f}  'blue' {r_b:+.4f}   {'OK' if r_r > r_b else 'FAIL'}")
    print(f"  blue image: 'blue' {b_b:+.4f} 'red' {b_r:+.4f}   {'OK' if b_b > b_r else 'FAIL'}")
    ok &= r_r > r_b and b_b > b_r

    # Sign convention: going blue -> red is a move along the "red minus blue"
    # text axis, so the alignment must be POSITIVE. The reverse must be negative.
    t_dir = _unit(txt[0] - txt[1])
    fwd = float(_unit(img[0] - img[1]) @ t_dir)
    rev = float(_unit(img[1] - img[0]) @ t_dir)
    print(f"  blue->red along 'red - blue': {fwd:+.4f}  {'OK' if fwd > 0 else 'FAIL'}")
    print(f"  red->blue along 'red - blue': {rev:+.4f}  {'OK' if rev < 0 else 'FAIL'}")
    ok &= fwd > 0 and rev < 0

    print("self-test:", "PASSED" if ok else "FAILED", flush=True)
    return 0 if ok else 1


def _features(out) -> torch.Tensor:
    """The projected embedding, whichever shape this transformers version
    returns it in.

    transformers >= 5 returns a `BaseModelOutputWithPooling` from
    `get_image_features` / `get_text_features` rather than a tensor, with the
    projected embedding in `.pooler_output` -- the same thing
    `preservation_metrics.compute_clip_similarity` already documents and
    handles. Accept both so this does not break in either direction on a
    version bump.
    """
    return (out.pooler_output if hasattr(out, "pooler_output") else out).float()


@torch.no_grad()
def embed_images(models, images: list[PIL.Image.Image]) -> torch.Tensor:
    device = next(models.clip_model.parameters()).device
    inputs = models.clip_processor(images=[im.convert("RGB") for im in images], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    return _features(models.clip_model.get_image_features(**inputs))


@torch.no_grad()
def embed_texts(models, texts: list[str]) -> torch.Tensor:
    device = next(models.clip_model.parameters()).device
    inputs = models.clip_processor(
        text=texts, return_tensors="pt", padding=True, truncation=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    return _features(models.clip_model.get_text_features(**inputs))


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def score_chain(models, example_dir: Path, entry: dict, depth: int) -> dict | None:
    """One chain's responsiveness numbers, or None if it cannot be scored.

    Images are embedded once as a batch: `original.png` followed by
    `edit_01..edit_depth`, so step k compares index k against k-1 with no
    re-encoding.
    """
    paths = [example_dir / "original.png"] + [
        example_dir / f"edit_{k:02d}.png" for k in range(1, depth + 1)
    ]
    if not all(p.exists() for p in paths):
        return None
    img = embed_images(models, [PIL.Image.open(p) for p in paths])
    deltas = img[1:] - img[:-1]
    magnitude = float(deltas.norm(dim=-1).mean())

    instructions = entry["instructions"][:depth]
    row: dict = {"edit_magnitude": magnitude, "n_steps": depth}

    if entry["type"] == "cycle":
        # The two alternating instructions define the axis. Step k applies
        # instructions[k-1]; odd k is the "odd" instruction by construction.
        odd, even = instructions[0], instructions[1] if len(instructions) > 1 else None
        if even is None or odd == even:
            return None
        t = embed_texts(models, [odd, even])
        t_dir = _unit(t[0] - t[1])
        signs = torch.tensor(
            [1.0 if (k % 2 == 1) else -1.0 for k in range(1, depth + 1)],
            device=deltas.device,
        )
        aligned = (_unit(deltas) * t_dir).sum(-1) * signs
        row["dir_clip"] = float(aligned.mean())
        row["dir_clip_odd"] = float(aligned[0::2].mean())
        row["dir_clip_even"] = float(aligned[1::2].mean()) if depth > 1 else None
    elif entry["type"] == "cumulative":
        t = _unit(embed_texts(models, instructions))
        img_u = _unit(img)
        # cos(I_k, instr_k) - cos(I_(k-1), instr_k): did step k move the image
        # toward the thing step k was told to do?
        after = (img_u[1:] * t).sum(-1)
        before = (img_u[:-1] * t).sum(-1)
        row["dtext_clip"] = float((after - before).mean())
    else:
        return None
    return row


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    models = ClipOnly(args.clip_checkpoint or DEFAULT_CLIP_CHECKPOINT, args.device)
    if args.self_test:
        raise SystemExit(self_test(models))

    examples = typed_examples(args.manifest, SCORED_TYPES)
    if not examples:
        raise SystemExit(f"{args.manifest}: no cycle or cumulative entries to score")

    run_dirs: list[Path] = []
    for pattern in args.runs:
        run_dirs.extend(sorted(Path(p) for p in glob.glob(pattern)))
    if not run_dirs:
        raise SystemExit(f"no run directories matched {args.runs}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple] = set()
    text = out_path.read_text() if out_path.exists() else ""
    for line in text.splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # blank, or torn by a kill mid-write: that row is scored again
            continue
        # rows record the absolute path (older rows: as typed, read against this cwd)
        seen.add((os.path.abspath(r.get("run_path", r["run"])), r["point"], r["example"]))
    print(f"{len(seen)} rows already scored; skipping those", flush=True)

    # APPEND AND FLUSH PER ROW, deliberately. Buffering the whole run and
    # writing at the end lost two hours of completed scoring to a walltime
    # timeout: the rows existed, and none of them reached disk. Because the
    # skip set above is rebuilt from the file, incremental writing also makes
    # this job resumable -- resubmitting after a timeout continues where it
    # stopped instead of starting over.
    added = 0
    out_fh = open(out_path, "a")
    if text and not text.endswith("\n"):  # a torn last row: start ours on a line of their own
        out_fh.write("\n")
    for run_dir in run_dirs:
        for point_name, update, point_dir in discover_points(run_dir):
            for entry in examples:
                # the path (basenames can collide), absolute: a run is the same run however --runs spelled it
                key = (os.path.abspath(run_dir), point_name, entry["example"])
                if key in seen:
                    continue
                example_dir = point_dir / entry["example"]
                if not example_dir.is_dir():
                    continue
                depth = chain_depth(example_dir)
                if args.max_depth is not None:
                    depth = min(depth, args.max_depth)
                if depth < 2:
                    continue
                scored = score_chain(models, example_dir, entry, depth)
                if scored is None:
                    continue
                row = {
                    "run": run_dir.name, "run_path": os.path.abspath(run_dir), "point": point_name,
                    "update": update, "example": entry["example"], "type": entry["type"],
                    **scored,
                }
                out_fh.write(json.dumps(row) + "\n")
                out_fh.flush()
                seen.add(key)
                added += 1
                headline = row.get("dir_clip", row.get("dtext_clip"))
                print(f"{run_dir.name:26s} {point_name:24s} {entry['example']} "
                      f"{entry['type']:<10s} score={headline:+.4f} "
                      f"mag={row['edit_magnitude']:6.2f}", flush=True)

    out_fh.close()
    print(f"\nappended {added} new rows to {out_path} ({len(seen)} total)", flush=True)


if __name__ == "__main__":
    main()
