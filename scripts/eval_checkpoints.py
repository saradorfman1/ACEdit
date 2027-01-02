"""Generator-only evaluation of saved checkpoints on any validation manifest.

Loads ONLY the generator pipeline (no real/fake score), attaches the same LoRA the
training script attaches, loads each checkpoint's `generator_lora_state_dict`, and
calls the training script's own `run_validation` -- same rollout, same per-example
seeds (`VALIDATION_SEED_BASE + example_index`), same PNG layout and the same
`preservation_metrics.jsonl` rows for no-op examples. Rows shared with a run's
in-training validation set therefore reproduce its images, which is the check that
this path is the training path.

The LoRA's rank and alpha are the ones the run trained with, looked up in the
trainer's `--resume-from` order (the checkpoint's `run_state`, else the run's
`config.json`; `recorded_lora_settings`); an explicit --lora-rank / --lora-alpha
must agree with them. Checkpoints load strictly
(`editing_dmd.checkpointing.load_lora_state_dict`): a checkpoint whose keys do not
match the attached adapter is an error, never a partial load on top of the previous
checkpoint's weights. Settings and checkpoint files are checked before any model loads
(`resolve_lora_settings` refuses a checkpoint that is not there).

`--untrained` evaluates the zero-init LoRA (the generator_updates=0 point).

`--vae-roundtrip` hands each edit the previous edit's decoded-and-re-encoded IMAGE
instead of its raw latent (the baseline's vae_roundtrip mode; LME-Bench's protocol).
It is not the training path, so an out-dir holds one mode: `validation/handoff`
records it ("latent" or "image") and a run asking for the other one is refused, even
when nothing is left to do. An out-dir with results but no record (made before the
record existed) is refused until its mode is written by hand, e.g.
`echo image > <out-dir>/validation/handoff` for LME-Bench's p512 rows.

Output: <out-dir>/validation/generator_update_NNNN/example_NN/..., plus
<out-dir>/validation/preservation_metrics.jsonl. A point is done when every
example's last edit is saved and the jsonl holds exactly its rows: one per no-op
example and edit index, no more, no fewer. A killed job resumes:
  * a point whose PNGs are all intact but whose rows are missing, partial or duplicated
    gets its rows recomputed from those PNGs (lossless: the pixels `run_validation`
    scored); its images, the run's record, are not rendered again;
  * any other unfinished point (an image missing or damaged, or a regeneration that
    was cut short: `.regenerating` in the point's directory) is generated again whole,
    after its rows are dropped;
  * a torn last line of the jsonl (a job killed mid-append), or a last row missing its
    newline, is repaired; an unreadable line anywhere else stops the job, for a person.
One job works on an out-dir at a time (`validation/.eval_lock`, an `editing_dmd/claims.py`
claim keyed on the SLURM job id, so a requeued job resumes its own lock; hence one
eval_checkpoints process per SLURM job per out-dir). A job started while another live
job holds it exits with code 75 and does nothing, so jobs that depend on it (afterok)
do not start; one started after the holder died takes over. A job whose points are
all done exits 0 without waiting for the lock.

Usage:
  python scripts/eval_checkpoints.py --generator-model <path> --run-dir <training run> \
      --updates 100 200 300 --validation-manifest manifests/val/val_manifest_20edit.jsonl \
      --out-dir outputs/eval_v2/<name> [--untrained]
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import PIL.Image
import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from peft.utils import get_peft_model_state_dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_editing_dmd as t  # noqa: E402
from editing_dmd import claims  # noqa: E402
from editing_dmd.checkpointing import load_lora_state_dict, read_checkpoint  # noqa: E402
from editing_dmd.dataset import load_manifest  # noqa: E402
from editing_dmd.lora_setup import LoraSettings, attach_lora  # noqa: E402
from editing_dmd.preservation_metrics import compute_preservation_metrics  # noqa: E402

DEFAULT_LORA = {"lora_rank": 16, "lora_alpha": 16, "lora_dropout": 0.0}  # the training script's defaults
BUSY_EXIT = 75  # EX_TEMPFAIL: another live job holds the out-dir


def checkpoint_path(run_dir: str | Path, gu: int) -> Path:
    return Path(run_dir) / "checkpoints" / f"generator_update_{gu:04d}.pt"


def _lora_of(settings: dict | None) -> dict | None:
    if not settings or "lora_rank" not in settings or "lora_alpha" not in settings:
        return None
    return {"lora_rank": settings["lora_rank"], "lora_alpha": settings["lora_alpha"],
            "lora_dropout": settings.get("lora_dropout", DEFAULT_LORA["lora_dropout"])}


def recorded_lora_settings(ckpt_path: str | Path, checkpoint: dict | None = None) -> tuple[dict | None, str | None]:
    """The LoRA rank/alpha/dropout the checkpoint's run trained with, and where they were read: the checkpoint's
    `run_state` first, as `--resume-from` reads it (`train_editing_dmd._resume_reference`), else the `config.json` of
    the run directory holding the checkpoint (a checkpoint without `run_state`; this trainer's `run_state` always
    records the LoRA settings). `checkpoint` is the loaded checkpoint; without it the file is memory-mapped, so its
    weights are not read. (None, None) when neither records them."""
    if checkpoint is None and Path(ckpt_path).exists():
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    for source in (checkpoint or {}, {}):  # run_state first; then config.json alone
        settings, _, _, _, where = t._resume_reference(source, str(ckpt_path))
        if _lora_of(settings):
            return _lora_of(settings), where
    return None, None


def resolve_lora_settings(ckpt_paths, *, rank: int | None = None, alpha: int | None = None) -> LoraSettings:
    """The LoRA to attach for the checkpoints `ckpt_paths`: the settings their runs recorded (they must all agree).
    An explicit rank/alpha must equal the recorded one; it only fills in for a run that records none. With no
    checkpoint (only untrained points) the explicit values, else the training defaults: a zero-init LoRA is the base
    model at any rank/alpha."""
    explicit = {k: v for k, v in (("lora_rank", rank), ("lora_alpha", alpha)) if v is not None}
    paths = list(dict.fromkeys(Path(p) for p in ckpt_paths))
    missing = [str(p) for p in paths if not p.exists()]
    if missing:  # every caller loads these next: fail before any model loads
        raise SystemExit(f"checkpoints not found: {', '.join(missing)}")
    chosen, chosen_from = None, None
    for path in paths:
        settings, where = recorded_lora_settings(path)
        if settings is None:
            missing = [k for k in ("lora_rank", "lora_alpha") if k not in explicit]
            if missing:
                raise SystemExit(f"{path}: neither its run_state nor its run's config.json records the LoRA "
                                 "settings; pass " + " and ".join(f"--{k.replace('_', '-')}" for k in missing))
            settings, where = {**DEFAULT_LORA, **explicit}, "the command line"
        clash = {k: (v, settings[k]) for k, v in explicit.items() if settings[k] != v}
        if clash:
            raise SystemExit(f"{path} trained with " + ", ".join(f"{k}={rec}" for k, (_, rec) in clash.items())
                             + f" ({where}), but the command line asks for "
                             + ", ".join(f"{k}={v}" for k, (v, _) in clash.items()))
        if chosen is None:
            chosen, chosen_from = settings, path
        elif (settings["lora_rank"], settings["lora_alpha"]) != (chosen["lora_rank"], chosen["lora_alpha"]):
            raise SystemExit(f"checkpoints with different LoRA settings in one process: {chosen_from} rank/alpha "
                             f"{chosen['lora_rank']}/{chosen['lora_alpha']}, {path} "
                             f"{settings['lora_rank']}/{settings['lora_alpha']}; evaluate them in separate calls")
    chosen = chosen or {**DEFAULT_LORA, **explicit}
    return LoraSettings(rank=chosen["lora_rank"], alpha=chosen["lora_alpha"], dropout=chosen["lora_dropout"])


def load_generator_lora(transformer, run_dir: Path, gu: int, settings: LoraSettings,
                        expect_sha256: str | None = None) -> str:
    """Load <run_dir>/checkpoints/generator_update_<gu>.pt's generator LoRA into `transformer` (attached with
    `settings`), strictly; returns a label for the log. With `expect_sha256`, the file is read once and its bytes are
    hashed and loaded from memory: the weights loaded are exactly the bytes checked (a file rewritten since it was
    first hashed is refused)."""
    ckpt_path = checkpoint_path(run_dir, gu)
    if expect_sha256 is None:
        ckpt = read_checkpoint(ckpt_path, map_location="cpu")
    else:
        data = Path(ckpt_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expect_sha256:
            raise SystemExit(f"{ckpt_path}: content changed since it was checked (sha256 differs)")
        ckpt = read_checkpoint(io.BytesIO(data), map_location="cpu")
        del data
    recorded, where = recorded_lora_settings(ckpt_path, ckpt)
    if recorded is not None and (recorded["lora_rank"], recorded["lora_alpha"]) != (settings.rank, settings.alpha):
        raise SystemExit(f"{ckpt_path}: trained with LoRA rank/alpha {recorded['lora_rank']}/{recorded['lora_alpha']} "
                         f"({where}), but the attached adapter has {settings.rank}/{settings.alpha}")
    load_lora_state_dict(transformer, ckpt["generator_lora_state_dict"], name=str(ckpt_path))
    return f"{ckpt_path} (step {ckpt['step']})"


def _read_jsonl(jsonl: Path) -> tuple[list[dict], bool]:
    """(rows, whether the file needs repair): what a job killed mid-append leaves -- a torn last line, or a last row
    without its newline, which the next append would join to its own first row. An unreadable line anywhere else is
    not that, and stops the job."""
    if not jsonl.exists():
        return [], False
    text = jsonl.read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    rows = []
    for n, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n == len(lines):
                return rows, True
            raise SystemExit(f"{jsonl}: line {n} of {len(lines)} is not JSON; only a torn last line is repaired")
    return rows, bool(text) and not text.endswith("\n")


def _rewrite(jsonl: Path, rows: list[dict]) -> None:
    tmp = jsonl.with_name(f".{jsonl.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.replace(tmp, jsonl)


def _intact(path: Path) -> bool:
    """Is `path` a whole image (`verify` reads every chunk and its checksum without decoding the pixels)? A PNG cut
    short by a kill or a full quota is not."""
    try:
        with PIL.Image.open(path) as image:
            image.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def _rows_from_pngs(point: Path, dataset, noop: list[int], num_edits: int, gu: int, models) -> list[dict]:
    """`run_validation`'s preservation rows for point `gu`, from its saved PNGs: per no-op example, edit 0 (the
    source vs itself) to edit `num_edits`, against the source image as the dataset loads it."""
    rows = []
    with models.on_device("cuda" if torch.cuda.is_available() else "cpu"):
        for index in noop:
            source = dataset[index].image
            example = point / f"example_{index + 1:02d}"
            chain = [source] + [PIL.Image.open(example / f"edit_{k:02d}.png").convert("RGB")
                                for k in range(1, num_edits + 1)]
            for edit_index, image in enumerate(chain):
                rows.append({"generator_updates": gu, "iteration": gu, "example_index": index,
                             "edit_index": edit_index, **compute_preservation_metrics(models, source, image)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generator-model", required=True)
    ap.add_argument("--run-dir", help="training run dir holding checkpoints/generator_update_NNNN.pt")
    ap.add_argument("--updates", type=int, nargs="*", default=[])
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--validation-manifest", required=True)
    ap.add_argument("--validation-num-edits", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lora-rank", type=int, help="default: the run's (checkpoint run_state, else config.json)")
    ap.add_argument("--lora-alpha", type=int, help="default: the run's (checkpoint run_state, else config.json)")
    ap.add_argument("--lora-dropout", type=float, help="ignored: evaluation runs in eval mode (kept for old launchers)")
    ap.add_argument("--vae-roundtrip", action="store_true",
                    help="propagate each edit through a VAE decode/encode (image hand-off)")
    args = ap.parse_args(argv)
    if not args.untrained and not args.updates:
        ap.error("give --updates and/or --untrained")
    if args.updates and not args.run_dir:
        ap.error("--updates needs --run-dir")

    num_edits = args.validation_num_edits  # every entry has exactly this many (load_manifest checks it)
    entries = load_manifest(args.validation_manifest, num_edits=num_edits)
    noop = [i for i, entry in enumerate(entries) if entry.type == "no-op"]
    expected = Counter((i, e) for i in noop for e in range(num_edits + 1))  # one row per no-op example and edit
    points = list(dict.fromkeys(([0] if args.untrained else []) + list(args.updates)))
    out = Path(args.out_dir)
    validation = out / "validation"
    jsonl = validation / "preservation_metrics.jsonl"
    mode = "image" if args.vae_roundtrip else "latent"
    handoff = validation / "handoff"

    def check_handoff() -> bool:
        """Stop on another mode's out-dir; True if it has neither a record nor results (this run records its mode)."""
        if handoff.exists():
            recorded = handoff.read_text().strip()
            if recorded not in ("latent", "image"):
                raise SystemExit(f"{handoff} holds {recorded!r}, not latent or image: check how {out}'s images were "
                                 f"made and write the right one")
            if recorded != mode:
                raise SystemExit(f"{out} holds {recorded} hand-off results ({handoff}); this run asks for {mode} "
                                 f"hand-off: give it its own --out-dir")
            return False
        if any(validation.glob("generator_update_*")):
            raise SystemExit(f"{out} has results but no hand-off record: check how they were made, then write it "
                             f"(echo latent > {handoff}, or image if they were made with --vae-roundtrip)")
        return True

    check_handoff()

    def point_dir(gu: int) -> Path:
        return validation / f"generator_update_{gu:04d}"

    def last_edits(gu: int) -> list[Path]:
        return [point_dir(gu) / f"example_{i + 1:02d}" / f"edit_{num_edits:02d}.png" for i in range(len(entries))]

    def rows_of(gu: int, rows: list[dict]) -> Counter:
        return Counter((r["example_index"], r["edit_index"]) for r in rows if r.get("generator_updates") == gu)

    def done(gu: int, rows: list[dict]) -> bool:
        return all(p.exists() for p in last_edits(gu)) and rows_of(gu, rows) == expected

    rows, repair = _read_jsonl(jsonl)
    todo = [gu for gu in points if not done(gu, rows)]
    print(f"{len(entries)} examples; points {points}; to do {todo}", flush=True)
    lock = validation / ".eval_lock"
    if not todo:  # nothing to evaluate: repair the jsonl if it is free, never wait or fail for it
        if repair and claims.claim(lock):
            try:
                rows, repair = _read_jsonl(jsonl)
                if repair:
                    print(f"{jsonl}: repaired its end (a job killed mid-append)", flush=True)
                    _rewrite(jsonl, rows)
            finally:
                claims.release(lock)
        return 0

    lock.parent.mkdir(parents=True, exist_ok=True)
    if not claims.claim(lock):
        holder = claims.holder(lock)
        if not holder:  # no live job holds it: the claim could not be made (its reason is printed above)
            raise SystemExit(f"could not take {lock} (quota full, or not a directory?)")
        print(f"{out} is being evaluated by job {holder}, which is alive: exiting without work "
              f"(code {BUSY_EXIT})", flush=True)
        return BUSY_EXIT

    def write(rows: list[dict]) -> None:  # every rewrite, only while this job still holds the out-dir
        if not claims.holds(lock):
            raise SystemExit(f"lost {lock} to job {claims.holder(lock)}: stopping before writing {jsonl}")
        _rewrite(jsonl, rows)

    try:
        if check_handoff():  # again, now that no other job writes this out-dir
            handoff.write_text(mode + "\n")
        rows, repair = _read_jsonl(jsonl)  # again, now that no other job writes it
        if repair:
            print(f"{jsonl}: repaired its end (a job killed mid-append)", flush=True)
            write(rows)
        todo = [gu for gu in points if not done(gu, rows)]
        dataset = t.build_validation_dataset(args.validation_manifest, num_edits) if todo else None

        def intact(gu: int) -> bool:  # every image of the point, and no regeneration of it cut short
            return not (point_dir(gu) / ".regenerating").exists() and all(
                _intact(point_dir(gu) / f"example_{i + 1:02d}" / f"edit_{k:02d}.png")
                for i in range(len(entries)) for k in range(1, num_edits + 1))

        rows_only = [gu for gu in todo if all(p.exists() for p in last_edits(gu)) and intact(gu)]
        generate = [gu for gu in todo if gu not in rows_only]
        settings = resolve_lora_settings([checkpoint_path(args.run_dir, gu) for gu in generate if gu],
                                         rank=args.lora_rank, alpha=args.lora_alpha)
        preservation_models = t.load_preservation_models() if noop and todo else None

        for gu in rows_only:
            print(f"=== generator_update {gu}: every image is saved and intact; recomputing its rows from them",
                  flush=True)
            new = _rows_from_pngs(point_dir(gu), dataset, noop, num_edits, gu, preservation_models) if noop else []
            old = _read_jsonl(jsonl)[0]
            write([r for r in old if r.get("generator_updates") != gu] + new)

        if generate:
            old = _read_jsonl(jsonl)[0]
            kept = [r for r in old if r.get("generator_updates") not in generate]
            if len(kept) != len(old):
                print(f"dropped {len(old) - len(kept)} rows of points {generate}, which are generated again", flush=True)
                write(kept)
            t._require_cuda()
            pipe = Flux2KleinPipeline.from_pretrained(args.generator_model, torch_dtype=torch.bfloat16).to("cuda")
            attach_lora(pipe.transformer, settings)
            print(f"LoRA rank {settings.rank} alpha {settings.alpha}", flush=True)
            zero_state = {k: v.detach().clone() for k, v in get_peft_model_state_dict(pipe.transformer).items()}
            rollout_fn = (functools.partial(t.run_multi_edit_rollout, vae_roundtrip=True) if args.vae_roundtrip
                          else t.run_multi_edit_rollout)
            for gu in generate:
                if gu == 0:
                    load_lora_state_dict(pipe.transformer, zero_state, name="zero-init")
                    label = "untrained (zero-init LoRA)"
                else:
                    label = load_generator_lora(pipe.transformer, Path(args.run_dir), gu, settings)
                if not claims.holds(lock):
                    raise SystemExit(f"lost {lock} to job {claims.holder(lock)}: stopping")
                print(f"=== generator_update {gu}: {label}", flush=True)
                # until run_validation has rendered the whole point and appended its rows, the point is a mix of
                # this render and the previous one: never a rows-only candidate
                marker = point_dir(gu) / ".regenerating"
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(f"{claims.me()}\n")
                t.run_validation(pipe, dataset, generator_updates=gu, output_dir=out, num_inference_steps=4,
                                 iteration=gu, preservation_models=preservation_models, rollout_fn=rollout_fn)
                marker.unlink()
    finally:
        claims.release(lock)
    print("eval complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
