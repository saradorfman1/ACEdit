"""GPU-free tests for `scripts/eval_checkpoints.py`: which LoRA settings it attaches, when a point counts
as done, and how a killed job's points are resumed. The manifest, dataset and preservation models are stubs
and `train_editing_dmd._require_cuda` is replaced by a sentinel, so no model is ever loaded.

Run with: python scripts/tests/test_eval_checkpoints.py
"""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import PIL.Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eval_checkpoints as ec  # noqa: E402
from editing_dmd import claims  # noqa: E402

ROWS = 2 * 3  # two no-op chains x (edit 0 + 2 edits)


class _Reached(Exception):
    """eval_checkpoints went on to load the generator."""


@contextmanager
def _patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class _Dataset:  # two no-op chains of two edits
    def __len__(self):
        return 2

    def __getitem__(self, i):
        return SimpleNamespace(type="no-op", instructions=["keep", "keep"], image=PIL.Image.new("RGB", (8, 8)))


class _Models:
    def on_device(self, device):
        return contextlib.nullcontext()


def _run_dir(root: Path, config: dict | None = None, run_state: dict | None = None, updates=(100, 200)) -> Path:
    (root / "checkpoints").mkdir(parents=True)
    if config is not None:
        (root / "config.json").write_text(json.dumps(config))
    for gu in updates:
        ckpt = {"step": gu, **({"run_state": {"settings": run_state}} if run_state is not None else {})}
        torch.save(ckpt, root / "checkpoints" / f"generator_update_{gu:04d}.pt")
    return root


def _std_run(root: Path, **lora) -> Path:
    return _run_dir(root, config={"lora_rank": 16, "lora_alpha": 16, "lora_dropout": 0.0, **lora})


def _write_pngs(out: Path, gu: int, handoff: str | None = "latent") -> None:
    """A point's images, as this script saves them; `handoff` = the out-dir's record (None: an out-dir from before it)."""
    rec = out / "validation" / "handoff"
    if handoff is not None and not rec.exists():
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(handoff + "\n")
    for ex in (1, 2):
        d = out / "validation" / f"generator_update_{gu:04d}" / f"example_{ex:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for k in (1, 2):
            PIL.Image.new("RGB", (64, 64), (k, 40 * k, 7)).save(d / f"edit_{k:02d}.png")


def _write_rows(out: Path, gu: int, keys) -> None:
    (out / "validation").mkdir(parents=True, exist_ok=True)
    with (out / "validation" / "preservation_metrics.jsonl").open("a") as f:
        for ex, e in keys:
            f.write(json.dumps({"generator_updates": gu, "example_index": ex, "edit_index": e}) + "\n")


ALL = [(ex, e) for ex in (0, 1) for e in range(3)]


def _rows(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "validation" / "preservation_metrics.jsonl").read_text().splitlines()]


def _main(out: Path, run: Path, updates: list[int], entry_type: str = "no-op", extra: tuple = ()):
    """eval_checkpoints.main up to the model load: its exit code, or "loads" if it went on to load the generator."""
    def reached():
        raise _Reached
    entries = [SimpleNamespace(type=entry_type)] * 2
    metrics = {"clip_similarity": 1.0, "lpips": 0.0, "ssim": 1.0}
    with _patched(ec, "load_manifest", lambda *a, **k: entries), \
            _patched(ec.t, "build_validation_dataset", lambda *a: _Dataset()), _patched(ec.t, "_require_cuda", reached), \
            _patched(ec.t, "load_preservation_models", _Models), \
            _patched(ec, "compute_preservation_metrics", lambda m, a, b: dict(metrics)):
        try:
            return ec.main(["--generator-model", "x", "--run-dir", str(run), "--validation-manifest", "m",
                            "--out-dir", str(out), "--validation-num-edits", "2", "--updates", *map(str, updates),
                            *extra])
        except _Reached:
            return "loads"


def test_lora_settings_come_from_the_run():
    with tempfile.TemporaryDirectory() as d:
        run = _std_run(Path(d) / "run", lora_alpha=32)
        s = ec.resolve_lora_settings([ec.checkpoint_path(run, 100)])
        assert (s.rank, s.alpha) == (16, 32)
        assert ec.resolve_lora_settings([ec.checkpoint_path(run, 100)], alpha=32).alpha == 32
        try:
            ec.resolve_lora_settings([ec.checkpoint_path(run, 100)], alpha=16)
            raise AssertionError("an explicit alpha that contradicts the run must be refused")
        except SystemExit as e:
            assert "lora_alpha=32" in str(e)


def test_run_state_first_like_the_trainer_and_dropout_optional():
    with tempfile.TemporaryDirectory() as d:
        both = _run_dir(Path(d) / "both", config={"lora_rank": 16, "lora_alpha": 16},
                        run_state={"lora_rank": 8, "lora_alpha": 4})
        path = ec.checkpoint_path(both, 100)
        assert ec.recorded_lora_settings(path)[0]["lora_alpha"] == 4, "run_state wins, as in --resume-from"
        assert ec.recorded_lora_settings(path, torch.load(path, weights_only=False))[0]["lora_alpha"] == 4, \
            "the same answer before the load (mmap) and at the load"
        archived = _run_dir(Path(d) / "archived", run_state={"lora_rank": 8, "lora_alpha": 4})
        assert ec.resolve_lora_settings([ec.checkpoint_path(archived, 100)]).rank == 8
        partial = _run_dir(Path(d) / "partial", config={"lora_rank": 16, "lora_alpha": 32}, run_state={"seed": 0})
        assert ec.recorded_lora_settings(ec.checkpoint_path(partial, 100))[0]["lora_alpha"] == 32, \
            "a run_state without LoRA keys falls back to config.json (no lora_dropout needed)"


def test_missing_settings_need_flags():
    with tempfile.TemporaryDirectory() as d:
        run = _run_dir(Path(d) / "run")
        try:
            ec.resolve_lora_settings([ec.checkpoint_path(run, 100)])
            raise AssertionError("a run with no recorded settings needs --lora-rank/--lora-alpha")
        except SystemExit as e:
            assert "--lora-rank" in str(e)
        assert ec.resolve_lora_settings([ec.checkpoint_path(run, 100)], rank=8, alpha=4).alpha == 4
        assert ec.resolve_lora_settings([]).rank == 16, "untrained only: the training defaults"
        try:
            ec.resolve_lora_settings([ec.checkpoint_path(run, 300)], rank=8, alpha=4)
            raise AssertionError("every caller loads these checkpoints next: a missing one must stop it first")
        except SystemExit as e:
            assert "generator_update_0300.pt" in str(e)


def test_runs_with_different_lora_settings_are_refused():
    with tempfile.TemporaryDirectory() as d:
        a, b = _std_run(Path(d) / "a"), _std_run(Path(d) / "b", lora_rank=32)
        try:
            ec.resolve_lora_settings([ec.checkpoint_path(a, 100), ec.checkpoint_path(b, 100)])
            raise AssertionError("one attached adapter cannot serve both runs")
        except SystemExit as e:
            assert "separate calls" in str(e)


def test_complete_point_is_skipped():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)
        assert _main(out, run, [100]) == 0
        assert not (out / "validation" / ".eval_lock").exists(), "nothing to do: the lock is never taken"


def test_rows_are_recomputed_from_readable_pngs_never_rendered_again():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_pngs(out, 200)
        _write_rows(out, 100, [k for k in ALL if k[0] == 0] * 2)  # right count, wrong rows: chain 0 twice, chain 1 none
        png = out / "validation" / "generator_update_0200" / "example_01" / "edit_02.png"
        before = png.stat().st_mtime_ns
        assert _main(out, run, [100, 200]) == 0, "every image saved and readable: rows only, no generation"
        got = sorted((r["generator_updates"], r["example_index"], r["edit_index"]) for r in _rows(out))
        assert got == sorted([(100, *k) for k in ALL] + [(200, *k) for k in ALL])
        assert png.stat().st_mtime_ns == before, "the saved images are the run's record: never rewritten"
        assert not (out / "validation" / ".eval_lock").exists()


def test_torn_last_line_is_dropped_but_a_corrupt_middle_line_stops_the_job():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)
        jsonl = out / "validation" / "preservation_metrics.jsonl"
        with jsonl.open("a") as f:
            f.write('{"generator_updates": 200, "example_ind')  # killed mid-append
        assert _main(out, run, [100]) == 0
        assert len(_rows(out)) == ROWS, "the torn line is gone even though every point was done"
        jsonl.write_text('{"broken\n' + jsonl.read_text())
        try:
            _main(out, run, [100])
            raise AssertionError("an unreadable line in the middle must stop the job")
        except SystemExit as e:
            assert "line 1" in str(e)


def test_a_last_row_without_its_newline_is_repaired():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)
        jsonl = out / "validation" / "preservation_metrics.jsonl"
        jsonl.write_text(jsonl.read_text().rstrip("\n"))  # killed right after the row's closing brace
        assert _main(out, run, [100]) == 0
        assert jsonl.read_text().endswith("\n") and len(_rows(out)) == ROWS


def test_finished_job_never_fails_on_a_busy_lock():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)
        with (out / "validation" / "preservation_metrics.jsonl").open("a") as f:
            f.write('{"generator_updates": 300, "exa')  # another job is mid-append
        assert claims.claim(out / "validation" / ".eval_lock", "4242")
        with _patched(claims, "alive", lambda job: job == "4242"):
            assert _main(out, run, [100]) == 0, "its point is done: exit 0, leave the repair to the holder"


def test_a_claim_that_cannot_be_written_is_an_error_not_busy():
    def full(d, who):
        raise OSError(122, "Disk quota exceeded")
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        with _patched(claims, "_write_job", full):
            try:
                _main(out, run, [100])
                raise AssertionError("a full quota must not look like another job holding the out-dir")
            except SystemExit as e:
                assert "could not take" in str(e)


def test_old_rows_with_a_manifest_without_noop_chains():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)  # from an earlier manifest that had no-op chains
        assert _main(out, run, [100], entry_type="cumulative") == 0
        assert _rows(out) == [], "no no-op chain: the point has no rows"


def test_a_regeneration_cut_short_is_never_trusted_as_rows_only():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)  # every image readable, but half of them from the render that was cut short
        (out / "validation" / "generator_update_0100" / ".regenerating").write_text("4242\n")
        assert _main(out, run, [100]) == "loads"


def test_torn_final_png_makes_the_point_generate_again():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_pngs(out, 200)
        _write_rows(out, 100, ALL)
        last = out / "validation" / "generator_update_0200" / "example_02" / "edit_02.png"
        last.write_bytes(last.read_bytes()[:40])  # killed while saving it
        assert _main(out, run, [100, 200]) == "loads"


def test_point_with_missing_pngs_is_generated_after_its_rows_are_dropped():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)
        (out / "validation" / "generator_update_0200" / "example_01").mkdir(parents=True)
        _write_rows(out, 200, ALL[:4])
        assert _main(out, run, [100, 200]) == "loads"
        assert [r["generator_updates"] for r in _rows(out)] == [100] * ROWS
        assert not (out / "validation" / ".eval_lock").exists(), "released when the job stops"


def test_missing_checkpoint_stops_before_any_load():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run", updates=(100,))
        try:
            _main(out, run, [100, 300])
            raise AssertionError("a missing checkpoint must stop the job before the model loads")
        except SystemExit as e:
            assert "generator_update_0300.pt" in str(e)


def test_a_live_job_on_the_same_out_dir_makes_this_one_exit_busy():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100)
        lock = out / "validation" / ".eval_lock"
        assert claims.claim(lock, "4242")
        with _patched(claims, "alive", lambda job: job == "4242"):
            assert _main(out, run, [100]) == ec.BUSY_EXIT, "non-zero, so afterok jobs do not start"
        assert claims.holder(lock) == "4242"
        with _patched(claims, "alive", lambda job: False):  # the holder died: take over and finish
            assert _main(out, run, [100]) == 0
        assert len(_rows(out)) == ROWS


def test_the_hand_off_mode_is_recorded_and_the_other_mode_refused():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        assert _main(out, run, [100]) == "loads"
        assert (out / "validation" / "handoff").read_text() == "latent\n"
        try:
            _main(out, run, [200], extra=("--vae-roundtrip",))
            raise AssertionError("image hand-off into a latent hand-off out-dir must be refused")
        except SystemExit as e:
            assert "latent hand-off" in str(e)
        _write_pngs(out, 100)
        _write_rows(out, 100, ALL)
        try:  # nothing left to do is no excuse: the finished point was made the other way
            _main(out, run, [100], extra=("--vae-roundtrip",))
            raise AssertionError("a complete point of the other mode must not count as done")
        except SystemExit as e:
            assert "latent hand-off" in str(e)
        assert _main(out, run, [100]) == 0


def test_results_without_a_record_are_refused_until_it_is_written():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        _write_pngs(out, 100, handoff=None)  # an out-dir from before the record
        _write_rows(out, 100, ALL)
        for extra in ((), ("--vae-roundtrip",)):  # either mode, though nothing is left to do
            try:
                _main(out, run, [100], extra=extra)
                raise AssertionError("an out-dir whose mode is unknown must not be used")
            except SystemExit as e:
                assert "no hand-off record" in str(e)
        assert not (out / "validation" / "handoff").exists(), "never guessed"
        (out / "validation" / "handoff").write_text("image\n")  # what a person checked and wrote
        assert _main(out, run, [100], extra=("--vae-roundtrip",)) == 0


def test_an_empty_or_unknown_record_is_an_error():
    for text in ("", "pixels\n"):
        with tempfile.TemporaryDirectory() as d:
            out, run = Path(d) / "out", _std_run(Path(d) / "run")
            (out / "validation").mkdir(parents=True)
            (out / "validation" / "handoff").write_text(text)  # e.g. a write cut short by a full quota
            try:
                _main(out, run, [100])
                raise AssertionError(f"record {text!r} must stop the job")
            except SystemExit as e:
                assert "not latent or image" in str(e)


def test_the_record_is_checked_again_once_the_out_dir_is_held():
    with tempfile.TemporaryDirectory() as d:
        out, run = Path(d) / "out", _std_run(Path(d) / "run")
        claim = claims.claim

        def other_job_first(lock, *a, **k):  # an image-mode job recorded the out-dir between our check and our claim
            (out / "validation" / "handoff").write_text("image\n")
            return claim(lock, *a, **k)
        with _patched(claims, "claim", other_job_first):
            try:
                _main(out, run, [100])
                raise AssertionError("the record written meanwhile must be honoured")
            except SystemExit as e:
                assert "image hand-off" in str(e)
        assert not (out / "validation" / ".eval_lock").exists(), "the lock is released on the way out"


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    ok = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS: {fn.__name__}")
            ok += 1
        except (Exception, SystemExit) as exc:  # noqa: BLE001 -- eval_checkpoints stops with SystemExit
            print(f"FAIL: {fn.__name__}: {exc!r}")
    print(f"\n{ok}/{len(tests)} passed")
    sys.exit(0 if ok == len(tests) else 1)


if __name__ == "__main__":
    main()
