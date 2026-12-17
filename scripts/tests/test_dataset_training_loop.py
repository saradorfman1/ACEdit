"""Lightweight, GPU-free diagnostics for `editing_dmd.dataset_training_loop`
(EDITING_DMD_DESIGN.md section 12, stage 9's loop slice -- dataset-backed
entry point).

Reuses the same tiny-but-real `Flux2Transformer2DModel` + `_StubKleinPipeline`
pattern as `scripts/tests/test_training_step.py` / `scripts/tests/test_training_loop.py`
(imported directly, not duplicated), plus real `EditManifestDataset`
manifests written to a temp directory (mirroring
`scripts/tests/test_dataset.py`'s pattern) -- no mocked dataset internals.

Run with: python scripts/tests/test_dataset_training_loop.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import PIL.Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.dataset_training_loop as dataset_training_loop  # noqa: E402
from editing_dmd.dataset import EditManifestDataset  # noqa: E402
from editing_dmd.dataset_training_loop import (  # noqa: E402
    count_data_draws,
    generator_updates_through,
    make_dataset_draw_fn,
    make_schedule_draw_fn,
    run_dataset_training_loop,
)
from editing_dmd.training_step import make_optimizers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_self_forcing_rollout import IMAGE_SIZE, NUM_STEPS  # noqa: E402
from test_training_step import _build_trio  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _write_manifest_with_n_entries(tmp_path: Path, n: int, num_edits: int = 2) -> Path:
    manifest_path = tmp_path / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for i in range(n):
            image_path = tmp_path / f"img{i}.png"
            color = (10 * i % 256, 20 * i % 256, 30 * i % 256)
            PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=color).save(image_path)
            instructions = [f"entry{i}-instruction{j}" for j in range(num_edits)]
            f.write(json.dumps({"image": image_path.name, "instructions": instructions}) + "\n")
    return manifest_path


class _RecordingDataset:
    """Wraps a real `EditManifestDataset`, logging every `(index, Sample)`
    actually drawn -- used to check draw counts and pass-through content
    without touching `EditManifestDataset` itself.
    """

    def __init__(self, inner: EditManifestDataset):
        self._inner = inner
        self.calls: list[tuple[int, object]] = []

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, index: int):
        sample = self._inner[index]
        self.calls.append((index, sample))
        return sample


def _install_training_step_spy():
    original = dataset_training_loop.run_training_step
    calls: list[tuple[tuple, dict]] = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    dataset_training_loop.run_training_step = spy

    def restore() -> None:
        dataset_training_loop.run_training_step = original

    return calls, restore


# --- sampler-level tests -------------------------------------------------


def test_dataset_shuffle_reproducible_and_cycles():
    """(7) Draw order is reproducible from `data_seed` (same seed -> same
    sequence, indefinitely), each dataset-length chunk of draws is a full
    permutation (shuffle, not dataset order), and the dataset cycles
    (reshuffling) once exhausted rather than raising or stopping.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        n = 5
        manifest_path = _write_manifest_with_n_entries(tmp_path, n)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        draw_a = make_dataset_draw_fn(dataset, data_seed=123)
        draw_b = make_dataset_draw_fn(dataset, data_seed=123)
        draw_c = make_dataset_draw_fn(dataset, data_seed=999)

        num_draws = 2 * n + 3  # more than two full passes
        seq_a = [draw_a().image_path.name for _ in range(num_draws)]
        seq_b = [draw_b().image_path.name for _ in range(num_draws)]
        seq_c = [draw_c().image_path.name for _ in range(num_draws)]

    identity_order = [f"img{i}.png" for i in range(n)]

    assert seq_a == seq_b, "same data_seed must produce an identical draw sequence"
    assert seq_a != seq_c, "a different data_seed should produce a different sequence"

    first_epoch, second_epoch, third_partial = seq_a[:n], seq_a[n:2 * n], seq_a[2 * n:]
    assert sorted(first_epoch) == sorted(identity_order), "each epoch must be a permutation of the dataset"
    assert sorted(second_epoch) == sorted(identity_order)
    assert set(third_partial) <= set(identity_order)
    # actually shuffled, not simply dataset order, in at least one epoch
    assert first_epoch != identity_order or second_epoch != identity_order


def test_empty_dataset_raises_clearly_instead_of_cycling_invalidly():
    """An empty dataset must raise a clear `ValueError` up front -- both
    directly from `make_dataset_draw_fn` and from `run_dataset_training_loop`
    (which builds its draw function before the iteration loop) -- rather than
    entering an invalid cycling state (e.g. an infinite reshuffle loop or a
    silent index error on the first draw).
    """
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = Path(tmp) / "manifest.jsonl"
        manifest_path.write_text("")  # zero entries
        dataset = EditManifestDataset(manifest_path, num_edits=2)
        assert len(dataset) == 0

        try:
            make_dataset_draw_fn(dataset, data_seed=0)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "empty" in str(exc) or "non-empty" in str(exc)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        try:
            run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=1, data_seed=0,
            )
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "empty" in str(exc) or "non-empty" in str(exc)


# --- argument validation tests ---------------------------------------------


def test_num_iterations_must_be_nonnegative():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        try:
            run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=-1, data_seed=0,
            )
            raise AssertionError("expected ValueError for num_iterations=-1")
        except ValueError as exc:
            assert "num_iterations" in str(exc)


def test_generator_update_every_must_be_at_least_one():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        for invalid in (0, -1):
            try:
                run_dataset_training_loop(
                    generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                    dataset, num_iterations=1, data_seed=0, generator_update_every=invalid,
                )
                raise AssertionError(f"expected ValueError for generator_update_every={invalid}")
            except ValueError as exc:
                assert "generator_update_every" in str(exc)


def test_fake_score_warmup_steps_must_be_nonnegative():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        try:
            run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=1, data_seed=0, fake_score_warmup_steps=-1,
            )
            raise AssertionError("expected ValueError for fake_score_warmup_steps=-1")
        except ValueError as exc:
            assert "fake_score_warmup_steps" in str(exc)


# --- scheduling tests ------------------------------------------------------


def _run_schedule(
    num_iterations: int,
    *,
    fake_score_warmup_steps: int,
    generator_update_every: int,
    start_iteration: int = 0,
    n_entries: int = 6,
):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, n_entries)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        entries = run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=num_iterations, data_seed=42,
            fake_score_warmup_steps=fake_score_warmup_steps,
            generator_update_every=generator_update_every,
            num_inference_steps=NUM_STEPS, generator=gen, start_iteration=start_iteration,
        )
    return entries


def test_fake_score_updates_every_outer_step():
    """(1) The fake score updates on every outer iteration, warm-up or not."""
    entries = _run_schedule(6, fake_score_warmup_steps=3, generator_update_every=3)
    for e in entries:
        assert e.fake_score_loss is not None
        assert e.fake_score_loss == e.fake_score_loss  # not NaN
        assert abs(e.fake_score_loss) != float("inf")


def test_warmup_steps_never_update_generator():
    """(2) The first `fake_score_warmup_steps` absolute iterations never
    update the generator; `dmd_loss` is `None` on all of them.
    """
    warmup = 5
    entries = _run_schedule(warmup, fake_score_warmup_steps=warmup, generator_update_every=5)
    assert len(entries) == warmup
    for e in entries:
        assert e.generator_updated is False
        assert e.dmd_loss is None


def test_first_generator_update_at_warmup_boundary_and_cadence_afterward():
    """(3)/(4) The first generator update lands exactly at
    `iteration == fake_score_warmup_steps`, and the requested
    `generator_update_every` cadence is maintained afterward.
    """
    warmup, every = 5, 5
    entries = _run_schedule(16, fake_score_warmup_steps=warmup, generator_update_every=every)
    updated_iterations = [e.iteration for e in entries if e.generator_updated]
    assert updated_iterations == [5, 10, 15]
    for e in entries:
        expected = e.iteration >= warmup and (e.iteration - warmup) % every == 0
        assert e.generator_updated == expected, f"iteration {e.iteration}: expected generator_updated={expected}"
        assert (e.dmd_loss is not None) == expected


def test_absolute_step_scheduling_with_nonzero_start_step():
    """(9) The schedule uses the absolute iteration index
    (`start_iteration + i`), not an index restarting at 0 each call --
    verified both entirely past the warm-up and straddling the warm-up
    boundary.
    """
    # entirely past warm-up: iterations 7..12, warmup ends at 5, every=5 -> only 10 updates
    entries = _run_schedule(6, fake_score_warmup_steps=5, generator_update_every=5, start_iteration=7)
    assert [e.iteration for e in entries] == [7, 8, 9, 10, 11, 12]
    for e in entries:
        expected = e.iteration >= 5 and (e.iteration - 5) % 5 == 0
        assert e.generator_updated == expected, f"iteration {e.iteration}: expected generator_updated={expected}"

    # straddling the warm-up boundary: start_iteration=2, iterations 2..6, warmup ends at 5, every=5
    entries2 = _run_schedule(5, fake_score_warmup_steps=5, generator_update_every=5, start_iteration=2)
    assert [e.iteration for e in entries2] == [2, 3, 4, 5, 6]
    assert [e.generator_updated for e in entries2] == [False, False, False, True, False]


def test_counters_track_iterations_and_updates_exactly():
    """(5) `iteration`, `fake_score_updates`, and `generator_updates` are all
    unambiguous, correct running counters: `iteration` is the absolute index
    (including warm-up), `fake_score_updates` increments every iteration
    (since the fake-score update always runs), and `generator_updates`
    increments only on iterations where `generator_updated` is True.
    """
    warmup, every = 2, 3
    entries = _run_schedule(9, fake_score_warmup_steps=warmup, generator_update_every=every)

    assert [e.iteration for e in entries] == list(range(9))
    assert [e.fake_score_updates for e in entries] == list(range(1, 10))

    expected_generator_updates = []
    running = 0
    for e in entries:
        if e.generator_updated:
            running += 1
        expected_generator_updates.append(running)
    assert [e.generator_updates for e in entries] == expected_generator_updates
    assert expected_generator_updates[-1] > 0, "sanity check: at least one generator update should have happened"


def test_absolute_counters_with_nonzero_start_iteration():
    """Counters must reflect the absolute `iteration`, not a per-call tally
    restarting at 1 -- verified with `start_iteration > 0` and no prior call.
    """
    warmup, every, n_entries = 3, 4, 6
    start_iteration = 5
    entries = _run_schedule(
        6, fake_score_warmup_steps=warmup, generator_update_every=every,
        start_iteration=start_iteration, n_entries=n_entries,
    )

    assert entries[0].iteration == start_iteration
    assert entries[0].fake_score_updates == start_iteration + 1
    expected_first_gen = 0 if start_iteration < warmup else (start_iteration - warmup) // every + 1
    assert entries[0].generator_updates == expected_first_gen

    for e in entries:
        assert e.fake_score_updates == e.iteration + 1
        expected_gen = 0 if e.iteration < warmup else (e.iteration - warmup) // every + 1
        assert e.generator_updates == expected_gen, f"iteration {e.iteration}: expected generator_updates={expected_gen}"


def test_counters_are_resume_consistent_across_split_invocations():
    """Splitting one continuous schedule across two `run_dataset_training_loop`
    calls (a resume, via `start_iteration`) must produce the exact same
    per-iteration `iteration`/`fake_score_updates`/`generator_updates`/
    `generator_updated` sequence as running it in one uninterrupted call.
    """
    warmup, every, n_entries, total = 2, 3, 6, 9
    split_at = 4

    def _new_setup():
        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        return generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer, gen

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, n_entries)

        dataset_full = EditManifestDataset(manifest_path, num_edits=2)
        gp, fp, rp, go, fo, gen = _new_setup()
        entries_full = run_dataset_training_loop(
            gp, fp, rp, go, fo, dataset_full, num_iterations=total, data_seed=5,
            fake_score_warmup_steps=warmup, generator_update_every=every,
            num_inference_steps=NUM_STEPS, generator=gen,
        )

        dataset_split = EditManifestDataset(manifest_path, num_edits=2)
        gp2, fp2, rp2, go2, fo2, gen2 = _new_setup()
        first = run_dataset_training_loop(
            gp2, fp2, rp2, go2, fo2, dataset_split, num_iterations=split_at, data_seed=5,
            fake_score_warmup_steps=warmup, generator_update_every=every,
            num_inference_steps=NUM_STEPS, generator=gen2, start_iteration=0,
        )
        second = run_dataset_training_loop(
            gp2, fp2, rp2, go2, fo2, dataset_split, num_iterations=total - split_at, data_seed=5,
            fake_score_warmup_steps=warmup, generator_update_every=every,
            num_inference_steps=NUM_STEPS, generator=gen2, start_iteration=split_at,
        )
        entries_split = first + second

    def _counters(entries):
        return [(e.iteration, e.fake_score_updates, e.generator_updates, e.generator_updated) for e in entries]

    assert _counters(entries_full) == _counters(entries_split)

    for e in entries_full:
        expected_fake = e.iteration + 1
        expected_gen = 0 if e.iteration < warmup else (e.iteration - warmup) // every + 1
        assert e.fake_score_updates == expected_fake
        assert e.generator_updates == expected_gen


def test_grad_norm_thresholds_forwarded_exactly():
    """`generator_max_grad_norm`/`fake_score_max_grad_norm` reach every
    `run_training_step` call unchanged -- the loop does no clipping or
    validation of its own.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)

        calls, restore = _install_training_step_spy()
        try:
            run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=3, data_seed=1, generator_update_every=1,
                num_inference_steps=NUM_STEPS, generator=gen,
                generator_max_grad_norm=0.25, fake_score_max_grad_norm=0.5,
            )
        finally:
            restore()

    assert len(calls) == 3
    for _, kwargs in calls:
        assert kwargs["generator_max_grad_norm"] == 0.25
        assert kwargs["fake_score_max_grad_norm"] == 0.5


def test_unset_grad_norm_thresholds_forward_none():
    """Omitting the new arguments forwards `None` to every `run_training_step`
    call, preserving the original unclipped behavior.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)

        calls, restore = _install_training_step_spy()
        try:
            run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=2, data_seed=1, generator_update_every=1,
                num_inference_steps=NUM_STEPS, generator=gen,
            )
        finally:
            restore()

    assert len(calls) == 2
    for _, kwargs in calls:
        assert kwargs["generator_max_grad_norm"] is None
        assert kwargs["fake_score_max_grad_norm"] is None


def test_invalid_grad_norm_threshold_raises_before_optimizer_update():
    """An invalid threshold passed through the loop reaches `run_training_step`
    and raises `ValueError` before either optimizer steps.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        try:
            run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=3, data_seed=1, generator_update_every=1,
                num_inference_steps=NUM_STEPS, generator=gen,
                fake_score_max_grad_norm=-1.0,
            )
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "fake_score_max_grad_norm" in str(exc)
        assert len(generator_optimizer.state) == 0
        assert len(fake_score_optimizer.state) == 0


def test_small_clip_threshold_logged_norm_is_preclip():
    """With a tiny `fake_score_max_grad_norm`, the logged `fake_score_grad_norm`
    is still the pre-clip norm (well above the threshold).
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 3)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        threshold = 1e-6
        entries = run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=2, data_seed=1, generator_update_every=1,
            num_inference_steps=NUM_STEPS, generator=gen,
            generator_max_grad_norm=threshold, fake_score_max_grad_norm=threshold,
        )
    for e in entries:
        assert e.generator_grad_norm > threshold
        assert e.fake_score_grad_norm > threshold


def test_grad_norms_present_and_correct_in_log_entries():
    """Each `DatasetStepLogEntry` carries the model's reported gradient
    norms verbatim: `generator_grad_norm` finite and `None` in lockstep with
    `generator_updated`, `fake_score_grad_norm` always a finite float --
    round-tripping unchanged through the JSONL log.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 4)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)

        log_path = tmp_path / "log.jsonl"
        entries = run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=4, data_seed=3,
            fake_score_warmup_steps=0, generator_update_every=2,
            num_inference_steps=NUM_STEPS, generator=gen, log_path=log_path,
        )
        with log_path.open() as f:
            logged = [json.loads(line) for line in f]

    for entry, logged_entry in zip(entries, logged, strict=True):
        assert (entry.generator_grad_norm is not None) == entry.generator_updated
        if entry.generator_updated:
            assert isinstance(entry.generator_grad_norm, float)
            assert entry.generator_grad_norm == entry.generator_grad_norm  # not NaN
        assert isinstance(entry.fake_score_grad_norm, float)
        assert entry.fake_score_grad_norm == entry.fake_score_grad_norm  # not NaN
        assert logged_entry["generator_grad_norm"] == entry.generator_grad_norm
        assert logged_entry["fake_score_grad_norm"] == entry.fake_score_grad_norm


def test_on_iteration_end_called_once_per_iteration_in_order():
    """The optional `on_iteration_end` callback is invoked exactly once per
    completed iteration, in order, with that iteration's own
    `DatasetStepLogEntry` (already logged/checkpointed by that point).
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 4)
        dataset = EditManifestDataset(manifest_path, num_edits=2)

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)

        calls: list = []
        entries = run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=4, data_seed=1, generator_update_every=2,
            num_inference_steps=NUM_STEPS, generator=gen,
            on_iteration_end=calls.append,
        )

    assert len(calls) == 4
    assert calls == entries  # same objects, same order


# --- separate-draw tests ---------------------------------------------------


def test_generator_and_fake_score_updates_receive_separate_draws():
    """(5)/(6) The generator and fake-score updates never reuse one shared
    dataset draw: on an iteration where a generator update is scheduled, two
    independent draws happen (distinct `Sample` objects passed into
    `run_training_step`); on a fake-only iteration, exactly one draw happens
    -- no generator draw is consumed.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        n = 3
        manifest_path = _write_manifest_with_n_entries(tmp_path, n)
        dataset = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=2))

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)

        step_calls, restore = _install_training_step_spy()
        try:
            entries = run_dataset_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                dataset, num_iterations=4, data_seed=7,
                fake_score_warmup_steps=0, generator_update_every=2,
                num_inference_steps=NUM_STEPS, generator=gen,
            )
        finally:
            restore()

    assert [e.generator_updated for e in entries] == [True, False, True, False]
    # 2 generator-update iterations x 2 draws + 2 fake-only iterations x 1 draw
    assert len(dataset.calls) == 6

    assert len(step_calls) == len(entries)
    for (args, kwargs), entry in zip(step_calls, entries, strict=True):
        if entry.generator_updated:
            assert kwargs["generator_image"] is not None
            assert kwargs["generator_instructions"] is not None
            assert kwargs["generator_image"] is not args[5], "generator draw reused the fake-score draw's image"
            assert kwargs["generator_instructions"] is not args[6]
        else:
            assert kwargs.get("generator_image") is None
            assert kwargs.get("generator_instructions") is None


def test_instructions_and_images_pass_through_unchanged():
    """(8) Every drawn `Sample`'s instructions and image reach
    `run_training_step` exactly as `EditManifestDataset` returned them -- no
    truncation, reordering, resampling, or modification.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        n, num_edits = 3, 2
        manifest_path = _write_manifest_with_n_entries(tmp_path, n, num_edits=num_edits)
        dataset = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=num_edits))

        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)

        run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=5, data_seed=11,
            fake_score_warmup_steps=1, generator_update_every=2,
            num_inference_steps=NUM_STEPS, generator=gen,
        )

    assert dataset.calls, "expected at least one draw"
    for index, sample in dataset.calls:
        expected_instructions = [f"entry{index}-instruction{j}" for j in range(num_edits)]
        assert sample.instructions == expected_instructions
        assert sample.image.size == (IMAGE_SIZE, IMAGE_SIZE)
        assert sample.image.mode == "RGB"


def test_real_guidance_scale_forwarded_to_every_training_step():
    """`real_guidance_scale` reaches every `run_training_step` call
    unchanged, and defaults to `1.0` (unguided) when omitted.
    """
    for passed_scale, expected in ((None, 1.0), (4.0, 4.0)):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = _write_manifest_with_n_entries(Path(tmp), 3)
            dataset = EditManifestDataset(manifest_path, num_edits=2)
            generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
            generator_optimizer, fake_score_optimizer = make_optimizers(
                generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
            )
            calls, restore = _install_training_step_spy()
            try:
                extra = {} if passed_scale is None else {"real_guidance_scale": passed_scale}
                run_dataset_training_loop(
                    generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                    dataset, num_iterations=3, data_seed=0, fake_score_warmup_steps=1, generator_update_every=1,
                    num_inference_steps=NUM_STEPS, generator=torch.Generator(device="cpu").manual_seed(0),
                    **extra,
                )
            finally:
                restore()

        assert len(calls) == 3
        for _, kwargs in calls:
            assert kwargs["real_guidance_scale"] == expected


# --- resume (draw-order continuation) tests --------------------------------


def _recorded_indices(num_iterations, *, warmup, every, start_iteration=0, n_entries=5):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, n_entries)
        dataset = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=2))
        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=num_iterations, data_seed=11,
            fake_score_warmup_steps=warmup, generator_update_every=every,
            num_inference_steps=NUM_STEPS, generator=gen, start_iteration=start_iteration,
        )
    return [index for index, _ in dataset.calls]


def test_skip_draws_continues_the_same_sequence():
    """`skip_draws=k` yields exactly the uninterrupted sequence minus its
    first k draws, across several reshuffled epochs."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_n_entries(tmp_path, 4)
        full = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=2))
        draw = make_dataset_draw_fn(full, data_seed=3)
        for _ in range(13):
            draw()
        reference = [index for index, _ in full.calls]
        for k in (0, 1, 4, 9):
            skipped = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=2))
            draw_k = make_dataset_draw_fn(skipped, data_seed=3, skip_draws=k)
            for _ in range(13 - k):
                draw_k()
            assert [index for index, _ in skipped.calls] == reference[k:], k
        try:
            make_dataset_draw_fn(full, data_seed=3, skip_draws=-1)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "skip_draws" in str(exc)


def test_count_data_draws_matches_actual_draws():
    """`count_data_draws` equals the number of draws the loop really makes,
    including runs that end inside or exactly at the warm-up."""
    for num_iterations, warmup, every in ((0, 2, 2), (2, 2, 2), (3, 2, 2), (7, 1, 2), (6, 0, 3), (5, 5, 5), (6, 5, 5)):
        actual = len(_recorded_indices(num_iterations, warmup=warmup, every=every))
        expected = count_data_draws(num_iterations, fake_score_warmup_steps=warmup, generator_update_every=every)
        assert actual == expected, (num_iterations, warmup, every, actual, expected)


def test_split_run_matches_uninterrupted_draw_order():
    """A run split at `start_iteration=k` draws the same indices, in the same
    order, as one uninterrupted run: the loop itself skips the
    `count_data_draws(k)` draws iterations `0 .. k-1` made -- the resume
    path's data-order guarantee, with nothing for the caller to pass."""
    total, warmup, every = 9, 1, 2
    uninterrupted = _recorded_indices(total, warmup=warmup, every=every)
    for k in (1, 4, 6):
        head = _recorded_indices(k, warmup=warmup, every=every)
        tail = _recorded_indices(total - k, warmup=warmup, every=every, start_iteration=k)
        assert head + tail == uninterrupted, k


def test_generator_updates_through_matches_schedule():
    """`generator_updates_through(i)` counts the update iterations in
    `0 .. i` under the module-docstring schedule, and is 0 before any
    iteration has run."""
    for warmup, every in ((0, 1), (1, 2), (5, 5), (2, 3)):
        assert generator_updates_through(-1, fake_score_warmup_steps=warmup, generator_update_every=every) == 0
        for i in range(12):
            expected = sum(
                1 for j in range(i + 1) if j >= warmup and (j - warmup) % every == 0
            )
            got = generator_updates_through(i, fake_score_warmup_steps=warmup, generator_update_every=every)
            assert got == expected, (warmup, every, i, got, expected)


def test_schedule_draw_fn_skips_the_draws_earlier_iterations_made():
    """`make_schedule_draw_fn` (every trainer's draw function) starts where
    `count_data_draws(start_iteration)` draws of the plain sequence end."""
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest_with_n_entries(Path(tmp), 4)
        for start, warmup, every in ((0, 1, 2), (3, 1, 2), (7, 2, 3)):
            full = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=2))
            draw = make_dataset_draw_fn(full, data_seed=3)
            skip = count_data_draws(start, fake_score_warmup_steps=warmup, generator_update_every=every)
            for _ in range(skip + 5):
                draw()
            resumed = _RecordingDataset(EditManifestDataset(manifest_path, num_edits=2))
            draw_resumed = make_schedule_draw_fn(
                resumed, 3, start_iteration=start, fake_score_warmup_steps=warmup, generator_update_every=every,
            )
            for _ in range(5):
                draw_resumed()
            assert [i for i, _ in resumed.calls] == [i for i, _ in full.calls][skip:], (start, warmup, every)


def test_save_every_checkpoint_stores_run_state():
    """`checkpoint_run_state` is called at each `save_every` checkpoint and
    its dict lands in the file as `run_state`."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dataset = EditManifestDataset(_write_manifest_with_n_entries(tmp_path, 3), num_edits=2)
        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        calls = []

        def run_state():
            calls.append(len(calls))
            return {"call": len(calls)}

        run_dataset_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            dataset, num_iterations=4, data_seed=0, num_inference_steps=NUM_STEPS,
            generator=torch.Generator(device="cpu").manual_seed(0),
            save_every=2, checkpoint_dir=tmp_path / "ckpt", checkpoint_run_state=run_state,
        )
        assert len(calls) == 2
        assert torch.load(tmp_path / "ckpt" / "step_1.pt", weights_only=False)["run_state"] == {"call": 1}
        assert torch.load(tmp_path / "ckpt" / "step_3.pt", weights_only=False)["run_state"] == {"call": 2}


def main() -> None:
    tests = [
        test_dataset_shuffle_reproducible_and_cycles,
        test_empty_dataset_raises_clearly_instead_of_cycling_invalidly,
        test_num_iterations_must_be_nonnegative,
        test_generator_update_every_must_be_at_least_one,
        test_fake_score_warmup_steps_must_be_nonnegative,
        test_fake_score_updates_every_outer_step,
        test_warmup_steps_never_update_generator,
        test_first_generator_update_at_warmup_boundary_and_cadence_afterward,
        test_absolute_step_scheduling_with_nonzero_start_step,
        test_counters_track_iterations_and_updates_exactly,
        test_absolute_counters_with_nonzero_start_iteration,
        test_counters_are_resume_consistent_across_split_invocations,
        test_generator_and_fake_score_updates_receive_separate_draws,
        test_instructions_and_images_pass_through_unchanged,
        test_grad_norms_present_and_correct_in_log_entries,
        test_grad_norm_thresholds_forwarded_exactly,
        test_unset_grad_norm_thresholds_forward_none,
        test_invalid_grad_norm_threshold_raises_before_optimizer_update,
        test_small_clip_threshold_logged_norm_is_preclip,
        test_on_iteration_end_called_once_per_iteration_in_order,
        test_real_guidance_scale_forwarded_to_every_training_step,
        test_skip_draws_continues_the_same_sequence,
        test_count_data_draws_matches_actual_draws,
        test_split_run_matches_uninterrupted_draw_order,
        test_generator_updates_through_matches_schedule,
        test_schedule_draw_fn_skips_the_draws_earlier_iterations_made,
        test_save_every_checkpoint_stores_run_state,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
