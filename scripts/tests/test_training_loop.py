"""Lightweight, GPU-free diagnostics for `editing_dmd.training_loop`
(EDITING_DMD_DESIGN.md section 12, stage 9's loop slice).

Reuses the same tiny-but-real `Flux2Transformer2DModel` + `_StubKleinPipeline`
pattern as `scripts/tests/test_training_step.py` (imported directly, not
duplicated) since a full rollout must actually run each iteration.

Run with: python scripts/tests/test_training_loop.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.training_loop as training_loop  # noqa: E402
from editing_dmd.checkpointing import load_checkpoint  # noqa: E402
from editing_dmd.training_loop import run_training_loop  # noqa: E402
from editing_dmd.training_step import make_optimizers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_self_forcing_rollout import NUM_STEPS, _tiny_image  # noqa: E402
from test_training_step import _build_trio  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _install_training_step_spy():
    original = training_loop.run_training_step
    calls: list[tuple[tuple, dict]] = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    training_loop.run_training_step = spy

    def restore() -> None:
        training_loop.run_training_step = original

    return calls, restore


# --- tests -------------------------------------------------------------


def test_exact_number_of_iterations():
    """The loop runs exactly `num_steps` iterations, no more, no fewer."""
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    entries = run_training_loop(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], num_steps=5, generator_update_every=2,
        num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert len(entries) == 5
    assert [e.step for e in entries] == [0, 1, 2, 3, 4]


def test_generator_update_ratio_respected():
    """`generator_updated` is True exactly on steps where
    `step % generator_update_every == 0`, and `dmd_loss` is present/absent
    accordingly.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    generator_update_every = 3
    entries = run_training_loop(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], num_steps=7, generator_update_every=generator_update_every,
        num_inference_steps=NUM_STEPS, generator=gen,
    )
    for e in entries:
        expected = (e.step % generator_update_every == 0)
        assert e.generator_updated == expected, f"step {e.step}: expected generator_updated={expected}"
        if expected:
            assert e.dmd_loss is not None
        else:
            assert e.dmd_loss is None


def test_fake_score_updates_every_step():
    """`fake_score_loss` is present (and finite) on EVERY step, regardless
    of the generator schedule.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    entries = run_training_loop(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], num_steps=4, generator_update_every=2,
        num_inference_steps=NUM_STEPS, generator=gen,
    )
    for e in entries:
        assert e.fake_score_loss is not None
        assert e.fake_score_loss == e.fake_score_loss  # not NaN
        assert abs(e.fake_score_loss) != float("inf")


def test_logged_steps_and_losses_are_correct():
    """Logged entries have sequential correct step indices, correct
    generator/fake-score learning rates, and (via the JSONL file) round-trip
    to the same values.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=7e-4, fake_score_lr=3e-4,
    )
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "log.jsonl"
        gen = torch.Generator(device="cpu").manual_seed(0)
        entries = run_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], num_steps=3, generator_update_every=1,
            num_inference_steps=NUM_STEPS, generator=gen, log_path=log_path,
        )
        assert log_path.exists()
        with log_path.open() as f:
            logged = [json.loads(line) for line in f]

    assert len(logged) == 3
    for i, (entry, logged_entry) in enumerate(zip(entries, logged, strict=True)):
        assert logged_entry["step"] == i == entry.step
        assert logged_entry["generator_lr"] == entry.generator_lr == 7e-4
        assert logged_entry["fake_score_lr"] == entry.fake_score_lr == 3e-4
        assert logged_entry["fake_score_loss"] == entry.fake_score_loss
        assert logged_entry["dmd_loss"] == entry.dmd_loss


def test_checkpoints_saved_at_expected_steps_with_expected_contents():
    """Checkpoints appear exactly at `save_every` boundaries and contain
    only the expected keys -- no base weights.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_dir = Path(tmp) / "checkpoints"
        gen = torch.Generator(device="cpu").manual_seed(0)
        run_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], num_steps=4, generator_update_every=2,
            num_inference_steps=NUM_STEPS, generator=gen,
            save_every=2, checkpoint_dir=checkpoint_dir,
        )
        saved = sorted(p.name for p in checkpoint_dir.glob("*.pt"))
        assert saved == ["step_1.pt", "step_3.pt"], saved

        raw = torch.load(checkpoint_dir / "step_1.pt", weights_only=False)
        assert set(raw.keys()) == {
            "step", "generator_lora_state_dict", "fake_score_lora_state_dict",
            "generator_optimizer_state_dict", "fake_score_optimizer_state_dict",
        }
        assert raw["step"] == 1
        assert all("lora" in k.lower() for k in raw["generator_lora_state_dict"])
        assert all("lora" in k.lower() for k in raw["fake_score_lora_state_dict"])

        # and load_checkpoint recovers the step correctly, integrated end-to-end
        loaded = load_checkpoint(
            checkpoint_dir / "step_3.pt", generator_pipe, fake_score_pipe,
            generator_optimizer, fake_score_optimizer,
        )
        assert loaded.step == 3


def test_grad_norms_present_and_correct_in_log_entries():
    """Each entry carries the model's reported gradient norms verbatim:
    `generator_grad_norm` finite and `None` in lockstep with
    `generator_updated`, `fake_score_grad_norm` always a finite float --
    and both round-trip unchanged through the JSONL log.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "log.jsonl"
        gen = torch.Generator(device="cpu").manual_seed(0)
        entries = run_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], num_steps=4, generator_update_every=2,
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


def test_grad_norm_thresholds_forwarded_exactly():
    """`generator_max_grad_norm`/`fake_score_max_grad_norm` reach every
    `run_training_step` call unchanged -- the loop does no clipping or
    validation of its own.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    calls, restore = _install_training_step_spy()
    try:
        run_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], num_steps=3, generator_update_every=1,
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
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    calls, restore = _install_training_step_spy()
    try:
        run_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], num_steps=2, generator_update_every=1,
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
    and raises `ValueError` before either optimizer steps -- the loop adds no
    validation of its own, so the error and its message come straight from
    `run_training_step`.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    try:
        run_training_loop(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], num_steps=3, generator_update_every=1,
            num_inference_steps=NUM_STEPS, generator=gen,
            generator_max_grad_norm=0.0,
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "generator_max_grad_norm" in str(exc)
    assert len(generator_optimizer.state) == 0
    assert len(fake_score_optimizer.state) == 0


def test_small_clip_threshold_logged_norm_is_preclip():
    """With a tiny `generator_max_grad_norm`, the logged `generator_grad_norm`
    is still the pre-clip norm (well above the threshold) -- clipping affects
    the applied update, not the reported diagnostic.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    threshold = 1e-6
    entries = run_training_loop(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], num_steps=2, generator_update_every=1,
        num_inference_steps=NUM_STEPS, generator=gen,
        generator_max_grad_norm=threshold, fake_score_max_grad_norm=threshold,
    )
    for e in entries:
        assert e.generator_grad_norm > threshold
        assert e.fake_score_grad_norm > threshold


def main() -> None:
    tests = [
        test_exact_number_of_iterations,
        test_generator_update_ratio_respected,
        test_fake_score_updates_every_step,
        test_logged_steps_and_losses_are_correct,
        test_grad_norms_present_and_correct_in_log_entries,
        test_grad_norm_thresholds_forwarded_exactly,
        test_unset_grad_norm_thresholds_forward_none,
        test_invalid_grad_norm_threshold_raises_before_optimizer_update,
        test_small_clip_threshold_logged_norm_is_preclip,
        test_checkpoints_saved_at_expected_steps_with_expected_contents,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
