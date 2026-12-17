"""Lightweight, GPU-free diagnostics for `scripts/validate_from_checkpoint.py`.

No real checkpoints are downloaded and no CUDA is required: model loading is
replaced by a spy returning tiny-but-real `Flux2Transformer2DModel` fixtures
(`scripts/tests/test_training_step.py`'s, reused via `test_train_editing_dmd.py`'s
`_build_untrained_trio`); `attach_lora`/`make_optimizers`/
`editing_dmd.checkpointing.save_checkpoint`/`load_checkpoint` all run for
real against those fixtures -- only the rollout itself (`run_validation`/
`run_baseline_validation`) is stubbed, matching `test_train_editing_dmd.py`'s
own pattern.

Run with: python scripts/tests/test_validate_from_checkpoint.py
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.checkpointing import save_checkpoint  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import validate_from_checkpoint as m  # noqa: E402
from test_train_editing_dmd import (  # noqa: E402
    _build_untrained_trio,
    _set_stub_component,
    _write_manifest,
)


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- CLI / argument validation tests ----------------------------------------


def test_baseline_and_checkpoint_are_mutually_exclusive():
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            m.parse_args([
                "--validation-manifest", "x.jsonl", "--validation-num-edits", "2",
                "--output-dir", "out", "--baseline", "--checkpoint", "ckpt.pt",
            ])
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass


def test_one_of_baseline_or_checkpoint_is_required():
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            m.parse_args(["--validation-manifest", "x.jsonl", "--validation-num-edits", "2", "--output-dir", "out"])
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass


def test_checkpoint_requires_generator_updates():
    args = m.parse_args([
        "--validation-manifest", "x.jsonl", "--validation-num-edits", "2", "--output-dir", "out",
        "--checkpoint", "ckpt.pt",
    ])
    try:
        m.validate_args(args)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "--generator-updates" in str(exc)


def test_baseline_does_not_require_generator_updates():
    args = m.parse_args([
        "--validation-manifest", "x.jsonl", "--validation-num-edits", "2", "--output-dir", "out", "--baseline",
    ])
    m.validate_args(args)  # must not raise


def test_validation_num_edits_must_be_positive():
    args = m.parse_args([
        "--validation-manifest", "x.jsonl", "--validation-num-edits", "0", "--output-dir", "out", "--baseline",
    ])
    try:
        m.validate_args(args)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "--validation-num-edits" in str(exc)


# --- orchestration tests -----------------------------------------------------


def _run_main_with_mocks(argv):
    generator_pipe, fake_score_pipe, real_score_pipe = _build_untrained_trio()
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        _set_stub_component(pipe, "vae", torch.nn.Linear(2, 2))
        _set_stub_component(pipe, "text_encoder", torch.nn.Linear(2, 2))

    load_pipes_calls = []

    def fake_load_pipes(generator_model, fake_score_model, real_score_model, device, dtype):
        load_pipes_calls.append((generator_model, fake_score_model, real_score_model, device, dtype))
        return generator_pipe, fake_score_pipe, real_score_pipe

    setup_trainability_calls = []
    original_setup_trainability = m.setup_trainability

    def spy_setup_trainability(*args, **kwargs):
        setup_trainability_calls.append((args, kwargs))
        return original_setup_trainability(*args, **kwargs)

    run_validation_calls = []

    def fake_run_validation(*args, **kwargs):
        run_validation_calls.append((args, kwargs))

    run_baseline_validation_calls = []

    def fake_run_baseline_validation(*args, **kwargs):
        run_baseline_validation_calls.append((args, kwargs))

    originals = {
        "load_pipes": m.load_pipes, "setup_trainability": m.setup_trainability,
        "run_validation": m.run_validation, "run_baseline_validation": m.run_baseline_validation,
        "_require_cuda": m._require_cuda,
    }
    m.load_pipes = fake_load_pipes
    m.setup_trainability = spy_setup_trainability
    m.run_validation = fake_run_validation
    m.run_baseline_validation = fake_run_baseline_validation
    m._require_cuda = lambda: None

    raised = None
    try:
        m.main(argv)
    except Exception as exc:  # noqa: BLE001 -- captured for the caller to assert on
        raised = exc
    finally:
        for name, fn in originals.items():
            setattr(m, name, fn)

    return {
        "pipes": (generator_pipe, fake_score_pipe, real_score_pipe),
        "load_pipes_calls": load_pipes_calls,
        "setup_trainability_calls": setup_trainability_calls,
        "run_validation_calls": run_validation_calls,
        "run_baseline_validation_calls": run_baseline_validation_calls,
        "raised": raised,
    }


def test_baseline_mode_skips_lora_and_checkpoint_loading():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        result = _run_main_with_mocks([
            "--validation-manifest", str(manifest_path), "--validation-num-edits", "2",
            "--output-dir", str(tmp_path / "out"), "--baseline",
        ])

    assert result["raised"] is None
    assert result["setup_trainability_calls"] == [], "baseline mode must never attach LoRA"
    assert len(result["run_baseline_validation_calls"]) == 1
    assert result["run_validation_calls"] == []


def test_checkpoint_mode_loads_real_checkpoint_and_runs_validation_at_correct_label():
    """End-to-end against a REAL checkpoint file (written by the real
    `save_checkpoint`, loaded by the real `load_checkpoint`) -- only the
    rollout itself is stubbed.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_untrained_trio()
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        _set_stub_component(pipe, "vae", torch.nn.Linear(2, 2))
        _set_stub_component(pipe, "text_encoder", torch.nn.Linear(2, 2))
    lora_settings = m.LoraSettings(rank=4, alpha=4, dropout=0.0)
    m.setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings)
    # ^ real_score_pipe arg unused by setup_trainability beyond freeze_completely;
    # reusing generator_pipe here only to avoid building a third real pipe
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        checkpoint_path = tmp_path / "generator_update_0050.pt"
        save_checkpoint(checkpoint_path, 253, generator_pipe, fake_score_pipe, generator_optimizer,
                         fake_score_optimizer)

        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        result = _run_main_with_mocks([
            "--validation-manifest", str(manifest_path), "--validation-num-edits", "2",
            "--output-dir", str(tmp_path / "out"), "--lora-rank", "4", "--lora-alpha", "4",
            "--checkpoint", str(checkpoint_path), "--generator-updates", "50",
        ])

    assert result["raised"] is None
    assert len(result["setup_trainability_calls"]) == 1, "checkpoint mode must attach LoRA before loading"
    assert result["run_baseline_validation_calls"] == []
    assert len(result["run_validation_calls"]) == 1
    args, kwargs = result["run_validation_calls"][0]
    assert args[2] == 50, "generator_updates label must be exactly what --generator-updates specified"
    assert kwargs["iteration"] == 253, "iteration must come from the checkpoint's saved step, not --generator-updates"


def test_checkpoint_mode_loads_a_stac_checkpoint():
    """The paper models were trained with --fake-stac-conditions: their checkpoints
    carry the fake score's STAC conditioner, which must be attached before loading."""
    from editing_dmd.stac_conditioning import attach_stac

    generator_pipe, fake_score_pipe, real_score_pipe = _build_untrained_trio()
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        _set_stub_component(pipe, "vae", torch.nn.Linear(2, 2))
        _set_stub_component(pipe, "text_encoder", torch.nn.Linear(2, 2))
    m.setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, m.LoraSettings(rank=4, alpha=4, dropout=0.0))
    stac = attach_stac(fake_score_pipe.transformer, ["gen_step", "edit"], num_tokens=2)
    optimizers = m.make_optimizers(generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
                                   fake_stac_lr_mult=10.0)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        checkpoint_path = tmp_path / "generator_update_0340.pt"
        save_checkpoint(checkpoint_path, 1705, generator_pipe, fake_score_pipe, *optimizers)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        result = _run_main_with_mocks([
            "--validation-manifest", str(manifest_path), "--validation-num-edits", "2",
            "--output-dir", str(tmp_path / "out"), "--lora-rank", "4", "--lora-alpha", "4",
            "--checkpoint", str(checkpoint_path), "--generator-updates", "340",
        ])

    assert result["raised"] is None, result["raised"]
    loaded = result["pipes"][1].transformer.stac_conditioner
    assert loaded.conditions == ("gen_step", "edit") and loaded.num_tokens == 2
    for name, value in stac.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value), name
    assert result["run_validation_calls"][0][1]["iteration"] == 1705


def main() -> None:
    tests = [
        test_baseline_and_checkpoint_are_mutually_exclusive,
        test_one_of_baseline_or_checkpoint_is_required,
        test_checkpoint_requires_generator_updates,
        test_baseline_does_not_require_generator_updates,
        test_validation_num_edits_must_be_positive,
        test_baseline_mode_skips_lora_and_checkpoint_loading,
        test_checkpoint_mode_loads_real_checkpoint_and_runs_validation_at_correct_label,
        test_checkpoint_mode_loads_a_stac_checkpoint,
    ]
    results = [_run(t.__name__, t) for t in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
