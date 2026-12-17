"""Lightweight, GPU-free diagnostics for `scripts/infer_baseline.py`.

No real checkpoints are downloaded and no CUDA is required: model loading is
replaced by a spy returning a tiny-but-real `Flux2Transformer2DModel` fixture
(`scripts/tests/test_training_step.py`'s `_build_tiny_real_pipe`, reused via
`test_train_editing_dmd.py`) -- only the rollout itself
(`run_multi_edit_rollout`) is stubbed, matching
`scripts/tests/test_infer_from_checkpoint.py`'s own pattern. No LoRA is ever
attached here (this script never attaches LoRA), so nothing PEFT-specific is
exercised.

Run with: python scripts/tests/test_infer_baseline.py
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import PIL.Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import infer_baseline as m  # noqa: E402
from test_self_forcing_rollout import _tiny_image  # noqa: E402
from test_train_editing_dmd import _set_stub_component, _write_manifest  # noqa: E402
from test_training_step import _build_tiny_real_pipe  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- CLI / argument validation tests ----------------------------------------


def _base_argv(**overrides):
    argv = {"--manifest": "x.jsonl", "--output-dir": "out", "--num-edits": "2"}
    argv.update(overrides)
    result = []
    for k, v in argv.items():
        result.extend([k, v])
    return result


def test_missing_required_args_exits():
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            m.parse_args(["--output-dir", "out", "--num-edits", "2"])
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass


def test_num_edits_must_be_positive():
    args = m.parse_args(_base_argv(**{"--num-edits": "0"}))
    try:
        m.validate_args(args)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "--num-edits" in str(exc)


def test_num_inference_steps_must_be_positive():
    args = m.parse_args(_base_argv(**{"--num-inference-steps": "0"}))
    try:
        m.validate_args(args)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "--num-inference-steps" in str(exc)


def test_valid_args_pass_validation():
    args = m.parse_args(_base_argv())
    m.validate_args(args)  # must not raise


def test_vae_roundtrip_defaults_false_and_flag_sets_true():
    args_default = m.parse_args(_base_argv())
    assert args_default.vae_roundtrip is False

    args_flagged = m.parse_args(_base_argv() + ["--vae-roundtrip"])
    assert args_flagged.vae_roundtrip is True


# --- generator-only loading tests --------------------------------------------


def test_main_never_attaches_lora_or_loads_a_checkpoint():
    """The baseline script has no --checkpoint argument, no LoRA setup, and
    no checkpoint loader at all -- assert those symbols simply don't exist
    on the module, and that the loaded pipe's transformer has no PEFT
    adapter attached after main() runs.
    """
    assert not hasattr(m, "attach_lora")
    assert not hasattr(m, "load_generator_checkpoint")
    assert not any("checkpoint" in name.lower() for name in dir(m) if not name.startswith("_"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 1, num_edits=1)
        result = _run_main_with_mocks([
            "--manifest", str(manifest_path), "--output-dir", str(tmp_path / "out"), "--num-edits", "1",
        ])

    assert result["raised"] is None
    pipe = result["pipe"]
    assert not hasattr(pipe.transformer, "peft_config"), "no LoRA adapter should ever be attached"


# --- orchestration / rollout tests -------------------------------------------


@dataclass
class _FakeEditResult:
    image: PIL.Image.Image


def _fake_rollout_fn(pipe, initial_image, instructions, **kwargs):
    assert pipe.transformer.training is False, "generator must be in eval mode during rollout"
    return [_FakeEditResult(image=_tiny_image()) for _ in instructions]


def test_run_baseline_inference_writes_expected_files_and_uses_eval_mode():
    generator_pipe = _build_tiny_real_pipe()
    generator_pipe.transformer.train()  # start in train mode -- run_baseline_inference must still eval() internally

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 2, num_edits=3)
        dataset = m.EditManifestDataset(manifest_path, num_edits=3)
        output_dir = tmp_path / "out"

        m.run_baseline_inference(
            generator_pipe, dataset, output_dir,
            num_inference_steps=4, seed=123, rollout_fn=_fake_rollout_fn, device="cpu",
        )

        for example_index in range(2):
            example_dir = output_dir / f"example_{example_index + 1:02d}"
            assert (example_dir / "original.png").exists()
            for i in range(1, 4):
                assert (example_dir / f"edit_{i:02d}.png").exists()
            assert (example_dir / "chain.png").exists()

    assert generator_pipe.transformer.training is True, "prior train mode must be restored after run_baseline_inference"


def test_run_baseline_inference_uses_deterministic_per_example_seeds():
    seeds_seen = []
    original = m._per_example_generator

    def spy(seed, example_index, device="cuda"):
        gen = original(seed, example_index, device=device)
        seeds_seen.append((seed, example_index))
        return gen

    generator_pipe = _build_tiny_real_pipe()

    m._per_example_generator = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = _write_manifest(tmp_path, 3, num_edits=1)
            dataset = m.EditManifestDataset(manifest_path, num_edits=1)
            m.run_baseline_inference(
                generator_pipe, dataset, tmp_path / "out",
                seed=100, rollout_fn=_fake_rollout_fn, device="cpu",
            )
    finally:
        m._per_example_generator = original

    assert seeds_seen == [(100, 0), (100, 1), (100, 2)]


def test_run_baseline_inference_forwards_vae_roundtrip_false_by_default():
    kwargs_seen = []

    def spy_rollout_fn(pipe, initial_image, instructions, **kwargs):
        kwargs_seen.append(kwargs)
        return [_FakeEditResult(image=_tiny_image()) for _ in instructions]

    generator_pipe = _build_tiny_real_pipe()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 1, num_edits=1)
        dataset = m.EditManifestDataset(manifest_path, num_edits=1)
        m.run_baseline_inference(
            generator_pipe, dataset, tmp_path / "out", rollout_fn=spy_rollout_fn, device="cpu",
        )

    assert len(kwargs_seen) == 1
    assert kwargs_seen[0]["vae_roundtrip"] is False


def test_run_baseline_inference_forwards_vae_roundtrip_true():
    kwargs_seen = []

    def spy_rollout_fn(pipe, initial_image, instructions, **kwargs):
        kwargs_seen.append(kwargs)
        return [_FakeEditResult(image=_tiny_image()) for _ in instructions]

    generator_pipe = _build_tiny_real_pipe()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 1, num_edits=1)
        dataset = m.EditManifestDataset(manifest_path, num_edits=1)
        m.run_baseline_inference(
            generator_pipe, dataset, tmp_path / "out", vae_roundtrip=True, rollout_fn=spy_rollout_fn, device="cpu",
        )

    assert len(kwargs_seen) == 1
    assert kwargs_seen[0]["vae_roundtrip"] is True


def _run_main_with_mocks(argv):
    generator_pipe = _build_tiny_real_pipe()
    _set_stub_component(generator_pipe, "vae", torch.nn.Linear(2, 2))
    _set_stub_component(generator_pipe, "text_encoder", torch.nn.Linear(2, 2))

    load_generator_pipe_calls = []

    def fake_load_generator_pipe(generator_model, device, dtype):
        load_generator_pipe_calls.append((generator_model, device, dtype))
        return generator_pipe

    run_baseline_inference_calls = []

    def fake_run_baseline_inference(*args, **kwargs):
        run_baseline_inference_calls.append((args, kwargs))

    originals = {
        "load_generator_pipe": m.load_generator_pipe, "run_baseline_inference": m.run_baseline_inference,
        "_require_cuda": m._require_cuda,
    }
    m.load_generator_pipe = fake_load_generator_pipe
    m.run_baseline_inference = fake_run_baseline_inference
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
        "pipe": generator_pipe,
        "load_generator_pipe_calls": load_generator_pipe_calls,
        "run_baseline_inference_calls": run_baseline_inference_calls,
        "raised": raised,
    }


def test_main_loads_generator_only_and_runs_baseline_inference():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 3, num_edits=2)

        result = _run_main_with_mocks([
            "--manifest", str(manifest_path), "--output-dir", str(tmp_path / "out"),
            "--num-edits", "2", "--seed", "7", "--vae-roundtrip",
        ])

    assert result["raised"] is None
    assert len(result["load_generator_pipe_calls"]) == 1
    assert len(result["run_baseline_inference_calls"]) == 1
    _, kwargs = result["run_baseline_inference_calls"][0]
    assert kwargs["seed"] == 7
    assert kwargs["vae_roundtrip"] is True


def test_main_defaults_vae_roundtrip_to_false():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 1, num_edits=1)

        result = _run_main_with_mocks([
            "--manifest", str(manifest_path), "--output-dir", str(tmp_path / "out"), "--num-edits", "1",
        ])

    assert result["raised"] is None
    _, kwargs = result["run_baseline_inference_calls"][0]
    assert kwargs["vae_roundtrip"] is False


def main() -> None:
    tests = [
        test_missing_required_args_exits,
        test_num_edits_must_be_positive,
        test_num_inference_steps_must_be_positive,
        test_valid_args_pass_validation,
        test_vae_roundtrip_defaults_false_and_flag_sets_true,
        test_main_never_attaches_lora_or_loads_a_checkpoint,
        test_run_baseline_inference_writes_expected_files_and_uses_eval_mode,
        test_run_baseline_inference_uses_deterministic_per_example_seeds,
        test_run_baseline_inference_forwards_vae_roundtrip_false_by_default,
        test_run_baseline_inference_forwards_vae_roundtrip_true,
        test_main_loads_generator_only_and_runs_baseline_inference,
        test_main_defaults_vae_roundtrip_to_false,
    ]
    results = [_run(t.__name__, t) for t in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
