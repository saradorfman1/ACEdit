"""Lightweight, GPU-free diagnostics for `scripts/infer_from_checkpoint.py`.

No real checkpoints are downloaded and no CUDA is required: model loading is
replaced by a spy returning a tiny-but-real `Flux2Transformer2DModel` fixture
(`scripts/tests/test_training_step.py`'s `_build_tiny_real_pipe`, reused via
`test_train_editing_dmd.py`); `attach_lora`/
`editing_dmd.checkpointing.save_checkpoint` both run for real against that
fixture -- only the rollout itself (`run_multi_edit_rollout`) is stubbed,
matching `scripts/tests/test_validate_from_checkpoint.py`'s own pattern.

Run with: python scripts/tests/test_infer_from_checkpoint.py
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
from editing_dmd.checkpointing import save_checkpoint  # noqa: E402
from editing_dmd.lora_setup import LoraSettings, attach_lora  # noqa: E402
from editing_dmd.training_step import make_optimizers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import infer_from_checkpoint as m  # noqa: E402
from test_self_forcing_rollout import IMAGE_SIZE, _tiny_image  # noqa: E402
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
    argv = {
        "--checkpoint": "ckpt.pt", "--manifest": "x.jsonl", "--output-dir": "out", "--num-edits": "2",
    }
    argv.update(overrides)
    result = []
    for k, v in argv.items():
        result.extend([k, v])
    return result


def test_missing_required_args_exits():
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            m.parse_args(["--manifest", "x.jsonl", "--output-dir", "out", "--num-edits", "2"])
            raise AssertionError("expected SystemExit")
        except SystemExit:
            pass


def test_checkpoint_must_exist():
    with tempfile.TemporaryDirectory() as tmp:
        args = m.parse_args(_base_argv(**{"--checkpoint": str(Path(tmp) / "missing.pt")}))
        try:
            m.validate_args(args)
            raise AssertionError("expected FileNotFoundError")
        except FileNotFoundError as exc:
            assert "--checkpoint" in str(exc)


def test_num_edits_must_be_positive():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        args = m.parse_args(_base_argv(**{"--checkpoint": f.name, "--num-edits": "0"}))
        try:
            m.validate_args(args)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "--num-edits" in str(exc)


def test_num_inference_steps_must_be_positive():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        args = m.parse_args(_base_argv(**{"--checkpoint": f.name, "--num-inference-steps": "0"}))
        try:
            m.validate_args(args)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "--num-inference-steps" in str(exc)


def test_lora_rank_and_alpha_must_be_positive():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        for flag in ("--lora-rank", "--lora-alpha"):
            args = m.parse_args(_base_argv(**{"--checkpoint": f.name, flag: "0"}))
            try:
                m.validate_args(args)
                raise AssertionError(f"expected ValueError for {flag}")
            except ValueError as exc:
                assert flag in str(exc)


def test_lora_dropout_must_be_in_unit_interval():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        args = m.parse_args(_base_argv(**{"--checkpoint": f.name, "--lora-dropout": "1.0"}))
        try:
            m.validate_args(args)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "--lora-dropout" in str(exc)


def test_valid_args_pass_validation():
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        args = m.parse_args(_base_argv(**{"--checkpoint": f.name}))
        m.validate_args(args)  # must not raise


# --- generator-only checkpoint loading tests ---------------------------------


def test_load_generator_checkpoint_ignores_fake_score_and_optimizer_state():
    """A checkpoint saved with the real, full `save_checkpoint` (generator +
    fake_score + both optimizers) is loaded back with ONLY the generator's
    LoRA weights read -- no fake_score pipe or optimizer is ever touched or
    constructed by the loader.
    """
    generator_pipe = _build_tiny_real_pipe()
    fake_score_pipe = _build_tiny_real_pipe()
    lora_settings = LoraSettings(rank=4, alpha=4)
    attach_lora(generator_pipe.transformer, lora_settings)
    attach_lora(fake_score_pipe.transformer, lora_settings)
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )

    # Perturb the generator's LoRA weights so we can tell they were actually restored.
    with torch.no_grad():
        for p in generator_pipe.transformer.parameters():
            if p.requires_grad:
                p.add_(1.0)
    perturbed = {n: p.detach().clone() for n, p in generator_pipe.transformer.named_parameters() if p.requires_grad}

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "generator_update_0010.pt"
        save_checkpoint(checkpoint_path, 41, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)

        # Perturb again after saving, then reload -- the loader must undo this.
        with torch.no_grad():
            for p in generator_pipe.transformer.parameters():
                if p.requires_grad:
                    p.add_(1.0)

        loaded = m.load_generator_checkpoint(str(checkpoint_path), generator_pipe)

    assert loaded.step == 41
    for n, p in generator_pipe.transformer.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.detach(), perturbed[n]), f"{n} was not restored to its saved value"


def test_load_generator_checkpoint_forwards_map_location_to_torch_load():
    """`load_generator_checkpoint`'s `map_location` kwarg must reach
    `torch.load` verbatim -- this is what lets `main()`'s `map_location="cpu"`
    keep the checkpoint's unused fake-score/optimizer state off the GPU.
    """
    generator_pipe = _build_tiny_real_pipe()
    fake_score_pipe = _build_tiny_real_pipe()
    lora_settings = LoraSettings(rank=4, alpha=4)
    attach_lora(generator_pipe.transformer, lora_settings)
    attach_lora(fake_score_pipe.transformer, lora_settings)
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "ckpt.pt"
        save_checkpoint(checkpoint_path, 3, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)

        torch_load_calls = []
        original_torch_load = m.torch.load

        def spy_torch_load(*args, **kwargs):
            torch_load_calls.append(kwargs)
            return original_torch_load(*args, **kwargs)

        m.torch.load = spy_torch_load
        try:
            m.load_generator_checkpoint(str(checkpoint_path), generator_pipe, map_location="cpu")
        finally:
            m.torch.load = original_torch_load

    assert len(torch_load_calls) == 1
    assert torch_load_calls[0]["map_location"] == "cpu"


def test_load_generator_checkpoint_rejects_lora_keys_that_do_not_match():
    """Strict like training's resume: renamed adapter keys would otherwise
    load nothing, and inference would quietly run the base model."""
    generator_pipe = _build_tiny_real_pipe()
    fake_score_pipe = _build_tiny_real_pipe()
    lora_settings = LoraSettings(rank=4, alpha=4)
    attach_lora(generator_pipe.transformer, lora_settings)
    attach_lora(fake_score_pipe.transformer, lora_settings)
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "ckpt.pt"
        save_checkpoint(checkpoint_path, 3, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)
        raw = torch.load(checkpoint_path, weights_only=False)
        raw["generator_lora_state_dict"] = {f"x.{k}": v for k, v in raw["generator_lora_state_dict"].items()}
        torch.save(raw, checkpoint_path)
        try:
            m.load_generator_checkpoint(str(checkpoint_path), generator_pipe)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "generator LoRA state dict does not match" in str(exc)


def test_load_generator_checkpoint_never_touches_fake_score_pipe():
    generator_pipe = _build_tiny_real_pipe()
    fake_score_pipe = _build_tiny_real_pipe()
    lora_settings = LoraSettings(rank=4, alpha=4)
    attach_lora(generator_pipe.transformer, lora_settings)
    attach_lora(fake_score_pipe.transformer, lora_settings)
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    fake_score_before = {n: p.detach().clone() for n, p in fake_score_pipe.transformer.named_parameters()}

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_path = Path(tmp) / "ckpt.pt"
        save_checkpoint(checkpoint_path, 7, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)
        m.load_generator_checkpoint(str(checkpoint_path), generator_pipe)

    for n, p in fake_score_pipe.transformer.named_parameters():
        assert torch.equal(p.detach(), fake_score_before[n])


# --- orchestration tests -----------------------------------------------------


@dataclass
class _FakeEditResult:
    image: PIL.Image.Image


def _fake_rollout_fn(pipe, initial_image, instructions, **kwargs):
    assert pipe.transformer.training is False, "generator must be in eval mode during rollout"
    return [_FakeEditResult(image=_tiny_image()) for _ in instructions]


def test_run_inference_writes_expected_files_and_uses_eval_mode():
    generator_pipe = _build_tiny_real_pipe()
    attach_lora(generator_pipe.transformer, LoraSettings(rank=4, alpha=4))
    generator_pipe.transformer.train()  # start in train mode -- run_inference must still eval() internally

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 2, num_edits=3)
        dataset = m.EditManifestDataset(manifest_path, num_edits=3)
        output_dir = tmp_path / "out"

        m.run_inference(
            generator_pipe, dataset, output_dir,
            num_inference_steps=4, seed=123, rollout_fn=_fake_rollout_fn, device="cpu",
        )

        for example_index in range(2):
            example_dir = output_dir / f"example_{example_index + 1:02d}"
            assert (example_dir / "original.png").exists()
            for i in range(1, 4):
                assert (example_dir / f"edit_{i:02d}.png").exists()
            assert (example_dir / "chain.png").exists()

    assert generator_pipe.transformer.training is True, "prior train mode must be restored after run_inference"


def test_run_inference_uses_deterministic_per_example_seeds():
    seeds_seen = []
    original = m._per_example_generator

    def spy(seed, example_index, device="cuda"):
        gen = original(seed, example_index, device=device)
        seeds_seen.append((seed, example_index))
        return gen

    generator_pipe = _build_tiny_real_pipe()
    attach_lora(generator_pipe.transformer, LoraSettings(rank=4, alpha=4))

    m._per_example_generator = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = _write_manifest(tmp_path, 3, num_edits=1)
            dataset = m.EditManifestDataset(manifest_path, num_edits=1)
            m.run_inference(
                generator_pipe, dataset, tmp_path / "out",
                seed=100, rollout_fn=_fake_rollout_fn, device="cpu",
            )
    finally:
        m._per_example_generator = original

    assert seeds_seen == [(100, 0), (100, 1), (100, 2)]


def _run_main_with_mocks(argv):
    generator_pipe = _build_tiny_real_pipe()
    _set_stub_component(generator_pipe, "vae", torch.nn.Linear(2, 2))
    _set_stub_component(generator_pipe, "text_encoder", torch.nn.Linear(2, 2))

    load_generator_pipe_calls = []

    def fake_load_generator_pipe(generator_model, device, dtype):
        load_generator_pipe_calls.append((generator_model, device, dtype))
        return generator_pipe

    attach_lora_calls = []
    original_attach_lora = m.attach_lora

    def spy_attach_lora(*args, **kwargs):
        attach_lora_calls.append((args, kwargs))
        return original_attach_lora(*args, **kwargs)

    load_generator_checkpoint_calls = []

    def fake_load_generator_checkpoint(path, pipe, **kwargs):
        load_generator_checkpoint_calls.append((path, pipe, kwargs))
        return m.LoadedGeneratorCheckpoint(step=999)

    run_inference_calls = []

    def fake_run_inference(*args, **kwargs):
        run_inference_calls.append((args, kwargs))

    originals = {
        "load_generator_pipe": m.load_generator_pipe, "attach_lora": m.attach_lora,
        "load_generator_checkpoint": m.load_generator_checkpoint, "run_inference": m.run_inference,
        "_require_cuda": m._require_cuda,
    }
    m.load_generator_pipe = fake_load_generator_pipe
    m.attach_lora = spy_attach_lora
    m.load_generator_checkpoint = fake_load_generator_checkpoint
    m.run_inference = fake_run_inference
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
        "attach_lora_calls": attach_lora_calls,
        "load_generator_checkpoint_calls": load_generator_checkpoint_calls,
        "run_inference_calls": run_inference_calls,
        "raised": raised,
    }


def test_main_loads_generator_only_and_runs_inference():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 3, num_edits=2)
        checkpoint_path = tmp_path / "ckpt.pt"
        checkpoint_path.write_bytes(b"not a real checkpoint -- load_generator_checkpoint is mocked")

        result = _run_main_with_mocks([
            "--checkpoint", str(checkpoint_path), "--manifest", str(manifest_path),
            "--output-dir", str(tmp_path / "out"), "--num-edits", "2", "--seed", "7",
        ])

    assert result["raised"] is None
    assert len(result["load_generator_pipe_calls"]) == 1
    assert len(result["attach_lora_calls"]) == 1, "checkpoint mode must attach LoRA before loading"
    assert len(result["load_generator_checkpoint_calls"]) == 1
    called_path, _called_pipe, called_kwargs = result["load_generator_checkpoint_calls"][0]
    assert called_path == str(checkpoint_path)
    assert called_kwargs.get("map_location") == "cpu", (
        "main() must force map_location='cpu' so the unused fake-score/optimizer state "
        "in the checkpoint is never deserialized onto GPU"
    )
    assert len(result["run_inference_calls"]) == 1
    _, kwargs = result["run_inference_calls"][0]
    assert kwargs["seed"] == 7


def main() -> None:
    tests = [
        test_missing_required_args_exits,
        test_checkpoint_must_exist,
        test_num_edits_must_be_positive,
        test_num_inference_steps_must_be_positive,
        test_lora_rank_and_alpha_must_be_positive,
        test_lora_dropout_must_be_in_unit_interval,
        test_valid_args_pass_validation,
        test_load_generator_checkpoint_ignores_fake_score_and_optimizer_state,
        test_load_generator_checkpoint_forwards_map_location_to_torch_load,
        test_load_generator_checkpoint_rejects_lora_keys_that_do_not_match,
        test_load_generator_checkpoint_never_touches_fake_score_pipe,
        test_run_inference_writes_expected_files_and_uses_eval_mode,
        test_run_inference_uses_deterministic_per_example_seeds,
        test_main_loads_generator_only_and_runs_inference,
    ]
    results = [_run(t.__name__, t) for t in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
