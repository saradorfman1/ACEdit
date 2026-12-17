"""Lightweight, GPU-free diagnostics for `scripts/train_editing_dmd.py`.

No real checkpoints are downloaded and no CUDA is required: model loading,
the rollout `torch.Generator`, and the training loop itself are all replaced
by spies/stubs; `attach_lora`/`make_optimizers`/`save_checkpoint` run for
real against the same tiny-but-real `Flux2Transformer2DModel` fixtures
`scripts/tests/test_training_step.py` already uses -- no training logic is
reimplemented here.

Run with: python scripts/tests/test_train_editing_dmd.py
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import PIL.Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.dataset import ManifestFormatError  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train_editing_dmd as m  # noqa: E402
from test_preservation_metrics import _fake_models  # noqa: E402
from test_self_forcing_rollout import IMAGE_SIZE, _tiny_image  # noqa: E402
from test_training_step import _build_tiny_real_pipe, _build_trio  # noqa: E402


def _build_untrained_trio():
    """Three tiny real pipes with NO LoRA attached and nothing frozen yet --
    unlike `_build_trio()` (used elsewhere), `setup_trainability` itself
    calls `attach_lora`/`freeze_completely`, so pre-attaching here would
    double-attach the "default" adapter.
    """
    return _build_tiny_real_pipe(), _build_tiny_real_pipe(), _build_tiny_real_pipe()


class _FakeWandbRun:
    """Stub for the object `wandb.init(...)` returns -- no network, records
    every `log(metrics, step=...)` call verbatim.
    """

    def __init__(self):
        self.log_calls: list[tuple[dict, int | None]] = []

    def log(self, metrics: dict, step: int | None = None) -> None:
        self.log_calls.append((dict(metrics), step))


class _FakeWandbImage:
    """Stub for `wandb.Image(...)` -- records the PIL image and caption
    verbatim, no upload.
    """

    def __init__(self, image, caption=None):
        self.image = image
        self.caption = caption


class _FakeWandbModule:
    """Stub for the `wandb` module itself -- no network, no login."""

    def __init__(self, run: _FakeWandbRun):
        self._run = run
        self.init_calls: list[dict] = []
        self.finish_calls = 0
        self.Image = _FakeWandbImage

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        return self._run

    def finish(self) -> None:
        self.finish_calls += 1


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _write_manifest(tmp_path: Path, n: int, num_edits: int = 2) -> Path:
    manifest_path = tmp_path / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for i in range(n):
            image_path = tmp_path / f"img{i}.png"
            PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(i, i, i)).save(image_path)
            instructions = [f"entry{i}-instruction{j}" for j in range(num_edits)]
            f.write(json.dumps({"image": image_path.name, "instructions": instructions}) + "\n")
    return manifest_path


def _write_manifest_with_types(tmp_path: Path, types: list[str | None], num_edits: int = 2) -> Path:
    """Like `_write_manifest`, but each entry `i` gets `types[i]` as its
    `"type"` field -- `None` omits the field entirely (matching how a
    manifest predating the field looks).
    """
    manifest_path = tmp_path / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for i, entry_type in enumerate(types):
            image_path = tmp_path / f"img{i}.png"
            PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(i, i, i)).save(image_path)
            entry = {
                "image": image_path.name,
                "instructions": [f"entry{i}-instruction{j}" for j in range(num_edits)],
            }
            if entry_type is not None:
                entry["type"] = entry_type
            f.write(json.dumps(entry) + "\n")
    return manifest_path


def _set_stub_component(pipe, name: str, value) -> None:
    """`_StubKleinPipeline` (via `diffusers.DiffusionPipeline.__setattr__`)
    checks `self.config` on re-assigning an already-set attribute -- which
    the stub never has (it skips `DiffusionPipeline.__init__`). Bypass that
    with `object.__setattr__` to swap in a real tiny `nn.Module` stand-in for
    `.vae`/`.text_encoder` in tests, purely to give `setup_trainability` a
    real `requires_grad_`-capable component.
    """
    object.__setattr__(pipe, name, value)


def _base_args(**overrides):
    args = m.parse_args(["--manifest", "x.jsonl", "--output-dir", "out", "--num-iterations", "1"])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


# --- CLI parsing tests ----------------------------------------------------


def test_parser_defaults_match_spec():
    args = m.parse_args(["--manifest", "x", "--output-dir", "y", "--num-iterations", "1"])
    expected = {
        "generator_model": "black-forest-labs/FLUX.2-klein-9B",
        "fake_score_model": "black-forest-labs/FLUX.2-klein-base-9B",
        "real_score_model": "black-forest-labs/FLUX.2-klein-base-9B",
        "num_edits": 5,
        "num_inference_steps": 4,
        "fake_score_warmup_steps": 5,
        "generator_update_every": 5,
        "generator_lr": 2e-5,
        "fake_score_lr": 4e-6,
        "lora_rank": 16,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "weight_decay": 0.01,
        "generator_max_grad_norm": 10.0,
        "fake_score_max_grad_norm": 10.0,
        "real_guidance_scale": 1.0,
        "data_seed": 0,
        "rollout_seed": 0,
        "save_every": None,
        "save_generator_updates": [1, 2, 5, 10, 15, 20, 30, 40, 50],
        "validation_num_edits": None,
        "baseline_validation": False,
    }
    for key, expected_value in expected.items():
        actual = getattr(args, key)
        assert actual == expected_value, f"{key}: expected {expected_value!r}, got {actual!r}"


def test_required_args_are_enforced():
    for missing in (
        ["--output-dir", "y", "--num-iterations", "1"],
        ["--manifest", "x", "--num-iterations", "1"],
        ["--manifest", "x", "--output-dir", "y"],
    ):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                m.parse_args(missing)
                raise AssertionError(f"expected SystemExit for {missing}")
            except SystemExit:
                pass


# --- argument validation tests --------------------------------------------


def test_validate_args_accepts_defaults():
    m.validate_args(_base_args())  # must not raise


def test_validate_args_rejects_invalid_values_before_model_loading():
    invalid_cases = [
        ("num_iterations", -1),
        ("num_edits", 0),
        ("num_edits", 21),
        ("validation_num_edits", 0),
        ("validation_num_edits", -1),
        ("num_inference_steps", 8),
        ("num_inference_steps", 1),
        ("fake_score_warmup_steps", -1),
        ("generator_update_every", 0),
        ("generator_lr", 0.0),
        ("generator_lr", -1.0),
        ("generator_lr", float("nan")),
        ("fake_score_lr", 0.0),
        ("fake_score_lr", float("inf")),
        ("lora_rank", 0),
        ("lora_alpha", -1),
        ("lora_dropout", -0.1),
        ("lora_dropout", 1.0),
        ("weight_decay", -0.1),
        ("weight_decay", float("inf")),
        ("generator_max_grad_norm", 0.0),
        ("generator_max_grad_norm", float("nan")),
        ("fake_score_max_grad_norm", -1.0),
        ("real_guidance_scale", 0.5),
        ("real_guidance_scale", 0.0),
        ("real_guidance_scale", float("nan")),
        ("real_guidance_scale", float("inf")),
        ("save_every", 0),
        ("save_every", -1),
        ("save_generator_updates", [1, 0, 5]),
        ("save_generator_updates", [1, -2, 5]),
        ("save_generator_updates", [1, 2, 2, 5]),
    ]
    for field, bad_value in invalid_cases:
        args = _base_args(**{field: bad_value})
        try:
            m.validate_args(args)
            raise AssertionError(f"expected ValueError for {field}={bad_value}")
        except ValueError as exc:
            flag = "--" + field.replace("_", "-")
            assert flag in str(exc), f"{field}={bad_value}: message {exc!r} does not name {flag}"


# --- dataset validation tests (must run before model loading) -------------


def test_build_dataset_rejects_empty_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = Path(tmp) / "manifest.jsonl"
        manifest_path.write_text("")
        try:
            m.build_dataset(str(manifest_path), num_edits=2)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "no examples" in str(exc)


def test_build_dataset_rejects_malformed_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = Path(tmp) / "manifest.jsonl"
        manifest_path.write_text("not json\n")
        try:
            m.build_dataset(str(manifest_path), num_edits=2)
            raise AssertionError("expected ManifestFormatError")
        except ManifestFormatError:
            pass


def test_build_dataset_fails_clearly_on_missing_first_image():
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = Path(tmp) / "manifest.jsonl"
        manifest_path.write_text(json.dumps({"image": "missing.png", "instructions": ["a", "b"]}) + "\n")
        try:
            m.build_dataset(str(manifest_path), num_edits=2)
            raise AssertionError("expected FileNotFoundError")
        except FileNotFoundError:
            pass


def test_build_dataset_does_not_eagerly_load_every_image():
    """Only the first example is accessed -- a missing image LATER in the
    manifest must not prevent `build_dataset` from succeeding.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)).save(tmp_path / "img0.png")
        manifest_path = tmp_path / "manifest.jsonl"
        with manifest_path.open("w") as f:
            f.write(json.dumps({"image": "img0.png", "instructions": ["a", "b"]}) + "\n")
            f.write(json.dumps({"image": "missing.png", "instructions": ["a", "b"]}) + "\n")
        dataset = m.build_dataset(str(manifest_path), num_edits=2)
        assert len(dataset) == 2


# --- model loading / component-sharing tests -------------------------------


class _FakeTransformerHandle:
    def __init__(self, pipe: "_FakePipe"):
        self._pipe = pipe

    def enable_gradient_checkpointing(self) -> None:
        self._pipe.gradient_checkpointing_enabled = True


class _FakePipe:
    def __init__(self):
        self.vae = object()
        self.text_encoder = object()
        self.gradient_checkpointing_enabled = False
        self.to_calls: list[str] = []
        self.transformer = _FakeTransformerHandle(self)

    def to(self, device):
        self.to_calls.append(device)
        return self


class _FakePipelineCls:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def from_pretrained(self, model_id, **kwargs):
        self.calls.append((model_id, kwargs))
        return _FakePipe()


def test_load_pipes_shares_vae_and_text_encoder_when_ids_match():
    pipeline_cls = _FakePipelineCls()
    generator_pipe, fake_score_pipe, real_score_pipe = m.load_pipes(
        "gen-model", "same-model", "same-model", device="cpu", dtype=torch.bfloat16, pipeline_cls=pipeline_cls,
    )
    assert len(pipeline_cls.calls) == 3
    (gen_id, gen_kwargs), (real_id, real_kwargs), (fake_id, fake_kwargs) = pipeline_cls.calls
    assert gen_id == "gen-model" and "vae" not in gen_kwargs
    assert real_id == "same-model" and "vae" not in real_kwargs
    assert fake_id == "same-model"
    assert fake_kwargs["vae"] is real_score_pipe.vae
    assert fake_kwargs["text_encoder"] is real_score_pipe.text_encoder
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        assert pipe.gradient_checkpointing_enabled
        assert pipe.to_calls == ["cpu"]


def test_load_pipes_does_not_share_components_when_ids_differ():
    pipeline_cls = _FakePipelineCls()
    generator_pipe, fake_score_pipe, real_score_pipe = m.load_pipes(
        "gen-model", "fake-model", "real-model", device="cpu", dtype=torch.bfloat16, pipeline_cls=pipeline_cls,
    )
    for _, kwargs in pipeline_cls.calls:
        assert "vae" not in kwargs and "text_encoder" not in kwargs
    assert fake_score_pipe.vae is not real_score_pipe.vae


def test_require_cuda_raises_clearly_when_unavailable():
    original = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        try:
            m._require_cuda()
            raise AssertionError("expected RuntimeError")
        except RuntimeError as exc:
            assert "CUDA" in str(exc)
    finally:
        torch.cuda.is_available = original


# --- trainability tests -----------------------------------------------------


def test_setup_trainability_sets_modes_and_freezes_vae_text_encoder():
    generator_pipe, fake_score_pipe, real_score_pipe = _build_untrained_trio()
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        _set_stub_component(pipe, "vae", torch.nn.Linear(2, 2))
        _set_stub_component(pipe, "text_encoder", torch.nn.Linear(2, 2))

    lora_settings = m.LoraSettings(rank=4, alpha=4, dropout=0.0)
    m.setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings)

    assert generator_pipe.transformer.training is True
    assert fake_score_pipe.transformer.training is True
    assert real_score_pipe.transformer.training is False

    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        assert not any(p.requires_grad for p in pipe.vae.parameters())
        assert not any(p.requires_grad for p in pipe.text_encoder.parameters())

    m.print_and_assert_trainable_summary(generator_pipe, fake_score_pipe, real_score_pipe)  # must not raise


# --- final-checkpoint tests --------------------------------------------------


def test_save_final_checkpoint_nonzero_iterations():
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        path = m.save_final_checkpoint(
            output_dir, num_iterations=5, start_iteration=0,
            generator_pipe=generator_pipe, fake_score_pipe=fake_score_pipe,
            generator_optimizer=generator_optimizer, fake_score_optimizer=fake_score_optimizer,
        )
        assert path == output_dir / "checkpoints" / "final.pt"
        assert path.exists()
        raw = torch.load(path, weights_only=False)
        assert raw["step"] == 4


def test_save_final_checkpoint_zero_iterations_is_explicit_and_skips():
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        path = m.save_final_checkpoint(
            output_dir, num_iterations=0, start_iteration=0,
            generator_pipe=generator_pipe, fake_score_pipe=fake_score_pipe,
            generator_optimizer=generator_optimizer, fake_score_optimizer=fake_score_optimizer,
        )
        assert path is None
        assert not (output_dir / "checkpoints" / "final.pt").exists()


def _make_entry(iteration, generator_updates, generator_updated, **overrides):
    fields = dict(
        iteration=iteration, fake_score_updates=iteration + 1, generator_updates=generator_updates,
        generator_updated=generator_updated,
        dmd_loss=0.3 if generator_updated else None, fake_score_loss=1.2,
        generator_grad_norm=0.1 if generator_updated else None, fake_score_grad_norm=0.4,
        generator_lr=2e-5, fake_score_lr=4e-6,
    )
    fields.update(overrides)
    return m.DatasetStepLogEntry(**fields)


def test_generator_update_checkpoint_saves_correct_milestones_and_filenames():
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_dir = Path(tmp) / "checkpoints"
        callback = m.make_generator_update_checkpoint_callback(
            [1, 2, 5], checkpoint_dir, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
        )
        # generator_updates sequence 1..6, one generator-updated iteration each
        for generator_updates in range(1, 7):
            callback(_make_entry(iteration=generator_updates, generator_updates=generator_updates,
                                  generator_updated=True))

        saved = sorted(p.name for p in checkpoint_dir.glob("*.pt"))
        assert saved == ["generator_update_0001.pt", "generator_update_0002.pt", "generator_update_0005.pt"]


def test_generator_update_checkpoint_never_saves_on_fake_only_iteration():
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_dir = Path(tmp) / "checkpoints"
        callback = m.make_generator_update_checkpoint_callback(
            [1], checkpoint_dir, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
        )
        # generator_updates == 1 (a milestone) but THIS iteration is fake-only
        callback(_make_entry(iteration=3, generator_updates=1, generator_updated=False))
        assert not checkpoint_dir.exists() or not list(checkpoint_dir.glob("*.pt"))


def test_generator_update_checkpoint_step_is_absolute_iteration_not_update_count():
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_dir = Path(tmp) / "checkpoints"
        callback = m.make_generator_update_checkpoint_callback(
            [5], checkpoint_dir, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
        )
        # generator_updates=5 (the milestone), but the absolute iteration is 37
        callback(_make_entry(iteration=37, generator_updates=5, generator_updated=True))

        raw = torch.load(checkpoint_dir / "generator_update_0005.pt", weights_only=False)
        assert raw["step"] == 37


# --- validation tests -------------------------------------------------------


def _stub_rollout(record_calls):
    """A `rollout_fn` stand-in: records `(instructions, num_inference_steps,
    decode_all, a value drawn from `generator`)` and returns one fake
    `EditResult`-like object (`SimpleNamespace(image=...)`) per instruction --
    never touches a real transformer/VAE.
    """
    def rollout_fn(pipe, image, instructions, *, num_inference_steps, generator, decode_all):
        drawn = torch.rand(1, generator=generator).item()  # fingerprints the generator's seed/state
        record_calls.append({
            "instructions": list(instructions), "num_inference_steps": num_inference_steps,
            "decode_all": decode_all, "drawn": drawn,
        })
        return [SimpleNamespace(image=_tiny_image()) for _ in instructions]

    return rollout_fn


def _stub_rollout_with_mode(record_calls):
    """Like `_stub_rollout`, but also accepts/records `vae_roundtrip` --
    for `run_baseline_validation`, which always passes it explicitly.
    """
    def rollout_fn(pipe, image, instructions, *, num_inference_steps, generator, decode_all, vae_roundtrip):
        drawn = torch.rand(1, generator=generator).item()  # fingerprints the generator's seed/state
        record_calls.append({
            "instructions": list(instructions), "num_inference_steps": num_inference_steps,
            "decode_all": decode_all, "vae_roundtrip": vae_roundtrip, "drawn": drawn,
        })
        return [SimpleNamespace(image=_tiny_image()) for _ in instructions]

    return rollout_fn


def test_build_validation_dataset_accepts_any_nonempty_count():
    """No fixed example count is required -- `--validation-manifest` may
    contain however many examples it has (e.g. the 3-example, 10-edit
    "longer rollout" manifests used for drift diagnostics); only emptiness
    is rejected.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        assert m.build_validation_dataset(None, num_edits=2) is None

        for n in (1, 3, 4, 5, 10):
            subdir = tmp_path / f"n{n}"
            subdir.mkdir()
            manifest_path = _write_manifest(subdir, n)
            dataset = m.build_validation_dataset(str(manifest_path), num_edits=2)
            assert len(dataset) == n

        empty_dir = tmp_path / "n0"
        empty_dir.mkdir()
        manifest_path = _write_manifest(empty_dir, 0)
        try:
            m.build_validation_dataset(str(manifest_path), num_edits=2)
            raise AssertionError("expected ValueError for an empty validation manifest")
        except ValueError as exc:
            assert "no examples" in str(exc)


def test_build_validation_dataset_num_edits_independent_of_training_num_edits():
    """`--validation-num-edits` (falling back to `--num-edits` when unset)
    is a SEPARATE bound from training's `--num-edits`, and -- unlike
    training -- is not capped at 20: a validation manifest may use a longer
    chain (e.g. 25 edits) to look at drift/degradation behavior beyond the
    training scope (EDITING_DMD_DESIGN.md section 2's E<=20 bound is a
    training-time constraint, not an inference one).
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 3, num_edits=25)
        dataset = m.build_validation_dataset(str(manifest_path), num_edits=25)
        assert len(dataset) == 3
        assert all(len(dataset[i].instructions) == 25 for i in range(3))


def _write_manifest_with_missing_image(dir_path: Path, missing_index: int, n: int = 4, num_edits: int = 2) -> Path:
    """Like `_write_manifest`, but entry `missing_index` references an image
    that is never actually written to disk.
    """
    manifest_path = dir_path / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for i in range(n):
            if i == missing_index:
                image_name = "missing.png"
            else:
                image_path = dir_path / f"img{i}.png"
                PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(i, i, i)).save(image_path)
                image_name = image_path.name
            instructions = [f"entry{i}-instruction{j}" for j in range(num_edits)]
            f.write(json.dumps({"image": image_name, "instructions": instructions}) + "\n")
    return manifest_path


def test_build_validation_dataset_fails_on_missing_image_in_fourth_example():
    """A missing image anywhere in the 4 examples -- including the LAST one
    -- must fail inside `build_validation_dataset` itself (every example is
    accessed once, not just the first, unlike `build_dataset`).
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_missing_image(tmp_path, missing_index=3)
        try:
            m.build_validation_dataset(str(manifest_path), num_edits=2)
            raise AssertionError("expected FileNotFoundError")
        except FileNotFoundError:
            pass


def test_validation_manifest_missing_image_fails_before_cuda_and_model_loading():
    """Through `main()`, a bad validation manifest must fail before
    `_require_cuda`/`load_pipes` ever run -- not mid-training.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        train_dir = tmp_path / "train"
        train_dir.mkdir()
        train_manifest = _write_manifest(train_dir, 4)

        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest = _write_manifest_with_missing_image(val_dir, missing_index=3)

        output_dir = tmp_path / "out"

        require_cuda_calls = []
        load_pipes_calls = []
        original_require_cuda = m._require_cuda
        original_load_pipes = m.load_pipes
        m._require_cuda = lambda: require_cuda_calls.append(True)
        m.load_pipes = lambda *a, **k: load_pipes_calls.append(True)
        try:
            try:
                m.main([
                    "--manifest", str(train_manifest), "--output-dir", str(output_dir),
                    "--num-edits", "2", "--num-iterations", "1",
                    "--validation-manifest", str(val_manifest),
                ])
                raise AssertionError("expected FileNotFoundError")
            except FileNotFoundError:
                pass
        finally:
            m._require_cuda = original_require_cuda
            m.load_pipes = original_load_pipes

        assert require_cuda_calls == [], "_require_cuda must not run before the validation-manifest check fails"
        assert load_pipes_calls == [], "load_pipes must not run before the validation-manifest check fails"


def test_validation_callback_gated_on_milestone_and_generator_updated():
    """Only fires on iterations where `generator_updated` is True AND
    `generator_updates` is one of the configured milestones.
    """
    calls = []
    original_run_validation = m.run_validation
    m.run_validation = lambda *a, **k: calls.append((a, k))
    try:
        callback = m.make_validation_callback(
            generator_pipe=object(), validation_dataset=object(), milestones=[2, 5],
            output_dir="out",
        )
        callback(_make_entry(iteration=0, generator_updates=1, generator_updated=True))   # not a milestone
        callback(_make_entry(iteration=1, generator_updates=2, generator_updated=True))   # milestone -> fires
        callback(_make_entry(iteration=2, generator_updates=5, generator_updated=False))  # fake-only -> skipped
        callback(_make_entry(iteration=3, generator_updates=5, generator_updated=True))   # milestone -> fires
    finally:
        m.run_validation = original_run_validation

    assert len(calls) == 2
    # run_validation(generator_pipe, validation_dataset, generator_updates, output_dir, ...)
    assert calls[0][0][2] == 2 and calls[0][1]["iteration"] == 1
    assert calls[1][0][2] == 5 and calls[1][1]["iteration"] == 3


def test_validation_uses_fixed_per_example_seeds_recreated_every_call():
    """The same example index must draw an IDENTICAL value across two
    separate `run_validation` calls (different "validation points") -- the
    per-example generator is fixed and freshly recreated, never advanced.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        calls_a, calls_b = [], []
        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=tmp_path / "out1",
            iteration=0, rollout_fn=_stub_rollout(calls_a), device="cpu",
        )
        m.run_validation(
            generator_pipe, dataset, generator_updates=5, output_dir=tmp_path / "out2",
            iteration=10, rollout_fn=_stub_rollout(calls_b), device="cpu",
        )

    assert len(calls_a) == len(calls_b) == 4
    for a, b in zip(calls_a, calls_b, strict=True):
        assert a["drawn"] == b["drawn"]


def test_validation_does_not_touch_global_rng_state():
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        random_state_before = random.getstate()
        torch_state_before = torch.get_rng_state().clone()
        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=tmp_path / "out",
            iteration=0, rollout_fn=_stub_rollout([]), device="cpu",
        )
        assert random.getstate() == random_state_before
        assert torch.equal(torch.get_rng_state(), torch_state_before)


def test_validation_restores_generator_mode_after_success_and_failure():
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        modes_seen_during = []

        def observing_rollout_fn(pipe, image, instructions, *, num_inference_steps, generator, decode_all):
            modes_seen_during.append(pipe.transformer.training)
            return [SimpleNamespace(image=_tiny_image()) for _ in instructions]

        generator_pipe.transformer.train()
        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=tmp_path / "out",
            iteration=0, rollout_fn=observing_rollout_fn, device="cpu",
        )
        assert all(mode is False for mode in modes_seen_during), "must run in eval mode"
        assert generator_pipe.transformer.training is True, "must restore the PRIOR (train) mode"

        generator_pipe.transformer.eval()

        def failing_rollout_fn(*a, **k):
            raise RuntimeError("simulated rollout failure")

        try:
            m.run_validation(
                generator_pipe, dataset, generator_updates=2, output_dir=tmp_path / "out",
                iteration=1, rollout_fn=failing_rollout_fn, device="cpu",
            )
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert generator_pipe.transformer.training is False, "must restore the PRIOR (eval) mode even on failure"


def test_validation_output_paths_and_native_resolution_chain():
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=3)
        dataset = m.EditManifestDataset(manifest_path, num_edits=3)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=7, output_dir=output_dir,
            iteration=99, rollout_fn=_stub_rollout([]), device="cpu",
        )

        base = output_dir / "validation" / "generator_update_0007"
        for example in range(1, 5):
            example_dir = base / f"example_{example:02d}"
            assert (example_dir / "original.png").exists()
            for edit in range(1, 4):
                assert (example_dir / f"edit_{edit:02d}.png").exists()
            chain_path = example_dir / "chain.png"
            assert chain_path.exists()
            with PIL.Image.open(chain_path) as chain_img:
                # 1 original + 3 edits, native resolution -- no resizing
                assert chain_img.size == (IMAGE_SIZE * 4, IMAGE_SIZE)


def test_validation_wandb_uploads_only_chain_with_instruction_caption():
    generator_pipe, _, _ = _build_untrained_trio()
    run = _FakeWandbRun()
    stub_module = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        m.run_validation(
            generator_pipe, dataset, generator_updates=3, output_dir=tmp_path / "out",
            iteration=42, wandb_run=run, wandb_module=stub_module,
            rollout_fn=_stub_rollout([]), device="cpu",
        )

    assert len(run.log_calls) == 4  # one per example, chain.png only
    for i, (metrics, step) in enumerate(run.log_calls, start=1):
        assert step == 42, "must log at the SAME step as this iteration's scalar metrics"
        assert list(metrics.keys()) == [f"validation/example_{i:02d}"]
        logged_image = metrics[f"validation/example_{i:02d}"]
        assert isinstance(logged_image, _FakeWandbImage)
        expected_instructions = [f"entry{i - 1}-instruction{j}" for j in range(2)]
        assert logged_image.caption == " -> ".join(expected_instructions)


def test_validation_and_scalar_wandb_logs_share_the_same_step():
    """The combined callback's scalar log (from `make_wandb_callback`) and
    validation's image log (from `make_validation_callback`) must both use
    `step=entry.iteration` -- neither overwrites/drops the other in W&B.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    run = _FakeWandbRun()
    stub_module = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        scalar_callback = m.make_wandb_callback(run)
        validation_callback = m.make_validation_callback(
            generator_pipe, dataset, [1], tmp_path / "out",
            wandb_run=run, wandb_module=stub_module, rollout_fn=_stub_rollout([]), device="cpu",
        )
        combined = m._combine_callbacks(scalar_callback, validation_callback)
        combined(_make_entry(iteration=7, generator_updates=1, generator_updated=True))

    steps_logged = [step for _, step in run.log_calls]
    assert len(steps_logged) == 1 + 4  # 1 scalar call + 4 validation image calls
    assert all(step == 7 for step in steps_logged)


# --- preservation metrics tests ---------------------------------------------


def test_run_validation_preservation_only_for_noop_writes_jsonl_rows():
    """Only the "no-op" example's rows are written, one per edit index
    0..num_edits (0 = original vs. itself), with the expected columns.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    models = _fake_models()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_types(tmp_path, ["no-op", "cumulative"], num_edits=3)
        dataset = m.EditManifestDataset(manifest_path, num_edits=3)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=5, output_dir=output_dir,
            iteration=10, rollout_fn=_stub_rollout([]), device="cpu", preservation_models=models,
        )

        jsonl_path = output_dir / "validation" / "preservation_metrics.jsonl"
        rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]

    assert {row["example_index"] for row in rows} == {0}  # only example 0 ("no-op") -- example 1 excluded
    assert sorted(row["edit_index"] for row in rows) == [0, 1, 2, 3]
    for row in rows:
        assert row["generator_updates"] == 5
        assert row["iteration"] == 10
        assert set(row) == {
            "generator_updates", "iteration", "example_index", "edit_index",
            "clip_similarity", "lpips", "ssim",
        }


def test_run_validation_preservation_edit_zero_is_sanity_check():
    """Edit index 0 compares the original image against itself -- with
    `_fake_models()`'s deterministic stand-ins, that must read as
    (near-)perfect preservation on all three metrics.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    models = _fake_models()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_types(tmp_path, ["no-op"], num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=output_dir,
            iteration=0, rollout_fn=_stub_rollout([]), device="cpu", preservation_models=models,
        )
        rows = [
            json.loads(line)
            for line in (output_dir / "validation" / "preservation_metrics.jsonl").read_text().splitlines()
        ]

    edit_zero = next(row for row in rows if row["edit_index"] == 0)
    assert abs(edit_zero["clip_similarity"] - 1.0) < 1e-5
    assert edit_zero["lpips"] == 0.0
    assert abs(edit_zero["ssim"] - 1.0) < 1e-6


def test_run_validation_no_noop_examples_writes_no_preservation_output():
    """`preservation_models` given, but no manifest entry is "no-op" --
    must not write the JSONL file at all (not even empty) and must not add
    any `preservation/` key to W&B.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    models = _fake_models()
    run = _FakeWandbRun()
    stub_module = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_types(tmp_path, ["cumulative", "cycle"], num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=output_dir,
            iteration=0, wandb_run=run, wandb_module=stub_module,
            rollout_fn=_stub_rollout([]), device="cpu", preservation_models=models,
        )

    assert not (output_dir / "validation" / "preservation_metrics.jsonl").exists()
    for metrics, _step in run.log_calls:
        assert not any(key.startswith("preservation/") for key in metrics)


def test_run_validation_preservation_none_disables_feature_entirely():
    """Omitting `preservation_models` (the default) must behave exactly as
    before this feature existed, even against a manifest with a "no-op"
    entry.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_types(tmp_path, ["no-op"], num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=output_dir,
            iteration=0, rollout_fn=_stub_rollout([]), device="cpu",
        )

    assert not (output_dir / "validation" / "preservation_metrics.jsonl").exists()


def test_run_validation_preservation_wandb_merged_into_last_example_call_only():
    """No extra `wandb_run.log` call at the same step -- the preservation
    summary is merged into the LAST example's existing chain-image log
    call; every earlier call carries only its own `validation/example_XX`
    key.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    models = _fake_models()
    run = _FakeWandbRun()
    stub_module = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_types(tmp_path, ["no-op", "cumulative", "cycle"], num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=output_dir,
            iteration=3, wandb_run=run, wandb_module=stub_module,
            rollout_fn=_stub_rollout([]), device="cpu", preservation_models=models,
        )

    assert len(run.log_calls) == 3  # still exactly one call per example, no extra committed call
    for metrics, step in run.log_calls[:-1]:
        assert not any(key.startswith("preservation/") for key in metrics)
        assert step == 3

    last_metrics, last_step = run.log_calls[-1]
    assert last_step == 3
    assert last_metrics["validation/example_03"] is not None  # its own chain image is still present
    for edit_index in (0, 1, 2):
        for family in ("clip", "lpips", "ssim"):
            assert f"preservation/{family}/edit_{edit_index:02d}" in last_metrics
    for family in ("clip", "lpips", "ssim"):
        assert f"preservation/{family}/mean_over_edits" in last_metrics
        assert f"preservation/{family}/final_edit" in last_metrics


def test_run_validation_on_device_entered_once_per_call_not_per_example():
    """`preservation_models.on_device` wraps the WHOLE example loop, opened
    exactly once per `run_validation` call -- not once per example.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    models = _fake_models()
    enters = []
    original_on_device = models.on_device
    models.on_device = lambda device: (enters.append(device) or original_on_device(device))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest_with_types(tmp_path, ["no-op", "no-op", "cumulative"], num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)
        output_dir = tmp_path / "out"

        m.run_validation(
            generator_pipe, dataset, generator_updates=1, output_dir=output_dir,
            iteration=0, rollout_fn=_stub_rollout([]), device="cpu", preservation_models=models,
        )

    assert enters == ["cpu"]


# --- baseline (no-LoRA) validation tests ------------------------------------


def test_baseline_validation_requires_validation_manifest():
    args = _base_args(baseline_validation=True, validation_manifest=None)
    try:
        m.validate_args(args)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "baseline-validation" in str(exc) and "validation-manifest" in str(exc)


def test_baseline_validation_accepts_when_validation_manifest_given():
    args = _base_args(baseline_validation=True, validation_manifest="val.jsonl")
    m.validate_args(args)  # must not raise


def test_baseline_validation_runs_both_modes_for_every_example():
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        calls = []
        m.run_baseline_validation(
            generator_pipe, dataset, tmp_path / "out",
            rollout_fn=_stub_rollout_with_mode(calls), device="cpu",
        )

    assert len(calls) == 8  # 2 modes x 4 examples
    assert [c["vae_roundtrip"] for c in calls] == [False] * 4 + [True] * 4


def test_baseline_validation_output_paths_both_modes():
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=3)
        dataset = m.EditManifestDataset(manifest_path, num_edits=3)
        output_dir = tmp_path / "out"

        m.run_baseline_validation(
            generator_pipe, dataset, output_dir,
            rollout_fn=_stub_rollout_with_mode([]), device="cpu",
        )

        base = output_dir / "validation" / "baseline_no_lora"
        for mode in ("no_roundtrip", "vae_roundtrip"):
            for example in range(1, 5):
                example_dir = base / mode / f"example_{example:02d}"
                assert (example_dir / "original.png").exists()
                for edit in range(1, 4):
                    assert (example_dir / f"edit_{edit:02d}.png").exists()
                chain_path = example_dir / "chain.png"
                assert chain_path.exists()
                with PIL.Image.open(chain_path) as chain_img:
                    assert chain_img.size == (IMAGE_SIZE * 4, IMAGE_SIZE)


def test_baseline_validation_wandb_logs_both_modes_at_step_zero():
    generator_pipe, _, _ = _build_untrained_trio()
    run = _FakeWandbRun()
    stub_module = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        m.run_baseline_validation(
            generator_pipe, dataset, tmp_path / "out",
            wandb_run=run, wandb_module=stub_module,
            rollout_fn=_stub_rollout_with_mode([]), device="cpu",
        )

    assert len(run.log_calls) == 8  # 2 modes x 4 examples
    assert all(step == 0 for _, step in run.log_calls)
    keys = [next(iter(metrics)) for metrics, _ in run.log_calls]
    assert keys == [
        f"validation/baseline_no_lora/{mode}/example_{i:02d}"
        for mode in ("no_roundtrip", "vae_roundtrip") for i in range(1, 5)
    ]


def test_baseline_validation_uses_same_per_example_seed_across_both_modes():
    """The no-LoRA baseline's two modes must be driven by the SAME
    per-example seed, so any output difference between them reflects only
    the rollout path (roundtrip vs. not), never a different noise draw.
    """
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        calls = []
        m.run_baseline_validation(
            generator_pipe, dataset, tmp_path / "out",
            rollout_fn=_stub_rollout_with_mode(calls), device="cpu",
        )

    no_roundtrip_draws = [c["drawn"] for c in calls[:4]]
    vae_roundtrip_draws = [c["drawn"] for c in calls[4:]]
    assert no_roundtrip_draws == vae_roundtrip_draws


def test_baseline_validation_restores_generator_mode_after_success_and_failure():
    generator_pipe, _, _ = _build_untrained_trio()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)
        dataset = m.EditManifestDataset(manifest_path, num_edits=2)

        modes_seen_during = []

        def observing_rollout_fn(pipe, image, instructions, *, num_inference_steps, generator, decode_all,
                                  vae_roundtrip):
            modes_seen_during.append(pipe.transformer.training)
            return [SimpleNamespace(image=_tiny_image()) for _ in instructions]

        generator_pipe.transformer.train()
        m.run_baseline_validation(
            generator_pipe, dataset, tmp_path / "out", rollout_fn=observing_rollout_fn, device="cpu",
        )
        assert all(mode is False for mode in modes_seen_during), "must run in eval mode"
        assert generator_pipe.transformer.training is True, "must restore the PRIOR (train) mode"

        generator_pipe.transformer.eval()

        def failing_rollout_fn(*a, **k):
            raise RuntimeError("simulated rollout failure")

        try:
            m.run_baseline_validation(
                generator_pipe, dataset, tmp_path / "out", rollout_fn=failing_rollout_fn, device="cpu",
            )
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        assert generator_pipe.transformer.training is False, "must restore the PRIOR (eval) mode even on failure"


# --- full-flow orchestration tests -------------------------------------------


def _run_main_with_mocks(argv, num_iterations=None, wandb_stub=None, fail_run_training=False, main_fn=None):
    """Runs `main()` with model loading, the rollout generator, and the
    training loop replaced by spies -- `attach_lora`/`make_optimizers`/
    `save_checkpoint` still run for real against tiny fixtures.

    `wandb_stub`, if given, is forced as `maybe_start_wandb`'s `wandb_module`
    (real `maybe_start_wandb` logic still runs -- only the import is
    replaced, so "disabled" still short-circuits before touching the stub).
    `fail_run_training=True` makes the (mocked) training loop raise, to
    check `wandb.finish()` still runs on failure; any exception `main()`
    raises is captured in the result rather than propagated, so the caller
    can assert on it directly. `main_fn` (default `m.main`) lets an ablation
    entrypoint that reuses this module's `main` run under the same mocks.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_untrained_trio()
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        _set_stub_component(pipe, "vae", torch.nn.Linear(2, 2))
        _set_stub_component(pipe, "text_encoder", torch.nn.Linear(2, 2))

    load_pipes_calls = []

    def fake_load_pipes(generator_model, fake_score_model, real_score_model, device, dtype):
        load_pipes_calls.append((generator_model, fake_score_model, real_score_model, device, dtype))
        return generator_pipe, fake_score_pipe, real_score_pipe

    call_order = []

    baseline_validation_calls = []
    original_run_baseline_validation = m.run_baseline_validation

    def spy_run_baseline_validation(*args, **kwargs):
        call_order.append("run_baseline_validation")
        baseline_validation_calls.append((args, kwargs))
        # never runs the real rollout against these tiny/incompatible stub
        # components -- callers that need the real behavior test
        # run_baseline_validation directly (see the tests above this section)

    run_validation_calls = []

    def spy_run_validation(*args, **kwargs):
        call_order.append("run_validation")
        run_validation_calls.append((args, kwargs))
        # same reasoning as spy_run_baseline_validation above -- this only
        # matters here for the generator_updates=0 preservation baseline
        # main() may call directly; run_validation's own real behavior is
        # tested directly, not through main()

    load_preservation_models_calls = []

    def spy_load_preservation_models(*args, **kwargs):
        load_preservation_models_calls.append((args, kwargs))
        return object()  # never actually used -- run_validation is spied to a no-op above

    attach_lora_calls = []
    original_attach_lora = m.attach_lora

    def spy_attach_lora(transformer, settings):
        call_order.append("attach_lora")
        attach_lora_calls.append(settings)
        return original_attach_lora(transformer, settings)

    make_optimizers_calls = []
    original_make_optimizers = m.make_optimizers

    def spy_make_optimizers(*args, **kwargs):
        make_optimizers_calls.append(kwargs)
        return original_make_optimizers(*args, **kwargs)

    run_training_calls = []
    rng_at_training = []

    def fake_run_dataset_training_loop(*args, **kwargs):
        run_training_calls.append((args, kwargs))
        rng_at_training.append((random.getstate(), torch.get_rng_state(), kwargs["generator"].get_state()))
        if fail_run_training:
            raise RuntimeError("simulated training failure")
        return []

    rollout_gen_calls = []

    def fake_make_rollout_generator(seed, device="cuda"):
        rollout_gen_calls.append((seed, device))
        return torch.Generator(device="cpu").manual_seed(seed)

    originals = {
        "load_pipes": m.load_pipes, "attach_lora": m.attach_lora, "make_optimizers": m.make_optimizers,
        "run_dataset_training_loop": m.run_dataset_training_loop,
        "_make_rollout_generator": m._make_rollout_generator, "_require_cuda": m._require_cuda,
        "run_baseline_validation": m.run_baseline_validation,
        "run_validation": m.run_validation,
        "load_preservation_models": m.load_preservation_models,
    }
    m.load_pipes = fake_load_pipes
    m.attach_lora = spy_attach_lora
    m.make_optimizers = spy_make_optimizers
    m.run_dataset_training_loop = fake_run_dataset_training_loop
    m._make_rollout_generator = fake_make_rollout_generator
    m._require_cuda = lambda: None
    m.run_baseline_validation = spy_run_baseline_validation
    m.run_validation = spy_run_validation
    m.load_preservation_models = spy_load_preservation_models

    if wandb_stub is not None:
        original_maybe_start_wandb = m.maybe_start_wandb
        originals["maybe_start_wandb"] = original_maybe_start_wandb

        def patched_maybe_start_wandb(args, config, output_dir, wandb_module=None):
            return original_maybe_start_wandb(args, config, output_dir, wandb_module=wandb_stub)

        m.maybe_start_wandb = patched_maybe_start_wandb

    raised = None
    try:
        (main_fn or m.main)(argv)
    except Exception as exc:  # noqa: BLE001 -- captured for the caller to assert on
        raised = exc
    finally:
        for name, fn in originals.items():
            setattr(m, name, fn)

    return {
        "pipes": (generator_pipe, fake_score_pipe, real_score_pipe),
        "load_pipes_calls": load_pipes_calls,
        "attach_lora_calls": attach_lora_calls,
        "make_optimizers_calls": make_optimizers_calls,
        "run_training_calls": run_training_calls,
        "rng_at_training": rng_at_training,
        "rollout_gen_calls": rollout_gen_calls,
        "baseline_validation_calls": baseline_validation_calls,
        "run_validation_calls": run_validation_calls,
        "load_preservation_models_calls": load_preservation_models_calls,
        "call_order": call_order,
        "raised": raised,
    }


def test_full_flow_forwards_lora_optimizer_and_loop_arguments_correctly():
    """Confirms LoRA settings, explicit optimizer settings, and every
    dataset-loop schedule/seed/clipping/logging/checkpoint argument are
    forwarded from resolved CLI args -- and `config.json` records them.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            [
                "--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
                "--num-iterations", "3", "--lora-rank", "8", "--lora-alpha", "8",
                "--lora-dropout", "0.1", "--generator-lr", "1e-4", "--fake-score-lr", "5e-5",
                "--weight-decay", "0.02", "--generator-max-grad-norm", "1.5",
                "--fake-score-max-grad-norm", "2.5", "--data-seed", "7", "--rollout-seed", "9",
                "--fake-score-warmup-steps", "1", "--generator-update-every", "2", "--save-every", "2",
                "--real-guidance-scale", "4.0",
            ],
            num_iterations=3,
        )

        # LoRA settings
        assert len(result["attach_lora_calls"]) == 2
        for settings in result["attach_lora_calls"]:
            assert (settings.rank, settings.alpha, settings.dropout) == (8, 8, 0.1)

        # optimizer settings
        assert len(result["make_optimizers_calls"]) == 1
        opt_kwargs = result["make_optimizers_calls"][0]
        assert opt_kwargs["generator_lr"] == 1e-4
        assert opt_kwargs["fake_score_lr"] == 5e-5
        assert opt_kwargs["generator_betas"] == (0.0, 0.999)
        assert opt_kwargs["fake_score_betas"] == (0.0, 0.999)
        assert opt_kwargs["weight_decay"] == 0.02

        # dataset loop: schedule / seed / clipping / logging / checkpoint args
        assert len(result["run_training_calls"]) == 1
        args, kwargs = result["run_training_calls"][0]
        assert len(args) == 6  # generator/fake/real pipes, both optimizers, dataset
        assert kwargs["num_iterations"] == 3
        assert kwargs["data_seed"] == 7
        assert kwargs["fake_score_warmup_steps"] == 1
        assert kwargs["generator_update_every"] == 2
        assert kwargs["num_inference_steps"] == 4
        assert kwargs["generator_max_grad_norm"] == 1.5
        assert kwargs["fake_score_max_grad_norm"] == 2.5
        assert kwargs["real_guidance_scale"] == 4.0
        assert kwargs["save_every"] == 2
        assert kwargs["checkpoint_dir"] == output_dir / "checkpoints"
        assert kwargs["log_path"] == output_dir / "train_log.jsonl"
        assert kwargs["start_iteration"] == 0

        # rollout seed vs. data seed kept separate
        assert result["rollout_gen_calls"] == [(9, "cuda")]

        # config.json
        config = json.loads((output_dir / "config.json").read_text())
        assert config["num_iterations"] == 3
        assert config["lora_rank"] == 8
        assert config["generator_lr"] == 1e-4
        assert config["fake_score_lr"] == 5e-5
        assert config["data_seed"] == 7
        assert config["rollout_seed"] == 9
        assert config["real_guidance_scale"] == 4.0
        assert config["manifest"] == str(manifest_path)
        assert config["output_dir"] == str(output_dir)
        assert config["dtype"] == "torch.bfloat16"
        assert config["generator_betas"] == [0.0, 0.999]
        assert config["fake_score_betas"] == [0.0, 0.999]
        assert "git_commit" in config

        # final checkpoint saved at the last completed absolute iteration
        final_path = output_dir / "checkpoints" / "final.pt"
        assert final_path.exists()
        raw = torch.load(final_path, weights_only=False)
        assert raw["step"] == 2  # start_iteration=0 + num_iterations=3 - 1


def test_full_flow_forwards_the_rollout_ablation_flags():
    """--vae-roundtrip / --score-history / --student-refs reach the training loop (a dropped keyword would silently
    train the default), and the trainers with their own loops refuse them."""
    for extra, expected in ((["--vae-roundtrip"], {"vae_roundtrip": True, "score_history": "i0", "student_refs": "prev"}),
                            (["--score-history", "prev", "--student-refs", "anchor"],
                             {"vae_roundtrip": False, "score_history": "prev", "student_refs": "anchor"})):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = _write_manifest(tmp_path, 4)
            result = _run_main_with_mocks(
                ["--manifest", str(manifest_path), "--output-dir", str(tmp_path / "out"), "--num-edits", "2",
                 "--num-iterations", "3", *extra],
                num_iterations=3,
            )
            assert result["raised"] is None, result["raised"]
            (_, kwargs), = result["run_training_calls"]
            assert {k: kwargs[k] for k in expected} == expected, extra
            for flags in (["--vae-roundtrip"], ["--score-history", "prev"], ["--student-refs", "anchor"]):
                args = m.parse_args(["--manifest", "x", "--output-dir", "y", "--num-iterations", "3", *flags])
                try:
                    m.refuse_rollout_ablations(args, "trainer")
                except ValueError:
                    continue
                raise AssertionError(f"accepted {flags}")


def test_full_flow_num_iterations_zero_skips_final_checkpoint_explicitly():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir),
             "--num-edits", "2", "--num-iterations", "0"],
            num_iterations=0,
        )
        assert result["run_training_calls"][0][1]["num_iterations"] == 0
        assert not (output_dir / "checkpoints" / "final.pt").exists()


def test_full_flow_baseline_validation_flag_off_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest_path = _write_manifest(val_dir, 4)
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "1", "--validation-manifest", str(val_manifest_path)],
        )
        assert result["raised"] is None
        assert result["baseline_validation_calls"] == []


def test_full_flow_baseline_validation_flag_runs_before_attach_lora():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest_path = _write_manifest(val_dir, 4)
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "1", "--validation-manifest", str(val_manifest_path),
             "--baseline-validation"],
        )
        assert result["raised"] is None
        assert len(result["baseline_validation_calls"]) == 1
        assert result["call_order"].index("run_baseline_validation") < result["call_order"].index("attach_lora"), (
            "baseline validation must run BEFORE LoRA is attached, or it is not a true no-LoRA baseline"
        )

        args, kwargs = result["baseline_validation_calls"][0]
        generator_pipe = result["pipes"][0]
        assert args[0] is generator_pipe
        assert isinstance(args[1], m.EditManifestDataset)
        assert Path(args[2]) == output_dir


def test_full_flow_validation_num_edits_independent_of_training_num_edits():
    """`--validation-num-edits` (a longer chain, for drift diagnostics) must
    NOT be constrained by `--num-edits` (the training manifest's, capped at
    10) -- end to end through `main()`, not just at the `build_validation_dataset`
    unit level.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=2)  # training: 2 edits
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest_path = _write_manifest(val_dir, 3, num_edits=10)  # validation: 3 examples, 10 edits
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "1", "--validation-manifest", str(val_manifest_path),
             "--validation-num-edits", "10", "--baseline-validation"],
        )
        assert result["raised"] is None
        args, kwargs = result["baseline_validation_calls"][0]
        validation_dataset = args[1]
        assert len(validation_dataset) == 3
        assert all(len(validation_dataset[i].instructions) == 10 for i in range(3))


def test_full_flow_validation_num_edits_defaults_to_num_edits_when_omitted():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4, num_edits=3)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest_path = _write_manifest(val_dir, 4, num_edits=3)  # matches --num-edits, no override given
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "3",
             "--num-iterations", "1", "--validation-manifest", str(val_manifest_path),
             "--baseline-validation"],
        )
        assert result["raised"] is None
        args, kwargs = result["baseline_validation_calls"][0]
        validation_dataset = args[1]
        assert len(validation_dataset[0].instructions) == 3


# --- full-flow preservation metrics tests ------------------------------------


def test_full_flow_noop_examples_loads_preservation_models_and_runs_zero_baseline():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest_path = _write_manifest_with_types(val_dir, ["no-op", "cumulative"])
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "1", "--validation-manifest", str(val_manifest_path)],
        )
        assert result["raised"] is None
        assert len(result["load_preservation_models_calls"]) == 1
        assert len(result["run_validation_calls"]) == 1  # the generator_updates=0 baseline, only

        args, kwargs = result["run_validation_calls"][0]
        assert kwargs["generator_updates"] == 0
        assert kwargs["iteration"] == 0
        assert kwargs["preservation_models"] is not None
        assert isinstance(args[1], m.EditManifestDataset)

        # baseline runs against the zero-init-LoRA generator, i.e. AFTER attach_lora --
        # never before, unlike the separate no-LoRA --baseline-validation mechanism
        assert result["call_order"].index("run_validation") > result["call_order"].index("attach_lora")


def test_full_flow_no_noop_examples_skips_preservation_model_loading_and_zero_baseline():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        val_manifest_path = _write_manifest_with_types(val_dir, ["cumulative", "cycle"])
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "1", "--validation-manifest", str(val_manifest_path)],
        )
        assert result["raised"] is None
        assert result["load_preservation_models_calls"] == []
        assert result["run_validation_calls"] == []


def test_full_flow_no_validation_manifest_skips_preservation_entirely():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"

        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "1"],
        )
        assert result["raised"] is None
        assert result["load_preservation_models_calls"] == []
        assert result["run_validation_calls"] == []


# --- W&B tests (stub module -- no network) ----------------------------------


def test_wandb_disabled_performs_no_wandb_operations():
    """`--wandb-project` omitted -- the stub is never touched, even though
    `on_iteration_end` is still non-`None` (the milestone-checkpoint
    callback, unrelated to W&B, is always active by default).
    """
    stub = _FakeWandbModule(_FakeWandbRun())
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"
        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir),
             "--num-edits", "2", "--num-iterations", "2"],
            wandb_stub=stub,
        )
    assert result["raised"] is None
    assert stub.init_calls == []
    assert stub.finish_calls == 0
    # the callback present is the checkpoint one, not a W&B callback -- calling
    # it must never touch the stub.
    on_iteration_end = result["run_training_calls"][0][1]["on_iteration_end"]
    assert on_iteration_end is not None
    on_iteration_end(_make_entry(iteration=0, generator_updates=0, generator_updated=False))
    assert stub._run.log_calls == []


def test_wandb_enabled_initializes_with_correct_arguments():
    run = _FakeWandbRun()
    stub = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"
        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "2", "--wandb-project", "proj", "--wandb-entity", "ent",
             "--wandb-run-name", "run1", "--wandb-mode", "offline"],
            wandb_stub=stub,
        )
    assert result["raised"] is None
    assert len(stub.init_calls) == 1
    kwargs = stub.init_calls[0]
    assert kwargs["project"] == "proj"
    assert kwargs["entity"] == "ent"
    assert kwargs["name"] == "run1"
    assert kwargs["mode"] == "offline"
    assert kwargs["dir"] == str(output_dir)
    assert kwargs["config"]["num_iterations"] == 2  # the same resolved config written to config.json
    assert stub.finish_calls == 1
    assert result["run_training_calls"][0][1]["on_iteration_end"] is not None


def test_wandb_metrics_and_step_correct_and_generator_only_fields_omitted():
    """The callback passed to the (mocked) training loop logs the right
    scalar dict at `step=entry.iteration`, and omits `dmd_loss`/
    `generator_grad_norm`/`generator_lr` entirely (never as 0/None) on a
    fake-only iteration.
    """
    stub = _FakeWandbModule(_FakeWandbRun())
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"
        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "2", "--wandb-project", "proj"],
            wandb_stub=stub,
        )
    on_iteration_end = result["run_training_calls"][0][1]["on_iteration_end"]
    assert on_iteration_end is not None
    run = stub._run

    fake_only_entry = m.DatasetStepLogEntry(
        iteration=0, fake_score_updates=1, generator_updates=0, generator_updated=False,
        dmd_loss=None, fake_score_loss=1.5, generator_grad_norm=None, fake_score_grad_norm=0.5,
        generator_lr=2e-5, fake_score_lr=4e-6,
    )
    on_iteration_end(fake_only_entry)

    gen_entry = m.DatasetStepLogEntry(
        iteration=1, fake_score_updates=2, generator_updates=1, generator_updated=True,
        dmd_loss=0.3, fake_score_loss=1.2, generator_grad_norm=0.1, fake_score_grad_norm=0.4,
        generator_lr=2e-5, fake_score_lr=4e-6,
    )
    on_iteration_end(gen_entry)

    assert len(run.log_calls) == 2
    (metrics0, step0), (metrics1, step1) = run.log_calls
    assert step0 == 0 and step1 == 1

    for key in ("dmd_loss", "generator_grad_norm", "generator_lr"):
        assert key not in metrics0, f"{key} must be omitted (not 0/None) on a fake-only iteration"
    assert metrics0["iteration"] == 0
    assert metrics0["fake_score_updates"] == 1
    assert metrics0["generator_updates"] == 0
    assert metrics0["generator_updated"] == 0
    assert metrics0["fake_score_loss"] == 1.5
    assert metrics0["fake_score_grad_norm"] == 0.5
    assert metrics0["fake_score_lr"] == 4e-6
    assert "iteration_seconds" in metrics0

    assert metrics1["generator_updated"] == 1
    assert metrics1["dmd_loss"] == 0.3
    assert metrics1["generator_grad_norm"] == 0.1
    assert metrics1["generator_lr"] == 2e-5


def test_wandb_callback_excludes_setup_time_from_first_iteration_seconds():
    """`make_wandb_callback` must capture its timing baseline at its OWN
    construction (i.e. after model loading/LoRA/optimizer/rollout-generator
    setup, immediately before `run_training`) -- simulated setup time
    elapsed BEFORE construction must not leak into the first logged
    `iteration_seconds`.
    """
    clock = {"t": 0.0}

    def fake_time():
        return clock["t"]

    clock["t"] = 5.0  # simulated setup (model loading etc.) takes 5s, BEFORE construction
    run = _FakeWandbRun()
    callback = m.make_wandb_callback(run, time_fn=fake_time)  # baseline captured here: 5.0

    clock["t"] = 5.3  # the first training iteration itself takes 0.3s
    entry = m.DatasetStepLogEntry(
        iteration=0, fake_score_updates=1, generator_updates=0, generator_updated=False,
        dmd_loss=None, fake_score_loss=1.0, generator_grad_norm=None, fake_score_grad_norm=0.2,
        generator_lr=2e-5, fake_score_lr=4e-6,
    )
    callback(entry)

    metrics, step = run.log_calls[0]
    assert step == 0
    assert abs(metrics["iteration_seconds"] - 0.3) < 1e-9, (
        f"expected iteration_seconds ~0.3 (setup's 5s excluded), got {metrics['iteration_seconds']}"
    )


def test_wandb_finish_runs_after_success_and_after_simulated_failure():
    run_ok = _FakeWandbRun()
    stub_ok = _FakeWandbModule(run_ok)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"
        result_ok = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir),
             "--num-edits", "2", "--num-iterations", "2", "--wandb-project", "proj"],
            wandb_stub=stub_ok,
        )
    assert result_ok["raised"] is None
    assert stub_ok.finish_calls == 1

    run_fail = _FakeWandbRun()
    stub_fail = _FakeWandbModule(run_fail)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"
        result_fail = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir),
             "--num-edits", "2", "--num-iterations", "2", "--wandb-project", "proj"],
            wandb_stub=stub_fail, fail_run_training=True,
        )
    assert isinstance(result_fail["raised"], RuntimeError)
    assert stub_fail.finish_calls == 1


def test_wandb_and_generator_update_checkpoint_callbacks_both_run():
    """When W&B is enabled, the combined `on_iteration_end` still runs BOTH
    the W&B callback and the milestone-checkpoint callback for the same
    iteration -- neither silently drops the other.
    """
    run = _FakeWandbRun()
    stub = _FakeWandbModule(run)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        output_dir = tmp_path / "out"
        result = _run_main_with_mocks(
            ["--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
             "--num-iterations", "2", "--wandb-project", "proj", "--save-generator-updates", "1"],
            wandb_stub=stub,
        )
    on_iteration_end = result["run_training_calls"][0][1]["on_iteration_end"]
    assert on_iteration_end is not None

    on_iteration_end(_make_entry(iteration=4, generator_updates=1, generator_updated=True))

    assert len(run.log_calls) == 1  # W&B callback ran
    checkpoint_path = output_dir / "checkpoints" / "generator_update_0001.pt"  # checkpoint callback ran
    assert checkpoint_path.exists()
    raw = torch.load(checkpoint_path, weights_only=False)
    assert raw["step"] == 4


@contextlib.contextmanager
def _global_rng_preserved():
    """Restore Python's and torch's global RNG state afterwards, so a helper
    that reseeds them never makes another test depend on test order."""
    python_state, torch_state = random.getstate(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        torch.set_rng_state(torch_state)


def _write_resume_checkpoint(
    path: Path, step: int, lora_fill: float, *, run_state: dict | None = None, rename_generator_keys: bool = False,
    generator_lr: float = 2e-5, fake_score_lr: float = 4e-6, weight_decay: float = 0.01,
    stac_conditions: tuple[str, ...] | None = None, fake_stac_lr_mult: float = 20.0,
) -> None:
    """A real checkpoint for the harness's tiny trio: same LoRA settings
    (the CLI defaults) as `main()` builds, optimizers with the given
    hyperparameters, every LoRA parameter set to `lora_fill` so a successful
    load is observable, and one real optimizer step so there is optimizer
    state to restore. `stac_conditions` also attaches fake-score STAC tokens
    (their parameters filled with `lora_fill` too), as `--fake-stac-conditions`
    does."""
    generator_pipe, fake_score_pipe, real_score_pipe = _build_untrained_trio()
    for pipe in (generator_pipe, fake_score_pipe, real_score_pipe):
        _set_stub_component(pipe, "vae", torch.nn.Linear(2, 2))
        _set_stub_component(pipe, "text_encoder", torch.nn.Linear(2, 2))
    m.setup_trainability(generator_pipe, fake_score_pipe, real_score_pipe, m.LoraSettings(rank=16, alpha=16, dropout=0.0))
    if stac_conditions:
        from editing_dmd.stac_conditioning import attach_stac
        attach_stac(fake_score_pipe.transformer, list(stac_conditions))
    generator_optimizer, fake_score_optimizer = m.make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=generator_lr, fake_score_lr=fake_score_lr,
        generator_betas=m.GENERATOR_BETAS, fake_score_betas=m.FAKE_SCORE_BETAS, weight_decay=weight_decay,
        fake_stac_lr_mult=fake_stac_lr_mult,
    )
    for pipe, optimizer in ((generator_pipe, generator_optimizer), (fake_score_pipe, fake_score_optimizer)):
        for p in pipe.transformer.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        for pipe in (generator_pipe, fake_score_pipe):
            for name, param in pipe.transformer.named_parameters():
                if "lora_" in name or name.startswith("stac_conditioner."):
                    param.fill_(lora_fill)
    m.save_checkpoint(
        path, step, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer, run_state=run_state,
    )
    if rename_generator_keys:
        raw = torch.load(path, weights_only=False)
        raw["generator_lora_state_dict"] = {f"transformer.{k}": v for k, v in raw["generator_lora_state_dict"].items()}
        torch.save(raw, path)


def _run_state_for(argv: list[str], trainer: str = m.DEFAULT_TRAINER) -> dict:
    """The `run_state` the original run (`argv`) would have stored, RNG streams
    at an arbitrary, recognizable point."""
    with _global_rng_preserved():
        random.seed(321)
        torch.manual_seed(321)
        rollout_generator = torch.Generator(device="cpu").manual_seed(321)
        random.random(), torch.rand(1), torch.rand(1, generator=rollout_generator)
        args = m.parse_args(argv)
        return m.make_run_state_fn(
            args, rollout_generator, manifest_sha256=m._file_sha256(args.manifest), trainer=trainer,
        )()


def _resume_argv(manifest_path, output_dir, checkpoint_path, *extra) -> list[str]:
    return [
        "--manifest", str(manifest_path), "--output-dir", str(output_dir), "--num-edits", "2",
        "--num-iterations", "12", "--fake-score-warmup-steps", "1", "--generator-update-every", "2",
        "--resume-from", str(checkpoint_path), *extra,
    ]


def _expect_raised(result, *fragments: str) -> None:
    raised = result["raised"]
    assert isinstance(raised, ValueError), raised
    for fragment in fragments:
        assert fragment in str(raised), (fragment, str(raised))


def _write_original_config(run_dir: Path, argv: list[str], **extra) -> None:
    config = m.build_config(m.parse_args(argv), torch.bfloat16, m.GENERATOR_BETAS, m.FAKE_SCORE_BETAS)
    config.update(extra)
    m.save_config(run_dir, config)


def test_full_flow_resume_continues_from_checkpoint():
    """`--resume-from`: loads both LoRAs, starts the loop right after the
    checkpoint's step (the loop itself advances the draw order), runs the
    remaining iterations only, never repeats the generator_updates=0 baseline
    or re-renders a milestone unless asked, restores the checkpoint's random
    streams, records the resume in config.json, and stamps final.pt with the
    total run's last iteration and its own run_state."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        validation_manifest = _write_manifest_with_types(val_dir, ["no-op", "cumulative"], num_edits=2)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "generator_update_0003.pt"
        argv = _resume_argv(
            manifest_path, tmp_path / "out", checkpoint_path, "--validation-manifest", str(validation_manifest),
        )
        run_state = _run_state_for(argv)
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25, run_state=run_state)

        result = _run_main_with_mocks(argv)
        assert result["raised"] is None, result["raised"]

        _, kwargs = result["run_training_calls"][0]
        assert kwargs["start_iteration"] == 7
        assert kwargs["num_iterations"] == 5
        assert "data_draws_to_skip" not in kwargs  # derived by the loop from start_iteration
        assert callable(kwargs["checkpoint_run_state"])

        generator_pipe, fake_score_pipe, _ = result["pipes"]
        for pipe in (generator_pipe, fake_score_pipe):
            lora = [p for n, p in pipe.transformer.named_parameters() if "lora_" in n]
            assert lora and all(torch.all(p == 0.25) for p in lora)

        assert result["run_validation_calls"] == []  # no generator_updates=0 baseline, no resume check

        python_state, torch_state, rollout_state = result["rng_at_training"][0]
        assert python_state == run_state["rng"]["python_random"]
        assert torch.equal(torch_state, run_state["rng"]["torch_cpu"])
        assert torch.equal(rollout_state, run_state["rng"]["rollout_generator"])

        output_dir = tmp_path / "out"
        config = json.loads((output_dir / "config.json").read_text())
        assert config["trainer"] == "train_editing_dmd"
        assert config["resume_from"] == str(checkpoint_path)
        assert config["resume_start_iteration"] == 7
        assert config["resume_generator_updates"] == 3  # (6 - 1) // 2 + 1
        assert config["resume_reference"] == "checkpoint run_state"
        for key in ("resume_changes", "resume_mismatches_ignored", "resume_inherited", "resume_moved"):
            assert config[key] == {}, (key, config[key])
        assert config["resume_rng_restored"] is True
        final = torch.load(output_dir / "checkpoints" / "final.pt", weights_only=False)
        assert final["step"] == 11
        assert final["run_state"]["trainer"] == "train_editing_dmd"
        assert final["run_state"]["settings"]["fake_score_warmup_steps"] == 1
        assert final["run_state"]["manifest_sha256"] == m._file_sha256(manifest_path)
        assert set(final["run_state"]["rng"]) == {"python_random", "torch_cpu", "torch_cuda", "rollout_generator"}


def test_resume_keeps_the_checkpoints_optimizer_settings_unless_given():
    """Optimizer flags left off a resume take the checkpoint's values (a
    launcher that forgets `--generator-lr 4e-5` must not halve the LR); one
    given explicitly and different is a change, which must be named."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"

        def argv(out, *extra):
            return _resume_argv(manifest_path, tmp_path / out, checkpoint_path, *extra)

        _write_resume_checkpoint(
            checkpoint_path, step=6, lora_fill=0.25, run_state=_run_state_for(argv("out")),
            generator_lr=4e-5, fake_score_lr=8e-6, weight_decay=0.05,
        )

        result = _run_main_with_mocks(argv("out"))
        assert result["raised"] is None, result["raised"]
        args, _ = result["run_training_calls"][0]
        for optimizer, lr in ((args[3], 4e-5), (args[4], 8e-6)):
            assert [g["lr"] for g in optimizer.param_groups] == [lr]
            assert [g["weight_decay"] for g in optimizer.param_groups] == [0.05]
            assert optimizer.state and all("exp_avg" in st for st in optimizer.state.values())
        config = json.loads((tmp_path / "out" / "config.json").read_text())
        assert (config["generator_lr"], config["fake_score_lr"], config["weight_decay"]) == (4e-5, 8e-6, 0.05)
        assert config["resume_inherited"] == {"generator_lr": 4e-5, "fake_score_lr": 8e-6, "weight_decay": 0.05}

        result = _run_main_with_mocks(argv("out2", "--generator-lr", "6e-5"))
        _expect_raised(result, "generator_lr", "--resume-allow-change")

        result = _run_main_with_mocks(argv("out3", "--generator-lr", "6e-5", "--resume-allow-change", "generator-lr"))
        assert result["raised"] is None, result["raised"]
        args, _ = result["run_training_calls"][0]
        assert [g["lr"] for g in args[3].param_groups] == [6e-5]
        assert [g["lr"] for g in args[4].param_groups] == [8e-6]
        config = json.loads((tmp_path / "out3" / "config.json").read_text())
        assert config["resume_changes"] == {"generator_lr": {"original": 4e-5, "now": 6e-5}}
        assert config["generator_lr"] == 6e-5


def test_resume_restores_stac_tokens_and_keeps_their_learning_rate():
    """A STAC run's checkpoint carries the fake score's STAC tokens, which a
    resume restores; and the STAC param group keeps --fake-stac-lr-mult x the
    fake LR, rather than being reset to the plain fake LR like the LoRA group."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
        argv = _resume_argv(
            manifest_path, tmp_path / "out", checkpoint_path,
            "--fake-stac-conditions", "gen_step", "edit", "--fake-stac-lr-mult", "10",
        )
        _write_resume_checkpoint(
            checkpoint_path, step=6, lora_fill=0.25, run_state=_run_state_for(argv),
            generator_lr=4e-5, fake_score_lr=8e-6, stac_conditions=("gen_step", "edit"), fake_stac_lr_mult=10.0,
        )

        result = _run_main_with_mocks(argv)
        assert result["raised"] is None, result["raised"]
        args, _ = result["run_training_calls"][0]
        fake_lrs = [g["lr"] for g in args[4].param_groups]
        assert len(fake_lrs) == 2 and abs(fake_lrs[0] - 8e-6) < 1e-12 and abs(fake_lrs[1] - 8e-5) < 1e-12, fake_lrs
        _, fake_score_pipe, _ = result["pipes"]
        stac = fake_score_pipe.transformer.stac_conditioner
        assert all(torch.all(p == 0.25) for p in stac.parameters())


def test_resume_rejects_settings_that_differ_from_the_original_run():
    """A schedule mismatch would mislabel every generator-update count and
    skip the wrong number of draws: refused before any model loads, unless
    `--resume-ignore-mismatch`, which records what differed."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
        original = _resume_argv(manifest_path, tmp_path / "out", checkpoint_path)
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25, run_state=_run_state_for(original))
        # the resume forgets the schedule flags (defaults 5/5) and changes the data seed
        resumed = [
            "--manifest", str(manifest_path), "--output-dir", str(tmp_path / "out"), "--num-edits", "2",
            "--num-iterations", "12", "--data-seed", "3", "--resume-from", str(checkpoint_path),
        ]

        result = _run_main_with_mocks(resumed)
        _expect_raised(result, "fake_score_warmup_steps", "generator_update_every", "data_seed", "--resume-ignore-mismatch")
        assert result["load_pipes_calls"] == [] and result["run_training_calls"] == []

        result = _run_main_with_mocks(resumed + ["--resume-ignore-mismatch"])
        assert result["raised"] is None, result["raised"]
        ignored = json.loads((tmp_path / "out" / "config.json").read_text())["resume_mismatches_ignored"]
        assert ignored["fake_score_warmup_steps"] == {"original": 1, "now": 5}
        assert set(ignored) == {"fake_score_warmup_steps", "generator_update_every", "data_seed"}


def test_resume_checks_every_setting_not_just_a_list():
    """Every setting outside RESUME_MAY_CHANGE is checked -- a guided run
    resumed without `--real-guidance-scale` must not continue unguided, and
    a setting the original run predates is compared with its default -- and
    a deliberate change passes only when named."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
        guided = _resume_argv(manifest_path, tmp_path / "out", checkpoint_path, "--real-guidance-scale", "4.0")
        run_state = _run_state_for(guided)
        del run_state["settings"]["lora_dropout"]  # a run from before the flag existed
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25, run_state=run_state)

        plain = _resume_argv(manifest_path, tmp_path / "out", checkpoint_path)
        _expect_raised(_run_main_with_mocks(plain), "real_guidance_scale")
        _expect_raised(_run_main_with_mocks(guided + ["--lora-dropout", "0.1"]), "lora_dropout")

        result = _run_main_with_mocks(plain + ["--resume-allow-change", "real_guidance_scale"])
        assert result["raised"] is None, result["raised"]
        config = json.loads((tmp_path / "out" / "config.json").read_text())
        assert config["resume_changes"] == {"real_guidance_scale": {"original": 4.0, "now": 1.0}}


def test_resume_accepts_the_same_manifest_at_another_path_only():
    """The manifest is compared by content (its sha256 in run_state): a byte-
    identical copy elsewhere (another worktree) is the same data; an edited
    one is not."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
        _write_resume_checkpoint(
            checkpoint_path, step=6, lora_fill=0.25,
            run_state=_run_state_for(_resume_argv(manifest_path, tmp_path / "out", checkpoint_path)),
        )
        copy_dir = tmp_path / "worktree2"
        copy_dir.mkdir()
        for f in tmp_path.glob("img*.png"):
            (copy_dir / f.name).write_bytes(f.read_bytes())
        same = copy_dir / "manifest.jsonl"
        same.write_bytes(manifest_path.read_bytes())
        result = _run_main_with_mocks(_resume_argv(same, tmp_path / "out", checkpoint_path))
        assert result["raised"] is None, result["raised"]

        edited = copy_dir / "edited.jsonl"
        edited.write_text(manifest_path.read_text().replace("instruction1", "instructionX"))
        result = _run_main_with_mocks(_resume_argv(edited, tmp_path / "out2", checkpoint_path))
        _expect_raised(result, "manifest", "content differs")


def test_resume_of_an_older_checkpoint_checks_its_run_config_and_keeps_it():
    """A checkpoint saved before run_state existed is checked against the
    `config.json` of the run directory holding it; resuming into that same
    directory keeps the original config.json and writes the resume's beside
    it. Its random streams cannot be restored (recorded as such), and with
    no git record of the manifest its content is unknown -- a difference
    that has to be named."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        run_dir = tmp_path / "orig"
        checkpoint_path = run_dir / "checkpoints" / "generator_update_0003.pt"
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25)
        _write_original_config(run_dir, _resume_argv(manifest_path, run_dir, checkpoint_path)[:-2] + ["--data-seed", "3"])
        original_text = (run_dir / "config.json").read_text()

        result = _run_main_with_mocks(_resume_argv(manifest_path, run_dir, checkpoint_path))
        _expect_raised(result, "data_seed", "manifest", "not recorded", str(run_dir / "config.json"))

        result = _run_main_with_mocks(
            _resume_argv(manifest_path, run_dir, checkpoint_path, "--data-seed", "3", "--resume-allow-change", "manifest"),
        )
        assert result["raised"] is None, result["raised"]
        assert (run_dir / "config.json").read_text() == original_text
        resumed_config = json.loads((run_dir / "config_resume_000007.json").read_text())
        assert resumed_config["resume_reference"] == str(run_dir / "config.json")
        assert resumed_config["resume_rng_restored"] is False
        assert set(resumed_config["resume_changes"]) == {"manifest"}


def test_resume_reads_an_older_runs_manifest_from_git():
    """For a checkpoint without run_state, the manifest content the original
    run trained on is read from git at its config's `git_commit`: a manifest
    edited in place since then is a difference, an unchanged one is not."""
    import subprocess

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        repo.mkdir()
        manifest_path = _write_manifest(repo, 4)
        git("init", "-q")
        git("add", ".")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "manifest")
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        ).stdout.strip()
        run_dir = Path(tmp) / "orig"
        checkpoint_path = run_dir / "checkpoints" / "step_6.pt"
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25)
        _write_original_config(run_dir, _resume_argv(manifest_path, run_dir, checkpoint_path)[:-2], git_commit=commit)

        result = _run_main_with_mocks(_resume_argv(manifest_path, Path(tmp) / "out", checkpoint_path))
        assert result["raised"] is None, result["raised"]

        manifest_path.write_text(manifest_path.read_text().replace("instruction1", "instructionX"))
        result = _run_main_with_mocks(_resume_argv(manifest_path, Path(tmp) / "out2", checkpoint_path))
        _expect_raised(result, "manifest", "content differs")


def test_resume_reads_another_clones_manifest_from_this_checkout():
    """A run trained in another clone (the paper models) records a manifest path
    this checkout cannot read through git; its content at the recorded commit is
    then read from this checkout at the same repo-relative path, and only there."""
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        (repo / "manifests").mkdir(parents=True)
        manifest_path = _write_manifest(repo / "manifests", 4)
        for args in (("init", "-q"), ("add", "."), ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "m")):
            subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True).stdout.strip()
        elsewhere = f"/nonexistent/clone/manifests/{manifest_path.name}"
        assert m._manifest_difference(elsewhere, None, commit, str(manifest_path)) is None
        moved = f"/nonexistent/clone/other/{manifest_path.name}"
        assert m._manifest_difference(moved, None, commit, str(manifest_path))["note"] == "the original content is not recorded"
        manifest_path.write_text(manifest_path.read_text().replace("instruction1", "instructionX"))
        assert m._manifest_difference(elsewhere, None, commit, str(manifest_path))["note"] == "content differs"


def test_resume_finds_the_run_config_next_to_a_symlinked_checkpoint():
    """A checkpoint fetched with hf_hub_download is a symlink into the cache's
    blobs/: the run's config.json sits beside the link, not the blob."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        blob = tmp_path / "blobs" / "0a1b2c"
        blob.parent.mkdir()
        _write_resume_checkpoint(blob, step=6, lora_fill=0.25)
        run_dir = tmp_path / "snapshots" / "rev" / "run"
        checkpoint_path = run_dir / "checkpoints" / "step_6.pt"
        checkpoint_path.parent.mkdir(parents=True)
        checkpoint_path.symlink_to(blob)
        _write_original_config(run_dir, _resume_argv(manifest_path, run_dir, checkpoint_path)[:-2])

        result = _run_main_with_mocks(
            _resume_argv(manifest_path, tmp_path / "out", checkpoint_path, "--resume-allow-change", "manifest"),
        )
        assert result["raised"] is None, result["raised"]
        config = json.loads((tmp_path / "out" / "config.json").read_text())
        assert config["resume_reference"] == str(run_dir / "config.json")


def test_resume_without_any_record_needs_ignore_flag():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "loose" / "resume.pt"
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25)
        result = _run_main_with_mocks(_resume_argv(manifest_path, tmp_path / "out", checkpoint_path))
        _expect_raised(result, "no run_state", "--resume-ignore-mismatch")
        result = _run_main_with_mocks(
            _resume_argv(manifest_path, tmp_path / "out", checkpoint_path, "--resume-ignore-mismatch"),
        )
        assert result["raised"] is None, result["raised"]
        config = json.loads((tmp_path / "out" / "config.json").read_text())
        assert "unchecked" in config["resume_mismatches_ignored"]


def test_resume_rejects_a_checkpoint_whose_lora_keys_do_not_match():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
        argv = _resume_argv(manifest_path, tmp_path / "out", checkpoint_path)
        _write_resume_checkpoint(
            checkpoint_path, step=6, lora_fill=0.25, run_state=_run_state_for(argv), rename_generator_keys=True,
        )
        result = _run_main_with_mocks(argv)
        _expect_raised(result, "generator LoRA state dict does not match")
        assert result["run_training_calls"] == []


def test_resume_refuses_to_overwrite_results_past_the_checkpoint():
    """Resuming from an older checkpoint into a directory that already holds
    later checkpoints or milestones would overwrite them: refused, or with
    `--resume-move-later` moved (not deleted) into superseded_after_step_*/.
    Log rows past the checkpoint go with them."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        run_dir = tmp_path / "run"
        checkpoint_path = run_dir / "checkpoints" / "generator_update_0003.pt"
        argv = _resume_argv(manifest_path, run_dir, checkpoint_path)
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25, run_state=_run_state_for(argv))
        (run_dir / "checkpoints" / "generator_update_0002.pt").write_bytes(b"earlier")
        (run_dir / "checkpoints" / "generator_update_0005.pt").write_bytes(b"later")
        torch.save({"step": 11}, run_dir / "checkpoints" / "final.pt")
        for updates in (3, 5):
            (run_dir / "validation" / f"generator_update_{updates:04d}").mkdir(parents=True)
        (run_dir / "train_log.jsonl").write_text("".join(json.dumps({"iteration": i}) + "\n" for i in range(11)))
        rows = run_dir / "validation" / "preservation_metrics.jsonl"
        rows.write_text("".join(json.dumps({"generator_updates": u}) + "\n" for u in (0, 3, 5)))

        result = _run_main_with_mocks(argv)
        _expect_raised(result, "past this checkpoint", "--resume-move-later", "generator_update_0005")
        assert (run_dir / "checkpoints" / "generator_update_0005.pt").exists()

        result = _run_main_with_mocks(argv + ["--resume-move-later"])
        assert result["raised"] is None, result["raised"]
        aside = run_dir / "superseded_after_step_000006"
        assert (aside / "checkpoints" / "generator_update_0005.pt").read_bytes() == b"later"
        assert torch.load(aside / "checkpoints" / "final.pt", weights_only=False) == {"step": 11}
        assert (aside / "validation" / "generator_update_0005").is_dir()
        assert (run_dir / "checkpoints" / "generator_update_0002.pt").exists()
        assert (run_dir / "validation" / "generator_update_0003").is_dir()
        assert [json.loads(l)["iteration"] for l in (run_dir / "train_log.jsonl").read_text().splitlines()] == list(range(7))
        assert [json.loads(l)["iteration"] for l in (aside / "train_log.jsonl").read_text().splitlines()] == [7, 8, 9, 10]
        assert [json.loads(l)["generator_updates"] for l in rows.read_text().splitlines()] == [0, 3]
        moved = json.loads((run_dir / "config.json").read_text())["resume_moved"]
        assert moved["to"] == "superseded_after_step_000006"
        assert moved["rows"] == {"train_log.jsonl": 4, "validation/preservation_metrics.jsonl": 1}


def test_resume_sets_aside_log_rows_of_an_interrupted_continuation():
    """The usual preemption: no later checkpoint or milestone, just log rows
    the dead job wrote after its last checkpoint. Those move aside without
    any flag, so the resume does not log the same iterations twice."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        run_dir = tmp_path / "run"
        checkpoint_path = run_dir / "checkpoints" / "step_6.pt"
        argv = _resume_argv(manifest_path, run_dir, checkpoint_path)
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25, run_state=_run_state_for(argv))
        (run_dir / "train_log.jsonl").write_text("".join(json.dumps({"iteration": i}) + "\n" for i in range(9)))

        result = _run_main_with_mocks(argv)
        assert result["raised"] is None, result["raised"]
        assert len((run_dir / "train_log.jsonl").read_text().splitlines()) == 7
        assert len((run_dir / "superseded_after_step_000006" / "train_log.jsonl").read_text().splitlines()) == 2


def test_resume_renders_a_milestone_the_interrupted_run_left_unfinished():
    """A milestone checkpoint is saved before its validation runs: a job
    killed in between leaves validation/generator_update_NNNN partial. A
    resume into that run directory renders it there (not resume_check/)
    -- and leaves a finished one alone."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        validation_manifest = _write_manifest_with_types(val_dir, ["no-op"], num_edits=2)
        run_dir = tmp_path / "run"
        # warmup 1, every 2: iteration 5 is the update that reaches generator_updates=3
        checkpoint_path = run_dir / "checkpoints" / "generator_update_0003.pt"
        argv = _resume_argv(
            manifest_path, run_dir, checkpoint_path,
            "--validation-manifest", str(validation_manifest), "--validation-generator-updates", "3", "6",
        )
        _write_resume_checkpoint(checkpoint_path, step=5, lora_fill=0.25, run_state=_run_state_for(argv))
        example_dir = run_dir / "validation" / "generator_update_0003" / "example_01"
        example_dir.mkdir(parents=True)
        (example_dir / "edit_01.png").write_bytes(b"partial")

        result = _run_main_with_mocks(argv)
        assert result["raised"] is None, result["raised"]
        (args, kwargs), = result["run_validation_calls"]
        assert args[2] == 3 and args[3] == run_dir and kwargs["iteration"] == 5

        (example_dir / "edit_02.png").write_bytes(b"done")
        (run_dir / "validation" / "preservation_metrics.jsonl").write_text(json.dumps({"generator_updates": 3}) + "\n")
        (run_dir / "checkpoints" / "final.pt").unlink()  # the first resume's own final.pt, past this checkpoint
        result = _run_main_with_mocks(argv)
        assert result["raised"] is None, result["raised"]
        assert result["run_validation_calls"] == []


def test_resume_validation_uses_the_arms_own_rollout():
    """A --student-refs anchor model is validated with its own two-reference rollout, also when a resume finishes
    its interrupted milestone and under --resume-check-validation (not the default single-reference rollout)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        validation_manifest = _write_manifest_with_types(val_dir, ["no-op"], num_edits=2)
        run_dir = tmp_path / "run"
        checkpoint_path = run_dir / "checkpoints" / "generator_update_0003.pt"
        argv = _resume_argv(
            manifest_path, run_dir, checkpoint_path, "--student-refs", "anchor", "--resume-check-validation",
            "--validation-manifest", str(validation_manifest), "--validation-generator-updates", "3", "6",
        )
        _write_resume_checkpoint(checkpoint_path, step=5, lora_fill=0.25, run_state=_run_state_for(argv))
        example_dir = run_dir / "validation" / "generator_update_0003" / "example_01"
        example_dir.mkdir(parents=True)
        (example_dir / "edit_01.png").write_bytes(b"partial")

        result = _run_main_with_mocks(argv)
        assert result["raised"] is None, result["raised"]
        calls = result["run_validation_calls"]
        assert len(calls) == 2, calls  # the unfinished milestone + the resume check
        for _, kwargs in calls:
            assert kwargs["rollout_fn"].__qualname__.startswith("rollout_fn_for"), kwargs["rollout_fn"]


def test_resume_check_validation_is_opt_in_and_writes_aside():
    """`--resume-check-validation` re-renders the checkpoint's milestone
    under resume_check/ (never over the original run's validation/ or its
    preservation JSONL) -- and is skipped for a warm-up checkpoint, whose
    generator_updates=0 point is the original run's baseline."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        val_dir = tmp_path / "val"
        val_dir.mkdir()
        validation_manifest = _write_manifest_with_types(val_dir, ["no-op"], num_edits=2)
        extra = ("--validation-manifest", str(validation_manifest), "--resume-check-validation")
        for step, expected_updates in ((6, 3), (0, None)):
            checkpoint_path = tmp_path / f"orig{step}" / "checkpoints" / f"step_{step}.pt"
            output_dir = tmp_path / f"out{step}"
            argv = _resume_argv(manifest_path, output_dir, checkpoint_path, *extra)
            _write_resume_checkpoint(checkpoint_path, step=step, lora_fill=0.25, run_state=_run_state_for(argv))
            result = _run_main_with_mocks(argv)
            assert result["raised"] is None, result["raised"]
            calls = result["run_validation_calls"]
            if expected_updates is None:
                assert calls == [], calls
            else:
                (args, kwargs), = calls
                assert args[2] == expected_updates and args[3] == output_dir / "resume_check"
                assert kwargs["iteration"] == step


def test_resume_model_check_ignores_the_per_job_cache_root():
    """Launchers pass HF-cache snapshot paths under a per-job, node-local
    root: the same snapshot under another root (or as a bare repo id) is the
    same model; another org, model or revision is not, and neither is a
    local directory that merely shares the model's name."""
    a = "/tmp/models/111/hub/models--black-forest-labs--FLUX.2-klein-9B/snapshots/92196c8e"
    assert m._same_model(a, a.replace("/111/", "/222/"))
    assert m._same_model(a, "black-forest-labs/FLUX.2-klein-9B")
    assert not m._same_model(a, a.replace("FLUX.2-klein-9B", "FLUX.2-klein-base-9B"))
    assert not m._same_model(a, a.replace("92196c8e", "32773329"))
    assert not m._same_model(a, a.replace("black-forest-labs", "someone-else"))
    assert not m._same_model("black-forest-labs/FLUX.2-klein-9B", "black-forest-labs/FLUX.2-klein-4B")
    assert not m._same_model("/data/x/distilled/FLUX.2-klein-9B", "black-forest-labs/FLUX.2-klein-9B")
    assert m._same_model("/data/x/merged", "/data/x/merged/")


def test_explicit_settings_tell_given_flags_from_defaults():
    given = m.explicit_settings([
        "--manifest", "x", "--output-dir", "y", "--num-iterations", "3", "--generator-lr", "2e-5",
    ])
    assert {"manifest", "output_dir", "num_iterations", "generator_lr"} <= given
    assert "fake_score_lr" not in given and "weight_decay" not in given


def test_resume_from_must_exist_and_excludes_baseline_validation():
    args = m.parse_args(["--manifest", "x", "--output-dir", "y", "--num-iterations", "5", "--resume-from", "/nonexistent.pt"])
    try:
        m.validate_args(args)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "--resume-from" in str(exc)
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        args = m.parse_args([
            "--manifest", "x", "--output-dir", "y", "--num-iterations", "5", "--resume-from", f.name,
            "--baseline-validation", "--validation-manifest", "v",
        ])
        try:
            m.validate_args(args)
            raise AssertionError("expected ValueError")
        except ValueError as exc:
            assert "--resume-from" in str(exc)


def test_resume_only_flags_require_resume_from():
    base = ["--manifest", "x", "--output-dir", "y", "--num-iterations", "5"]
    for flags, name in (
        (["--resume-ignore-mismatch"], "--resume-ignore-mismatch"),
        (["--resume-move-later"], "--resume-move-later"),
        (["--resume-allow-change", "generator_lr"], "--resume-allow-change"),
        (["--resume-check-validation", "--validation-manifest", "v"], "--resume-check-validation"),
    ):
        args = m.parse_args(base + flags)
        try:
            m.validate_args(args)
            raise AssertionError(f"expected ValueError for {flags}")
        except ValueError as exc:
            assert name in str(exc)
    with tempfile.NamedTemporaryFile(suffix=".pt") as f:
        for flags, fragment in (
            (["--resume-check-validation"], "--validation-manifest"),
            (["--resume-allow-change", "not_a_setting"], "not_a_setting"),
            (["--resume-allow-change", "output_dir"], "output_dir"),  # may change anyway; naming it is a mistake
        ):
            args = m.parse_args(base + ["--resume-from", f.name] + flags)
            try:
                m.validate_args(args)
                raise AssertionError(f"expected ValueError for {flags}")
            except ValueError as exc:
                assert fragment in str(exc)
        m.validate_args(m.parse_args(base + ["--resume-from", f.name, "--resume-allow-change", "trainer", "generator-lr"]))


def test_resume_rejects_num_iterations_not_past_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 4)
        checkpoint_path = tmp_path / "resume.pt"
        _write_resume_checkpoint(checkpoint_path, step=6, lora_fill=0.25)
        result = _run_main_with_mocks(
            [
                "--manifest", str(manifest_path), "--output-dir", str(tmp_path / "out"), "--num-edits", "2",
                "--num-iterations", "7", "--resume-from", str(checkpoint_path),
            ],
        )
        _expect_raised(result, "--num-iterations")
        assert result["load_pipes_calls"] == [] and result["run_training_calls"] == []


def _run_main_real_loop(argv: list[str]) -> None:
    """`main()` with the REAL training loop on the tiny CPU trio: only model
    loading, CUDA, the rollout generator's device and the VAE/text-encoder
    freezing (the stubs have no real modules there) are replaced. Base
    weights are seeded, so two calls build identical models."""
    with _global_rng_preserved():
        torch.manual_seed(1234)
        pipes = _build_untrained_trio()

    def setup_lora_only(generator_pipe, fake_score_pipe, real_score_pipe, lora_settings):
        m.attach_lora(generator_pipe.transformer, lora_settings)
        m.attach_lora(fake_score_pipe.transformer, lora_settings)
        m.freeze_completely(real_score_pipe.transformer)
        generator_pipe.transformer.train()
        fake_score_pipe.transformer.train()
        real_score_pipe.transformer.eval()

    originals = {
        name: getattr(m, name) for name in ("load_pipes", "setup_trainability", "_make_rollout_generator", "_require_cuda")
    }
    m.load_pipes = lambda *a, **k: pipes
    m.setup_trainability = setup_lora_only
    m._make_rollout_generator = lambda seed, device="cuda": torch.Generator(device="cpu").manual_seed(seed)
    m._require_cuda = lambda: None
    try:
        with contextlib.redirect_stdout(io.StringIO()), _global_rng_preserved():
            m.main(argv)
    finally:
        for name, fn in originals.items():
            setattr(m, name, fn)


def test_resumed_run_matches_uninterrupted_run_exactly():
    """The whole resume contract, end to end on the real loop: training 0-5
    in one go, and training 0-5 resumed from the step-2 checkpoint, end in
    bit-identical LoRA weights and optimizer state, with identical losses
    for iterations 3-5 -- same draws, same random streams, same optimizer."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        manifest_path = _write_manifest(tmp_path, 3)
        flags = [
            "--manifest", str(manifest_path), "--num-edits", "2", "--num-iterations", "6",
            "--fake-score-warmup-steps", "1", "--generator-update-every", "2", "--save-every", "3",
            "--lora-rank", "2", "--lora-alpha", "2",
        ]
        _run_main_real_loop(flags + ["--output-dir", str(tmp_path / "full")])
        _run_main_real_loop(
            flags + ["--output-dir", str(tmp_path / "resumed"),
                     "--resume-from", str(tmp_path / "full" / "checkpoints" / "step_2.pt")],
        )

        full = torch.load(tmp_path / "full" / "checkpoints" / "final.pt", weights_only=False)
        resumed = torch.load(tmp_path / "resumed" / "checkpoints" / "final.pt", weights_only=False)
        assert full["step"] == resumed["step"] == 5
        for key in ("generator_lora_state_dict", "fake_score_lora_state_dict"):
            assert full[key].keys() == resumed[key].keys()
            for name in full[key]:
                assert torch.equal(full[key][name], resumed[key][name]), (key, name)
        for key in ("generator_optimizer_state_dict", "fake_score_optimizer_state_dict"):
            for index, state in full[key]["state"].items():
                for field in ("exp_avg", "exp_avg_sq"):
                    assert torch.equal(state[field], resumed[key]["state"][index][field]), (key, index, field)

        def losses(run):
            rows = [json.loads(l) for l in (tmp_path / run / "train_log.jsonl").read_text().splitlines()]
            return [(r["iteration"], r["fake_score_loss"], r["dmd_loss"]) for r in rows if r["iteration"] >= 3]

        assert losses("full") == losses("resumed")


def main() -> None:
    tests = [
        test_parser_defaults_match_spec,
        test_required_args_are_enforced,
        test_validate_args_accepts_defaults,
        test_validate_args_rejects_invalid_values_before_model_loading,
        test_build_dataset_rejects_empty_manifest,
        test_build_dataset_rejects_malformed_manifest,
        test_build_dataset_fails_clearly_on_missing_first_image,
        test_build_dataset_does_not_eagerly_load_every_image,
        test_load_pipes_shares_vae_and_text_encoder_when_ids_match,
        test_load_pipes_does_not_share_components_when_ids_differ,
        test_require_cuda_raises_clearly_when_unavailable,
        test_setup_trainability_sets_modes_and_freezes_vae_text_encoder,
        test_save_final_checkpoint_nonzero_iterations,
        test_save_final_checkpoint_zero_iterations_is_explicit_and_skips,
        test_generator_update_checkpoint_saves_correct_milestones_and_filenames,
        test_generator_update_checkpoint_never_saves_on_fake_only_iteration,
        test_generator_update_checkpoint_step_is_absolute_iteration_not_update_count,
        test_build_validation_dataset_accepts_any_nonempty_count,
        test_build_validation_dataset_num_edits_independent_of_training_num_edits,
        test_build_validation_dataset_fails_on_missing_image_in_fourth_example,
        test_validation_manifest_missing_image_fails_before_cuda_and_model_loading,
        test_validation_callback_gated_on_milestone_and_generator_updated,
        test_validation_uses_fixed_per_example_seeds_recreated_every_call,
        test_validation_does_not_touch_global_rng_state,
        test_validation_restores_generator_mode_after_success_and_failure,
        test_validation_output_paths_and_native_resolution_chain,
        test_validation_wandb_uploads_only_chain_with_instruction_caption,
        test_validation_and_scalar_wandb_logs_share_the_same_step,
        test_run_validation_preservation_only_for_noop_writes_jsonl_rows,
        test_run_validation_preservation_edit_zero_is_sanity_check,
        test_run_validation_no_noop_examples_writes_no_preservation_output,
        test_run_validation_preservation_none_disables_feature_entirely,
        test_run_validation_preservation_wandb_merged_into_last_example_call_only,
        test_run_validation_on_device_entered_once_per_call_not_per_example,
        test_baseline_validation_requires_validation_manifest,
        test_baseline_validation_accepts_when_validation_manifest_given,
        test_baseline_validation_runs_both_modes_for_every_example,
        test_baseline_validation_output_paths_both_modes,
        test_baseline_validation_wandb_logs_both_modes_at_step_zero,
        test_baseline_validation_uses_same_per_example_seed_across_both_modes,
        test_baseline_validation_restores_generator_mode_after_success_and_failure,
        test_full_flow_forwards_lora_optimizer_and_loop_arguments_correctly,
        test_full_flow_resume_continues_from_checkpoint,
        test_resume_keeps_the_checkpoints_optimizer_settings_unless_given,
        test_resume_rejects_settings_that_differ_from_the_original_run,
        test_resume_checks_every_setting_not_just_a_list,
        test_resume_accepts_the_same_manifest_at_another_path_only,
        test_resume_of_an_older_checkpoint_checks_its_run_config_and_keeps_it,
        test_resume_reads_an_older_runs_manifest_from_git,
        test_resume_finds_the_run_config_next_to_a_symlinked_checkpoint,
        test_resume_without_any_record_needs_ignore_flag,
        test_resume_rejects_a_checkpoint_whose_lora_keys_do_not_match,
        test_resume_refuses_to_overwrite_results_past_the_checkpoint,
        test_resume_sets_aside_log_rows_of_an_interrupted_continuation,
        test_resume_renders_a_milestone_the_interrupted_run_left_unfinished,
        test_resume_check_validation_is_opt_in_and_writes_aside,
        test_resume_model_check_ignores_the_per_job_cache_root,
        test_explicit_settings_tell_given_flags_from_defaults,
        test_resume_rejects_num_iterations_not_past_checkpoint,
        test_resume_from_must_exist_and_excludes_baseline_validation,
        test_resume_only_flags_require_resume_from,
        test_resumed_run_matches_uninterrupted_run_exactly,
        test_full_flow_num_iterations_zero_skips_final_checkpoint_explicitly,
        test_full_flow_baseline_validation_flag_off_by_default,
        test_full_flow_baseline_validation_flag_runs_before_attach_lora,
        test_full_flow_validation_num_edits_independent_of_training_num_edits,
        test_full_flow_validation_num_edits_defaults_to_num_edits_when_omitted,
        test_full_flow_noop_examples_loads_preservation_models_and_runs_zero_baseline,
        test_full_flow_no_noop_examples_skips_preservation_model_loading_and_zero_baseline,
        test_full_flow_no_validation_manifest_skips_preservation_entirely,
        test_wandb_disabled_performs_no_wandb_operations,
        test_wandb_enabled_initializes_with_correct_arguments,
        test_wandb_metrics_and_step_correct_and_generator_only_fields_omitted,
        test_wandb_callback_excludes_setup_time_from_first_iteration_seconds,
        test_wandb_finish_runs_after_success_and_after_simulated_failure,
        test_wandb_and_generator_update_checkpoint_callbacks_both_run,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
