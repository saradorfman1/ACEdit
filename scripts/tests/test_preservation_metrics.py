"""Lightweight, GPU-free diagnostics for `editing_dmd.preservation_metrics`.

No real CLIP/LPIPS checkpoints are downloaded or instantiated here -- every
test below builds `PreservationModels` from tiny fake stand-ins (a real
`torch.nn.Module` with one parameter, so `.to(device)`/`next(...parameters()
).device` behave exactly like the real thing, but with trivial, deterministic
"embeddings"/"distances"). `compute_ssim` is exercised for real (it is pure
numpy/skimage, no model, no download). The one test that touches the REAL
`openai/clip-vit-base-patch32` + LPIPS checkpoints
(`test_load_preservation_models_downloads_and_returns_real_models`) is
OPTIONAL and skipped unless `EDITING_DMD_RUN_REAL_MODEL_TESTS=1` is set in
the environment -- it is intentionally excluded from `main()`'s default
test list.

Run with: python scripts/tests/test_preservation_metrics.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import PIL.Image
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.preservation_metrics import (  # noqa: E402
    PreservationModels,
    compute_clip_similarity,
    compute_lpips,
    compute_preservation_metrics,
    compute_ssim,
    load_preservation_models,
)


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _solid_image(color: tuple[int, int, int], size=(16, 16)) -> PIL.Image.Image:
    return PIL.Image.new("RGB", size, color=color)


# --- fakes ------------------------------------------------------------------


_FAKE_CLIP_TARGET_SIZE = (8, 8)  # fixed, independent of input resolution -- mirrors real CLIPProcessor


class _FakeClipModel(torch.nn.Module):
    """Real `nn.Module` (so `.to(device)`/`next(...parameters()).device`
    work exactly like the real `CLIPModel`), but `get_image_features`
    returns a trivial deterministic 2-D "embedding" derived from each
    image's mean pixel value -- identical images therefore always yield
    identical embeddings (cosine similarity 1.0), no real CLIP weights
    involved.
    """

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def get_image_features(self, pixel_values: torch.Tensor) -> BaseModelOutputWithPooling:
        means = pixel_values.mean(dim=(1, 2, 3))
        embeddings = torch.stack([means, 1.0 - means], dim=-1)
        # Wrapped as the real CLIPModel wraps it -- a bare tensor here would
        # let a broken caller pass the suite and still fail against real CLIP.
        return BaseModelOutputWithPooling(
            last_hidden_state=pixel_values.flatten(2).transpose(1, 2),
            pooler_output=embeddings,
        )


class _FakeClipProcessor:
    """Mirrors real `CLIPProcessor`'s behavior of resizing every image to
    its OWN fixed size, independent of the input resolution -- so
    `compute_clip_similarity` never needs (and never asserts) matching
    input resolutions.
    """

    def __call__(self, images, return_tensors="pt"):
        assert return_tensors == "pt"
        arrays = [
            torch.from_numpy(
                np.asarray(image.resize(_FAKE_CLIP_TARGET_SIZE), dtype=np.float32) / 255.0
            ).permute(2, 0, 1)
            for image in images
        ]
        return {"pixel_values": torch.stack(arrays)}


class _FakeLpipsModel(torch.nn.Module):
    """Real `nn.Module` with one parameter; `forward` returns a trivial
    mean-absolute-difference "distance" (0 for identical inputs, > 0
    otherwise) instead of a real perceptual distance.
    """

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
        return (image_a - image_b).abs().mean().reshape(1, 1, 1, 1)


class _NoToProcessor(_FakeClipProcessor):
    """Like `_FakeClipProcessor`, but raises if `.to(...)` is ever called on
    it -- used to prove `PreservationModels.on_device` never touches the
    processor.
    """

    def to(self, *args, **kwargs):
        raise AssertionError("on_device must never call .to() on clip_processor")


def _fake_models(processor=None) -> PreservationModels:
    return PreservationModels(
        clip_model=_FakeClipModel(),
        clip_processor=processor if processor is not None else _FakeClipProcessor(),
        lpips_model=_FakeLpipsModel(),
    )


# --- compute_clip_similarity -------------------------------------------------


def test_clip_similarity_identical_images_is_one():
    models = _fake_models()
    image = _solid_image((100, 150, 200))
    similarity = compute_clip_similarity(models, image, image)
    assert abs(similarity - 1.0) < 1e-5


def test_clip_similarity_different_images_moves_away_from_one():
    models = _fake_models()
    similarity = compute_clip_similarity(models, _solid_image((0, 0, 0)), _solid_image((255, 255, 255)))
    assert similarity < 0.99


def test_clip_similarity_allows_mismatched_resolutions():
    """CLIP's own processor resizes each image independently -- no assert,
    no error, even for very different input resolutions.
    """
    models = _fake_models()
    similarity = compute_clip_similarity(
        models, _solid_image((10, 20, 30), size=(16, 16)), _solid_image((10, 20, 30), size=(64, 32))
    )
    assert abs(similarity - 1.0) < 1e-5


# --- compute_lpips ------------------------------------------------------------


def test_lpips_identical_images_is_zero():
    models = _fake_models()
    image = _solid_image((60, 70, 80))
    assert compute_lpips(models, image, image) == 0.0


def test_lpips_different_images_is_positive():
    models = _fake_models()
    distance = compute_lpips(models, _solid_image((0, 0, 0)), _solid_image((255, 255, 255)))
    assert distance > 0.0


def test_lpips_mismatched_resolution_raises():
    models = _fake_models()
    try:
        compute_lpips(models, _solid_image((0, 0, 0), size=(16, 16)), _solid_image((0, 0, 0), size=(32, 32)))
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "identical resolutions" in str(exc)


# --- compute_ssim (real skimage, no model) -----------------------------------


def test_ssim_identical_images_is_one():
    image = _solid_image((10, 20, 30))
    assert abs(compute_ssim(image, image) - 1.0) < 1e-6


def test_ssim_different_images_is_less_than_one():
    ssim = compute_ssim(_solid_image((0, 0, 0)), _solid_image((255, 255, 255)))
    assert ssim < 1.0


def test_ssim_mismatched_resolution_raises():
    try:
        compute_ssim(_solid_image((0, 0, 0), size=(16, 16)), _solid_image((0, 0, 0), size=(32, 32)))
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "identical resolutions" in str(exc)


# --- compute_preservation_metrics --------------------------------------------


def test_compute_preservation_metrics_identical_image_sanity_check():
    """The edit-0 sanity check this feature relies on: original vs. itself
    must read as (approximately) perfectly preserved on all three metrics.
    """
    models = _fake_models()
    image = _solid_image((123, 45, 67))
    metrics = compute_preservation_metrics(models, image, image)
    assert set(metrics) == {"clip_similarity", "lpips", "ssim"}
    assert abs(metrics["clip_similarity"] - 1.0) < 1e-5
    assert metrics["lpips"] == 0.0
    assert abs(metrics["ssim"] - 1.0) < 1e-6


# --- PreservationModels.on_device --------------------------------------------


def test_on_device_moves_only_clip_and_lpips_models_not_processor():
    models = _fake_models(processor=_NoToProcessor())
    with models.on_device("cpu"):
        assert next(models.clip_model.parameters()).device == torch.device("cpu")
        assert next(models.lpips_model.parameters()).device == torch.device("cpu")
    # no AssertionError from _NoToProcessor.to() means the processor was never touched


def test_on_device_restores_cpu_after_exception():
    models = _fake_models()
    try:
        with models.on_device("cpu"):
            raise RuntimeError("simulated failure during preservation computation")
        raise AssertionError("expected RuntimeError to propagate")
    except RuntimeError:
        pass
    assert next(models.clip_model.parameters()).device == torch.device("cpu")
    assert next(models.lpips_model.parameters()).device == torch.device("cpu")


def test_on_device_does_not_call_empty_cache():
    """`on_device` must not call `torch.cuda.empty_cache()` -- patch it to
    raise if invoked, then exercise a normal (non-CUDA) on_device cycle.
    """
    models = _fake_models()
    original_empty_cache = torch.cuda.empty_cache

    def _forbidden():
        raise AssertionError("on_device must never call torch.cuda.empty_cache()")

    torch.cuda.empty_cache = _forbidden
    try:
        with models.on_device("cpu"):
            pass
    finally:
        torch.cuda.empty_cache = original_empty_cache


# --- optional real-checkpoint integration test (skipped by default) --------


def test_load_preservation_models_downloads_and_returns_real_models():
    """Loads the REAL `openai/clip-vit-base-patch32` + LPIPS(alex)
    checkpoints -- network access and the `lpips` package required.
    Deliberately NOT in `main()`'s default list; run manually with
    `EDITING_DMD_RUN_REAL_MODEL_TESTS=1 python scripts/tests/test_preservation_metrics.py --real`.
    """
    models = load_preservation_models()
    # Real LPIPS(alex) pools 16x16 down to nothing by its third max-pool; it
    # needs >= ~32px, so use 64x64 rather than the fakes' 16x16 default.
    image = _solid_image((100, 120, 140), size=(64, 64))
    metrics = compute_preservation_metrics(models, image, image)
    assert abs(metrics["clip_similarity"] - 1.0) < 1e-3
    assert metrics["lpips"] < 1e-3
    assert abs(metrics["ssim"] - 1.0) < 1e-6


def main() -> None:
    tests = [
        test_clip_similarity_identical_images_is_one,
        test_clip_similarity_different_images_moves_away_from_one,
        test_clip_similarity_allows_mismatched_resolutions,
        test_lpips_identical_images_is_zero,
        test_lpips_different_images_is_positive,
        test_lpips_mismatched_resolution_raises,
        test_ssim_identical_images_is_one,
        test_ssim_different_images_is_less_than_one,
        test_ssim_mismatched_resolution_raises,
        test_compute_preservation_metrics_identical_image_sanity_check,
        test_on_device_moves_only_clip_and_lpips_models_not_processor,
        test_on_device_restores_cpu_after_exception,
        test_on_device_does_not_call_empty_cache,
    ]
    if "--real" in sys.argv or os.environ.get("EDITING_DMD_RUN_REAL_MODEL_TESTS") == "1":
        tests.append(test_load_preservation_models_downloads_and_returns_real_models)
    else:
        print("SKIP: test_load_preservation_models_downloads_and_returns_real_models "
              "(set EDITING_DMD_RUN_REAL_MODEL_TESTS=1 or pass --real to run it)")

    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
