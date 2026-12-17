"""Preservation metrics for "no-op" validation examples (manifest entries
whose instructions are all "keep the image exactly as it is" -- see
`editing_dmd.dataset.VALID_ENTRY_TYPES`): how close each edit-chain step's
decoded image stays to the ORIGINAL image, via CLIP image-image cosine
similarity, LPIPS perceptual distance, and SSIM structural similarity.

Not wired into any rollout or training logic here -- this module only
computes metrics between two already-decoded PIL images. Callers (currently
`scripts/train_editing_dmd.py::run_validation`) decide which examples/edit
steps to compare and what to do with the results.

Model loading is INTENTIONALLY separate from computation
(`load_preservation_models` vs. `compute_*`) so a caller can load once,
lazily -- only when the validation set actually contains a "no-op" example
-- and keep the weights on CPU except for the brief window an on-device
context (`PreservationModels.on_device`) is open, rather than permanently
consuming training GPU memory.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import PIL.Image
import torch
from skimage.metrics import structural_similarity

DEFAULT_CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"
DEFAULT_LPIPS_NET = "alex"


@dataclass
class PreservationModels:
    """Holds the loaded CLIP model/processor and LPIPS net. `clip_model` and
    `lpips_model` are real `torch.nn.Module`s and are the only pieces
    `on_device` ever moves; `clip_processor` does CPU-side
    resize/crop/normalize only and is never moved to `device` -- it hands
    `compute_clip_similarity` plain tensors that are moved explicitly.
    """

    clip_model: torch.nn.Module
    clip_processor: object
    lpips_model: torch.nn.Module

    @contextlib.contextmanager
    def on_device(self, device: str):
        """Move `clip_model`/`lpips_model` (only) to `device` for the
        duration of the `with` block, and back to CPU afterward -- including
        when the block raises. Does NOT call `torch.cuda.empty_cache()`
        (that has process-wide performance effects); moving parameters off
        the GPU is sufficient for this module's "don't permanently occupy
        training GPU memory" goal.
        """
        self.clip_model.to(device)
        self.lpips_model.to(device)
        try:
            yield self
        finally:
            self.clip_model.to("cpu")
            self.lpips_model.to("cpu")


def load_preservation_models(
    clip_checkpoint: str = DEFAULT_CLIP_CHECKPOINT,
    lpips_net: str = DEFAULT_LPIPS_NET,
) -> PreservationModels:
    """Load CLIP (`transformers`) and LPIPS (`lpips`) onto CPU, in eval mode,
    with gradients disabled. Callers should call this AT MOST ONCE per
    process, lazily, only when preservation metrics will actually be
    computed (i.e. the validation set contains a "no-op" example) -- never
    unconditionally at import time or per validation point.
    """
    import lpips as lpips_package
    from transformers import CLIPModel, CLIPProcessor

    clip_model = CLIPModel.from_pretrained(clip_checkpoint)
    clip_model.eval()
    clip_model.requires_grad_(False)
    clip_processor = CLIPProcessor.from_pretrained(clip_checkpoint)

    lpips_model = lpips_package.LPIPS(net=lpips_net)
    lpips_model.eval()
    lpips_model.requires_grad_(False)

    return PreservationModels(clip_model=clip_model, clip_processor=clip_processor, lpips_model=lpips_model)


def compute_clip_similarity(models: PreservationModels, image_a: PIL.Image.Image, image_b: PIL.Image.Image) -> float:
    """Cosine similarity between CLIP image embeddings of `image_a` and
    `image_b`. Each image is preprocessed independently by
    `models.clip_processor` (its own resize/crop/normalize) -- `image_a` and
    `image_b` are NOT required to share a resolution. Both embeddings are
    L2-normalized before the dot product, so the result is a true cosine
    similarity in [-1, 1] (in practice close to [0, 1] for photographic
    images).
    """
    device = next(models.clip_model.parameters()).device
    inputs = models.clip_processor(images=[image_a.convert("RGB"), image_b.convert("RGB")], return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        # transformers >= 5 returns a BaseModelOutputWithPooling, not a tensor;
        # the projected embedding is in `.pooler_output`.
        outputs = models.clip_model.get_image_features(**inputs)
        features = outputs.pooler_output
        features = features / features.norm(dim=-1, keepdim=True)
        similarity = (features[0] @ features[1]).item()
    return similarity


def _to_lpips_tensor(image: PIL.Image.Image, device: torch.device) -> torch.Tensor:
    """RGB PIL image -> `(1, 3, H, W)` float tensor in [-1, 1], LPIPS's
    documented input convention.
    """
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def compute_lpips(models: PreservationModels, image_a: PIL.Image.Image, image_b: PIL.Image.Image) -> float:
    """LPIPS perceptual distance between `image_a` and `image_b` -- lower
    means more similar/preserved. Requires identical resolutions (a hard
    `ValueError`, never a silent resize): LPIPS is a convolutional
    perceptual metric, not resolution-independent like CLIP's own
    preprocessing.
    """
    if image_a.size != image_b.size:
        raise ValueError(f"compute_lpips requires identical resolutions, got {image_a.size} vs {image_b.size}")
    device = next(models.lpips_model.parameters()).device
    tensor_a = _to_lpips_tensor(image_a, device)
    tensor_b = _to_lpips_tensor(image_b, device)
    with torch.inference_mode():
        distance = models.lpips_model(tensor_a, tensor_b)
    return distance.item()


def compute_ssim(image_a: PIL.Image.Image, image_b: PIL.Image.Image) -> float:
    """Structural similarity between `image_a` and `image_b` -- higher means
    more similar/preserved, 1.0 for identical images. Requires identical
    resolutions (a hard `ValueError`, never a silent resize). RGB float
    arrays in [0, 1], `data_range=1.0`, `channel_axis=-1` (skimage's
    multichannel convention) -- no torch/CUDA involved.
    """
    if image_a.size != image_b.size:
        raise ValueError(f"compute_ssim requires identical resolutions, got {image_a.size} vs {image_b.size}")
    array_a = np.asarray(image_a.convert("RGB"), dtype=np.float32) / 255.0
    array_b = np.asarray(image_b.convert("RGB"), dtype=np.float32) / 255.0
    return float(structural_similarity(array_a, array_b, data_range=1.0, channel_axis=-1))


def compute_preservation_metrics(
    models: PreservationModels, original: PIL.Image.Image, edited: PIL.Image.Image,
) -> dict[str, float]:
    """All three metrics between `original` and `edited`, as a single dict:
    `{"clip_similarity": ..., "lpips": ..., "ssim": ...}`.
    """
    return {
        "clip_similarity": compute_clip_similarity(models, original, edited),
        "lpips": compute_lpips(models, original, edited),
        "ssim": compute_ssim(original, edited),
    }
