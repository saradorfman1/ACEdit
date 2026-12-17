"""Replace Qwen-VL's vision patch-embedding Conv3d with the equivalent matmul.

The patch embedding is `nn.Conv3d(C, D, kernel=stride=(T, P, P))` applied to
input that is already cut into non-overlapping patches, so it is exactly a
linear layer over the flattened (C, T, P, P) patch. On torch 2.9 the bf16
Conv3d dispatches to `aten::slow_conv_dilated3d` (no cuDNN), which issues
millions of tiny fill/copy kernels: ~10 s per Fibo 2.0 prompt encode on a
B200 (measured), ~90% of a whole 4-step edit. The matmul gives the same
result in milliseconds.

`apply()` patches the classes in place (idempotent). Weights are untouched,
so checkpoints and LoRA are unaffected.
"""

from __future__ import annotations

import importlib

import torch
import torch.nn.functional as F

_CLASSES = (
    ("transformers.models.qwen3_vl.modeling_qwen3_vl", "Qwen3VLVisionPatchEmbed"),  # Fibo 2.0 text encoder
    ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5VisionPatchEmbed"),  # Qwen3.5 upsampler
)


def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.proj.weight
    patches = hidden_states.reshape(-1, weight[0].numel()).to(weight.dtype)
    return F.linear(patches, weight.reshape(weight.shape[0], -1), self.proj.bias)


def apply() -> list[str]:
    patched = []
    for module_name, class_name in _CLASSES:
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError):
            continue
        if cls.forward is not _forward:
            cls.forward = _forward
        patched.append(class_name)
    return patched
