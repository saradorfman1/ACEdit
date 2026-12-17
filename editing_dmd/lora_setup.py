"""LoRA setup for FLUX.2 Klein multi-edit DMD (EDITING_DMD_DESIGN.md section
3; section 12, stage 9, LoRA-only slice).

Implements ONLY attaching/freezing LoRA adapters on a `Flux2Transformer2DModel`:

    generator   (black-forest-labs/FLUX.2-klein-4B)      -- frozen base + trainable LoRA
    fake_score  (black-forest-labs/FLUX.2-klein-base-4B) -- frozen base + trainable LoRA
    real_score  (black-forest-labs/FLUX.2-klein-base-4B) -- fully frozen, no LoRA

Explicitly OUT OF SCOPE here (EDITING_DMD_DESIGN.md section 12, stage 9):
optimizers, LR schedulers, EMA, checkpoint saving/loading, alternating
generator/fake-score update steps, and the training loop itself. This module
only changes which parameters are trainable; it does not construct any
optimizer or run any training step.

Target-module selection is grounded against two things read directly, not
guessed:

  1. The actual `Flux2Transformer2DModel` module names
     (`diffusers/models/transformers/transformer_flux2.py`, as installed in
     this repo's `.venv`): dual-stream blocks (`self.transformer_blocks`, a
     `Flux2TransformerBlock` per layer) use `Flux2Attention`, whose
     `to_q`/`to_k`/`to_v` are plain `nn.Linear` and whose `to_out` is an
     `nn.ModuleList` (`to_out[0]` = Linear, `to_out[1]` = Dropout) --
     matching diffusers' shared Flux.1-style attention naming convention.
     Single-stream blocks (`self.single_transformer_blocks`, a
     `Flux2SingleTransformerBlock` per layer) use `Flux2ParallelSelfAttention`
     instead, whose fused QKV+MLP-in projection is `to_qkv_mlp_proj` and
     whose output projection `to_out` is a PLAIN `nn.Linear` -- NOT a
     ModuleList, so it needs its own explicit target string (a bare "to_out"
     or "to_out.0" target does not match a plain-Linear "to_out" the way
     PEFT's suffix matching works).

  2. The official FLUX.2 Klein LoRA training example
     (`diffusers/examples/dreambooth/train_dreambooth_lora_flux2_klein.py`'s
     default `target_modules`, fetched from the `huggingface/diffusers` repo
     and read in full): `["to_k", "to_q", "to_v", "to_out.0",
     "to_qkv_mlp_proj"] + [f"single_transformer_blocks.{i}.attn.to_out" for i
     in range(24)]` -- i.e. train every dual-stream attention projection,
     the single-stream fused projection, AND each single-stream block's
     output projection individually (since "to_out.0" alone cannot reach it).

     The hardcoded `range(24)` in that example does NOT match either
     checkpoint actually used here: `black-forest-labs/FLUX.2-klein-4B`'s and
     `black-forest-labs/FLUX.2-klein-base-4B`'s `transformer/config.json`
     (fetched directly, not assumed) both report `num_single_layers=20` (and
     `num_layers=5` dual-stream layers), not 24. `default_lora_target_modules`
     below therefore reads `transformer.config.num_single_layers` at call
     time instead of hardcoding any block count, so it is correct for
     whatever depth the given transformer actually has -- including these
     two checkpoints' real 20 single-stream layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from peft import LoraConfig


def default_lora_target_modules(transformer: torch.nn.Module) -> list[str]:
    """FLUX.2 Klein's LoRA target-module list for `transformer`'s actual
    depth (see module docstring for the exact grounding). Dual-stream
    attention projections + the single-stream fused projection are matched
    by suffix across every layer automatically; each single-stream block's
    plain-`nn.Linear` output projection is listed individually because a
    bare "to_out"/"to_out.0" suffix does not reach it.
    """
    if type(transformer).__name__ == "BriaFibo2Transformer2DModel":
        from editing_dmd.fibo_editor import FIBO_LORA_TARGET_MODULES

        return list(FIBO_LORA_TARGET_MODULES)
    num_single_layers = transformer.config.num_single_layers
    return ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"] + [
        f"single_transformer_blocks.{i}.attn.to_out" for i in range(num_single_layers)
    ]


@dataclass
class LoraSettings:
    """Explicit, simple initial LoRA configuration (EDITING_DMD_DESIGN.md
    section 3): same rank for generator and fake_score, no DoRA or other
    PEFT variants.
    """

    rank: int = 4
    alpha: int = 4
    dropout: float = 0.0
    target_modules: list[str] | None = field(default=None)  # None -> default_lora_target_modules(transformer)


DEFAULT_LORA_SETTINGS = LoraSettings()


def attach_lora(
    transformer: torch.nn.Module,
    settings: LoraSettings = DEFAULT_LORA_SETTINGS,
) -> LoraConfig:
    """Freeze `transformer`'s base weights, then attach a trainable LoRA
    adapter (EDITING_DMD_DESIGN.md section 3: generator/fake_score are
    "trained with LoRA" over frozen base weights).

    Mirrors the official FLUX.2 Klein LoRA training example's own two-step
    pattern: freeze everything first, then `transformer.add_adapter(
    LoraConfig(...))` -- PEFT's `add_adapter` inserts new LoRA parameters
    with `requires_grad=True` by construction and leaves every pre-existing
    (base) parameter's `requires_grad` exactly as already set, so freezing
    first is what makes only the LoRA parameters trainable afterward.
    """
    target_modules = settings.target_modules
    if target_modules is None:
        target_modules = default_lora_target_modules(transformer)

    transformer.requires_grad_(False)

    lora_config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    transformer.add_adapter(lora_config)
    return lora_config


def freeze_completely(transformer: torch.nn.Module) -> None:
    """Freeze every parameter, no LoRA (EDITING_DMD_DESIGN.md section 3:
    real_score is "completely frozen").
    """
    transformer.requires_grad_(False)


def trainable_parameter_summary(module: torch.nn.Module) -> tuple[int, int, float]:
    """Return `(trainable_params, total_params, percentage)` for `module` --
    used to report LoRA's trainable-parameter footprint (EDITING_DMD_DESIGN.md
    section 12 stage 9 diagnostics: "report trainable parameter count and
    percentage").
    """
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    percentage = 100.0 * trainable / total if total else 0.0
    return trainable, total, percentage
