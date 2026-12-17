"""Lightweight, GPU-free diagnostics for `editing_dmd.lora_setup`
(EDITING_DMD_DESIGN.md section 3; section 12, stage 9, LoRA-only slice).

Unlike the tiny stub transformers used by `scripts/tests/test_self_forcing_rollout.py`
and friends (a single `nn.Linear` standing in for the whole transformer),
these tests build a genuinely tiny REAL `Flux2Transformer2DModel` (small
`num_layers`/`num_single_layers`/`attention_head_dim`/`num_attention_heads`,
random init, no checkpoint download) -- because what is under test here is
specifically whether `default_lora_target_modules`'s target strings match
the real class's real module names (`to_q`/`to_k`/`to_v`/`to_out.0`,
`to_qkv_mlp_proj`, `single_transformer_blocks.{i}.attn.to_out`), which a
generic stub cannot exercise. Constructing the class directly (not via
`from_pretrained`) is cheap and needs no network access.

Run with: python scripts/tests/test_lora_setup.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.lora_setup import (  # noqa: E402
    LoraSettings,
    attach_lora,
    default_lora_target_modules,
    freeze_completely,
    trainable_parameter_summary,
)

# Tiny dims -- structurally real, cheap on CPU.
NUM_LAYERS = 1
NUM_SINGLE_LAYERS = 2


def _build_tiny_transformer() -> Flux2Transformer2DModel:
    return Flux2Transformer2DModel(
        patch_size=1,
        in_channels=8,
        num_layers=NUM_LAYERS,
        num_single_layers=NUM_SINGLE_LAYERS,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        timestep_guidance_channels=8,
        guidance_embeds=False,
    )


def _build_tiny_forward_capable_transformer() -> Flux2Transformer2DModel:
    # attention_head_dim must equal sum(axes_dims_rope) (default (32,32,32,32)
    # = 128) for `apply_rotary_emb` to work -- kept at the real default here
    # (only num_layers/num_single_layers/num_attention_heads are shrunk) so
    # this transformer can actually run a forward pass, unlike
    # `_build_tiny_transformer`'s even-smaller structural-only stand-in.
    return Flux2Transformer2DModel(
        patch_size=1,
        in_channels=8,
        num_layers=NUM_LAYERS,
        num_single_layers=NUM_SINGLE_LAYERS,
        attention_head_dim=128,
        num_attention_heads=2,
        joint_attention_dim=16,
        timestep_guidance_channels=8,
        guidance_embeds=False,
    )


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- tests -------------------------------------------------------------


def test_target_modules_read_actual_depth():
    """`default_lora_target_modules` reads `num_single_layers` from the
    transformer's own config -- not a hardcoded count.
    """
    t = _build_tiny_transformer()
    target_modules = default_lora_target_modules(t)
    assert target_modules[:5] == ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"]
    expected_single = [f"single_transformer_blocks.{i}.attn.to_out" for i in range(NUM_SINGLE_LAYERS)]
    assert target_modules[5:] == expected_single


def test_attach_lora_only_lora_params_trainable():
    """(1)/(2) after `attach_lora`, every trainable parameter name contains
    "lora"; base weights are frozen.
    """
    t = _build_tiny_transformer()
    attach_lora(t, LoraSettings(rank=2, alpha=2))
    trainable_names = [name for name, p in t.named_parameters() if p.requires_grad]
    frozen_names = [name for name, p in t.named_parameters() if not p.requires_grad]
    assert len(trainable_names) > 0
    assert all("lora" in name.lower() for name in trainable_names), (
        f"non-LoRA trainable params found: {[n for n in trainable_names if 'lora' not in n.lower()]}"
    )
    assert len(frozen_names) > 0
    assert all("lora" not in name.lower() for name in frozen_names)


def test_freeze_completely_zero_trainable():
    """(3) `freeze_completely` leaves zero trainable parameters."""
    t = _build_tiny_transformer()
    freeze_completely(t)
    trainable, total, pct = trainable_parameter_summary(t)
    assert trainable == 0
    assert total > 0
    assert pct == 0.0


def test_base_weights_unchanged_by_attach_lora():
    """(4) base transformer weight VALUES are untouched by `attach_lora`
    (only which parameters require grad, and which new LoRA parameters
    exist, changes). PEFT renames a wrapped Linear's original parameter from
    e.g. `...to_q.weight` to `...to_q.base_layer.weight` when injecting the
    adapter -- names are compared with that `.base_layer` segment stripped
    back out, so this test checks VALUES survive attachment unchanged, not
    that names are preserved verbatim.
    """
    t = _build_tiny_transformer()
    base_before = {name: p.detach().clone() for name, p in t.named_parameters()}
    attach_lora(t, LoraSettings(rank=2, alpha=2))
    for name, p in t.named_parameters():
        if "lora" in name.lower():
            continue
        original_name = name.replace(".base_layer.", ".")
        assert original_name in base_before, f"unexpected new non-LoRA parameter {name!r}"
        assert torch.equal(p.detach(), base_before[original_name]), f"base parameter {name!r} changed value"


def test_trainable_parameter_summary_matches_manual_count():
    """(8) `trainable_parameter_summary` reports a nonzero, correctly-computed
    percentage after `attach_lora`.
    """
    t = _build_tiny_transformer()
    attach_lora(t, LoraSettings(rank=2, alpha=2))
    trainable, total, pct = trainable_parameter_summary(t)
    manual_trainable = sum(p.numel() for p in t.parameters() if p.requires_grad)
    manual_total = sum(p.numel() for p in t.parameters())
    assert trainable == manual_trainable
    assert total == manual_total
    assert 0.0 < pct < 100.0
    assert abs(pct - 100.0 * trainable / total) < 1e-9


def test_generator_and_fake_score_same_rank_same_targets():
    """Same rank/target-module set for generator and fake_score (section 3:
    "same rank ... same target-module set unless the architecture requires
    otherwise" -- both are the same architecture here).
    """
    generator = _build_tiny_transformer()
    fake_score = _build_tiny_transformer()
    settings = LoraSettings(rank=4, alpha=4)
    cfg_gen = attach_lora(generator, settings)
    cfg_fake = attach_lora(fake_score, settings)
    assert cfg_gen.r == cfg_fake.r == 4
    assert cfg_gen.lora_alpha == cfg_fake.lora_alpha == 4
    assert sorted(cfg_gen.target_modules) == sorted(cfg_fake.target_modules)


def test_forward_backward_gradient_only_on_lora_params():
    """(5)/(6)/(7) mechanism check: a real forward+backward pass through a
    LoRA-attached `Flux2Transformer2DModel` populates gradients on LoRA
    parameters only -- never the frozen base weights. This is the exact
    mechanism `scripts/verify/verify_lora_setup.py`'s real-weight GPU diagnostic
    relies on for the generator-DMD-loss and fake-score-loss end-to-end
    checks; here it is exercised directly and cheaply on CPU.
    """
    t = _build_tiny_forward_capable_transformer()
    attach_lora(t, LoraSettings(rank=2, alpha=2))

    hidden_states = torch.randn(1, 5, 8)
    encoder_hidden_states = torch.randn(1, 3, 16)
    timestep = torch.tensor([0.5])
    img_ids = torch.zeros(1, 5, 4)
    txt_ids = torch.zeros(1, 3, 4)

    out = t(
        hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
        timestep=timestep, img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False,
    )[0]
    out.sum().backward()

    lora_grads = {n: p.grad for n, p in t.named_parameters() if "lora" in n.lower() and p.grad is not None}
    non_lora_grads = {n: p.grad for n, p in t.named_parameters() if "lora" not in n.lower() and p.grad is not None}
    assert not non_lora_grads, f"non-LoRA parameters unexpectedly received a gradient: {list(non_lora_grads)}"
    assert lora_grads and any(torch.any(g != 0) for g in lora_grads.values()), (
        "expected at least one non-zero gradient on a LoRA parameter"
    )


def main() -> None:
    tests = [
        test_target_modules_read_actual_depth,
        test_attach_lora_only_lora_params_trainable,
        test_freeze_completely_zero_trainable,
        test_base_weights_unchanged_by_attach_lora,
        test_trainable_parameter_summary_matches_manual_count,
        test_generator_and_fake_score_same_rank_same_targets,
        test_forward_backward_gradient_only_on_lora_params,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    print(
        "\nNOTE: these tests build a tiny but REAL Flux2Transformer2DModel "
        "(random init, no checkpoint download) specifically to check that "
        "default_lora_target_modules's strings match the real class's real "
        "module names. Gradient-flow-through-LoRA-only checks against the "
        "actual DMD/fake-score losses run on real GPU weights -- see "
        "scripts/verify/verify_lora_setup.py."
    )

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
