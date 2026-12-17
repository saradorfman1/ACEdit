"""Lightweight, GPU-free diagnostics for `editing_dmd.training_step`
(EDITING_DMD_DESIGN.md section 12, stage 9's optimizer/step slice only).

Like `scripts/tests/test_lora_setup.py`, these tests build genuinely tiny REAL
`Flux2Transformer2DModel` instances (random init, no checkpoint download,
wrapped in the existing `_StubKleinPipeline` from
`scripts/tests/test_self_forcing_rollout.py`) rather than the generic
single-`nn.Linear` stub used elsewhere: `attach_lora`/`AdamW` both need real
PEFT-wrapped `nn.Linear` modules to operate on, which the generic stub does
not have. This exercises the real optimizer-grouping and weight-update
mechanics end-to-end on CPU; the real-checkpoint GPU integration diagnostic
is `scripts/verify/verify_training_step.py`.

Run with: python scripts/tests/test_training_step.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.dmd_loss as dmd_loss  # noqa: E402
import editing_dmd.fake_score_loss as fake_score_loss  # noqa: E402
from editing_dmd.lora_setup import LoraSettings, attach_lora, freeze_completely  # noqa: E402
from editing_dmd.training_step import make_optimizers, run_training_step  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_self_forcing_rollout import NUM_STEPS, _StubKleinPipeline, _tiny_image  # noqa: E402

CHANNELS = 8


def _build_tiny_real_transformer() -> Flux2Transformer2DModel:
    # attention_head_dim=128 (matching sum(axes_dims_rope)'s default) is
    # required for a real forward pass to run at all -- see
    # scripts/tests/test_lora_setup.py's `_build_tiny_forward_capable_transformer`.
    return Flux2Transformer2DModel(
        patch_size=1,
        in_channels=CHANNELS,
        num_layers=1,
        num_single_layers=2,
        attention_head_dim=128,
        num_attention_heads=2,
        joint_attention_dim=CHANNELS,
        timestep_guidance_channels=8,
        guidance_embeds=False,
    )


def _build_tiny_real_pipe() -> _StubKleinPipeline:
    return _StubKleinPipeline(_build_tiny_real_transformer(), FlowMatchEulerDiscreteScheduler())


def _build_trio(lora_rank: int = 2):
    """generator_pipe/fake_score_pipe (LoRA-attached) + real_score_pipe
    (fully frozen), each an independently-initialized tiny real transformer.
    """
    generator_pipe = _build_tiny_real_pipe()
    fake_score_pipe = _build_tiny_real_pipe()
    real_score_pipe = _build_tiny_real_pipe()
    attach_lora(generator_pipe.transformer, LoraSettings(rank=lora_rank, alpha=lora_rank))
    attach_lora(fake_score_pipe.transformer, LoraSettings(rank=lora_rank, alpha=lora_rank))
    freeze_completely(real_score_pipe.transformer)
    return generator_pipe, fake_score_pipe, real_score_pipe


def _clone_params(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def _changed_params(before: dict[str, torch.Tensor], after: torch.nn.Module) -> list[str]:
    return [name for name, p in after.named_parameters() if not torch.equal(before[name], p.detach())]


def _total_grad_norm(module: torch.nn.Module) -> float:
    """Recompute the total L2 gradient norm directly from `.grad` tensors,
    independent of `_clip_and_measure_grad_norm` -- used to check the
    post-clip state clipping actually left behind.
    """
    total_sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total_sq += p.grad.detach().float().norm().item() ** 2
    return math.sqrt(total_sq)


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _install_rollout_call_spy():
    """Wrap `run_self_forcing_rollout` as imported into both `dmd_loss` and
    `fake_score_loss` to record every call's returned `SelfForcingRolloutResult`
    object (by identity). Returns (calls, restore); `calls` is a list of
    `(source_module_name, result)` tuples in call order.
    """
    original_dmd = dmd_loss.run_self_forcing_rollout
    original_fake = fake_score_loss.run_self_forcing_rollout
    calls: list[tuple[str, object]] = []

    def spy_dmd(*args, **kwargs):
        result = original_dmd(*args, **kwargs)
        calls.append(("dmd_loss", result))
        return result

    def spy_fake(*args, **kwargs):
        result = original_fake(*args, **kwargs)
        calls.append(("fake_score_loss", result))
        return result

    dmd_loss.run_self_forcing_rollout = spy_dmd
    fake_score_loss.run_self_forcing_rollout = spy_fake

    def restore() -> None:
        dmd_loss.run_self_forcing_rollout = original_dmd
        fake_score_loss.run_self_forcing_rollout = original_fake

    return calls, restore


# --- tests -------------------------------------------------------------


def test_optimizers_contain_only_their_own_lora_params():
    """(1)/(2) `make_optimizers` groups parameters correctly: the generator
    optimizer holds exactly `generator_pipe.transformer`'s trainable (LoRA)
    parameters, never fake_score's; symmetrically for the fake-score
    optimizer.
    """
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen_lora_ids = {id(p) for p in generator_pipe.transformer.parameters() if p.requires_grad}
    fake_lora_ids = {id(p) for p in fake_score_pipe.transformer.parameters() if p.requires_grad}

    opt_gen_ids = {id(p) for group in generator_optimizer.param_groups for p in group["params"]}
    opt_fake_ids = {id(p) for group in fake_score_optimizer.param_groups for p in group["params"]}

    assert opt_gen_ids == gen_lora_ids
    assert opt_fake_ids == fake_lora_ids
    assert opt_gen_ids.isdisjoint(opt_fake_ids)


def test_generator_step_changes_only_generator_lora_weights():
    """(3) after a generator update, only generator LoRA parameters change;
    fake_score and real_score are untouched.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-1, fake_score_lr=1e-1,
    )
    gen_before = _clone_params(generator_pipe.transformer)
    fake_before = _clone_params(fake_score_pipe.transformer)
    real_before = _clone_params(real_score_pipe.transformer)

    gen = torch.Generator(device="cpu").manual_seed(0)
    run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
    )

    gen_changed = _changed_params(gen_before, generator_pipe.transformer)
    assert gen_changed and all("lora" in n.lower() for n in gen_changed), (
        f"expected only generator LoRA params to change, got {gen_changed}"
    )
    # fake_score DOES change too (the always-on fake-score update in the same
    # iteration) -- that's expected, not a violation of this property. What
    # must NOT change is real_score, and no NON-LoRA parameter anywhere.
    fake_changed = _changed_params(fake_before, fake_score_pipe.transformer)
    assert all("lora" in n.lower() for n in fake_changed)
    real_changed = _changed_params(real_before, real_score_pipe.transformer)
    assert not real_changed, f"real_score changed: {real_changed}"


def test_fake_score_step_changes_only_fake_score_lora_weights():
    """(4) with `update_generator=False`, only fake_score LoRA parameters
    change; generator and real_score are untouched.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-1, fake_score_lr=1e-1,
    )
    gen_before = _clone_params(generator_pipe.transformer)
    fake_before = _clone_params(fake_score_pipe.transformer)
    real_before = _clone_params(real_score_pipe.transformer)

    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=False, num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert result.dmd_result is None
    assert result.generator_updated is False

    gen_changed = _changed_params(gen_before, generator_pipe.transformer)
    assert not gen_changed, f"generator changed despite update_generator=False: {gen_changed}"
    real_changed = _changed_params(real_before, real_score_pipe.transformer)
    assert not real_changed, f"real_score changed: {real_changed}"
    fake_changed = _changed_params(fake_before, fake_score_pipe.transformer)
    assert fake_changed and all("lora" in n.lower() for n in fake_changed)


def test_separate_fresh_rollouts_for_each_loss():
    """(5) the generator update and the fake-score update each run their own
    fresh `run_self_forcing_rollout` call -- two distinct calls, two
    distinct result objects, never the same rollout reused for both.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    calls, restore = _install_rollout_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        run_training_step(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
        )
    finally:
        restore()

    assert len(calls) == 2, f"expected exactly 2 rollout calls, got {len(calls)}"
    sources = [source for source, _ in calls]
    assert sources == ["dmd_loss", "fake_score_loss"]
    (_, dmd_rollout), (_, fake_rollout) = calls
    assert dmd_rollout is not fake_rollout, "the same rollout object was reused for both losses"
    # and their I_e_t tensors must be distinct objects too, not shared
    assert dmd_rollout.entries[0].I_e_t is not fake_rollout.entries[0].I_e_t


def test_update_generator_false_skips_generator_update_cleanly():
    """(6) `update_generator=False` produces `dmd_result=None`,
    `generator_updated=False`, no generator optimizer state, and still runs
    the fake-score update normally.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=False, num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert result.dmd_result is None
    assert result.generator_updated is False
    assert result.fake_score_result is not None
    assert torch.isfinite(result.fake_score_result.loss)
    # AdamW's step state (exp_avg etc.) should never have been created for
    # the generator optimizer, since .step() was never called on it.
    assert len(generator_optimizer.state) == 0


def test_losses_and_gradients_are_finite():
    """(7) both losses, and every gradient populated during the step, are
    finite (no NaN/Inf).
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert torch.isfinite(result.dmd_result.loss)
    assert torch.isfinite(result.fake_score_result.loss)
    for name, p in generator_pipe.transformer.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite gradient on generator param {name!r}"
    for name, p in fake_score_pipe.transformer.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite gradient on fake_score param {name!r}"


def _install_loss_call_spy():
    """Wrap `compute_dmd_loss`/`compute_fake_score_loss` as imported into
    `editing_dmd.training_step` to record the exact `(image, instructions)`
    each was actually called with. Returns `(dmd_calls, fake_calls, restore)`.
    """
    import editing_dmd.training_step as training_step_module

    original_dmd = training_step_module.compute_dmd_loss
    original_fake = training_step_module.compute_fake_score_loss
    dmd_calls: list[tuple] = []
    fake_calls: list[tuple] = []

    def spy_dmd(gen_pipe, fs_pipe, rs_pipe, image, instructions, **kwargs):
        dmd_calls.append((image, instructions))
        return original_dmd(gen_pipe, fs_pipe, rs_pipe, image, instructions, **kwargs)

    def spy_fake(gen_pipe, fs_pipe, image, instructions, **kwargs):
        fake_calls.append((image, instructions))
        return original_fake(gen_pipe, fs_pipe, image, instructions, **kwargs)

    training_step_module.compute_dmd_loss = spy_dmd
    training_step_module.compute_fake_score_loss = spy_fake

    def restore() -> None:
        training_step_module.compute_dmd_loss = original_dmd
        training_step_module.compute_fake_score_loss = original_fake

    return dmd_calls, fake_calls, restore


def test_generator_image_override_defaults_to_primary_sample_when_omitted():
    """`generator_image`/`generator_instructions` omitted (both `None`, the
    default) must reproduce the original single-sample behavior exactly:
    both losses see the same `(initial_image, instructions)`.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    image = _tiny_image()
    instructions = ["a", "b"]

    dmd_calls, fake_calls, restore = _install_loss_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        run_training_step(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            image, instructions, update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
        )
    finally:
        restore()

    assert len(dmd_calls) == 1 and dmd_calls[0] == (image, instructions)
    assert len(fake_calls) == 1 and fake_calls[0] == (image, instructions)


def test_generator_image_override_used_for_dmd_loss_only():
    """(8) When `generator_image`/`generator_instructions` are supplied, the
    generator DMD update uses exactly that sample, while the fake-score
    update still uses the primary `(initial_image, instructions)` -- the two
    are never mixed or reused between each other.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    fake_image, fake_instructions = _tiny_image(), ["fake-a", "fake-b"]
    gen_image, gen_instructions = _tiny_image(), ["gen-a", "gen-b"]

    dmd_calls, fake_calls, restore = _install_loss_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        run_training_step(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            fake_image, fake_instructions, update_generator=True,
            num_inference_steps=NUM_STEPS, generator=gen,
            generator_image=gen_image, generator_instructions=gen_instructions,
        )
    finally:
        restore()

    assert len(dmd_calls) == 1 and dmd_calls[0] == (gen_image, gen_instructions)
    assert len(fake_calls) == 1 and fake_calls[0] == (fake_image, fake_instructions)


def test_generator_image_without_instructions_raises_clearly():
    """`generator_image` supplied without `generator_instructions` must raise
    `ValueError` rather than silently falling back on a per-field basis
    (which could combine one sample's image with a different sample's
    instructions).
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    try:
        run_training_step(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
            generator_image=_tiny_image(),  # generator_instructions omitted
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "generator_image" in str(exc) and "generator_instructions" in str(exc)


def test_generator_instructions_without_image_raises_clearly():
    """`generator_instructions` supplied without `generator_image` must raise
    `ValueError` -- the symmetric partial-args case.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    try:
        run_training_step(
            generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
            _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
            generator_instructions=["gen-a", "gen-b"],  # generator_image omitted
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "generator_image" in str(exc) and "generator_instructions" in str(exc)


# --- optimizer configurability tests ------------------------------------


def test_make_optimizers_custom_betas_and_weight_decay_reach_param_groups():
    """(9) Explicit `generator_betas`/`fake_score_betas`/`weight_decay` reach
    the correct optimizer's param groups, independently per model.
    """
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=2e-3,
        generator_betas=(0.0, 0.999), fake_score_betas=(0.5, 0.9), weight_decay=0.01,
    )
    assert generator_optimizer.param_groups[0]["betas"] == (0.0, 0.999)
    assert fake_score_optimizer.param_groups[0]["betas"] == (0.5, 0.9)
    assert generator_optimizer.param_groups[0]["weight_decay"] == 0.01
    assert fake_score_optimizer.param_groups[0]["weight_decay"] == 0.01


def test_make_optimizers_defaults_are_backward_compatible():
    """(10) Omitting the new arguments reproduces `AdamW`'s own defaults
    (betas=(0.9, 0.999), weight_decay=0.01) -- unchanged from before this
    task's optimizer-configurability extension.
    """
    generator_pipe, fake_score_pipe, _ = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    for opt in (generator_optimizer, fake_score_optimizer):
        assert opt.param_groups[0]["betas"] == (0.9, 0.999)
        assert opt.param_groups[0]["weight_decay"] == 0.01


# --- gradient clipping / reporting tests ---------------------------------


def test_grad_norms_reported_are_finite_python_floats():
    """(11) Returned gradient norms are finite plain Python floats, not GPU
    tensors carrying autograd state.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert isinstance(result.generator_grad_norm, float)
    assert isinstance(result.fake_score_grad_norm, float)
    assert math.isfinite(result.generator_grad_norm)
    assert math.isfinite(result.fake_score_grad_norm)


def test_generator_grad_norm_none_on_fake_only_iteration():
    """(12) `generator_grad_norm` is `None` whenever `update_generator=False`;
    `fake_score_grad_norm` is still a finite float.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=False, num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert result.generator_grad_norm is None
    assert isinstance(result.fake_score_grad_norm, float)
    assert math.isfinite(result.fake_score_grad_norm)


def test_small_clip_threshold_bounds_gradients_and_reports_preclip_norm():
    """(13) With an extremely small `*_max_grad_norm`, the RETURNED value is
    the pre-clip norm (well above the threshold), while the gradients left
    behind after backward+clip are bounded by the threshold.
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    threshold = 1e-6
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
        generator_max_grad_norm=threshold, fake_score_max_grad_norm=threshold,
    )
    assert result.generator_grad_norm > threshold, "reported norm should be the pre-clip norm, not the threshold"
    assert result.fake_score_grad_norm > threshold

    assert _total_grad_norm(generator_pipe.transformer) <= threshold * 1.01
    assert _total_grad_norm(fake_score_pipe.transformer) <= threshold * 1.01


def test_generator_and_fake_score_use_independent_clip_thresholds():
    """(14) Each model's clip threshold applies only to that model -- a tiny
    generator threshold does not affect the fake-score gradient, and vice
    versa (checked both directions).
    """
    generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    tiny = 1e-6
    gen = torch.Generator(device="cpu").manual_seed(0)
    run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
        generator_max_grad_norm=tiny,  # fake_score_max_grad_norm left unclipped
    )
    assert _total_grad_norm(generator_pipe.transformer) <= tiny * 1.01
    fake_norm_unclipped = _total_grad_norm(fake_score_pipe.transformer)
    assert fake_norm_unclipped > tiny, "fake_score must not be affected by the generator's clip threshold"

    generator_pipe2, fake_score_pipe2, real_score_pipe2 = _build_trio()
    generator_optimizer2, fake_score_optimizer2 = make_optimizers(
        generator_pipe2, fake_score_pipe2, generator_lr=1e-3, fake_score_lr=1e-3,
    )
    gen2 = torch.Generator(device="cpu").manual_seed(0)
    run_training_step(
        generator_pipe2, fake_score_pipe2, real_score_pipe2, generator_optimizer2, fake_score_optimizer2,
        _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen2,
        fake_score_max_grad_norm=tiny,  # generator_max_grad_norm left unclipped
    )
    assert _total_grad_norm(fake_score_pipe2.transformer) <= tiny * 1.01
    gen_norm_unclipped = _total_grad_norm(generator_pipe2.transformer)
    assert gen_norm_unclipped > tiny, "generator must not be affected by the fake-score's clip threshold"


def test_invalid_clip_limits_raise_before_any_update():
    """(15) A non-finite or non-positive clip limit raises `ValueError`
    before either loss is computed -- neither optimizer's `.step()` runs
    (empty optimizer state), regardless of which limit is invalid.
    """
    for kwargs in (
        {"generator_max_grad_norm": 0.0},
        {"generator_max_grad_norm": -1.0},
        {"generator_max_grad_norm": float("inf")},
        {"generator_max_grad_norm": float("nan")},
        {"fake_score_max_grad_norm": 0.0},
        {"fake_score_max_grad_norm": -1.0},
        {"fake_score_max_grad_norm": float("inf")},
        {"fake_score_max_grad_norm": float("nan")},
    ):
        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        gen = torch.Generator(device="cpu").manual_seed(0)
        try:
            run_training_step(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
                **kwargs,
            )
            raise AssertionError(f"expected ValueError for {kwargs}")
        except ValueError as exc:
            assert list(kwargs)[0] in str(exc)
        assert len(generator_optimizer.state) == 0, f"generator optimizer stepped despite invalid {kwargs}"
        assert len(fake_score_optimizer.state) == 0, f"fake_score optimizer stepped despite invalid {kwargs}"


def test_real_guidance_scale_forwarded_to_dmd_loss_only():
    """`real_guidance_scale` reaches `compute_dmd_loss` unchanged (default
    `1.0` when omitted) and is never passed to `compute_fake_score_loss`,
    which does not evaluate real score at all.
    """
    import editing_dmd.training_step as training_step_module

    for passed_scale, expected in ((None, 1.0), (4.0, 4.0)):
        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        original_dmd = training_step_module.compute_dmd_loss
        original_fake = training_step_module.compute_fake_score_loss
        dmd_kwargs: list[dict] = []
        fake_kwargs: list[dict] = []

        def spy_dmd(*args, **kwargs):
            dmd_kwargs.append(kwargs)
            return original_dmd(*args, **kwargs)

        def spy_fake(*args, **kwargs):
            fake_kwargs.append(kwargs)
            return original_fake(*args, **kwargs)

        training_step_module.compute_dmd_loss = spy_dmd
        training_step_module.compute_fake_score_loss = spy_fake
        try:
            extra = {} if passed_scale is None else {"real_guidance_scale": passed_scale}
            gen = torch.Generator(device="cpu").manual_seed(0)
            run_training_step(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                _tiny_image(), ["a", "b"], update_generator=True, num_inference_steps=NUM_STEPS, generator=gen,
                **extra,
            )
        finally:
            training_step_module.compute_dmd_loss = original_dmd
            training_step_module.compute_fake_score_loss = original_fake

        assert len(dmd_kwargs) == 1 and dmd_kwargs[0]["real_guidance_scale"] == expected
        assert len(fake_kwargs) == 1 and "real_guidance_scale" not in fake_kwargs[0]


def main() -> None:
    tests = [
        test_optimizers_contain_only_their_own_lora_params,
        test_generator_step_changes_only_generator_lora_weights,
        test_fake_score_step_changes_only_fake_score_lora_weights,
        test_separate_fresh_rollouts_for_each_loss,
        test_update_generator_false_skips_generator_update_cleanly,
        test_losses_and_gradients_are_finite,
        test_generator_image_override_defaults_to_primary_sample_when_omitted,
        test_generator_image_override_used_for_dmd_loss_only,
        test_generator_image_without_instructions_raises_clearly,
        test_generator_instructions_without_image_raises_clearly,
        test_make_optimizers_custom_betas_and_weight_decay_reach_param_groups,
        test_make_optimizers_defaults_are_backward_compatible,
        test_grad_norms_reported_are_finite_python_floats,
        test_generator_grad_norm_none_on_fake_only_iteration,
        test_small_clip_threshold_bounds_gradients_and_reports_preclip_norm,
        test_generator_and_fake_score_use_independent_clip_thresholds,
        test_invalid_clip_limits_raise_before_any_update,
        test_real_guidance_scale_forwarded_to_dmd_loss_only,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    print(
        "\nNOTE: these tests use tiny but REAL Flux2Transformer2DModel "
        "instances (random init, no checkpoint download, independently "
        "initialized) -- they verify optimizer grouping, weight-update "
        "localization, rollout separation, and finiteness (section 12 stage "
        "9's step-level properties), not numerical fidelity against real "
        "weights or the specific 'starts identical to real_score, diverges "
        "after training' scenario (that needs a shared checkpoint -- see "
        "scripts/verify/verify_training_step.py's real-checkpoint GPU diagnostic)."
    )

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
