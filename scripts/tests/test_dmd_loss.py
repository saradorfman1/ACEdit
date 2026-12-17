"""Lightweight, GPU-free diagnostics for `editing_dmd.dmd_loss`
(EDITING_DMD_DESIGN.md section 9; section 12, stage 8).

Same philosophy as `scripts/tests/test_fake_score_loss.py`: control-flow /
autograd-bookkeeping tests against tiny CPU stub pipelines (reused verbatim
from `scripts/tests/test_self_forcing_rollout.py`, not duplicated), not
numerical-fidelity tests against real FLUX.2 Klein weights. Every property
EDITING_DMD_DESIGN.md section 9 requires of the DMD loss's conditioning,
x0 conversion, direction/normalization, and gradient ownership follows from
control flow and plain arithmetic, not from the transformer's actual
weights -- a real-GPU diagnostic is a separate step
(`scripts/verify/verify_dmd_loss.py`).

Run with: python scripts/tests/test_dmd_loss.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.dmd_loss as dmd_loss  # noqa: E402
from editing_dmd.dmd_loss import compute_dmd_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_self_forcing_rollout import NUM_STEPS, _build_stub_pipe, _tiny_image  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _install_score_call_spy():
    """Wrap `dmd_loss.run_score_step` to record every call's positional
    arguments (pipe, x_tau, tau, spatial_shape, I_0, h_e), keyed by which
    pipe made the call. Returns (calls_by_pipe_id, restore).
    """
    original = dmd_loss.run_score_step
    calls: list[tuple] = []

    def spy(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kwargs):
        calls.append((id(pipe), x_tau, tau, spatial_shape, I_0, list(h_e)))
        return original(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kwargs)

    dmd_loss.run_score_step = spy

    def restore() -> None:
        dmd_loss.run_score_step = original

    return calls, restore


# --- tests -------------------------------------------------------------


def test_identical_conditioning_to_real_and_fake_score():
    """(1) for every edit, the fake- and real-score calls receive literally
    the same `x_tau`, `tau`, `I_0`, `h_e`.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()

    calls, restore = _install_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        result = compute_dmd_loss(
            gen_pipe, fake_pipe, real_pipe, image, ["a", "b"],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        restore()

    assert len(calls) == 2 * len(result.edit_losses)  # one fake + one real call per edit
    fake_id, real_id = id(fake_pipe), id(real_pipe)
    for i in range(len(result.edit_losses)):
        fake_call = calls[2 * i]
        real_call = calls[2 * i + 1]
        assert fake_call[0] == fake_id
        assert real_call[0] == real_id
        # x_tau: same tensor object
        assert fake_call[1] is real_call[1], "fake/real score must receive the identical x_tau tensor"
        # tau: same value
        assert fake_call[2] is real_call[2] or torch.equal(fake_call[2], real_call[2])
        # spatial_shape
        assert fake_call[3] == real_call[3]
        # I_0: the same original image object, never a previous edit's output
        assert fake_call[4] is image
        assert real_call[4] is image
        # h_e: identical cumulative history
        assert fake_call[5] == real_call[5]


def test_correct_x0_conversion():
    """(2) `pred_*_x0 == x_tau - sigma * v_pred_*` exactly, for both real and fake."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_dmd_loss(
        gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a"],
        num_inference_steps=NUM_STEPS, exit_step_idx=0, generator=gen,
    )
    for edit_loss in result.edit_losses:
        expected_fake_x0 = edit_loss.x_tau - edit_loss.sigma * edit_loss.v_pred_fake
        expected_real_x0 = edit_loss.x_tau - edit_loss.sigma * edit_loss.v_pred_real
        assert torch.equal(edit_loss.pred_fake_x0, expected_fake_x0)
        assert torch.equal(edit_loss.pred_real_x0, expected_real_x0)


def test_correct_dmd_direction_and_normalization():
    """(3) `grad == (pred_fake_x0 - pred_real_x0) / (mean(abs(I_e_t - pred_real_x0)) + eps)`."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_dmd_loss(
        gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a", "b", "c"],
        num_inference_steps=NUM_STEPS, exit_step_idx=2, generator=gen,
    )
    for edit_loss in result.edit_losses:
        normalizer = (edit_loss.I_e_t.detach() - edit_loss.pred_real_x0).abs().mean()
        expected_grad = (edit_loss.pred_fake_x0 - edit_loss.pred_real_x0) / (normalizer + dmd_loss._NUMERICAL_EPS)
        expected_grad = torch.nan_to_num(expected_grad)
        assert torch.allclose(edit_loss.grad, expected_grad, atol=1e-6)
        # and the surrogate target/loss construction:
        expected_target = (edit_loss.I_e_t.detach() - edit_loss.grad).detach()
        assert torch.equal(edit_loss.target, expected_target)
        expected_loss = 0.5 * torch.nn.functional.mse_loss(edit_loss.I_e_t, expected_target)
        assert torch.allclose(edit_loss.loss, expected_loss)


def test_no_score_model_gradients():
    """(4) `loss.backward()` leaves every fake_score/real_score parameter's
    `.grad` at `None` -- score networks receive no gradient from this loss.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    for pipe in (gen_pipe, fake_pipe, real_pipe):
        pipe.transformer.zero_grad(set_to_none=True)

    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_dmd_loss(
        gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a", "b"],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    result.loss.backward()

    for label, pipe in [("fake_score", fake_pipe), ("real_score", real_pipe)]:
        for name, param in pipe.transformer.named_parameters():
            assert param.grad is None, f"{label} param {name!r} unexpectedly received a gradient"


def test_generator_receives_gradient_through_I_e_t():
    """(5) `loss.backward()` populates a non-zero gradient on the
    generator's transformer parameters -- the only path in is `I_e_t`.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    gen_pipe.transformer.zero_grad(set_to_none=True)

    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_dmd_loss(
        gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a", "b"],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    for edit_loss in result.edit_losses:
        assert edit_loss.I_e_t.requires_grad is True
        assert edit_loss.loss.requires_grad is True

    result.loss.backward()
    gen_grads = [p.grad for p in gen_pipe.transformer.parameters() if p.grad is not None]
    assert gen_grads and any(torch.any(g != 0) for g in gen_grads), (
        "expected at least one non-zero gradient on the generator transformer"
    )


def test_averaging_over_edits_is_correct():
    """(6) `result.loss == mean(edit_losses)`, not sum or first-only."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_dmd_loss(
        gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a", "b", "c"],
        num_inference_steps=NUM_STEPS, exit_step_idx=2, generator=gen,
    )
    expected = torch.stack([edit_loss.loss for edit_loss in result.edit_losses]).mean()
    assert torch.allclose(result.loss, expected)
    manual_mean = sum(edit_loss.loss.item() for edit_loss in result.edit_losses) / len(result.edit_losses)
    assert abs(result.loss.item() - manual_mean) < 1e-6


def test_real_guidance_scale_reaches_real_score_only():
    """`real_guidance_scale` is passed as `guidance_scale` to the REAL score
    call only; the fake score call is always unguided (never given a scale
    above 1). Omitting it leaves real score unguided too (`1.0`).
    """
    for passed_scale, expected_real_scale in ((None, 1.0), (4.0, 4.0)):
        gen_pipe = _build_stub_pipe()
        fake_pipe = _build_stub_pipe()
        real_pipe = _build_stub_pipe()

        original = dmd_loss.run_score_step
        scales: list[tuple[int, float]] = []

        def spy(pipe, *args, guidance_scale=1.0, **kwargs):
            scales.append((id(pipe), guidance_scale))
            return original(pipe, *args, guidance_scale=guidance_scale, **kwargs)

        dmd_loss.run_score_step = spy
        try:
            extra = {} if passed_scale is None else {"real_guidance_scale": passed_scale}
            gen = torch.Generator(device="cpu").manual_seed(0)
            compute_dmd_loss(
                gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a", "b"],
                num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen, **extra,
            )
        finally:
            dmd_loss.run_score_step = original

        assert len(scales) == 4  # 2 edits x (fake, real)
        for pipe_id, scale in scales:
            if pipe_id == id(fake_pipe):
                assert scale == 1.0, f"fake score must never be guided, got guidance_scale={scale}"
            else:
                assert pipe_id == id(real_pipe)
                assert scale == expected_real_scale, (
                    f"real_guidance_scale={passed_scale}: real score got {scale}, expected {expected_real_scale}"
                )


def main() -> None:
    tests = [
        test_identical_conditioning_to_real_and_fake_score,
        test_correct_x0_conversion,
        test_correct_dmd_direction_and_normalization,
        test_no_score_model_gradients,
        test_generator_receives_gradient_through_I_e_t,
        test_averaging_over_edits_is_correct,
        test_real_guidance_scale_reaches_real_score_only,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    print(
        "\nNOTE: all tests above use tiny CPU stub transformers (reused from "
        "scripts/tests/test_self_forcing_rollout.py) -- they verify conditioning, "
        "x0 conversion, DMD direction/normalization, and gradient ownership "
        "(section 9), not numerical fidelity against real weights. See "
        "scripts/verify/verify_dmd_loss.py for the real-checkpoint GPU diagnostic."
    )

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
