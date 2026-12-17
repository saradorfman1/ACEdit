"""Lightweight, GPU-free diagnostics for `editing_dmd.fake_score_loss`
(EDITING_DMD_DESIGN.md section 10; section 12, stage 7).

Same philosophy as `scripts/tests/test_self_forcing_rollout.py`: control-flow /
autograd-bookkeeping tests against tiny CPU stub pipelines (reused verbatim
from that script, not duplicated), not numerical-fidelity tests against real
FLUX.2 Klein weights. Every property EDITING_DMD_DESIGN.md section 10
requires of the fake-score loss's gradient ownership and construction
follows from control flow (detach placement, which pipeline's forward pass
runs under grad), not from the transformer's actual weights -- a real-GPU
diagnostic is a separate step (`scripts/verify/verify_fake_score_loss.py`).

Run with: python scripts/tests/test_fake_score_loss.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.fake_score_loss import _sample_tau_prime, compute_fake_score_loss  # noqa: E402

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


# --- tests -------------------------------------------------------------


def test_generator_outputs_are_detached():
    """(1) every edit's `I_e_t` used by the fake-score loss is detached --
    no autograd graph back to the generator's parameters.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss(
        gen_pipe, fake_pipe, _tiny_image(), ["a", "b", "c"],
        num_inference_steps=NUM_STEPS, exit_step_idx=2, generator=gen,
    )
    assert len(result.edit_losses) == 3
    for edit_loss in result.edit_losses:
        assert edit_loss.I_e_t.requires_grad is False, "I_e_t must be detached before use"
        assert edit_loss.I_e_t.grad_fn is None
        assert edit_loss.x_tau.requires_grad is False, (
            "x_tau is built only from detached I_e_t plus non-grad-requiring "
            "tau'/eps -- it must carry no graph back to the generator"
        )
    # the fake-score rollout runs under no_grad, so it builds no generator
    # graph at all (run_self_forcing_edit only enables grad at the exit step
    # when the caller has grad enabled -- the DMD loss). Holding one graph per
    # edit was enough to OOM large models; values and RNG use are unchanged.
    assert all(entry.I_e_t.grad_fn is None for entry in result.rollout.entries)


def test_fake_score_prediction_requires_grad():
    """(2) the fake-score forward pass keeps gradients enabled."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss(
        gen_pipe, fake_pipe, _tiny_image(), ["a"],
        num_inference_steps=NUM_STEPS, exit_step_idx=0, generator=gen,
    )
    edit_loss = result.edit_losses[0]
    assert edit_loss.v_pred.requires_grad is True
    assert edit_loss.loss.requires_grad is True


def test_tau_prime_independently_sampled():
    """(3) `tau'` is drawn fresh per edit -- not derived from, or equal to,
    the rollout's shared `exit_step_idx`/`t`, and not identical across edits.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss(
        gen_pipe, fake_pipe, _tiny_image(), ["a", "b", "c"],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    taus = [edit_loss.tau_prime.item() for edit_loss in result.edit_losses]
    assert len(set(taus)) == len(taus), f"expected 3 independently sampled tau', got {taus}"
    # sanity: tau' lives on the raw 0..num_train_timesteps scale, not the
    # tiny 0..num_inference_steps exit-step-index scale.
    num_train_timesteps = fake_pipe.scheduler.config.num_train_timesteps
    assert all(0 <= t < num_train_timesteps for t in taus)

    # also test the sampling primitive directly: two draws from an advancing
    # generator must not be pinned to the same value by construction.
    g = torch.Generator(device="cpu").manual_seed(1)
    a = _sample_tau_prime(1000, device=torch.device("cpu"), generator=g)
    b = _sample_tau_prime(1000, device=torch.device("cpu"), generator=g)
    assert a.item() != b.item()


def test_target_equals_eps_minus_I_e_t():
    """(4) `v_target == eps - I_e_t` exactly, for every edit."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss(
        gen_pipe, fake_pipe, _tiny_image(), ["a", "b"],
        num_inference_steps=NUM_STEPS, exit_step_idx=3, generator=gen,
    )
    for edit_loss in result.edit_losses:
        assert torch.equal(edit_loss.v_target, edit_loss.eps - edit_loss.I_e_t)
        # and the noising formula itself:
        expected_x_tau = (1 - edit_loss.sigma) * edit_loss.I_e_t + edit_loss.sigma * edit_loss.eps
        assert torch.equal(edit_loss.x_tau, expected_x_tau)


def test_only_fake_score_parameters_receive_gradient():
    """(5) `loss.backward()` populates gradients on the fake-score
    transformer's parameters only -- the generator transformer's parameters
    must remain untouched (`grad is None`).
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    gen_pipe.transformer.zero_grad(set_to_none=True)
    fake_pipe.transformer.zero_grad(set_to_none=True)

    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss(
        gen_pipe, fake_pipe, _tiny_image(), ["a", "b"],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    result.loss.backward()

    for name, param in gen_pipe.transformer.named_parameters():
        assert param.grad is None, f"generator param {name!r} unexpectedly received a gradient"

    fake_grads = [param.grad for param in fake_pipe.transformer.parameters()]
    assert any(g is not None and torch.any(g != 0) for g in fake_grads), (
        "expected at least one non-zero gradient on the fake-score transformer"
    )


def test_averaging_over_edits_is_correct():
    """(6) `result.loss == mean(edit_losses)`, not sum or first-only."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss(
        gen_pipe, fake_pipe, _tiny_image(), ["a", "b", "c"],
        num_inference_steps=NUM_STEPS, exit_step_idx=2, generator=gen,
    )
    expected = torch.stack([edit_loss.loss for edit_loss in result.edit_losses]).mean()
    assert torch.allclose(result.loss, expected)
    # and a direct sanity check against a hand-built list of losses, so this
    # test doesn't just re-derive the implementation's own formula:
    manual_mean = sum(edit_loss.loss.item() for edit_loss in result.edit_losses) / len(result.edit_losses)
    assert abs(result.loss.item() - manual_mean) < 1e-6


def main() -> None:
    tests = [
        test_generator_outputs_are_detached,
        test_fake_score_prediction_requires_grad,
        test_tau_prime_independently_sampled,
        test_target_equals_eps_minus_I_e_t,
        test_only_fake_score_parameters_receive_gradient,
        test_averaging_over_edits_is_correct,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    print(
        "\nNOTE: all tests above use tiny CPU stub transformers (reused from "
        "scripts/tests/test_self_forcing_rollout.py) -- they verify gradient "
        "ownership and loss construction (section 10), not numerical "
        "fidelity against real weights. See scripts/verify/verify_fake_score_loss.py "
        "for the real-checkpoint GPU diagnostic."
    )

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
