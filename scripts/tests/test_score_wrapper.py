"""Lightweight, GPU-free diagnostics for `editing_dmd.score_wrapper`'s
classifier-free guidance (`run_score_step(..., guidance_scale=...)`,
EDITING_DMD_DESIGN.md section 9).

Same philosophy as `scripts/tests/test_dmd_loss.py`: control-flow tests
against the tiny CPU stub pipeline from `scripts/tests/test_self_forcing_rollout.py`,
not numerical-fidelity tests against real FLUX.2 Klein weights. That stub's
transformer ignores its text embeddings, so these tests spy on
`score_wrapper.klein_transformer_step` instead -- recording each call's
conditioning and returning a prompt-dependent velocity -- which is exactly the
seam `run_score_step`'s CFG combination sits on top of.

Run with: python scripts/tests/test_score_wrapper.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.score_wrapper as score_wrapper  # noqa: E402
from editing_dmd.klein_editor import _derive_klein_dimensions  # noqa: E402
from editing_dmd.score_wrapper import run_score_step  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_self_forcing_rollout import CHANNELS, _build_stub_pipe, _tiny_image  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _prompt_sensitive_pipe():
    """Stub pipe whose `encode_prompt` returns embeddings filled with
    `len(prompt)` -- so the `""` negative prompt encodes to all zeros and any
    real prompt to a nonzero constant, making the two CFG branches
    distinguishable. Also records every prompt it encodes.
    """
    pipe = _build_stub_pipe()
    prompts: list[str] = []

    def encode_prompt(prompt, device=None, **kwargs):
        prompts.append(prompt)
        return torch.full((1, 3, CHANNELS), float(len(prompt))), torch.zeros(1, 3, 4, dtype=torch.long)

    # `DiffusionPipeline.__setattr__` would consult the (absent) config.
    object.__setattr__(pipe, "encode_prompt", encode_prompt)
    return pipe, prompts


def _install_transformer_step_spy():
    """Replace `score_wrapper.klein_transformer_step` with a stand-in that
    records every call's arguments and returns `x_tau * 0.5 + mean(prompt_embeds)`
    -- a velocity that differs between the conditional and `""` branches.
    Returns (calls, restore).
    """
    original = score_wrapper.klein_transformer_step
    calls: list[dict] = []

    def spy(pipe, latents, t, ref_tokens, ref_ids, latent_ids, prompt_embeds, text_ids, joint_attention_kwargs):
        calls.append(dict(
            latents=latents, t=t, ref_tokens=ref_tokens, ref_ids=ref_ids,
            latent_ids=latent_ids, prompt_embeds=prompt_embeds,
        ))
        return latents * 0.5 + prompt_embeds.mean()

    score_wrapper.klein_transformer_step = spy

    def restore() -> None:
        score_wrapper.klein_transformer_step = original

    return calls, restore


def _x_tau_and_shape(pipe):
    height, width, _ = _derive_klein_dimensions(pipe, _tiny_image())
    c = CHANNELS
    h = height // (pipe.vae_scale_factor * 2)
    w = width // (pipe.vae_scale_factor * 2)
    x_tau = torch.randn(1, h * w, c, generator=torch.Generator().manual_seed(0))
    return x_tau, (c, h, w)


# --- tests -------------------------------------------------------------


def test_default_is_single_unguided_forward_pass():
    """`guidance_scale` omitted or `1.0`: exactly one transformer call, no
    negative prompt encoded, identical output either way.
    """
    pipe, prompts = _prompt_sensitive_pipe()
    x_tau, spatial_shape = _x_tau_and_shape(pipe)
    image = _tiny_image()

    calls, restore = _install_transformer_step_spy()
    try:
        out_default = run_score_step(pipe, x_tau, 500.0, spatial_shape, image, ["add a hat"])
        n_default = len(calls)
        out_one = run_score_step(pipe, x_tau, 500.0, spatial_shape, image, ["add a hat"], guidance_scale=1.0)
    finally:
        restore()

    assert n_default == 1 and len(calls) == 2, "expected one transformer call per unguided score step"
    assert "" not in prompts, "no negative prompt may be encoded without CFG"
    assert torch.equal(out_default.v_pred, out_one.v_pred)
    assert torch.equal(out_default.x0_pred, out_one.x0_pred)


def test_cfg_combines_conditional_and_empty_prompt_branches():
    """`guidance_scale > 1`: a second transformer call with the `""` prompt on
    the identical `x_tau`/`tau`/`I_0` reference/position ids, combined as
    `v_neg + g * (v_cond - v_neg)`, and x0 computed from the combined `v`.
    """
    pipe, prompts = _prompt_sensitive_pipe()
    x_tau, spatial_shape = _x_tau_and_shape(pipe)
    g = 4.0

    calls, restore = _install_transformer_step_spy()
    try:
        out = run_score_step(pipe, x_tau, 500.0, spatial_shape, _tiny_image(), ["add a hat"], guidance_scale=g)
    finally:
        restore()

    assert len(calls) == 2, f"expected conditional + negative transformer calls, got {len(calls)}"
    assert prompts == ["add a hat.", ""], f"unexpected encoded prompts {prompts!r}"
    cond, neg = calls
    assert cond["prompt_embeds"].abs().sum() > 0 and neg["prompt_embeds"].abs().sum() == 0
    for key in ("latents", "t", "ref_tokens", "ref_ids", "latent_ids"):
        assert torch.equal(cond[key], neg[key]), f"negative branch must reuse the conditional branch's {key}"

    v_cond = x_tau * 0.5 + cond["prompt_embeds"].mean()
    v_neg = x_tau * 0.5 + neg["prompt_embeds"].mean()
    expected_v = v_neg + g * (v_cond - v_neg)
    assert torch.allclose(out.v_pred, expected_v)
    assert torch.allclose(out.x0_pred, x_tau - out.sigma_tau * expected_v)
    assert not torch.allclose(out.v_pred, v_cond), "CFG must actually change the prediction here"


def main() -> None:
    tests = [
        test_default_is_single_unguided_forward_pass,
        test_cfg_combines_conditional_and_empty_prompt_branches,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
