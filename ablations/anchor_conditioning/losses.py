"""Anchor-conditioning ablation of the DMD / fake-score losses
(`editing_dmd.dmd_loss`/`editing_dmd.fake_score_loss`).

Same loss math, same noised-tensor construction, same no_grad/gradient-
ownership structure, and same real/fake SCORE-MODEL conditioning
(`I_0`, `h_e`, via `editing_dmd.score_wrapper.run_score_step`, completely
UNCHANGED) as the originals. The only change: the generator ROLLOUT that
produces each edit's `I_e_t` now conditions the generator on two references
per edit (`I_{e-1}`, `I_0`) instead of one -- see
`ablations.anchor_conditioning.rollout`'s module docstring for the full
rationale.

Duplicated here (not injected into the originals) for the same reason
`ablations.local_score_conditioning.losses` duplicates its two loss
functions: `editing_dmd.dmd_loss.compute_dmd_loss`/
`editing_dmd.fake_score_loss.compute_fake_score_loss` hardcode a call to
`editing_dmd.self_forcing_rollout.run_self_forcing_rollout` with no
injection point for a different rollout implementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import PIL.Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.dmd_loss import _NUMERICAL_EPS, DMDEditLoss, DMDLossResult  # noqa: E402
from editing_dmd.fake_score_loss import (  # noqa: E402
    FakeScoreEditLoss,
    FakeScoreLossResult,
    _sample_tau_prime,
    _sigma_from_tau,
)
from editing_dmd.score_wrapper import run_score_step  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollout import run_self_forcing_rollout_anchor  # noqa: E402


def compute_dmd_loss_anchor(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    exit_step_idx: int | None = None,
    generator: torch.Generator | None = None,
    entry_type: str | None = None,
    real_guidance_scale: float = 1.0,
) -> DMDLossResult:
    """`editing_dmd.dmd_loss.compute_dmd_loss`, with the generator samples
    `I_e_t` produced by the anchor-conditioned rollout
    (`run_self_forcing_rollout_anchor`) instead of the original single-
    reference one. Real/fake score conditioning and the DMD surrogate-loss
    construction itself are byte-for-byte identical to the original -- see
    module docstring -- including `real_guidance_scale` (classifier-free
    guidance on the real score only; `1.0` is unguided).
    """
    result = run_self_forcing_rollout_anchor(
        generator_pipe,
        initial_image,
        instructions,
        num_inference_steps=num_inference_steps,
        generator=generator,
        exit_step_idx=exit_step_idx,
        entry_type=entry_type,
    )

    num_train_timesteps = fake_score_pipe.scheduler.config.num_train_timesteps

    edit_losses: list[DMDEditLoss] = []
    for entry in result.entries:
        I_e_t = entry.I_e_t  # deliberately NOT detached -- generator's gradient path

        with torch.no_grad():
            tau = _sample_tau_prime(num_train_timesteps, device=I_e_t.device, generator=generator)
            sigma = _sigma_from_tau(tau, num_train_timesteps, I_e_t.dtype)

            eps_noise = torch.randn(I_e_t.shape, dtype=I_e_t.dtype, device=I_e_t.device, generator=generator)
            x_tau = (1 - sigma) * I_e_t + sigma * eps_noise

            fake_out = run_score_step(
                fake_score_pipe, x_tau, tau, entry.spatial_shape, initial_image, entry.history,
                generator=generator,
            )
            real_out = run_score_step(
                real_score_pipe, x_tau, tau, entry.spatial_shape, initial_image, entry.history,
                generator=generator, guidance_scale=real_guidance_scale,
            )

            pred_fake_x0 = fake_out.x0_pred
            pred_real_x0 = real_out.x0_pred

            normalizer = (I_e_t - pred_real_x0).abs().mean()
            grad = (pred_fake_x0 - pred_real_x0) / (normalizer + _NUMERICAL_EPS)
            grad = torch.nan_to_num(grad)

        target = (I_e_t - grad).detach()
        loss_e = 0.5 * F.mse_loss(I_e_t, target)

        edit_losses.append(
            DMDEditLoss(
                e=entry.e,
                tau=tau,
                sigma=sigma,
                I_e_t=I_e_t,
                eps=eps_noise,
                x_tau=x_tau,
                v_pred_fake=fake_out.v_pred,
                v_pred_real=real_out.v_pred,
                pred_fake_x0=pred_fake_x0,
                pred_real_x0=pred_real_x0,
                grad=grad,
                target=target,
                loss=loss_e,
            )
        )

    loss = torch.stack([edit_loss.loss for edit_loss in edit_losses]).mean()

    return DMDLossResult(rollout=result, edit_losses=edit_losses, loss=loss)


def compute_fake_score_loss_anchor(
    generator_pipe,
    fake_score_pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    exit_step_idx: int | None = None,
    generator: torch.Generator | None = None,
    entry_type: str | None = None,
) -> FakeScoreLossResult:
    """`editing_dmd.fake_score_loss.compute_fake_score_loss`, with the
    generator samples `I_e_t` produced by the anchor-conditioned rollout
    instead of the original single-reference one. The fake-score forward
    pass itself is byte-for-byte identical to the original (`I_0`, `h_e`
    conditioning, `run_score_step`) -- see module docstring.
    """
    with torch.no_grad():
        rollout = run_self_forcing_rollout_anchor(
            generator_pipe,
            initial_image,
            instructions,
            num_inference_steps=num_inference_steps,
            generator=generator,
            exit_step_idx=exit_step_idx,
            entry_type=entry_type,
        )

    num_train_timesteps = fake_score_pipe.scheduler.config.num_train_timesteps

    edit_losses: list[FakeScoreEditLoss] = []
    for entry in rollout.entries:
        I_e_t = entry.I_e_t.detach()

        tau_prime = _sample_tau_prime(num_train_timesteps, device=I_e_t.device, generator=generator)
        sigma = _sigma_from_tau(tau_prime, num_train_timesteps, I_e_t.dtype)

        eps = torch.randn(I_e_t.shape, dtype=I_e_t.dtype, device=I_e_t.device, generator=generator)
        x_tau = (1 - sigma) * I_e_t + sigma * eps

        score_out = run_score_step(
            fake_score_pipe,
            x_tau,
            tau_prime,
            entry.spatial_shape,
            initial_image,  # I_0 -- always the rollout's original image, never entry.I_e
            entry.history,  # h_e -- this edit's cumulative/resolved instruction history
            generator=generator,
        )

        v_target = eps - I_e_t
        loss_e = F.mse_loss(score_out.v_pred, v_target)

        edit_losses.append(
            FakeScoreEditLoss(
                e=entry.e,
                tau_prime=tau_prime,
                sigma=sigma,
                I_e_t=I_e_t,
                eps=eps,
                x_tau=x_tau,
                v_pred=score_out.v_pred,
                v_target=v_target,
                loss=loss_e,
            )
        )

    loss = torch.stack([edit_loss.loss for edit_loss in edit_losses]).mean()

    return FakeScoreLossResult(rollout=rollout, edit_losses=edit_losses, loss=loss)
