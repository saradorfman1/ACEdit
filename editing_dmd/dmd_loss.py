"""Generator-side DMD loss for FLUX.2 Klein multi-edit training
(EDITING_DMD_DESIGN.md section 9; section 12, stage 8).

Implements ONLY section 9's generator surrogate loss:

    for each edit e:
        (I_e^t stays gradient-attached -- it is NOT detached)
        tau       independently sampled, sigma = tau / num_train_timesteps
        eps       fresh Gaussian noise
        x_tau     = (1 - sigma) * I_e^t + sigma * eps
        (under no_grad:)
        v_fake    = fake_score(x_tau | I_0, h_e, tau)
        v_real    = real_score(x_tau | I_0, h_e, tau)          -- identical (x_tau, I_0, h_e, tau);
                    CFG-guided iff real_guidance_scale > 1 (see below)
        x0_fake   = x_tau - sigma * v_fake
        x0_real   = x_tau - sigma * v_real
        grad      = (x0_fake - x0_real) / (mean(abs(I_e^t - x0_real)) + eps_num)
        target    = (I_e^t - grad).detach()
        loss_e    = 0.5 * mse(I_e^t, target)
    loss = mean_e(loss_e)

Explicitly OUT OF SCOPE here (EDITING_DMD_DESIGN.md section 12, stage 9):
optimizers, LoRA setup, EMA, checkpointing, the alternating training loop,
and any combined generator/fake-score update step. Fake-score *training*
(section 10, its own regression loss) is a separate module,
`editing_dmd.fake_score_loss`; real score is frozen and never trained.

Reuses, rather than duplicates:
  * `editing_dmd.self_forcing_rollout.run_self_forcing_rollout` for the
    generator samples `I_e^t` (section 5) -- run independently of any
    fake-score-training rollout, exactly like `editing_dmd.fake_score_loss`
    does for its own separate rollout (section 10's "separate batch/draw").
  * `editing_dmd.score_wrapper.run_score_step` for BOTH the fake- and
    real-score forward passes, including its x0 conversion
    (`x0_pred = x_tau - sigma_tau * v_pred`) -- section 9 requires this exact
    conversion "consistently for both real and fake score", which reusing
    one function for both calls enforces structurally rather than by
    convention.
  * `editing_dmd.fake_score_loss._sample_tau_prime` /
    `_sigma_from_tau` for the timestep/sigma construction -- DMD's `tau`
    (section 8) and fake-score training's `tau'` (section 10) are sampled by
    the exact same law (fresh, independent, uniform on
    `0..num_train_timesteps`, unshifted `sigma = tau / num_train_timesteps`
    convention); reusing the existing, already-tested implementation avoids
    a second copy of the same one-line formula.

Classifier-free guidance (`real_guidance_scale`, EDITING_DMD_DESIGN.md
section 9): applied to REAL score only, via `run_score_step`'s
`guidance_scale` (negative prompt `""`, same `I_0` reference, diffusers'
`v_neg + g * (v_cond - v_neg)` combination). This mirrors the original
Self-Forcing repo's `dmd.py::_compute_kl_grad`, which guides `real_score`
(`real_guidance_scale`) and leaves `fake_score` unguided
(`fake_guidance_scale = 0` in the released config): real score defines the
DMD target (the guided teacher distribution), while fake score must track
the generator's ACTUAL output distribution -- and its unconditional branch is
never trained by `editing_dmd.fake_score_loss` anyway, so guiding it would
not describe the generator at all. The default `1.0` reproduces the
unguided behavior exactly. `normalizer` and `grad` below use the guided
`pred_real_x0`, as the original does.

Gradient ownership (EDITING_DMD_DESIGN.md section 9: "Only the generator LoRA
parameters receive gradient from this loss. `theta`'s gradient enters
exclusively through `I_e^t`'s dependency on the single step-`t` forward call"):
  * `I_e^t` is deliberately left gradient-attached throughout (never
    `.detach()`-ed) -- this is what lets the final `loss_e` backpropagate
    into the generator;
  * `tau`, `sigma`, `eps`, `x_tau`, both score forward passes, the x0
    conversions, and the DMD direction `grad` are ALL computed inside one
    `torch.no_grad()` block (matching the original Self-Forcing repo's
    `dmd.py::compute_distribution_matching_loss`, which wraps its entire
    timestep-sampling + noising + `_compute_kl_grad` sequence in one
    `with torch.no_grad():`) -- this both satisfies "score-model forwards
    must be under no_grad" and keeps `grad`'s own graph (if any leaked in
    from `I_e^t`) from ever being retained;
  * `target = (I_e^t - grad).detach()` is an extra, explicit safety net on
    top of the no_grad block above: even if `grad` somehow carried a
    graph edge back to `I_e^t` (e.g. via the normalizer term), `.detach()`
    here guarantees `target` is a plain constant before it reaches the loss;
  * `loss_e = 0.5 * mse(I_e^t, target)` is computed OUTSIDE the no_grad block
    (ambient grad mode), with `I_e^t` -- deliberately not detached -- as one
    operand and the now-constant `target` as the other. Its gradient wrt
    `I_e^t` is exactly `I_e^t - target = grad` at the point of evaluation --
    the standard DMD straight-through construction (section 9);
  * consequently, `loss.backward()` can only ever populate `.grad` on
    parameters that `I_e^t` depends on (the generator's step-`t` forward
    call) -- `fake_score_pipe`/`real_score_pipe` parameters never enter the
    autograd graph the loss is built from at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import PIL.Image
import torch
import torch.nn.functional as F

from editing_dmd.fake_score_loss import _sample_tau_prime, _sigma_from_tau
from editing_dmd.stac_conditioning import fake_score_stac_kwargs
from editing_dmd.multiref import score_I0_state, score_refs_kwargs
from editing_dmd.score_wrapper import run_score_step
from editing_dmd.self_forcing_rollout import SelfForcingRolloutResult, run_self_forcing_rollout

_NUMERICAL_EPS = 1e-8  # only to guard the DMD normalizer against division by zero


@dataclass
class DMDEditLoss:
    """One edit's generator DMD surrogate loss and every intermediate tensor
    needed to inspect/test it (EDITING_DMD_DESIGN.md section 9).
    """

    e: int
    tau: torch.Tensor  # independently sampled per edit -- never the rollout's shared exit_step_idx/t
    sigma: torch.Tensor
    I_e_t: torch.Tensor  # gradient-attached -- NEVER detached (generator's gradient path)
    eps: torch.Tensor  # fresh Gaussian noise
    x_tau: torch.Tensor  # (1 - sigma) * I_e_t + sigma * eps -- the identical sample given to both scores
    v_pred_fake: torch.Tensor
    v_pred_real: torch.Tensor
    pred_fake_x0: torch.Tensor  # x_tau - sigma * v_pred_fake
    pred_real_x0: torch.Tensor  # x_tau - sigma * v_pred_real
    grad: torch.Tensor  # DMD direction: (pred_fake_x0 - pred_real_x0) / mean(abs(I_e_t - pred_real_x0))
    target: torch.Tensor  # (I_e_t - grad).detach()
    loss: torch.Tensor  # 0.5 * mse(I_e_t, target) -- gradient-attached, flows only into I_e_t


@dataclass
class DMDLossResult:
    rollout: SelfForcingRolloutResult
    edit_losses: list[DMDEditLoss]
    loss: torch.Tensor  # mean over edits


def compute_dmd_loss(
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
    aggregated_instructions: list[str] | None = None,
    vae_roundtrip: bool = False,
    score_history: str = "i0",
    student_refs: str = "prev",
) -> DMDLossResult:
    """Compute the generator DMD surrogate loss (EDITING_DMD_DESIGN.md
    section 9) for one Self-Forcing rollout.

    `generator_pipe` (`black-forest-labs/FLUX.2-klein-4B`) produces the
    generator samples `I_e^t`; `fake_score_pipe` and `real_score_pipe` (both
    `black-forest-labs/FLUX.2-klein-base-4B`) are evaluated under `no_grad`
    only, to build the DMD direction that supervises the generator -- neither
    score network is trained by the returned loss (see module docstring on
    gradient ownership).

    Every edit's score calls condition on the original `initial_image` (never
    a previous edit's output -- section 7) and that edit's own history
    `entry.history` (`h_e`, resolved per `entry_type` -- see
    `editing_dmd.self_forcing_rollout.run_self_forcing_rollout`), with an
    independently sampled `tau` per edit (never the rollout's shared
    `exit_step_idx`/`t`). The exact same `x_tau`, `tau`, `initial_image`,
    `entry.history` are passed to both score calls (section 8: "the exact
    same `x_{e,tau}`, `tau`, `I_0`, `h_e` are used for both score model
    calls").

    `real_guidance_scale > 1` applies classifier-free guidance to the real
    score call only (module docstring); fake score is always unguided.

    `aggregated_instructions`, if supplied, select one resolved target per
    edit instead of the cumulative/type-resolved history, identically for
    both scores. The generator still uses the local instructions.
    """
    result = run_self_forcing_rollout(
        generator_pipe,
        initial_image,
        instructions,
        num_inference_steps=num_inference_steps,
        generator=generator,
        exit_step_idx=exit_step_idx,
        entry_type=entry_type,
        aggregated_instructions=aggregated_instructions,
        vae_roundtrip=vae_roundtrip,
        student_refs=student_refs,
    )

    num_train_timesteps = fake_score_pipe.scheduler.config.num_train_timesteps
    # score_history="prev" (editing_dmd.multiref): from edit 2 on both scores see [I_0, I_(e-1)] with the labelled
    # prompt; "i0" (default) is the unchanged run_score_step(I_0, h_e) call.
    I_0_state = score_I0_state(score_history, vae_roundtrip, fake_score_pipe, initial_image)

    edit_losses: list[DMDEditLoss] = []
    for entry in result.entries:
        I_e_t = entry.I_e_t  # deliberately NOT detached -- see module docstring

        with torch.no_grad():
            tau = _sample_tau_prime(num_train_timesteps, device=I_e_t.device, generator=generator)
            sigma = _sigma_from_tau(tau, num_train_timesteps, I_e_t.dtype)

            eps_noise = torch.randn(I_e_t.shape, dtype=I_e_t.dtype, device=I_e_t.device, generator=generator)
            x_tau = (1 - sigma) * I_e_t + sigma * eps_noise

            refs = score_refs_kwargs(score_history, I_0_state, result.entries, entry)
            fake_out = run_score_step(
                fake_score_pipe, x_tau, tau, entry.spatial_shape, initial_image, entry.history,
                generator=generator, **fake_score_stac_kwargs(fake_score_pipe, entry), **refs,
            )
            real_out = run_score_step(
                real_score_pipe, x_tau, tau, entry.spatial_shape, initial_image, entry.history,
                generator=generator, guidance_scale=real_guidance_scale, **refs,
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
