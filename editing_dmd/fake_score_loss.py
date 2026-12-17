"""Fake-score training loss for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 10; section 12, stage 7).

Implements ONLY section 10's fake-score regression loss:

    for each edit e:
        x_tau  = (1 - sigma) * I_e^t.detach() + sigma * eps        (sigma = tau' / num_train_timesteps,
                                                                     the resolved unshifted convention --
                                                                     see editing_dmd.score_wrapper's module
                                                                     docstring)
        v_pred = fake_score(x_tau | I_0, h_e, tau')
        v_target = eps - I_e^t.detach()
        loss_e = mse(v_pred, v_target)
    loss = mean_e(loss_e)

Explicitly OUT OF SCOPE here (EDITING_DMD_DESIGN.md section 12, stages 8-9):
the generator DMD loss (section 9: real-score guidance, the KL-grad
construction, the straight-through generator surrogate loss), LoRA setup,
optimizers, and the alternating training loop. Real score never appears in
this module at all -- fake-score training (section 10) does not use it.

Reuses, rather than duplicates:
  * `editing_dmd.self_forcing_rollout.run_self_forcing_rollout` for the
    generator samples `I_e^t` (section 5) -- run once per call, independently
    of any generator-update rollout (section 10: "run independently of the
    generator-update rollout, mirroring the original repo's separate
    `critic_loss` rollout call").
  * `editing_dmd.score_wrapper.run_score_step` for the fake-score forward
    pass itself -- identical conditioning path (`I_0`, `h_e`, `tau'`) and
    identical `tau -> sigma` convention as already implemented and verified
    there. No FLUX-specific tensor math is reimplemented in this module.

Gradient ownership (EDITING_DMD_DESIGN.md section 10: "Only fake-score LoRA
parameters receive gradient from this loss"):
  * the rollout that produces `I_e^t` is run under `torch.no_grad()`, AND
    each `I_e^t` is additionally, explicitly `.detach()`-ed before use here --
    belt and suspenders: `run_self_forcing_edit` now builds its selected-step
    graph only when the caller has grad enabled, so under this outer
    `no_grad()` there is no graph back to the *generator's* parameters (it
    used to build one anyway and keep it alive -- an OOM on 20B models); the
    explicit `.detach()` still guarantees it,
    and is what keeps `theta` (generator) untouched by this loss;
  * `tau'`, `eps`, and the resulting `x_tau` are all built from that detached
    `I_e^t` plus fresh, non-grad-requiring tensors -- nothing here re-attaches
    a generator-parameter graph;
  * `run_score_step` (fake_score) is called with gradients enabled (the
    ambient mode -- it forces no grad context of its own, matching
    `klein_transformer_step`'s contract), so the only parameters that can
    receive gradient from `loss.backward()` are `fake_score_pipe.transformer`'s
    (and any other trainable submodule of the fake-score pipeline).
"""

from __future__ import annotations

from dataclasses import dataclass

import PIL.Image
import torch
import torch.nn.functional as F

from editing_dmd.stac_conditioning import fake_score_stac_kwargs
from editing_dmd.multiref import score_I0_state, score_refs_kwargs
from editing_dmd.score_wrapper import run_score_step
from editing_dmd.self_forcing_rollout import SelfForcingRolloutResult, run_self_forcing_rollout


def _sample_tau_prime(
    num_train_timesteps: int,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Independently sample one fresh fake-score noise timestep `tau'`
    (EDITING_DMD_DESIGN.md section 10), uniformly on the raw 0..num_train_timesteps
    diffusion-timestep scale -- the same scale `tau`/`sigma_tau` already use in
    `editing_dmd.score_wrapper` -- and fully independent of the generator
    rollout's shared `exit_step_idx`/`t` (section 8: "`t` and `tau` are
    sampled independently and are never coupled").

    Mirrors the original Self-Forcing repo's own timestep sampling
    (`model/base.py::BaseModel._get_timestep`, `torch.randint(min_timestep,
    max_timestep, ...)`): a plain uniform integer draw, not a lookup into any
    per-resolution inference schedule.
    """
    return torch.randint(0, num_train_timesteps, (), device=device, generator=generator).to(torch.float32)


def _sigma_from_tau(tau: torch.Tensor, num_train_timesteps: int, dtype: torch.dtype) -> torch.Tensor:
    """`sigma = tau / num_train_timesteps` -- the resolved, unshifted FLUX
    training-time convention (see `editing_dmd.score_wrapper`'s module
    docstring for the grounding: this is exactly what
    `FlowMatchEulerDiscreteScheduler.__init__` leaves `self.sigmas` as for a
    `use_dynamic_shifting=True` checkpoint, which is what the official FLUX.2
    Klein `train_dreambooth_lora_flux2_klein.py` example itself uses for
    training-time noise). Duplicated here (rather than imported) only because
    it is a one-line scalar formula, exactly mirroring
    `run_score_step`'s own internal `sigma_tau` computation -- no FLUX-specific
    tensor math is being reimplemented.
    """
    return (tau / num_train_timesteps).to(dtype)


@dataclass
class FakeScoreEditLoss:
    """One edit's fake-score regression loss and every intermediate tensor
    needed to inspect/test it (EDITING_DMD_DESIGN.md section 10).
    """

    e: int
    tau_prime: torch.Tensor  # independently sampled per edit
    sigma: torch.Tensor
    I_e_t: torch.Tensor  # entry.I_e_t.detach() -- the generator sample this edit's loss supervises fake_score against
    eps: torch.Tensor  # fresh Gaussian noise
    x_tau: torch.Tensor  # (1 - sigma) * I_e_t + sigma * eps
    v_pred: torch.Tensor  # fake_score's velocity prediction, gradient-attached
    v_target: torch.Tensor  # eps - I_e_t
    loss: torch.Tensor  # mse(v_pred, v_target)


@dataclass
class FakeScoreLossResult:
    rollout: SelfForcingRolloutResult
    edit_losses: list[FakeScoreEditLoss]
    loss: torch.Tensor  # mean over edits


def compute_fake_score_loss(
    generator_pipe,
    fake_score_pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    exit_step_idx: int | None = None,
    generator: torch.Generator | None = None,
    entry_type: str | None = None,
    aggregated_instructions: list[str] | None = None,
    vae_roundtrip: bool = False,
    score_history: str = "i0",
    student_refs: str = "prev",
) -> FakeScoreLossResult:
    """Compute the fake-score training loss (EDITING_DMD_DESIGN.md section 10)
    for one Self-Forcing rollout.

    `generator_pipe` (`black-forest-labs/FLUX.2-klein-4B`) produces the
    generator samples `I_e^t` under `no_grad` (see module docstring on
    gradient ownership); `fake_score_pipe`
    (`black-forest-labs/FLUX.2-klein-base-4B`) is the network actually being
    trained by the returned loss.

    Every edit's score call conditions on the original `initial_image` (never
    a previous edit's output -- section 7/10) and that edit's own history
    `entry.history` (`h_e`, resolved per `entry_type` -- see
    `editing_dmd.self_forcing_rollout.run_self_forcing_rollout`), with an
    independently sampled `tau'` per edit (never the rollout's shared
    `exit_step_idx`/`t`).
    `aggregated_instructions`, if supplied, select one resolved target per
    edit instead of the cumulative/type-resolved history. Generator edits
    still use only the local instructions.
    """
    with torch.no_grad():
        rollout = run_self_forcing_rollout(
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
    # score_history="prev": [I_0, I_(e-1)] + labelled prompt from edit 2 on, the references the DMD loss gives both scores
    I_0_state = score_I0_state(score_history, vae_roundtrip, fake_score_pipe, initial_image)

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
            entry.history,  # h_e -- this edit's cumulative instruction history
            generator=generator,
            **fake_score_stac_kwargs(fake_score_pipe, entry),
            **score_refs_kwargs(score_history, I_0_state, rollout.entries, entry),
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
