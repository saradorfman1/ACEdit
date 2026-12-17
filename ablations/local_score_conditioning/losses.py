"""Local-score-conditioning ablation of the DMD / fake-score losses.

Same rollout, same noised tensor, same loss math, same no_grad/gradient-
ownership structure as `editing_dmd.dmd_loss`/`editing_dmd.fake_score_loss`.
The only change: real/fake score conditioning is switched from
`(I_0, h_e)` to the generator's own local conditioning for edit e --
`(entry.I_e_{-1} or I_0, entry.instruction)` -- with reference propagated
via the same no-VAE-roundtrip `EditState` path the generator itself uses.

Reuses `editing_dmd.self_forcing_rollout.run_self_forcing_rollout` for the
rollout, `editing_dmd.klein_editor`'s reference-token plumbing
(`reference_from_edit_state`, `_derive_klein_dimensions`, `_unpack_spatial`,
`klein_transformer_step`), `editing_dmd.fake_score_loss`'s tau/tau' sampling
(`_sample_tau_prime`, `_sigma_from_tau`), and both existing result
dataclasses (`DMDEditLoss`/`DMDLossResult`, `FakeScoreEditLoss`/
`FakeScoreLossResult` -- neither stores conditioning, only tensors/scalars,
so they apply unchanged here). Only the score-model call itself
(`run_score_step_local`, replacing `editing_dmd.score_wrapper.run_score_step`)
and the two loss-loop bodies (which need the per-edit reference-threading
`run_self_forcing_rollout` itself already does, re-applied here against
already-produced rollout entries) are duplicated, since none of the
originals expose a conditioning-injection point.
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
from editing_dmd.klein_editor import (  # noqa: E402
    EditState,
    _derive_klein_dimensions,
    _unpack_spatial,
    klein_transformer_step,
    reference_from_edit_state,
)
from editing_dmd.score_wrapper import ScoreOutput  # noqa: E402
from editing_dmd.self_forcing_rollout import SelfForcingRolloutResult, run_self_forcing_rollout  # noqa: E402


@torch.no_grad()
def _prepare_local_score_inputs(
    pipe,
    x_tau: torch.Tensor,
    spatial_shape: tuple[int, int, int],
    instruction: str,
    *,
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    generator: torch.Generator | None = None,
):
    """Local-conditioning counterpart of `score_wrapper._prepare_score_inputs`:
    text is `instruction` alone (never cumulative history), and the reference
    is either a real image (edit 1) or a prior edit's `EditState` via
    `reference_from_edit_state` (edit e>1) -- the same dual-reference
    contract as `klein_editor._prepare_edit_inputs`.
    """
    if (reference_image is None) == (reference_state is None):
        raise ValueError("pass exactly one of reference_image / reference_state")

    device = pipe._execution_device
    prompt_embeds, text_ids = pipe.encode_prompt(prompt=instruction, device=device)

    if reference_state is not None:
        ref_tokens, ref_ids = reference_from_edit_state(pipe, reference_state)
    else:
        _, _, processed = _derive_klein_dimensions(pipe, reference_image)
        ref_tokens, ref_ids = pipe.prepare_image_latents(
            images=[processed], batch_size=1, generator=generator, device=device, dtype=pipe.vae.dtype,
        )

    spatial = _unpack_spatial(x_tau, spatial_shape)
    latent_ids = pipe._prepare_latent_ids(spatial).to(device)
    joint_attention_kwargs = getattr(pipe, "_attention_kwargs", None)

    return prompt_embeds, text_ids, ref_tokens, ref_ids, latent_ids, joint_attention_kwargs


def run_score_step_local(
    pipe,
    x_tau: torch.Tensor,
    tau: torch.Tensor | float,
    spatial_shape: tuple[int, int, int],
    instruction: str,
    *,
    reference_image: PIL.Image.Image | None = None,
    reference_state: EditState | None = None,
    generator: torch.Generator | None = None,
) -> ScoreOutput:
    """`run_score_step`'s local-conditioning counterpart -- identical x0
    conversion and tau/sigma handling, applied to locally-conditioned
    ref_tokens/ref_ids/prompt_embeds instead of `(I_0, h_e)`-derived ones.
    """
    prompt_embeds, text_ids, ref_tokens, ref_ids, latent_ids, joint_attention_kwargs = _prepare_local_score_inputs(
        pipe, x_tau, spatial_shape, instruction,
        reference_image=reference_image, reference_state=reference_state, generator=generator,
    )

    device = x_tau.device
    tau_tensor = tau if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), device=device)
    tau_tensor = tau_tensor.to(device=device).reshape(())

    v_pred = klein_transformer_step(
        pipe, x_tau, tau_tensor, ref_tokens, ref_ids, latent_ids, prompt_embeds, text_ids, joint_attention_kwargs,
    )

    sigma_tau = (tau_tensor / pipe.scheduler.config.num_train_timesteps).to(x_tau.dtype)
    x0_pred = x_tau - sigma_tau * v_pred

    return ScoreOutput(v_pred=v_pred, x0_pred=x0_pred, tau=tau_tensor, sigma_tau=sigma_tau, cumulative_prompt=instruction)


def _local_reference(prev_image: PIL.Image.Image | None, prev_state: EditState | None):
    """Edit e's local reference: `prev_image` for e==1 (I_0), else
    `prev_state` (edit e-1's detached, fully-completed `I_e`) -- the exact
    reference-threading `run_self_forcing_rollout` itself performs
    (`self_forcing_rollout.py`, the `reference_state = entry.I_e` loop),
    reapplied here against the already-produced rollout entries.
    """
    return (prev_image, None) if prev_state is None else (None, prev_state)


def compute_dmd_loss_local(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    exit_step_idx: int | None = None,
    generator: torch.Generator | None = None,
) -> DMDLossResult:
    """`dmd_loss.compute_dmd_loss`, with real/fake score conditioned on the
    generator's own local `(reference, instruction)` for each edit instead of
    `(I_0, h_e)`. See module docstring.
    """
    result = run_self_forcing_rollout(
        generator_pipe, initial_image, instructions,
        num_inference_steps=num_inference_steps, generator=generator, exit_step_idx=exit_step_idx,
    )

    num_train_timesteps = fake_score_pipe.scheduler.config.num_train_timesteps

    edit_losses: list[DMDEditLoss] = []
    prev_image, prev_state = initial_image, None
    for entry in result.entries:
        I_e_t = entry.I_e_t  # deliberately NOT detached -- generator's gradient path
        ref_image, ref_state = _local_reference(prev_image, prev_state)

        with torch.no_grad():
            tau = _sample_tau_prime(num_train_timesteps, device=I_e_t.device, generator=generator)
            sigma = _sigma_from_tau(tau, num_train_timesteps, I_e_t.dtype)

            eps_noise = torch.randn(I_e_t.shape, dtype=I_e_t.dtype, device=I_e_t.device, generator=generator)
            x_tau = (1 - sigma) * I_e_t + sigma * eps_noise

            fake_out = run_score_step_local(
                fake_score_pipe, x_tau, tau, entry.spatial_shape, entry.instruction,
                reference_image=ref_image, reference_state=ref_state, generator=generator,
            )
            real_out = run_score_step_local(
                real_score_pipe, x_tau, tau, entry.spatial_shape, entry.instruction,
                reference_image=ref_image, reference_state=ref_state, generator=generator,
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
                e=entry.e, tau=tau, sigma=sigma, I_e_t=I_e_t, eps=eps_noise, x_tau=x_tau,
                v_pred_fake=fake_out.v_pred, v_pred_real=real_out.v_pred,
                pred_fake_x0=pred_fake_x0, pred_real_x0=pred_real_x0,
                grad=grad, target=target, loss=loss_e,
            )
        )
        prev_image, prev_state = None, entry.I_e

    loss = torch.stack([edit_loss.loss for edit_loss in edit_losses]).mean()
    return DMDLossResult(rollout=result, edit_losses=edit_losses, loss=loss)


def compute_fake_score_loss_local(
    generator_pipe,
    fake_score_pipe,
    initial_image: PIL.Image.Image,
    instructions: list[str],
    *,
    num_inference_steps: int = 4,
    exit_step_idx: int | None = None,
    generator: torch.Generator | None = None,
) -> FakeScoreLossResult:
    """`fake_score_loss.compute_fake_score_loss`, with the fake-score forward
    pass conditioned on the generator's own local `(reference, instruction)`
    for each edit instead of `(I_0, h_e)`. See module docstring.
    """
    with torch.no_grad():
        rollout = run_self_forcing_rollout(
            generator_pipe, initial_image, instructions,
            num_inference_steps=num_inference_steps, generator=generator, exit_step_idx=exit_step_idx,
        )

    num_train_timesteps = fake_score_pipe.scheduler.config.num_train_timesteps

    edit_losses: list[FakeScoreEditLoss] = []
    prev_image, prev_state = initial_image, None
    for entry in rollout.entries:
        I_e_t = entry.I_e_t.detach()
        ref_image, ref_state = _local_reference(prev_image, prev_state)

        tau_prime = _sample_tau_prime(num_train_timesteps, device=I_e_t.device, generator=generator)
        sigma = _sigma_from_tau(tau_prime, num_train_timesteps, I_e_t.dtype)

        eps = torch.randn(I_e_t.shape, dtype=I_e_t.dtype, device=I_e_t.device, generator=generator)
        x_tau = (1 - sigma) * I_e_t + sigma * eps

        score_out = run_score_step_local(
            fake_score_pipe, x_tau, tau_prime, entry.spatial_shape, entry.instruction,
            reference_image=ref_image, reference_state=ref_state, generator=generator,
        )

        v_target = eps - I_e_t
        loss_e = F.mse_loss(score_out.v_pred, v_target)

        edit_losses.append(
            FakeScoreEditLoss(
                e=entry.e, tau_prime=tau_prime, sigma=sigma, I_e_t=I_e_t, eps=eps, x_tau=x_tau,
                v_pred=score_out.v_pred, v_target=v_target, loss=loss_e,
            )
        )
        prev_image, prev_state = None, entry.I_e

    loss = torch.stack([edit_loss.loss for edit_loss in edit_losses]).mean()
    return FakeScoreLossResult(rollout=rollout, edit_losses=edit_losses, loss=loss)
