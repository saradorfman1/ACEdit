"""Real/fake score-model inference wrapper for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 7 conditioning, section 8 timestep handling,
and section 9's x0-conversion formula only -- see section 12, stage 6).

Implements ONLY the minimal score-model forward-pass wrapper: given a noisy
generated latent `x_tau`, the original image `I_0` as reference, the
cumulative instruction history `h_e`, and a DMD noise timestep `tau`, runs
one `black-forest-labs/FLUX.2-klein-base-4B` transformer forward pass and
returns both the raw velocity prediction `v_pred` and the x0 estimate
`x0_pred = x_tau - sigma_tau * v_pred`.

Explicitly OUT OF SCOPE here (EDITING_DMD_DESIGN.md section 12, stages 7-9):
the DMD loss itself (section 9's gradient/surrogate-loss construction), the
fake-score regression loss (section 10), LoRA, optimizers, training loops,
and the `x_{e,tau} = (1 - sigma_tau) * I_e^t + sigma_tau * epsilon` noise
construction (section 8) that produces `x_tau` in the first place -- that
belongs to the not-yet-implemented loss code; this module only *consumes*
an already-noised `x_tau`, exactly as `klein_transformer_step` only
*consumes* an already-noised `latents` and never builds it. No generator
rollout logic (fresh-noise sampling, multi-step trajectories, exit-step
selection) appears here at all.

Default real/fake score conditioning is shared. The optional fake-score
STAC tokens (`editing_dmd.stac_conditioning`) are appended to the text
sequence AFTER the no-grad setup; only a transformer with an attached
`stac_conditioner` receives them.

Without that opt-in, real score and fake score are NOT distinguished here:
both are `black-forest-labs/FLUX.2-klein-base-4B` (EDITING_DMD_DESIGN.md
section 3), and section 7 requires them to receive *identical* conditioning.
That identity is enforced structurally by having exactly one function,
`run_score_step`, that both use -- "real_score(...)" and "fake_score(...)"
are simply `run_score_step(real_score_pipe, ...)` and
`run_score_step(fake_score_pipe, ...)` against two separately loaded
pipeline instances. (Only later -- fake-score training, section 10 -- do the
two pipelines' *weights* diverge, once fake score's LoRA starts updating;
nothing here anticipates that.)

CLASSIFIER-FREE GUIDANCE (`guidance_scale`, EDITING_DMD_DESIGN.md section 9):
off by default (`guidance_scale=1.0` runs exactly the single conditional
forward pass above). With `guidance_scale > 1` -- the same
`do_classifier_free_guidance = guidance_scale > 1` gate diffusers'
`Flux2KleinPipeline.__call__` uses -- a second forward pass runs on the
identical `x_tau`/`tau`/`I_0` reference with the negative prompt `""`, and
the two velocities are combined with diffusers' own Klein formula,
`v = v_neg + guidance_scale * (v_cond - v_neg)` (the same combination
`editing_dmd.klein_editor_cfg` uses at inference). The negative branch drops
only the TEXT conditioning (`h_e`); the image reference `I_0` is kept, again
matching diffusers. Which score model is guided is the caller's choice, not
this module's: `editing_dmd.dmd_loss` guides real score only.

Reuses `editing_dmd.klein_editor`'s already-verified plumbing rather than
duplicating it: `_derive_klein_dimensions` + `pipe.prepare_image_latents`
for `I_0` (section 7's reference -- always the original image, never a
prior edit's output), `_unpack_spatial` to recover `x_tau`'s spatial shape
for `pipe._prepare_latent_ids`, and `klein_transformer_step` for the
transformer forward pass itself -- untouched, so this wrapper adds no new
tensor math beyond the x0 conversion and the timestep/sigma handling below.

TAU -> MODEL TIMESTEP / SIGMA_TAU (an implementation choice flagged as an
ambiguity in the accompanying report -- EDITING_DMD_DESIGN.md section 8
specifies the noise-application formula and tau/t independence, but not this
exact analytic mapping): `tau` is accepted on the same raw diffusion-timestep
scale already used for `t` throughout this codebase (`editing_dmd.klein_editor`
/ `editing_dmd.self_forcing_rollout`'s `t = timesteps[exit_step_idx]`,
roughly 0..1000, matching `scheduler.config.num_train_timesteps`) rather than
as a pre-normalized [0, 1] fraction. It is passed directly (after
`.expand(...)`) as the model `timestep` argument into `klein_transformer_step`,
which internally divides by 1000 before the transformer call -- exactly the
same handling already verified for the generator's own `t`.

`sigma_tau` is computed as `tau / scheduler.config.num_train_timesteps`: the
*unshifted* linear identity the scheduler class itself defines
(`FlowMatchEulerDiscreteScheduler._sigma_to_t(sigma) = sigma *
num_train_timesteps`, inverted here) -- deliberately NOT the
resolution-dependent dynamic-shift schedule
(`use_dynamic_shifting`/`mu`/`retrieve_timesteps`) the generator's own
4-step *inference* schedule goes through. `black-forest-labs/FLUX.2-klein-base-4B`'s
own scheduler config confirms `use_dynamic_shifting: true, shift: 3.0` (read
directly, not assumed), so this is a real, deliberate divergence: that
dynamic-shift machinery exists specifically to redistribute a small number of
discrete *inference* steps unevenly across [0, 1], which is not what `tau` is
-- `tau` here is a single, independently sampled *training-time* noise level.
Building the resolution-dependent `mu` a dynamic-shift mapping would need is
rollout-shaped logic (it needs an image token count), which this single-call
wrapper deliberately does not do.
"""

from __future__ import annotations

from dataclasses import dataclass

import PIL.Image
import torch

from editing_dmd.stac_conditioning import append_stac_tokens, append_stac_tokens_fibo
from editing_dmd import fibo_editor
from editing_dmd.klein_editor import _derive_klein_dimensions, _unpack_spatial, klein_transformer_step
from editing_dmd.multiref import references_to_tokens


def cumulative_instruction_prompt(h_e: list[str]) -> str:
    """Deterministically join the cumulative instruction history `h_e`
    (EDITING_DMD_DESIGN.md sections 2 and 7, `h_e = [c_1, ..., c_e]`) into
    the single text prompt the score models are conditioned on -- each
    instruction as its own sentence, in order. In aggregated mode `h_e`
    contains one explicit rewritten target, so no raw history is appended.
    Simple and deterministic, per
    spec; EDITING_DMD_DESIGN.md does not prescribe an exact format (flagged
    as an ambiguity in the implementation report).
    """
    if not h_e:
        raise ValueError("h_e must contain at least one instruction")
    return ". ".join(instr.strip().rstrip(".") for instr in h_e) + "."


@dataclass
class _ScoreSetup:
    """Everything one score-model call's transformer forward pass needs,
    computed once up front. Mirrors `klein_editor._EditSetup`'s split
    (no-grad setup vs. grad-neutral transformer call), but for a single
    given timestep/latent rather than a multi-step trajectory.
    """

    prompt_embeds: torch.Tensor
    text_ids: torch.Tensor
    ref_tokens: torch.Tensor
    ref_ids: torch.Tensor
    latent_ids: torch.Tensor
    joint_attention_kwargs: dict | None
    cumulative_prompt: str
    negative_prompt_embeds: torch.Tensor | None = None  # only set when CFG is on
    negative_text_ids: torch.Tensor | None = None


@torch.no_grad()
def _prepare_score_inputs(
    pipe,
    I_0: PIL.Image.Image,
    h_e: list[str],
    x_tau: torch.Tensor,
    spatial_shape: tuple[int, int, int],
    *,
    generator: torch.Generator | None = None,
    encode_negative_prompt: bool = False,
    references: list | None = None,
    prompt: str | None = None,
) -> _ScoreSetup:
    """Shared no-grad setup for one score-model call: cumulative-instruction
    text encoding, `I_0` reference-token construction (always the original
    image -- section 7 -- via the same `prepare_image_latents` path
    `editing_dmd.klein_editor` uses for the generator's edit-1 reference,
    never any prior edit's output), and `x_tau`'s position ids.

    `x_tau` is consumed as-is (already in packed latent space, per the
    caller's `spatial_shape`) -- this module never generates or noises a
    latent itself; that is section 8's job, not yet implemented.

    Decorated `@torch.no_grad()` directly, matching
    `klein_editor._prepare_edit_inputs`: none of this setup is meant to
    carry a gradient, regardless of the caller's autograd context.
    """
    device = pipe._execution_device

    cumulative_prompt = prompt if prompt is not None else cumulative_instruction_prompt(h_e)
    prompt_embeds, text_ids = pipe.encode_prompt(prompt=cumulative_prompt, device=device)

    if references is not None:  # --score-history prev (editing_dmd.multiref): an explicit list of reference states
        ref_tokens, ref_ids = references_to_tokens(pipe, references)
    else:
        _, _, processed = _derive_klein_dimensions(pipe, I_0)
        ref_tokens, ref_ids = pipe.prepare_image_latents(
            images=[processed], batch_size=1, generator=generator, device=device, dtype=pipe.vae.dtype,
        )

    spatial = _unpack_spatial(x_tau, spatial_shape)
    latent_ids = pipe._prepare_latent_ids(spatial).to(device)

    joint_attention_kwargs = getattr(pipe, "_attention_kwargs", None)

    negative_prompt_embeds = negative_text_ids = None
    if encode_negative_prompt:
        negative_prompt_embeds, negative_text_ids = pipe.encode_prompt(prompt="", device=device)

    return _ScoreSetup(
        prompt_embeds=prompt_embeds,
        text_ids=text_ids,
        ref_tokens=ref_tokens,
        ref_ids=ref_ids,
        latent_ids=latent_ids,
        joint_attention_kwargs=joint_attention_kwargs,
        cumulative_prompt=cumulative_prompt,
        negative_prompt_embeds=negative_prompt_embeds,
        negative_text_ids=negative_text_ids,
    )


@dataclass
class ScoreOutput:
    """One score-model call's raw output (EDITING_DMD_DESIGN.md section 9's
    x0-conversion formula only -- no DMD gradient/loss here).
    """

    v_pred: torch.Tensor  # velocity prediction, packed latent space (CFG-combined when guidance_scale > 1)
    x0_pred: torch.Tensor  # x_tau - sigma_tau * v_pred
    tau: torch.Tensor  # the model timestep actually used (see module docstring)
    sigma_tau: torch.Tensor
    cumulative_prompt: str  # h_e as encoded -- inspection/debugging only


def run_score_step(
    pipe,
    x_tau: torch.Tensor,
    tau: torch.Tensor | float,
    spatial_shape: tuple[int, int, int],
    I_0: PIL.Image.Image,
    h_e: list[str],
    *,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
    stac: dict | None = None,
    references: list | None = None,
    prompt: str | None = None,
) -> ScoreOutput:
    """One real- or fake-score forward pass (EDITING_DMD_DESIGN.md section 7:
    `score(x | I_0, h_e, tau)`). Real score and fake score are literally the
    same call -- see module docstring -- differing only in which
    `black-forest-labs/FLUX.2-klein-base-4B` pipeline instance `pipe` is.

    `references` / `prompt` (both None by default = the call above) replace
    the single `I_0` reference with a list of packed reference states and the
    joined `h_e` with an explicit text -- `--score-history prev`
    (`editing_dmd.multiref`); the negative CFG branch keeps the same
    references and drops only the text, as on the default path.

    `guidance_scale > 1` turns on classifier-free guidance (module
    docstring): one extra forward pass with the `""` negative prompt and the
    same `I_0` reference, combined as `v_neg + guidance_scale * (v_cond -
    v_neg)` before the x0 conversion. `1.0` (the default) is exactly the
    single unguided forward pass.

    Touches no autograd context itself beyond the `@torch.no_grad()`-decorated
    setup (matching `klein_transformer_step`'s own contract): the caller
    decides whether this runs under `no_grad` (DMD loss, section 9, both
    score networks) or with gradients enabled (fake-score training, section
    10) -- both are future work, not implemented here.
    """
    do_cfg = guidance_scale > 1
    if (references is not None or prompt is not None) and fibo_editor.is_fibo_pipe(pipe):
        raise NotImplementedError("multi-reference scoring is implemented for FLUX.2 Klein only")
    if fibo_editor.is_fibo_pipe(pipe):
        return _run_fibo_score_step(pipe, x_tau, tau, I_0, h_e, guidance_scale=guidance_scale, stac=stac)
    setup = _prepare_score_inputs(
        pipe, I_0, h_e, x_tau, spatial_shape, generator=generator, encode_negative_prompt=do_cfg,
        references=references, prompt=prompt,
    )

    # Fake-score STAC tokens (editing_dmd.stac_conditioning, arXiv 2610.42135): per condition (generator step, edit
    # index) N learned tokens offset by MLP(sinusoid(value)), appended to the text sequence; identity otherwise.
    setup.prompt_embeds, setup.text_ids = append_stac_tokens(pipe.transformer, setup.prompt_embeds, setup.text_ids, stac)
    if do_cfg:
        setup.negative_prompt_embeds, setup.negative_text_ids = append_stac_tokens(
            pipe.transformer, setup.negative_prompt_embeds, setup.negative_text_ids, stac)

    device = x_tau.device
    tau_tensor = tau if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), device=device)
    tau_tensor = tau_tensor.to(device=device).reshape(())

    v_pred = klein_transformer_step(
        pipe, x_tau, tau_tensor, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
        setup.prompt_embeds, setup.text_ids, setup.joint_attention_kwargs,
    )
    if do_cfg:
        v_pred_neg = klein_transformer_step(
            pipe, x_tau, tau_tensor, setup.ref_tokens, setup.ref_ids, setup.latent_ids,
            setup.negative_prompt_embeds, setup.negative_text_ids, setup.joint_attention_kwargs,
        )
        v_pred = v_pred_neg + guidance_scale * (v_pred - v_pred_neg)

    sigma_tau = (tau_tensor / pipe.scheduler.config.num_train_timesteps).to(x_tau.dtype)
    x0_pred = x_tau - sigma_tau * v_pred

    return ScoreOutput(
        v_pred=v_pred,
        x0_pred=x0_pred,
        tau=tau_tensor,
        sigma_tau=sigma_tau,
        cumulative_prompt=setup.cumulative_prompt,
    )


def _run_fibo_score_step(pipe, x_tau, tau, I_0, h_e, *, guidance_scale: float,
                         stac: dict | None = None) -> ScoreOutput:
    """Fibo 2.0 counterpart of `run_score_step`'s body: identical CFG combination,
    tau handling and x0 conversion; conditioning built by `fibo_editor`."""
    do_cfg = guidance_scale > 1
    setup = fibo_editor.prepare_score_inputs(pipe, I_0, h_e, x_tau, encode_negative_prompt_too=do_cfg)
    # Fake-score STAC tokens (editing_dmd.stac_conditioning.append_stac_tokens_fibo), AFTER the no-grad setup so the
    # fake-score regression trains them; identity for the real score and a plain fake score.
    setup.prompt_embeds, setup.prompt_mask = append_stac_tokens_fibo(
        pipe.transformer, setup.prompt_embeds, setup.prompt_mask, stac)
    if do_cfg:
        setup.negative_prompt_embeds, setup.negative_prompt_mask = append_stac_tokens_fibo(
            pipe.transformer, setup.negative_prompt_embeds, setup.negative_prompt_mask, stac)

    device = x_tau.device
    tau_tensor = tau if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), device=device)
    tau_tensor = tau_tensor.to(device=device).reshape(())

    v_pred = fibo_editor.fibo_transformer_step(
        pipe, x_tau, tau_tensor, setup.context_latents, setup.prompt_embeds, setup.prompt_mask,
    ).to(x_tau.dtype)
    if do_cfg:
        v_pred_neg = fibo_editor.fibo_transformer_step(
            pipe, x_tau, tau_tensor, setup.context_latents, setup.negative_prompt_embeds, setup.negative_prompt_mask,
        ).to(x_tau.dtype)
        v_pred = v_pred_neg + guidance_scale * (v_pred - v_pred_neg)

    sigma_tau = (tau_tensor / pipe.scheduler.config.num_train_timesteps).to(x_tau.dtype)
    x0_pred = x_tau - sigma_tau * v_pred
    return ScoreOutput(
        v_pred=v_pred, x0_pred=x0_pred, tau=tau_tensor, sigma_tau=sigma_tau, cumulative_prompt=setup.cumulative_prompt,
    )
