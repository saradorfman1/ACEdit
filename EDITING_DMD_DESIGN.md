# Editing DMD Design

The [model reported in the paper](docs/best_model.md) is generator
update 100 from `real_score_9b_student_v1/run_g2_cumulative`; its saved run
configuration and checkpoint location are recorded there.

Source of truth for the current method. Describes only the intended design as of this
writing; does not record abandoned variants or exploration history. Any later code
change should be checked against this document, and this document should be updated
(not left stale) if the design changes.

## 1. Goal

Reduce accumulated drift in repeated image editing with FLUX.2 Klein by adapting
Self-Forcing + DMD (originally built for autoregressive video generation) to multi-turn
image editing.

Each autoregressive unit is **one edit** (analogous to one video block in the original
method). At inference, the final output of edit `e` becomes the reference image for
edit `e+1`.

## 2. Notation

* `e` — edit index, `e = 1,...,E`
* `E <= 10` — number of edits in one rollout
* `c_e` — the current edit instruction (local, given only to the generator at edit `e`)
* `h_e` — score-model text conditioning: `[c_1,...,c_e]` in cumulative mode,
  or `[a_e]` in aggregated mode, where `a_e` is an authored instruction resolving
  the net effect of edits 1 through e relative to `I_0`
* `t` — generator denoising step selected for Self-Forcing/DMD supervision; **one `t`
  is sampled per rollout and shared across all edits** (analogous to
  `same_step_across_blocks=true` in the original repo)
* `tau` — an independently sampled DMD / fake-score noise timestep. `t` and `tau` are
  always distinct and never coupled.
* `I_0` — the original input image (encoded to the model's internal latent
  representation)
* `I_e^t` — the x0 prediction at generator step `t`, for edit `e`
* `I_e` — the final, full-4-step-trajectory output of edit `e`

## 3. Models

**Generator** — `black-forest-labs/FLUX.2-klein-9B`
* already 4-step distilled
* trained with LoRA

**Fake score** — `black-forest-labs/FLUX.2-klein-base-9B`
* initialized from the undistilled base checkpoint
* trained with LoRA
* tracks the current generator output distribution

**Real score** — `black-forest-labs/FLUX.2-klein-base-9B`
* initialized from the undistilled base checkpoint
* completely frozen
* provides the DMD target distribution

Generator and score models are architecturally the same family (`Flux2Transformer2DModel`,
flow-matching / `FlowMatchEulerDiscreteScheduler`), differing only in distillation state
and trainability — mirroring the original repo's `generator` (causal, distilled) vs.
`real_score`/`fake_score` (non-causal, non-distilled) split.

## 4. Edit instructions

Use only local, visually concrete, non-conflicting edits, e.g.:

* change shirt color
* change pants color
* add sunglasses
* add necklace
* add watch
* add backpack

For cumulative conditioning, do not use:

* global lighting / style / background / camera edits
* contradictory edits
* add/remove pairs of the same object
* repeated changes to the same semantic attribute within one rollout

In cumulative mode, mutually compatible edits need no separate resolved final-state
prompt: `h_e` is the ordered list of instructions applied so far. Aggregated mode
instead uses explicit rewritten targets and can represent conflicting changes or
undo operations, provided each target correctly resolves the sequence relative
to the original image. The current aggregated dataset retains the original local
edit sequences; creating a new dataset with more conflicts is a separate step.

## 5. Generator rollout

The generator is sequential and strictly local:

```
I_e = G(reference=I_{e-1}, text=c_e)
```

It never receives `h_e` — only the single current instruction `c_e` and the previous
edit's output as reference.

For every edit, run Klein's native 4-step denoising trajectory, starting from fresh
Gaussian noise, conditioned on `(reference, c_e)`.

At the sampled step `t`:
* compute the generator's velocity prediction `v` with gradient enabled;
* convert to the x0 estimate: `I_e^t = x_t - sigma_t * v`;
* retain `I_e^t` for DMD supervision (§9).

**For `e < E`:**
* detach the trajectory state immediately after step `t`;
* run the remaining native steps under `no_grad`;
* obtain the normal, fully-denoised final output `I_e`;
* `detach(I_e)` becomes the reference for edit `e+1`.

This is required because at inference, edit `e+1` is always conditioned on the
completed 4-step result of edit `e` — never on an intermediate prediction. Using
`I_e^t` as the next edit's reference would introduce a train/inference mismatch.

**For `e == E`:**
* once `I_E^t` is obtained, stop immediately;
* the remaining native steps are not run, since no later edit needs `I_E`.

No gradients propagate across edits: `I_{e-1}` is always detached before it is used as
edit `e`'s reference, so each edit's graph back to `theta` is self-contained (through its
own step-`t` forward call only). Different edits contribute independent gradients to the
same shared generator LoRA weights.

## 6. No VAE roundtrip between edits

The final generated latent must stay in the model's internal packed / normalized latent
representation when passed to the next edit. Do not decode to pixels and VAE-encode
again between edits.

This much is verified by reading the FLUX.2 Klein diffusers implementation: the
denoising loop's `latents` tensor and the reference-conditioning path's encoded image
tokens (`prepare_image_latents` / `_encode_vae_image`) live in the same space —
packed, patchified, batch-norm-normalized VAE latents. The pixel-space
decode/un-normalize/unpatchify sequence exists only to produce user-facing output at
the very end of a pipeline call; it is not part of the space the model operates in
internally. No `vae.encode`/`vae.decode` call is needed or should be added between
edits.

What is *not* yet settled is the minimal transformation required to turn `I_e` (the
denoising loop's final packed `latents`) into valid `ref_tokens` + `ref_ids` for the
next edit's reference-conditioning path. Do not assume unpack-then-repack is required —
that is one candidate, not the answer. Desired behavior, to be confirmed against the
actual FLUX API and tensor layout at implementation time:

* no VAE decode/re-encode, regardless of what else is needed;
* if the final denoising-loop latent is already directly usable as `ref_tokens` (same
  packed layout the reference path expects), reuse it as-is;
* construct `ref_ids` separately, matching whatever position-ID convention the
  reference path expects for that layout;
* only unpack/repack `I_e` if inspection of the actual FLUX API or tensor layout shows
  the reference path requires a different layout than the denoising loop produces.

**Resolved by reading the actual FLUX.2 Klein pipeline** (`_prepare_latent_ids`,
`_prepare_image_ids`, `_pack_latents` in the diffusers `Flux2KleinPipeline` — the
plain, non-KV-cache pipeline class; see the checkpoint-class note below):

* `ref_tokens` need no transformation at all — the denoising loop's final packed
  latent can be reused directly as `ref_tokens`, since it already lives in the same
  packed / patchified / batch-norm-normalized space `_encode_vae_image` produces.
* `ref_ids` can **never** be reused from the generation-time `latent_ids`, regardless
  of representation match: `_prepare_latent_ids` assigns the token(s) currently being
  generated a fixed RoPE time-coordinate `T=0`, while `_prepare_image_ids` assigns the
  i-th *reference* image `T = 10 + 10*i` — a deliberate architectural distinction
  between "the image being generated" and "reference context," unrelated to
  diffusion timestep. `ref_ids` must always be freshly computed via
  `_prepare_image_ids`.
* `_prepare_image_ids` needs its input in spatial `(1,C,H,W)` form, so a cheap,
  lossless reshape (the exact inverse of `_pack_latents`) is needed solely to
  produce that input — this is bookkeeping, not a "repack" in any lossy or
  VAE-related sense, and it never touches `ref_tokens`'s values.

Implemented in `editing_dmd/klein_editor.py::reference_from_edit_state`. **The
no-VAE-roundtrip hypothesis above is runtime-unverified**: it follows from reading
the pipeline source, but has not yet been executed against real weights (see that
module's docstring). It should be treated as unverified until design stage 12.2's
verification (`scripts/verify/verify_reference_latent_propagation.py`, comparing direct
latent propagation against an explicit VAE-roundtrip propagation for the second
edit) actually passes on real hardware — do not depend on it in training before
then.

**Checkpoint-class correction:** an earlier version of this section, and of
`editing_dmd/klein_editor.py`, was grounded in `Flux2KleinKVPipeline` — a real,
separate diffusers pipeline class with a KV-cache-optimized reference-conditioning
API (extract-then-cache reference tokens once, instead of recomputing them every
step). That was a wrong assumption about which pipeline class these checkpoints
use: reading `model_index.json` for both `black-forest-labs/FLUX.2-klein-4B` and
`black-forest-labs/FLUX.2-klein-base-4B` (the generator and real/fake-score
checkpoints named in section 3) shows both declare `Flux2KleinPipeline` — the
plain pipeline, which recomputes a full forward pass over the concatenated
`[generation tokens, reference tokens]` sequence every step, with no cross-step
cache. `editing_dmd/klein_editor.py` and both verification scripts now target
`Flux2KleinPipeline` instead. The representation-match conclusions above are
unaffected by this correction: `_prepare_latent_ids`, `_prepare_image_ids`,
`_pack_latents`, `_encode_vae_image`, and `prepare_image_latents` are byte-identical
between the two pipeline classes (both are literal copies of the same
`Flux2Pipeline` helper methods) — only the per-step control flow (concatenation
order, no KV cache, output-slicing convention) differs, which affects the
denoising loop in `run_single_edit` but not this section's claims.

## 7. Score conditioning

The score models do **not** use the previous edited image as reference. For edit `e`,
both real and fake score use:

* reference = original image `I_0` (fixed for the whole rollout)
* text = `h_e`, selected by the score-prompt mode

```
fake_score(x | I_0, h_e, tau)
real_score(x | I_0, h_e, tau)
```

Both receive identical conditioning — this is what makes their outputs directly
comparable in the DMD gradient. The intended distribution match is:

```
q_theta(I_e^t | I_0, h_e)  ->  p_real(I_e^t | I_0, h_e)
```

while the generator sample `I_e^t` itself was produced sequentially, through the chain
of previous edits (`I_0 -> I_1 -> ... -> I_{e-1} -> I_e^t`), not directly from `I_0`.

**Aggregated mode.** `--score-prompt-mode aggregated` requires an
`aggregated_instructions` list in every training-manifest entry, with exactly one
nonempty string per local edit. At edit e, both score models use only
`h_e = [aggregated_instructions[e-1]]`. For example, after "add a red parrot"
then "make it blue," the second score prompt is "add a blue parrot." Targets
describe the net changes from `I_0`, not an instruction to modify `I_{e-1}`.
The generator still receives `c_e` and its previous detached result. Explicit
aggregates take precedence over the no-op/cycle history rules below. They are
precomputed dataset content; no language model rewrites prompts during training.

The default `--score-prompt-mode cumulative` preserves the existing history rules,
including no-op/cycle handling, and ignores optional aggregates. See
[aggregated-prompt training](docs/aggregated_prompt_training.md) for the dataset,
generation provenance, and command. The best-model manifest/config record the
earlier cumulative run and are preserved unchanged.

**Resolved-history exception (no-op / cycle manifest entries, cumulative mode).**
Using `h_e` as the raw, growing cumulative instruction list assumes all edits in a
rollout are mutually compatible (section 4), in which case there is no separate
resolved final-state prompt. Manifest entries tagged `"no-op"` or `"cycle"`
(`editing_dmd.dataset.VALID_ENTRY_TYPES`) are the deliberate exception: their
instruction chains are not mutually-compatible edits building up a state, but a
constant (no-op) or periodic (cycle) sequence whose *net effect at edit `e`* is
exactly representable by a single instruction, never the growing list. For these
entry types, `h_e` collapses to one instruction:

* `"no-op"`: `h_e = [c_e]` — every `c_e` in a no-op entry is already the same
  instruction, so this is identical to `h_e = [c_1] = ... = [c_e]`.
* `"cycle"` (alternating add/remove pairs, `c_1` = "Add X", `c_2` = "Remove X",
  `c_3` = "Add X", ...): `h_e = [c_e]` (the "add" instruction) when `e` is odd,
  and `h_e = [NO_OP_INSTRUCTION]` — a fixed canonical no-op sentence, **not**
  `c_e`, which at even `e` is literally "Remove X" — when `e` is even. This is
  because the net effect of an even number of add/remove edits is no change
  from `I_0`; the resolved instruction reflects that net effect, not the local
  "Remove X" wording. Both odd and even branches keep the reference image as
  `I_0` (unchanged from the general rule above) — only the text changes.

This directly determines what both real- and fake-score are trained against on
the reverse ("remove") half of a cycle rollout: the frozen real_score, asked
"no-op from `I_0`," naturally predicts `x0 ~ I_0` — exactly the DMD target that
pulls the generator's actual reverse-edit output toward restoring the original
image. fake_score's own regression loss (section 10) is conditioned identically
(`I_0`, `NO_OP_INSTRUCTION`) and regresses toward whatever the generator
currently produces there — the same mechanism it already uses for every other
edit, just fed the resolved `h_e` instead of the raw cumulative history.

The *generator's* own conditioning (`c_e`, this section's opening formula) is
completely unaffected by manifest `type` — it always receives only the current
local instruction, exactly as authored in the manifest ("Add X"/"Remove X" for
cycle, the no-op sentence for no-op).

## 8. DMD timestep

`t` and `tau` are sampled independently and are never coupled — `t` selects which
internal generator denoising step receives supervision; `tau` is the separate noise
level at which the score models evaluate the resulting sample. This matches the
released Self-Forcing DMD config (`ts_schedule: false`), which decouples the two.

After obtaining `I_e^t`, independently sample `tau` and Gaussian noise `epsilon`, and
construct the noisy sample using the FLUX rectified-flow convention:

```
x_{e,tau} = (1 - sigma_tau) * I_e^t + sigma_tau * epsilon
```

The exact same `x_{e,tau}`, `tau`, `I_0`, `h_e` are used for both score model calls.

## 9. Generator DMD loss

Use the original Self-Forcing / DMD construction, unchanged in structure:

* both score networks are evaluated under `no_grad`;
* their raw FLUX outputs (velocity predictions) are converted to x0 predictions via
  `x0 = x_tau - sigma_tau * v_pred`, consistently for both real and fake score, before
  taking the DMD difference (the original repo compares x0 predictions, not raw
  velocity/flow predictions — the FLUX wrapper must reproduce this conversion itself,
  since FLUX's transformer only natively returns velocity);
* the DMD direction and its normalization use the same construction as the original:
  `grad = (pred_fake_x0 - pred_real_x0) / mean(|I_e^t - pred_real_x0|)`;
* the generator loss is the same surrogate/straight-through form:
  `loss_e = 0.5 * mse(I_e^t, stopgrad(I_e^t - grad))`, summed or averaged over `e`.

**Classifier-free guidance — real score only.** As in the original Self-Forcing DMD
(`real_guidance_scale` on `real_score`, `fake_guidance_scale = 0` in the released config),
the real score's prediction is CFG-guided and the fake score's is not:

* real score: a second forward pass on the identical `x_{e,tau}`, `tau`, and `I_0`
  reference, with the negative prompt `""` in place of `h_e`; the two velocities are
  combined with diffusers' Klein formula `v = v_neg + g * (v_cond - v_neg)` *before* the
  x0 conversion. Only the text conditioning is dropped — `I_0` stays as the reference,
  matching `Flux2KleinPipeline`'s own CFG. `pred_real_x0` (and therefore the DMD
  normalizer) is the guided prediction.
* fake score: always unguided. It must track the generator's *actual* output
  distribution for `s_fake - s_real` to be the KL gradient, and its unconditional branch
  is never trained (§10 conditions only on `(I_0, h_e)`), so a guided fake prediction
  would not describe the generator.

`g` is `--real-guidance-scale`; `1.0` means unguided (a single conditional pass).
diffusers' default `g = 4.0` is the same guidance strength as the original repo's
`guidance_scale: 3.0`, which uses the `cond + s * (cond - uncond)` convention.

Only the generator LoRA parameters receive gradient from this loss. `theta`'s gradient
enters exclusively through `I_e^t`'s dependency on the single step-`t` forward call in
§5.

## 10. Fake-score training

Fake-score training uses generator samples produced by the same multi-edit rollout
mechanism (§5), run independently of the generator-update rollout (separate batch/draw,
mirroring the original repo's separate `critic_loss` rollout call).

For each edit `e`:
* take `I_e^t`, detached;
* independently sample a fake-score `tau'`;
* noise it using the same rectified-flow convention as §8;
* condition fake score on `(I_0, h_e)`;
* train with the standard FLUX rectified-flow regression target (`v_target =
  epsilon' - I_e^t`).

Only fake-score LoRA parameters receive gradient from this loss.

## 11. Relationship to original Self-Forcing

**Original Self-Forcing:**
* one video block is one autoregressive unit;
* a randomly chosen exit step selects the single differentiable denoising prediction
  within that block's trajectory;
* the block's own trajectory stops at that exit step, unconditionally;
* a cheap, single, no-grad cache-refresh forward pass (re-noise the exit prediction,
  one more generator call) prepares KV-cache context for later blocks — it does not
  reconstruct a full clean sample.

**Our adaptation:**
* one edit is one autoregressive unit;
* one shared `t` selects the differentiable generator step, the same way, across all
  edits in a rollout;
* for non-final edits we must continue to the full Klein endpoint under `no_grad`,
  because — unlike the original's attention-KV-cache context — the next edit's
  conditioning is an explicit image-reference latent, and there is no cheap substitute
  for a genuine, fully-denoised image; the original's cache-refresh shortcut has no
  analog here;
* only the final edit (`e == E`) recovers the original's economy of stopping
  immediately at the exit step, because, as in the original, no downstream unit
  consumes its completed state.

This is a deliberate, necessary adaptation to match image-editing inference, not an
oversight relative to the original method.

## 12. Current implementation plan

Incremental, in this order:

1. Verify/reproduce native Klein 4-step inference.
2. Verify latent/reference representation and no-roundtrip propagation (§6) with an
   actual forward pass.
3. Implement the multi-edit inference rollout (no training).
4. Add selected-step `t` and gradient control (§5).
5. Add cumulative instruction (`h_e`) construction.
6. Add real/fake score wrappers (x0 conversion, §9).
7. Add fake-score loss (§10).
8. Add generator DMD loss (§9).
9. Combine into the full alternating training loop.
10. Only then add evaluation, LoRA configs, distributed training, or other
    optimizations.

Do not include abandoned variants or speculative additions in this document or in the
code built against it.
