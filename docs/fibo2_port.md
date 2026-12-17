# Editing-DMD on Bria Fibo 2.0

The same method as for FLUX.2 Klein, with the models swapped:

| Role | Model |
|---|---|
| Generator (student) | `briaai/Fibo-2.0-edit-turbo` (4-step distilled) + LoRA r16/a16 |
| Real score (teacher) | `briaai/Fibo-2.0-dev`, frozen, CFG 2.0 (`--real-guidance-scale 2.0`) |
| Fake score | `briaai/Fibo-2.0-dev` + LoRA + STAC tokens, unguided |

The paper's Fibo model is the checkpoint after 450 generator updates of the run
in the README ("Paper models"): `--model-family fibo`, the default learning
rates (generator 2e-5, fake score 4e-6), `--score-prompt-mode aggregated`, and
STAC on the fake score with `--fake-stac-conditions gen_step edit
--fake-stac-lr-mult 20`.

**Environment.** Fibo needs a newer stack than the Klein code: diffusers 0.42.1
(the first release with `BriaFibo2Pipeline`), transformers 5.22.1, torch
2.9.1+cu128, peft 0.21.2, and `bria_vgl` 0.10.1 for the prompt builder.

## Prompts: VGL upsampling, chain-consistent

Fibo 2.0 is trained on structured VGL JSON captions written by Bria's prompt
upsampler (`bria_vgl`). All prompts are precomputed once, by
`scripts/fibo/build_vgl_chain_manifest.py`, so training never calls an upsampler:

    V_0 = Caption(I_0)                          # describe the source image once
    V_e = Refine(prompt=c_e, input_vgl=V_{e-1}) # text-only, e = 1..E

`Refine` changes only the fields the instruction affects and copies the rest
verbatim, so each chain is one evolving description. Nothing is re-described
from scratch at each step. The manifest stores, per edit:

* `instructions[e]` (generator, conditioned on the current image):
  `{"structured_caption": V_e, "edit_instruction": c_e}`. This is Fibo's own
  edit-training format: a caption of the result plus the instruction.
* `aggregated_instructions[e]` (real/fake score, conditioned on I_0):
  `{"structured_caption": V_e, "edit_instruction": "c_1. c_2. ... c_e."}`.
  Hence `--score-prompt-mode aggregated` (enforced for `--model-family fibo`).
* `source_instructions`, `vgl_chain` for provenance.

`<manifest>.consistency.json` reports mechanical drift checks per chain:
fields reverted to a value from before the previous step (an earlier edit
undone), objects dropped without a removal instruction, and steps with no change.
On the cycle-style validation chains, "revert" flags are expected.

**Upsampler.** `scripts/fibo/local_vgl_upsampler.py` sends bria_vgl's *exact*
Thales Caption/Refine prompts, images and parsing to a local `Qwen/Qwen3.5-9B`
(one L40S) instead of bria_vgl's hosted Gemini model. Only generation differs:
thinking off, seeded sampling at bria_vgl's T=0.2, top_p 0.95, and no
server-side schema-constrained decoding (unparseable replies are retried).
Refine replies identical to their input are retried and reported in
`<manifest>.unapplied_edits.json`. Without schema enforcement, two failure
modes are repaired by a follow-up turn that feeds the model its own reply plus
the problem: schema errors (e.g. a sole object missing the required
`relationship`), and objects silently dropped by an edit that removes nothing
(the model treats ~5 objects as a cap and swaps a minor one out for an added
one; detected by `scripts/fibo/vgl_checks.py`). Validation "Keep the image
exactly as it is" edits copy V_{e-1} verbatim without calling the model.
`max_new_tokens` is 8192: late-chain captions reach ~15k characters.

Result (train 96×10, val 11×20): 0 dropped objects (40 before the repair
turn), 4/960 train edits unapplied (targets absent from or ambiguous in the
caption), 0/220 on val. The 32 val "reverts" are the hat add/remove cycle
restoring the exact earlier caption, as intended. Longest train prompt is ~3.2k
Fibo text tokens, under the pipeline's 4096 limit. Runtime ≈ 6 h on one L40S.
Cache keys are (image, instructions so far), *not* the previous caption: after
changing an earlier step, purge that chain's later steps from the cache.

```bash
python scripts/fibo/build_vgl_chain_manifest.py \
    --manifest manifests/train/real_train_v1_train_manifest_10edit.jsonl \
    --output-manifest manifests/train/fibo2_real_train_v1_10edit_qwen35_9b.jsonl --num-edits 10
```

**EdiVal-10 prompts.** `edival10/fibo_vgl_prompts.jsonl.gz` holds the generator prompts of the 250 EdiVal-10 chains
(`{"id", "instructions"}`, the `instructions` field above). They are the first 10 turns of the same builder run on the
paper's 20-turn chains (`--num-edits 20`): a turn's prompt depends only on the turns up to it, so they are exactly the
prompts behind the paper's FIBO numbers. Gzipped for GitHub's file-size limit; the readers open it as it is.

## Evaluation on EdiVal-10

`scripts/run_edival10.py --model fibo` rolls out the base model or a checkpoint on the 250 chains with these prompts
and the paper's per-chain seeds, into the layout `edival10/evaluate.py` scores (see the top-level README). The paper's
FIBO rows are turns 1-10 of 20-turn rollouts on the same chains, the same prompts and the same seeds, which turns 1-10 of
a 10-turn rollout reproduce.

## Model-side differences from Klein (`editing_dmd/fibo_editor.py`)

`klein_editor`, `score_wrapper` and `lora_setup` dispatch to `fibo_editor` when
given a `BriaFibo2Pipeline`. The rollout, DMD loss, fake-score loss, LoRA,
checkpointing and training loop are shared.

* **Latents:** spatial `(1, 32, H/8, W/8)` float32, the same normalized space
  as the reference `context_latents`. No-VAE-roundtrip propagation therefore
  works unchanged: edit e's raw output latent is edit e+1's context latent.
* **Qwen3-VL also sees the edited image as pixels.** For e > 1 this means a
  no-grad VAE *decode* of the previous output, used only for the text encoder.
  The latent reference path stays roundtrip-free. Klein has no equivalent.
* **CFG (teacher only):** the negative is the pipeline's empty structured
  caption, encoded without images, with I_0 context latents kept. This matches
  `BriaFibo2Pipeline`'s edit-mode CFG. Fibo-dev's own default is 5.0 at 50
  steps; 2.0 mirrors the Klein recipe.
* **Schedule:** the pipeline's `calculate_shift` mu with `linspace(1, 1/N, N)` sigmas.
  The DMD tau → sigma mapping is the same unshifted `tau/1000` used for Klein.
* **LoRA targets:** `to_q/to_k/to_v/to_out.0` (self-, cross- and perceiver
  attention) plus FFN `w1/w2/w3`. This is the analogue of Klein's attention +
  fused-MLP targets.
* **STAC tokens** (`append_stac_tokens_fibo`): each token is one vector in every
  one of Fibo's 6 text-feature bundles, appended along the sequence like a
  prompt token, with the padding mask extended.
* Caption `text_render` entries get rendered text images, as in Fibo's training.
* Fibo renders at its native ~1 MP whatever the input size, so validation's
  no-op preservation metrics compare against the original resized to the output.
* Not ported: the Klein-only CFG inference helper `klein_editor_cfg`.

## Performance: Qwen-VL patch-embedding fast path

On torch 2.9 the Qwen3-VL vision patch embedding (a bf16 `Conv3d` with
kernel = stride) dispatches to `aten::slow_conv_dilated3d` instead of cuDNN:
~2.4M tiny kernels, **~11 s per prompt encode** on a B200, ~90% of each edit.
`editing_dmd/qwen_vision_fastpath.py` replaces it with the exactly equivalent
matmul (installed automatically by `fibo_editor.is_fibo_pipe`; the Qwen3.5
upsampler applies it too). Encode 11.5 s → 0.08 s; one 4-step edit 14 s →
1.8 s; an edit rendered both ways matches at PSNR 55 dB. Training on one B200:
~30 s per fake-only iteration and ~93 s per generator-update iteration, plus
~11 min per 20-edit validation pass.
