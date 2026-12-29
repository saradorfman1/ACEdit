# Base-recipe model (before STAC)

> Historical record. The paper's models are the STAC runs in the README's
> [Training the paper models](../README.md#training-the-paper-models) section. This page documents the
> earlier base-recipe run, generator update 100 from
> `real_score_9b_student_v1/run_g2_cumulative`, whose checkpoints
> (`acedit_generator_update_0100.pt`, `acedit_full_checkpoint_update_0100.pt`)
> are attached to the repository's v0.1 GitHub release.

The [saved run config](../configs/real_score_9b_student_v1/run_g2_cumulative.json)
is the run's `config.json` (written next to `checkpoints/`), with its paths made relative to the repository root.

The [training manifest](../manifests/train/real_train_v1_train_manifest_10edit.jsonl)
is also preserved in this repository, with the same ordered edit instructions;
only its image paths were rewritten to `../images/<file>.png`, relative to the
manifest. The images themselves are in `acedit_images.zip` on the GitHub
release (see the README).
To use it for training, pass
`--manifest manifests/train/real_train_v1_train_manifest_10edit.jsonl`.

An [aggregated-prompt variant](aggregated_prompt_training.md) of this dataset is
available for new training runs; the selected checkpoint used cumulative prompts.

## Models and optimization

| Setting | Value |
| --- | --- |
| Generator | `black-forest-labs/FLUX.2-klein-9B` |
| Generator inference steps per edit | 4 |
| Trainable fake score | `black-forest-labs/FLUX.2-klein-base-9B` + LoRA |
| Frozen real score | `black-forest-labs/FLUX.2-klein-base-9B` |
| LoRA (generator and fake score) | Rank 16, alpha 16, dropout 0 |
| Real-score CFG | 2.0 |
| Precision | `torch.bfloat16` |
| Generator / fake-score learning rates | `2e-5` / `4e-6` |
| AdamW betas (both optimizers) | `(0.0, 0.999)` |
| Weight decay | 0.01 |
| Gradient norm clipping (both optimizers) | 10.0 |
| Update schedule | 5 fake-score warmup steps; then one generator update every 5 iterations, with a fake-score update every iteration |
| Training iterations | 505; run log ends at 100 generator updates and 505 fake-score updates |
| Data / rollout seeds | 0 / 0 |

## Rollout length and conditioning

This run trains on **exactly 10 sequential edits per rollout**, as recorded by
`num_edits: 10`. The training manifest contains 96 entries, each with 10
instructions. The dataset loader requires that exact count, and the rollout
processes the full instruction list; it does not sample a length between 1 and
10. The general training implementation allows configured lengths from 1 to 10.

The generator receives the current local instruction and the previous edit's
detached output. Both score models receive the original image and the cumulative
instruction history. Each edit contributes to the loss, averaged over all 10
edits. One denoising step is sampled per rollout and shared across its edits
for supervision. Intermediate edits complete all four denoising steps to provide
the next reference; the final edit stops at the sampled supervision step.
Gradients do not propagate across edits, and latent references pass between edits
without a VAE decode/re-encode roundtrip.

Validation is separate and uses **20 edits** (`validation_num_edits: 20`),
testing chains longer than those used for training.
