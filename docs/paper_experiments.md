# Reproducing the paper's other experiments

The [README](../README.md) covers the two paper models. This page covers everything else: the base recipe the
paper models extend, the ablations, training length and training data experiments, extra tools, and how the code
is organised.

## Base recipe (without STAC)

The paper's models extend this recipe with STAC and longer training, and the FLUX.2 model also doubles the learning
rates. The recipe is a matched 9B family with classifier-free guidance on the teacher:

| Component | Model | Notes |
|---|---|---|
| Generator (student) | `black-forest-labs/FLUX.2-klein-9B` (distilled, 4-step) | + LoRA (rank 16, alpha 16, dropout 0) |
| Real score (teacher) | `black-forest-labs/FLUX.2-klein-base-9B` | frozen; CFG scale **2.0** (`--real-guidance-scale 2.0`) |
| Fake score (auxiliary editor) | `black-forest-labs/FLUX.2-klein-base-9B` | + LoRA, unguided |

Training uses `manifests/train/real_train_v1_train_manifest_10edit.jsonl` (96 images, 10 cumulative edits each,
1024 × 1024): 505 iterations, fake-score warmup 5, a generator update every 5 iterations (100 generator updates in
total), the default learning rates (generator 2e-5, fake score 4e-6) and seed 0.

```bash
python scripts/train_editing_dmd.py \
    --manifest manifests/train/real_train_v1_train_manifest_10edit.jsonl --output-dir <run_dir> \
    --generator-model black-forest-labs/FLUX.2-klein-9B \
    --real-score-model black-forest-labs/FLUX.2-klein-base-9B \
    --fake-score-model black-forest-labs/FLUX.2-klein-base-9B \
    --num-iterations 505 --num-edits 10 --fake-score-warmup-steps 5 --generator-update-every 5 \
    --real-guidance-scale 2.0 \
    --save-generator-updates 50 100 --validation-generator-updates 50 100 \
    --validation-manifest manifests/val/val_manifest_20edit.jsonl --validation-num-edits 20
```

**The code defaults use the same 9B models, but not the same guidance.** `--real-guidance-scale` defaults to 1.0
(unguided), so pass `--real-guidance-scale 2.0` as above. [`docs/best_model.md`](best_model.md) records the
earlier base-recipe checkpoint from the v0.1 release.

For rewritten net-state score prompts, use `manifests/train/real_train_v1_train_manifest_10edit_aggregated.jsonl`
with `--score-prompt-mode aggregated`. See [aggregated-prompt training](aggregated_prompt_training.md) for the
schema and command. The generator still executes the original local edits.

## Ablations, training length and training data

**Ablations** (supplement, "Ablations"). Each arm is the FLUX.2 command in the [README](../README.md#training-the-paper-models) with `--num-iterations 505` (100
generator updates) and `--save-generator-updates 100 --validation-generator-updates 100` in place of the u340/u500
milestones, plus one flag. Hugging Face `ACEdit/ACEdit` holds each arm's u100 checkpoint:

| Arm | Flag | Checkpoints (`ablations/...`) | Evaluate with |
|---|---|---|---|
| ACEdit at u100 (the control) | none | `acedit` | `run_edival10.py` |
| Teacher sees previous image | `--score-history prev` | `teacher_previous_image` | `run_edival10.py` |
| Student sees source image | `--student-refs anchor` | `student_source_image` | `run_edival10.py --student-refs anchor` |
| VAE pass between turns (training) | `--vae-roundtrip` | `vae_pass_in_training` | `run_edival10.py`, with and without `--vae-roundtrip` |

The two reference arms ([`editing_dmd/multiref.py`](../editing_dmd/multiref.py)) give the model both images, with a
prompt that says which is which. `scripts/probe_multiref_speed.py` measures time and peak memory per update for the
recipe and the reference arms. The checkpoints under `ablations/no_auxiliary_editor/` (the appendix figure on
training without the auxiliary editor) are provided for inference; their training variants are not part of this code.

**Training length** (supplement, "Training length"). Each paper run was continued in two resumes of the same command
plus `--resume-from <checkpoint>`, each into a new `--output-dir` with new milestones (a resume may change
`--num-iterations` and the save and validation updates):

| Model | Resume 1 | Resume 2 |
|---|---|---|
| FLUX.2 | from `generator_update_0500.pt`, `--num-iterations 4005 --save-generator-updates 520 540 ... 800` (every 20) | from that run's `generator_update_0800.pt`, `--num-iterations 5005 --save-generator-updates 820 840 ... 1000` |
| FIBO | from `generator_update_0500.pt`, `--num-iterations 4005 --save-generator-updates 550 600 ... 800` (every 50) | from that run's `generator_update_0750.pt`, `--num-iterations 5005 --save-generator-updates 800 850 ... 1000` |

Both used `--validation-generator-updates` at the last milestone only. Checkpoints: `training_length/flux2-klein-9b`
(u940) and `training_length/fibo-2.0-edit-turbo` (u1000). To continue from a downloaded full checkpoint
(`full_checkpoint_update_NNNN.pt`), repeat the run's command with
`--resume-from <full_checkpoint_update_NNNN.pt> --resume-ignore-mismatch`. These checkpoints predate the run
settings that newer checkpoints record, so there is nothing to check the continuation against.

**Training data** (supplement, "Training data"). The base recipe, trained to u500 on real photos (DOCCI,
CommonCatalog) and on FLUX.2 "twins" of them instead of our 96 synthetic images. The sets, how they were built, the
training command and the checkpoints (`data_scale/...`) are in [`docs/training_data.md`](training_data.md).

**More tools.** [`docs/vlm_evaluation.md`](vlm_evaluation.md) compares saved runs with a VLM judge, and
[`docs/dog_pizza_cycle.md`](dog_pizza_cycle.md) runs a long edit cycle for qualitative checks.

## Repository layout

```
editing_dmd/        the method: rollouts, DMD and fake-score losses, STAC, the FLUX.2 and FIBO editors, training loop
scripts/            training, inference, evaluation and data-building entry points; tests in scripts/tests/
ablations/          code for the ablation arms
edival10/           the EdiVal-10 benchmark and its evaluation script
manifests/          training and validation chains (images come from the GitHub release)
configs/            the saved config of the base-recipe run
docs/               notes on FIBO, training data, aggregated prompts and VLM evaluation
env/                environment setup
```

Internally the project was called *Editing-DMD*, so the code uses these names:

| Paper | Code |
|---|---|
| student / editor `G` | generator |
| teacher | real score (`real_score`) |
| auxiliary editor | fake score (`fake_score`) |
| compound instruction | cumulative score prompt (`--score-prompt-mode cumulative`, the default) |

[`EDITING_DMD_DESIGN.md`](../EDITING_DMD_DESIGN.md) describes the design and implementation in detail. The tests run
with `pytest scripts/tests`, and each ablation folder's tests with their own `pytest` call (for example
`pytest ablations/anchor_conditioning`), since the folders share module names.
