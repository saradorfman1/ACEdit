<div align="center">

# ACEdit: Stable Multi-Turn Image Editing via Asymmetric Conditioning

[Sara Dorfman](https://scholar.google.com/citations?user=QWY7OskAAAAJ)\*, [Nir Goren](https://nirgoren.github.io/)\*, [Gal Barak](https://scholar.google.com/citations?user=vE7HLwIAAAAJ)\*,
[Daniel Cohen-Or](https://danielcohenor.com/), [Or Patashnik](https://orpatashnik.github.io/)

Tel Aviv University &nbsp;·&nbsp; \* equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2610.22328-b31b1b.svg)](https://arxiv.org/abs/2610.22328)
[![Project page](https://img.shields.io/badge/Project-page-2176BC.svg)](https://saradorfman1.github.io/ACEdit/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-FFD21E.svg)](https://huggingface.co/ACEdit/ACEdit)
[![EdiVal-10](https://img.shields.io/badge/%F0%9F%A4%97-EdiVal--10-FFD21E.svg)](https://huggingface.co/datasets/ACEdit/EdiVal-10)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

![FLUX.2 Klein 9B and ACEdit over 20 editing turns, with the same instructions and seed](assets/teaser.jpg)

*Twenty turns of FLUX.2 Klein 9B, before (top) and after (bottom) ACEdit fine-tuning, with the same instructions and
seed. One edit is made every five turns, and the other turns ask to keep the image as it is.*

Image editors are trained on clean images, but in multi-turn editing they must edit their own outputs, so small
errors accumulate: colors drift and details wash out, even when the editor is asked to change nothing. ACEdit closes
this train–inference gap by training the editor on its own rollouts. A teacher supervises every turn, and its
conditioning is **asymmetric**: the student edits its previous output one instruction at a time, while the teacher
always sees the clean source image and a single compound instruction that combines every edit so far.

This repository contains the training code, the trained checkpoints, inference scripts, and the EdiVal-10
benchmark with its evaluation script.

## Method

![Method overview: self-generated rollouts and score distillation with asymmetric conditioning](assets/overview.png)

**Left:** the student (a few-step editor with a LoRA) edits along a self-generated rollout, where each output
becomes the input of the next turn. **Right:** its estimate at turn *e* is noised and scored by a frozen teacher and a
trainable auxiliary editor. Both are conditioned on the clean source image *I*₀ and the compound instruction, never
on the student's drifted outputs. The difference between their predictions (distribution matching distillation)
pushes the student toward the teacher's clean distribution. No ground-truth target images are needed.

## The EdiVal-10 benchmark

Drift becomes visible only after several turns, so we evaluate on
[EdiVal-10](https://huggingface.co/datasets/ACEdit/EdiVal-10), a benchmark we release. It extends
[EdiVal](https://github.com/TianyuCodings/EdiVal) from 3 turns to 10: 250 real photographs from GEdit-Bench, each with
a chain of ten cumulative local edits. The edits span eight types, mostly adding, recoloring, replacing and changing
the material of objects. Each chain also reserves one or two *anchor* objects that no instruction edits or mentions,
so preservation can be checked against the source photo after every turn.

![EdiVal-10 chain 352 over all ten edits: FLUX.2 Klein 9B (top) and ACEdit (bottom), with the anchor outlined](assets/edival10_example.jpg)

*Chain 352, all ten edits, before (top) and after (bottom) ACEdit fine-tuning, with the same seed. The dashed box
marks the anchor, the baby giraffe, which no instruction edits or mentions: it should look the same in every turn.
The instructions, each applied to the previous result:*

1. Paint the wooden door on the left side blue.
2. Make the height measurement sign on the upper left look like brushed metal.
3. Change the color of the height measurement sign on the upper left to green.
4. Hang a black lantern on the gray metal wall at the upper right.
5. Add a small cork notice board on the gray metal wall at the right, a little below the top.
6. Add a round wall clock on the gray metal wall at the middle right.
7. Make the door on the left side look like it is made of steel.
8. Replace the sign on the upper left wall with a framed poster.
9. Mount a red fire extinguisher on the lower part of the gray metal wall on the right.
10. Add a small brass padlock on the lower part of the door on the left side.

Each chain is scored on three aspects:

- **Quality.** A judge rates the final image's quality, and |ΔHPS| measures how much the HPSv3 score changes from
  turn 1 to turn 10.
- **Preservation.** A judge checks that what no edit touched is unchanged. DINOv2 distance on the anchor objects and
  LPIPS on the background outside all edited regions compare against the source photo.
- **Editing.** A judge checks that the requested edits were carried out in the final image.

All judges are Gemma-4-31B with KRIS-Bench prompts and score from 1 to 5. Every method edits at 1024×1024 and sees
only the previous turn's image and the current instruction.

### Results after ten edits

Table 1 of the paper. Bold marks the best result per model family (FLUX.2, FIBO), and underline the second best
within FLUX.2.

| Backbone | Method | Quality KRIS ↑ | \|ΔHPS\| ↓ | Preservation KRIS ↑ | Anchor DINO ↓ | Background LPIPS ↓ | Editing KRIS ↑ |
|---|---|---|---|---|---|---|---|
| FLUX.2-klein-base-9B | Base model | 1.42 | 3.17 | 1.08 | .660 | .531 | 3.10 |
| FLUX.2-klein-base-9B | MT-OPSD | 1.95 | 2.54 | 1.29 | .505 | .455 | 3.16 |
| FLUX.2-klein-base-9B, TailSteer's sampler | Base model | 2.00 | 1.91 | 1.37 | .484 | .453 | 3.23 |
| FLUX.2-klein-base-9B, TailSteer's sampler | TailSteer | 2.98 | 0.81 | 3.31 | .267 | .309 | 3.29 |
| VINCIE-7B | VINCIE | 2.08 | 2.17 | 2.88 | .366 | .373 | 2.98 |
| FLUX.2-klein-9B | Base model | 2.73 | 0.78 | 3.03 | .314 | .351 | 3.31 |
| FLUX.2-klein-9B | + Emu Edit | 2.85 | **0.15** | 3.52 | .177 | .232 | 3.24 |
| FLUX.2-klein-9B | + VAE-LFA | 2.75 | 0.85 | 3.00 | .293 | .314 | 3.22 |
| FLUX.2-klein-9B | + FreqEdit | 2.83 | 0.82 | 3.18 | .283 | .331 | <ins>3.39</ins> |
| FLUX.2-klein-9B | + Déjà-VAE | <ins>3.13</ins> | 0.33 | <ins>3.62</ins> | <ins>.166</ins> | <ins>.226</ins> | 3.29 |
| FLUX.2-klein-9B | **ACEdit (ours)** | **3.35** | <ins>0.23</ins> | **3.96** | **.162** | **.217** | **3.41** |
| FIBO-2.0-edit-turbo | Base model | **3.46** | 0.25 | 4.17 | .188 | .301 | **4.18** |
| FIBO-2.0-edit-turbo | **ACEdit (ours)** | **3.46** | **0.01** | **4.71** | **.118** | **.192** | 4.16 |

To add a method to the leaderboard, run [the evaluation script](#evaluating-on-edival10) and open an issue or a pull
request with its summary.

## Installation

```bash
git clone https://github.com/saradorfman1/ACEdit.git && cd ACEdit
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r env/requirements.txt
hf auth login        # FLUX.2 [klein] is gated: accept its license on Hugging Face first
```

FIBO 2.0 needs a second environment with a newer diffusers (`env/requirements-fibo.txt`).
[`env/README.md`](env/README.md) covers both environments, the choice of CUDA build, and how to check the install.

## Checkpoints and data

The checkpoints are on Hugging Face, in [`ACEdit/ACEdit`](https://huggingface.co/ACEdit/ACEdit):

| File | Contents |
|---|---|
| `flux2-klein-9b/generator_update_0340.pt` | the paper's FLUX.2 model: student LoRA after 340 generator updates (inference only) |
| `flux2-klein-9b/full_checkpoint_update_0340.pt` | the same checkpoint with the auxiliary editor's LoRA and STAC tokens and both optimizer states (for `scripts/validate_from_checkpoint.py` or resuming training) |
| `fibo-2.0-edit-turbo/generator_update_0450.pt` | the paper's FIBO model: student LoRA after 450 generator updates (inference only) |
| `fibo-2.0-edit-turbo/full_checkpoint_update_0450.pt` | its full checkpoint |

The Hugging Face repository also holds the checkpoint of every other row of the paper's tables (ablations, training
length, training data) and of the appendix figure on training without the auxiliary editor. Its model card maps each
folder to its row. Download what you need into the repository root, e.g. the two paper models' inference
checkpoints:

```bash
hf download ACEdit/ACEdit flux2-klein-9b/generator_update_0340.pt fibo-2.0-edit-turbo/generator_update_0450.pt \
    --local-dir .
```

The LoRAs adapt FLUX.2 [klein] 9B and FIBO 2.0, so using them is also subject to those models' licenses.

The training and validation images are attached to this repository's
[GitHub release](https://github.com/saradorfman1/ACEdit/releases/tag/v0.1) as `acedit_images.zip` (the 96 synthetic
training images and the 11 validation images). Unzip them into `manifests/`:

```bash
unzip acedit_images.zip -d manifests/   # creates manifests/images/
```

Every manifest under `manifests/train/` and `manifests/val/` refers to its images as `../images/<file>.png`, relative
to the manifest file, so no path editing is needed. The paper's training data is
`manifests/train/real_train_v1_train_manifest_10edit.jsonl` (FLUX.2) and
`manifests/train/fibo2_real_train_v1_10edit_qwen35_9b.jsonl` (the same chains with VGL captions, for FIBO).

## Inference

Run a trained checkpoint on a manifest of edit chains (the format of `manifests/val/`):

```bash
python scripts/infer_from_checkpoint.py \
    --checkpoint flux2-klein-9b/generator_update_0340.pt \
    --num-inference-steps 4 \
    --manifest manifests/val/val_manifest_20edit.jsonl --num-edits 20 --output-dir outputs/infer_acedit
```

Each edit is applied to the previous output, as in the paper. For FIBO, add `--model-family fibo` and give a manifest
whose instructions are VGL prompts (`scripts/fibo/build_vgl_chain_manifest.py`, [`docs/fibo2_port.md`](docs/fibo2_port.md)).
For a checkpoint you trained yourself, use `<run_dir>/checkpoints/generator_update_NNNN.pt`.
`scripts/infer_baseline.py` runs the untrained base model on the same chains.

## Evaluating on EdiVal-10

The paper's benchmark (250 chains of 10 cumulative edits on GEdit-Bench photos) and the script that computes its
metrics are in [`edival10/`](edival10/README.md). Get its photos first (`edival10/README.md`, "Images").
`scripts/run_edival10.py` rolls a model out on every chain with the seed the paper used for that chain, and writes
the turns where `edival10/evaluate.py` reads them:

```bash
python scripts/run_edival10.py --model flux2 --checkpoint flux2-klein-9b/generator_update_0340.pt \
    --pred-dir outputs/edival10/acedit_flux2
python scripts/run_edival10.py --model fibo --checkpoint fibo-2.0-edit-turbo/generator_update_0450.pt \
    --pred-dir outputs/edival10/acedit_fibo      # in the FIBO environment
python edival10/evaluate.py --pred outputs/edival10/acedit_flux2 --out outputs/edival10/acedit_flux2_scores \
    --metrics local,hps                          # + --metrics kris with a VLM judge (edival10/README.md)
```

Without `--checkpoint`, it runs the base model. `--chains` picks chains, `--shard i/n` splits them over processes,
and an interrupted run resumes. The ablation checkpoints are rolled out the way they were trained:
`--student-refs anchor` for "student sees source image" and `--vae-roundtrip` for the VAE-pass rows. FIBO is
prompted with the VGL captions it was trained on, precomputed for the 250 chains in
`edival10/fibo_vgl_prompts.jsonl.gz` ([`docs/fibo2_port.md`](docs/fibo2_port.md)).

On GPUs other than ours (NVIDIA B200), the turns can differ from the paper's by small numerical amounts that grow
along a chain. Expect the means of the paper's Table 1 within their standard errors, not identical images.

## Training the paper models

The paper's models add a step-aware critic (STAC, [`editing_dmd/stac_conditioning.py`](editing_dmd/stac_conditioning.py))
to the [base recipe](#base-recipe-without-stac). The auxiliary editor gets 4 learned tokens for the student's exit
step and 4 for the editing turn, appended to its text sequence (`--fake-stac-conditions gen_step edit`). The student
and the teacher are unchanged, so a trained checkpoint is a plain student LoRA, and inference is the same as above.

Training holds three 9B transformers (student, teacher and auxiliary editor) on one GPU. We trained on a single
180 GB GPU (NVIDIA B200); a much smaller card will run out of memory. Our runs set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Runs log to Weights & Biases when you pass `--wandb-project`.

**FLUX.2 Klein 9B.** The paper's checkpoint is the one after 340 generator updates
(`checkpoints/generator_update_0340.pt`). Both learning rates are twice the recipe's defaults.

```bash
python scripts/train_editing_dmd.py \
    --manifest manifests/train/real_train_v1_train_manifest_10edit.jsonl --output-dir <run_dir> \
    --generator-model black-forest-labs/FLUX.2-klein-9B \
    --real-score-model black-forest-labs/FLUX.2-klein-base-9B \
    --fake-score-model black-forest-labs/FLUX.2-klein-base-9B \
    --num-edits 10 --num-iterations 2505 --fake-score-warmup-steps 5 --generator-update-every 5 \
    --real-guidance-scale 2.0 --score-prompt-mode cumulative \
    --generator-lr 4e-5 --fake-score-lr 8e-6 --weight-decay 0.01 \
    --lora-rank 16 --lora-alpha 16 --lora-dropout 0 --num-inference-steps 4 --data-seed 0 --rollout-seed 0 \
    --fake-stac-conditions gen_step edit --fake-stac-lr-mult 10 \
    --save-generator-updates 340 500 --validation-generator-updates 340 500 \
    --validation-manifest manifests/val/val_manifest_20edit.jsonl --validation-num-edits 20
```

**Bria FIBO 2.0.** The paper's checkpoint is the one after 450 generator updates. FIBO needs its own environment
(diffusers 0.42, which has `BriaFibo2Pipeline`) and VGL-captioned manifests; see [`docs/fibo2_port.md`](docs/fibo2_port.md).

```bash
python scripts/train_editing_dmd.py --model-family fibo \
    --manifest manifests/train/fibo2_real_train_v1_10edit_qwen35_9b.jsonl --output-dir <run_dir> \
    --generator-model briaai/Fibo-2.0-edit-turbo \
    --real-score-model briaai/Fibo-2.0-dev --fake-score-model briaai/Fibo-2.0-dev \
    --num-edits 10 --num-iterations 2505 --fake-score-warmup-steps 5 --generator-update-every 5 \
    --real-guidance-scale 2.0 --score-prompt-mode aggregated \
    --fake-stac-conditions gen_step edit --fake-stac-lr-mult 20 \
    --save-generator-updates 450 500 --validation-generator-updates 450 500 \
    --validation-manifest manifests/val/fibo2_val_20edit_qwen35_9b.jsonl --validation-num-edits 20
```

### Base recipe (without STAC)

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
(unguided), so pass `--real-guidance-scale 2.0` as above. [`docs/best_model.md`](docs/best_model.md) records the
earlier base-recipe checkpoint from the v0.1 release.

For rewritten net-state score prompts, use `manifests/train/real_train_v1_train_manifest_10edit_aggregated.jsonl`
with `--score-prompt-mode aggregated`. See [aggregated-prompt training](docs/aggregated_prompt_training.md) for the
schema and command. The generator still executes the original local edits.

## Other experiments in the paper

**Ablations** (supplement, "Ablations"). Each arm is the FLUX.2 command above with `--num-iterations 505` (100
generator updates) and `--save-generator-updates 100 --validation-generator-updates 100` in place of the u340/u500
milestones, plus one flag. Hugging Face `ACEdit/ACEdit` holds each arm's u100 checkpoint:

| Arm | Flag | Checkpoints (`ablations/...`) | Evaluate with |
|---|---|---|---|
| ACEdit at u100 (the control) | none | `acedit` | `run_edival10.py` |
| Teacher sees previous image | `--score-history prev` | `teacher_previous_image` | `run_edival10.py` |
| Student sees source image | `--student-refs anchor` | `student_source_image` | `run_edival10.py --student-refs anchor` |
| VAE pass between turns (training) | `--vae-roundtrip` | `vae_pass_in_training` | `run_edival10.py`, with and without `--vae-roundtrip` |

The two reference arms ([`editing_dmd/multiref.py`](editing_dmd/multiref.py)) give the model both images, with a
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
training command and the checkpoints (`data_scale/...`) are in [`docs/training_data.md`](docs/training_data.md).

**More tools.** [`docs/vlm_evaluation.md`](docs/vlm_evaluation.md) compares saved runs with a VLM judge, and
[`docs/dog_pizza_cycle.md`](docs/dog_pizza_cycle.md) runs a long edit cycle for qualitative checks.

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

[`EDITING_DMD_DESIGN.md`](EDITING_DMD_DESIGN.md) describes the design and implementation in detail. The tests run
with `pytest scripts/tests`, and each ablation folder's tests with their own `pytest` call (for example
`pytest ablations/anchor_conditioning`), since the folders share module names.

## Citation

```bibtex
@article{dorfman2026acedit,
  title   = {ACEdit: Stable Multi-Turn Image Editing via Asymmetric Conditioning},
  author  = {Dorfman, Sara and Goren, Nir and Barak, Gal and Cohen-Or, Daniel and Patashnik, Or},
  journal = {arXiv preprint arXiv:2610.22328},
  year    = {2026}
}
```

## Acknowledgements

ACEdit applies the principle of [Self-Forcing](https://self-forcing.github.io) to image editing, and its losses follow
the Self-Forcing / DMD construction. It builds on [FLUX.2 [klein]](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
and [Bria FIBO 2.0](https://huggingface.co/briaai/Fibo-2.0-edit-turbo). EdiVal-10 extends
[EdiVal](https://github.com/TianyuCodings/EdiVal) and uses photos from GEdit-Bench.

## License

The code is released under the MIT license ([`LICENSE`](LICENSE)). The EdiVal-10 benchmark has its own terms
([`edival10/LICENSE`](edival10/LICENSE)). The checkpoints adapt FLUX.2 [klein] and FIBO 2.0 and are subject to
those models' licenses.
