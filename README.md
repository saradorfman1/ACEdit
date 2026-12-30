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

This repository contains the training and inference code, and the evaluation script of EdiVal-10, the 10-turn
benchmark we release. Results and more examples are on the [project page](https://saradorfman1.github.io/ACEdit/).

## Installation

```bash
git clone https://github.com/saradorfman1/ACEdit.git && cd ACEdit
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r env/requirements.txt
hf auth login        # FLUX.2 [klein] is gated: accept its license on Hugging Face first
```

FIBO 2.0 needs a second environment with a newer diffusers; see [`env/README.md`](env/README.md).

## Checkpoints and data

Download the paper's two models from [`ACEdit/ACEdit`](https://huggingface.co/ACEdit/ACEdit):

```bash
hf download ACEdit/ACEdit flux2-klein-9b/generator_update_0340.pt fibo-2.0-edit-turbo/generator_update_0450.pt \
    --local-dir .
```

These are student LoRAs for FLUX.2 [klein] 9B and FIBO 2.0. The Hugging Face repository also holds the full training
checkpoints and the checkpoint of every other row in the paper; its model card lists them.

The training and validation images are `acedit_images.zip` on the
[GitHub release](https://github.com/saradorfman1/ACEdit/releases/tag/v0.1). Unzip it where the manifests look for them:

```bash
unzip acedit_images.zip -d manifests/   # creates manifests/images/
```

## Inference

Apply a chain of edits, each to the previous output:

```bash
python scripts/infer_from_checkpoint.py \
    --checkpoint flux2-klein-9b/generator_update_0340.pt --num-inference-steps 4 \
    --manifest manifests/val/val_manifest_20edit.jsonl --num-edits 20 --output-dir outputs/infer_acedit
```

A manifest is a JSONL file of images and instruction lists (see `manifests/val/`). For FIBO, add
`--model-family fibo` and use VGL prompts ([`docs/fibo2_port.md`](docs/fibo2_port.md)).

## Evaluating on EdiVal-10

[EdiVal-10](https://huggingface.co/datasets/ACEdit/EdiVal-10) has 250 photos, each with ten cumulative edits and
anchor objects that no edit touches. Get the images as described in [`edival10/README.md`](edival10/README.md), then
roll out a model and score it:

```bash
python scripts/run_edival10.py --model flux2 --checkpoint flux2-klein-9b/generator_update_0340.pt \
    --pred-dir outputs/edival10/acedit_flux2
python edival10/evaluate.py --pred outputs/edival10/acedit_flux2 --out outputs/edival10/acedit_flux2_scores \
    --metrics local,hps
```

Without `--checkpoint` it runs the base model; for FIBO, pass `--model fibo` in the FIBO environment. The VLM-judge metrics (`--metrics kris`) are explained in
[`edival10/README.md`](edival10/README.md). On GPUs other than ours (NVIDIA B200), expect the paper's means within
their standard errors rather than identical images.

## Training the paper models

Training holds three 9B transformers on one GPU; we used a single 180 GB NVIDIA B200 with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Pass `--wandb-project` to log to Weights & Biases.

**FLUX.2 Klein 9B** (the paper's model is `<run_dir>/checkpoints/generator_update_0340.pt`):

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

**FIBO 2.0** (checkpoint after 450 updates; in the FIBO environment, see [`docs/fibo2_port.md`](docs/fibo2_port.md)):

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

The base recipe, ablations, training-length and training-data runs, and a map of the code are in
[`docs/paper_experiments.md`](docs/paper_experiments.md).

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

Code: MIT ([`LICENSE`](LICENSE)). EdiVal-10 has its own terms ([`edival10/LICENSE`](edival10/LICENSE)). The
checkpoints are subject to the FLUX.2 [klein] and FIBO 2.0 licenses.
