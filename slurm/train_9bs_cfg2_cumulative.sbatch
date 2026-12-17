#!/bin/bash
#
# BASE RECIPE (README.md, "Base recipe"; the paper's FLUX.2 model adds STAC and twice the learning rates): the run behind
# outputs/real_score_9b_student_v1/run_g2_cumulative/
# checkpoints/generator_update_0100.pt.
#
#   generator (student)  black-forest-labs/FLUX.2-klein-9B (distilled, 4-step) + LoRA
#                        (rank 16, alpha 16, dropout 0 -- the script defaults)
#   real score (teacher) black-forest-labs/FLUX.2-klein-base-9B, frozen,
#                        classifier-free guided at scale 2.0 in the generator DMD loss
#                        (diffusers' Klein convention: negative prompt "", same I_0
#                        reference; 1.0 = unguided)
#   fake score           black-forest-labs/FLUX.2-klein-base-9B + LoRA, unguided
#   data                 manifests/train/real_train_v1_train_manifest_10edit.jsonl
#                        (96 images, 10 cumulative edits each), 1024x1024
#   schedule             505 iterations, fake-score warmup 5, generator update every
#                        5 iterations (= 100 generator updates); default learning
#                        rates (generator 2e-5, fake score 4e-6), seed 0
#   validation           manifests/val/val_manifest_20edit.jsonl, 20 edits, at the
#                        generator-update milestones below
#
# The code defaults of scripts/train_editing_dmd.py use the same 9B models
# (FLUX.2-klein-9B student, FLUX.2-klein-base-9B scores) but a real-guidance
# scale of 1.0, so --real-guidance-scale 2.0 must be passed; the models are
# passed explicitly below as well, as they were for the original run.
#
# The #SBATCH partition/account are placeholders: fill in your cluster's. The run
# holds three 9B transformers on one GPU; ours ran on one B200 (180 GB) -- a much
# smaller card will run out of memory. The venv is env/README.md's .venv (or VENV=...). Took ~6.5 h on 1 B200.
#
# Submit from the repo root (PROJECT_ROOT defaults to $SLURM_SUBMIT_DIR).
#
#SBATCH --job-name=acedit-base-recipe
#SBATCH --partition=<your-partition>
#SBATCH --account=<your-account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=outputs/real_score_9b_student_v1/slurm_logs/%x-%j.out
#SBATCH --error=outputs/real_score_9b_student_v1/slurm_logs/%x-%j.err
#
# PREREQUISITE: outputs/real_score_9b_student_v1/slurm_logs/ must exist BEFORE
# `sbatch` is run.

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"

VENV="${VENV:-$PROJECT_ROOT/.venv}"  # env/README.md; override with VENV=...
TRAIN_MANIFEST="$PROJECT_ROOT/manifests/train/real_train_v1_train_manifest_10edit.jsonl"
VAL_MANIFEST="$PROJECT_ROOT/manifests/val/val_manifest_20edit.jsonl"
SMOKE_ROOT="$PROJECT_ROOT/outputs/real_score_9b_student_v1"
SCORE_MODEL="black-forest-labs/FLUX.2-klein-base-9B"
GENERATOR_MODEL="black-forest-labs/FLUX.2-klein-9B"

if [ ! -f "$VENV/bin/python" ]; then
    echo "PREREQUISITE MISSING: $VENV does not exist." >&2
    exit 1
fi
if [ ! -f "$TRAIN_MANIFEST" ]; then
    echo "PREREQUISITE MISSING: $TRAIN_MANIFEST does not exist." >&2
    exit 1
fi
if [ ! -f "$VAL_MANIFEST" ]; then
    echo "PREREQUISITE MISSING: $VAL_MANIFEST does not exist." >&2
    exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# W&B: online mode; log in first (`wandb login`, or set WANDB_API_KEY).

# Hugging Face: the default cache; FLUX.2-klein-9B and FLUX.2-klein-base-9B are gated, so log in first
# (`hf auth login`) after accepting their licenses.

nvidia-smi

"$VENV/bin/python" scripts/train_editing_dmd.py \
    --manifest "$TRAIN_MANIFEST" \
    --output-dir "$SMOKE_ROOT/run_g2_cumulative" \
    --generator-model "$GENERATOR_MODEL" \
    --real-score-model "$SCORE_MODEL" \
    --fake-score-model "$SCORE_MODEL" \
    --num-iterations 505 \
    --num-edits 10 \
    --fake-score-warmup-steps 5 \
    --generator-update-every 5 \
    --real-guidance-scale 2.0 \
    --save-generator-updates 1 2 5 10 15 20 30 40 50 60 70 80 90 100 \
    --validation-manifest "$VAL_MANIFEST" \
    --validation-num-edits 20 \
    --validation-generator-updates 1 2 5 10 15 20 30 40 50 60 70 80 90 100 \
    --wandb-project editing-dmd \
    --wandb-run-name acedit-base-recipe \
    --wandb-mode online

echo "9B-student (g2, cumulative) run completed successfully"
