# ACEdit: Stable Multi-Turn Image Editing via Asymmetric Conditioning

Training code for [ACEdit](https://arxiv.org/abs/2610.22328) (Dorfman\*, Goren\*,
Barak\*, Cohen-Or, Patashnik). This is a research snapshot, not a polished
release. Internally the project was called *Editing-DMD*, so the code and docs
use these names:

| Paper | Code |
|---|---|
| student / editor `G` | generator |
| teacher | real score (`real_score`) |
| auxiliary editor | fake score (`fake_score`) |
| compound instruction | cumulative score prompt (`--score-prompt-mode cumulative`, the default) |

Design and implementation notes are in
[`EDITING_DMD_DESIGN.md`](EDITING_DMD_DESIGN.md); environment setup is in
[`env/README.md`](env/README.md). `Self-Forcing/` is a copy of the
original [Self-Forcing](https://self-forcing.github.io) code release,
kept for reference only (nothing imports it).

## Data and checkpoints

The paper's checkpoints are on Hugging Face, in
[`ACEdit/ACEdit`](https://huggingface.co/ACEdit/ACEdit):

| File | Contents |
|---|---|
| `flux2-klein-9b/generator_update_0340.pt` | the paper's FLUX.2 model: student LoRA after 340 generator updates (inference only) |
| `flux2-klein-9b/full_checkpoint_update_0340.pt` | the same checkpoint with the auxiliary editor's LoRA and STAC tokens and both optimizer states (for `scripts/validate_from_checkpoint.py` or resuming training) |
| `fibo-2.0-edit-turbo/generator_update_0450.pt` | the paper's FIBO model: student LoRA after 450 generator updates (inference only) |
| `fibo-2.0-edit-turbo/full_checkpoint_update_0450.pt` | its full checkpoint |

The repository also holds the checkpoint of every other row of the paper's tables (ablations, training length,
training data) and of the appendix figure on training without the auxiliary editor; its model card maps each folder
to its row. Download what you need into the repository root, e.g. the two paper models' inference checkpoints:

```bash
hf download ACEdit/ACEdit flux2-klein-9b/generator_update_0340.pt fibo-2.0-edit-turbo/generator_update_0450.pt \
    --local-dir .
```

The LoRAs adapt FLUX.2 [klein] 9B and FIBO 2.0, so using them is also subject to those models' licenses.

The training and validation images are attached to this repository's GitHub release as `acedit_images.zip` (the 96
synthetic training images and the 11 validation images). Unzip them into `manifests/`:

```bash
unzip acedit_images.zip -d manifests/   # creates manifests/images/
```

Every manifest under `manifests/train/` and `manifests/val/` refers to its
images as `../images/<file>.png`, resolved relative to the manifest file, so no
path editing is needed. The paper's training data is
`manifests/train/real_train_v1_train_manifest_10edit.jsonl` (FLUX.2) and
`manifests/train/fibo2_real_train_v1_10edit_qwen35_9b.jsonl` (the same chains with VGL captions, FIBO).

## Paper models

The paper's model adds a step-aware critic (STAC,
[`editing_dmd/stac_conditioning.py`](editing_dmd/stac_conditioning.py)) to the
base recipe below. The auxiliary editor (fake score) gets 4 learned tokens for the
student's exit step and 4 for the editing turn, appended to its text sequence
(`--fake-stac-conditions gen_step edit`). The student and the teacher are
unchanged, so a trained checkpoint is a plain student LoRA and inference is
the same as below.

**FLUX.2 Klein 9B.** The paper's checkpoint is the one after 340 generator
updates (`checkpoints/generator_update_0340.pt`); both learning rates are twice
the recipe's defaults.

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

**Bria Fibo 2.0.** The paper's checkpoint is the one after 450 generator
updates. Fibo needs its own environment (diffusers 0.42, which has
`BriaFibo2Pipeline`) and VGL-captioned manifests; see
[`docs/fibo2_port.md`](docs/fibo2_port.md).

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

## Evaluating on EdiVal-10

The paper's benchmark (250 chains of 10 cumulative edits on GEdit-Bench photos) and the script that computes its
metrics are in [`edival10/`](edival10/README.md); get its photos first (`edival10/README.md`, "Images").
`scripts/run_edival10.py` rolls a model out on every chain with the seed the paper used for that chain and writes the
turns where `edival10/evaluate.py` reads them:

```bash
python scripts/run_edival10.py --model flux2 --checkpoint flux2-klein-9b/generator_update_0340.pt \
    --pred-dir outputs/edival10/acedit_flux2
python scripts/run_edival10.py --model fibo --checkpoint fibo-2.0-edit-turbo/generator_update_0450.pt \
    --pred-dir outputs/edival10/acedit_fibo      # in the FIBO environment
python edival10/evaluate.py --pred outputs/edival10/acedit_flux2 --out outputs/edival10/acedit_flux2_scores \
    --metrics local,hps                          # + --metrics kris with a VLM judge (edival10/README.md)
```

Without `--checkpoint` it runs the base model. `--chains` picks chains, `--shard i/n` splits them over processes, and
an interrupted run resumes. The ablation checkpoints are rolled out the way they were trained:
`--student-refs anchor` for "student sees source image" and `--vae-roundtrip` for the VAE-pass rows. FIBO is prompted
with the VGL captions it was trained on, precomputed for the 250 chains in `edival10/fibo_vgl_prompts.jsonl.gz`
([`docs/fibo2_port.md`](docs/fibo2_port.md)).

On other GPUs than ours the turns can differ from the paper's by small numerical amounts that grow along a chain, so
expect the means of the paper's Table 1 within their standard errors, not identical images.

## Other experiments in the paper

**Ablations** (supplement, "Ablations"). Each arm is the FLUX.2 command above with `--num-iterations 505` (100
generator updates) and `--save-generator-updates 100 --validation-generator-updates 100` in place of the u340/u500
ones, plus one flag; Hugging Face `ACEdit/ACEdit` holds each arm's u100 checkpoint:

| Arm | Flag | Checkpoints (`ablations/...`) | Evaluate with |
|---|---|---|---|
| ACEdit at u100 (the control) | none | `acedit` | `run_edival10.py` |
| Teacher sees previous image | `--score-history prev` | `teacher_previous_image` | `run_edival10.py` |
| Student sees source image | `--student-refs anchor` | `student_source_image` | `run_edival10.py --student-refs anchor` |
| VAE pass between turns (training) | `--vae-roundtrip` | `vae_pass_in_training` | `run_edival10.py`, with and without `--vae-roundtrip` |

The two reference arms ([`editing_dmd/multiref.py`](editing_dmd/multiref.py)) give the model both images with a
prompt that says which is which. `scripts/probe_multiref_speed.py` measures time and peak memory per update for the
recipe and the reference arms. The checkpoints under `ablations/no_auxiliary_editor/` (the appendix figure on training
without the auxiliary editor) are provided for inference; their training variants are not part of this code.

**Training length** (supplement, "Training length"). Each paper run was continued in two resumes of the same command
plus `--resume-from <checkpoint>`, each into a new `--output-dir` with new milestones (a resume may change `--num-iterations` and the save/validation
updates):

| Model | Resume 1 | Resume 2 |
|---|---|---|
| FLUX.2 | from `generator_update_0500.pt`, `--num-iterations 4005 --save-generator-updates 520 540 ... 800` (every 20) | from that run's `generator_update_0800.pt`, `--num-iterations 5005 --save-generator-updates 820 840 ... 1000` |
| FIBO | from `generator_update_0500.pt`, `--num-iterations 4005 --save-generator-updates 550 600 ... 800` (every 50) | from that run's `generator_update_0750.pt`, `--num-iterations 5005 --save-generator-updates 800 850 ... 1000` |

Both used `--validation-generator-updates` at the last milestone only. Checkpoints: `training_length/flux2-klein-9b` (u940) and `training_length/fibo-2.0-edit-turbo` (u1000). To continue
from a downloaded full checkpoint (`full_checkpoint_update_NNNN.pt`), repeat the run's command with
`--resume-from <full_checkpoint_update_NNNN.pt> --resume-ignore-mismatch`: these checkpoints predate the run settings newer checkpoints record, so there is nothing to
check the continuation against.

**Training data** (supplement, "Training data"). The base recipe below, trained to u500, on real photos (DOCCI,
CommonCatalog) and on FLUX.2 "twins" of them instead of our 96 synthetic images. The sets, how they were built, the
training command and the checkpoints (`data_scale/...`) are in [`docs/training_data.md`](docs/training_data.md).

## Base recipe (without STAC)

The paper's models extend this recipe with STAC and longer training, and the FLUX.2
model also doubles the learning rates (see [Paper models](#paper-models)). The recipe is a matched 9B family with
classifier-free guidance on the teacher:

| Component | Model | Notes |
|---|---|---|
| Generator (student) | `black-forest-labs/FLUX.2-klein-9B` (distilled, 4-step) | + LoRA (rank 16, alpha 16, dropout 0) |
| Real score (teacher) | `black-forest-labs/FLUX.2-klein-base-9B` | frozen; CFG scale **2.0** (`--real-guidance-scale 2.0`) |
| Fake score | `black-forest-labs/FLUX.2-klein-base-9B` | + LoRA, unguided |

Training: `manifests/train/real_train_v1_train_manifest_10edit.jsonl` (96
images, 10 cumulative edits each, 1024x1024), 505 iterations, fake-score warmup
5, a generator update every 5 iterations (100 generator updates in total),
default learning rates (generator 2e-5, fake score 4e-6), seed 0, checkpoint after
100 generator updates (`checkpoints/generator_update_0100.pt`).

The exact launch script is
[`slurm/train_9bs_cfg2_cumulative.sbatch`](slurm/train_9bs_cfg2_cumulative.sbatch)
(the `#SBATCH` lines and paths in it are cluster-specific).

**The code defaults use the same 9B models, but not the same guidance.**
`scripts/train_editing_dmd.py` defaults to the `FLUX.2-klein-9B` student and
`FLUX.2-klein-base-9B` real/fake scores, but `--real-guidance-scale` defaults
to 1.0 (unguided), so pass `--real-guidance-scale 2.0`, as the launch script
does.

### Inference with a trained checkpoint

On your own chains (a manifest in the format of `manifests/val/`):

```bash
python scripts/infer_from_checkpoint.py \
    --checkpoint flux2-klein-9b/generator_update_0340.pt \
    --num-inference-steps 4 \
    --manifest <manifest.jsonl> --num-edits <N> --output-dir <out_dir>
```

For FIBO add `--model-family fibo` and give a manifest whose instructions are VGL prompts
(`scripts/fibo/build_vgl_chain_manifest.py`, [`docs/fibo2_port.md`](docs/fibo2_port.md)). Use
`<run_dir>/checkpoints/generator_update_NNNN.pt` instead for a checkpoint you trained yourself.

For rewritten net-state score prompts, use
`manifests/train/real_train_v1_train_manifest_10edit_aggregated.jsonl` with
`--score-prompt-mode aggregated`. See
[aggregated-prompt training](docs/aggregated_prompt_training.md) for the schema
and command; the generator continues to execute the original local edits.

## License

The code is released under the MIT license ([`LICENSE`](LICENSE)). `Self-Forcing/` keeps its own Apache-2.0 license
([`Self-Forcing/LICENSE`](Self-Forcing/LICENSE)), and the EdiVal-10 benchmark has its own terms
([`edival10/LICENSE`](edival10/LICENSE)).
