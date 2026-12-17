# Training data: DOCCI and CommonCatalog (supplement, "Training data")

The supplement's training-data table trains the base recipe (README, "Base recipe": no STAC, default learning
rates) on real photos instead of our 96 synthetic training images, and on FLUX.2 "twins" of those photos: a
text-to-image rendering of each photo's caption, with the same edit instructions. This page describes the two photo
sets, how they were built, and the runs.

## The sets

| Set | Scenes | Manifests (`train_real` = photos, `train_synth` = twins) |
|---|---|---|
| DOCCI (Onoe et al., 2024), train split | 922 | `manifests/docci/train_{real,synth}.jsonl` |
| DOCCI, a bucket-proportional subset | 96 | `manifests/docci/train_{real,synth}_96.jsonl` |
| CommonCatalog CC-BY (`common-canvas/commoncatalog-cc-by`) | 914 | `manifests/commoncatalog/train_{real,synth}.jsonl` |
| Photos and twins mixed | 1844 / 1828 rows | `manifests/train/{docci,cc}_mix_10edit.jsonl` (`scripts/build_mix_manifests.py`) |

Every scene has 10 cumulative edit instructions in the slot structure of our 96-image set (slots 1-5 one each of
Add / Change / Replace / Remove / Make, slots 6-10 Change / Add / Remove / Replace / Make), the same for the photo and its
twin. Images are 1152x864 or 864x1152: DOCCI's are selected at 4:3 and resized (a source a pixel off 4:3 loses that
pixel), CommonCatalog's are center-cropped to 4:3 first.

**Images are not in this repository.** The manifests list them as `../../data/{docci_subset,commoncatalog_subset}/...`,
i.e. under `data/` at the repository root. Rebuild the photos from the source datasets, under their licenses (DOCCI:
CC BY 4.0; CommonCatalog CC-BY: each photo's own CC BY license, credited in its metadata):
`scripts/prepare_docci_images.py --data-dir data/docci_subset` and
`scripts/prepare_commoncatalog_images.py --data-dir data/commoncatalog_subset`. Then render the twins
(FLUX.2-klein-9B, seeds and settings in `synth_images.jsonl`; a rendering on other hardware can differ slightly from
ours, whose sha256 is recorded there). `--num-shards n --shard-index i` splits the work; `--merge` then writes the index:

```bash
python scripts/generate_docci_synthetic.py            # DOCCI (the defaults), then again with --merge
python scripts/generate_docci_synthetic.py \
    --real-images manifests/commoncatalog/synth_jobs.jsonl --selection manifests/commoncatalog/captions.jsonl \
    --output-dir data/commoncatalog_subset/synth --synth-index manifests/commoncatalog/synth_images.jsonl
                                                       # CommonCatalog, then again with --merge
```

These scripts rewrite the committed
`real_images.jsonl` / `synth_images.jsonl` with what they produced, so `git diff manifests/` shows any image whose sha256
differs from ours (`git checkout manifests/` restores them).

## How they were built

DOCCI (`manifests/docci/`):
1. `scripts/select_docci.py`: about 1000 scenes plus a reserve, balanced over 5 content buckets, from DOCCI's metadata
   (`selection.jsonl`; `labels.jsonl`: each caption's bucket and flags, by Claude Sonnet subagents);
   `scripts/check_docci_duplicates.py`; `scripts/prepare_docci_images.py` (`real_images.jsonl`).
2. `scripts/generate_docci_synthetic.py`: each photo's twin, FLUX.2-klein-9B text-to-image from its DOCCI caption at the
   photo's size, 28 steps, seed = the DOCCI number (`synth_images.jsonl`); `scripts/check_docci_synthetic.py`: CLIP
   fidelity of each pair (`synthetic_fidelity.json`); failures go to `drops.jsonl`.
3. The 10 instructions per scene (`instructions.jsonl`): written by Claude Sonnet agents from the caption and both
   images, with the brief in `scripts/instruction_writing/` (which also records the rewrite rounds and the drop rule);
   `scripts/verify_docci_instructions.py` checks every instruction against both images with Qwen2.5-VL-7B, and failed
   slots are rewritten (two rounds). The verifier's raw replies are not included.
4. `scripts/finalize_docci_selection.py` (`real_1000.jsonl`: the picks after drops and reserve swaps) and
   `scripts/build_docci_manifests.py`, which writes the four `train_*.jsonl` from `real_1000.jsonl`,
   `synth_images.jsonl` and `instructions.jsonl`.

CommonCatalog (`manifests/commoncatalog/`): `scripts/build_commoncatalog_pool.py` (candidate pool from the parquet
metadata), `scripts/select_commoncatalog.py` (labels by Claude Sonnet subagents on each candidate's caption, title and
tags; `labels.jsonl`), `scripts/prepare_commoncatalog_images.py`, `scripts/caption_commoncatalog.py` (Qwen2.5-VL QC and
dense captions, `captions.jsonl`), `scripts/finalize_commoncatalog_selection.py`, then the DOCCI scripts of steps 2-4
with the CommonCatalog files as arguments (twins from the Qwen captions, seed = the Flickr photo id; give
`check_docci_synthetic.py` also `--sheet-dir data/commoncatalog_subset/synth/review`), e.g.

    python scripts/build_docci_manifests.py --final manifests/commoncatalog/real_1000.jsonl \
        --synth-images manifests/commoncatalog/synth_images.jsonl \
        --instructions manifests/commoncatalog/instructions.jsonl --output-dir manifests/commoncatalog

`scripts/tests/test_training_data_manifests.py` checks that `build_docci_manifests.py` rebuilds all eight
`train_*.jsonl` byte-identical from the committed inputs, and `build_mix_manifests.py` both mixes. The manifests
predate the runs that read them (their `config.json` names these files).

## The runs

Each row is the base recipe (top-level README, "Base recipe": no STAC, default learning rates) with another
`--manifest`, reported after 100 and 500 generator updates (our runs went on to 3000 iterations; the checkpoints
do not depend on the total):

```bash
python scripts/train_editing_dmd.py --manifest <manifest> --output-dir <run_dir> \
    --generator-model black-forest-labs/FLUX.2-klein-9B \
    --real-score-model black-forest-labs/FLUX.2-klein-base-9B --fake-score-model black-forest-labs/FLUX.2-klein-base-9B \
    --num-edits 10 --num-iterations 2505 --fake-score-warmup-steps 5 --generator-update-every 5 \
    --real-guidance-scale 2.0 --score-prompt-mode cumulative \
    --lora-rank 16 --lora-alpha 16 --lora-dropout 0 --num-inference-steps 4 --data-seed 0 --rollout-seed 0 \
    --save-generator-updates 100 500 --validation-generator-updates 100 500 \
    --validation-manifest manifests/val/val_manifest_20edit.jsonl --validation-num-edits 20
```

The checkpoints are in the Hugging Face model repository `ACEdit/ACEdit` under `data_scale/`:

| Row | `--manifest` | Checkpoints (`data_scale/...`) |
|---|---|---|
| Ours (synthetic), 96 | `manifests/train/real_train_v1_train_manifest_10edit.jsonl` | `synthetic_96` |
| DOCCI photos / twins, 96 | `manifests/docci/train_real_96.jsonl` / `train_synth_96.jsonl` | `docci_photos_96` / `docci_twins_96` |
| DOCCI photos / twins, 922 | `manifests/docci/train_real.jsonl` / `train_synth.jsonl` | `docci_photos_922` / `docci_twins_922` |
| CommonCatalog photos / twins, 914 | `manifests/commoncatalog/train_real.jsonl` / `train_synth.jsonl` | `commoncatalog_photos_914` / `commoncatalog_twins_914` |
| DOCCI / CommonCatalog mix | `manifests/train/docci_mix_10edit.jsonl` / `cc_mix_10edit.jsonl` | `docci_mix_1844` / `commoncatalog_mix_1828` |

The 922- and 914-scene runs saved generator-only checkpoints, so their folders have no `full_checkpoint_*`.
