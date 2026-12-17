# EdiVal-10

[Paper (arXiv)](https://arxiv.org/abs/2610.22328) ·
[Hugging Face paper page](https://huggingface.co/papers/2610.22328) ·
[Project page](https://saradorfman1.github.io/ACEdit/) ·
[Dataset on Hugging Face](https://huggingface.co/datasets/ACEdit/EdiVal-10)

EdiVal-10 is the evaluation benchmark of the ACEdit paper (Sec. 4, Table 1). It
has 250 chains of 10 cumulative local edits on real photographs from
GEdit-Bench, center-cropped and resized to 1024x1024. It extends
[EdiVal](https://github.com/TianyuCodings/EdiVal) from 3 turns to 10.

- **Objects**: a language model lists the objects in each photo with EdiVal's
  object-listing prompt, and GroundingDINO grounds them.
- **Edits**: every edit targets a grounded object and has one of eight local
  types.
- **Anchors**: each chain reserves one or two objects that no instruction may
  edit or mention.
- **Instructions**: a language model writes them from a per-chain plan of
  objects and edit types. Rule-based validators and a critic pass check them,
  and rejected turns are rewritten.

Every language-model step used Claude Sonnet 5.5. [`PROMPTS.md`](PROMPTS.md) gives
the exact prompts and the build procedure.

## Files

| File | Contents |
|---|---|
| `edival10.jsonl` | the 250 chains, one per line (fields below) |
| `images/<id>.png` | the 250 source photos, 1024x1024 (not in git; see [Images](#images)) |
| `sources.sha256` | sha256 of each source photo's RGB pixel bytes |
| `build_images.py` | rebuilds `images/` from the public GEdit-Bench release and checks every photo against `sources.sha256` |
| `evaluate.py` | the paper's metrics (see [Evaluation](#evaluation)) |
| `PROMPTS.md` | the prompts that built the chains: object listing, instruction writing and review |
| `paper_seeds.json` | the seed of each chain in the paper's rollouts, per model (`scripts/run_edival10.py` uses them) |
| `fibo_vgl_prompts.jsonl.gz` | FIBO 2.0's prompts for each chain: a VGL caption of the expected result plus the instruction, per turn (`docs/fibo2_port.md`) |

Fields of `edival10.jsonl`:

| Field | Meaning |
|---|---|
| `id` | chain id, also the image name (`"003"`) |
| `image` | `images/<id>.png`, relative to this directory |
| `gedit_index` | the photo's index among GEdit-Bench's English rows after removing duplicate images (see `build_images.py`) |
| `instructions` | the 10 instructions, in order |
| `edit_types` | EdiVal's type of each turn: `subject_add` 894, `color_alter` 575, `subject_replace` 479, `material_alter` 440, `subject_remove` 77, `text_change` 27, `count_change` 7, `position_change` 1 |
| `targets` | the object each turn edits (for `subject_add`, the object it adds) |
| `format_instructions` | EdiVal-style templated form of each instruction, objects in `[...]` |
| `anchors` | 1-2 objects that no instruction edits or mentions: `name` and `box_cxcywh`, the GroundingDINO box as (center x, center y, width, height), normalized to the 1024x1024 photo |
| `edited_boxes` | for every turn that edits an object already in the photo (all types except `subject_add`): `turn`, `object` and its `boxes_cxcywh` in the source |

## Images

Use either of these:

- **Download** `edival10_images.zip` from this repository's GitHub release,
  then run `unzip edival10_images.zip -d edival10/`. This creates
  `edival10/images/`.
- **Rebuild** the photos from GEdit-Bench (MIT license):

  ```bash
  hf download stepfun-ai/GEdit-Bench --repo-type dataset --local-dir <G>
  python edival10/build_images.py --gedit <G>   # needs pyarrow + Pillow < 13
  ```

  This fails loudly if any rebuilt photo differs from ours, pixel for pixel. Pillow 10.4, 11.3 and 12.2
  reproduce all 250; Pillow 13 resizes 68 of them differently, so use the zip there.

## Protocol

A chain starts from `images/<id>.png` (turn 0). Turn k applies `instructions[k-1]`
to the output of turn k-1, so the edits accumulate. Save every turn as
`<pred_dir>/<id>/turn_01.png` ... `turn_10.png`. The metrics read turns 1
and 10. In the paper, every method edits at 1024x1024 and sees only the
previous turn's image and the current instruction. A prediction at another
resolution is resized to 1024x1024 for the local metrics.

The ACEdit code runs any of the paper's checkpoints, or the base models, this way:
`scripts/run_edival10.py` in the repository root (its README, "Evaluating on EdiVal-10").

## Evaluation

`evaluate.py` computes the columns of the paper's Table 1, all on turn 10 and
averaged over chains. Appendix "Evaluation Metrics" of the paper gives the
details.

| Group | Metric | `--metrics` | Better |
|---|---|---|---|
| Quality | KRIS-Bench image-quality score of turn 10 (1-5, VLM judge) | `kris` | higher |
| Quality | \|ΔHPSv3\|: absolute value of the mean change in HPSv3 from turn 1 to turn 10 (prompt "a photo") | `hps` | lower |
| Preservation | KRIS-Bench consistency score on [source, turn 10] + the 10 instructions (1-5) | `kris` | higher |
| Preservation | Anchor distance: DINOv2-base CLS distance on the anchor objects, with edited boxes greyed out; only anchors with at least 30% of the box left (147 of 250 chains have one) | `local` | lower |
| Preservation | Background distance: LPIPS (alex) outside the boxes of all edited objects | `local` | lower |
| Editing | KRIS-Bench instruction-following score on [source, turn 10] + the 10 instructions (1-5) | `kris` | higher |

```bash
# Python 3.12; hpsv3 pins transformers 4.45.2 and imports matplotlib and tensorboard without declaring them
pip install torch lpips hpsv3 matplotlib tensorboard openai pillow numpy

# DINOv2 / LPIPS and HPSv3 (one GPU)
python edival10/evaluate.py --pred <pred_dir> --out <out_dir> --metrics local,hps

# The judge: the paper uses Gemma-4-31B behind vLLM's OpenAI-compatible server
vllm serve google/gemma-4-31B-it --served-model-name judge --port 8000 \
    --max-model-len 16384 --limit-mm-per-prompt '{"image": 3}'
python edival10/evaluate.py --pred <pred_dir> --out <out_dir> --metrics kris \
    --judge-url http://127.0.0.1:8000/v1

# Means, and a comparison paired over chains with another method's <out_dir>
python edival10/evaluate.py --pred <pred_dir> --out <out_dir> --summary-only --compare <other_out_dir>
```

- **Judge prompts**: the three prompts are KRIS-Bench's, unchanged. Thinking
  is off. The first request is greedy; an unparsable reply is resent at
  temperature 0.7, up to 5 attempts.
- **Judge cost**: 3 calls per chain, so 750 per method.
- **Resuming**: results are appended per chain to `<out_dir>/*.jsonl`, so an
  interrupted run picks up where it stopped.
- **Other judges**: `--judge-model` and `--judge-api-key` point the judge at
  another OpenAI-compatible server. Use `--no-vllm-thinking-flag` if the
  server rejects vLLM's `chat_template_kwargs`.
- **Comparing methods**: the paper takes the per-chain difference between two
  methods. A difference counts as significant when it exceeds twice its
  standard error. `--compare` prints these differences.

## Leaderboard

Results after 10 edits for the methods of the paper's Table 1: mean over the 250 chains (anchor DINO over the 147
chains with a usable anchor). The paper reports the same models on 252 chains; this release drops two chains
(205 and 433) for content, which moves no number by more than 0.01. The ACEdit rows are the paper's Table 1 models
(with a step-aware critic: 340 generator updates on FLUX.2, 450 on FIBO), not the earlier checkpoint in this
repository's v0.1 release. Standard errors are in the paper's supplementary material. KRIS scores are 1-5, judged by
Gemma-4-31B with KRIS-Bench's prompts.

| Backbone | Method | Quality KRIS ↑ | \|ΔHPS\| ↓ | Preservation KRIS ↑ | Anchor DINO ↓ | Background LPIPS ↓ | Editing KRIS ↑ |
|---|---|---|---|---|---|---|---|
| FLUX.2-klein-base-9B | Base model | 1.42 | 3.18 | 1.08 | .659 | .531 | 3.10 |
| FLUX.2-klein-base-9B | MT-OPSD | 1.95 | 2.55 | 1.29 | .506 | .456 | 3.16 |
| VINCIE-7B | VINCIE | 2.08 | 2.18 | 2.87 | .367 | .373 | 2.98 |
| FLUX.2-klein-9B | Base model | 2.74 | 0.78 | 3.03 | .314 | .351 | 3.30 |
| FLUX.2-klein-9B | + Emu Edit | 2.85 | **0.16** | 3.52 | .176 | .232 | 3.23 |
| FLUX.2-klein-9B | + VAE-LFA | 2.76 | 0.86 | 2.99 | .293 | .314 | 3.21 |
| FLUX.2-klein-9B | + FreqEdit | 2.84 | 0.83 | 3.18 | .283 | .331 | 3.38 |
| FLUX.2-klein-9B | **ACEdit (ours)** | **3.35** | 0.23 | **3.97** | **.163** | **.217** | **3.41** |
| FIBO-2.0-edit-turbo | Base model | 3.46 | 0.26 | 4.17 | .189 | .301 | **4.18** |
| FIBO-2.0-edit-turbo | **ACEdit (ours)** | **3.47** | **0.01** | **4.72** | **.119** | **.192** | 4.16 |

Bold marks the best result per model family (FLUX.2, FIBO). To add a method, open an issue or a pull request with
your `summary.json` from `evaluate.py`.

Re-running `evaluate.py` on the ACEdit (FLUX.2) outputs in a fresh environment reproduced background LPIPS and
anchor DINO to within 0.002 per chain. HPSv3 runs in bf16 and moves by about 0.06 per image across GPUs and library
versions; the per-chain ΔHPS correlated 0.997 with the paper's, and the mean |ΔHPS| came out 0.24 against 0.23 here.
The Gemma judge (vLLM, temperature 0) gave the same score as the paper's run on 84-93% of chains, depending on the
KRIS metric, and every KRIS mean was within 0.01 of the table. Compare methods scored in the same environment, with
`--compare`.

## Known limitations

- The boxes come from GroundingDINO and are coarse. An anchor can lie largely
  inside the box of an edited object, which is why only 147 chains have a
  usable anchor.
- Later "add" instructions were written against the original photo. Some of
  them place a new object where an earlier addition already sits, and a model
  that redraws that spot loses the earlier object.

## Credits

The photos come from GEdit-Bench (Step1X-Edit, Liu et al., 2025; MIT license).
The chain construction follows EdiVal (Chen et al.), and the judge prompts
come from KRIS-Bench (Wu et al., 2025).

## License

The chains, boxes and code in this directory are released under CC BY 4.0 (data) and MIT (code); see [`LICENSE`](LICENSE). Two quoted prompts
keep their own terms: KRIS-Bench's judge prompts in `evaluate.py` (Apache-2.0) and EdiVal's object-listing prompt in
`PROMPTS.md`. The photos are
GEdit-Bench's (MIT license), center-cropped and resized. They include people, brands, logos and posters; we
redistribute them only for research evaluation. If you appear in a photo or hold rights to one and want it
removed, open an issue and we will remove it.

## Citation

```bibtex
@article{dorfman2026acedit,
  title   = {ACEdit: Stable Multi-Turn Image Editing via Asymmetric Conditioning},
  author  = {Dorfman, Sara and Goren, Nir and Barak, Gal and Cohen-Or, Daniel and Patashnik, Or},
  journal = {arXiv preprint arXiv:2610.22328},
  year    = {2026}
}
```

Please also cite GEdit-Bench (Step1X-Edit), EdiVal and KRIS-Bench (see Credits).
