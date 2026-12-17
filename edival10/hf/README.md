---
license: cc-by-4.0
task_categories:
- image-to-image
language:
- en
size_categories:
- n<1K
pretty_name: EdiVal-10
tags:
- image-editing
- multi-turn
- benchmark
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
---

# EdiVal-10

[Paper (arXiv)](https://arxiv.org/abs/2610.22328) ·
[Hugging Face paper page](https://huggingface.co/papers/2610.22328) ·
[Project page](https://saradorfman1.github.io/ACEdit/) ·
[Code and evaluation](https://github.com/saradorfman1/ACEdit/tree/main/edival10)

EdiVal-10 is a benchmark for **multi-turn image editing**: 250 chains of **10 cumulative local edits** on real
photographs from GEdit-Bench, center-cropped and resized to 1024x1024. Each chain also reserves one or two
**anchor** objects that no instruction edits or mentions, so preservation can be measured against the source
photo after every turn. It extends [EdiVal](https://github.com/TianyuCodings/EdiVal) from 3 turns to 10 and is
the evaluation benchmark of [ACEdit](https://arxiv.org/abs/2610.22328).

```python
from datasets import load_dataset
ds = load_dataset("ACEdit/EdiVal-10", split="test")
chain = ds[0]   # chain["image"] is turn 0; apply chain["instructions"][0..9] in order

# evaluate.py (in the code repository) reads the photos from edival10/images/<id>.png:
import os
os.makedirs("edival10/images", exist_ok=True)
for c in ds:
    c["image"].save(f"edival10/images/{c['id']}.png")   # pixel-identical to the benchmark
```

## Protocol

Turn k applies `instructions[k-1]` to the output of turn k-1, so the edits accumulate. The metrics read turns 1
and 10. In the paper every method edits at 1024x1024 and sees only the previous turn's image and the current
instruction. The evaluation script (`evaluate.py`, in the code repository) computes the six columns below.

## Fields

| Field | Meaning |
|---|---|
| `id` | chain id (`"003"`) |
| `image` | the source photo (turn 0), 1024x1024 |
| `gedit_index` | the photo's index among GEdit-Bench's English rows after removing duplicate images |
| `instructions` | the 10 instructions, in order |
| `edit_types` | each turn's type (8 local types): `subject_add` 894, `color_alter` 575, `subject_replace` 479, `material_alter` 440, `subject_remove` 77, `text_change` 27, `count_change` 7, `position_change` 1 |
| `targets` | the object each turn edits (for `subject_add`, the object it adds) |
| `format_instructions` | EdiVal-style templated form of each instruction, objects in `[...]` |
| `anchors` | 1-2 objects no instruction edits or mentions: `name` and `box_cxcywh` (center x, center y, width, height), normalized |
| `edited_boxes` | for every turn that edits an object already in the photo: `turn`, `object` and its `boxes_cxcywh` in the source |

## How it was built

A language model lists the objects in each photo with EdiVal's object-listing prompt and GroundingDINO grounds
them. The language model then writes ten instructions from a per-chain plan of grounded objects and edit types.
Rule-based validators and a language-model critic check every chain, rejected turns are rewritten, and chains
with unresolved issues are dropped. Every language-model step used Claude Sonnet 5.5. The exact prompts and
procedure are in `PROMPTS.md` in the code repository.

## Leaderboard

Results after 10 edits for the methods of the paper's Table 1: mean over the 250 chains (anchor DINO over the 147
chains with a usable anchor). The paper reports the same models on 252 chains; this release drops two chains
(205 and 433) for content, which moves no number by more than 0.01. The ACEdit rows are the paper's Table 1 models
(with a step-aware critic: 340 generator updates on FLUX.2, 450 on FIBO), not the earlier checkpoint in the v0.1
release of [saradorfman1/ACEdit](https://github.com/saradorfman1/ACEdit/releases/tag/v0.1). Standard errors are in the paper's supplementary material. KRIS scores are 1-5, judged by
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

## License and content

Annotations (instructions, boxes, metadata) are released under **CC BY 4.0**. The photos come from
[GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench) (MIT license), center-cropped and resized.
They include people, brands, logos and posters; we redistribute them only for research evaluation. If you appear
in a photo or hold rights to one and want it removed, open a discussion on this page and we will remove it.

This is an evaluation set: please do not train on it.

## Citation

```bibtex
@article{dorfman2026acedit,
  title   = {ACEdit: Stable Multi-Turn Image Editing via Asymmetric Conditioning},
  author  = {Dorfman, Sara and Goren, Nir and Barak, Gal and Cohen-Or, Daniel and Patashnik, Or},
  journal = {arXiv preprint arXiv:2610.22328},
  year    = {2026}
}
```

Please also cite GEdit-Bench (Step1X-Edit, Liu et al., 2025), EdiVal (Chen et al.) and KRIS-Bench (Wu et al., 2025).
