"""Fidelity check for the DOCCI synthetic counterparts (see `generate_docci_synthetic.py`).

For each real/synthetic pair (`manifests/docci/real_images.jsonl` and
`synth_images.jsonl`) this scores, with CLIP ViT-L/14:

* `real_synth`: image-image cosine between the real photo and its synthetic
  counterpart -- does the generation depict the same scene?
* `synth_text` / `real_text`: image-text cosine against the caption's first
  sentence (CLIP reads only 77 tokens; DOCCI's first sentence names the main
  subject and viewpoint). `real_text` is the reference for what a faithful
  image scores, so `synth_text - real_text` isolates generation failures from
  captions that are just hard for CLIP.

Pairs below the `--flag-quantile` of `real_synth`, or whose synthetic image
scores well below its real image on the caption, are flagged and written
with a contact sheet for review; confirmed failures go into
`manifests/docci/drops.jsonl` (then rerun `finalize_docci_selection.py`).

Writes `manifests/docci/synthetic_fidelity.json` and, for review,
`<output-dir>/flagged_sheet_*.jpg`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DOCCI = ROOT / "manifests" / "docci"
CLIP = "openai/clip-vit-large-patch14"  # ships safetensors (torch < 2.6 cannot load .bin checkpoints)


def first_sentence(caption: str) -> str:
    return re.split(r"(?<=[.!?])\s", caption.strip(), maxsplit=1)[0]


@torch.no_grad()
def embed(paths: list[str], texts: list[str], device: str, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray | None]:
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP, use_safetensors=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP)

    def norm(x):
        x = x.pooler_output if hasattr(x, "pooler_output") else x
        return torch.nn.functional.normalize(x, dim=-1).cpu().numpy()

    img, txt = [], []
    for i in range(0, len(paths), batch_size):
        images = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        img.append(norm(model.get_image_features(**processor(images=images, return_tensors="pt").to(device))))
    for i in range(0, len(texts), batch_size):
        inputs = processor(text=texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
        txt.append(norm(model.get_text_features(**inputs)))
    return np.concatenate(img), (np.concatenate(txt) if txt else None)


def contact_sheets(flagged: list[dict], out_dir: Path, real_manifest: Path, synth_manifest: Path,
                   per_sheet: int = 12) -> list[Path]:
    """The rows' `real_image` / `synth_image` are relative to `real_manifest` / `synth_manifest`."""
    sheets = []
    for s in range(0, len(flagged), per_sheet):
        rows = flagged[s:s + per_sheet]
        sheet = Image.new("RGB", (2 * 320 + 30, len(rows) * 270), "white")
        draw = ImageDraw.Draw(sheet)
        for r, f in enumerate(rows):
            for c, (key, manifest) in enumerate((("real_image", real_manifest), ("synth_image", synth_manifest))):
                im = Image.open(resolve_image(f[key], manifest)).convert("RGB")
                im.thumbnail((320, 240))
                sheet.paste(im, (10 + c * 330, r * 270 + 22))
            draw.text((10, r * 270 + 4), f"{f['example_id']} [{f['bucket']}] real_synth={f['real_synth']:.3f} "
                      f"text real/synth={f['real_text']:.3f}/{f['synth_text']:.3f}", fill="black")
        path = out_dir / f"flagged_sheet_{s // per_sheet:02d}.jpg"
        sheet.save(path, quality=85)
        sheets.append(path)
    return sheets


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real-images", type=Path, default=DOCCI / "real_images.jsonl")
    p.add_argument("--synth-images", type=Path, default=DOCCI / "synth_images.jsonl")
    p.add_argument("--selection", type=Path, default=DOCCI / "selection.jsonl")
    p.add_argument("--output", type=Path, default=DOCCI / "synthetic_fidelity.json")
    p.add_argument("--sheet-dir", type=Path, default=ROOT / "data/docci_subset/synth/review")
    p.add_argument("--flag-quantile", type=float, default=0.05)
    p.add_argument("--text-gap", type=float, default=0.06, help="Flag when real_text - synth_text exceeds this.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    real = {json.loads(l)["example_id"]: json.loads(l) for l in args.real_images.open()}
    synth = {json.loads(l)["example_id"]: json.loads(l) for l in args.synth_images.open()}
    captions = {json.loads(l)["example_id"]: json.loads(l)["caption"] for l in args.selection.open()}
    ids = sorted(set(real) & set(synth))
    texts = [first_sentence(captions[i]) for i in ids]
    r_img, txt = embed([resolve_image(real[i]["image"], args.real_images) for i in ids], texts, args.device)
    s_img, _ = embed([resolve_image(synth[i]["image"], args.synth_images) for i in ids], [], args.device)

    rows = []
    for k, eid in enumerate(ids):
        rows.append({
            "example_id": eid, "bucket": real[eid]["bucket"], "reserve": real[eid]["reserve"],
            "real_synth": float(r_img[k] @ s_img[k]), "real_text": float(r_img[k] @ txt[k]), "synth_text": float(s_img[k] @ txt[k]),
            # re-based onto --output, the file that records them
            "real_image": manifest_relative(resolve_image(real[eid]["image"], args.real_images), args.output),
            "synth_image": manifest_relative(resolve_image(synth[eid]["image"], args.synth_images), args.output),
        })
    cut = float(np.quantile([r["real_synth"] for r in rows], args.flag_quantile))
    flagged = sorted((r for r in rows if r["real_synth"] <= cut or r["real_text"] - r["synth_text"] > args.text_gap),
                     key=lambda r: r["real_synth"])

    args.sheet_dir.mkdir(parents=True, exist_ok=True)
    sheets = contact_sheets(flagged, args.sheet_dir, args.output, args.output)
    stats = {k: {q: round(float(np.quantile([r[k] for r in rows], q)), 4) for q in (0.05, 0.25, 0.5, 0.75)} for k in ("real_synth", "real_text", "synth_text")}
    args.output.write_text(json.dumps({"pairs": len(rows), "stats": stats, "real_synth_flag_cut": round(cut, 4),
                                       "flagged": [{k: v for k, v in r.items() if not k.endswith("_image")} for r in flagged],
                                       "sheets": [manifest_relative(s, args.output) for s in sheets], "scores": rows}, indent=1) + "\n")
    print(json.dumps({"pairs": len(rows), "stats": stats, "flagged": len(flagged), "sheets": [str(s) for s in sheets]}, indent=2))


if __name__ == "__main__":
    main()
