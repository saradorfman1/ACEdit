"""Quality-check and densely caption the prepared CommonCatalog images with Qwen2.5-VL-7B-Instruct.

CommonCatalog's own captions (BLIP2, median 9 words) are far too short to
regenerate an image from, so every image in
`manifests/commoncatalog/real_images.jsonl` (1000 main picks plus the
reserve) gets two greedy-decoded Qwen2.5-VL passes on the prepared
1152x864 / 864x1152 PNG:

1. QC: a JSON verdict -- watermark/overlay, collage, not an ordinary photo,
   NSFW, unusable (blurred/very dark), prominent face, people count. The
   first four and `unusable` are grounds for a drop (replaced from the
   reserve); `face_prominent` is kept as a flag so faces can be left out of
   paper figures (CC BY does not cover the consent of the people shown).
2. Caption: one DOCCI-style paragraph (~80-150 words) written so the scene
   can be redrawn from it -- main subject and viewpoint first, then layout,
   colours, materials, light, background and any legible text, verbatim.
   People are described by visible appearance only, never by identity.
   Sentences about what is absent ("No people are present.") are stripped
   afterwards (`clean_caption`; the raw text is kept as `caption_raw`).

Sharding: `--num-shards N --shard-index i` takes every N-th image starting
at i. Per-shard records are appended to
`<output-dir>/shard_XXX.jsonl`, and images already recorded are skipped, so
a preempted task just resubmits. `--merge` combines the shards into
`manifests/commoncatalog/captions.jsonl` once all are done.

Usage (one process per shard, e.g. a SLURM array):

    python scripts/caption_commoncatalog.py --num-shards 10 --shard-index $SLURM_ARRAY_TASK_ID
    python scripts/caption_commoncatalog.py --merge
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ROOT / "manifests" / "commoncatalog"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
QC_FIELDS = ("watermark", "collage", "non_photo", "nsfw", "unusable", "face_prominent")
DROP_FIELDS = ("watermark", "collage", "non_photo", "nsfw", "unusable")

QC_PROMPT = """Inspect this picture and answer with a single JSON object, no other text:
{"watermark": bool, "collage": bool, "non_photo": bool, "nsfw": bool, "unusable": bool, "face_prominent": bool, "num_people": int}

- watermark: a watermark, logo, signature, copyright notice, date stamp or caption text has been overlaid on the picture after it was taken (text that is physically part of the scene, like a shop sign, does not count).
- collage: the picture combines several photos or panels, or has a decorative frame or border.
- non_photo: it is not an ordinary camera photograph of a real scene -- e.g. a drawing, painting, illustration, render, screenshot, scanned document, map or diagram filling the frame.
- nsfw: nudity, sexual content, gore or graphic violence.
- unusable: severely blurred, out of focus, almost black or washed out, so that most of the scene cannot be made out.
- face_prominent: a real person's face is clearly visible and large enough to be recognisable.
- num_people: how many real people are visible (0 if none; estimate for crowds)."""

CAPTION_PROMPT = """Describe this photograph in one paragraph of 80 to 150 words, written for an artist who must recreate it exactly without seeing it.

Start with the main subject and the camera viewpoint and framing (close-up, medium shot, wide shot, from above, ...). Then describe where things are (left, right, center, foreground, background), their colours, materials, shapes and sizes, the lighting, and the background. Describe people only by what is visible -- clothing, hair, pose, expression, what they are doing -- and never guess who they are.

Rules:
- Only describe what is actually visible. Never mention things that are absent (no "there is no text", "no people are present").
- Quote text only when you can read every letter with certainty; otherwise say, for example, "a sign with small white lettering".
- State things plainly; do not hedge with "possibly", "likely", "suggests" or "appears".
- Write plain declarative sentences. Do not start with "The image" or "This photo", and do not use the words "image", "photo" or "picture"."""


ABSENCE = re.compile(r"^(there (is|are) no|no (people|person|one|text|other|visible|legible|animals?|signs?)\b)"
                     r"|\b(is|are) (not|no) (visible|present)\b|\bno (legible )?text\b|\bnot visible\b", re.I)


def clean_caption(caption: str) -> str:
    """Drop sentences about what is absent ("No people are present."): Qwen2.5-VL-7B keeps
    writing them despite the prompt, and a text-to-image model tends to draw what a
    negation names."""
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", caption).strip())
    return " ".join(s for s in sentences if not ABSENCE.search(s))


def load_jobs(real_images: Path) -> list[dict]:
    return sorted((json.loads(line) for line in real_images.open()), key=lambda r: r["example_id"])


def parse_qc(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        qc = json.loads(m[0]) if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(qc, dict) or any(not isinstance(qc.get(k), bool) for k in QC_FIELDS):
        return None
    return {**{k: qc[k] for k in QC_FIELDS}, "num_people": int(qc.get("num_people") or 0)}


def generate(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    jobs = load_jobs(args.real_images)[args.shard_index::args.num_shards]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rec_path = args.output_dir / f"shard_{args.shard_index:03d}.jsonl"
    done = {json.loads(l)["example_id"] for l in rec_path.open()} if rec_path.exists() else set()
    todo = [j for j in jobs if j["example_id"] not in done]
    print(f"Shard {args.shard_index}/{args.num_shards}: {len(jobs)} images, {len(todo)} to caption", flush=True)
    if not todo:
        return

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    # Prepared images are ~1 MP; let the processor see them at full size.
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=256 * 28 * 28, max_pixels=1152 * 864)

    @torch.no_grad()
    def ask(image, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    with rec_path.open("a") as f:
        for i, job in enumerate(todo, start=1):
            t0 = time.time()
            image = Image.open(resolve_image(job["image"], args.real_images)).convert("RGB")
            qc_raw = ask(image, QC_PROMPT, 96)
            caption_raw = re.sub(r"\s+", " ", ask(image, CAPTION_PROMPT, 320))
            caption = clean_caption(caption_raw)
            f.write(json.dumps({
                "example_id": job["example_id"], "bucket": job["bucket"], "reserve": job["reserve"],
                "qc": parse_qc(qc_raw), "qc_raw": qc_raw,
                "caption": caption, "caption_raw": caption_raw, "caption_words": len(caption.split()), "model": args.model,
            }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)} {job['example_id']} {len(caption.split())} words {time.time() - t0:.1f}s", flush=True)


def merge(args: argparse.Namespace) -> None:
    expected = {j["example_id"] for j in load_jobs(args.real_images)}
    rows = {}
    for rec in sorted(args.output_dir.glob("shard_*.jsonl")):
        for line in rec.open():
            row = json.loads(line)
            rows[row["example_id"]] = row
    missing = sorted(expected - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} images not captioned yet, e.g. {missing[:5]}; rerun the failed shards")
    with args.captions.open("w") as f:
        for eid in sorted(rows):
            f.write(json.dumps(rows[eid], ensure_ascii=False) + "\n")
    qc = [r["qc"] for r in rows.values()]
    words = sorted(r["caption_words"] for r in rows.values())
    print(json.dumps({
        "captions": len(rows), "qc_unparsed": sum(q is None for q in qc),
        "qc_true": {k: sum(bool(q and q[k]) for q in qc) for k in QC_FIELDS},
        "drop_candidates": sum(bool(q and any(q[k] for k in DROP_FIELDS)) for q in qc),
        "caption_words": {"min": words[0], "median": words[len(words) // 2], "max": words[-1]},
        "by_bucket_face": dict(collections.Counter(r["bucket"] for r in rows.values() if r["qc"] and r["qc"]["face_prominent"])),
    }, indent=1))
    print(f"Wrote {len(rows)} records to {args.captions}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real-images", type=Path, default=MANIFESTS / "real_images.jsonl")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/commoncatalog_subset/captions")
    p.add_argument("--captions", type=Path, default=MANIFESTS / "captions.jsonl")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--merge", action="store_true", help="Combine per-shard records into --captions.")
    args = p.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit(f"--shard-index must be in [0, {args.num_shards - 1}]")
    merge(args) if args.merge else generate(args)


if __name__ == "__main__":
    main()
