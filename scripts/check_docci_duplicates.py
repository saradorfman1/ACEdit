"""Near-duplicate checks for the prepared DOCCI images (see `prepare_docci_images.py`).

Two checks, both over `manifests/docci/real_images.jsonl`:

1. GEdit-Bench overlap: every DOCCI image against every GEdit-Bench input
   image. GEdit-Bench (stepfun-ai/GEdit-Bench) is stored as ~4 GB of Arrow
   shards; they are downloaded once and only the unique original input
   images are extracted, cached under `.cache/gedit/`. Reading the shards
   needs `pyarrow`, which the project env does not include -- install it
   into a side directory and pass it on PYTHONPATH for this one script.
2. Within the selection: DOCCI deliberately contains sets of near-identical
   "contrasting" photos, which the caption-similarity filter in
   `select_docci.py` cannot fully see. Pairs are reported so one of each can
   be swapped for a reserve.

Signals: a 64-bit DCT perceptual hash (exact/resized copies; Hamming
distance) and CLIP ViT-L/14 image-embedding cosine (crops, re-encodes, same
scene from a slightly different angle). Thresholds are deliberately loose --
flagged pairs are meant for a look, not automatic removal.

Writes `manifests/docci/duplicate_report.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent.parent
GEDIT_SHARD_URL = "https://huggingface.co/datasets/stepfun-ai/GEdit-Bench/resolve/main/data-{i:05d}-of-00009.arrow"


def fetch_gedit_inputs(cache_dir: Path) -> list[Path]:
    """Extract GEdit-Bench's original input images (`input_image_raw`), deduplicated
    by content, into `cache_dir`. Downloads the nine Arrow shards (~4 GB) into
    `cache_dir/arrow/` on first use. (The datasets-server rows API was tried
    first and fails with HTTP 500 on some rows.) Needs `pyarrow`.
    """
    import pyarrow as pa

    cache_dir.mkdir(parents=True, exist_ok=True)
    done = cache_dir / "complete.json"
    if done.exists():
        return [cache_dir / name for name in json.loads(done.read_text())]
    arrow_dir = cache_dir / "arrow"
    arrow_dir.mkdir(exist_ok=True)
    names, seen = [], set()
    for i in range(9):
        shard = arrow_dir / Path(GEDIT_SHARD_URL.format(i=i)).name
        if not shard.exists():
            print(f"  downloading {shard.name}", file=sys.stderr)
            urllib.request.urlretrieve(GEDIT_SHARD_URL.format(i=i), shard.with_suffix(".part"))
            shard.with_suffix(".part").rename(shard)
        with shard.open("rb") as f:
            table = pa.ipc.open_stream(f).read_all()
        for key, image in zip(table.column("key").to_pylist(), table.column("input_image_raw").to_pylist()):
            digest = hashlib.sha256(image["bytes"]).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            name = f"gedit_{key}_{digest[:8]}.img"
            (cache_dir / name).write_bytes(image["bytes"])
            names.append(name)
        print(f"  {shard.name}: {table.num_rows} rows, {len(names)} unique inputs so far", file=sys.stderr)
    done.write_text(json.dumps(names))
    return [cache_dir / n for n in names]


def phash(im: Image.Image) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    low = dctn(g, norm="ortho")[:8, :8].flatten()
    return low > np.median(low[1:])


@torch.no_grad()
def clip_embed(images: list[Image.Image], device: str, batch_size: int = 64) -> np.ndarray:
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", use_safetensors=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    out = []
    for i in range(0, len(images), batch_size):
        inputs = processor(images=images[i:i + batch_size], return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats
        out.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
    return np.concatenate(out)


def load(paths: list[Path]) -> list[Image.Image]:
    images = []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((448, 448))
            images.append(im)
    return images


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real-images", type=Path, default=ROOT / "manifests" / "docci" / "real_images.jsonl")
    p.add_argument("--gedit-cache", type=Path, default=ROOT / ".cache" / "gedit")
    p.add_argument("--output", type=Path, default=ROOT / "manifests" / "docci" / "duplicate_report.json")
    p.add_argument("--phash-max-distance", type=int, default=10)
    p.add_argument("--clip-gedit-threshold", type=float, default=0.92)
    p.add_argument("--clip-internal-threshold", type=float, default=0.95)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fetch-only", action="store_true", help="Only download/cache the GEdit-Bench inputs.")
    args = p.parse_args()

    gedit_paths = fetch_gedit_inputs(args.gedit_cache)
    if args.fetch_only:
        print(f"{len(gedit_paths)} GEdit-Bench inputs cached in {args.gedit_cache}", file=sys.stderr)
        return
    docci = [json.loads(line) for line in args.real_images.open()]
    print(f"{len(docci)} DOCCI images, {len(gedit_paths)} unique GEdit-Bench inputs", file=sys.stderr)

    d_imgs = load([resolve_image(r["image"], args.real_images) for r in docci])
    g_imgs = load(gedit_paths)
    d_hash = np.stack([phash(im) for im in d_imgs])
    g_hash = np.stack([phash(im) for im in g_imgs])
    d_emb = clip_embed(d_imgs, args.device)
    g_emb = clip_embed(g_imgs, args.device)

    ham_dg = (d_hash[:, None, :] != g_hash[None, :, :]).sum(-1)
    cos_dg = d_emb @ g_emb.T
    gedit_hits = []
    for i, j in zip(*np.nonzero((ham_dg <= args.phash_max_distance) | (cos_dg >= args.clip_gedit_threshold))):
        gedit_hits.append({"example_id": docci[i]["example_id"], "gedit_image": gedit_paths[j].name,
                           "phash_distance": int(ham_dg[i, j]), "clip_cosine": round(float(cos_dg[i, j]), 4)})

    ham_dd = (d_hash[:, None, :] != d_hash[None, :, :]).sum(-1)
    cos_dd = d_emb @ d_emb.T
    internal = []
    for i, j in zip(*np.nonzero(np.triu((ham_dd <= args.phash_max_distance) | (cos_dd >= args.clip_internal_threshold), k=1))):
        internal.append({"a": docci[i]["example_id"], "b": docci[j]["example_id"],
                         "a_reserve": docci[i]["reserve"], "b_reserve": docci[j]["reserve"],
                         "phash_distance": int(ham_dd[i, j]), "clip_cosine": round(float(cos_dd[i, j]), 4)})
    internal.sort(key=lambda x: -x["clip_cosine"])

    report = {
        "docci_images": len(docci),
        "gedit_unique_inputs": len(gedit_paths),
        "max_clip_cosine_to_gedit": round(float(cos_dg.max()), 4),
        "min_phash_distance_to_gedit": int(ham_dg.min()),
        "gedit_hits": gedit_hits,
        "internal_pairs": internal,
        "thresholds": {"phash_max_distance": args.phash_max_distance, "clip_gedit": args.clip_gedit_threshold,
                       "clip_internal": args.clip_internal_threshold},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
