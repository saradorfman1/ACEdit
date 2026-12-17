"""Build the Hugging Face copy of EdiVal-10: one parquet test split with the source photos embedded.

    python edival10/hf/build_hf.py --images edival10/images --out <dir>   # needs `datasets`
    # then: hf upload <namespace>/EdiVal-10 <dir> . --repo-type dataset

<dir> gets data/test-00000-of-00001.parquet and README.md (the dataset card, copied from this directory).
"""
import argparse
import io
import json
import shutil
import sys
from pathlib import Path

import datasets
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_images import pixel_sha  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, default=HERE.parent / "images")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(HERE.parent / "edival10.jsonl")]
    want = dict(reversed(line.split()) for line in open(HERE.parent / "sources.sha256"))  # {"003.png": sha}
    assert len(want) == len(rows), f"sources.sha256 has {len(want)} photos, edival10.jsonl {len(rows)} chains"
    for r in rows:
        name = f"{r['id']}.png"
        data = (args.images / name).read_bytes()
        if pixel_sha(Image.open(io.BytesIO(data))) != want.get(name):
            raise SystemExit(f"{args.images / name} does not match sources.sha256 (rebuild with build_images.py)")
        r["image"] = {"bytes": data, "path": name}  # embedded
    feats = datasets.Features({
        "id": datasets.Value("string"),
        "image": datasets.Image(),
        "gedit_index": datasets.Value("int32"),
        "instructions": datasets.Sequence(datasets.Value("string")),
        "edit_types": datasets.Sequence(datasets.Value("string")),
        "targets": datasets.Sequence(datasets.Value("string")),
        "format_instructions": datasets.Sequence(datasets.Value("string")),
        "anchors": [{"name": datasets.Value("string"), "box_cxcywh": datasets.Sequence(datasets.Value("float64"))}],
        "edited_boxes": [{"turn": datasets.Value("int32"), "object": datasets.Value("string"),
                          "boxes_cxcywh": datasets.Sequence(datasets.Sequence(datasets.Value("float64")))}],
    })
    for r in rows:
        if set(r) != set(feats):
            raise SystemExit(f"chain {r['id']}: fields {sorted(set(r) ^ set(feats))} differ from the card's schema")
    ds = datasets.Dataset.from_list(rows, features=feats)
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    ds.to_parquet(str(args.out / "data" / "test-00000-of-00001.parquet"))
    shutil.copy(HERE / "README.md", args.out / "README.md")
    print(f"{len(ds)} chains -> {args.out}")


if __name__ == "__main__":
    main()
