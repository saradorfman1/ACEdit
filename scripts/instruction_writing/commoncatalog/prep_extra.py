"""Thumbnails and 3 strided writer inputs for the extra reserve (reserve_round 2) that passed visual QC."""
import json
from pathlib import Path
from PIL import Image

M = Path("manifests/commoncatalog")
W = Path(".cache/cc_instr")
T = W / "thumbs"
out_dir = W / "extra"
out_dir.mkdir(exist_ok=True)
sel = {r["example_id"]: r for r in map(json.loads, (M / "selection.jsonl").open())}
drops = {r["example_id"] for r in map(json.loads, (M / "drops.jsonl").open())}
real = {r["example_id"]: r for r in map(json.loads, (M / "real_images.jsonl").open())}
synth = {r["example_id"]: r for r in map(json.loads, (M / "synth_images.jsonl").open())}
caps = {r["example_id"]: r["caption"] for r in map(json.loads, (M / "captions.jsonl").open())}
ids = sorted(e for e, s in sel.items() if s.get("reserve_round") == 2 and e not in drops)
for eid in ids:
    for kind, src in (("real", real[eid]["image"]), ("synth", synth[eid]["image"])):
        out = T / f"{eid}_{kind}.jpg"
        if not out.exists():
            im = Image.open(src if Path(src).is_absolute() else M / src).convert("RGB")  # manifest-relative
            im.thumbnail((640, 640), Image.LANCZOS)
            im.save(out, quality=85)
for k in range(3):
    with (out_dir / f"in_{k:02d}.jsonl").open("w") as f:
        for eid in ids[k::3]:
            f.write(json.dumps({"example_id": eid, "bucket": sel[eid]["bucket"], "caption": caps[eid],
                                "real_thumb": str(T / f"{eid}_real.jpg"), "synth_thumb": str(T / f"{eid}_synth.jpg")},
                               ensure_ascii=False) + "\n")
print(len(ids), "extra images in 3 parts")
