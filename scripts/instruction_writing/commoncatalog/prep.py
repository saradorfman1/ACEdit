"""Thumbnails (640px) of every real/synthetic pair and the 20 strided writer inputs for the CommonCatalog instructions."""
import json
from pathlib import Path
from PIL import Image

M = Path("manifests/commoncatalog")
W = Path(".cache/cc_instr")
T = W / "thumbs"
real = {r["example_id"]: r for r in map(json.loads, (M / "synth_jobs.jsonl").open())}  # final 1000 + clean reserve
synth = {r["example_id"]: r for r in map(json.loads, (M / "synth_images.jsonl").open())}
caps = {r["example_id"]: r["caption"] for r in map(json.loads, (M / "captions.jsonl").open())}
for eid in real:
    for kind, src in (("real", real[eid]["image"]), ("synth", synth[eid]["image"])):
        out = T / f"{eid}_{kind}.jpg"
        if not out.exists():
            im = Image.open(src if Path(src).is_absolute() else M / src).convert("RGB")  # manifest-relative
            im.thumbnail((640, 640), Image.LANCZOS)
            im.save(out, quality=85)
ids = sorted(real)
for k in range(20):
    with (W / "full" / f"in_{k:02d}.jsonl").open("w") as f:
        for eid in ids[k::20]:
            f.write(json.dumps({"example_id": eid, "bucket": real[eid]["bucket"], "caption": caps[eid],
                                "real_thumb": str(T / f"{eid}_real.jpg"), "synth_thumb": str(T / f"{eid}_synth.jpg")},
                               ensure_ascii=False) + "\n")
print(len(ids), "images,", len(list(T.iterdir())), "thumbs")
