import json, random
from pathlib import Path
from PIL import Image

D = Path("manifests/docci")
W = Path(".cache/docci_instr")
T = W / "thumbs"
T.mkdir(exist_ok=True)
real = {r["example_id"]: r for r in map(json.loads, (D / "real_images.jsonl").open())}
synth = {r["example_id"]: r for r in map(json.loads, (D / "synth_images.jsonl").open())}
for eid in real:
    for kind, src in (("real", real[eid]["image"]), ("synth", synth[eid]["image"])):
        out = T / f"{eid}_{kind}.jpg"
        if not out.exists():
            im = Image.open(src if Path(src).is_absolute() else D / src).convert("RGB")  # manifest-relative
            im.thumbnail((640, 640), Image.LANCZOS)
            im.save(out, quality=85)

final = [json.loads(l) for l in (D / "real_1000.jsonl").open()]
rng = random.Random(0)
pilot = []
for b in ["animals", "food", "indoor", "nature", "urban"]:
    pilot += rng.sample([r for r in final if r["bucket"] == b], 6)
with (W / "pilot_input.jsonl").open("w") as f:
    for r in pilot:
        eid = r["example_id"]
        f.write(json.dumps({"example_id": eid, "bucket": r["bucket"], "caption": r["caption"],
                            "real_thumb": str(T / f"{eid}_real.jpg"), "synth_thumb": str(T / f"{eid}_synth.jpg")},
                           ensure_ascii=False) + "\n")
print(len(pilot), len(list(T.iterdir())))
