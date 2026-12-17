"""Photos + twins mixed: the union of the
two single-source manifests of a dataset (train_{real,synth}.jsonl, paired row by row: same example_id, instructions and
bucket), every scene once as the real photo and once as its FLUX.2-klein-9B twin:
  docci  922 scenes -> 1844 rows   manifests/train/docci_mix_10edit.jsonl
  cc     914 scenes (CommonCatalog) -> 1828 rows   manifests/train/cc_mix_10edit.jsonl
The trainer draws a fresh shuffle of all rows each pass (dataset_training_loop._ShuffledCyclingSampler), so each draw is
a photo or a twin with probability 1/2. Rows are interleaved photo/twin per scene; order is irrelevant to the draw.

    python scripts/build_mix_manifests.py [docci|cc] [OUT]   (default docci, OUT = manifests/train/<name>_mix_10edit.jsonl)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from data_paths import manifest_relative, resolve_image  # noqa: E402
# the single-source manifests (build_docci_manifests.py), as trained on by the photos / twins rows
SRC = {"docci": (ROOT / "manifests/docci", 922), "cc": (ROOT / "manifests/commoncatalog", 914)}


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    name = argv[0] if argv else "docci"
    src, n = SRC[name]
    out = Path(argv[1]) if len(argv) > 1 else ROOT / f"manifests/train/{name}_mix_10edit.jsonl"
    real = [json.loads(l) for l in (src / "train_real.jsonl").read_text().splitlines()]
    synth = [json.loads(l) for l in (src / "train_synth.jsonl").read_text().splitlines()]
    assert len(real) == len(synth) == n
    for a, b in zip(real, synth):
        assert a["example_id"] == b["example_id"] and a["instructions"] == b["instructions"] and a["bucket"] == b["bucket"]
        assert a["image"] != b["image"]
    for rows_, manifest in ((real, src / "train_real.jsonl"), (synth, src / "train_synth.jsonl")):
        for r in rows_:  # re-based: paths are relative to the manifest holding them
            r["image"] = manifest_relative(resolve_image(r["image"], manifest), out)
    rows = [r for pair in zip(real, synth) for r in pair]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rows ({len(real)} photos + {len(synth)} twins) -> {out}")


if __name__ == "__main__":
    main()
