"""The training-data table's manifests (docs/training_data.md) rebuild from the committed inputs (byte-identical in place;
elsewhere the same rows, with image paths re-based to the new manifest's directory):
build_docci_manifests.py for DOCCI and CommonCatalog (full sets and 96-scene subsets) and build_mix_manifests.py for the
photo + twin mixes. Also the builder's slot-structure check and subset sampling, and that every training manifest the
runs read is well-formed and pairs each photo with its twin. Needs only files in the tree.

    python -m pytest scripts/tests/test_training_data_manifests.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import build_docci_manifests as bdm  # noqa: E402
import build_mix_manifests as bmm  # noqa: E402
from data_paths import resolve_image  # noqa: E402

SETS = {"docci": ROOT / "manifests/docci", "cc": ROOT / "manifests/commoncatalog"}
TRAIN = ("train_real", "train_synth", "train_real_96", "train_synth_96")


def resolved_rows(manifest: Path) -> list[dict]:
    """The manifest's rows with each image path resolved against the manifest's directory."""
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for r in rows:
        r["image"] = str(resolve_image(r["image"], manifest).resolve())
    return rows


@pytest.mark.parametrize("name", list(SETS))
def test_train_manifests_rebuild_elsewhere(name, tmp_path):
    d = SETS[name]
    subprocess.run([sys.executable, str(ROOT / "scripts/build_docci_manifests.py"), "--final", str(d / "real_1000.jsonl"),
                    "--synth-images", str(d / "synth_images.jsonl"), "--instructions", str(d / "instructions.jsonl"),
                    "--output-dir", str(tmp_path)], check=True, capture_output=True)
    for f in TRAIN:
        assert resolved_rows(tmp_path / f"{f}.jsonl") == resolved_rows(d / f"{f}.jsonl"), (name, f)


@pytest.mark.parametrize("name", list(SETS))
def test_mix_rebuilds(name, tmp_path):
    committed = ROOT / f"manifests/train/{name}_mix_10edit.jsonl"
    out = tmp_path / "mix.jsonl"
    bmm.main([name, str(out)])
    assert resolved_rows(out) == resolved_rows(committed)
    in_place = ROOT / f"manifests/train/.{name}_mix_rebuild_test.jsonl"  # same directory: the committed bytes
    try:
        bmm.main([name, str(in_place)])
        assert in_place.read_bytes() == committed.read_bytes()
    finally:
        in_place.unlink(missing_ok=True)


@pytest.mark.parametrize("name", list(SETS))
def test_photos_and_twins_pair_up(name):
    d = SETS[name]
    for suffix in ("", "_96"):
        real = [json.loads(l) for l in (d / f"train_real{suffix}.jsonl").open()]
        synth = [json.loads(l) for l in (d / f"train_synth{suffix}.jsonl").open()]
        assert len(real) == len(synth) == ({"docci": 922, "cc": 914}[name] if not suffix else 96)
        for a, b in zip(real, synth):
            assert a["example_id"] == b["example_id"] and a["instructions"] == b["instructions"]
            assert a["image"] != b["image"] and not bdm.structure_errors(a["instructions"])
    full = {json.loads(l)["example_id"] for l in (d / "train_real.jsonl").open()}
    assert {json.loads(l)["example_id"] for l in (d / "train_real_96.jsonl").open()} <= full


def test_structure_errors():
    ok = ["Add a red ball.", "Change the cup to blue.", "Replace the cat with a dog.", "Remove the lamp.",
          "Make the tree significantly taller.", "Change the sofa to green.", "Add a hat on the chair.",
          "Remove the rug.", "Replace the clock with a mirror.", "Make the window significantly wider."]
    assert bdm.structure_errors(ok) == []
    assert bdm.structure_errors(ok[:9]) == ["9 instructions"]
    assert bdm.structure_errors([ok[0], ok[0], *ok[2:]])  # slots 1-5 must be the five verbs once each
    assert bdm.structure_errors(ok[:9] + ["Make the window wider."])  # every Make says "significantly"
    assert bdm.structure_errors(ok[:5] + [ok[6], ok[5], *ok[7:]])  # slots 6-10 are fixed


def test_subset_is_bucket_proportional_and_seeded():
    rows = [{"example_id": f"x{i:03d}", "bucket": "a" if i < 60 else "b"} for i in range(100)]
    s = bdm.subset(rows, 10, 0)
    assert len(s) == 10 and sum(r["bucket"] == "a" for r in s) == 6
    assert s == bdm.subset(rows, 10, 0) and s == sorted(s, key=lambda r: r["example_id"])
