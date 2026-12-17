"""CPU tests for the Bria Fibo 2.0 port's model-free parts (docs/fibo2_port.md): the Qwen-VL
patch-embedding fast path, the VGL chain checks, Fibo's score prompt, the CLI rule, and the
committed Fibo manifests (prompt structure).

Run with: python -m pytest scripts/tests/test_fibo_port.py
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "fibo")]
import train_editing_dmd as trainer  # noqa: E402
from editing_dmd import qwen_vision_fastpath  # noqa: E402
from editing_dmd.dataset import load_manifest  # noqa: E402
from editing_dmd.fibo_editor import score_prompt_from_history  # noqa: E402
from vgl_checks import dropped_objects, is_identity  # noqa: E402

MANIFESTS = {
    "train": ROOT / "manifests/train/fibo2_real_train_v1_10edit_qwen35_9b.jsonl",
    "val": ROOT / "manifests/val/fibo2_val_20edit_qwen35_9b.jsonl",
}


def _rows(path: Path) -> list[dict]:
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_patch_embedding_fast_path_equals_the_conv3d():
    torch.manual_seed(0)
    module = SimpleNamespace(proj=torch.nn.Conv3d(3, 16, kernel_size=(2, 4, 4), stride=(2, 4, 4)))
    patches = torch.randn(7, 3 * 2 * 4 * 4)  # Qwen-VL feeds already-cut patches, flattened
    expected = module.proj(patches.view(-1, 3, 2, 4, 4)).view(7, 16)
    assert torch.allclose(qwen_vision_fastpath._forward(module, patches), expected, atol=1e-5)
    first = qwen_vision_fastpath.apply()
    assert qwen_vision_fastpath.apply() == first, "apply() must be idempotent and skip absent modules"


def test_vgl_checks_flag_swapped_objects_but_not_removals_or_rewrites():
    hat = {"description": "A red woollen hat on the man's head", "location": "top"}
    man = {"description": "A man in a black coat", "location": "center"}
    cat = {"description": "A small grey cat sitting on a chair", "location": "left"}
    prev = {"objects": [man, hat]}
    assert dropped_objects(prev, {"objects": [man, cat]}, "Add a cat on the chair.") == [hat]
    assert dropped_objects(prev, {"objects": [man]}, "Remove the hat.") == []
    recolored = dict(hat, description="A blue woollen hat on the man's head")
    assert dropped_objects(prev, {"objects": [man, recolored]}, "Make the hat blue.") == []
    assert is_identity("Keep the image exactly as it is. Do not change anything.")
    assert not is_identity("Make the hat blue.")


def test_score_prompt_uses_one_json_prompt_verbatim_and_refuses_json_histories():
    vgl = json.dumps({"structured_caption": {"objects": []}, "edit_instruction": "Add a hat."})
    assert score_prompt_from_history([vgl]) == vgl
    assert score_prompt_from_history(["Add a hat", "Make it red."]) == "Add a hat. Make it red."
    with pytest.raises(ValueError, match="aggregated"):
        score_prompt_from_history([vgl, vgl])


def test_fibo_requires_aggregated_score_prompts():
    base = ["--manifest", "m", "--output-dir", "o", "--num-iterations", "10", "--model-family", "fibo"]
    with pytest.raises(ValueError, match="aggregated"):
        trainer.validate_args(trainer.parse_args(base))
    trainer.validate_args(trainer.parse_args(base + ["--score-prompt-mode", "aggregated"]))


@pytest.mark.parametrize("name,num_edits", [("train", 10), ("val", 20)])  # EdiVal manifests not in this release
def test_committed_manifests_hold_the_chain_prompts(name, num_edits):
    rows = _rows(MANIFESTS[name])
    assert {row["upsampler"] for row in rows} == {"bria_vgl-prompts:Qwen/Qwen3.5-9B"}
    for row in rows:
        source, chain = row["source_instructions"], row["vgl_chain"]
        assert len(source) == num_edits and len(chain) == num_edits + 1
        for e in range(num_edits):
            generator = json.loads(row["instructions"][e])
            score = json.loads(row["aggregated_instructions"][e])
            assert generator == {"structured_caption": chain[e + 1], "edit_instruction": source[e]}
            assert score["structured_caption"] == chain[e + 1]
            assert score["edit_instruction"] == ". ".join(c.strip().rstrip(".") for c in source[: e + 1]) + "."
    assert len(load_manifest(MANIFESTS[name], num_edits=num_edits)) == len(rows), "the trainer reads it, .gz included"

