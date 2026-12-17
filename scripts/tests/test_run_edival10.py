"""CPU checks of scripts/run_edival10.py: its data files cover the 250 benchmark chains, chain selection and resuming, and
the argument rules (python -m pytest scripts/tests/test_run_edival10.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_edival10 as r  # noqa: E402

IDS = [row["id"] for row in r.read_jsonl(ROOT / "edival10" / "edival10.jsonl")]


def test_benchmark_has_250_chains_of_10_turns():
    assert len(IDS) == 250 and len(set(IDS)) == 250
    assert all(len(p) == 10 for p in r.chain_prompts("flux2").values())


def test_fibo_prompts_cover_every_chain_and_carry_its_instructions():
    flux2, fibo = r.chain_prompts("flux2"), r.chain_prompts("fibo")
    assert list(fibo) == IDS
    for chain_id in IDS:
        assert len(fibo[chain_id]) == 10
        for instruction, prompt in zip(flux2[chain_id], fibo[chain_id]):
            p = json.loads(prompt)
            assert p["edit_instruction"] == instruction and "structured_caption" in p


def test_paper_seeds_cover_every_chain_per_model():
    seeds = json.loads((ROOT / "edival10" / "paper_seeds.json").read_text())
    assert set(seeds) == {"flux2", "fibo"}
    for model, by_id in seeds.items():
        assert set(by_id) == set(IDS), model
        assert all(isinstance(v, int) and v >= 0 for v in by_id.values())
    assert len(set(seeds["fibo"].values())) == 250  # one row of the 252-chain set each


def test_select_chains_and_shards():
    assert r.select(IDS, ["010", "003"], None) == ["003", "010"]  # benchmark order
    shards = [r.select(IDS, None, f"{i}/3") for i in range(3)]
    assert sorted(sum(shards, [])) == sorted(IDS) and not set(shards[0]) & set(shards[1])
    with pytest.raises(SystemExit, match="unknown chain ids"):
        r.select(IDS, ["999"], None)
    with pytest.raises(SystemExit, match="0 <= i < n"):
        r.select(IDS, None, "3/3")


def test_a_chain_is_done_only_with_all_ten_turns(tmp_path):
    d = tmp_path / "003"
    d.mkdir()
    for k in range(1, 10):
        (d / f"turn_{k:02d}.png").write_bytes(b"x")
    assert not r.chain_done(tmp_path, "003")
    (d / "turn_10.png").write_bytes(b"x")
    assert r.chain_done(tmp_path, "003")


def test_finished_run_needs_no_gpu_or_model(tmp_path):
    for chain_id in ("003", "004"):
        (tmp_path / chain_id).mkdir()
        for k in range(1, 11):
            (tmp_path / chain_id / f"turn_{k:02d}.png").write_bytes(b"x")
    assert r.main(["--model", "flux2", "--pred-dir", str(tmp_path), "--chains", "003", "004"]) == 0


def test_argument_rules(tmp_path):
    with pytest.raises(SystemExit, match="FLUX.2 ablation"):
        r.main(["--model", "fibo", "--student-refs", "anchor", "--pred-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="no --vae-roundtrip variant"):
        r.main(["--model", "flux2", "--student-refs", "anchor", "--vae-roundtrip", "--pred-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="source photos missing"):
        r.main(["--model", "flux2", "--pred-dir", str(tmp_path), "--images", str(tmp_path / "none"), "--chains", "003"])
    (tmp_path / "img").mkdir()
    (tmp_path / "img" / "003.png").write_bytes(b"x")
    with pytest.raises(SystemExit, match="no checkpoint"):
        r.main(["--model", "flux2", "--pred-dir", str(tmp_path / "p"), "--images", str(tmp_path / "img"),
                "--chains", "003", "--checkpoint", str(tmp_path / "missing.pt")])
