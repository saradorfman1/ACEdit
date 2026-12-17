"""Lightweight, GPU-free diagnostics for `editing_dmd.checkpointing`
(EDITING_DMD_DESIGN.md section 12, stage 9's checkpoint slice).

Like `scripts/tests/test_lora_setup.py`, uses a tiny but REAL
`Flux2Transformer2DModel` (random init, no checkpoint download) so
`attach_lora`/PEFT's state-dict extraction is exercised for real. Only
`pipe.transformer` is touched by `save_checkpoint`/`load_checkpoint`, so a
plain `SimpleNamespace(transformer=...)` stands in for a full pipe here --
no VAE/text-encoder/scheduler stub is needed for this module.

Run with: python scripts/tests/test_checkpointing.py
"""

from __future__ import annotations

import contextlib
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.checkpointing as checkpointing  # noqa: E402
from editing_dmd.checkpointing import (  # noqa: E402
    capture_rng_state,
    load_checkpoint,
    read_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from editing_dmd.lora_setup import LoraSettings, attach_lora  # noqa: E402


def _build_tiny_transformer() -> Flux2Transformer2DModel:
    return Flux2Transformer2DModel(
        patch_size=1, in_channels=8, num_layers=1, num_single_layers=2,
        attention_head_dim=8, num_attention_heads=2, joint_attention_dim=16,
        timestep_guidance_channels=8, guidance_embeds=False,
    )


def _build_lora_pipe(rank: int = 2) -> SimpleNamespace:
    t = _build_tiny_transformer()
    attach_lora(t, LoraSettings(rank=rank, alpha=rank))
    return SimpleNamespace(transformer=t)


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- tests -------------------------------------------------------------


def test_checkpoint_contains_only_expected_keys_and_no_base_weights():
    """Checkpoint has exactly the 5 expected top-level keys, and both LoRA
    state dicts contain only "lora"-named entries -- never a base weight.
    """
    generator_pipe = _build_lora_pipe()
    fake_score_pipe = _build_lora_pipe()
    generator_optimizer = torch.optim.AdamW(
        [p for p in generator_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
    )
    fake_score_optimizer = torch.optim.AdamW(
        [p for p in fake_score_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
    )
    # give the optimizers real step state to save (not just empty init state)
    for p in generator_pipe.transformer.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    generator_optimizer.step()
    for p in fake_score_pipe.transformer.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    fake_score_optimizer.step()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        save_checkpoint(path, 7, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)
        raw = torch.load(path, weights_only=False)

    assert set(raw.keys()) == {
        "step", "generator_lora_state_dict", "fake_score_lora_state_dict",
        "generator_optimizer_state_dict", "fake_score_optimizer_state_dict",
    }
    assert raw["step"] == 7
    for key in raw["generator_lora_state_dict"]:
        assert "lora" in key.lower(), f"non-LoRA key found in saved generator state dict: {key!r}"
    for key in raw["fake_score_lora_state_dict"]:
        assert "lora" in key.lower(), f"non-LoRA key found in saved fake_score state dict: {key!r}"
    assert len(raw["generator_lora_state_dict"]) > 0
    assert len(raw["fake_score_lora_state_dict"]) > 0
    # sanity: the base transformer here has far more parameters than the
    # saved LoRA state dict has entries -- confirms base weights were never
    # swept in.
    assert len(raw["generator_lora_state_dict"]) < sum(1 for _ in generator_pipe.transformer.named_parameters())


def test_save_modify_load_restores_lora_weights():
    """save -> modify adapter weights in place -> load restores exactly the
    saved values.
    """
    generator_pipe = _build_lora_pipe()
    fake_score_pipe = _build_lora_pipe()
    generator_optimizer = torch.optim.AdamW(
        [p for p in generator_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
    )
    fake_score_optimizer = torch.optim.AdamW(
        [p for p in fake_score_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
    )

    saved_generator_lora = {
        n: p.detach().clone() for n, p in generator_pipe.transformer.named_parameters() if p.requires_grad
    }
    saved_fake_lora = {
        n: p.detach().clone() for n, p in fake_score_pipe.transformer.named_parameters() if p.requires_grad
    }

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        save_checkpoint(path, 3, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)

        # modify adapter weights in place (simulates further training)
        with torch.no_grad():
            for p in generator_pipe.transformer.parameters():
                if p.requires_grad:
                    p.add_(1.0)
            for p in fake_score_pipe.transformer.parameters():
                if p.requires_grad:
                    p.add_(1.0)
        for n, p in generator_pipe.transformer.named_parameters():
            if p.requires_grad:
                assert not torch.equal(p.detach(), saved_generator_lora[n]), "modification did not take effect"

        loaded = load_checkpoint(path, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)

    assert loaded.step == 3
    for n, p in generator_pipe.transformer.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.detach(), saved_generator_lora[n]), f"generator param {n!r} not restored"
    for n, p in fake_score_pipe.transformer.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.detach(), saved_fake_lora[n]), f"fake_score param {n!r} not restored"


def test_optimizer_state_and_step_restore_correctly():
    """Optimizer running-average state (`exp_avg`/`exp_avg_sq`) and the
    saved step both restore correctly.
    """
    generator_pipe = _build_lora_pipe()
    fake_score_pipe = _build_lora_pipe()
    generator_optimizer = torch.optim.AdamW(
        [p for p in generator_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
    )
    fake_score_optimizer = torch.optim.AdamW(
        [p for p in fake_score_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
    )

    # create real optimizer state via a couple of real steps with distinct gradients
    for _ in range(2):
        for p in generator_pipe.transformer.parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        generator_optimizer.step()
        for p in fake_score_pipe.transformer.parameters():
            if p.requires_grad:
                p.grad = torch.randn_like(p)
        fake_score_optimizer.step()

    saved_gen_exp_avg = {
        id(p): state["exp_avg"].clone() for p, state in generator_optimizer.state.items()
    }

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        save_checkpoint(path, 42, generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer)

        # fresh optimizers (no state at all) over the SAME parameter objects
        fresh_generator_optimizer = torch.optim.AdamW(
            [p for p in generator_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
        )
        fresh_fake_score_optimizer = torch.optim.AdamW(
            [p for p in fake_score_pipe.transformer.parameters() if p.requires_grad], lr=1e-3
        )
        assert len(fresh_generator_optimizer.state) == 0

        loaded = load_checkpoint(
            path, generator_pipe, fake_score_pipe, fresh_generator_optimizer, fresh_fake_score_optimizer,
        )

    assert loaded.step == 42
    assert len(fresh_generator_optimizer.state) == len(generator_optimizer.state)
    for p, state in fresh_generator_optimizer.state.items():
        assert torch.equal(state["exp_avg"], saved_gen_exp_avg[id(p)])


def _adamw(pipe) -> torch.optim.AdamW:
    return torch.optim.AdamW([p for p in pipe.transformer.parameters() if p.requires_grad], lr=1e-3)


def _expect_value_error(fn, *fragments: str) -> None:
    try:
        fn()
    except ValueError as exc:
        for fragment in fragments:
            assert fragment in str(exc), (fragment, str(exc))
        return
    raise AssertionError("expected ValueError")


def test_load_rejects_lora_keys_that_do_not_match_the_adapter():
    """PEFT's own load is `strict=False`: renamed keys (another adapter name
    or prefix) or a missing key would load nothing / part and leave the
    zero-init LoRA in place silently. `load_checkpoint` refuses both, and a
    rejected load leaves the target's LoRA untouched."""
    generator_pipe, fake_score_pipe = _build_lora_pipe(), _build_lora_pipe()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        save_checkpoint(path, 3, generator_pipe, fake_score_pipe, _adamw(generator_pipe), _adamw(fake_score_pipe))
        good = read_checkpoint(path)

        renamed = dict(good)
        renamed["generator_lora_state_dict"] = {
            f"transformer.{k}": v for k, v in good["generator_lora_state_dict"].items()
        }
        dropped = dict(good)
        first_key = next(iter(good["fake_score_lora_state_dict"]))
        dropped["fake_score_lora_state_dict"] = {
            k: v for k, v in good["fake_score_lora_state_dict"].items() if k != first_key
        }

        for bad, fragments in ((renamed, ("generator", "unexpected")), (dropped, ("fake_score", "1 of its"))):
            bad_path = Path(tmp) / "bad.pt"
            torch.save(bad, bad_path)
            target_gen, target_fake = _build_lora_pipe(), _build_lora_pipe()
            before = {n: p.clone() for n, p in target_gen.transformer.named_parameters() if "lora_" in n}
            _expect_value_error(
                lambda: load_checkpoint(bad_path, target_gen, target_fake, _adamw(target_gen), _adamw(target_fake)),
                *fragments,
            )
            if bad is renamed:
                for n, p in target_gen.transformer.named_parameters():
                    if "lora_" in n:
                        assert torch.equal(p, before[n]), n

        # the unmodified checkpoint still loads
        target_gen, target_fake = _build_lora_pipe(), _build_lora_pipe()
        loaded = load_checkpoint(path, target_gen, target_fake, _adamw(target_gen), _adamw(target_fake))
        assert loaded.step == 3 and loaded.run_state is None


def test_run_state_round_trips_and_is_optional():
    generator_pipe, fake_score_pipe = _build_lora_pipe(), _build_lora_pipe()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.pt"
        save_checkpoint(
            path, 5, generator_pipe, fake_score_pipe, _adamw(generator_pipe), _adamw(fake_score_pipe),
            run_state={"settings": {"data_seed": 3}},
        )
        loaded = load_checkpoint(
            path, generator_pipe, fake_score_pipe, _adamw(generator_pipe), _adamw(fake_score_pipe),
        )
    assert loaded.run_state == {"settings": {"data_seed": 3}}


def test_rng_state_capture_and_restore_continue_every_stream():
    """After `restore_rng_state`, Python's `random`, torch's CPU generator and
    the rollout generator all produce what they produced right after the
    capture -- including after a save/load round trip."""
    with _global_rng_preserved():
        _check_rng_round_trip()


@contextlib.contextmanager
def _global_rng_preserved():
    python_state, torch_state = random.getstate(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python_state)
        torch.set_rng_state(torch_state)


def _check_rng_round_trip():
    random.seed(1)
    torch.manual_seed(2)
    rollout = torch.Generator(device="cpu").manual_seed(3)
    random.random(), torch.rand(2), torch.rand(2, generator=rollout)  # advance off the seeds

    def draw():
        return random.random(), torch.rand(3), torch.rand(3, generator=rollout)

    state = capture_rng_state(rollout)
    with tempfile.TemporaryDirectory() as tmp:
        torch.save({"rng": state}, Path(tmp) / "s.pt")
        state = torch.load(Path(tmp) / "s.pt", weights_only=False)["rng"]
    expected = draw()
    random.seed(99)
    torch.manual_seed(99)
    rollout.manual_seed(99)
    restore_rng_state(state, rollout)
    got = draw()
    assert got[0] == expected[0]
    assert torch.equal(got[1], expected[1]) and torch.equal(got[2], expected[2])


def test_save_is_atomic():
    """A save that dies mid-write (quota, preemption) leaves the previous file
    at that path intact and no temporary file behind."""
    generator_pipe, fake_score_pipe = _build_lora_pipe(), _build_lora_pipe()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "final.pt"
        save_checkpoint(path, 1, generator_pipe, fake_score_pipe, _adamw(generator_pipe), _adamw(fake_score_pipe))
        original_save = checkpointing.torch.save

        def failing_save(obj, f):
            Path(f).write_bytes(b"truncated")
            raise OSError(122, "Disk quota exceeded")

        checkpointing.torch.save = failing_save
        try:
            save_checkpoint(path, 2, generator_pipe, fake_score_pipe, _adamw(generator_pipe), _adamw(fake_score_pipe))
            raise AssertionError("expected OSError")
        except OSError:
            pass
        finally:
            checkpointing.torch.save = original_save
        assert read_checkpoint(path)["step"] == 1
        assert [p.name for p in Path(tmp).iterdir()] == ["final.pt"]


def main() -> None:
    tests = [
        test_checkpoint_contains_only_expected_keys_and_no_base_weights,
        test_save_modify_load_restores_lora_weights,
        test_optimizer_state_and_step_restore_correctly,
        test_load_rejects_lora_keys_that_do_not_match_the_adapter,
        test_run_state_round_trips_and_is_optional,
        test_rng_state_capture_and_restore_continue_every_stream,
        test_save_is_atomic,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
