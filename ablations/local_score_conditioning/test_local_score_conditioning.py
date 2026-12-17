"""Lightweight, GPU-free diagnostics for the local-score-conditioning
ablation (`ablations/local_score_conditioning/losses.py`).

Same philosophy as `scripts/tests/test_dmd_loss.py`/`scripts/tests/test_fake_score_loss.py`:
control-flow / conditioning-bookkeeping tests against the tiny CPU stub
pipeline reused verbatim from `scripts/tests/test_self_forcing_rollout.py`, not
numerical-fidelity tests against real weights.

Run with: python ablations/local_score_conditioning/test_local_score_conditioning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
import editing_dmd.dmd_loss as dmd_loss  # noqa: E402
import editing_dmd.fake_score_loss as fake_score_loss  # noqa: E402

sys.path.insert(0, str(_REPO_ROOT / "scripts" / "tests"))
from test_self_forcing_rollout import NUM_STEPS, _build_stub_pipe, _tiny_image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import losses as local_losses  # noqa: E402
from losses import compute_dmd_loss_local, compute_fake_score_loss_local, run_score_step_local  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _install_local_score_call_spy():
    """Wrap `losses.run_score_step_local` to record each call's positional/
    keyword conditioning: (pipe id, x_tau, tau, spatial_shape, instruction,
    reference_image, reference_state).
    """
    original = local_losses.run_score_step_local
    calls: list[tuple] = []

    def spy(pipe, x_tau, tau, spatial_shape, instruction, *, reference_image=None, reference_state=None, generator=None):
        calls.append((id(pipe), x_tau, tau, spatial_shape, instruction, reference_image, reference_state))
        return original(
            pipe, x_tau, tau, spatial_shape, instruction,
            reference_image=reference_image, reference_state=reference_state, generator=generator,
        )

    local_losses.run_score_step_local = spy
    dmd_loss_module_ref = local_losses  # same module both loss functions call through

    def restore() -> None:
        dmd_loss_module_ref.run_score_step_local = original

    return calls, restore


# --- tests -------------------------------------------------------------


def test_edit_one_uses_original_image():
    """(1) edit 1's local reference is the original image, not any EditState."""
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()

    calls, restore = _install_local_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        compute_dmd_loss_local(
            gen_pipe, fake_pipe, real_pipe, image, ["a", "b"],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        restore()

    fake_call_edit1, real_call_edit1 = calls[0], calls[1]
    assert fake_call_edit1[5] is image and fake_call_edit1[6] is None
    assert real_call_edit1[5] is image and real_call_edit1[6] is None


def test_later_edits_use_immediately_previous_edit_state():
    """(2) edit e>1's local reference is edit (e-1)'s detached, completed
    `entry.I_e` -- not `I_0`, not `I_e_t`.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()

    calls, restore = _install_local_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        result = compute_dmd_loss_local(
            gen_pipe, fake_pipe, real_pipe, image, ["a", "b", "c"],
            num_inference_steps=NUM_STEPS, exit_step_idx=2, generator=gen,
        )
    finally:
        restore()

    entry1, entry2, entry3 = result.rollout.entries
    # edit 2 (calls index 2, 3) must reference entry1.I_e
    fake_call_edit2, real_call_edit2 = calls[2], calls[3]
    assert fake_call_edit2[5] is None and fake_call_edit2[6] is entry1.I_e
    assert real_call_edit2[5] is None and real_call_edit2[6] is entry1.I_e
    assert entry1.I_e.latents.requires_grad is False
    # edit 3 must reference entry2.I_e, never entry1.I_e or I_0
    fake_call_edit3, real_call_edit3 = calls[4], calls[5]
    assert fake_call_edit3[6] is entry2.I_e
    assert fake_call_edit3[6] is not entry1.I_e
    assert fake_call_edit3[5] is None


def test_only_current_instruction_is_encoded():
    """(3) each edit's score call is conditioned on `entry.instruction`
    alone, never the cumulative history.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()
    instructions = ["add a hat", "add sunglasses", "make it blue"]

    calls, restore = _install_local_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        result = compute_dmd_loss_local(
            gen_pipe, fake_pipe, real_pipe, image, instructions,
            num_inference_steps=NUM_STEPS, exit_step_idx=0, generator=gen,
        )
    finally:
        restore()

    from editing_dmd.score_wrapper import cumulative_instruction_prompt

    for i, entry in enumerate(result.rollout.entries):
        fake_call, real_call = calls[2 * i], calls[2 * i + 1]
        assert fake_call[4] == entry.instruction == instructions[i]
        assert real_call[4] == entry.instruction == instructions[i]
        if i > 0:
            assert fake_call[4] != cumulative_instruction_prompt(entry.history)


def test_real_and_fake_receive_identical_local_conditioning():
    """(4) for every edit, real and fake score calls receive literally the
    same x_tau, tau, reference, and instruction.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()

    calls, restore = _install_local_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        result = compute_dmd_loss_local(
            gen_pipe, fake_pipe, real_pipe, image, ["a", "b", "c"],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        restore()

    assert len(calls) == 2 * len(result.edit_losses)
    for i in range(len(result.edit_losses)):
        fake_call, real_call = calls[2 * i], calls[2 * i + 1]
        assert fake_call[0] == id(fake_pipe) and real_call[0] == id(real_pipe)
        assert fake_call[1] is real_call[1], "x_tau must be the identical tensor"
        assert torch.equal(fake_call[2], real_call[2])
        assert fake_call[3] == real_call[3]
        assert fake_call[4] == real_call[4]
        assert fake_call[5] is real_call[5]
        assert fake_call[6] is real_call[6]


def test_fake_score_training_uses_local_conditioning():
    """(5) `compute_fake_score_loss_local` conditions on the same local
    (reference, instruction) contract as the DMD loss.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    image = _tiny_image()

    calls, restore = _install_local_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        result = compute_fake_score_loss_local(
            gen_pipe, fake_pipe, image, ["a", "b"],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        restore()

    assert len(calls) == len(result.edit_losses) == 2
    entry1, entry2 = result.rollout.entries
    assert calls[0][4] == "a" and calls[0][5] is image and calls[0][6] is None
    assert calls[1][4] == "b" and calls[1][5] is None and calls[1][6] is entry1.I_e
    for edit_loss in result.edit_losses:
        assert edit_loss.I_e_t.requires_grad is False, "I_e_t must be detached before use"
        assert edit_loss.v_pred.requires_grad is True


def test_original_code_paths_untouched():
    """(6) the ablation never patches or reroutes `editing_dmd.dmd_loss`/
    `editing_dmd.fake_score_loss`'s own `run_score_step` -- the original
    method's conditioning (I_0, cumulative h_e) is unaffected.
    """
    assert dmd_loss.run_score_step is not local_losses.run_score_step_local
    assert fake_score_loss.compute_fake_score_loss is not compute_fake_score_loss_local

    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()

    original_calls: list[tuple] = []
    original_run_score_step = dmd_loss.run_score_step

    def spy(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kwargs):
        original_calls.append((I_0, list(h_e)))
        return original_run_score_step(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kwargs)

    dmd_loss.run_score_step = spy
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        dmd_loss.compute_dmd_loss(
            gen_pipe, fake_pipe, real_pipe, image, ["a", "b"],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        dmd_loss.run_score_step = original_run_score_step

    assert len(original_calls) == 4  # 2 edits x (fake, real)
    for I_0, h_e in original_calls:
        assert I_0 is image
    assert original_calls[0][1] == ["a"]
    assert original_calls[2][1] == ["a", "b"]  # cumulative history, unlike the ablation


def test_train_local_runs_through_base_main():
    """`train_local.main` swaps `base.run_training` for `run_training_local`
    and then runs `base.main`, so the swapped function must accept every
    argument `base.main` passes -- `start_iteration` included -- or every run
    crashes after the three models load. Runs a fresh run and a resume
    through the real `base.main`, under `test_train_editing_dmd`'s mocks."""
    import json
    import tempfile

    import test_train_editing_dmd as t
    import train_local

    calls = []
    original_loop = train_local.run_dataset_training_loop_local
    original_run_training = t.m.run_training

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return []

    train_local.run_dataset_training_loop_local = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = t._write_manifest(tmp_path, 4)
            fresh = t._run_main_with_mocks(
                [
                    "--manifest", str(manifest_path), "--output-dir", str(tmp_path / "fresh"), "--num-edits", "2",
                    "--num-iterations", "3",
                ],
                main_fn=train_local.main,
            )
            assert fresh["raised"] is None, fresh["raised"]
            assert json.loads((tmp_path / "fresh" / "config.json").read_text())["trainer"] == "train_local"

            checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
            argv = t._resume_argv(manifest_path, tmp_path / "resumed", checkpoint_path)
            t._write_resume_checkpoint(
                checkpoint_path, step=6, lora_fill=0.25, run_state=t._run_state_for(argv, trainer="train_local"),
            )
            resumed = t._run_main_with_mocks(argv, main_fn=train_local.main)
            assert resumed["raised"] is None, resumed["raised"]
    finally:
        train_local.run_dataset_training_loop_local = original_loop
        t.m.run_training = original_run_training

    assert [c["start_iteration"] for c in calls] == [0, 7]
    assert [c["num_iterations"] for c in calls] == [3, 5]
    assert all(callable(c["checkpoint_run_state"]) for c in calls)


def main() -> None:
    tests = [
        test_edit_one_uses_original_image,
        test_later_edits_use_immediately_previous_edit_state,
        test_only_current_instruction_is_encoded,
        test_real_and_fake_receive_identical_local_conditioning,
        test_fake_score_training_uses_local_conditioning,
        test_original_code_paths_untouched,
        test_train_local_runs_through_base_main,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
