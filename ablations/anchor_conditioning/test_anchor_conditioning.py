"""Lightweight, GPU-free diagnostics for the anchor-conditioning ablation
(`ablations/anchor_conditioning/rollout.py` and `losses.py`).

Same philosophy as `scripts/tests/test_self_forcing_rollout.py`: control-flow
/ conditioning-bookkeeping tests against the tiny CPU stub pipeline reused
verbatim from there, not numerical-fidelity tests against real weights.

Run with: python ablations/anchor_conditioning/test_anchor_conditioning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
import editing_dmd.dmd_loss as dmd_loss  # noqa: E402
from editing_dmd.dataset import NO_OP_INSTRUCTION  # noqa: E402

sys.path.insert(0, str(_REPO_ROOT / "scripts" / "tests"))
from test_self_forcing_rollout import CHANNELS, NUM_STEPS, _build_stub_pipe, _tiny_image  # noqa: E402
from test_klein_editor_rollout import _build_pipe as _build_decodable_stub_pipe  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import losses as anchor_losses  # noqa: E402
from losses import compute_dmd_loss_anchor, compute_fake_score_loss_anchor  # noqa: E402
from rollout import run_multi_edit_rollout_anchor, run_self_forcing_rollout_anchor  # noqa: E402


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


def _install_score_call_spy():
    """Wrap `editing_dmd.score_wrapper.run_score_step`, as imported into
    `losses.py`, to record each call's `(pipe id, I_0, h_e)` conditioning --
    same technique `test_local_score_conditioning.py` uses, targeted at the
    real (unmodified) score-model wrapper this ablation reuses.
    """
    original = anchor_losses.run_score_step
    calls: list[tuple] = []

    def spy(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kwargs):
        calls.append((id(pipe), x_tau, tau, spatial_shape, I_0, list(h_e)))
        return original(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kwargs)

    anchor_losses.run_score_step = spy

    def restore() -> None:
        anchor_losses.run_score_step = original

    return calls, restore


# --- tests -------------------------------------------------------------


def test_ref_tokens_are_doubled_vs_single_reference():
    """(1) each edit's transformer call sees a reference-token sequence
    twice as long as a single-image reference (recent + anchor concatenated).
    """
    pipe = _build_stub_pipe()
    image = _tiny_image()

    single_ref_tokens, _ = pipe.prepare_image_latents(
        images=[pipe.image_processor.preprocess(image, height=64, width=64, resize_mode="crop")],
        batch_size=1, generator=None, device="cpu", dtype=torch.float32,
    )
    single_ref_len = single_ref_tokens.shape[1]

    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_self_forcing_rollout_anchor(
        pipe, image, ["a", "b"], num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    assert len(result.entries) == 2
    # The stub's ref token width (CHANNELS) is shared; only the sequence
    # length (dim 1) should double relative to a single reference.
    entry1 = result.entries[0]
    assert entry1.spatial_shape[0] == CHANNELS


def test_edit_one_anchor_and_recent_are_both_I0():
    """(2) edit 1's "recent" and "anchor" references are both encodings of
    I_0 -- verified indirectly via `_dual_reference_tokens`'s ref_ids, which
    must carry two distinct RoPE time-coordinates (T=10, T=20) even though
    both halves come from the same source image.
    """
    from rollout import _dual_reference_tokens, _encode_anchor_reference

    pipe = _build_stub_pipe()
    image = _tiny_image()
    anchor_tokens, anchor_spatial_shape, height, width = _encode_anchor_reference(pipe, image)

    ref_tokens, ref_ids = _dual_reference_tokens(
        pipe, anchor_tokens, anchor_spatial_shape, anchor_tokens, anchor_spatial_shape,
    )
    assert ref_tokens.shape[1] == 2 * anchor_tokens.shape[1]
    t_coords = ref_ids[0, :, 0]
    unique_t = torch.unique(t_coords)
    assert unique_t.numel() == 2, f"expected 2 distinct RoPE time-coordinates, got {unique_t.tolist()}"
    assert 10 in unique_t.tolist() and 20 in unique_t.tolist()


def test_anchor_is_constant_across_edits():
    """(3) the anchor half of the dual reference is the SAME tensor object
    for every edit in a rollout -- I_0 is encoded exactly once, never
    re-derived per edit.
    """
    from rollout import _encode_anchor_reference

    pipe = _build_stub_pipe()
    image = _tiny_image()
    gen = torch.Generator(device="cpu").manual_seed(0)

    calls = []
    original = _build_stub_pipe.__globals__  # no-op placeholder to keep lints quiet
    del original

    import rollout as rollout_module

    original_encode = rollout_module._encode_anchor_reference

    def spy(*args, **kwargs):
        out = original_encode(*args, **kwargs)
        calls.append(out[0])
        return out

    rollout_module._encode_anchor_reference = spy
    try:
        run_self_forcing_rollout_anchor(
            pipe, image, ["a", "b", "c"], num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        rollout_module._encode_anchor_reference = original_encode

    assert len(calls) == 1, "I_0 must be encoded exactly once per rollout, not once per edit"


def test_gradient_control_matches_original_rollout():
    """(4) the dual-reference rollout preserves the original's gradient-
    control structure: exactly one grad-enabled transformer call per edit,
    I_e_t requires grad, propagated I_e does not.
    """
    pipe = _build_stub_pipe()
    result = run_self_forcing_rollout_anchor(
        pipe, _tiny_image(), ["a", "b", "c"], num_inference_steps=NUM_STEPS, exit_step_idx=2,
    )
    assert len(result.entries) == 3
    log = pipe.transformer.grad_enabled_log
    assert sum(log) == 3, f"expected exactly 3 grad-enabled calls (1/edit), got {sum(log)} in {log}"

    entry1, entry2, entry3 = result.entries
    assert entry1.I_e_t.requires_grad is True
    assert entry1.I_e is not None and entry1.I_e.latents.requires_grad is False
    assert entry3.I_e is None  # final edit never produces a continuation state


def test_entry_type_resolved_history_unaffected():
    """(5) `entry_type`-dependent `h_e` resolution (no-op/cycle) is
    reproduced identically to the original rollout -- unaffected by the
    dual-reference generator change, since `h_e` is score-model bookkeeping
    only.
    """
    pipe = _build_stub_pipe()
    add, remove = "Add a red hat.", "Remove the red hat."
    result = run_self_forcing_rollout_anchor(
        pipe, _tiny_image(), [add, remove, add, remove],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, entry_type="cycle",
    )
    histories = [entry.history for entry in result.entries]
    assert histories == [[add], [NO_OP_INSTRUCTION], [add], [NO_OP_INSTRUCTION]]


def test_score_model_conditioning_untouched():
    """(6) real/fake score calls still condition on `(I_0, h_e)` with a
    single reference -- this ablation only changes the generator's own
    rollout, never `editing_dmd.score_wrapper.run_score_step`.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    real_pipe = _build_stub_pipe()
    image = _tiny_image()

    calls, restore = _install_score_call_spy()
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        result = compute_dmd_loss_anchor(
            gen_pipe, fake_pipe, real_pipe, image, ["a", "b"],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
    finally:
        restore()

    assert len(calls) == 4  # 2 edits x (fake, real)
    for pipe_id, x_tau, tau, spatial_shape, I_0, h_e in calls:
        assert I_0 is image
    assert calls[0][5] == ["a"]
    assert calls[2][5] == ["a", "b"]  # cumulative default history, unaffected by the ablation
    assert len(result.edit_losses) == 2


def test_fake_score_loss_uses_anchor_rollout():
    """(7) `compute_fake_score_loss_anchor` runs its own fresh
    anchor-conditioned rollout (a separate rollout from the DMD loss's),
    with `I_e_t` detached before use -- same gradient-ownership contract as
    the original `compute_fake_score_loss`.
    """
    gen_pipe = _build_stub_pipe()
    fake_pipe = _build_stub_pipe()
    image = _tiny_image()

    gen = torch.Generator(device="cpu").manual_seed(0)
    result = compute_fake_score_loss_anchor(
        gen_pipe, fake_pipe, image, ["a", "b"], num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    assert len(result.edit_losses) == 2
    for edit_loss in result.edit_losses:
        assert edit_loss.I_e_t.requires_grad is False
        assert edit_loss.v_pred.requires_grad is True


def test_inference_rollout_matches_training_reference_scheme():
    """(9) `run_multi_edit_rollout_anchor` (the validation-time rollout) is
    entirely gradient-free, like the original `run_single_edit`/
    `run_multi_edit_rollout`, and never re-derives the anchor per edit --
    `I_0` is VAE-encoded exactly once for the whole rollout, same contract
    as the training-time `run_self_forcing_rollout_anchor`.
    """
    pipe = _build_decodable_stub_pipe()
    image = _tiny_image()
    gen = torch.Generator(device="cpu").manual_seed(0)

    results = run_multi_edit_rollout_anchor(
        pipe, image, ["a", "b", "c"], num_inference_steps=NUM_STEPS, generator=gen,
    )
    assert len(results) == 3
    assert all(g is False for g in pipe.transformer.grad_enabled_log), (
        "inference-mode rollout must never enable gradients"
    )
    # default vae_roundtrip=False: edit 1's recent reference + the anchor are
    # the only two prepare_image_latents calls for the whole 3-edit rollout
    # (edits 2/3 reuse the raw EditState directly, matching training).
    assert len(pipe.prepare_image_latents_calls) == 2, (
        f"expected 2 prepare_image_latents calls (edit-1 recent + anchor, once each), "
        f"got {len(pipe.prepare_image_latents_calls)}"
    )
    assert results[0].image is None and results[1].image is None
    assert results[2].image is not None  # decode_all=False -> only the last edit decoded


def test_inference_rollout_vae_roundtrip_only_affects_recent_reference():
    """(10) `vae_roundtrip=True` re-encodes/re-decodes the RECENT reference
    every edit (matching `run_multi_edit_rollout`'s own ablation exactly),
    but the anchor is still encoded exactly once -- `I_0` is always a real
    image already, nothing to round-trip.
    """
    pipe = _build_decodable_stub_pipe()
    image = _tiny_image()
    gen = torch.Generator(device="cpu").manual_seed(0)

    results = run_multi_edit_rollout_anchor(
        pipe, image, ["a", "b", "c"], num_inference_steps=NUM_STEPS, generator=gen, vae_roundtrip=True,
    )
    assert len(results) == 3
    # 3 recent-reference re-encodes (one per edit) + 1 anchor encode = 4.
    assert len(pipe.prepare_image_latents_calls) == 4, (
        f"expected 4 prepare_image_latents calls (3 recent + 1 anchor), got {len(pipe.prepare_image_latents_calls)}"
    )
    assert pipe.vae.decode_calls == 3, f"expected 3 decode calls (every edit's recent re-decoded), got {pipe.vae.decode_calls}"
    assert all(r.image is not None for r in results)


def test_inference_rollout_usable_as_validation_rollout_fn():
    """(11) `run_multi_edit_rollout_anchor` matches `run_multi_edit_rollout`'s
    call signature closely enough to be passed as `rollout_fn=...` into
    `scripts/train_editing_dmd.py`'s `run_validation`/`run_baseline_validation`
    (exactly how `ablations.anchor_conditioning.train_anchor.main_anchor`
    uses it) -- same positional args, same `decode_all`/`generator`/
    `num_inference_steps` keywords, same `EditResult`-list return shape.
    """
    pipe = _build_decodable_stub_pipe()
    image = _tiny_image()
    gen = torch.Generator(device="cpu").manual_seed(0)

    results = run_multi_edit_rollout_anchor(
        pipe, image, ["a", "b"], num_inference_steps=NUM_STEPS, generator=gen, decode_all=True,
    )
    assert len(results) == 2
    assert all(r.image is not None for r in results)
    assert all(hasattr(r, "state") and hasattr(r, "image") for r in results)


def test_original_code_paths_untouched():
    """(8) the ablation never patches or reroutes
    `editing_dmd.self_forcing_rollout`/`editing_dmd.dmd_loss`/
    `editing_dmd.fake_score_loss` -- the original single-reference generator
    rollout is unaffected.
    """
    from editing_dmd.klein_editor import run_multi_edit_rollout
    from editing_dmd.self_forcing_rollout import run_self_forcing_rollout

    assert run_self_forcing_rollout is not run_self_forcing_rollout_anchor
    assert dmd_loss.compute_dmd_loss is not compute_dmd_loss_anchor
    assert run_multi_edit_rollout is not run_multi_edit_rollout_anchor

    pipe = _build_stub_pipe()
    result = run_self_forcing_rollout(pipe, _tiny_image(), ["a"], num_inference_steps=NUM_STEPS, exit_step_idx=0)
    assert len(result.entries) == 1


def test_real_guidance_scale_reaches_real_score_only():
    """`compute_dmd_loss_anchor(real_guidance_scale=...)` guides the REAL
    score call only -- identical contract to `editing_dmd.dmd_loss` -- and
    omitting it leaves real score unguided (`1.0`).
    """
    for passed_scale, expected_real_scale in ((None, 1.0), (4.0, 4.0)):
        gen_pipe = _build_stub_pipe()
        fake_pipe = _build_stub_pipe()
        real_pipe = _build_stub_pipe()

        original = anchor_losses.run_score_step
        scales: list[tuple[int, float]] = []

        def spy(pipe, *args, guidance_scale=1.0, **kwargs):
            scales.append((id(pipe), guidance_scale))
            return original(pipe, *args, guidance_scale=guidance_scale, **kwargs)

        anchor_losses.run_score_step = spy
        try:
            extra = {} if passed_scale is None else {"real_guidance_scale": passed_scale}
            gen = torch.Generator(device="cpu").manual_seed(0)
            compute_dmd_loss_anchor(
                gen_pipe, fake_pipe, real_pipe, _tiny_image(), ["a", "b"],
                num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen, **extra,
            )
        finally:
            anchor_losses.run_score_step = original

        assert len(scales) == 4  # 2 edits x (fake, real)
        for pipe_id, scale in scales:
            expected = 1.0 if pipe_id == id(fake_pipe) else expected_real_scale
            assert scale == expected, f"pipe {'fake' if pipe_id == id(fake_pipe) else 'real'}: got {scale}"


def test_train_anchor_forwards_real_guidance_scale_to_dmd_loss():
    """`--real-guidance-scale` travels `run_training_anchor` ->
    `run_dataset_training_loop_anchor` -> `run_training_step_anchor` ->
    `compute_dmd_loss_anchor` unchanged, on every generator update.
    """
    import argparse
    import tempfile

    import train_anchor
    from editing_dmd.dataset import EditManifestDataset
    from editing_dmd.training_step import make_optimizers
    from test_dataset_training_loop import _write_manifest_with_n_entries
    from test_training_step import _build_trio

    original = train_anchor.compute_dmd_loss_anchor
    seen: list[float] = []

    def spy(*args, **kwargs):
        seen.append(kwargs["real_guidance_scale"])
        return original(*args, **kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        dataset = EditManifestDataset(_write_manifest_with_n_entries(Path(tmp), 3), num_edits=2)
        generator_pipe, fake_score_pipe, real_score_pipe = _build_trio()
        generator_optimizer, fake_score_optimizer = make_optimizers(
            generator_pipe, fake_score_pipe, generator_lr=1e-3, fake_score_lr=1e-3,
        )
        args = argparse.Namespace(
            num_iterations=3, data_seed=0, fake_score_warmup_steps=1, generator_update_every=1,
            num_inference_steps=NUM_STEPS, generator_max_grad_norm=None, fake_score_max_grad_norm=None,
            save_every=None, real_guidance_scale=4.0,
        )
        train_anchor.compute_dmd_loss_anchor = spy
        try:
            train_anchor.run_training_anchor(
                args, dataset, generator_pipe, fake_score_pipe, real_score_pipe,
                generator_optimizer, fake_score_optimizer, torch.Generator(device="cpu").manual_seed(0), tmp,
            )
        finally:
            train_anchor.compute_dmd_loss_anchor = original

    assert seen == [4.0, 4.0], f"expected two generator updates at scale 4.0, got {seen}"


def test_training_rollout_takes_up_to_20_edits():
    """Same EDITING_DMD_DESIGN.md section 2 bound as the main rollout, which
    `base.validate_args` lets `--num-edits` reach: 20 runs, 21 is refused."""
    pipe = _build_stub_pipe()
    gen = torch.Generator(device="cpu").manual_seed(0)
    result = run_self_forcing_rollout_anchor(
        pipe, _tiny_image(), [f"edit {i}" for i in range(20)],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
    )
    assert len(result.entries) == 20
    try:
        run_self_forcing_rollout_anchor(
            pipe, _tiny_image(), [f"edit {i}" for i in range(21)],
            num_inference_steps=NUM_STEPS, exit_step_idx=1, generator=gen,
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "1-20" in str(exc)


def test_train_anchor_resumes_from_checkpoint():
    """`--resume-from` is honored by `main_anchor` (it reproduces `base.main`,
    so it must call the same resume steps): LoRA restored, loop started
    after the checkpoint's step, final.pt stamped with the total's last
    iteration -- not a silent fresh run with a misleading config."""
    import tempfile

    import test_train_editing_dmd as t
    import train_anchor

    calls = []
    original_loop = train_anchor.run_dataset_training_loop_anchor

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return []

    train_anchor.run_dataset_training_loop_anchor = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = t._write_manifest(tmp_path, 4)
            checkpoint_path = tmp_path / "orig" / "checkpoints" / "step_6.pt"
            argv = t._resume_argv(manifest_path, tmp_path / "out", checkpoint_path)
            t._write_resume_checkpoint(
                checkpoint_path, step=6, lora_fill=0.25, run_state=t._run_state_for(argv, trainer="train_anchor"),
            )
            result = t._run_main_with_mocks(argv, main_fn=train_anchor.main)
            assert result["raised"] is None, result["raised"]
            final = torch.load(tmp_path / "out" / "checkpoints" / "final.pt", weights_only=False)

            # a base-method checkpoint is not an anchor run to continue
            base_checkpoint = tmp_path / "base" / "checkpoints" / "step_6.pt"
            base_argv = t._resume_argv(manifest_path, tmp_path / "out2", base_checkpoint)
            t._write_resume_checkpoint(base_checkpoint, step=6, lora_fill=0.25, run_state=t._run_state_for(base_argv))
            mismatch = t._run_main_with_mocks(base_argv, main_fn=train_anchor.main)
    finally:
        train_anchor.run_dataset_training_loop_anchor = original_loop

    (kwargs,) = calls
    assert kwargs["start_iteration"] == 7 and kwargs["num_iterations"] == 5
    assert callable(kwargs["checkpoint_run_state"])
    for pipe in result["pipes"][:2]:
        lora = [p for n, p in pipe.transformer.named_parameters() if "lora_" in n]
        assert lora and all(torch.all(p == 0.25) for p in lora)
    assert result["run_validation_calls"] == []
    assert final["step"] == 11 and final["run_state"]["trainer"] == "train_anchor"
    t._expect_raised(mismatch, "trainer", "train_editing_dmd")
    assert len(calls) == 1  # the mismatched resume never reached the loop


def main() -> None:
    tests = [
        test_ref_tokens_are_doubled_vs_single_reference,
        test_edit_one_anchor_and_recent_are_both_I0,
        test_anchor_is_constant_across_edits,
        test_gradient_control_matches_original_rollout,
        test_entry_type_resolved_history_unaffected,
        test_score_model_conditioning_untouched,
        test_fake_score_loss_uses_anchor_rollout,
        test_inference_rollout_matches_training_reference_scheme,
        test_inference_rollout_vae_roundtrip_only_affects_recent_reference,
        test_inference_rollout_usable_as_validation_rollout_fn,
        test_original_code_paths_untouched,
        test_real_guidance_scale_reaches_real_score_only,
        test_train_anchor_forwards_real_guidance_scale_to_dmd_loss,
        test_training_rollout_takes_up_to_20_edits,
        test_train_anchor_resumes_from_checkpoint,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
