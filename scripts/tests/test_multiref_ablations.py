"""GPU-free checks for the conditioning ablations re-run on STAC (editing_dmd.multiref): `--student-refs anchor`
(generator side, training rollout + inference) and `--score-history prev` (teacher + auxiliary editor),
on the CPU stub pipeline of test_self_forcing_rollout.py.

  * defaults (student_refs="prev", score_history="i0") are byte-identical to calls that never pass them, for the
    rollout, the DMD loss and the fake-score loss;
  * anchor: references [I_0, I_0] at edit 1, then [I_0, I_(e-1)] (I_(e-1) = the previous edit's completed state),
    with the exact labelled prompt; the generator never sees h_e;
  * references_to_tokens gives each reference its own RoPE time coordinate on its own grid;
  * score_history="prev": edit 1 is the default call, later edits give BOTH scores [I_0, I_(e-1)] + the labelled
    prompt; the inference rollout uses the same references and prompts as the training rollout.

Run with: python scripts/tests/test_multiref_ablations.py
"""

from __future__ import annotations

import contextlib
import inspect
import io
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import editing_dmd.dmd_loss as dmd_loss  # noqa: E402
import editing_dmd.fake_score_loss as fake_score_loss  # noqa: E402
import editing_dmd.multiref as mr  # noqa: E402
import editing_dmd.self_forcing_rollout as sfr  # noqa: E402
from editing_dmd.klein_editor import EditState  # noqa: E402
from test_self_forcing_rollout import NUM_STEPS, _build_stub_pipe, _run, _tiny_image  # noqa: E402

INSTR = ["Add a red hat.", "Make the sky pink", "Remove the dog."]


def _rollout(pipe=None, **kw):
    torch.manual_seed(0)
    pipe = pipe or _build_stub_pipe()
    return sfr.run_self_forcing_rollout(pipe, _tiny_image(), INSTR, num_inference_steps=NUM_STEPS, exit_step_idx=1,
                                        generator=torch.Generator().manual_seed(0), **kw)


def _same_entries(a, b):
    for ea, eb in zip(a.entries, b.entries, strict=True):
        assert torch.equal(ea.I_e_t, eb.I_e_t)
        assert (ea.I_e is None) == (eb.I_e is None)
        if ea.I_e is not None:
            assert torch.equal(ea.I_e.latents, eb.I_e.latents)
        assert ea.history == eb.history


def _spy_refs():
    """Record (references, prompt) of every multi-reference setup the rollout builds."""
    calls, orig = [], sfr.prepare_edit_inputs_refs

    def spy(pipe, prompt, references, **kw):
        calls.append((list(references), prompt))
        return orig(pipe, prompt, references, **kw)

    sfr.prepare_edit_inputs_refs = spy
    return calls, lambda: setattr(sfr, "prepare_edit_inputs_refs", orig)


def test_defaults_are_byte_identical():
    _same_entries(_rollout(), _rollout(student_refs="prev"))
    pipes = [_build_stub_pipe() for _ in range(3)]

    def dmd(**kw):
        torch.manual_seed(0)
        return dmd_loss.compute_dmd_loss(*pipes, _tiny_image(), INSTR, num_inference_steps=NUM_STEPS,
                                         exit_step_idx=1, generator=torch.Generator().manual_seed(0), **kw)

    a, b = dmd(), dmd(score_history="i0", student_refs="prev")
    assert torch.equal(a.loss, b.loss)
    for ea, eb in zip(a.edit_losses, b.edit_losses, strict=True):
        assert torch.equal(ea.grad, eb.grad)

    def fake(**kw):
        torch.manual_seed(0)
        return fake_score_loss.compute_fake_score_loss(pipes[0], pipes[1], _tiny_image(), INSTR,
                                                       num_inference_steps=NUM_STEPS, exit_step_idx=1,
                                                       generator=torch.Generator().manual_seed(0), **kw)

    assert torch.equal(fake().loss, fake(score_history="i0", student_refs="prev").loss)


def test_anchor_references_and_prompts():
    calls, restore = _spy_refs()
    try:
        result = _rollout(student_refs="anchor")
    finally:
        restore()
    assert len(calls) == len(INSTR)
    (r1, p1), (r2, p2), (r3, p3) = calls
    assert len(r1) == 2 and r1[0] is r1[1]  # I_0 twice at edit 1
    I0 = r1[0]
    assert r2[0] is I0 and r2[1] is result.entries[0].I_e
    assert r3[0] is I0 and r3[1] is result.entries[1].I_e
    assert p1 == "Image 1 is the original picture. Image 2 is the current picture. Edit image 2: Add a red hat."
    assert p2 == "Image 1 is the original picture. Image 2 is the current picture. Edit image 2: Make the sky pink"
    assert p3 == "Image 1 is the original picture. Image 2 is the current picture. Edit image 2: Remove the dog."
    # the generator text never carries h_e, the scores' history is unchanged
    assert [e.history for e in result.entries] == [INSTR[:1], INSTR[:2], INSTR[:3]]


def test_reference_ids_one_time_coordinate_per_image():
    pipe = _build_stub_pipe()
    big = EditState(latents=torch.zeros(1, 16, 8), spatial_shape=(8, 4, 4))
    small = EditState(latents=torch.ones(1, 4, 8), spatial_shape=(8, 2, 2))
    tokens, ids = mr.references_to_tokens(pipe, [big, small, big])
    assert tokens.shape == (1, 36, 8)
    t = ids[0, :, 0].tolist()
    assert t[:16] == [10] * 16 and t[16:20] == [20] * 4 and t[20:] == [30] * 16
    assert max(ids[0, 16:20, 1].tolist()) == 1 and max(ids[0, :16, 1].tolist()) == 3  # each image on its own grid


def test_score_history_prev_gives_both_scores_the_two_references():
    pipes = [_build_stub_pipe() for _ in range(3)]
    calls, orig = [], dmd_loss.run_score_step

    def spy(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kw):
        calls.append((id(pipe), kw.get("references"), kw.get("prompt"), list(h_e)))
        return orig(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kw)

    dmd_loss.run_score_step = spy
    try:
        result = dmd_loss.compute_dmd_loss(*pipes, _tiny_image(), INSTR, num_inference_steps=NUM_STEPS,
                                           exit_step_idx=1, generator=torch.Generator().manual_seed(0),
                                           score_history="prev")
    finally:
        dmd_loss.run_score_step = orig
    assert len(calls) == 2 * len(INSTR)
    fake1, real1 = calls[0], calls[1]
    assert fake1[1] is None and real1[1] is None and fake1[2] is None  # edit 1: the default call
    for e in (2, 3):
        fake, real = calls[2 * (e - 1)], calls[2 * (e - 1) + 1]
        assert fake[0] == id(pipes[1]) and real[0] == id(pipes[2])
        assert fake[1] is real[1] and len(fake[1]) == 2
        assert fake[1][1] is result.rollout.entries[e - 2].I_e
        expected = ("Image 1 is the original picture. Image 2 shows the result of the edits so far. "
                    "Starting from image 1, apply these edits: " + ". ".join(i.strip().rstrip(".") for i in INSTR[:e]) + ".")
        assert fake[2] == real[2] == expected


def test_fake_score_loss_uses_the_same_references():
    pipes = [_build_stub_pipe() for _ in range(2)]
    calls, orig = [], fake_score_loss.run_score_step

    def spy(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kw):
        calls.append((kw.get("references"), kw.get("prompt")))
        return orig(pipe, x_tau, tau, spatial_shape, I_0, h_e, **kw)

    fake_score_loss.run_score_step = spy
    try:
        result = fake_score_loss.compute_fake_score_loss(*pipes, _tiny_image(), INSTR, num_inference_steps=NUM_STEPS,
                                                         exit_step_idx=1, score_history="prev")
    finally:
        fake_score_loss.run_score_step = orig
    assert calls[0] == (None, None)
    assert calls[1][0][1] is result.rollout.entries[0].I_e and calls[2][0][1] is result.rollout.entries[1].I_e
    assert calls[2][1].startswith("Image 1 is the original picture. Image 2 shows the result of the edits so far.")


def test_score_step_with_references_matches_default_on_I0():
    """run_score_step(references=[I_0 state], prompt=joined h_e) == the default single-I_0 call."""
    from editing_dmd.score_wrapper import _prepare_score_inputs, cumulative_instruction_prompt
    pipe = _build_stub_pipe()
    x = torch.randn(1, 16, 8)
    a = _prepare_score_inputs(pipe, _tiny_image(), ["a", "b"], x, (8, 4, 4))
    I0 = mr.encode_image_state(pipe, _tiny_image())
    b = _prepare_score_inputs(pipe, _tiny_image(), ["a", "b"], x, (8, 4, 4), references=[I0],
                              prompt=cumulative_instruction_prompt(["a", "b"]))
    assert torch.equal(a.ref_tokens, b.ref_tokens) and torch.equal(a.ref_ids, b.ref_ids)
    assert a.cumulative_prompt == b.cumulative_prompt


def test_inference_rollout_matches_training_conditioning():
    """run_multi_edit_rollout_refs builds the same references (by position) and prompts as the training rollout."""
    for mode in ("anchor",):
        seen, orig = [], mr.prepare_edit_inputs_refs

        def spy(pipe, prompt, references, **kw):
            seen.append((len(references), [tuple(r.spatial_shape) for r in references], prompt))
            return orig(pipe, prompt, references, **kw)

        mr.prepare_edit_inputs_refs = spy
        orig_dec = mr._decode_state_to_pil
        mr._decode_state_to_pil = lambda pipe, state: None
        try:
            mr.run_multi_edit_rollout_refs(_build_stub_pipe(), _tiny_image(), INSTR, student_refs=mode,
                                           num_inference_steps=NUM_STEPS, generator=torch.Generator().manual_seed(0))
        finally:
            mr.prepare_edit_inputs_refs = orig
            mr._decode_state_to_pil = orig_dec
        calls, restore = _spy_refs()
        try:
            _rollout(student_refs=mode)
        finally:
            restore()
        assert [(len(r), [tuple(s.spatial_shape) for s in r], p) for r, p in calls] == seen, mode


def test_rejects_bad_combinations():
    for kw in ({"student_refs": "anchor", "vae_roundtrip": True}, {"student_refs": "allpast"}):
        try:
            _rollout(**kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")
    try:
        mr.score_I0_state("prev", True, _build_stub_pipe(), _tiny_image())
    except ValueError:
        pass
    else:
        raise AssertionError("score_history prev + vae_roundtrip accepted")


def test_inference_hands_over_each_completed_state():
    """Inference: edit e references [the one I_0 state, edit (e-1)'s own output state], never a copy or a re-encode."""
    seen, orig = [], mr.prepare_edit_inputs_refs

    def spy(pipe, prompt, references, **kw):
        seen.append(list(references))
        return orig(pipe, prompt, references, **kw)

    mr.prepare_edit_inputs_refs = spy
    orig_dec = mr._decode_state_to_pil
    mr._decode_state_to_pil = lambda pipe, state: None
    try:
        results = mr.run_multi_edit_rollout_refs(_build_stub_pipe(), _tiny_image(), INSTR, student_refs="anchor",
                                                 num_inference_steps=NUM_STEPS, generator=torch.Generator().manual_seed(0))
    finally:
        mr.prepare_edit_inputs_refs = orig
        mr._decode_state_to_pil = orig_dec
    I0 = seen[0][0]
    assert seen[0][1] is I0 and all(refs[0] is I0 for refs in seen)
    for i in range(1, len(INSTR)):
        assert seen[i][1] is results[i - 1].state


def test_anchor_rollout_runs_with_the_eval_call_shape():
    """`scripts/run_edival10.py --student-refs anchor` calls the rollout like this."""
    rollout_for = mr.rollout_fn_for

    orig_dec = mr._decode_state_to_pil
    mr._decode_state_to_pil = lambda pipe, state: "decoded"
    try:
        results = rollout_for("anchor")(_build_stub_pipe(), _tiny_image(), INSTR, num_inference_steps=4,
                                           generator=torch.Generator().manual_seed(0), decode_all=True)
    finally:
        mr._decode_state_to_pil = orig_dec
    assert [r.image for r in results] == ["decoded"] * len(INSTR)


def test_cli_wires_the_arms_and_validation_uses_the_trained_conditioning():
    import train_editing_dmd as trainer
    from editing_dmd.klein_editor import run_multi_edit_rollout

    base = ["--manifest", "m", "--output-dir", "o", "--num-iterations", "505"]
    assert trainer.validation_rollout_fn(trainer.parse_args(base)) is run_multi_edit_rollout
    anchor = trainer.validation_rollout_fn(trainer.parse_args(base + ["--student-refs", "anchor"]))
    assert anchor is not run_multi_edit_rollout and anchor.__qualname__.startswith("rollout_fn_for")
    for bad in (["--student-refs", "allpast"], ["--student-max-refs", "4"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                trainer.parse_args(base + bad)
        except SystemExit:
            continue
        raise AssertionError(f"parser accepted {bad}")
    for extra, rule in ((["--student-refs", "anchor", "--vae-roundtrip"], "hand off latents"),
                        (["--score-history", "prev", "--vae-roundtrip"], "hand off latents"),
                        (["--score-history", "prev", "--score-prompt-mode", "aggregated"], "cumulative"),
                        (["--score-history", "prev", "--score-prompt-mode", "naive_concat"], "cumulative"),
                        (["--model-family", "fibo", "--score-prompt-mode", "aggregated", "--vae-roundtrip"],
                         "--vae-roundtrip is implemented"),
                        (["--model-family", "fibo", "--score-prompt-mode", "aggregated", "--student-refs", "anchor"],
                         "multi-reference conditioning ablations are implemented")):
        try:
            trainer.validate_args(trainer.parse_args(base + extra))
        except ValueError as exc:
            assert rule in str(exc), (extra, exc)
            continue
        raise AssertionError(f"validate_args accepted {extra}")


def test_probe_arms_are_training_step_arguments():
    import probe_multiref_speed
    from editing_dmd.training_step import run_training_step

    params = inspect.signature(run_training_step).parameters
    for arm, kwargs in probe_multiref_speed.ARMS.items():
        assert set(kwargs) <= set(params), arm


def test_losses_and_training_step_forward_the_flags_to_the_rollout():
    """dataset loop -> training step -> both losses -> rollout: every hop passes vae_roundtrip and student_refs."""
    from unittest.mock import patch

    from editing_dmd.training_step import run_training_step

    pipes = [_build_stub_pipe() for _ in range(3)]
    seen = []
    orig = sfr.run_self_forcing_rollout

    def spy(*args, **kw):
        seen.append((kw.get("vae_roundtrip"), kw.get("student_refs")))
        return orig(*args, **{**kw, "vae_roundtrip": False})  # the stub pipe has no VAE to decode with

    with patch.object(dmd_loss, "run_self_forcing_rollout", spy), patch.object(fake_score_loss, "run_self_forcing_rollout", spy):
        dmd_loss.compute_dmd_loss(*pipes, _tiny_image(), INSTR, num_inference_steps=NUM_STEPS, exit_step_idx=1,
                                  generator=torch.Generator().manual_seed(0), vae_roundtrip=True)
        fake_score_loss.compute_fake_score_loss(pipes[0], pipes[1], _tiny_image(), INSTR, num_inference_steps=NUM_STEPS,
                                                exit_step_idx=1, student_refs="anchor")
    assert seen == [(True, "prev"), (False, "anchor")]

    import editing_dmd.training_step as ts
    calls = []
    for name in ("compute_dmd_loss", "compute_fake_score_loss"):
        def record(*args, _name=name, **kw):
            calls.append((_name, kw["vae_roundtrip"], kw["score_history"], kw["student_refs"]))
            raise RuntimeError("stop")
        with patch.object(ts, name, record):
            try:
                opts = [torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.0) for _ in range(2)]
                run_training_step(*pipes, *opts, _tiny_image(), INSTR, update_generator=name == "compute_dmd_loss",
                                  vae_roundtrip=True, score_history="prev", student_refs="anchor")
            except RuntimeError as exc:
                assert str(exc) == "stop", exc
    assert ("compute_dmd_loss", True, "prev", "anchor") in calls
    assert ("compute_fake_score_loss", True, "prev", "anchor") in calls


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    results = [_run(t.__name__, t) for t in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
