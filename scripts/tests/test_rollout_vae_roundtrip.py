"""GPU-free checks for `run_self_forcing_rollout(vae_roundtrip=...)` (the training-time VAE-passage ablation of
EDITING_DMD_DESIGN.md section 6), on the same CPU stub pipeline as test_self_forcing_rollout.py.

  * flag off (explicit False) is byte-identical to the default call, and edit e+1 is handed edit e's latent state;
  * flag on: edit e's I_e is decoded with klein_editor._decode_state_to_pil (the inference round-trip decode) and
    edit e+1 gets that image through the real-image reference path (reference_state None), as
    run_multi_edit_rollout(vae_roundtrip=True) does at inference; the final edit is never decoded.

Run with: python scripts/tests/test_rollout_vae_roundtrip.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import PIL.Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import editing_dmd.self_forcing_rollout as sfr  # noqa: E402
from test_self_forcing_rollout import IMAGE_SIZE, NUM_STEPS, _build_stub_pipe, _run, _tiny_image  # noqa: E402

INSTRUCTIONS = ["a", "b", "c"]


def _rollout(**kwargs):
    torch.manual_seed(0)
    pipe = _build_stub_pipe()
    return sfr.run_self_forcing_rollout(
        pipe, _tiny_image(), INSTRUCTIONS, num_inference_steps=NUM_STEPS, exit_step_idx=1,
        generator=torch.Generator().manual_seed(0), **kwargs,
    )


def _spy_edits():
    """Wrap run_self_forcing_edit to record each call's reference kwargs; returns (calls, restore)."""
    calls, orig = [], sfr.run_self_forcing_edit

    def spy(*args, **kwargs):
        calls.append({"reference_image": kwargs.get("reference_image"), "reference_state": kwargs.get("reference_state")})
        return orig(*args, **kwargs)

    sfr.run_self_forcing_edit = spy
    return calls, lambda: setattr(sfr, "run_self_forcing_edit", orig)


def test_flag_off_is_byte_identical_to_default():
    a, b = _rollout(), _rollout(vae_roundtrip=False)
    for ea, eb in zip(a.entries, b.entries):
        assert torch.equal(ea.I_e_t, eb.I_e_t)
        assert (ea.I_e is None) == (eb.I_e is None)
        if ea.I_e is not None:
            assert torch.equal(ea.I_e.latents, eb.I_e.latents)


def test_flag_off_hands_off_the_latent_state():
    calls, restore = _spy_edits()
    try:
        result = _rollout(vae_roundtrip=False)
    finally:
        restore()
    assert calls[0]["reference_image"] is not None and calls[0]["reference_state"] is None
    for e in (1, 2):
        assert calls[e]["reference_image"] is None
        assert calls[e]["reference_state"] is result.entries[e - 1].I_e


def test_flag_on_hands_off_the_decoded_image():
    decoded = []  # (state passed in, image returned)

    def fake_decode(pipe, state):
        img = PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(len(decoded) * 40, 10, 10))
        decoded.append((state, img))
        return img

    calls, restore = _spy_edits()
    orig_decode = sfr._decode_state_to_pil
    sfr._decode_state_to_pil = fake_decode
    try:
        result = _rollout(vae_roundtrip=True)
    finally:
        sfr._decode_state_to_pil = orig_decode
        restore()
    # one decode per non-final edit, of exactly that edit's I_e
    assert len(decoded) == len(INSTRUCTIONS) - 1
    for e in (1, 2):
        state, img = decoded[e - 1]
        assert state is result.entries[e - 1].I_e
        assert calls[e]["reference_state"] is None
        assert calls[e]["reference_image"] is img
    assert result.entries[-1].I_e is None


def test_flag_on_uses_the_inference_decoder():
    assert sfr._decode_state_to_pil is __import__("editing_dmd.klein_editor", fromlist=["x"])._decode_state_to_pil


def main() -> None:
    tests = [test_flag_off_is_byte_identical_to_default, test_flag_off_hands_off_the_latent_state,
             test_flag_on_hands_off_the_decoded_image, test_flag_on_uses_the_inference_decoder]
    results = [_run(t.__name__, t) for t in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
