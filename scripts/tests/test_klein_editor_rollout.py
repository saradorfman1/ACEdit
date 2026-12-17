"""Lightweight, GPU-free control-flow tests for
`editing_dmd.klein_editor.run_multi_edit_rollout`'s `vae_roundtrip`
parameter (added for `scripts/train_editing_dmd.py`'s `--baseline-validation`
feature, EDITING_DMD_DESIGN.md section 6's explicit ablation).

Extends `test_self_forcing_rollout.py`'s tiny CPU stub pipe with a VAE stub
that also supports `.decode()` -- `vae_roundtrip=True` forces
`decode_for_inspection=True` on every edit (not just the last), which that
file's plain `_FakeVAE` deliberately never exercises (its own docstring
says so). Everything under test (`run_multi_edit_rollout`, `run_single_edit`,
`_prepare_edit_inputs`, `reference_from_edit_state`, `_decode_state_to_pil`)
is the real, unmodified `editing_dmd.klein_editor` code; only the
transformer/VAE/text-encoder are tiny stubs, same pattern as
`test_self_forcing_rollout.py`. Control-flow/call-count assertions only --
not a numerical-fidelity test against real weights.

Run with: python scripts/tests/test_klein_editor_rollout.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.klein_editor import run_multi_edit_rollout  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_self_forcing_rollout import (  # noqa: E402
    CHANNELS,
    IMAGE_SIZE,
    VAE_SCALE_FACTOR,
    _FakeTransformer,
    _StubKleinPipeline,
    _tiny_image,
)


class _FakeVAEWithDecode:
    """Like `test_self_forcing_rollout._FakeVAE` but adds `.decode()`,
    `.bn`, and `.config` -- everything `_decode_state_to_pil` touches.
    Values are meaningless (fixed zero tensor); only shape/postprocess-
    ability matters for these control-flow tests. Counts calls so tests can
    assert exactly how many times a VAE decode actually happened.
    """

    dtype = torch.float32

    class _BN:
        running_mean = torch.zeros(CHANNELS)
        running_var = torch.ones(CHANNELS)

    class _Config:
        batch_norm_eps = 1e-6

    def __init__(self):
        self.bn = self._BN()
        self.config = self._Config()
        self.decode_calls = 0

    def decode(self, spatial, return_dict=False):
        self.decode_calls += 1
        batch = spatial.shape[0]
        return (torch.zeros(batch, 3, IMAGE_SIZE, IMAGE_SIZE),)


class _DecodableStubPipe(_StubKleinPipeline):
    """`_StubKleinPipeline` with a decode-capable VAE and a call counter on
    `prepare_image_latents` (inherited unchanged otherwise -- same
    stateless stub behavior as `test_self_forcing_rollout.py`'s).
    """

    def __init__(self, transformer, scheduler):
        # Deliberately does NOT call `_StubKleinPipeline.__init__`/
        # `super().__init__()`: `DiffusionPipeline.__setattr__` special-cases
        # RE-assigning an attribute name already in `self.__dict__` by
        # checking `hasattr(self.config, name)`, which would itself raise
        # AttributeError (no real `.config` ever gets set here, and `.config`
        # is a read-only property so it can't be stubbed either) the moment
        # a second assignment tried to swap in the decode-capable VAE.
        # Setting every field exactly once, directly, sidesteps that.
        self.transformer = transformer
        self.scheduler = scheduler
        self.vae = _FakeVAEWithDecode()
        self.vae_scale_factor = VAE_SCALE_FACTOR
        self.image_processor = Flux2ImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        self.tokenizer_max_length = 512
        self.default_sample_size = 8
        # A list, mutated via `.append` rather than counter reassignment:
        # `DiffusionPipeline.__setattr__` special-cases RE-assigning any
        # attribute already in `self.__dict__` by checking
        # `hasattr(self.config, name)`, which raises AttributeError here
        # (no real `.config` -- see the note above); mutating a
        # once-assigned list's contents never goes through `__setattr__` at
        # all, so it sidesteps the problem entirely.
        self.prepare_image_latents_calls: list[int] = []

    def prepare_image_latents(self, images, batch_size, generator, device, dtype):
        self.prepare_image_latents_calls.append(1)
        return super().prepare_image_latents(images, batch_size, generator, device, dtype)


def _build_pipe() -> _DecodableStubPipe:
    transformer = _FakeTransformer(CHANNELS)
    scheduler = FlowMatchEulerDiscreteScheduler()
    return _DecodableStubPipe(transformer, scheduler)


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- tests -------------------------------------------------------------


def test_default_vae_roundtrip_false_never_reencodes_or_redecodes_between_edits():
    """Default behavior (section 6): only edit 1's real image ever goes
    through `prepare_image_latents`; edits 2/3 reuse the raw state directly.
    With `decode_all=False` (the default), only the LAST edit is decoded.
    """
    pipe = _build_pipe()
    instructions = ["change shirt to blue", "add sunglasses", "add a hat"]
    results = run_multi_edit_rollout(
        pipe, _tiny_image(), instructions,
        num_inference_steps=4, generator=torch.Generator(device="cpu").manual_seed(0),
    )
    assert len(results) == 3
    assert len(pipe.prepare_image_latents_calls) == 1, (
        f"expected exactly 1 prepare_image_latents call (edit 1 only), got {len(pipe.prepare_image_latents_calls)}"
    )
    assert pipe.vae.decode_calls == 1, f"expected exactly 1 decode call (last edit only), got {pipe.vae.decode_calls}"
    assert results[0].image is None and results[1].image is None
    assert results[2].image is not None


def test_vae_roundtrip_true_reencodes_and_redecodes_every_edit():
    """`vae_roundtrip=True`: every edit e>1 is conditioned on the PRIOR
    edit's decoded image -- so `prepare_image_latents` and `.decode` each
    fire once per edit (3 edits -> 3 calls each), regardless of `decode_all`.
    """
    pipe = _build_pipe()
    instructions = ["change shirt to blue", "add sunglasses", "add a hat"]
    results = run_multi_edit_rollout(
        pipe, _tiny_image(), instructions,
        num_inference_steps=4, generator=torch.Generator(device="cpu").manual_seed(0),
        decode_all=False, vae_roundtrip=True,
    )
    assert len(results) == 3
    assert len(pipe.prepare_image_latents_calls) == 3, (
        f"expected 3 prepare_image_latents calls (every edit re-encoded), got {len(pipe.prepare_image_latents_calls)}"
    )
    assert pipe.vae.decode_calls == 3, f"expected 3 decode calls (every edit re-decoded), got {pipe.vae.decode_calls}"
    assert all(r.image is not None for r in results), "every edit must carry a decoded image under vae_roundtrip=True"


def test_vae_roundtrip_default_is_false():
    """Omitting `vae_roundtrip` entirely must match passing `vae_roundtrip=False`
    exactly -- the new parameter must not change the existing default call
    signature's behavior (regression safety for every pre-existing caller)."""
    instructions = ["change shirt to blue", "add sunglasses"]

    pipe_a = _build_pipe()
    gen_a = torch.Generator(device="cpu").manual_seed(0)
    results_a = run_multi_edit_rollout(pipe_a, _tiny_image(), instructions, num_inference_steps=4, generator=gen_a)

    pipe_b = _build_pipe()
    pipe_b.transformer.load_state_dict(pipe_a.transformer.state_dict())
    gen_b = torch.Generator(device="cpu").manual_seed(0)
    results_b = run_multi_edit_rollout(
        pipe_b, _tiny_image(), instructions, num_inference_steps=4, generator=gen_b, vae_roundtrip=False,
    )

    assert len(pipe_a.prepare_image_latents_calls) == len(pipe_b.prepare_image_latents_calls) == 1
    for a, b in zip(results_a, results_b, strict=True):
        assert torch.allclose(a.state.latents, b.state.latents, atol=1e-6)


def test_rollout_raises_on_empty_instructions():
    pipe = _build_pipe()
    try:
        run_multi_edit_rollout(pipe, _tiny_image(), [], vae_roundtrip=True)
        raise AssertionError("expected ValueError on empty instructions")
    except ValueError:
        pass


def test_rollout_allows_more_than_five_instructions():
    """Unlike the training-time rollout (`self_forcing_rollout`, which keeps
    EDITING_DMD_DESIGN.md section 2's E<=20 bound), this inference-only
    function has no upper bound -- validation manifests built to observe
    drift/degradation behavior over a longer chain (e.g. 15 edits) must work,
    in both propagation modes.
    """
    instructions = [f"edit {i}" for i in range(15)]

    pipe_a = _build_pipe()
    results_a = run_multi_edit_rollout(
        pipe_a, _tiny_image(), instructions,
        num_inference_steps=4, generator=torch.Generator(device="cpu").manual_seed(0),
    )
    assert len(results_a) == 15
    assert len(pipe_a.prepare_image_latents_calls) == 1  # no_roundtrip: still just edit 1

    pipe_b = _build_pipe()
    results_b = run_multi_edit_rollout(
        pipe_b, _tiny_image(), instructions,
        num_inference_steps=4, generator=torch.Generator(device="cpu").manual_seed(0), vae_roundtrip=True,
    )
    assert len(results_b) == 15
    assert len(pipe_b.prepare_image_latents_calls) == 15  # vae_roundtrip: every edit


def main() -> None:
    tests = [
        test_default_vae_roundtrip_false_never_reencodes_or_redecodes_between_edits,
        test_vae_roundtrip_true_reencodes_and_redecodes_every_edit,
        test_vae_roundtrip_default_is_false,
        test_rollout_raises_on_empty_instructions,
        test_rollout_allows_more_than_five_instructions,
    ]
    results = [_run(t.__name__, t) for t in tests]
    print(f"\n{sum(results)}/{len(results)} passed")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
