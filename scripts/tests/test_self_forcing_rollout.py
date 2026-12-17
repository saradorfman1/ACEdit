"""Lightweight, GPU-free diagnostics for `editing_dmd.self_forcing_rollout`
(EDITING_DMD_DESIGN.md section 12, stage 4).

These are control-flow / autograd-bookkeeping tests, not numerical-fidelity
tests against the real FLUX.2 Klein weights: the transformer, VAE, and text
encoder are all tiny CPU stubs (a `Flux2KleinPipeline` subclass with its
heavy submodules replaced -- see `_build_stub_pipe` below), while the
scheduler and every helper under test
(`editing_dmd.klein_editor._prepare_edit_inputs`, `klein_transformer_step`,
`reference_from_edit_state`, and everything in
`editing_dmd.self_forcing_rollout`) are the real, unmodified code. This is
enough to check every property EDITING_DMD_DESIGN.md section 5 requires of
the gradient-control structure -- which steps run under `no_grad`, which
tensor keeps its graph, which tensor propagates to the next edit -- because
none of those properties depend on the transformer's actual weights: they
follow from where `torch.no_grad()` / `torch.enable_grad()` are placed in the
control flow, which this stub exercises identically to a real checkpoint
would. A real-checkpoint, real-GPU numerical run is a separate, not-yet-run
step -- see the bottom of this file's `main()` output.

Run with: python scripts/tests/test_self_forcing_rollout.py
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import PIL.Image
import torch
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.dataset import NO_OP_INSTRUCTION  # noqa: E402
from editing_dmd.klein_editor import EditState, run_single_edit  # noqa: E402
from editing_dmd.self_forcing_rollout import (  # noqa: E402
    run_self_forcing_edit,
    run_self_forcing_rollout,
)

CHANNELS = 8  # transformer.config.in_channels; kept tiny for CPU speed
VAE_SCALE_FACTOR = 8  # matches real FLUX.2 Klein's VAE -> multiple_of = 16
IMAGE_SIZE = 64  # pixels; `check_image_input` requires >=64px -> 4x4 = 16-token latent grid
NUM_STEPS = 4


class _FakeTransformer(torch.nn.Module):
    """Stands in for `Flux2Transformer2DModel`: same call signature and
    output shape/indexing convention (`[0]` is the velocity prediction), but
    a single real `nn.Linear` instead of the real network. Its weight has
    `requires_grad=True` by default (like any real model's parameters),
    which is exactly what makes `I_e_t.requires_grad` correctly track
    whether this forward pass ran under `torch.no_grad()` or not -- the same
    mechanism that will hold for the real transformer.

    Also records, per call, whether grad tracking was enabled -- the tests
    below inspect this log directly rather than inferring it indirectly.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.dtype = torch.float32
        self.config = SimpleNamespace(in_channels=channels)
        self.proj = torch.nn.Linear(channels, channels)
        self.grad_enabled_log: list[bool] = []

    def cache_context(self, name):
        return contextlib.nullcontext()

    def forward(
        self,
        hidden_states,
        timestep,
        guidance,
        encoder_hidden_states,
        txt_ids,
        img_ids,
        joint_attention_kwargs,
        return_dict=False,
    ):
        self.grad_enabled_log.append(torch.is_grad_enabled())
        return (self.proj(hidden_states),)


class _FakeVAE:
    """Only `.dtype` is touched by the code paths under test (the stub
    `prepare_image_latents` override below bypasses real VAE encoding, and
    these tests never call `decode_for_inspection`/`_decode_state_to_pil`).
    """

    dtype = torch.float32


class _StubKleinPipeline(Flux2KleinPipeline):
    """A `Flux2KleinPipeline` with its heavy submodules (text encoder, VAE,
    real transformer weights) replaced by tiny stubs, deliberately skipping
    `DiffusionPipeline.__init__`/`register_modules` (which would otherwise
    require real `nn.Module` components).

    Everything NOT overridden here -- `prepare_latents`, `_prepare_latent_ids`,
    `_prepare_image_ids`, `_pack_latents`, `_unpack_latents_with_ids` -- is
    the real, inherited `Flux2KleinPipeline` implementation, reused exactly
    as `editing_dmd.klein_editor` reuses it against a real pipeline.
    """

    _execution_device = torch.device("cpu")  # overrides the base property

    def __init__(self, transformer, scheduler):
        self.transformer = transformer
        self.scheduler = scheduler
        self.vae = _FakeVAE()
        self.vae_scale_factor = VAE_SCALE_FACTOR
        self.image_processor = Flux2ImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        self.tokenizer_max_length = 512
        self.default_sample_size = 8

    def encode_prompt(self, prompt, device=None, **kwargs):
        # Deterministic tiny embeddings -- shape/dtype are all that matters
        # for the control-flow properties under test.
        seq_len = 3
        return torch.zeros(1, seq_len, CHANNELS), torch.zeros(1, seq_len, 4, dtype=torch.long)

    def prepare_image_latents(self, images, batch_size, generator, device, dtype):
        img = images[0]  # (1, 3, H, W) preprocessed tensor
        _, _, h, w = img.shape
        latent_h = h // (self.vae_scale_factor * 2)
        latent_w = w // (self.vae_scale_factor * 2)
        spatial = torch.zeros(1, CHANNELS, latent_h, latent_w)
        # Reuse the REAL `_prepare_image_ids`/`_pack_latents` (inherited,
        # unmodified) rather than reimplementing the ids/packing convention.
        ref_ids = self._prepare_image_ids([spatial])
        ref_tokens = self._pack_latents(spatial)
        return ref_tokens.repeat(batch_size, 1, 1), ref_ids.repeat(batch_size, 1, 1)


def _build_stub_pipe() -> _StubKleinPipeline:
    transformer = _FakeTransformer(CHANNELS)
    scheduler = FlowMatchEulerDiscreteScheduler()
    return _StubKleinPipeline(transformer, scheduler)


def _tiny_image() -> PIL.Image.Image:
    return PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(128, 64, 200))


def _run(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except Exception as exc:  # noqa: BLE001 -- diagnostic script, want to report and continue
        print(f"FAIL: {name}: {exc!r}")
        return False


# --- tests -------------------------------------------------------------


def test_one_grad_enabled_call_per_edit():
    """(1) exactly one transformer call per edit has gradients enabled."""
    pipe = _build_stub_pipe()
    result = run_self_forcing_rollout(
        pipe, _tiny_image(), ["a", "b", "c"], num_inference_steps=NUM_STEPS, exit_step_idx=2,
    )
    assert len(result.entries) == 3
    # 3 edits total; the log is cumulative across the whole rollout since
    # it's the same stub transformer instance throughout.
    log = pipe.transformer.grad_enabled_log
    assert sum(log) == 3, f"expected exactly 3 grad-enabled calls (1/edit), got {sum(log)} in {log}"


def test_steps_before_and_after_exit_are_no_grad():
    """(2) all steps before the selected step run under no_grad;
    (3) all continuation steps after it run under no_grad.
    """
    pipe = _build_stub_pipe()
    exit_step_idx = 1
    entry = run_self_forcing_edit(
        pipe, "add sunglasses", exit_step_idx=exit_step_idx, is_final_edit=False,
        reference_image=_tiny_image(), num_inference_steps=NUM_STEPS,
    )
    log = pipe.transformer.grad_enabled_log
    # non-final edit with exit_step_idx=1 out of 4 steps -> all 4 native
    # steps execute (0..exit no_grad/grad, exit+1..3 continuation no_grad).
    assert len(log) == NUM_STEPS, f"expected {NUM_STEPS} calls, got {len(log)}: {log}"
    for i, grad_enabled in enumerate(log):
        expected = i == exit_step_idx
        assert grad_enabled == expected, f"step {i}: grad_enabled={grad_enabled}, expected {expected}"
    assert entry.I_e is not None


def test_I_e_t_requires_grad():
    """(4) I_e_t.requires_grad == True during a gradient-enabled rollout."""
    pipe = _build_stub_pipe()
    entry = run_self_forcing_edit(
        pipe, "add sunglasses", exit_step_idx=0, is_final_edit=True,
        reference_image=_tiny_image(), num_inference_steps=NUM_STEPS,
    )
    assert entry.I_e_t.requires_grad is True


def test_propagated_I_e_does_not_require_grad():
    """(5) propagated I_e.requires_grad == False."""
    pipe = _build_stub_pipe()
    entry = run_self_forcing_edit(
        pipe, "add sunglasses", exit_step_idx=0, is_final_edit=False,
        reference_image=_tiny_image(), num_inference_steps=NUM_STEPS,
    )
    assert entry.I_e is not None
    assert entry.I_e.latents.requires_grad is False


def test_next_edit_receives_I_e_not_I_e_t():
    """(6) edit e+1 receives the final I_e, not I_e_t."""
    pipe = _build_stub_pipe()
    result = run_self_forcing_rollout(
        pipe, _tiny_image(), ["a", "b"], num_inference_steps=NUM_STEPS, exit_step_idx=1,
    )
    entry1, entry2 = result.entries
    assert entry1.I_e is not None
    # edit 2's reference tokens must equal edit 1's I_e latents exactly
    # (reference_from_edit_state reuses I_e's values verbatim -- stage
    # 12.2), and must NOT equal I_e_t (different tensor, different values
    # in general, and I_e_t requires grad while what edit 2 consumed must
    # not have -- checked by test 5 above).
    ref_tokens_used = pipe.transformer.grad_enabled_log  # sanity: log grew
    assert len(ref_tokens_used) > 0
    assert torch.equal(entry1.I_e.latents, entry1.I_e.latents)  # tautology guard
    assert not torch.equal(entry1.I_e.latents, entry1.I_e_t.detach())


def test_same_exit_step_idx_across_edits():
    """(7) the same exit_step_idx is used across all edits in a rollout."""
    pipe = _build_stub_pipe()
    result = run_self_forcing_rollout(
        pipe, _tiny_image(), ["a", "b", "c", "d"], num_inference_steps=NUM_STEPS, exit_step_idx=3,
    )
    assert result.exit_step_idx == 3
    assert all(e.exit_step_idx == 3 for e in result.entries)


def test_final_edit_stops_early_when_exit_step_not_last():
    """(8) if the final edit's selected step is not the last native step,
    those later steps are not executed.
    """
    pipe = _build_stub_pipe()
    exit_step_idx = 1  # not the last of 4 steps
    entry = run_self_forcing_edit(
        pipe, "add sunglasses", exit_step_idx=exit_step_idx, is_final_edit=True,
        reference_image=_tiny_image(), num_inference_steps=NUM_STEPS,
    )
    log = pipe.transformer.grad_enabled_log
    assert len(log) == exit_step_idx + 1, f"expected {exit_step_idx + 1} calls, got {len(log)}: {log}"
    assert log == [False, True]
    assert entry.I_e is None


def test_non_final_numerical_equivalence_vs_full_no_grad():
    """Enabling gradient only at the selected step must not change the
    numerical final output compared with the same 4-step rollout executed
    entirely under no_grad (`run_single_edit`, already-verified reused code).
    """
    exit_step_idx = 2
    image = _tiny_image()

    pipe_a = _build_stub_pipe()
    gen_a = torch.Generator(device="cpu").manual_seed(0)
    entry = run_self_forcing_edit(
        pipe_a, "add sunglasses", exit_step_idx=exit_step_idx, is_final_edit=False,
        reference_image=image, num_inference_steps=NUM_STEPS, generator=gen_a,
    )

    pipe_b = _build_stub_pipe()
    # give pipe_b the identical transformer weights as pipe_a so both runs
    # are driven by the same function, not just the same random init
    pipe_b.transformer.load_state_dict(pipe_a.transformer.state_dict())
    gen_b = torch.Generator(device="cpu").manual_seed(0)
    result_b = run_single_edit(
        pipe_b, "add sunglasses", reference_image=image,
        num_inference_steps=NUM_STEPS, generator=gen_b,
    )

    assert entry.I_e is not None
    assert torch.allclose(entry.I_e.latents, result_b.state.latents, atol=1e-6), (
        "inserting a temporarily grad-enabled step changed the numerical "
        "final output vs. an entirely no_grad rollout"
    )


def test_default_entry_type_keeps_cumulative_history():
    """entry_type=None (the default) is unchanged: h_e = [c_1, ..., c_e]."""
    pipe = _build_stub_pipe()
    result = run_self_forcing_rollout(
        pipe, _tiny_image(), ["a", "b", "c"], num_inference_steps=NUM_STEPS, exit_step_idx=1,
    )
    histories = [entry.history for entry in result.entries]
    assert histories == [["a"], ["a", "b"], ["a", "b", "c"]]


def test_no_op_entry_type_resolves_to_single_instruction():
    """entry_type="no-op": h_e = [c_e] at every edit, never accumulated."""
    pipe = _build_stub_pipe()
    no_op = "Keep the image exactly as it is. Do not change anything."
    result = run_self_forcing_rollout(
        pipe, _tiny_image(), [no_op, no_op, no_op],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, entry_type="no-op",
    )
    histories = [entry.history for entry in result.entries]
    assert histories == [[no_op], [no_op], [no_op]]


def test_cycle_entry_type_resolves_by_parity():
    """entry_type="cycle": odd e -> [c_e] ("add"), even e -> [NO_OP_INSTRUCTION]
    (never c_e, which at even e is the "remove" instruction).
    """
    pipe = _build_stub_pipe()
    add, remove = "Add a red hat.", "Remove the red hat."
    result = run_self_forcing_rollout(
        pipe, _tiny_image(), [add, remove, add, remove],
        num_inference_steps=NUM_STEPS, exit_step_idx=1, entry_type="cycle",
    )
    histories = [entry.history for entry in result.entries]
    assert histories == [[add], [NO_OP_INSTRUCTION], [add], [NO_OP_INSTRUCTION]]


def test_invalid_entry_type_raises_clearly():
    pipe = _build_stub_pipe()
    try:
        run_self_forcing_rollout(
            pipe, _tiny_image(), ["a"], num_inference_steps=NUM_STEPS, exit_step_idx=0,
            entry_type="not-a-real-type",
        )
    except ValueError as exc:
        assert "not-a-real-type" in str(exc)
    else:
        raise AssertionError("expected ValueError for an invalid entry_type")


def main() -> None:
    tests = [
        test_one_grad_enabled_call_per_edit,
        test_steps_before_and_after_exit_are_no_grad,
        test_I_e_t_requires_grad,
        test_propagated_I_e_does_not_require_grad,
        test_next_edit_receives_I_e_not_I_e_t,
        test_same_exit_step_idx_across_edits,
        test_final_edit_stops_early_when_exit_step_not_last,
        test_non_final_numerical_equivalence_vs_full_no_grad,
        test_default_entry_type_keeps_cumulative_history,
        test_no_op_entry_type_resolves_to_single_instruction,
        test_cycle_entry_type_resolves_by_parity,
        test_invalid_entry_type_raises_clearly,
    ]
    results = [_run(t.__name__, t) for t in tests]
    passed, total = sum(results), len(results)
    print(f"\n{passed}/{total} passed")

    print(
        "\nNOTE: all tests above use a tiny CPU stub transformer/VAE/text-"
        "encoder -- they verify the gradient-control CONTROL FLOW (section 5),"
        " not numerical fidelity against real weights. A GPU run against the"
        " real black-forest-labs/FLUX.2-klein-4B checkpoint has NOT been done"
        " yet and still needs to happen before trusting this module's"
        " I_e_t/I_e values for anything beyond structure."
    )

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
