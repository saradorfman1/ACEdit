"""EDITING_DMD_DESIGN.md section 12, stage 4 (partial): real-weight GPU
verification for `editing_dmd.self_forcing_rollout` on
`black-forest-labs/FLUX.2-klein-4B`.

Diagnostic only. Does NOT touch DMD, fake_score, real_score, LoRA,
optimizers, or training loops -- those remain out of scope (see
EDITING_DMD_DESIGN.md section 12). Reuses `run_self_forcing_rollout` /
`run_single_edit` as-is; no rollout logic is duplicated here.

For every possible generator exit step (0 <= exit_step_idx < num_inference_steps
-- all 4, for the native 4-step schedule), runs one multi-edit Self-Forcing
rollout (`editing_dmd.self_forcing_rollout.run_self_forcing_rollout`) over a
fixed reference image and 2-3 chained edit instructions, and checks:

  1. `I_e_t.requires_grad` is True for every edit (gradient really is
     attached at the selected step).
  2. `I_e_t` has no NaN/Inf values.
  3. the completed `I_e` (for every non-final edit) has `requires_grad`
     False.
  4. non-final edits actually complete the remaining native trajectory
     (`I_e` is populated, finite, and the expected packed shape).
  5. the final edit stops at the selected step (`I_e` is None on the last
     entry -- no extra `scheduler.step` beyond `exit_step_idx`).
  6. the next edit's reference is really the previous edit's `I_e`, never
     its `I_e_t` -- checked at *runtime* (not just by code inspection) via a
     thin spy wrapped around `klein_editor.reference_from_edit_state` that
     records, by tensor identity, which `EditState.latents` object was
     actually consumed for each downstream edit.

Additionally, for one non-final edit (edit 1) at each exit step, compares its
completed `I_e` against `editing_dmd.klein_editor.run_single_edit` run with
the identical seed/reference/instruction, and reports the latent mean/max
absolute error -- expected at, or extremely close to, zero: gradient
tracking must not change any forward-pass numerics, so a fully no_grad
rollout and a rollout with grad enabled at exactly one step should reach the
same final latent for a non-final edit.

Saves a small number of decoded sanity-check images (not a quality
judgment).

MEMORY NOTE: a gradient-enabled forward pass through the full
4B-param transformer at the native 1024x1024 resolution OOM'd a single 46GB
L40s (44.51/44.53 GiB already in use mid-forward, before even one block
finished) -- retaining activations for backprop costs far more than the
no_grad forward, which already passed cleanly at that same resolution (see
verify_klein_native_inference.py's regression result). Not a rollout-logic
bug -- see `--test-image-size` below, which downsizes the reference image for
this diagnostic only; none of the properties under test here (grad flags,
no_grad boundaries, I_e vs I_e_t identity, numerical equivalence) depend on
resolution.

Usage:
    python scripts/verify/verify_self_forcing_rollout.py \
        --model black-forest-labs/FLUX.2-klein-4B \
        --image assets/verify_reference.png \
        --instructions "change shirt to blue" "add black sunglasses" "add a red hat" \
        --out-dir outputs/verify/self_forcing_rollout
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import editing_dmd.klein_editor as klein_editor  # noqa: E402
from editing_dmd.klein_editor import EditState, run_single_edit  # noqa: E402
from editing_dmd.self_forcing_rollout import run_self_forcing_rollout  # noqa: E402


def _install_reference_spy():
    """Wrap `klein_editor.reference_from_edit_state` to record, for every
    call, the id() of the `EditState.latents` tensor actually consumed --
    i.e. what really became the next edit's reference tokens. Returns the
    spy's call log (list of tensor ids, in call order) and a restore
    function. Does not change behavior: the wrapper always delegates to the
    original function.
    """
    original = klein_editor.reference_from_edit_state
    log: list[int] = []

    def spy(pipe, state):
        log.append(id(state.latents))
        return original(pipe, state)

    klein_editor.reference_from_edit_state = spy

    def restore() -> None:
        klein_editor.reference_from_edit_state = original

    return log, restore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--instructions",
        nargs="+",
        default=["change shirt to blue", "add black sunglasses", "add a red hat"],
        help="2-3 compatible chained edit instructions",
    )
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="verify_self_forcing_rollout_out")
    parser.add_argument(
        "--test-image-size", type=int, default=256,
        help="square side length the reference image is resized to before use, "
             "diagnostic-only (see module docstring note on an earlier run's OOM: a "
             "gradient-enabled forward pass through the 4B transformer at the "
             "native 1024x1024 resolution retains far more activation memory "
             "than the no_grad forward already verified at that resolution, and "
             "exceeds a single 46GB L40s. None of the properties under test here "
             "depend on resolution, so testing smaller is representative.",
    )
    args = parser.parse_args()

    if not (2 <= len(args.instructions) <= 3):
        print("expected 2-3 instructions (one non-final edit + a final edit)", file=sys.stderr)
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"loading {args.model} on {device} ({dtype}) ...")
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe = pipe.to(device)

    reference_image = Image.open(args.image).convert("RGB")
    if args.test_image_size:
        # Diagnostic-only downsize -- see --test-image-size help above. Does
        # not touch assets/verify_reference.png or any production code path;
        # klein_editor._derive_klein_dimensions still runs its own
        # floor-to-multiple-of-(vae_scale_factor*2)/crop logic on whatever
        # size arrives here, unchanged.
        reference_image = reference_image.resize((args.test_image_size, args.test_image_size))
        print(f"resized reference image to {args.test_image_size}x{args.test_image_size} "
              f"(diagnostic-only, see --test-image-size)")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    num_steps = args.num_inference_steps
    overall_ok = True

    for exit_step_idx in range(num_steps):
        print(f"\n=== exit_step_idx={exit_step_idx} ===")
        step_ok = True

        log, restore = _install_reference_spy()
        try:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            result = run_self_forcing_rollout(
                pipe, reference_image, args.instructions,
                num_inference_steps=num_steps, generator=gen, exit_step_idx=exit_step_idx,
            )
        finally:
            restore()

        assert result.exit_step_idx == exit_step_idx
        entries = result.entries
        print(f"  actual t={[e.t.item() for e in entries]} sigma_t={[e.sigma_t.item() for e in entries]}")

        # checks 1-2: I_e_t requires_grad + finite, for every edit
        for entry in entries:
            if not entry.I_e_t.requires_grad:
                print(f"  FAIL edit {entry.e}: I_e_t.requires_grad is False")
                step_ok = False
            if not torch.isfinite(entry.I_e_t).all():
                print(f"  FAIL edit {entry.e}: I_e_t has NaN/Inf")
                step_ok = False

        # checks 3-4: non-final edits complete the trajectory; I_e detached & finite
        for entry in entries[:-1]:
            if entry.I_e is None:
                print(f"  FAIL edit {entry.e}: non-final edit has I_e=None (trajectory not completed)")
                step_ok = False
                continue
            if entry.I_e.latents.requires_grad:
                print(f"  FAIL edit {entry.e}: propagated I_e.requires_grad is True")
                step_ok = False
            if not torch.isfinite(entry.I_e.latents).all():
                print(f"  FAIL edit {entry.e}: I_e has NaN/Inf")
                step_ok = False

        # check 5: final edit stops at the selected step
        if entries[-1].I_e is not None:
            print(f"  FAIL final edit {entries[-1].e}: I_e is not None (did not stop at exit_step_idx)")
            step_ok = False

        # check 6: edit e+1 really consumed entries[e-1].I_e, not I_e_t (runtime tensor-identity check)
        identity_check_possible = all(entry.I_e is not None for entry in entries[:-1])
        if identity_check_possible:
            expected_ids = [id(entry.I_e.latents) for entry in entries[:-1]]
            if log != expected_ids:
                print(f"  FAIL: reference_from_edit_state call log {log} != expected {expected_ids} "
                      f"(a later edit may have consumed I_e_t instead of I_e)")
                step_ok = False
            else:
                print("  OK: every downstream edit consumed the prior edit's I_e (verified by tensor identity)")
        else:
            print("  SKIP identity check: a non-final edit already failed to produce I_e (see above)")
            step_ok = False

        # task 4: numerical equivalence of edit 1 (non-final) vs run_single_edit
        gen_a = torch.Generator(device=device).manual_seed(args.seed)
        single_result = run_single_edit(
            pipe, args.instructions[0], reference_image=reference_image,
            num_inference_steps=num_steps, generator=gen_a,
        )
        rollout_i_e = entries[0].I_e.latents
        single_latents = single_result.state.latents
        if rollout_i_e.shape != single_latents.shape:
            print(f"  FAIL: shape mismatch rollout I_e {tuple(rollout_i_e.shape)} "
                  f"vs run_single_edit {tuple(single_latents.shape)}")
            step_ok = False
        else:
            diff = (rollout_i_e.float() - single_latents.float()).abs()
            print(f"  numerical equivalence (edit 1 I_e vs run_single_edit): "
                  f"mean={diff.mean().item():.6e} max={diff.max().item():.6e}")

        # task 5: a couple of decoded sanity outputs (never used to judge correctness)
        with torch.no_grad():
            final_entry = entries[-1]
            final_state_t = EditState(latents=final_entry.I_e_t.detach(), spatial_shape=final_entry.spatial_shape)
            final_image = klein_editor._decode_state_to_pil(pipe, final_state_t)
            final_image.save(out_dir / f"exit{exit_step_idx}_final_edit_I_e_t.png")

            if exit_step_idx == num_steps - 1 and entries[0].I_e is not None:
                edit1_image = klein_editor._decode_state_to_pil(pipe, entries[0].I_e)
                edit1_image.save(out_dir / f"exit{exit_step_idx}_edit1_I_e.png")

        overall_ok = overall_ok and step_ok
        print(f"  exit_step_idx={exit_step_idx}: {'PASS' if step_ok else 'FAIL'}")

    print(f"\noutputs written to {out_dir}/")
    if not overall_ok:
        print("\nSELF-FORCING ROLLOUT DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nSELF-FORCING ROLLOUT DIAGNOSTIC: PASS (all 4 exit steps)")


if __name__ == "__main__":
    main()
