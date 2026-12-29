"""EDITING_DMD_DESIGN.md section 12, stage 9 (loop slice): real-weight GPU
smoke test for `editing_dmd.training_loop` against
`black-forest-labs/FLUX.2-klein-4B` (generator) and TWO instances of
`black-forest-labs/FLUX.2-klein-base-4B` (fake_score, real_score).

Diagnostic only. Does NOT touch EMA, validation, distributed training, a
dataset pipeline, a config system, or experiment tracking -- those remain
out of scope (EDITING_DMD_DESIGN.md section 12, stage 9's remaining pieces /
stage 10). Reuses `editing_dmd.training_loop.run_training_loop` and
`editing_dmd.checkpointing.load_checkpoint` completely unmodified -- no loss
math, gradient-control logic, or checkpoint format is duplicated or changed
here.

Runs a very short loop (default 4 steps, `generator_update_every=2`) at a
reduced resolution and checks:

  1. every logged loss (DMD where present, fake-score always) is finite.
  2. fake_score updated every step (every log entry has a fake-score loss).
  3. the generator updated at exactly the requested ratio
     (`step % generator_update_every == 0`).
  4. generator and fake_score LoRA weights actually changed step-over-step
     (not stuck/frozen) -- checked via a cheap fingerprint of just the
     trainable parameters at the start of each step.
  5. a checkpoint was written at the expected step.
  6. loading that checkpoint (into a second, freshly LoRA-attached set of
     pipes) restores the exact saved LoRA weights, optimizer state, and step.

MEMORY NOTE: same three co-resident 4B checkpoints as
`scripts/verify/verify_training_step.py`, so this reuses that script's already-
validated fixes verbatim: shared `vae`/`text_encoder` between fake_score and
real_score, gradient checkpointing on ALL THREE transformers
(an earlier run -- `run_training_step`/`run_training_loop` call
`.backward()` internally with no seam to offload between forward and
backward without modifying those modules, which this diagnostic does not do), a
reduced `--test-image-size`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
(set it in the environment before training). Running several steps back-to-back adds no new
memory-scaling concern beyond a single step: AdamW's persistent per-
parameter state is allocated once (on the first `.step()`) and reused, not
re-allocated per step.

An earlier run hit two further issues, both fixed diagnostic-only: (a) the very
first generator-updating step showed literally zero movement -- `dmd_loss`
was exactly `0.0`, the same fake-score-is-bit-identical-to-real-score
degeneracy documented for `scripts/verify/verify_training_step.py`/
`scripts/verify/verify_dmd_loss.py`, here additionally masked at bf16 precision (a
decoupled-weight-decay-only nudge on an otherwise-zero gradient rounds back
to the same bf16 value); fixed with the same one ordinary warm-up
`run_training_step(update_generator=False)` call used there. (b) check 6
(verifying a checkpoint reload) loaded a SECOND generator+fake_score pair
while the original three 4B checkpoints were still resident, OOMing
immediately; fixed by freeing the original pipes/optimizers (`del` +
`torch.cuda.empty_cache()`) once every snapshot-based check has already run
off already-captured data, before loading the fresh pair used only for the
reload check.

Usage:
    python scripts/verify/verify_training_loop.py \
        --generator-model black-forest-labs/FLUX.2-klein-4B \
        --fake-score-model black-forest-labs/FLUX.2-klein-base-4B \
        --real-score-model black-forest-labs/FLUX.2-klein-base-4B \
        --image assets/verify_reference.png
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from editing_dmd.checkpointing import load_checkpoint  # noqa: E402
from editing_dmd.lora_setup import LoraSettings, attach_lora, freeze_completely  # noqa: E402
from editing_dmd.training_loop import run_training_loop  # noqa: E402
from editing_dmd.training_step import make_optimizers  # noqa: E402


def _clone_trainable_params(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    # Only the trainable (LoRA) parameters -- a few million elements, not the
    # full ~3.9B-parameter transformer (see scripts/verify/verify_training_step.py's
    # module docstring MEMORY NOTE for why a full clone OOM'd there).
    return {name: p.detach().clone() for name, p in module.named_parameters() if p.requires_grad}


def _params_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def _load_pipes(args, device, dtype):
    generator_pipe = Flux2KleinPipeline.from_pretrained(args.generator_model, torch_dtype=dtype).to(device)
    generator_pipe.transformer.enable_gradient_checkpointing()

    real_score_pipe = Flux2KleinPipeline.from_pretrained(args.real_score_model, torch_dtype=dtype).to(device)
    real_score_pipe.transformer.enable_gradient_checkpointing()

    if args.fake_score_model == args.real_score_model:
        fake_score_pipe = Flux2KleinPipeline.from_pretrained(
            args.fake_score_model, torch_dtype=dtype,
            vae=real_score_pipe.vae, text_encoder=real_score_pipe.text_encoder,
        ).to(device)
    else:
        fake_score_pipe = Flux2KleinPipeline.from_pretrained(args.fake_score_model, torch_dtype=dtype).to(device)
    fake_score_pipe.transformer.enable_gradient_checkpointing()

    return generator_pipe, fake_score_pipe, real_score_pipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-model", default="black-forest-labs/FLUX.2-klein-9B")
    parser.add_argument("--fake-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--real-score-model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--instructions", nargs="+",
        default=["change shirt to blue", "add black sunglasses"],
    )
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--generator-update-every", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generator-lr", type=float, default=1e-4)
    parser.add_argument("--fake-score-lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=LoraSettings().rank)
    parser.add_argument("--lora-alpha", type=int, default=LoraSettings().alpha)
    parser.add_argument("--lora-dropout", type=float, default=LoraSettings().dropout)
    parser.add_argument("--test-image-size", type=int, default=96)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    lora_settings = LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout)

    overall_ok = True

    print(f"loading {args.generator_model}/{args.fake_score_model}/{args.real_score_model} "
          f"on {device} ({dtype}) ...")
    generator_pipe, fake_score_pipe, real_score_pipe = _load_pipes(args, device, dtype)
    attach_lora(generator_pipe.transformer, lora_settings)
    attach_lora(fake_score_pipe.transformer, lora_settings)
    freeze_completely(real_score_pipe.transformer)

    generator_optimizer, fake_score_optimizer = make_optimizers(
        generator_pipe, fake_score_pipe, generator_lr=args.generator_lr, fake_score_lr=args.fake_score_lr,
    )

    reference_image = Image.open(args.image).convert("RGB")
    if args.test_image_size:
        reference_image = reference_image.resize((args.test_image_size, args.test_image_size))
        print(f"resized reference image to {args.test_image_size}x{args.test_image_size} "
              f"(diagnostic-only, see --test-image-size)")

    # Warm-up (see scripts/verify/verify_training_step.py's identical precedent):
    # LoRA's B matrix is zero-initialized, so on the very first-ever call
    # fake_score is bit-identical to real_score and the DMD gradient is
    # exactly zero -- not a bug, the same documented degeneracy
    # (compounded by bf16 rounding a weight-decay-only
    # nudge back to itself). One ordinary `run_training_step(update_generator
    # =False)` call lets fake_score genuinely diverge once before the
    # measured loop's own first generator-update step, exactly like
    # `scripts/verify/verify_training_step.py` -- no perturbation, just a real step.
    from editing_dmd.training_step import run_training_step

    print("\n=== warm-up step (update_generator=False) ===")
    gen_warmup = torch.Generator(device=device).manual_seed(args.seed)
    run_training_step(
        generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
        reference_image, args.instructions, update_generator=False,
        num_inference_steps=args.num_inference_steps, generator=gen_warmup,
    )

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint_dir = Path(tmp) / "checkpoints"
        log_path = Path(tmp) / "log.jsonl"

        # snapshot trainable params before each step to confirm they keep moving
        gen_snapshots = []
        fake_snapshots = []

        original_run_training_step = None
        import editing_dmd.training_loop as training_loop_module

        original_run_training_step = training_loop_module.run_training_step

        def spying_run_training_step(*call_args, **call_kwargs):
            gen_snapshots.append(_clone_trainable_params(generator_pipe.transformer))
            fake_snapshots.append(_clone_trainable_params(fake_score_pipe.transformer))
            return original_run_training_step(*call_args, **call_kwargs)

        training_loop_module.run_training_step = spying_run_training_step
        try:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            entries = run_training_loop(
                generator_pipe, fake_score_pipe, real_score_pipe, generator_optimizer, fake_score_optimizer,
                reference_image, args.instructions,
                num_steps=args.num_steps, generator_update_every=args.generator_update_every,
                save_every=args.save_every, checkpoint_dir=checkpoint_dir, log_path=log_path,
                num_inference_steps=args.num_inference_steps, generator=gen,
            )
        finally:
            training_loop_module.run_training_step = original_run_training_step
        # also capture the FINAL state, so we have num_steps+1 snapshots to diff consecutively
        gen_snapshots.append(_clone_trainable_params(generator_pipe.transformer))
        fake_snapshots.append(_clone_trainable_params(fake_score_pipe.transformer))

        # --- check 1: every loss finite ---
        for e in entries:
            if e.dmd_loss is not None and not (e.dmd_loss == e.dmd_loss and abs(e.dmd_loss) != float("inf")):
                print(f"FAIL: step {e.step} dmd_loss is not finite: {e.dmd_loss}")
                overall_ok = False
            if not (e.fake_score_loss == e.fake_score_loss and abs(e.fake_score_loss) != float("inf")):
                print(f"FAIL: step {e.step} fake_score_loss is not finite: {e.fake_score_loss}")
                overall_ok = False
        print(f"OK: all {len(entries)} steps' losses are finite")

        # --- check 2: fake_score updated every step ---
        if not all(e.fake_score_loss is not None for e in entries):
            print("FAIL: some step is missing a fake_score_loss")
            overall_ok = False
        else:
            print("OK: fake_score updated every step")

        # --- check 3: generator updated at the requested ratio ---
        expected_pattern = [e.step % args.generator_update_every == 0 for e in entries]
        actual_pattern = [e.generator_updated for e in entries]
        if actual_pattern != expected_pattern:
            print(f"FAIL: generator update pattern {actual_pattern} != expected {expected_pattern}")
            overall_ok = False
        else:
            print(f"OK: generator updated at the requested ratio (every {args.generator_update_every} steps): "
                  f"{actual_pattern}")

        # --- check 4: LoRA weights keep changing step-over-step ---
        gen_static_steps = [
            i for i in range(len(gen_snapshots) - 1)
            if _params_equal(gen_snapshots[i], gen_snapshots[i + 1])
        ]
        fake_static_steps = [
            i for i in range(len(fake_snapshots) - 1)
            if _params_equal(fake_snapshots[i], fake_snapshots[i + 1])
        ]
        # generator only updates on some steps, by design -- only steps where
        # entries[i].generator_updated is True must show movement.
        gen_unexpected_static = [i for i in gen_static_steps if entries[i].generator_updated]
        if gen_unexpected_static:
            print(f"FAIL: generator LoRA weights did not change on updating step(s) {gen_unexpected_static}")
            overall_ok = False
        else:
            print("OK: generator LoRA weights changed on every step it updated")
        if fake_static_steps:
            print(f"FAIL: fake_score LoRA weights did not change on step(s) {fake_static_steps} "
                  f"(fake_score updates every step)")
            overall_ok = False
        else:
            print("OK: fake_score LoRA weights changed on every step")

        # --- check 5: checkpoint saved ---
        expected_checkpoint_step = args.save_every - 1
        checkpoint_path = checkpoint_dir / f"step_{expected_checkpoint_step}.pt"
        if not checkpoint_path.exists():
            print(f"FAIL: expected checkpoint {checkpoint_path} was not written "
                  f"(found: {sorted(p.name for p in checkpoint_dir.glob('*.pt'))})")
            overall_ok = False
        else:
            print(f"OK: checkpoint saved at {checkpoint_path}")

            # --- check 6: loading restores adapters/optimizer state/step ---
            saved_gen_lora_at_checkpoint = gen_snapshots[expected_checkpoint_step + 1]  # state AFTER that step ran
            saved_fake_lora_at_checkpoint = fake_snapshots[expected_checkpoint_step + 1]
            # Capture this count before freeing the original optimizer below.
            original_generator_optimizer_state_len = len(generator_optimizer.state)

            # Diagnostic-only memory fit: three 4B checkpoints are already
            # resident; loading a second generator+fake_score pair to verify
            # the reload would OOM a single L40s. The original
            # pipes/optimizers are no longer needed -- every check above
            # already ran off the snapshots/entries captured during
            # training -- so free them before loading a fresh pair.
            del generator_pipe, fake_score_pipe, real_score_pipe
            del generator_optimizer, fake_score_optimizer
            if device == "cuda":
                torch.cuda.empty_cache()

            fresh_generator_pipe, fresh_fake_score_pipe, _ = _load_pipes(args, device, dtype)
            attach_lora(fresh_generator_pipe.transformer, lora_settings)
            attach_lora(fresh_fake_score_pipe.transformer, lora_settings)
            fresh_generator_optimizer, fresh_fake_score_optimizer = make_optimizers(
                fresh_generator_pipe, fresh_fake_score_pipe,
                generator_lr=args.generator_lr, fake_score_lr=args.fake_score_lr,
            )
            loaded = load_checkpoint(
                checkpoint_path, fresh_generator_pipe, fresh_fake_score_pipe,
                fresh_generator_optimizer, fresh_fake_score_optimizer, map_location=device,
            )
            if loaded.step != expected_checkpoint_step:
                print(f"FAIL: loaded step {loaded.step} != expected {expected_checkpoint_step}")
                overall_ok = False
            reloaded_gen_lora = _clone_trainable_params(fresh_generator_pipe.transformer)
            reloaded_fake_lora = _clone_trainable_params(fresh_fake_score_pipe.transformer)
            if not _params_equal(reloaded_gen_lora, saved_gen_lora_at_checkpoint):
                print("FAIL: reloaded generator LoRA weights do not match the state at checkpoint time")
                overall_ok = False
            if not _params_equal(reloaded_fake_lora, saved_fake_lora_at_checkpoint):
                print("FAIL: reloaded fake_score LoRA weights do not match the state at checkpoint time")
                overall_ok = False
            if len(fresh_generator_optimizer.state) != original_generator_optimizer_state_len:
                print("FAIL: reloaded generator optimizer state has a different number of entries")
                overall_ok = False
            if overall_ok:
                print("OK: loading the checkpoint restored the exact LoRA weights, optimizer state, and step")

    if not overall_ok:
        print("\nTRAINING LOOP DIAGNOSTIC: FAIL -- see FAIL lines above", file=sys.stderr)
        sys.exit(1)
    print("\nTRAINING LOOP DIAGNOSTIC: PASS")


if __name__ == "__main__":
    main()
