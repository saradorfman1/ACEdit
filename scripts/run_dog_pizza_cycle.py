"""Generate a dog in a living room with distilled FLUX.2 Klein 9B, then
repeat dog -> pizza -> beach -> dog -> living room ten times (40 edits).

Every generation uses four denoising steps. Raw packed latents are retained
from text-to-image generation onward; decoded images are only saved to disk.

Usage:
    python scripts/run_dog_pizza_cycle.py --output-dir outputs/dog_pizza_9b
    python scripts/run_dog_pizza_cycle.py --output-dir outputs/dog_pizza_9b --cpu-offload

Requires the environment in env/README.md, CUDA, and Hugging Face access to
black-forest-labs/FLUX.2-klein-9B. See docs/dog_pizza_cycle.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODEL_ID = "black-forest-labs/FLUX.2-klein-9B"
NUM_STEPS = 4
NUM_CYCLES = 10
INITIAL_PROMPT = (
    "A photorealistic image of a single golden retriever dog sitting in the center "
    "of a cozy living room, with a sofa, a coffee table, a rug, and warm natural "
    "window light. The entire dog is visible. Eye-level camera, detailed textures."
)
CYCLE = (
    "Replace the dog with a pizza in the same position. Keep the living room background unchanged.",
    "Change the background from the living room to a sunny beach with sand and ocean. Keep the pizza unchanged.",
    "Replace the pizza with a golden retriever dog in the same position. Keep the beach background unchanged.",
    "Change the background from the beach back to a cozy living room with a sofa, a coffee table, "
    "a rug, and warm natural window light. Keep the dog unchanged.",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="New directory for saved images and metadata")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--cpu-offload", action="store_true", help="Offload model components to CPU between uses")
    args = parser.parse_args(argv)
    if args.height < 16 or args.width < 16 or args.height % 16 or args.width % 16:
        parser.error("height and width must be positive multiples of 16")
    return args


def run_experiment(pipe, output_dir, *, generator, height=1024, width=1024,
                   seed=0, cpu_offload=False, edit_fn=None, decode_fn=None, state_cls=None):
    """Stream saves, retaining only the latest latent state, never a PIL reference.

    The injected functions/classes allow orchestration tests without weights.
    Call under torch.no_grad(); the native edit function is also no_grad.
    """
    if edit_fn is None or decode_fn is None or state_cls is None:
        from editing_dmd.klein_editor import EditState, _decode_state_to_pil, run_single_edit

        edit_fn = edit_fn or run_single_edit
        decode_fn = decode_fn or _decode_state_to_pil
        state_cls = state_cls or EditState
    if not pipe.config.is_distilled:
        raise ValueError("This experiment requires the distilled four-step checkpoint")
    multiple = pipe.vae_scale_factor * 2
    if height < multiple or width < multiple or height % multiple or width % multiple:
        raise ValueError(f"height and width must be positive multiples of {multiple}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    example = output / "example_01"
    example.mkdir()
    instructions = list(CYCLE) * NUM_CYCLES
    config = {"model": MODEL_ID, "seed": seed, "height": height, "width": width,
              "num_inference_steps": NUM_STEPS, "num_cycles": NUM_CYCLES,
              "num_edits": len(instructions), "vae_roundtrip": False,
              "initial_prompt": INITIAL_PROMPT, "cpu_offload": cpu_offload}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    # Relative to this manifest, so it works with the existing evaluation tools.
    (output / "manifest.jsonl").write_text(json.dumps({
        "image": "example_01/original.png", "instructions": instructions, "type": "cycle",
    }) + "\n")

    captured = {}
    callback_steps = []

    def capture_final_latents(_pipe, step_index, _timestep, callback_kwargs):
        callback_steps.append(step_index)
        if step_index == NUM_STEPS - 1:
            # output_type='latent' returns unnormalized/unpatchified latents;
            # preserve the packed normalized state before that transformation.
            captured["latents"] = callback_kwargs["latents"].detach().clone()
        return callback_kwargs

    was_training = pipe.transformer.training
    pipe.transformer.eval()
    try:
        print("Generating initial dog in living room (4 steps)...", flush=True)
        pipe(prompt=INITIAL_PROMPT, height=height, width=width,
             num_inference_steps=NUM_STEPS, guidance_scale=1.0, generator=generator,
             output_type="latent", callback_on_step_end=capture_final_latents,
             callback_on_step_end_tensor_inputs=["latents"])
        if callback_steps != list(range(NUM_STEPS)) or "latents" not in captured:
            raise RuntimeError("Expected exactly four denoising callbacks with final raw latents")
        spatial_shape = (pipe.transformer.config.in_channels, height // multiple, width // multiple)
        latents = captured.pop("latents")
        expected_shape = (1, spatial_shape[1] * spatial_shape[2], spatial_shape[0])
        if tuple(latents.shape) != expected_shape:
            raise RuntimeError(f"Unexpected packed latent shape {tuple(latents.shape)}; expected {expected_shape}")
        state = state_cls(latents=latents, spatial_shape=spatial_shape)
        del latents
        decode_fn(pipe, state).save(example / "original.png")
        pipe.maybe_free_model_hooks()

        with (output / "edits.jsonl").open("w") as log:
            for edit_index, instruction in enumerate(instructions, 1):
                cycle_index = (edit_index - 1) // len(CYCLE) + 1
                print(f"Cycle {cycle_index}/{NUM_CYCLES}, edit {edit_index}/{len(instructions)}: "
                      f"{instruction}", flush=True)
                result = edit_fn(
                    pipe, instruction, reference_state=state, reference_image=None,
                    height=height, width=width, num_inference_steps=NUM_STEPS,
                    generator=generator, decode_for_inspection=True,
                )
                result.image.save(example / f"edit_{edit_index:02d}.png")
                state = result.state
                log.write(json.dumps({"edit_index": edit_index, "cycle_index": cycle_index,
                                      "cycle_step": (edit_index - 1) % len(CYCLE) + 1,
                                      "instruction": instruction,
                                      "image": f"example_01/edit_{edit_index:02d}.png"}) + "\n")
                log.flush()
                del result
                pipe.maybe_free_model_hooks()
    finally:
        pipe.transformer.train(was_training)
        pipe.maybe_free_model_hooks()
    print(f"Saved original and {len(instructions)} edits to {example}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if Path(args.output_dir).exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    import torch
    from diffusers import Flux2KleinPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    pipe = Flux2KleinPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    with torch.no_grad():
        run_experiment(pipe, args.output_dir, generator=generator,
                       height=args.height, width=args.width, seed=args.seed,
                       cpu_offload=args.cpu_offload)


if __name__ == "__main__":
    main()
