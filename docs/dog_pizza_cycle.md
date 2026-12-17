# Dog / pizza / beach editing cycle

```bash
python scripts/run_dog_pizza_cycle.py \
  --output-dir outputs/dog_pizza_9b --seed 0
```

Uses [FLUX.2 Klein 9B distilled](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
with four steps for the initial text-to-image generation and for every edit.
Requires CUDA, the dependencies in `env/requirements.txt`, and Hugging Face
authentication with access to that checkpoint (`hf auth login`). Add
`--cpu-offload` to move model components to CPU between uses if GPU memory
is limited. Default resolution is 1024 × 1024; `--height` and `--width` must
be multiples of 16. The output directory must be new.

The initial prompt generates a golden retriever in a cozy living room. The
following four instructions repeat ten times without resetting to the source:

1. Replace the dog with a pizza, keeping the living room.
2. Change the background to a beach, keeping the pizza.
3. Replace the pizza with a golden retriever, keeping the beach.
4. Change the background back to a living room, keeping the dog.

The initial generation's final **raw packed, normalized** latents are captured
with a denoising callback. The stock pipeline's `output_type="latent"` output
is already unnormalized and unpatchified, so it is not used as an `EditState`.
See the [pinned Diffusers pipeline source](https://github.com/huggingface/diffusers/blob/v0.38.0/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py).
All 40 edits reuse `editing_dmd.klein_editor.run_single_edit` with the previous
`reference_state`. No `reference_image` is supplied and no VAE encoding is
performed, including between initial generation and edit 1. VAE decoding
is used only to save the initial image and each edited image.

Outputs use the existing evaluation/video layout:

- `example_01/original.png`: initial generated image.
- `example_01/edit_01.png` through `edit_40.png`: every intermediate edit.
  Each multiple of four is the end of a cycle (dog in living room).
- `manifest.jsonl`: all 40 ordered instructions with `type="cycle"`, usable
  by the existing inference and VLM evaluation scripts.
- `config.json`: prompt, model, seed, resolution, and fixed experiment settings.
- `edits.jsonl`: flushed records of completed edits. Saved images remain if
  a later edit fails; the script does not resume a partial run.

The living room and dog are reconstructed using text and the immediately
previous latent, so this experiment measures drift; it does not supply the
original image as an additional reference. One seeded generator advances
through the initial generation and all edits. Only the latest latent state
is kept, and images are saved immediately.

To export a video using the existing script:

```bash
python scripts/make_edit_video.py outputs/dog_pizza_9b/example_01 \
  --output outputs/dog_pizza_9b/cycle.mp4
```

Run the lightweight orchestration tests (no torch, CUDA, or downloads needed):

```bash
python3 -m unittest discover -s scripts/tests -p 'test_dog_pizza_cycle.py'
```
