# VLM evaluation against a baseline

Evaluate saved multi-edit outputs with a vision-capable model behind an
OpenAI-compatible Chat Completions endpoint. Runs on CPU with Pillow and the
Python standard library; no inference model or API SDK is loaded.

Generate candidate and baseline runs using the same manifest, edit count, and
seed (for example with `scripts/infer_from_checkpoint.py` and
`scripts/infer_baseline.py`). Each input directory must contain
`example_01/original.png`, `example_01/edit_01.png`, etc. Training validation
outputs work too: point directly at `validation/generator_update_0040` and,
for example, `validation/baseline_no_lora/no_roundtrip`.

```bash
export VLM_MODEL="your-vision-model-id"

# Preflight only: no API key needed, no calls or files written.
python3 scripts/evaluate_vlm.py \
  --manifest manifests/val/meeting_eval_manifest.jsonl \
  --candidate-dir outputs/checkpoint_run \
  --baseline-dir outputs/baseline_run \
  --output-dir outputs/vlm_comparison \
  --model "$VLM_MODEL" --dry-run

# Set OPENAI_API_KEY in the environment before a hosted evaluation.
python3 scripts/evaluate_vlm.py \
  --manifest manifests/val/meeting_eval_manifest.jsonl \
  --candidate-dir outputs/checkpoint_run \
  --baseline-dir outputs/baseline_run \
  --output-dir outputs/vlm_comparison \
  --model "$VLM_MODEL"
```

For a locally served VLM, add `--base-url http://localhost:8000/v1` and use
its served model ID. No key is required for an unauthenticated local server.
Use `--api-key-env VLM_API_KEY` for a different key variable. The endpoint
must support multiple base64 `image_url` inputs and system messages. Add
`--no-json-mode` if the server does not accept `response_format`; the answer
must still be valid JSON. The request format follows the
[official OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

For each edit the judge sees five separately labeled images: the saved source,
each method's previous image, and each method's current output. It also sees
the full ordered instruction history up to that edit. Method names and file
paths are hidden. By default each pair is judged twice with the A/B order
swapped and the scores averaged; `--single-order` halves the planned calls
but leaves potential position bias. Calls are sequential. Images are scaled
to at most 1024 pixels per side by default; increase `--max-image-side` when
fine detail matters. All five images are sent to the chosen endpoint.

The judge returns three integer scores from 1 (severe failure) to 5 (fully
successful) for each method:

| Metric | Meaning |
| --- | --- |
| `instruction_following` | Intended state after the full history, with later edits superseding conflicts and earlier edits preserved unless undone. |
| `preservation` | Source content retained outside requested changes, including accumulated drift. |
| `visual_quality` | Artifacts, coherence, and consistency with the source's style. |

`overall` is the equally weighted mean of the three metrics. A winner is
derived from the difference between candidate and baseline overall scores.
Exact ties are the default; `--tie-margin 0.25`, for example, counts absolute
overall differences of at most 0.25 as ties. No-op and cycle behavior is
explained in the rubric; optional manifest `type` values also provide grouped
reporting. Manifest entries without a type are grouped as `unspecified`.

The output directory must be new. It contains:

- `config.json`: endpoint, requested model, settings, timestamp, and full rubric.
  API keys are never saved.
- `judgments.jsonl`: paired scores, differences, winner, instruction history,
  manifest source path, and both original A/B judgments with rationales. Rows
  are flushed after each completed edit and retained if a later call fails.
- `summary.json`: mean scores, mean paired differences, win/tie counts and
  candidate win rate across all edits, final edits, edit indices, and types.
  Ties remain in the win-rate denominator. No success summary is written if
  any edit fails. To retry a failed run, choose a new output directory; there
  is no automatic resume.

Preflight checks every image, matches candidate/baseline source pixels, and
requires the exact manifest example and edit counts. Source paths in the
manifest can refer to the generation host; evaluation uses saved originals.
Use the exact manifest used to generate both runs: saved outputs do not
record instructions or seeds, so these cannot be verified automatically.

VLM scores are subjective estimates, not pixel-level preservation measures
or statistical significance tests. The all-edit aggregate weights each edit
equally; the final-edit aggregate gives each example one vote, useful when
chain lengths differ. Read rationales and use existing CLIP/LPIPS/SSIM
preservation metrics alongside these scores. Model aliases and model
sampling can change results even with the same rubric; prefer a pinned model
ID when available. HTTP rate limits and transient server/network failures
are retried (`--retries`, default 2); invalid scores, refusals, truncated
responses, and permanent HTTP errors fail explicitly.

Run the GPU-free tests:

```bash
python3 -m unittest discover -s scripts/tests -p 'test_vlm_evaluation.py'
```
