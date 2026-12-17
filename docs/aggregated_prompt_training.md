# Training with aggregated score prompts

Use [the aggregated 10-edit manifest](../manifests/train/real_train_v1_train_manifest_10edit_aggregated.jsonl)
with `--score-prompt-mode aggregated`. It contains the same 96 initial-image
paths and the same ten ordered local instructions per image as the
[best model's original manifest](../manifests/train/real_train_v1_train_manifest_10edit.jsonl),
plus **960 rewritten prompts**, one for each edit prefix. Image files remain
at their existing external paths.

For example, a manifest entry can contain:

```json
{
  "image": "image.png",
  "instructions": ["Add a red parrot.", "Make the parrot blue."],
  "aggregated_instructions": ["Add a red parrot.", "Add a blue parrot."]
}
```

At edit e (1-based), the generator receives `instructions[e-1]` and the
previous edit's detached latent. Both the real/teacher score and fake score
receive the original image and **only** `aggregated_instructions[e-1]`.
That prompt must describe all net changes from the original image through
edit e, retaining surviving edits and resolving overwritten or undone ones.
It must not include later edits. An undo that restores the original image
should use a no-op target such as "Keep the image exactly as it is."

The checked-in aggregates describe target states rather than concatenate
the raw imperative commands. Related changes are merged where necessary:
the balloon sequence that removes its passenger, enlarges its basket, and
replaces wicker with metal resolves to a **significantly larger empty metal
gondola basket** after edit 3. Later targets retain that resolved state.

The authoring source is the
[reviewed target-state update file](../manifests/train/real_train_v1_train_manifest_10edit_aggregate_updates.txt).
It records one update per edit. `@N:` rewrites the state introduced at edit N;
`~` applies multiple state updates in a single edit. The
[builder](../scripts/build_aggregated_training_manifest.py) expands these updates
into independent complete prompts for every prefix and checks the original
manifest's SHA-256 before binding updates to its rows. This is a dataset-specific
authoring tool, not a general natural-language conflict resolver. The rewrites
were authored from the existing instruction text; they have not been validated
against generated images or measured in a training run.

Verify or rebuild the materialized manifest from the repo root:

```bash
python scripts/build_aggregated_training_manifest.py --check
python scripts/build_aggregated_training_manifest.py
```

To train with this conditioning mode:

```bash
python scripts/train_editing_dmd.py \
  --manifest manifests/train/real_train_v1_train_manifest_10edit_aggregated.jsonl \
  --score-prompt-mode aggregated \
  --real-guidance-scale 2.0 \
  --num-edits 10 \
  --num-iterations 505 \
  --output-dir outputs/real_score_9b_student_v1/run_aggregated
```

This command illustrates the new mode; choose other training and validation
settings as usual. The saved run config records `score_prompt_mode` for
provenance. Missing aggregates, wrong counts, null values, and empty strings
are rejected before model loading. The mode also preserves prompt ownership
when generator and fake-score updates draw different examples.

`--score-prompt-mode cumulative` is the default and preserves the existing
concatenation and no-op/cycle behavior, even on a manifest containing aggregates.
Explicit aggregates override no-op/cycle history resolution in aggregated mode.
Validation and inference continue to execute local instructions sequentially;
they do not use the score models or aggregate prompts.
The separate local-score-conditioning ablation rejects aggregated mode because
it deliberately uses the previous image and local instruction for its scores.
The anchor-conditioning ablation also rejects this mode until its separate
rollout and loss implementations support explicit aggregates.

Run the CPU integration tests:

```bash
python -m unittest discover -s scripts/tests -p test_aggregated_prompts.py
```

The new dataset with more conflicting local edits is deferred. The schema and
training path already support supplied aggregate targets for such sequences.
