# Rewriting edit instructions that failed the check

Read .cache/docci_instr/BRIEF.md first: all of its
rules still apply.

Each image already has 10 instructions. An automatic checker (a smaller vision model)
looked at the real and the synthetic image and could not confirm the target of some of
them. The checker is often right (the object is missing or unclear in one image), but
sometimes wrong: it struggles with parts of objects ("the front of the pumpkin",
"the left edge of the plate") and positional phrases.

## Input

A JSONL file, one image per line: `example_id`, `caption`, `real_thumb`, `synth_thumb`,
`instructions` (the current 10), and `failed`: a list of `{"slot": 1-10, "instruction",
"checker": {"real": "...", "synth": "..."}}` with the checker's reason per image.

## Task

For every image, Read both thumbnails, then replace **only the failed slots**:

- keep the same operation verb as the failed instruction (an Add stays an Add, slot 10
  stays "Make ... significantly ...");
- pick a target that is large and obvious in both images, named plainly, so a smaller
  model will find it: prefer whole objects ("the pumpkin", "the table") over parts or
  edges ("the front of the pumpkin", "the left edge of the table"); for an Add, put the
  new item on/next to a whole, clearly visible object or in a plain region ("in the sky",
  "on the grass");
- if the checker was simply wrong and the original target is clearly present in both,
  still rephrase it to the plainer form above; don't resubmit the same sentence;
- the new instruction must not conflict with the other 9 (rule 2 of BRIEF.md).

## Writer's notes about conflicts

Some lines also carry `writer_note`: the original writer's note, admitting that some
edits conflict (rule 2 of BRIEF.md: an edit that removes/replaces something another edit
changes, edits something another edit adds, sets the same property twice, or places an
added item on something another edit removes/replaces). If the note describes such a
conflict, also rewrite the slot(s) needed to remove it (same verb per slot), even if
those slots are not in `failed`. If the note only describes a sparse scene with no actual
conflict, leave the other slots alone. `failed` may be empty for these lines.

A reviewer entry (`"checker": {"reviewer": ...}`) means the instruction breaks a rule
for the stated reason; rewrite it.

## Output

Append one JSON line per image to your output file, in input order:

    {"example_id": "...", "instructions": [all 10, with the failed slots replaced]}

Slots you did not need to rewrite must be copied unchanged, character for character.
If an image truly cannot get 10 instructions that satisfy BRIEF.md (too few shared
objects), still write your best 10 and add `"drop": "<why>"` to the line; it will be
replaced by another image.
