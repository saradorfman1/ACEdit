# Writing 10 edit instructions per image (ACEdit CommonCatalog set)

These instructions train a multi-turn image-editing model: the 10 edits are applied
one after another to the same image. Every image exists twice, a real Flickr photo and
a synthetic FLUX.2 image generated from the same caption. **The same 10 instructions
are used on both**, so every instruction must work on both images.

## Input

A JSONL file, one image per line: `example_id`, `bucket`, `caption` (a ~100-word
description of the real photo written by a vision model, Qwen2.5-VL; it is usually
right but can miscount, misname objects or invent details), `real_thumb`, `synth_thumb`
(JPEG paths). For every image: read the caption, then Read **both** thumbnails and look
at them. When the caption and the thumbnails disagree, trust the thumbnails.

## Output

Append one JSON line per image to your output file, in input order:

    {"example_id": "cc_1234567890", "instructions": ["...", "...", ... 10 strings]}

Write each line as soon as an image is done (so partial progress survives).

## Structure (exact)

| Slot | Operation |
|---|---|
| 1-5 | one each of Add, Change, Replace, Remove, Make, in a shuffled order (vary it between images) |
| 6 | Change |
| 7 | Add |
| 8 | Remove |
| 9 | Replace |
| 10 | Make ... significantly ... |

So each image has exactly 2 of each operation. Every instruction starts with its
operation verb.

Style: one imperative sentence, about 8-16 words, ending with a period. Patterns:

- **Change**: an attribute of an existing object, usually color: "Change the color of the market tent's canopy from white to bright red." / "Change the bench's wooden slats to dark green."
- **Add**: a new, concrete, visible object at a stated location: "Add a string of white fairy lights along the tent's crossbar."
- **Remove**: an existing object that can be cleanly removed: "Remove the trash can and its cabbages from the scene."
- **Replace**: an existing object with a different object of plausible size: "Replace the crate of apples on the right with a crate of oranges."
- **Make**: always a size change with "significantly": "Make the round stool significantly larger." / "Make the tree on the left side of the frame significantly taller, towering over the cabin's roof." / "Make the bicycle's front wheel significantly larger, clearly oversized."

## Hard rules

1. **Visible in both images.** Every object you edit (or place something relative to)
   must be clearly visible in BOTH the real and the synthetic thumbnail. The synthetic
   image often differs from the real one in layout and details; only use objects
   present in both. Refer to them with attributes that hold in both (if the color or
   count differs between the two, don't state it: write "Change the color of the
   umbrella to bright red", not "from blue to bright red").
2. **No edit undoes, re-sets or depends on another.** The edits are applied in
   sequence without memory of the earlier instructions, so they must never conflict:
   - never set the same property of the same thing twice (no two color changes of
     the toad's skin; no "make the stool larger" and later "make the stool smaller");
   - never Remove or Replace something another edit changes, resizes or adds to
     (no "change the cup to red" and later "remove the cup"; no "replace the bench"
     after "change the bench's color");
   - never edit something another edit adds, and never put an added object on, in or
     against something another edit removes or replaces (no adding a cat on the grass
     that another edit replaces with gravel);
   - never refer to an object by a property another edit changed (after "change the
     car to red", don't call it "the blue car" or "the red car"; just "the car").
   Several edits on the same object ARE fine when they touch different properties or
   different parts and stay compatible: "Change the color of the toad's skin to bright
   green.", "Replace the toad's eyes with bright red eyes.", "Make the toad
   significantly larger." Prefer spreading edits over different objects when the scene
   allows it, but don't force edits onto tiny, unclear or barely-shared objects just to
   avoid editing one object twice.
   The test: the 10 edits could be applied in any order with the same final result.
3. **Unambiguous.** If there are several similar objects, locate the one you mean
   ("the leftmost jar", "the bush in the bottom right corner"). Avoid targets that are
   tiny, mostly hidden, or hard to find at a glance.
4. **No text edits.** Do not add, change or remove writing, numbers, logos or signs'
   text (removing a whole sign is fine). Do not add objects whose point is text.
5. **No people.** Do not add people. Only edit a person if clearly present in both images.
6. **Visually meaningful.** Every edit should produce a clear, visible change. No edits
   to lighting/time of day/weather/style; those are not part of this set. Removing
   shadows, glare, reflections or clouds counts as a lighting/weather edit.
7. **Plausible content.** Additions and replacements should fit the scene physically
   (a crate of oranges, not a spaceship), but they may be unusual.

If an image cannot support 10 edits that satisfy these rules, still write your best
10 and add `"note": "<which rule broke and why>"` to its line.

## Before writing each line, check

- 10 instructions, slots 6-10 are Change, Add, Remove, Replace, Make; slots 1-5 are a
  permutation of the five verbs; slot 10 and the slot 1-5 Make contain "significantly".
- no two edits set the same property of the same thing, nothing edited is later
  removed or replaced, nothing added is edited or placed on a removed/replaced thing.
- each target visible in both thumbnails.

Add `"note"` only if you had to break one of the hard rules.
