# EdiVal-10 build prompts

These are the prompts that built EdiVal-10's chains. Two steps use a language model: listing the objects in each
photo, and writing each chain's 10 instructions, which a second, independent call then reviews. Every call went
to Claude Sonnet 5.5 (`claude-sonnet-5-5`), as one user message with the photo (JPEG, quality 92, 1024x1024)
followed by the prompt text. Every call is fresh, without tools or memory of other calls, and has this system
prompt:

```text
You write image-editing instructions for a research dataset. Reply with JSON only.
```

## 1. Object listing

EdiVal's object-listing prompt, unchanged (`generate_instructions/oai_all_objects.py` in
[EdiVal](https://github.com/TianyuCodings/EdiVal), commit `96d34b0`), followed by `\n\nImage Index: <id>`. A
reply that is not JSON with an `"All Objects"` key is retried, up to 3 attempts.

```text
You will be given an image. Your task is to identify and describe all clearly visible objects in the image in a structured JSON format.

Output Rules:

1. Each object must be listed as a key in the JSON, using the format:
   "{material} {color} {object name}"
   - If the material or color is unknown, omit that part from the key.
   - Do NOT include any visible text in the key.
   - Do NOT use "person" as an object name. Instead, describe each wearable item they have (e.g., "blue cotton shirt").

2. For each object, the value should be a dictionary with the following fields:
   - "object": the type of object (e.g., "shirt", "cup")
   - "color": the dominant color (e.g., "blue", "white") — use null if unknown
   - "material": the likely material (e.g., "cotton", "plastic", "metal") — use null if unknown
   - "text": any clearly visible printed or written text — use null if no text is visible or legible
   - "count": the number of visually indistinguishable instances — use 1 if it appears only once
   - "foreground": a boolean indicating whether the object is in the foreground (true) or background (false)

3. Do NOT include objects that:
   - Are too small to confidently describe
   - Are mostly occluded or incomplete
   - Appear only as background scenery (e.g., distant sky, ground, wall, floor)

4. At the end of the JSON, include an additional key called "All Objects". Its value must be a single string listing all identified object names, formatted as:
   "{material} {color} {object name}. {color} {object name}. {material} {object name}. {object name}."
   - Exclude the words "null", "None", or any field with unknown value
   - Separate object descriptions using a period and a space
   - Do NOT include any text content in this list

Example Output:

{
  "cotton blue shirt": {
    "object": "shirt",
    "color": "blue",
    "material": "cotton",
    "text": null,
    "count": 1,
    "foreground": true
  },
  "ceramic white cup": {
    "object": "cup",
    "color": "white",
    "material": "ceramic",
    "text": "GOOD DAY",
    "count": 1,
    "foreground": false
  },
  "leather bag": {
    "object": "bag",
    "color": null,
    "material": "leather",
    "text": null,
    "count": 2,
    "foreground": true
  },
  "red scarf": {
    "object": "scarf",
    "color": "red",
    "material": null,
    "text": null,
    "count": 1,
    "foreground": true
  },
  "All Objects": "cotton blue shirt. ceramic white cup. leather bag. red scarf."
}
```

## 2. Grounding and the turn plan (code, no model)

GroundingDINO (`IDEA-Research/grounding-dino-tiny`) grounds every listed object with EdiVal's filter: box and
text thresholds 0.35, and an object is dropped if any of its boxes is huge (width or height > 0.9 and area > 0.4).
An object is *usable* if its largest box covers at least 1.5% of the photo and its score is at least 0.45. The
code then picks, without a model:

- **Anchors**: up to 2 usable objects with exactly one box covering at most 40% of the photo, highest score
  first, leaving 3 editable objects where the photo has them. A photo needs 2 editable objects and 1 anchor.
- **Editable objects**: the other usable objects.
- **Turn plan**: each turn gets a group, and the writer picks the type inside it. Locking turns (count, move,
  remove, replace) each lock one object, so there are at most (editable objects - 1) of them, all in turns 6-10.
  Attribute turns (color, material, text) number at most 2 per editable object, with at most 7 turns that are not
  additions. Additions fill the rest. The order is shuffled with a per-photo seed.

## 3. Writer prompt

The placeholders are filled as follows:

| Placeholder | Contents |
|---|---|
| `{objects}` | one line per editable object: `- <name> (count <n>, text '<text>', foreground)`. The text part appears only if the object has text, and `background` replaces `foreground` for background objects. These are the names and fields from step 1. |
| `{anchors}` | the anchor names, comma-separated |
| `{schedule}` | one line per turn: `<k>. <group>: <the group's types, joined by " \| ">` |

```text
This photo starts a 10-turn image-editing chain for a research benchmark. Each instruction is applied to the result of the previous one, so the edits accumulate.

Objects verified in the photo (use these exact names in "target" and "reference"):
{objects}

ANCHORS, which must stay exactly as they are for the whole chain: {anchors}
Never edit, move, cover, replace, remove or mention an anchor, and never add anything on or in front of one.

Turn plan: pick each turn's type from its group so that it makes physical sense on this photo. For a locking turn use subject_replace if no object can sensibly be counted, moved or removed. Use text_change at most once, and vary the types across the chain where the photo allows.
{schedule}

Type definitions:
- subject_add: add ONE new object. target = the new object (short noun phrase, not a listed object); reference = a listed object it goes next to and position = left/right/above/below, or both ""
- subject_remove: remove a listed object (target)
- subject_replace: replace a listed object (target) with a different object (new_value)
- color_alter: recolor a listed object (target) to new_value (a basic color name)
- material_alter: change the material of a listed object (target) to new_value
- text_change: put short text (1-3 words, new_value) on a listed object (target), replacing any text it has
- position_change: move a listed object (target) to the left/right/above/below (position) of another listed object (reference)
- count_change: change how many of a listed object (target) there are, to new_value (an integer 1-5 that differs from now)

Rules:
1. Targets and references are listed objects (subject_add's target is the new object). Never target or refer to anything added by an earlier turn: an earlier edit may have failed to render.
2. Once an object has been counted, moved, removed or replaced, never refer to it again, as target, reference or in the wording: its number or place is no longer clear. Only color, material and text may change the same object more than once (each at most once), and never undo an earlier edit.
3. Each instruction must make sense applied to the photo as it looks after the earlier edits, and be understandable from that image alone (no "again", no "the one from before", no turn numbers). Once a turn has changed an object's color or material, later turns describe it by its new look (or just by its noun), never by the color or material in its listed name.
4. One short, natural, imperative sentence each (5-20 words), specific enough that the target is unambiguous (say which one if there are several).
5. Plausible requests a real user might make on this photo. No style, lighting, weather or background changes; never change a person's face, identity, ethnicity, age, gender or body, and never remove or shrink clothing a person is wearing (recoloring or changing its material is fine).
6. count_change and position_change only for small free-standing objects that can plausibly be duplicated or moved (not worn clothing, straps or parts attached to something else, body parts, furniture or fixtures). subject_remove only for objects that could really be taken away.
7. Room: every edit needs visible room in the photo. An addition goes only where the photo shows clear empty space big enough for it (open table top, floor, wall area or sky with nothing in front), never into a cluttered, covered or cut-off area. A count increase needs visible room beside the object for the extra copies. text_change only on a large, flat, front-facing and unobstructed surface with room for the words (a sign, a box side, a cover); never on clothing and never on tiny existing lettering. If no surface qualifies, use color_alter or material_alter for that turn instead.
8. Visibility: only target objects that are sharp, in focus and mostly unhidden; not blurred background things, not objects mostly covered by a person or another object. At most 3 turns on the same object, and spread the edits over different objects and people instead of putting most of them on one person.
9. If the photo cannot support a turn's type under these rules, still write the best valid edit and set "strained" to true with a one-sentence note.

Reply with exactly this JSON and nothing else ("" for fields that do not apply):
{"turns": [{"n": 1, "type": "...", "target": "...", "new_value": "...", "reference": "...", "position": "...", "instruction": "..."}, ... up to n 10], "strained": false, "note": ""}
```

<details>
<summary>The exact writer prompt for chain 003</summary>

```text
This photo starts a 10-turn image-editing chain for a research benchmark. Each instruction is applied to the result of the previous one, so the edits accumulate.

Objects verified in the photo (use these exact names in "target" and "reference"):
- red and black jersey (count 1, text 'Houston', foreground)
- leather red belt (count 1, foreground)
- leather tan baseball glove (count 1, foreground)
- black duffel bag (count 1, text 'EASTON', background)
- blue and red backpack (count 1, background)

ANCHORS, which must stay exactly as they are for the whole chain: black baseball cap, black pants
Never edit, move, cover, replace, remove or mention an anchor, and never add anything on or in front of one.

Turn plan: pick each turn's type from its group so that it makes physical sense on this photo. For a locking turn use subject_replace if no object can sensibly be counted, moved or removed. Use text_change at most once, and vary the types across the chain where the photo allows.
1. addition: subject_add
2. attribute: color_alter | material_alter | text_change
3. addition: subject_add
4. addition: subject_add
5. attribute: color_alter | material_alter | text_change
6. locking: count_change | position_change | subject_remove | subject_replace
7. locking: count_change | position_change | subject_remove | subject_replace
8. attribute: color_alter | material_alter | text_change
9. locking: count_change | position_change | subject_remove | subject_replace
10. locking: count_change | position_change | subject_remove | subject_replace

Type definitions:
- subject_add: add ONE new object. target = the new object (short noun phrase, not a listed object); reference = a listed object it goes next to and position = left/right/above/below, or both ""
- subject_remove: remove a listed object (target)
- subject_replace: replace a listed object (target) with a different object (new_value)
- color_alter: recolor a listed object (target) to new_value (a basic color name)
- material_alter: change the material of a listed object (target) to new_value
- text_change: put short text (1-3 words, new_value) on a listed object (target), replacing any text it has
- position_change: move a listed object (target) to the left/right/above/below (position) of another listed object (reference)
- count_change: change how many of a listed object (target) there are, to new_value (an integer 1-5 that differs from now)

Rules:
1. Targets and references are listed objects (subject_add's target is the new object). Never target or refer to anything added by an earlier turn: an earlier edit may have failed to render.
2. Once an object has been counted, moved, removed or replaced, never refer to it again, as target, reference or in the wording: its number or place is no longer clear. Only color, material and text may change the same object more than once (each at most once), and never undo an earlier edit.
3. Each instruction must make sense applied to the photo as it looks after the earlier edits, and be understandable from that image alone (no "again", no "the one from before", no turn numbers). Once a turn has changed an object's color or material, later turns describe it by its new look (or just by its noun), never by the color or material in its listed name.
4. One short, natural, imperative sentence each (5-20 words), specific enough that the target is unambiguous (say which one if there are several).
5. Plausible requests a real user might make on this photo. No style, lighting, weather or background changes; never change a person's face, identity, ethnicity, age, gender or body, and never remove or shrink clothing a person is wearing (recoloring or changing its material is fine).
6. count_change and position_change only for small free-standing objects that can plausibly be duplicated or moved (not worn clothing, straps or parts attached to something else, body parts, furniture or fixtures). subject_remove only for objects that could really be taken away.
7. Room: every edit needs visible room in the photo. An addition goes only where the photo shows clear empty space big enough for it (open table top, floor, wall area or sky with nothing in front), never into a cluttered, covered or cut-off area. A count increase needs visible room beside the object for the extra copies. text_change only on a large, flat, front-facing and unobstructed surface with room for the words (a sign, a box side, a cover); never on clothing and never on tiny existing lettering. If no surface qualifies, use color_alter or material_alter for that turn instead.
8. Visibility: only target objects that are sharp, in focus and mostly unhidden; not blurred background things, not objects mostly covered by a person or another object. At most 3 turns on the same object, and spread the edits over different objects and people instead of putting most of them on one person.
9. If the photo cannot support a turn's type under these rules, still write the best valid edit and set "strained" to true with a one-sentence note.

Reply with exactly this JSON and nothing else ("" for fields that do not apply):
{"turns": [{"n": 1, "type": "...", "target": "...", "new_value": "...", "reference": "...", "position": "...", "instruction": "..."}, ... up to n 10], "strained": false, "note": ""}
```

</details>

## 4. Checks and retries

Code checks every draft. It requires that each turn's type comes from its plan group and that targets and
references use the listed names. It enforces the rules that code can test: anchors untouched and unmentioned,
nothing added by an earlier turn targeted or used as a reference, nothing touched after it was counted, moved,
removed or replaced, at most 3 turns per object, each attribute changed at most once per object, at most one
`text_change` and none on clothing, no stale color or material in a name, and 4 to 25 words per instruction.
If a draft fails, the next draft gets the writer prompt with this block appended:

```text
<writer prompt>

Your previous answer broke these rules -- fix them and reply with the full JSON again:
- <error 1>
- <error 2>

Previous answer:
<the previous draft>
```

A draft that passes goes to the reviewer (section 5). If the reviewer rejects turns, the next draft gets:

```text
<writer prompt>

A careful reviewer rejected these turns of your previous answer:
- turn <n>: <issue>
Rewrite those turns (you may change others to keep the chain valid), keep every rule, and reply with the full JSON again.

Previous answer:
<the previous draft>
```

There are at most 4 drafts. The chain is the last draft that passed the code checks.

A later version of the checker also rejects an instruction whose wording names an object that an earlier turn
added, such as "below the clock" after a clock was added. Every released chain passes it, after the hand fixes
listed below.

## 5. Reviewer prompt

`{turns}` has one line per turn: `<n>. (<type>) <instruction>`. The reviewer gets the source photo, not edited
images.

```text
You check an image-editing chain written for a research benchmark. The photo is the starting image; each instruction is applied to the result of the previous one, so the edits accumulate.

{turns}

For each turn, decide whether a careful human annotator would accept it. Look at the photo for each one. Reject a turn (ok=false) only for a real problem:
- the object it targets or refers to is not clearly visible: tiny, far away, blurred in the background, or mostly hidden behind a person or another object;
- there is no room for it: an addition aimed at a spot that is cluttered, covered, cut off by the frame or too small for the new object; a count increase with no space for the extra copies; text on a surface that is not a large, flat, front-facing, unobstructed area with room for the words;
- it is ambiguous given the earlier turns (for example it refers to "the mittens" after their number changed, or to something an earlier turn moved);
- it is physically odd or very hard for an image editor (moving something attached to another object, rewriting tiny lettering, duplicating a fixture);
- it changes a person's face, identity or body, or removes clothing someone is wearing.

Reply with exactly this JSON and nothing else:
{"turns": [{"n": 1, "ok": true, "issue": ""}, ... up to n 10]}
```

## Which chains used which prompts

- **232 chains** were written by a Claude Sonnet 5.5 agent that followed sections 3-5 with the exact prompts
  above. Writer and reviewer were separate, fresh calls, and the code checker was ours. For 51 of them, the 4th
  draft still had rejected turns, and a repair pass wrote up to 6 more drafts. A repair request was the writer
  prompt and the reviewer block, plus every instruction an earlier review had rejected (with its reason), the
  objects reviewers had rejected at least twice, the reviewer's criteria, and a reminder not to mention objects
  added by earlier turns. A repair draft replaced the chain only if its review rejected fewer turns. In the end,
  the last review of each of the 232 chains rejected no turn. (The build had 234; chains 205 and 433 were
  dropped from the release for their content, and neither was a repaired chain.)
- **18 chains** (026, 066, 248, 268, 297, 300, 333, 364, 388, 407, 454, 483, 485, 512, 539, 543, 599, 603) come from the prototype round, run by our own script with an earlier draft of
  the writer prompt. That draft lacks the last sentence of rule 3 ("Once a turn has changed ..."). In 16 of the
  18, rule 7 also read "...(a sign, a box side, a cover); on clothing only if a wide, flat, fully visible chest
  or back area is in view; never on tiny existing lettering. ...". Chains 268 and 603 were rewritten with the
  final rule 7. The reviewer prompt is the same.
- **10 turns in 7 chains** were reworded by hand after review: 132 turn 4, 132 turn 7, 235 turn 4, 268 turn 7, 325 turn 3, 325 turn 7, 412 turn 10, 509 turn 10, 593 turn 9, 593 turn 10. Seven of them placed a new object
  relative to an object that an earlier turn had added (rule 1). The checker used for writing did not check the wording yet.
  One called a car by the color it had before a recolor. Two, in chain 132, were ambiguous in the edited
  images.
