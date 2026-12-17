# Writing the edit instructions of the DOCCI and CommonCatalog training sets

How `manifests/docci/instructions.jsonl` and `manifests/commoncatalog/instructions.jsonl` (10 edits per scene, shared
by the photo and its twin) were written. These files are copied as they ran, from a working directory
(`.cache/docci_instr/`, `.cache/cc_instr/`) that their paths still name; they are the record of this step, not a tool to rerun as is. `docs/training_data.md` places the step in the
pipeline.

## Who wrote what

- **Writers:** Claude Sonnet agents in Claude Code, one per input part, each with `BRIEF.md` as its prompt: read
  the caption, look at both thumbnails (the brief's "Read both thumbnails" is Claude Code's Read tool), and write 10
  instructions in the fixed slot structure (slots 1-5 one each of Add / Change / Replace / Remove / Make, slots 6-10
  Change / Add / Remove / Replace / Make, every Make with "significantly"), each target visible in both images, no edit
  undoing or depending on another.
- **Checker:** Qwen2.5-VL-7B-Instruct (`scripts/verify_docci_instructions.py`), an independent model, asks per (image,
  instruction) whether the target is in the photo and in the twin.
- **Rewrites:** failed slots go back to agents with `REWRITE_BRIEF.md` (replace only the failed slots, same verb), then
  the checker runs again. Two rewrite rounds per set; the final `instructions.jsonl` is round 2 (identical to the
  writers' `instructions_round2.jsonl` for every scene of both sets), and its checks are the verifier's round 2.
- **Drops:** a scene is dropped if a writer marked it, or if 2 or more of its instructions still fail the check (the
  checker's single failures are about half false positives, so one is kept); dropped picks are replaced from the
  reserve only when the reserve scene is fully clean. The drops are in `manifests/<set>/drops.jsonl`.

## Files

`docci/` and `commoncatalog/`, each:
- `BRIEF.md`, `REWRITE_BRIEF.md`: the writers' prompts (the two sets' briefs differ only in the dataset's name and
  caption source, and one added CommonCatalog rule: removing shadows, glare, reflections or clouds counts as a
  lighting/weather edit, which the set excludes).
- `prep.py`: 640 px thumbnails of every pair and the writers' input parts; `assemble.py`: joins the writers' outputs
  (complete, well-formed lines only); `make_rewrite_input.py`: the rewrite inputs (checker failures, text edits, and
  writers' conflict notes).

`commoncatalog/` also has the helpers DOCCI's run did in the session: `check_outputs.py` (writer outputs: ids, slot
structure, text-edit keywords), `merge_rewrites.py` (applies a rewrite round, copying every slot not asked to change
character for character), `accept_rewrite.py` (one manually reviewed rewrite), `apply_drop_rule.py` (the drop rule,
writing the final `instructions.jsonl`), `drop_projection.py` (drops per bucket), `prep_extra.py` and
`manual_flags.json` (an extra reserve round, and two sideways photos dropped by hand).
