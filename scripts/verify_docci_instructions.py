"""Check that every DOCCI edit instruction fits both its real and its synthetic image.

The same 10 instructions are used on a real DOCCI photo and on its synthetic
FLUX.2 counterpart (`generate_docci_synthetic.py`), so each instruction's
target must be visible in both. Qwen2.5-VL-7B-Instruct, an independent model
from the one that wrote the instructions, is asked once per (image,
instruction) whether the image contains what the instruction refers to (the
object to change/remove/replace/resize, or, for an Add, the place it puts the
new item: pulled out of the instruction first, then asked about as a yes/no
question) and whether it is clear which one is meant.
Greedy decoding, so reruns agree.

An instruction passes when both answers are yes on both images. Failed
instructions go back for a rewrite with the same operation verb; images that
keep failing are dropped (`manifests/docci/drops.jsonl`).

Sharding works like `generate_docci_synthetic.py` (`--num-shards/--shard-index`,
per-shard results under `<output-dir>/shard_XXX.jsonl`, finished images
skipped); `--merge` writes `--output`.

    python scripts/verify_docci_instructions.py --instructions X.jsonl --num-shards 8 --shard-index $SLURM_ARRAY_TASK_ID
    python scripts/verify_docci_instructions.py --instructions X.jsonl --merge
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from data_paths import manifest_relative, resolve_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCCI = ROOT / "manifests" / "docci"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

QUESTION = """You are checking an image-editing instruction against an image, before the edit is made.

Instruction: "{instruction}"

Look at the image. Does it contain the object the instruction refers to (the object to change, remove, replace or resize)? And is it clear which object is meant, without confusing it with another similar object?

Reply with only a JSON object:
{{"target": "<the object the instruction refers to>", "present": true or false, "unambiguous": true or false, "reason": "<one short sentence>"}}"""

# An Add names a new item that is, by design, not in the image yet: asked the
# question above, the model looks for that item and answers "not present", and
# even when told to look only for the place it contradicts its own reasoning.
# So for an Add the place is first pulled out of the instruction (text only),
# then the image gets a plain yes/no presence question about that place.
ANCHOR_PROMPT = """An image-editing instruction adds a new item to a picture:

"{instruction}"

Where does the new item go? Reply with only the noun phrase naming the existing object, surface or area it is put on, in, at, against or next to (for example: the wooden table, the sky, the toad's head, the floor by the door). If the instruction only names a part of the frame, such as a corner, reply with that."""

PLACE_QUESTION = "Is there {place} in this image? Answer only yes or no."


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def parse_answer(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        answer = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        answer = None
    if not isinstance(answer, dict):
        return {"present": False, "unambiguous": False, "reason": "unparseable answer", "raw": text}
    return {"target": str(answer.get("target", "")), "present": answer.get("present") is True,
            "unambiguous": answer.get("unambiguous") is True, "reason": str(answer.get("reason", ""))}


def load_model(model_id: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    # ~1000 visual tokens per image: plenty for object presence, small enough to batch 10 prompts.
    processor = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)
    processor.tokenizer.padding_side = "left"
    return model, processor


def is_add(instruction: str) -> bool:
    return instruction.split()[0].lower() == "add"


def generate(model, processor, prompts: list[str], image=None, max_new_tokens: int = 128) -> list[str]:
    import torch

    content = [{"type": "image"}] if image is not None else []
    texts = [processor.apply_chat_template([{"role": "user", "content": content + [{"type": "text", "text": p}]}],
                                           tokenize=False, add_generation_prompt=True) for p in prompts]
    images = [image] * len(texts) if image is not None else None
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def add_places(model, processor, instructions: list[str]) -> dict[int, str]:
    idx = [i for i, ins in enumerate(instructions) if is_add(ins)]
    if not idx:
        return {}
    answers = generate(model, processor, [ANCHOR_PROMPT.format(instruction=instructions[i]) for i in idx], max_new_tokens=24)
    return {i: a.strip().strip(".\"'").strip() for i, a in zip(idx, answers)}


def ask(model, processor, image, instructions: list[str], places: dict[int, str]) -> list[dict]:
    prompts = [PLACE_QUESTION.format(place=places[i]) if i in places else QUESTION.format(instruction=ins)
               for i, ins in enumerate(instructions)]
    results = []
    for i, text in enumerate(generate(model, processor, prompts, image)):
        if i in places:
            present = text.strip().lower().startswith("yes")
            # Placement ambiguity is not checked: any instance of the place will do for an Add.
            results.append({"target": places[i], "present": present, "unambiguous": True,
                            "reason": f"place {'found' if present else 'not found'}: {places[i]}"})
        else:
            results.append(parse_answer(text))
    return results


def verify(args: argparse.Namespace) -> None:
    from PIL import Image

    real = {r["example_id"]: resolve_image(r["image"], args.real_images) for r in read_jsonl(args.real_images)}
    synth = {r["example_id"]: resolve_image(r["image"], args.synth_images) for r in read_jsonl(args.synth_images)}
    rows = sorted(read_jsonl(args.instructions), key=lambda r: r["example_id"])[args.shard_index::args.num_shards]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = args.output_dir / f"shard_{args.shard_index:03d}.jsonl"
    # Any shard's results count, so a rerun with a different shard split (or over a
    # file that has grown) skips images already checked with the same instructions.
    done = {(r["example_id"], tuple(r["instructions"])) for path in sorted(args.output_dir.glob("shard_*.jsonl")) for r in read_jsonl(path)}
    todo = [r for r in rows if (r["example_id"], tuple(r["instructions"])) not in done]
    print(f"Shard {args.shard_index}/{args.num_shards}: {len(rows)} images, {len(todo)} to verify", flush=True)
    if not todo:
        return
    model, processor = load_model(args.model)
    with shard_path.open("a") as f:
        for k, row in enumerate(todo, start=1):
            eid, instructions = row["example_id"], row["instructions"]
            places = add_places(model, processor, instructions)
            checks = {kind: ask(model, processor, Image.open(paths[eid]).convert("RGB"), instructions, places)
                      for kind, paths in (("real", real), ("synth", synth))}
            results = [{"instruction": ins, "real": checks["real"][i], "synth": checks["synth"][i],
                        "pass": all(checks[k][i]["present"] and checks[k][i]["unambiguous"] for k in ("real", "synth"))}
                       for i, ins in enumerate(instructions)]
            f.write(json.dumps({"example_id": eid, "instructions": instructions, "results": results}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {k}/{len(todo)} {eid}: {sum(r['pass'] for r in results)}/10 pass", flush=True)


def merge(args: argparse.Namespace) -> None:
    expected = {r["example_id"]: r["instructions"] for r in read_jsonl(args.instructions)}
    rows = {}
    for path in sorted(args.output_dir.glob("shard_*.jsonl")):
        for row in read_jsonl(path):
            if expected.get(row["example_id"]) == row["instructions"]:
                rows[row["example_id"]] = row  # later lines win: re-verified after a rewrite
    missing = sorted(set(expected) - set(rows))
    if missing:
        raise SystemExit(f"{len(missing)} images not verified yet, e.g. {missing[:5]}; rerun the failed shards")
    with args.output.open("w") as f:
        for eid in sorted(rows):
            f.write(json.dumps(rows[eid], ensure_ascii=False) + "\n")
    failed = sum(not r["pass"] for row in rows.values() for r in row["results"])
    bad_images = sum(any(not r["pass"] for r in row["results"]) for row in rows.values())
    print(f"Wrote {len(rows)} images to {args.output}: {failed} failed instructions in {bad_images} images", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instructions", type=Path, required=True, help="JSONL of {example_id, instructions}.")
    p.add_argument("--real-images", type=Path, default=DOCCI / "real_images.jsonl")
    p.add_argument("--synth-images", type=Path, default=DOCCI / "synth_images.jsonl")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/docci_subset/instruction_checks")
    p.add_argument("--output", type=Path, default=DOCCI / "instruction_checks.jsonl")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--merge", action="store_true", help="Combine per-shard results into --output.")
    args = p.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit(f"--shard-index must be in [0, {args.num_shards - 1}]")
    merge(args) if args.merge else verify(args)


if __name__ == "__main__":
    main()
