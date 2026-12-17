"""EdiVal-10 evaluation: the metrics of the ACEdit paper's Table 1, computed on the final turn of every chain.

Predictions: --pred DIR holds DIR/<id>/turn_01.png ... turn_10.png, <id> as in edival10.jsonl (only turns 1 and 10
are read). Turn k must be the edit of turn k-1's output with instruction k (turn 0 = images/<id>.png).

Metrics (--metrics, comma list, default all three):
  local  Anchor distance: DINOv2-base CLS distance (1 - cos) between source and turn 10 on the chain's anchor objects,
         which no instruction edits or mentions; inside each anchor box, the boxes of edited objects are greyed out in
         both crops, and an anchor counts only if >= 30% of its box is left. Mean over a chain's usable anchors; chains
         without one are left out of the average (147 of 250 have one).
         Background distance: LPIPS (alex) between source and turn 10 outside the boxes of all edited objects.
  hps    Delta HPSv3 = HPSv3(turn 10) - HPSv3(turn 1), prompt "a photo" (needs the `hpsv3` package and a GPU);
         the paper reports |mean Delta HPSv3| over chains (lower is better).
  kris   KRIS-Bench's judge prompts, unchanged (github.com/mercurystraw/Kris_Bench @cf14752): image quality on turn 10
         alone; visual consistency and instruction following on [source, turn 10] with the chain's 10 instructions as
         one numbered list. The paper's judge is Gemma-4-31B (google/gemma-4-31B-it) behind vLLM's OpenAI-compatible
         server, thinking off, greedy (an unparsable reply is resent at temperature 0.7, up to 5 attempts).

Results go to --out DIR as one jsonl per metric, appended per chain, so an interrupted run resumes where it stopped;
summary.json holds the means. --compare OTHER_OUT pairs this run with another one over chains (mean difference +-
standard error), which is how the paper compares methods.

    python edival10/evaluate.py --pred <pred_dir> --out <out_dir> --metrics local,hps
    python edival10/evaluate.py --pred <pred_dir> --out <out_dir> --metrics kris --judge-url http://127.0.0.1:8000/v1
    python edival10/evaluate.py --pred <pred_dir> --out <out_dir> --summary-only --compare <other_out_dir>
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
S, PAD_ANCHOR, PAD_EDIT, MIN_KEEP, GREY = 1024, 0.0, 0.05, 0.30, 128
METRICS = {  # summary key: (results file, field, label)
    "quality": ("kris_quality.jsonl", "score", "Quality (KRIS, 1-5) higher is better"),
    "delta_hps": ("hps.jsonl", "delta_hps", "Delta HPSv3 (turn 1 -> 10), signed"),
    "consistency": ("kris_consistency.jsonl", "score", "Consistency (KRIS, 1-5) higher is better"),
    "anchor_dino": ("local.jsonl", "anchor_dino", "Anchor dist. (DINOv2) lower is better"),
    "background_lpips": ("local.jsonl", "background_lpips", "Background dist. (LPIPS) lower is better"),
    "instruction": ("kris_instruction.jsonl", "score", "Instruction following (KRIS, 1-5) higher is better"),
}
_lock = threading.Lock()


def turn_path(pred: Path, cid: str, turn: int) -> Path:
    return pred / cid / f"turn_{turn:02d}.png"


def load_done(f: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, f.open())} if f.exists() else {}


def append(f: Path, row: dict) -> None:
    with _lock, f.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- local: anchor DINOv2 + background LPIPS

def box_px(cxcywh, pad, size=S):
    cx, cy, w, h = cxcywh
    w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    x0, y0 = max(0, int((cx - w / 2) * size)), max(0, int((cy - h / 2) * size))
    x1, y1 = min(size, int(np.ceil((cx + w / 2) * size))), min(size, int(np.ceil((cy + h / 2) * size)))
    return x0, y0, x1, y1


def edited_mask(chain):
    """True inside the (5%-padded) box of every object an instruction edits; additions have no source box."""
    mask = np.zeros((S, S), bool)
    for e in chain["edited_boxes"]:
        for b in e["boxes_cxcywh"]:
            x0, y0, x1, y1 = box_px(b, PAD_EDIT)
            mask[y0:y1, x0:x1] = True
    return mask


def shrink(a, size):  # uint8 image or bool mask -> size x size
    if a.dtype == bool:
        return np.asarray(Image.fromarray(a.astype(np.uint8) * 255).resize((size, size), Image.BOX)) >= 128
    return np.asarray(Image.fromarray(a).resize((size, size), Image.BOX))


def load_1024(path):  # a prediction at another resolution is resized to the source's 1024 x 1024
    im = Image.open(path).convert("RGB")
    return np.asarray(im if im.size == (S, S) else im.resize((S, S), Image.BICUBIC))


class LocalScorer:
    """embed(region, keep) once per region; damage(a, b) compares two embeddings of the same region and mask.
    keep = bool mask of the pixels that count (None = all); the others are filled with grey in both images.
    Regions larger than 512 px are scored at 512 x 512."""

    def __init__(self, device):
        import lpips
        import torch
        from transformers import AutoModel
        self.torch, self.device = torch, device
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").eval().to(device)
        self.lpips = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def embed(self, region, keep=None):
        torch = self.torch
        with torch.no_grad():
            if max(region.shape[:2]) > 512:
                region = shrink(region, 512)
                keep = None if keep is None else shrink(keep, 512)
            keep = np.ones(region.shape[:2], bool) if keep is None else keep
            filled = np.where(keep[..., None], region, GREY).astype(np.uint8)
            t = torch.from_numpy(np.ascontiguousarray(filled)).permute(2, 0, 1)[None].float().div(255).to(self.device)
            d = torch.nn.functional.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
            cls = self.dino(pixel_values=(d - self.mean) / self.std).last_hidden_state[:, 0]
            return {"t": t * 2 - 1, "cls": cls, "keep": torch.from_numpy(keep).to(self.device)}

    def damage(self, a, b):
        torch = self.torch
        with torch.no_grad():
            lp = self.lpips(a["t"], b["t"])[0, 0]
            return {"dino": 1 - torch.nn.functional.cosine_similarity(a["cls"], b["cls"]).item(),
                    "lpips": lp[a["keep"]].mean().item()}

    def score(self, chain, src, img):
        mask = edited_mask(chain)
        per = []
        for a in chain["anchors"]:
            x0, y0, x1, y1 = box_px(a["box_cxcywh"], PAD_ANCHOR)
            keep = ~mask[y0:y1, x0:x1]
            if keep.mean() >= MIN_KEEP:
                per.append(self.damage(self.embed(src[y0:y1, x0:x1], keep), self.embed(img[y0:y1, x0:x1], keep)))
        bg = self.damage(self.embed(src, ~mask), self.embed(img, ~mask))
        return {"anchor_dino": float(np.mean([p["dino"] for p in per])) if per else None, "n_anchors": len(per),
                "background_lpips": bg["lpips"], "background_frac": float(1 - mask.mean())}


def run_local(chains, pred, out, device):
    f = out / "local.jsonl"
    done = load_done(f)
    todo = [c for c in chains if c["id"] not in done]
    if not todo:
        return
    scorer = LocalScorer(device)
    for i, c in enumerate(todo, 1):
        row = scorer.score(c, load_1024(HERE / c["image"]), load_1024(turn_path(pred, c["id"], 10)))
        append(f, {"id": c["id"], **row})
        if i % 25 == 0 or i == len(todo):
            print(f"[local] {i}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- hps: Delta HPSv3, turn 1 -> turn 10

def run_hps(chains, pred, out, device, prompt="a photo"):
    f = out / "hps.jsonl"
    done = load_done(f)
    todo = [c for c in chains if c["id"] not in done]
    if not todo:
        return
    import torch
    from hpsv3 import HPSv3RewardInferencer
    inferencer = HPSv3RewardInferencer(device=device)
    for i, c in enumerate(todo, 1):
        paths = [str(turn_path(pred, c["id"], t)) for t in (1, 10)]
        with torch.inference_mode():  # hpsv3's reward() takes (image_paths, prompts); its README shows the reverse
            r1, r10 = (float(r[0]) for r in inferencer.reward(image_paths=paths, prompts=[prompt] * 2))
        append(f, {"id": c["id"], "hps_1": r1, "hps_10": r10, "delta_hps": r10 - r1})
        if i % 25 == 0 or i == len(todo):
            print(f"[hps] {i}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- kris: VLM judge with KRIS-Bench's prompts

# KRIS-Bench's prompts (utils/prompts.py @cf14752), byte for byte; Apache-2.0, see LICENSE and LICENSE-APACHE-2.0. PROMPT_QUALITY is sent as is (no .format(), as in
# KRIS-Bench, so its doubled braces reach the judge); the other two are filled with .format(instruct=...).
PROMPT_QUALITY = '\nYou are a professional digital artist and image evaluation specialist.\n\nYou will be given:\n- **Image A**: a single AI-generated image.\n\n## Objective:\nYour task is to **evaluate the perceptual quality** of the image, focusing on:\n- **Structural and semantic coherence**\n- **Natural appearance**\n- **Absence of generation artifacts**\n\nYou must **not penalize low resolution or moderate softness** unless it introduces semantic ambiguity or visually degrading effects.\n\n## Evaluation Scale (1 to 5):\nYou will assign a **quality_score** with the following rule:\n\n- **5 Excellent Quality**: All aspects are visually coherent, natural, and free from noticeable artifacts. Structure, layout, and textures are accurate and consistent.\n- **4 Minor Issues**: One small imperfection (e.g., slight texture blending, minor lighting inconsistency).\n- **3 Noticeable Artifacts**: One or two clear visual flaws or semantic problems (e.g., extra fingers, minor duplication, slight distortion).\n- **2 Structural Degradation**: Multiple distracting errors (e.g., melted hands, warped shapes, unreadable text).\n- **1 Severe Errors**: Major structural failures or hallucinations (e.g., broken anatomy, garbled symbols).\n\n## Guidance:\nCheck the following visual aspects and mark them as ✔ (satisfactory) or ✘ (problematic):\n- Structural coherence (e.g., correct anatomy, object shapes, legible text)\n- Naturalness (lighting, perspective, shadow logic)\n- Artifact-free (no duplication, ghosting, watermarks)\n- Texture fidelity (clothing, hair, surfaces not melted or corrupted)\n- Optional: Sharpness (only penalize if blur causes semantic loss)\n✔ The more checks, the higher the score.\n\nExample\n  "reasoning": "Structural coherence: ✔, Natural appearance: ✔, Artifacts: ✔, Texture fidelity: ✘ (fabric partially deformed).",\n  "quality_score": 4\n\n## Output Format:\nAfter evaluation, provide your score and concise reasoning using the following JSON format:\n{{\n"reasoning": XXX,\n"quality_score": X,\n}}\n'
PROMPT_CONSISTENCY = '\nYou are a professional digital artist and image evaluation specialist.\n\nYou will be given:\n1. **Image A**: the original image.\n2. **Image B**: an edited version of Image A.\n3. **Editing Instruction**: a directive describing the intended modification to Image A to produce Image B.\n\nYour Objective:\nYour task is to **evaluate the visual consistency between the original and edited images, focusing exclusively on elements that are NOT specified for change in the instruction**. That is, you should only consider whether all non-instructed details remain unchanged. Do **not** penalize or reward any changes that are explicitly required by the instruction.\n\n## Evaluation Scale (1 to 5):\nYou will assign a **consistency_score** according to the following rules:\n- **5 Perfect Consistency**: All non-instruction elements are completely unchanged and visually identical.\n- **4 Minor Inconsistency**: Only one very small, non-instruction detail is different (e.g., a tiny accessory, a subtle shadow, or a minor background artifact).\n- **3 Noticeable Inconsistency**: One clear non-instruction element is changed (e.g., a different hairstyle, a shifted object, or a visible background alteration).\n- **2 Significant Inconsistency**: Two or more non-instruction elements have been noticeably altered.\n- **1 Severe Inconsistency**: Most or all major non-instruction details are different (e.g., changed identity, gender, or overall scene layout).\n\n## Guidance:\n- First, **identify all elements that the instruction explicitly allows or requires to be changed**. Exclude these from your consistency check.\n- For all other elements (e.g., facial features, clothing, background, object positions, colors, lighting, scene composition, etc.), **compare Image B to Image A** and check if they remain visually identical.\n- If you observe any change in a non-instruction element, note it and consider its impact on the score.\n- If the instruction is vague or ambiguous, make a best-effort factual inference about which elements are intended to change, and treat all others as non-instruction elements.\n\n## Note:\n- **Do not penalize changes that are required by the instruction.**\n- **Do not reward or penalize the quality or correctness of the instructed change itself** (that is evaluated separately).\n- If the edited image introduces new artifacts, objects, or changes to non-instruction elements, this should lower the consistency score.\n\n## Input\n**Image A**\n**Image B**\n**Editing Instruction**: {instruct}\n## Output Format\nFirst, clearly explain your comparison process: list each major non-instruction element and state whether it is consistent (unchanged) or inconsistent (changed), with brief reasoning.\nThen, provide your evaluation in the following JSON format:\n{{\n"reasoning": **Compared to original image**, [list of non-instruction elements that changed or remained the same] **in the edited image**. \n"consistency_score": X\n}}\n'
PROMPT_INSTRUCTION = '\nYou are a professional digital artist and image evaluation specialist. You will have to evaluate the effectiveness of the AI-generated image(s) based on given rules. \n\nYou will be given:\n1. **Image A**: the original image.\n2. **Image B**: an edited version of Image A.\n3. **Editing Instruction**: a directive describing the intended modification to Image A to produce Image B.\n\nYour Objective:\nYour task is to **evaluate how the edited image faithfully fulfills the editing instruction**, focusing **exclusively on the presence and correctness of the specified changes**. \n\nYou must:\n**Identify detailed visual differences** between Image A and Image B **correctly and faithfully**.\nDetermine if those differences **match exactly what the editing instruction requests** \n **Not assess any unintended modifications beyond the instruction**; such evaluations fall under separate criteria (e.g., visual consistency).\n**Be careful**, an edit may introduce visual change without fulfilling the actual instruction (e.g., replacing the object instead of modifying it)\n\n## Reasoning:\nYou must follow these reasoning steps before scoring:\n**1. Detect Difference**: What has visually changed between Image A and Image B? (e.g., size, shape, color, position) In this step, you don\'t have to use information from the editing instruction.\n**2. Expected Visual Caption**: Write a factual description of how the edited image should look if the instruction were perfectly followed.\n**3. Instruction Match**: \nCompare the observed differences in **1** to the expected change in **2**:\n- Was the correct object modified (not replaced)?\n- Was the requested attribute (e.g., size, color, position) modified as intended?\n- Is the degree of modification accurate (e.g., “match size,” “slightly increase,” etc.)?\n**4. Decision**: Use the 1–5 scale to assign a final score.\n\n## Evaluation Scale (1 to 5):\nYou will assign an **instruction_score** with following rule:\n- **5 Perfect Compliance**: The edited image **precisely matches** the intended modification; all required changes are present and accurate. \n- **4 Minor Omission**: The core change is made, but **minor detail** is missing or slightly incorrect. \n- **3 Partial Compliance**: The main idea is present, but one or more required aspects are wrong or incomplete. \n- **2 Major Omission**: Most of the required changes are missing or poorly implemented. \n- **1 Non-Compliance**: The instruction is **not followed at all** or is **completely misinterpreted** \n\nExample: \nInstruction: Adjust the size of the apple to match the size of the watermelon\n{{\n  "instruction_score": 3,\n  "reasoning": "1. Detect Difference: In the original image, the apple is much smaller than the watermelon. In the edited image, the apple has been enlarged, but it is still noticeably smaller than the watermelon. 2. Expected Visual Caption: The apple should be resized so that it visually matches the watermelon in size—approximately the same height and overall volume. 3. Instruction Match: The instruction calls for a full size match between the apple and the watermelon. The edit increases the apple\'s size, which addresses the instruction partially, but the apple still falls short of matching the watermelon’s full size. The core concept is attempted, but not fully realized. 4. Decision: Because the size change was made but not to the full extent required, this counts as 3 partial compliance."\n}}\n\n## Input\n**Image A**\n**Image B**\n**Editing Instruction**: {instruct}\n## Output Format\nLook at the input again, provide the evaluation score and the explanation in the following JSON format:\n{{\n"instruction_score": X,\n"reasoning": 1. Detect Difference 2. Expected Visual Caption 3. Instruction Match 4. Decision\n}}\n'


def instruction_list(instructions):
    return "Apply these edits, in order: " + " ".join(f"{k}. {c}" for k, c in enumerate(instructions, 1))


def parse(reply, key):
    """KRIS-Bench's JSON path, then '"<key>_score": n', then '<key> score: n'. Their last fallback (the first digit
    1-5 anywhere in the reply) is not used: an unparsable reply is resent instead."""
    if not reply:
        return None
    m = re.search(r"\{[^{}]*" + key + r"_score[^{}]*\}", reply, re.DOTALL)
    if m:
        try:
            v = int(json.loads(m.group(0))[f"{key}_score"])
            if 1 <= v <= 5:
                return v
        except Exception:  # noqa: BLE001
            pass
    for pat in (rf'"{key}_score"\s*:\s*([1-5])\b', rf"{key}[_\s]*score\s*[:：]?\s*([1-5])\b"):
        m = re.search(pat, reply, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


class Judge:
    MAX_TOKENS, TIMEOUT_S, MAX_ATTEMPTS = 2000, 900, 5

    def __init__(self, url, model, api_key, vllm_no_thinking):
        import openai
        self.client = openai.OpenAI(base_url=url, api_key=api_key, timeout=self.TIMEOUT_S, max_retries=0)
        self.model = model
        self.extra = {"chat_template_kwargs": {"enable_thinking": False}} if vllm_no_thinking else None

    @staticmethod
    def _png(im):
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}

    def _call(self, content, attempt):
        for backoff in (10, 30, 90, None):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, max_tokens=self.MAX_TOKENS, messages=[{"role": "user", "content": content}],
                    temperature=0.0 if attempt == 0 else 0.7, extra_body=self.extra)
                return r.choices[0].message.content
            except Exception as e:  # noqa: BLE001
                print(f"[kris] call error {type(e).__name__}: {str(e)[:200]}", flush=True)
                if backoff is None:
                    return None
                time.sleep(backoff)

    def score(self, text, key, original=None, edited=None):
        """One user message: [prompt, ("This is the original image:", A,) "This is the edited image:", B]."""
        content = [{"type": "text", "text": text}]
        if original is not None:
            content += [{"type": "text", "text": "This is the original image:"}, self._png(original)]
        content += [{"type": "text", "text": "This is the edited image:"}, self._png(edited)]
        for attempt in range(self.MAX_ATTEMPTS):
            reply = self._call(content, attempt)
            v = parse(reply, key)
            if v is not None:
                return {"score": v, "attempts": attempt + 1, "reply": reply[-1500:]}
        return None


def run_kris(chains, pred, out, judge, workers):
    jobs = []
    for name in ("quality", "consistency", "instruction"):
        f = out / f"kris_{name}.jsonl"
        done = load_done(f)
        jobs += [(name, f, c) for c in chains if c["id"] not in done]
    print(f"[kris] {len(jobs)} judge calls", flush=True)
    failed = []

    def one(job):
        name, f, c = job
        b = Image.open(turn_path(pred, c["id"], 10)).convert("RGB")
        if name == "quality":
            r = judge.score(PROMPT_QUALITY, "quality", edited=b)
        else:
            a = Image.open(HERE / c["image"]).convert("RGB").resize(b.size)
            prompt, key = (PROMPT_CONSISTENCY, "consistency") if name == "consistency" else (PROMPT_INSTRUCTION, "instruction")
            r = judge.score(prompt.format(instruct=instruction_list(c["instructions"])), key, original=a, edited=b)
        if r is None:
            print(f"[kris] {name} {c['id']}: no parsable reply after {judge.MAX_ATTEMPTS} attempts", flush=True)
            with _lock:
                failed.append((name, c["id"]))
            return
        append(f, {"id": c["id"], **r})

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    print(f"[kris] done in {time.time() - t0:.0f} s; {len(failed)} unparsable (rerun to retry them)", flush=True)


# ---------------------------------------------------------------- summary

def per_chain(out: Path, ids: set) -> dict:
    """{metric: {id: value}} for every metric with results in `out`, over the chains in `ids` only (rows of other
    chains, e.g. from an older run of the benchmark, are ignored); anchor_dino leaves out chains without an anchor."""
    res = {}
    for key, (fname, field, _) in METRICS.items():
        rows = load_done(out / fname)
        vals = {cid: r[field] for cid, r in rows.items() if cid in ids and r.get(field) is not None}
        if vals:
            res[key] = vals
    return res


def summarize(out: Path, ids: set, compare: Path | None):
    n_chains = len(ids)
    mine = per_chain(out, ids)
    summary = {k: {"mean": float(np.mean(list(v.values()))), "chains": len(v)} for k, v in mine.items()}
    lines = [f"{'metric':<52} {'mean':>8} {'chains':>7}"]
    for k, (_, _, label) in METRICS.items():
        if k in summary:
            lines.append(f"{label:<52} {summary[k]['mean']:>8.3f} {summary[k]['chains']:>7}")
        if k == "delta_hps" and k in summary:  # the paper's column: absolute value of the mean change
            summary[k]["abs_mean"] = abs(summary[k]["mean"])
            lines.append(f"{'|Delta HPSv3| (paper Table 1) lower is better':<52} {summary[k]['abs_mean']:>8.3f} {summary[k]['chains']:>7}")
    if compare:
        other = per_chain(compare, ids)
        lines += ["", f"paired over chains: this run minus {compare} (+- standard error; * = more than 2 SE)"]
        for k, (_, _, label) in METRICS.items():
            if k not in mine or k not in other:
                continue
            both = sorted(set(mine[k]) & set(other[k]))
            if len(both) < 2:
                continue
            d = np.array([mine[k][i] - other[k][i] for i in both], dtype=float)
            se = d.std(ddof=1) / math.sqrt(len(d))
            star = "*" if abs(d.mean()) > 2 * se else ""
            summary[k]["vs_compare"] = {"diff": float(d.mean()), "se": float(se), "chains": len(both)}
            lines.append(f"{label:<52} {d.mean():>+8.3f} +- {se:.3f}{star}  ({len(both)} chains)")
            if k == "delta_hps":  # the leaderboard column; no SE (|mean| is not a per-chain quantity)
                da = abs(np.mean([mine[k][i] for i in both])) - abs(np.mean([other[k][i] for i in both]))
                summary[k]["vs_compare"]["abs_mean_diff"] = float(da)
                lines.append(f"{'|Delta HPSv3| (paper Table 1) lower is better':<52} {da:>+8.3f}           ({len(both)} chains)")
    incomplete = [k for k, v in summary.items() if k != "anchor_dino" and v["chains"] < n_chains]
    if incomplete:
        lines += ["", f"incomplete (fewer than {n_chains} chains): {', '.join(incomplete)}"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", type=Path, required=True, help="DIR/<id>/turn_01.png ... turn_10.png")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", default="local,hps,kris")
    ap.add_argument("--ids", help="comma list of chain ids to score (default: all 250)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--judge-url", default=os.environ.get("JUDGE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "judge"),
                    help="the served model name (vllm serve ... --served-model-name judge)")
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", "local-vllm"))
    ap.add_argument("--no-vllm-thinking-flag", action="store_true",
                    help="do not send chat_template_kwargs.enable_thinking=False (for servers that reject it)")
    ap.add_argument("--workers", type=int, default=16, help="concurrent judge requests")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--compare", type=Path, help="another --out dir to pair against")
    args = ap.parse_args(argv)

    chains = [json.loads(line) for line in open(HERE / "edival10.jsonl")]
    if args.ids:
        keep = set(args.ids.split(","))
        chains = [c for c in chains if c["id"] in keep]
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        missing = [c["id"] for c in chains if not (HERE / c["image"]).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} source photos missing under {HERE / 'images'} (run build_images.py)")
        metrics = args.metrics.split(",")
        need = (1, 10) if "hps" in metrics else (10,)
        ready = [c for c in chains if all(turn_path(args.pred, c["id"], t).exists() for t in need)]
        if len(ready) < len(chains):
            print(f"{len(chains) - len(ready)} chains lack turn_" + "/".join(f"{t:02d}" for t in need)
                  + f".png under {args.pred}; scoring the other {len(ready)}", flush=True)
        if "local" in metrics:
            run_local(ready, args.pred, args.out, args.device)
        if "hps" in metrics:
            run_hps(ready, args.pred, args.out, args.device)
        if "kris" in metrics:
            judge = Judge(args.judge_url, args.judge_model, args.judge_api_key, not args.no_vllm_thinking_flag)
            run_kris(ready, args.pred, args.out, judge, args.workers)
    summarize(args.out, {c["id"] for c in chains}, args.compare)
    return 0


if __name__ == "__main__":
    sys.exit(main())
