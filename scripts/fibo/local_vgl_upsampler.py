"""Local, batched bria_vgl upsampler: the exact Thales Caption/Refine prompts
that bria_vgl sends to Gemini, run on a local Hugging Face VLM (default
Qwen/Qwen3.5-9B) instead.

Everything except generation is bria_vgl's own code, so prompts are
byte-identical to the Gemini route:

  payload.to_request()        -> prompt directory, context, temperature, images
  prompting.render_prompts()  -> system + user prompt text
  utils.images.to_base64_jpeg -> the same ~0.26 MP JPEG Gemini receives
  payload.parse()             -> drop empty values, validate as ThalesVGL

Differences from the Gemini route, by necessity: no server-side JSON-schema
constrained decoding (the schema is still in the prompt; unparseable replies
are retried), and thinking is off (`enable_thinking=False`; bria_vgl asks
Gemini for minimal thinking). Decoding is seeded sampling at the request's own
temperature (0.2), top_p 0.95. A Refine reply identical to its input (a
dropped edit) is retried with new seeds and reported if it persists.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path

import torch
from bria_vgl.dialects.thales import Caption, Refine
from bria_vgl.dialects.thales.model import ThalesVGL
from bria_vgl.prompting import render_prompts
from bria_vgl.utils.images import to_base64_jpeg
from PIL import Image
from vgl_checks import dropped_objects

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _gemini_view(image: Image.Image) -> Image.Image:
    """The exact pixels bria_vgl ships to Gemini: RGB, <=0.26 MP, JPEG round trip."""
    return Image.open(io.BytesIO(base64.b64decode(to_base64_jpeg(image)))).convert("RGB")


def _extract_json(text: str) -> str:
    text = _THINK.sub("", text).strip()
    text = _FENCE.sub("", text).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start >= 0 and end > start else text


class LocalVGL:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "cuda", max_new_tokens: int = 8192):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from editing_dmd import qwen_vision_fastpath  # torch 2.9 bf16 Conv3d fallback is ~10 s/image

        qwen_vision_fastpath.apply()

        self.processor = AutoProcessor.from_pretrained(model_id)
        tok = self.processor.tokenizer
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
        self.max_new_tokens = max_new_tokens

    @staticmethod
    def _messages(payload):
        request = payload.to_request()
        system, user = render_prompts(request.prompts, request.context)
        content = [{"type": "text", "text": user}]
        images = [_gemini_view(im) for im in request.images]
        content += [{"type": "image", "image": im} for im in images]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
        return msgs, images, request.temperature

    @torch.inference_mode()
    def _generate(self, batch, seed: int) -> list[str]:
        tok = self.processor.tokenizer
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for m, _, _ in batch
        ]
        images = [im for _, ims, _ in batch for im in ims]
        inputs = self.processor(text=texts, images=images or None, padding=True, return_tensors="pt").to(self.model.device)
        temperature = batch[0][2] or 0.2
        torch.manual_seed(seed)
        out = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95,
            pad_token_id=tok.pad_token_id,
        )
        return tok.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def _run(self, payloads, *, inputs=None, instructions=None, retries: int = 4):
        """Generate, parse and check each payload, retrying failures.

        Without Gemini's server-side schema enforcement, failures are repaired
        by feeding the model its own reply plus the problem as a follow-up turn:
          * unparseable / schema-invalid JSON (e.g. a missing `relationship`);
          * (refine) objects silently dropped by an edit that removes nothing:
            Qwen treats ~5 objects as a cap and swaps a minor one out for an
            added one (36 of 40 drops in the first train run).
        A reply identical to its input (edit not applied) is resampled. After
        the retries, the last parseable reply is kept and reported.
        """
        batch = [self._messages(p) for p in payloads]
        current = list(batch)  # per-item messages; a repair turn may be appended
        results: list[dict | None] = [None] * len(batch)
        pending, unapplied = list(range(len(batch))), set()

        def follow_up(i, reply, text):
            msgs, images, temp = batch[i]
            current[i] = (
                msgs + [
                    {"role": "assistant", "content": [{"type": "text", "text": reply}]},
                    {"role": "user", "content": [{"type": "text", "text": text}]},
                ],
                images, temp,
            )

        for attempt in range(retries + 1):
            if not pending:
                break
            replies = self._generate([current[i] for i in pending], seed=attempt)
            still = []
            for i, reply in zip(pending, replies):
                try:
                    vgl = payloads[i].parse(_extract_json(reply)).model_dump(exclude_none=True)
                except Exception as err:
                    follow_up(i, reply, (
                        f"Your JSON failed schema validation:\n{str(err)[:1500]}\n"
                        "Return the complete corrected JSON object only, with every required field filled in."
                    ))
                    still.append(i)
                    continue
                vgl.pop("edit_instruction", None)
                results[i] = vgl
                if inputs is not None and vgl == inputs[i]:
                    current[i] = batch[i]
                    unapplied.add(i)
                    still.append(i)
                    continue
                unapplied.discard(i)
                lost = dropped_objects(inputs[i], vgl, instructions[i]) if inputs is not None else []
                if lost:
                    names = "\n".join(f"- {o.get('description', '')[:200]}" for o in lost)
                    follow_up(i, reply, (
                        "Your JSON dropped these objects from the input, but the edit instruction does not "
                        f"remove them:\n{names}\n"
                        "Keep every existing object (there is no limit on the number of objects) and change only "
                        "what the instruction requires. Return the complete corrected JSON object only."
                    ))
                    still.append(i)
            pending = still
        return results, sorted(unapplied)

    def caption(self, images: list[Image.Image]) -> list[dict | None]:
        return self._run([Caption(image=im.convert("RGB")) for im in images])[0]

    def refine(self, pairs: list[tuple[dict, str]]) -> tuple[list[dict | None], list[int]]:
        payloads = [Refine(prompt=c, input_vgl=ThalesVGL.model_validate(v)) for v, c in pairs]
        return self._run(payloads, inputs=[v for v, _ in pairs], instructions=[c for _, c in pairs])
