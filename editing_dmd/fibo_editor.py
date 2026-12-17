"""Fibo 2.0 (`BriaFibo2Pipeline`) backend for the Editing-DMD rollout and score calls.

Drop-in counterpart of the Klein-specific pieces of `editing_dmd.klein_editor`
and `editing_dmd.score_wrapper`; those modules dispatch here when handed a
`BriaFibo2Pipeline` (see `is_fibo_pipe`), so the self-forcing rollout, DMD
loss, fake-score loss, LoRA and training loop are shared unchanged.

Grounded against diffusers==0.42.1 `pipelines/bria_fibo2/pipeline_bria_fibo2.py`
and `models/transformers/transformer_bria_fibo2.py` (read directly). The
differences from Klein that matter here:

* Latents are SPATIAL `(B, 32, H/8, W/8)` float32 tensors in the VAE's
  BatchNorm-normalized space; the transformer patchifies internally. Reference
  images go in as `context_latents=[...]` in the SAME space (verified:
  `prepare_image_latents` patchify -> normalize -> unpatchify), so a previous
  edit's raw output latent is a valid next reference with no VAE roundtrip,
  exactly as for Klein. There are no position-id tensors to build.

* The text encoder (Qwen3-VL) ALSO sees the image being edited, as pixels, and
  that is part of the prompt embedding. For edit 1 that is I_0's crop; for edit
  e > 1 it is the previous edit's output, which is decoded to pixels under
  no_grad for Qwen ONLY. The latent reference path stays roundtrip-free; the
  decode is the one unavoidable extra cost of this model family.

* Prompts are VGL JSON. Edit prompts are `{"structured_caption": <VGL of the
  result>, "edit_instruction": <text>}`; `encode_prompt(prompt, image=[...])`
  wraps that into Fibo's training format itself. A plain string is accepted as
  an instruction-only edit. Captions with `text_render` text get the rendered
  text images Fibo was trained with (fonts from the model repo).

* CFG (score side only, as for Klein): the negative pass uses the pipeline's
  `DEFAULT_NEGATIVE_PROMPT` (the empty structured caption) encoded WITHOUT the
  edit images, while `context_latents` still carry I_0 -- the pipeline's own
  edit-mode CFG.

* Timestep schedule: the pipeline's `calculate_shift` mu on the patch-token
  count with `linspace(1, 1/N, N)` sigmas; transformer timestep = t / 1000.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import PIL.Image
import torch

FIBO_LORA_TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"]


_FASTPATH_APPLIED = False


def is_fibo_pipe(pipe) -> bool:
    """True for a Fibo 2.0 pipeline. Every Fibo code path dispatches through
    here first, so this also installs the Qwen-VL patch-embedding fast path
    (`qwen_vision_fastpath`: the torch 2.9 bf16 Conv3d fallback made each
    prompt encode ~10 s)."""
    global _FASTPATH_APPLIED
    is_fibo = type(pipe).__name__ == "BriaFibo2Pipeline"
    if is_fibo and not _FASTPATH_APPLIED:
        from editing_dmd import qwen_vision_fastpath

        qwen_vision_fastpath.apply()
        _FASTPATH_APPLIED = True
    return is_fibo


def _module():
    from diffusers.pipelines.bria_fibo2 import pipeline_bria_fibo2

    return pipeline_bria_fibo2


# --------------------------------------------------------------------------- images


def default_size(pipe, image: PIL.Image.Image) -> tuple[int, int]:
    """(height, width) the pipeline picks for an edit of `image` (about 1 MP)."""
    area = (pipe.default_sample_size * pipe.vae_scale_factor) ** 2
    width, height = pipe.image_processor.get_image_size(image.width / image.height, area=area)
    return height, width


def preprocess_reference(pipe, image: PIL.Image.Image, height: int, width: int):
    """VAE input tensor and Qwen3-VL's PIL copy of `image`, exactly as `__call__` makes them."""
    area = (pipe.default_sample_size * pipe.vae_scale_factor) ** 2
    vae_images, qwen_images = pipe.image_processor.preprocess(
        image.convert("RGB"), height=height, width=width, area=area,
        text_encoder_image_size=pipe.text_encoder_image_size,
    )
    return vae_images[0], qwen_images[0]


def encode_reference_latents(pipe, vae_image: torch.Tensor) -> torch.Tensor:
    device = pipe._execution_device
    return pipe.prepare_image_latents([vae_image], 1, device, pipe.transformer.dtype)[0]


def qwen_image_from_latents(pipe, latents: torch.Tensor) -> PIL.Image.Image:
    image = decode_latents_to_pil(pipe, latents)
    image.thumbnail((pipe.text_encoder_image_size, pipe.text_encoder_image_size))
    return image


@torch.no_grad()
def decode_latents_to_pil(pipe, latents: torch.Tensor) -> PIL.Image.Image:
    """`__call__` step 7: undo BatchNorm normalization, VAE-decode."""
    latents = pipe._patchify_latents(latents.float())
    mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
    scale = (1 / torch.sqrt(pipe.vae.bn.running_var + pipe.vae.config.batch_norm_eps)).view(1, -1, 1, 1)
    latents = latents / scale.to(latents.device, latents.dtype) + mean
    latents = pipe._unpatchify_latents(latents)
    image = pipe.vae.decode(latents.to(pipe.vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


# --------------------------------------------------------------------------- prompts


def _fonts(pipe) -> list:
    """Fallback fonts for rendering caption text, as the pipeline's training drew them."""
    fonts = getattr(pipe, "_editing_dmd_fonts", None)
    if fonts is None:
        from huggingface_hub import hf_hub_download

        repo = pipe.config._name_or_path
        fonts = []
        for name in ("Aileron-Regular.otf", "DejaVuSans.ttf"):
            try:
                fonts.append(_module().load_font(hf_hub_download(repo, name, subfolder="fonts")))
            except Exception:  # local path or missing font: Pillow's built-in font only
                pass
        pipe._editing_dmd_fonts = fonts
    return fonts


def _text_images(pipe, prompt: str) -> list[PIL.Image.Image]:
    caption, _ = pipe._parse_prompt(prompt)
    entries = (caption.get("text_render") or []) if isinstance(caption, dict) else []
    texts = [e["text"] for e in entries if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"]]
    if not texts:
        return []
    fonts = _fonts(pipe)
    return [_module().draw_text_image(text, fonts) for text in texts]


@torch.no_grad()
def encode_edit_prompt(pipe, prompt: str, qwen_image: PIL.Image.Image):
    """(prompt_embeds, mask_or_None) for an edit prompt with the image being edited."""
    text_images = _text_images(pipe, prompt) or None
    return pipe.encode_prompt(
        prompt, image=[qwen_image], device=pipe._execution_device, text_images=text_images,
    )


@torch.no_grad()
def encode_negative_prompt(pipe):
    return pipe.encode_prompt(_module().DEFAULT_NEGATIVE_PROMPT, device=pipe._execution_device)


def score_prompt_from_history(h_e: list[str]) -> str:
    """Score text for Fibo. Aggregated VGL manifests give one JSON prompt per edit,
    used verbatim (the Klein sentence join would corrupt the JSON). Plain-text
    histories fall back to the Klein join, as an instruction-only edit prompt."""
    if not h_e:
        raise ValueError("h_e must contain at least one instruction")
    if len(h_e) == 1:
        return h_e[0]
    if any(h.lstrip().startswith("{") for h in h_e):
        raise ValueError(
            "Fibo VGL score prompts need --score-prompt-mode aggregated (one JSON prompt per edit); "
            "got a multi-entry history containing JSON"
        )
    return ". ".join(h.strip().rstrip(".") for h in h_e) + "."


# --------------------------------------------------------------------------- schedule / step


def timesteps_for(pipe, latents: torch.Tensor, num_inference_steps: int):
    mod = _module()
    patch = pipe.transformer.config.patch_size
    seq_len = (latents.shape[2] // patch) * (latents.shape[3] // patch)
    cfg = pipe.scheduler.config
    mu = mod.calculate_shift(seq_len, cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift)
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    timesteps, _ = mod.retrieve_timesteps(
        pipe.scheduler, num_inference_steps, pipe._execution_device, sigmas=sigmas, mu=mu,
    )
    pipe.scheduler.set_begin_index(0)
    return timesteps


def fibo_transformer_step(
    pipe,
    latents: torch.Tensor,
    t: torch.Tensor,
    context_latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: torch.Tensor | None,
) -> torch.Tensor:
    """One velocity prediction, mirroring `__call__`'s loop body. Grad-neutral."""
    timestep = t.expand(latents.shape[0]).to(torch.float32) / 1000
    return pipe.transformer(
        hidden_states=latents.to(pipe.transformer.dtype),
        timestep=timestep,
        encoder_hidden_states=prompt_embeds,
        encoder_attention_mask=prompt_embeds_mask,
        context_latents=[context_latents],
        return_dict=False,
    )[0].float()


# --------------------------------------------------------------------------- generator edit setup


@torch.no_grad()
def prepare_edit_inputs(
    pipe,
    instruction: str,
    *,
    reference_image=None,
    reference_state=None,
    height=None,
    width=None,
    num_inference_steps: int = 4,
    generator=None,
):
    """Fibo version of `klein_editor._prepare_edit_inputs`, returning the same
    `_EditSetup` shape: `ref_tokens` holds the context latents, `text_ids`
    the prompt mask, and `ref_ids`/`latent_ids` are unused (None)."""
    from editing_dmd.klein_editor import _EditSetup

    if (reference_image is None) == (reference_state is None):
        raise ValueError("pass exactly one of reference_image / reference_state")
    device = pipe._execution_device

    if reference_state is not None:
        if height is None or width is None:
            raise ValueError("height/width must be carried forward when using reference_state")
        ref = reference_state.latents
        qwen_image = qwen_image_from_latents(pipe, ref)
    else:
        if height is None or width is None:
            height, width = default_size(pipe, reference_image)
        vae_image, qwen_image = preprocess_reference(pipe, reference_image, height, width)
        ref = encode_reference_latents(pipe, vae_image)

    prompt_embeds, prompt_mask = encode_edit_prompt(pipe, instruction, qwen_image)

    latents = pipe.prepare_latents(1, pipe.transformer.config.in_channels, height, width, device, generator)
    timesteps = timesteps_for(pipe, latents, num_inference_steps)

    return _EditSetup(
        prompt_embeds=prompt_embeds,
        text_ids=prompt_mask,
        ref_tokens=ref.to(pipe.transformer.dtype),
        ref_ids=None,
        latents=latents,
        latent_ids=None,
        spatial_shape=tuple(latents.shape[1:]),
        timesteps=timesteps,
        joint_attention_kwargs=None,
    )


def pixel_size(pipe, spatial_shape) -> tuple[int, int]:
    _, h, w = spatial_shape
    return h * pipe.vae_scale_factor, w * pipe.vae_scale_factor


# --------------------------------------------------------------------------- score setup


@dataclass
class FiboScoreSetup:
    prompt_embeds: torch.Tensor
    prompt_mask: torch.Tensor | None
    context_latents: torch.Tensor
    cumulative_prompt: str
    negative_prompt_embeds: torch.Tensor | None = None
    negative_prompt_mask: torch.Tensor | None = None


@torch.no_grad()
def prepare_score_inputs(pipe, I_0, h_e, x_tau, *, encode_negative_prompt_too: bool) -> FiboScoreSetup:
    """Score conditioning: I_0 as context latents and as Qwen's image, plus the
    (aggregated) VGL target prompt -- section 7's `score(x | I_0, h_e)`."""
    height, width = x_tau.shape[2] * pipe.vae_scale_factor, x_tau.shape[3] * pipe.vae_scale_factor
    vae_image, qwen_image = preprocess_reference(pipe, I_0, height, width)
    context = encode_reference_latents(pipe, vae_image)
    prompt = score_prompt_from_history(h_e)
    embeds, mask = encode_edit_prompt(pipe, prompt, qwen_image)
    setup = FiboScoreSetup(embeds, mask, context, prompt)
    if encode_negative_prompt_too:
        setup.negative_prompt_embeds, setup.negative_prompt_mask = encode_negative_prompt(pipe)
    return setup
