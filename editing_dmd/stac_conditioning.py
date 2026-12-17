"""Step-aware critic (STAC) conditioning for the fake score, after "A Better Critic Matters for Distribution
Matching Distillation" (Wu et al., arXiv 2610.42135, Sec. 3.2 / App. F.3 "Implementation of step tokens").

Their mechanism, per condition: the scalar is mapped to a 256-dim sinusoidal embedding, projected to the context
dimension D by a two-layer SiLU MLP, and that ONE vector offsets each of N learnable tokens,

    t_n = e_n + MLP(sinusoidal(value)),   n = 1..N   (N = 4 for SDXL / FLUX.2),

which are appended to the critic's text (conditioning) sequence. Only the critic (fake score) gets them: the real
score (teacher) and the generator are untouched. The paper trains these parameters at a multiple of the critic
learning rate (20x for FLUX.2) and initializes them randomly (no zero-init).

Here there are two independent conditions, each with its own tokens + MLP (no parameter sharing):
  * "gen_step": the generator's schedule level r_k of the rollout's exit step (sigma_t * 1000, as the paper feeds
    r_k on the 0..1000 timestep scale) -- which of the generator's few steps produced the sample.
  * "edit":     the 1-based editing iteration e of the rollout.
Tokens go in the transformer's input text space (`config.joint_attention_dim`: 12288 for
FLUX.2 Klein 9B; Bria Fibo 2.0: one 7680-dim vector in each of its 6 Qwen3-VL layer bundles, append_stac_tokens_fibo),
BEFORE its context embedder, exactly where real text tokens enter; text RoPE ids are extended along
the sequence axis ((L, 4) or (B, L, 4)). The FLUX.2 transformer takes no text attention mask (it attends
to the padded window too), so appended tokens are attended like any other text token.
"""
from __future__ import annotations

import math

import torch
from torch import nn

CONDITIONS = ("gen_step", "edit")
SINUSOIDAL_DIM = 256
TOKEN_INIT_STD = 0.02  # the paper says "randomly initialized" without a scale; 0.02 is the usual token-embedding std


def sinusoidal_embedding(value: torch.Tensor, dim: int = SINUSOIDAL_DIM, max_period: float = 10000.0) -> torch.Tensor:
    """DiT / FLUX `Timesteps` sinusoid ([cos, sin], flip_sin_to_cos=True, shift 0) of a scalar -> (dim,)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=value.device) / half)
    args = value.float().reshape(()) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)])


class StepTokens(nn.Module):
    """N learnable tokens offset by MLP(sinusoidal(value)) -- one STAC condition."""

    def __init__(self, num_tokens: int, context_dim: int, hidden_dim: int):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(num_tokens, context_dim) * TOKEN_INIT_STD)
        self.mlp = nn.Sequential(nn.Linear(SINUSOIDAL_DIM, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, context_dim))

    def forward(self, value: float) -> torch.Tensor:
        p = self.tokens
        emb = sinusoidal_embedding(torch.tensor(float(value), device=p.device)).to(p.dtype)
        return p + self.mlp(emb)[None, :]  # (N, D)


class STACConditioner(nn.Module):
    def __init__(self, conditions, num_tokens: int, context_dim: int, hidden_dim: int):
        super().__init__()
        unknown = set(conditions) - set(CONDITIONS)
        if unknown or not conditions or len(set(conditions)) != len(conditions):
            raise ValueError(f"STAC conditions must be distinct values of {CONDITIONS}, got {conditions!r}")
        self.conditions = tuple(conditions)  # fixed token order in the sequence
        self.num_tokens = num_tokens
        self.blocks = nn.ModuleDict({c: StepTokens(num_tokens, context_dim, hidden_dim) for c in self.conditions})

    def forward(self, values: dict) -> torch.Tensor:
        if set(values) != set(self.conditions):
            raise ValueError(f"STAC needs exactly {self.conditions}, got {sorted(values)}")
        return torch.cat([self.blocks[c](values[c]) for c in self.conditions], dim=0)  # (len(conditions) * N, D)


def attach_stac(transformer, conditions, *, num_tokens: int = 4, hidden_dim: int | None = None) -> STACConditioner:
    """Register `transformer.stac_conditioner` (trainable, transformer's device/dtype). Call BEFORE make_optimizers."""
    if getattr(transformer, "stac_conditioner", None) is not None:
        raise ValueError("STAC conditioner already attached")
    cfg = transformer.config
    if hasattr(cfg, "cap_feat_dim"):  # Bria Fibo 2.0: every text token carries 1 + len(injection_layer_ids) bundles
        bundles = 1 + len(cfg.injection_layer_ids)
        context_dim = bundles * cfg.cap_feat_dim  # one STAC token = its vector in EVERY bundle (6 x 7680)
        hidden_dim = hidden_dim or cfg.dim
    else:
        bundles = None
        context_dim = cfg.joint_attention_dim
        hidden_dim = hidden_dim or getattr(transformer, "inner_dim", None) or cfg.num_attention_heads * cfg.attention_head_dim
    module = STACConditioner(conditions, num_tokens, context_dim, hidden_dim)
    p = next(transformer.parameters())
    module.to(device=p.device, dtype=p.dtype).requires_grad_(True)
    transformer.add_module("stac_conditioner", module)
    transformer.stac_bundles = bundles
    return module


def append_stac_tokens(transformer, prompt_embeds: torch.Tensor, text_ids: torch.Tensor, values):
    """prompt_embeds (B, L, D) and text_ids (L, 4) or (B, L, 4) -> with the STAC tokens appended (L + n). Identity when the
    transformer has no conditioner (real score, plain fake) and `values` is None."""
    module = getattr(transformer, "stac_conditioner", None)
    if module is None:
        if values is not None:
            raise ValueError("STAC values given but the transformer has no stac_conditioner")
        return prompt_embeds, text_ids
    if values is None:
        raise ValueError("this fake score is STAC-conditioned: pass its condition values")
    tokens = module(values).to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
    embeds = torch.cat([prompt_embeds, tokens[None].expand(prompt_embeds.shape[0], -1, -1)], dim=1)
    # text RoPE ids: (t, h, w, l) = (0, 0, 0, position); continue the l axis past the prompt window
    batched = text_ids.dim() == 3
    ids = text_ids if batched else text_ids[None]
    n, start = tokens.shape[0], ids.shape[1]
    arange = torch.arange(start, dtype=ids.dtype, device=ids.device)
    if not torch.equal(ids[..., -1], arange.expand(ids.shape[0], -1)) or bool(ids[..., :-1].any()):
        raise ValueError("unexpected text ids layout (expected (0, 0, 0, l), l = 0..L-1)")
    extra = torch.zeros(ids.shape[0], n, ids.shape[2], dtype=ids.dtype, device=ids.device)
    extra[..., -1] = torch.arange(start, start + n, dtype=ids.dtype, device=ids.device)
    out = torch.cat([ids, extra], dim=1)
    return embeds, (out if batched else out[0])


def append_stac_tokens_fibo(transformer, prompt_embeds: torch.Tensor, prompt_mask, values):
    """Bria Fibo 2.0: prompt_embeds (B, K, L, D) -- K = 6 layer bundles of D = 7680 (bundle 0 feeds the Perceiver that
    makes the gist tokens, bundles 1-5 the cross-attention of the 5 injection blocks) -- and its padding mask (B, L)
    or None -> both with the STAC tokens appended along L. Each STAC token is one (K, D) vector, i.e. it is a text token
    in every bundle, exactly like the prompt's own tokens. The text has no position ids (cross-attention only), so
    nothing else changes; the Perceiver's gist count may move up one step for the 8 extra tokens, as for any slightly
    longer prompt. Identity without a conditioner and `values` None."""
    module = getattr(transformer, "stac_conditioner", None)
    if module is None:
        if values is not None:
            raise ValueError("STAC values given but the transformer has no stac_conditioner")
        return prompt_embeds, prompt_mask
    if values is None:
        raise ValueError("this fake score is STAC-conditioned: pass its condition values")
    b, k, _, d = prompt_embeds.shape
    if transformer.stac_bundles != k:
        raise ValueError(f"STAC was built for {transformer.stac_bundles} bundles, prompt has {k}")
    tokens = module(values).to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)  # (n, K * D)
    n = tokens.shape[0]
    tokens = tokens.view(n, k, d).permute(1, 0, 2)  # (K, n, D)
    embeds = torch.cat([prompt_embeds, tokens[None].expand(b, -1, -1, -1)], dim=2)
    if prompt_mask is not None:
        prompt_mask = torch.cat([prompt_mask, prompt_mask.new_ones(b, n)], dim=1)
    return embeds, prompt_mask


def stac_values(entry) -> dict:
    """The rollout entry's condition values: generator schedule level r_k = sigma_t * 1000, and the edit index."""
    return {"gen_step": float(entry.sigma_t) * 1000.0, "edit": float(entry.e)}


def fake_score_stac_kwargs(pipe, entry) -> dict:
    module = getattr(pipe.transformer, "stac_conditioner", None)
    if module is None:
        return {}
    v = stac_values(entry)
    return {"stac": {c: v[c] for c in module.conditions}}


def stac_parameter_names(transformer) -> set[str]:
    return {n for n, _ in transformer.named_parameters() if n.startswith("stac_conditioner.")}
