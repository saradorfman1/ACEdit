"""CPU tests for the fake score's step-aware critic tokens (`editing_dmd.stac_conditioning`),
which every paper model trained with (`--fake-stac-conditions gen_step edit`): token and RoPE-id
layout for FLUX.2 Klein and Fibo 2.0, the condition values a rollout entry yields, the optimizer
group, gradient ownership, and the checkpoint round trip.

Run with: python -m pytest scripts/tests/test_stac_conditioning.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from editing_dmd import stac_conditioning as stac  # noqa: E402
from editing_dmd.checkpointing import load_checkpoint, save_checkpoint  # noqa: E402
from editing_dmd.dmd_loss import compute_dmd_loss  # noqa: E402
from editing_dmd.fake_score_loss import compute_fake_score_loss  # noqa: E402
from editing_dmd.training_step import make_optimizers  # noqa: E402
from test_self_forcing_rollout import _tiny_image  # noqa: E402
from test_training_step import _build_trio  # noqa: E402

INSTRUCTIONS = ["Make the shirt red.", "Add a hat."]


def _klein_ids(batch: int | None, length: int) -> torch.Tensor:
    ids = torch.zeros(length, 4, dtype=torch.long)
    ids[:, -1] = torch.arange(length)
    return ids if batch is None else ids[None].expand(batch, -1, -1).clone()


def _with_stac(transformer, conditions=("gen_step", "edit"), num_tokens=2):
    return stac.attach_stac(transformer, list(conditions), num_tokens=num_tokens)


def test_conditioner_validates_conditions_and_orders_tokens():
    for bad in ([], ["edit", "edit"], ["step"]):
        with pytest.raises(ValueError):
            stac.STACConditioner(bad, 2, 8, 16)
    module = stac.STACConditioner(["edit", "gen_step"], 3, 8, 16)
    with pytest.raises(ValueError, match="exactly"):
        module({"edit": 1.0})
    out = module({"edit": 2.0, "gen_step": 750.0})
    assert out.shape == (6, 8)
    assert torch.equal(out[:3], module.blocks["edit"](2.0)), "token order must follow the given conditions"
    assert not torch.equal(module.blocks["edit"](1.0), module.blocks["edit"](2.0)), "the value must move the tokens"


@pytest.mark.parametrize("batch", [None, 2])
def test_klein_tokens_extend_the_text_sequence_and_its_rope_ids(batch):
    _, fake, _ = _build_trio()
    module = _with_stac(fake.transformer)
    b, length, dim = 2, 5, fake.transformer.config.joint_attention_dim
    embeds = torch.randn(b, length, dim)
    values = {"gen_step": 1000.0, "edit": 3.0}
    out, ids = stac.append_stac_tokens(fake.transformer, embeds, _klein_ids(batch, length), values)
    n = 2 * module.num_tokens
    assert out.shape == (b, length + n, dim)
    assert torch.equal(out[:, :length], embeds)
    assert torch.allclose(out[0, length:], module(values).to(out.dtype))
    flat = ids if batch is None else ids[0]
    assert flat.shape == (length + n, 4)
    assert torch.equal(flat[:, -1], torch.arange(length + n)) and not flat[:, :-1].any()
    with pytest.raises(ValueError, match="layout"):
        stac.append_stac_tokens(fake.transformer, embeds, _klein_ids(batch, length).flip(-2), values)


def test_no_conditioner_is_identity_and_values_without_one_are_refused():
    _, fake, real = _build_trio()
    embeds, ids = torch.randn(1, 4, 8), _klein_ids(None, 4)
    assert stac.append_stac_tokens(real.transformer, embeds, ids, None) == (embeds, ids)
    with pytest.raises(ValueError, match="no stac_conditioner"):
        stac.append_stac_tokens(real.transformer, embeds, ids, {"gen_step": 1.0, "edit": 1.0})
    _with_stac(fake.transformer)
    with pytest.raises(ValueError, match="condition values"):
        stac.append_stac_tokens(fake.transformer, embeds, ids, None)
    with pytest.raises(ValueError, match="already attached"):
        _with_stac(fake.transformer)


def test_fibo_tokens_are_one_vector_per_bundle_and_extend_the_mask():
    bundles, dim = 3, 4
    transformer = torch.nn.Module()
    transformer.config = SimpleNamespace(cap_feat_dim=dim, injection_layer_ids=[1, 2], dim=16)
    transformer.anchor = torch.nn.Parameter(torch.zeros(1))  # attach_stac reads device/dtype from a parameter
    module = stac.attach_stac(transformer, ["gen_step", "edit"], num_tokens=2)
    assert transformer.stac_bundles == bundles
    embeds, mask = torch.randn(2, bundles, 5, dim), torch.ones(2, 5, dtype=torch.long)
    mask[1, 3:] = 0
    values = {"gen_step": 500.0, "edit": 1.0}
    out, out_mask = stac.append_stac_tokens_fibo(transformer, embeds, mask, values)
    assert out.shape == (2, bundles, 9, dim) and torch.equal(out[:, :, :5], embeds)
    tokens = module(values).view(4, bundles, dim)
    for k in range(bundles):
        assert torch.allclose(out[0, k, 5:], tokens[:, k])
    assert torch.equal(out_mask[:, :5], mask) and bool(out_mask[:, 5:].all())
    assert stac.append_stac_tokens_fibo(transformer, embeds, None, values)[1] is None
    with pytest.raises(ValueError, match="bundles"):
        stac.append_stac_tokens_fibo(transformer, torch.randn(1, 2, 5, dim), None, values)


def test_entry_values_are_the_exit_sigma_on_the_timestep_scale_and_the_edit_index():
    _, fake, real = _build_trio()
    entry = SimpleNamespace(sigma_t=torch.tensor(0.75), e=3)
    assert stac.fake_score_stac_kwargs(real, entry) == {}
    _with_stac(fake.transformer, conditions=("edit", "gen_step"))
    assert stac.fake_score_stac_kwargs(fake, entry) == {"stac": {"edit": 3.0, "gen_step": 750.0}}


def test_stac_trains_in_its_own_group_at_the_multiplied_lr_and_only_on_the_fake_score():
    gen, fake, real = _build_trio()
    before = {name: sum(p.numel() for p in pipe.transformer.parameters()) for name, pipe in (("gen", gen), ("real", real))}
    module = _with_stac(fake.transformer)
    gen_opt, fake_opt = make_optimizers(gen, fake, generator_lr=1e-3, fake_score_lr=8e-6, fake_stac_lr_mult=10.0)
    assert [g["lr"] for g in fake_opt.param_groups] == [8e-6, pytest.approx(8e-5)]
    assert {id(p) for p in fake_opt.param_groups[1]["params"]} == {id(p) for p in module.parameters()}
    assert not {id(p) for p in module.parameters()} & {id(p) for p in fake_opt.param_groups[0]["params"]}
    assert before == {name: sum(p.numel() for p in pipe.transformer.parameters()) for name, pipe in (("gen", gen), ("real", real))}
    assert not any(n.startswith("stac_conditioner.") for n, _ in gen.transformer.named_parameters())


def _real_text_ids(pipe):
    """The stub's `encode_prompt` returns all-zero text ids; give it Flux2KleinPipeline's
    `_prepare_text_ids` layout (0, 0, 0, l), which `append_stac_tokens` checks."""
    encode = pipe.encode_prompt

    def encode_prompt(*args, **kwargs):
        embeds, ids = encode(*args, **kwargs)
        return embeds, _klein_ids(ids.shape[0], ids.shape[1])

    pipe.encode_prompt = encode_prompt


def test_fake_score_loss_trains_the_tokens_and_the_dmd_loss_does_not():
    gen, fake, real = _build_trio()
    for pipe in (gen, fake, real):
        _real_text_ids(pipe)
    module = _with_stac(fake.transformer)
    compute_fake_score_loss(gen, fake, _tiny_image(), INSTRUCTIONS, generator=torch.Generator().manual_seed(0)).loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    module.zero_grad(set_to_none=True)
    compute_dmd_loss(gen, fake, real, _tiny_image(), INSTRUCTIONS, generator=torch.Generator().manual_seed(0)).loss.backward()
    assert all(p.grad is None for p in module.parameters()), "the DMD loss reads the fake score without gradient"


def test_checkpoint_round_trip_and_mismatch_refusals():
    gen, fake, _ = _build_trio()
    module = _with_stac(fake.transformer)
    opts = make_optimizers(gen, fake, generator_lr=1e-3, fake_score_lr=1e-3, fake_stac_lr_mult=10.0)
    module({"gen_step": 1.0, "edit": 1.0}).sum().backward()
    opts[1].step()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        save_checkpoint(path, 7, gen, fake, *opts)

        gen2, fake2, _ = _build_trio()
        module2 = _with_stac(fake2.transformer)
        opts2 = make_optimizers(gen2, fake2, generator_lr=1e-3, fake_score_lr=1e-3, fake_stac_lr_mult=10.0)
        assert load_checkpoint(path, gen2, fake2, *opts2).step == 7
        for (name, value), loaded in zip(module.state_dict().items(), module2.state_dict().values()):
            assert torch.equal(value, loaded), name
        assert torch.equal(opts[1].state[module.blocks["edit"].tokens]["exp_avg"],
                           opts2[1].state[module2.blocks["edit"].tokens]["exp_avg"])

        for conditions, num_tokens, match in ((None, None, "must match"), (("gen_step",), 2, "do not match"),
                                              (("gen_step", "edit"), 3, "do not match")):
            gen3, fake3, _ = _build_trio()
            if conditions is not None:
                _with_stac(fake3.transformer, conditions, num_tokens)
            with pytest.raises(ValueError, match=match):
                load_checkpoint(path, gen3, fake3, *make_optimizers(gen3, fake3, generator_lr=1e-3, fake_score_lr=1e-3))
