"""Minimal LoRA + optimizer checkpointing for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 12, stage 9's checkpoint slice).

Saves ONLY: generator LoRA adapter weights, fake_score LoRA adapter weights,
generator optimizer state, fake_score optimizer state, and the current step
plus, for a STAC fake score, its conditioner and configuration
-- never frozen base-model weights. `real_score` is never touched here at
all: it has no LoRA and no optimizer (EDITING_DMD_DESIGN.md section 3), so
there is nothing of its to save.

Uses PEFT's own state-dict extraction/restoration
(`peft.utils.get_peft_model_state_dict` / `set_peft_model_state_dict`)
rather than hand-filtering `named_parameters()` -- this is exactly the same
state dict `Flux2Transformer2DModel.save_lora_adapter` (diffusers'
`PeftAdapterMixin`) would write for adapter `"default"` (the name
`editing_dmd.lora_setup.attach_lora`'s `transformer.add_adapter(...)` uses
by default), just bundled into one `torch.save` checkpoint file alongside
optimizer state and step, rather than written as a standalone safetensors
file -- simplest for this minimal slice, which needs one file per step, not
one per model.

An optional `run_state` dict rides along when the caller supplies one:
`scripts/train_editing_dmd.py` stores the run's resume-relevant settings
and every random stream's state there (`capture_rng_state`), so
`--resume-from` can check the continuation against the original run and
continue its random streams. Checkpoints without it still load.

Loading is strict about the LoRA adapters: a state dict whose keys do not
match the model's `"default"` adapter exactly is an error, never a partial
load (`load_lora_state_dict`).

Explicitly OUT OF SCOPE here: automatic resume (only save/load HELPERS are
provided here), EMA, and distributed/sharded checkpointing.
"""

from __future__ import annotations

import os
import random
import typing
from dataclasses import dataclass
from pathlib import Path

import torch
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict


@dataclass
class LoadedCheckpoint:
    step: int
    run_state: dict | None = None


def save_checkpoint(
    path: str | os.PathLike,
    step: int,
    generator_pipe,
    fake_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    *,
    run_state: dict | None = None,
) -> None:
    """Save exactly: generator LoRA weights, fake_score LoRA weights,
    generator optimizer state, fake_score optimizer state, and `step` --
    plus `run_state` when given (module docstring).
    A STAC fake score additionally saves its conditioner and configuration,
    which `restore_checkpoint` checks.
    """
    checkpoint = {
        "step": step,
        "generator_lora_state_dict": get_peft_model_state_dict(generator_pipe.transformer),
        "fake_score_lora_state_dict": get_peft_model_state_dict(fake_score_pipe.transformer),
        "generator_optimizer_state_dict": generator_optimizer.state_dict(),
        "fake_score_optimizer_state_dict": fake_score_optimizer.state_dict(),
    }
    if run_state is not None:
        checkpoint["run_state"] = run_state
    stac = getattr(fake_score_pipe.transformer, "stac_conditioner", None)
    if stac is not None:  # fake-score STAC tokens (editing_dmd.stac_conditioning)
        checkpoint["fake_score_stac_state_dict"] = stac.state_dict()
        checkpoint["fake_score_stac_conditions"] = list(stac.conditions)
        checkpoint["fake_score_stac_num_tokens"] = stac.num_tokens
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write a sibling and rename it into place: a crash or quota error mid-save
    # (errno 122) then never leaves a truncated file where a good one was --
    # e.g. the final.pt a resume started from.
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def read_checkpoint(path: str | os.PathLike | typing.BinaryIO, *, map_location=None) -> dict:
    """The raw checkpoint dict `save_checkpoint` wrote, read once (from a path, or from a binary file object such as
    the in-memory bytes `eval_checkpoints.load_generator_lora` hashed).

    `weights_only=True`: checkpoints hold only tensors, numbers, strings and containers (optimizer state, the step,
    `run_state`), so reading one -- e.g. downloaded -- runs no pickled code.
    """
    return torch.load(path, map_location=map_location, weights_only=True)


def load_lora_state_dict(transformer, state_dict: dict, *, name: str) -> None:
    """`set_peft_model_state_dict` into the existing `"default"` adapter,
    made strict. PEFT loads with `strict=False`, so a state dict written
    with another adapter name, key prefix or target-module set would load
    nothing and leave the zero-init LoRA in place without a word. Here the
    keys must equal the adapter's own (`get_peft_model_state_dict`) exactly;
    a shape mismatch still raises from `load_state_dict` itself.
    """
    expected = set(get_peft_model_state_dict(transformer))
    provided = set(state_dict)
    if expected != provided:
        missing = sorted(expected - provided)
        unexpected = sorted(provided - expected)
        raise ValueError(
            f"{name} LoRA state dict does not match the model's adapter: {len(missing)} of its "
            f"{len(expected)} keys missing (e.g. {missing[:3]}), {len(unexpected)} unexpected "
            f"(e.g. {unexpected[:3]})"
        )
    result = set_peft_model_state_dict(transformer, state_dict)
    if result.unexpected_keys:
        raise ValueError(f"{name} LoRA keys were not loaded: {sorted(result.unexpected_keys)[:3]}")


def restore_checkpoint(
    checkpoint: dict,
    generator_pipe,
    fake_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
) -> LoadedCheckpoint:
    """Load an already-read checkpoint dict (`read_checkpoint`) IN PLACE onto
    the given pipes/optimizers -- see `load_checkpoint`."""
    stac = getattr(fake_score_pipe.transformer, "stac_conditioner", None)
    saved_stac = checkpoint.get("fake_score_stac_state_dict")
    if (stac is None) != (saved_stac is None):
        raise ValueError("Checkpoint STAC conditioning must match the fake transformer; attach it before constructing the optimizer.")
    if saved_stac is not None:
        if list(stac.conditions) != checkpoint["fake_score_stac_conditions"] \
                or stac.num_tokens != checkpoint["fake_score_stac_num_tokens"]:
            raise ValueError("Checkpoint STAC conditions / token count do not match the fake transformer")
        stac.load_state_dict(saved_stac)

    load_lora_state_dict(generator_pipe.transformer, checkpoint["generator_lora_state_dict"], name="generator")
    load_lora_state_dict(fake_score_pipe.transformer, checkpoint["fake_score_lora_state_dict"], name="fake_score")
    generator_optimizer.load_state_dict(checkpoint["generator_optimizer_state_dict"])
    fake_score_optimizer.load_state_dict(checkpoint["fake_score_optimizer_state_dict"])
    return LoadedCheckpoint(step=checkpoint["step"], run_state=checkpoint.get("run_state"))


def load_checkpoint(
    path: str | os.PathLike,
    generator_pipe,
    fake_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    *,
    map_location=None,
) -> LoadedCheckpoint:
    """Load LoRA weights and optimizer state IN PLACE onto the given
    pipes/optimizers (which must already have `attach_lora` applied, i.e.
    the "default" adapter must already exist -- this restores an existing
    adapter's values, it does not create a new one). Returns the saved step
    and `run_state` (`None` for a checkpoint saved without one).

    Note that `Optimizer.load_state_dict` also restores each param group's
    hyperparameters (lr, betas, weight_decay) from the checkpoint.
    """
    return restore_checkpoint(
        read_checkpoint(path, map_location=map_location),
        generator_pipe, fake_score_pipe, generator_optimizer, fake_score_optimizer,
    )


def capture_rng_state(rollout_generator: torch.Generator | None) -> dict:
    """Every random stream a training iteration draws from: Python's global
    `random` (the rollout's gradient exit step), torch's default CPU and
    CUDA generators, and the rollout/noise `torch.Generator`. Stored in a
    checkpoint's `run_state`, it lets a resume continue the same streams."""
    return {
        "python_random": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rollout_generator": rollout_generator.get_state() if rollout_generator is not None else None,
    }


def restore_rng_state(state: dict, rollout_generator: torch.Generator | None) -> None:
    """Inverse of `capture_rng_state`. CUDA states are restored for as many
    devices as both the checkpoint and this process have."""
    random.setstate(state["python_random"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        for device, cuda_state in enumerate(state["torch_cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(cuda_state, device)
    if rollout_generator is not None and state["rollout_generator"] is not None:
        rollout_generator.set_state(state["rollout_generator"])
