"""Dataset-backed training loop for FLUX.2 Klein multi-edit DMD
(EDITING_DMD_DESIGN.md section 12, stage 9's loop slice) -- connects
`editing_dmd.dataset.EditManifestDataset` to `editing_dmd.training_step.
run_training_step`.

Schedule (`iteration` is absolute, i.e. `start_iteration + i`):

    update_generator = (
        iteration >= fake_score_warmup_steps
        and (iteration - fake_score_warmup_steps) % generator_update_every == 0
    )

Every iteration draws one fake-score sample (independent, reproducibly
shuffled/cycling draw keyed on `data_seed`, kept entirely separate from the
`torch.Generator` used for rollout/noise sampling). Only iterations that
update the generator draw a second, independent sample for it -- the two
losses always run through separate fresh rollouts (see `run_training_step`),
never sharing a draw or a rollout.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from editing_dmd.dataset import EditManifestDataset, validate_aggregated_instructions
from editing_dmd.training_loop import _maybe_save_checkpoint
from editing_dmd.training_step import run_training_step


class _ShuffledCyclingSampler:
    """Reproducible shuffled, cycling draw order over a fixed-length dataset:
    each pass over `range(dataset_len)` is an independent shuffle, drawn from
    a private `random.Random(data_seed)` that persists across epochs -- never
    the rollout/noise `torch.Generator`. Two samplers built with the same
    `dataset_len`/`data_seed` produce an identical draw sequence indefinitely.
    """

    def __init__(self, dataset_len: int, data_seed: int):
        if dataset_len <= 0:
            raise ValueError("dataset must be non-empty to draw from")
        self._dataset_len = dataset_len
        self._rng = random.Random(data_seed)
        self._order: list[int] = []
        self._pos = 0

    def _reshuffle(self) -> None:
        self._order = list(range(self._dataset_len))
        self._rng.shuffle(self._order)
        self._pos = 0

    def next_index(self) -> int:
        if self._pos >= len(self._order):
            self._reshuffle()
        index = self._order[self._pos]
        self._pos += 1
        return index


def make_dataset_draw_fn(dataset: EditManifestDataset, data_seed: int, skip_draws: int = 0):
    """Zero-argument callable that draws one `editing_dmd.dataset.Sample` at
    a time from `dataset`, in reproducibly shuffled, cycling order. Each call
    is one independent draw -- never reused between the fake-score and
    generator updates.

    `skip_draws` advances the sampler that many draws first (indices only,
    nothing is loaded), so a resumed run continues the exact draw sequence an
    uninterrupted run would have produced -- see `count_data_draws`.
    """
    if skip_draws < 0:
        raise ValueError(f"skip_draws must be >= 0, got {skip_draws}")
    sampler = _ShuffledCyclingSampler(len(dataset), data_seed)
    for _ in range(skip_draws):
        sampler.next_index()

    def draw():
        return dataset[sampler.next_index()]

    return draw


def generator_updates_through(iteration: int, *, fake_score_warmup_steps: int, generator_update_every: int) -> int:
    """Cumulative generator updates once iteration `iteration` (absolute) has
    run, under the schedule in the module docstring -- `0` for any iteration
    inside the warm-up, including `iteration = -1` (nothing has run yet).
    The one definition of the schedule's update count: the loop's logged
    `generator_updates`, the resume bookkeeping in `scripts/train_editing_dmd.
    py` and the ablation trainers all call this rather than re-deriving it.
    """
    if iteration < fake_score_warmup_steps:
        return 0
    return (iteration - fake_score_warmup_steps) // generator_update_every + 1


def count_data_draws(num_iterations: int, *, fake_score_warmup_steps: int, generator_update_every: int) -> int:
    """Number of dataset draws iterations `0 .. num_iterations - 1` consume
    under the schedule in the module docstring: one fake-score draw every
    iteration plus one generator draw on each generator-update iteration.
    A run starting at `start_iteration` skips `count_data_draws(start_iteration)`
    draws, so it continues an uninterrupted run's draw order.
    """
    return num_iterations + generator_updates_through(
        num_iterations - 1,
        fake_score_warmup_steps=fake_score_warmup_steps, generator_update_every=generator_update_every,
    )


def make_schedule_draw_fn(
    dataset: EditManifestDataset,
    data_seed: int,
    *,
    start_iteration: int,
    fake_score_warmup_steps: int,
    generator_update_every: int,
):
    """`make_dataset_draw_fn` positioned for a run that starts at absolute
    iteration `start_iteration`: it skips the `count_data_draws` draws that
    iterations `0 .. start_iteration - 1` made under this schedule. Every
    training loop (this module's and the ablations') builds its draw
    function through here, so a resume continues the same draw order.
    """
    return make_dataset_draw_fn(
        dataset, data_seed,
        skip_draws=count_data_draws(
            start_iteration,
            fake_score_warmup_steps=fake_score_warmup_steps, generator_update_every=generator_update_every,
        ),
    )


@dataclass
class DatasetStepLogEntry:
    """One iteration's logged record. Uses `iteration` (not `step`) plus
    explicit running update counters, to avoid the ambiguity of a single
    "step" number when warm-up and update cadence can diverge:

    * `iteration`: absolute outer iteration index, including warm-up.
    * `fake_score_updates`: absolute cumulative count of fake-score updates
      up to and including this iteration (`iteration + 1`, since fake-score
      always updates).
    * `generator_updates`: absolute cumulative count of generator updates up
      to and including this iteration.
    * `generator_updated`: whether THIS iteration updated the generator.

    Both counters are pure functions of `iteration` (plus the fixed
    `fake_score_warmup_steps`/`generator_update_every`), not a per-call
    running tally -- they read as true absolute counts even when
    `start_iteration > 0`, or when a run is split across multiple
    `run_dataset_training_loop` calls (a resume) with the same schedule.
    """

    iteration: int
    fake_score_updates: int
    generator_updates: int
    generator_updated: bool
    dmd_loss: float | None  # None on iterations where the generator did not update
    fake_score_loss: float
    generator_grad_norm: float | None  # None on iterations where the generator did not update
    fake_score_grad_norm: float
    generator_lr: float
    fake_score_lr: float


def _log_dataset_step(entry: DatasetStepLogEntry, log_file) -> None:
    print(
        f"iteration={entry.iteration} fake_score_updates={entry.fake_score_updates} "
        f"generator_updates={entry.generator_updates} generator_updated={entry.generator_updated} "
        f"dmd_loss={entry.dmd_loss} fake_score_loss={entry.fake_score_loss:.6e} "
        f"generator_grad_norm={entry.generator_grad_norm} fake_score_grad_norm={entry.fake_score_grad_norm:.6e} "
        f"generator_lr={entry.generator_lr} fake_score_lr={entry.fake_score_lr}"
    )
    if log_file is not None:
        log_file.write(json.dumps(asdict(entry)) + "\n")
        log_file.flush()


def run_dataset_training_loop(
    generator_pipe,
    fake_score_pipe,
    real_score_pipe,
    generator_optimizer: torch.optim.Optimizer,
    fake_score_optimizer: torch.optim.Optimizer,
    dataset: EditManifestDataset,
    *,
    num_iterations: int,
    data_seed: int,
    fake_score_warmup_steps: int = 0,
    generator_update_every: int = 1,
    save_every: int | None = None,
    checkpoint_dir: str | Path | None = None,
    log_path: str | Path | None = None,
    num_inference_steps: int = 4,
    generator: torch.Generator | None = None,
    start_iteration: int = 0,
    generator_max_grad_norm: float | None = None,
    fake_score_max_grad_norm: float | None = None,
    on_iteration_end: Callable[[DatasetStepLogEntry], None] | None = None,
    real_guidance_scale: float = 1.0,
    score_prompt_mode: str = "cumulative",
    checkpoint_run_state: Callable[[], dict] | None = None,
    vae_roundtrip: bool = False,
    score_history: str = "i0",
    student_refs: str = "prev",
) -> list[DatasetStepLogEntry]:
    """Run `num_iterations` training iterations sourced from `dataset`, one
    `run_training_step` call each. See module docstring for the update
    schedule and `DatasetStepLogEntry` for the returned/logged fields.

    Logging and checkpointing mirror `editing_dmd.training_loop.
    run_training_loop`'s (stdout + optional JSONL log, optional periodic
    checkpoint via `_maybe_save_checkpoint`), reusing its checkpoint helper.

    `on_iteration_end`, if given, is called exactly once per completed
    iteration, after stdout/JSONL logging and any checkpoint save, with that
    iteration's `DatasetStepLogEntry`. `None` (the default) preserves prior
    behavior exactly. This loop never imports or depends on any particular
    callback implementation (e.g. W&B) -- see `scripts/train_editing_dmd.py`.

    `generator_max_grad_norm`/`fake_score_max_grad_norm` are forwarded
    unchanged into every `run_training_step` call -- this loop does no
    clipping or validation of its own; `run_training_step` remains the sole
    implementation and validation point. Defaults (`None`) preserve the
    original unclipped behavior.

    `real_guidance_scale` is likewise forwarded unchanged into every
    `run_training_step` call (real-score CFG in the generator DMD loss; `1.0`,
    the default, is unguided).

    `start_iteration > 0` continues a run: iterations are numbered from
    `start_iteration`, and the shuffled draw order skips the
    `count_data_draws(start_iteration)` draws iterations `0 .. start_iteration
    - 1` consumed, so a run split across calls draws exactly what one
    uninterrupted run would. `start_iteration=0` is a fresh run.

    `checkpoint_run_state`, if given, is called at each `save_every`
    checkpoint and its dict stored as the checkpoint's `run_state` (see
    `editing_dmd.checkpointing.save_checkpoint`).

    Raises `ValueError` for: an empty `dataset`; `num_iterations < 0`;
    `generator_update_every < 1`; `fake_score_warmup_steps < 0`; and (from
    `run_training_step`, once the loop starts) an invalid grad-norm limit.

    `score_prompt_mode="aggregated"` requires explicit targets from each
    sampled example for both independently drawn rollouts. The default
    `"cumulative"` ignores optional aggregate fields and preserves prior
    history resolution. "naive_concat" ignores aggregates and type resolution,
    concatenating every local instruction including cancellations/no-ops.
    The CLI preflights all manifest entries before loading
    models; this loop also validates each draw before performing its updates.
    """
    if score_prompt_mode not in {"cumulative", "aggregated", "naive_concat"}:
        raise ValueError("score_prompt_mode must be cumulative, aggregated, or naive_concat")
    if num_iterations < 0:
        raise ValueError(f"num_iterations must be >= 0, got {num_iterations}")
    if generator_update_every < 1:
        raise ValueError(f"generator_update_every must be >= 1, got {generator_update_every}")
    if fake_score_warmup_steps < 0:
        raise ValueError(f"fake_score_warmup_steps must be >= 0, got {fake_score_warmup_steps}")

    draw = make_schedule_draw_fn(
        dataset, data_seed, start_iteration=start_iteration,
        fake_score_warmup_steps=fake_score_warmup_steps, generator_update_every=generator_update_every,
    )
    log_entries: list[DatasetStepLogEntry] = []

    log_file = None
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a")

    try:
        for i in range(num_iterations):
            iteration = start_iteration + i
            update_generator = (
                iteration >= fake_score_warmup_steps
                and (iteration - fake_score_warmup_steps) % generator_update_every == 0
            )

            fake_sample = draw()
            generator_image = None
            generator_instructions = None
            generator_sample_type = None
            generator_aggregated_instructions = None
            if update_generator:
                generator_sample = draw()
                generator_image = generator_sample.image
                generator_instructions = generator_sample.instructions
                generator_sample_type = generator_sample.type
                if score_prompt_mode == "aggregated":
                    generator_aggregated_instructions = generator_sample.aggregated_instructions

            aggregated_instructions = None
            if score_prompt_mode == "aggregated":
                aggregated_instructions = fake_sample.aggregated_instructions
                validate_aggregated_instructions(
                    aggregated_instructions, len(fake_sample.instructions), location="fake-score sample",
                )
                if update_generator:
                    validate_aggregated_instructions(
                        generator_aggregated_instructions, len(generator_instructions), location="generator sample",
                    )

            result = run_training_step(
                generator_pipe, fake_score_pipe, real_score_pipe,
                generator_optimizer, fake_score_optimizer,
                fake_sample.image, fake_sample.instructions,
                update_generator=update_generator,
                num_inference_steps=num_inference_steps,
                generator=generator,
                generator_image=generator_image,
                generator_instructions=generator_instructions,
                generator_max_grad_norm=generator_max_grad_norm,
                fake_score_max_grad_norm=fake_score_max_grad_norm,
                sample_type=None if score_prompt_mode == "naive_concat" else fake_sample.type,
                generator_sample_type=None if score_prompt_mode == "naive_concat" else generator_sample_type,
                real_guidance_scale=real_guidance_scale,
                aggregated_instructions=aggregated_instructions,
                generator_aggregated_instructions=generator_aggregated_instructions,
                vae_roundtrip=vae_roundtrip,
                score_history=score_history, student_refs=student_refs,
            )

            # Pure functions of the absolute `iteration` (not a per-call running
            # tally) -- true cumulative counts even when start_iteration > 0 or a
            # run is split across multiple calls with the same W/K schedule.
            fake_score_updates = iteration + 1
            generator_updates = generator_updates_through(
                iteration,
                fake_score_warmup_steps=fake_score_warmup_steps, generator_update_every=generator_update_every,
            )

            dmd_loss_value = result.dmd_result.loss.item() if result.dmd_result is not None else None
            fake_score_loss_value = result.fake_score_result.loss.item()

            entry = DatasetStepLogEntry(
                iteration=iteration,
                fake_score_updates=fake_score_updates,
                generator_updates=generator_updates,
                generator_updated=update_generator,
                dmd_loss=dmd_loss_value,
                fake_score_loss=fake_score_loss_value,
                generator_grad_norm=result.generator_grad_norm,
                fake_score_grad_norm=result.fake_score_grad_norm,
                generator_lr=generator_optimizer.param_groups[0]["lr"],
                fake_score_lr=fake_score_optimizer.param_groups[0]["lr"],
            )
            log_entries.append(entry)

            _log_dataset_step(entry, log_file)
            _maybe_save_checkpoint(
                iteration, save_every, checkpoint_dir, generator_pipe, fake_score_pipe,
                generator_optimizer, fake_score_optimizer, run_state_fn=checkpoint_run_state,
            )
            if on_iteration_end is not None:
                on_iteration_end(entry)
    finally:
        if log_file is not None:
            log_file.close()

    return log_entries
