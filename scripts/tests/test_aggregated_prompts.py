"""CPU integration tests for rewritten per-edit score conditioning.

Run with: python -m unittest discover -s scripts/tests -p test_aggregated_prompts.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import PIL.Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from editing_dmd import dataset_training_loop, dmd_loss, fake_score_loss
from editing_dmd.dataset import EditManifestDataset, ManifestFormatError, load_manifest
from editing_dmd.self_forcing_rollout import run_self_forcing_rollout
from editing_dmd.training_step import make_optimizers, run_training_step
from build_aggregated_training_manifest import OUTPUT, SOURCE, aggregate_updates, build_manifest
from test_self_forcing_rollout import IMAGE_SIZE, NUM_STEPS, _build_stub_pipe, _tiny_image
from test_training_step import _build_trio
import train_editing_dmd as trainer


LOCAL = ["Add a red parrot.", "Make the parrot blue."]
AGGREGATED = ["Add a red parrot.", "Add a blue parrot."]


class AggregatedPromptTests(unittest.TestCase):
    def write_manifest(self, directory, entries):
        path = Path(directory) / "manifest.jsonl"
        path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        return path

    def test_manifest_validation_and_copying(self):
        with tempfile.TemporaryDirectory() as directory:
            PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)).save(Path(directory) / "image.png")
            path = self.write_manifest(directory, [{
                "image": "image.png", "instructions": LOCAL, "aggregated_instructions": AGGREGATED,
            }])
            dataset = EditManifestDataset(path, 2, require_aggregated_instructions=True)
            sample = dataset[0]
            self.assertEqual(sample.instructions, LOCAL)
            self.assertEqual(sample.aggregated_instructions, AGGREGATED)
            sample.aggregated_instructions[0] = "mutated"
            self.assertEqual(dataset[0].aggregated_instructions, AGGREGATED)

            for invalid in (None, "prompt", ["short"], ["a", "b", "c"], ["a", "  "], ["a", 1]):
                path = self.write_manifest(directory, [{
                    "image": "image.png", "instructions": LOCAL, "aggregated_instructions": invalid,
                }])
                with self.subTest(invalid=invalid), self.assertRaises(ManifestFormatError):
                    load_manifest(path)

    def test_aggregated_mode_requires_targets_for_every_entry_before_image_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_manifest(directory, [
                {"image": "missing.png", "instructions": LOCAL, "aggregated_instructions": AGGREGATED},
                {"image": "also_missing.png", "instructions": LOCAL},
            ])
            self.assertEqual(len(EditManifestDataset(path, 2)), 2)
            with self.assertRaisesRegex(ManifestFormatError, "example 1.*aggregated_instructions"):
                trainer.build_dataset(str(path), 2, score_prompt_mode="aggregated")

    def test_rollout_resolves_conflicts_and_preserves_local_edits(self):
        for entry_type in (None, "cumulative", "cycle", "no-op"):
            with self.subTest(entry_type=entry_type):
                result = run_self_forcing_rollout(
                    _build_stub_pipe(), _tiny_image(), LOCAL,
                    num_inference_steps=NUM_STEPS, exit_step_idx=1, entry_type=entry_type,
                    aggregated_instructions=AGGREGATED,
                )
                self.assertEqual([entry.instruction for entry in result.entries], LOCAL)
                self.assertEqual([entry.history for entry in result.entries], [[p] for p in AGGREGATED])
                self.assertFalse(result.entries[0].I_e.latents.requires_grad)
                self.assertIsNone(result.entries[-1].I_e)
        default = run_self_forcing_rollout(
            _build_stub_pipe(), _tiny_image(), LOCAL, num_inference_steps=NUM_STEPS, exit_step_idx=1,
        )
        self.assertEqual(default.entries[-1].history, LOCAL)
        with self.assertRaises(ManifestFormatError):
            run_self_forcing_rollout(None, None, LOCAL, aggregated_instructions=["missing second target"])

    def test_both_score_losses_receive_only_resolved_targets_and_original_reference(self):
        gen, fake, real = _build_trio()
        optimizers = make_optimizers(gen, fake, generator_lr=1e-3, fake_score_lr=1e-3)
        image = _tiny_image()
        with patch.object(dmd_loss, "run_score_step", wraps=dmd_loss.run_score_step) as dmd_spy, \
             patch.object(fake_score_loss, "run_score_step", wraps=fake_score_loss.run_score_step) as fake_spy:
            result = run_training_step(
                gen, fake, real, *optimizers, image, LOCAL,
                aggregated_instructions=AGGREGATED,
                generator=torch.Generator().manual_seed(5),
            )
        self.assertTrue(torch.isfinite(result.dmd_result.loss))
        self.assertTrue(torch.isfinite(result.fake_score_result.loss))
        self.assertEqual(dmd_spy.call_count, 4)
        self.assertEqual(fake_spy.call_count, 2)
        for edit, prompt in enumerate(AGGREGATED):
            fake_call, real_call = dmd_spy.call_args_list[2 * edit:2 * edit + 2]
            self.assertIs(fake_call.args[0], fake)
            self.assertIs(real_call.args[0], real)
            self.assertIs(fake_call.args[1], real_call.args[1])
            self.assertIs(fake_call.args[4], image)
            self.assertIs(real_call.args[4], image)
            self.assertEqual(fake_call.args[5], [prompt])
            self.assertEqual(real_call.args[5], [prompt])
            self.assertIs(fake_spy.call_args_list[edit].args[4], image)
            self.assertEqual(fake_spy.call_args_list[edit].args[5], [prompt])

    def test_independent_dataset_draws_keep_their_own_aggregate_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            entries = []
            for index in range(2):
                PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)).save(Path(directory) / f"{index}.png")
                entries.append({
                    "image": f"{index}.png", "instructions": [f"local-{index}-{i}" for i in range(2)],
                    "aggregated_instructions": [f"resolved-{index}-{i}" for i in range(2)],
                })
            dataset = EditManifestDataset(self.write_manifest(directory, entries), 2)
            gen, fake, real = _build_trio()
            optimizers = make_optimizers(gen, fake, generator_lr=1e-3, fake_score_lr=1e-3)
            with patch.object(dmd_loss, "run_score_step", wraps=dmd_loss.run_score_step) as dmd_spy, \
                 patch.object(fake_score_loss, "run_score_step", wraps=fake_score_loss.run_score_step) as fake_spy, \
                 patch.object(dataset_training_loop, "run_training_step", wraps=run_training_step) as step_spy:
                dataset_training_loop.run_dataset_training_loop(
                    gen, fake, real, *optimizers, dataset, num_iterations=1, data_seed=0,
                    score_prompt_mode="aggregated", real_guidance_scale=2.0,
                    generator=torch.Generator().manual_seed(6),
                )
            call = step_spy.call_args
            fake_index = int(call.args[6][0].split("-")[1])
            generator_index = int(call.kwargs["generator_instructions"][0].split("-")[1])
            self.assertNotEqual(fake_index, generator_index)
            for edit in range(2):
                expected_dmd = [entries[generator_index]["aggregated_instructions"][edit]]
                self.assertEqual(dmd_spy.call_args_list[2 * edit].args[5], expected_dmd)
                self.assertEqual(dmd_spy.call_args_list[2 * edit + 1].args[5], expected_dmd)
                self.assertEqual(dmd_spy.call_args_list[2 * edit + 1].kwargs["guidance_scale"], 2.0)
                self.assertEqual(dmd_spy.call_args_list[2 * edit].kwargs.get("guidance_scale", 1.0), 1.0)
                self.assertEqual(fake_spy.call_args_list[edit].args[5], [entries[fake_index]["aggregated_instructions"][edit]])

    def test_missing_aggregate_cannot_fall_back_or_update_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)).save(Path(directory) / "image.png")
            path = self.write_manifest(directory, [{"image": "image.png", "instructions": LOCAL}])
            with patch.object(dataset_training_loop, "run_training_step") as step:
                with self.assertRaises(ManifestFormatError):
                    dataset_training_loop.run_dataset_training_loop(
                        None, None, None, None, None, EditManifestDataset(path, 2),
                        num_iterations=1, data_seed=0, score_prompt_mode="aggregated",
                    )
                step.assert_not_called()

    def test_cumulative_dataset_mode_ignores_supplied_aggregates(self):
        with tempfile.TemporaryDirectory() as directory:
            PIL.Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)).save(Path(directory) / "image.png")
            path = self.write_manifest(directory, [{
                "image": "image.png", "instructions": LOCAL, "aggregated_instructions": AGGREGATED,
            }])
            gen, fake, real = _build_trio()
            optimizers = make_optimizers(gen, fake, generator_lr=1e-3, fake_score_lr=1e-3)
            with patch.object(dmd_loss, "run_score_step", wraps=dmd_loss.run_score_step) as dmd_spy, \
                 patch.object(fake_score_loss, "run_score_step", wraps=fake_score_loss.run_score_step) as fake_spy:
                dataset_training_loop.run_dataset_training_loop(
                    gen, fake, real, *optimizers, EditManifestDataset(path, 2),
                    num_iterations=1, data_seed=0, generator=torch.Generator().manual_seed(7),
                )
            self.assertEqual(dmd_spy.call_args_list[2].args[5], LOCAL)
            self.assertEqual(dmd_spy.call_args_list[3].args[5], LOCAL)
            self.assertEqual(fake_spy.call_args_list[1].args[5], LOCAL)

    def test_manifest_covers_all_prefixes_and_preserves_source(self):
        actual = [json.loads(line) for line in OUTPUT.read_text().splitlines()]
        self.assertEqual(actual, build_manifest())
        source = [json.loads(line) for line in SOURCE.read_text().splitlines()]
        self.assertEqual(len(actual), 96)
        for original, updated in zip(source, actual):
            self.assertEqual({key: updated[key] for key in original}, original)
            self.assertEqual(len(updated["aggregated_instructions"]), 10)
            self.assertTrue(all(p.strip() for p in updated["aggregated_instructions"]))
        # These original sequences contain dependencies despite mostly compatible edits.
        self.assertNotIn("wicker", actual[78]["aggregated_instructions"][2])
        self.assertIn("larger empty metal gondola", actual[78]["aggregated_instructions"][2])
        self.assertNotIn("over his black shirt", actual[40]["aggregated_instructions"][8])

    def test_state_updates_replace_superseded_attributes_without_future_leakage(self):
        prompts = aggregate_updates([
            "a red parrot is perched on the shoulder",
            "@1:a blue parrot is perched on the shoulder",
            "@1:the shoulder has no parrot",
        ])
        self.assertIn("red parrot", prompts[0])
        self.assertNotIn("blue", prompts[0])
        self.assertIn("blue parrot", prompts[1])
        self.assertNotIn("red", prompts[1])
        self.assertIn("no parrot", prompts[2])
        self.assertNotIn("blue", prompts[2])

    def test_cli_records_explicit_mode_and_keeps_old_default(self):
        base = ["--manifest", str(OUTPUT), "--output-dir", "/tmp/test-aggregate", "--num-iterations", "0"]
        self.assertEqual(trainer.parse_args(base).score_prompt_mode, "cumulative")
        args = trainer.parse_args(base + ["--num-edits", "10", "--score-prompt-mode", "aggregated"])
        trainer.validate_args(args)
        self.assertEqual(trainer.build_config(args, torch.bfloat16, (0, .999), (0, .999))["score_prompt_mode"], "aggregated")

    def test_anchor_ablation_cannot_silently_ignore_aggregated_mode(self):
        # These ablations are standalone scripts with generic `losses` imports.
        # Isolate their import paths/modules so the two guard tests cannot collide.
        with patch.object(sys, "path", [str(ROOT / "ablations/anchor_conditioning"), *sys.path]), \
             patch.dict(sys.modules):
            sys.modules.pop("losses", None)
            sys.modules.pop("rollout", None)
            from ablations.anchor_conditioning import train_anchor

            with patch.object(train_anchor.base, "load_pipes") as load:
                with self.assertRaisesRegex(ValueError, "use scripts/train_editing_dmd.py"):
                    train_anchor.main([
                        "--manifest", str(OUTPUT), "--output-dir", "/tmp/test-aggregate",
                        "--num-iterations", "0", "--score-prompt-mode", "aggregated",
                    ])
                load.assert_not_called()

    def test_local_score_ablation_cannot_silently_ignore_aggregated_mode(self):
        with patch.object(sys, "path", [str(ROOT / "ablations/local_score_conditioning"), *sys.path]), \
             patch.dict(sys.modules):
            sys.modules.pop("losses", None)
            import train_local

            with patch.object(train_local.base, "main") as main:
                with self.assertRaisesRegex(ValueError, "use scripts/train_editing_dmd.py"):
                    train_local.main([
                        "--manifest", str(OUTPUT), "--output-dir", "/tmp/test-aggregate",
                        "--num-iterations", "0", "--score-prompt-mode", "aggregated",
                    ])
                main.assert_not_called()


if __name__ == "__main__":
    unittest.main()
