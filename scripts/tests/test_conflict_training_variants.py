"""CPU integration coverage for the naive_concat score-prompt control (the conflicting-chain runs)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(Path(__file__).parent)]
from editing_dmd import dataset_training_loop, dmd_loss, fake_score_loss
from editing_dmd.dataset import EditManifestDataset
from editing_dmd.training_step import make_optimizers
from test_training_step import _build_trio
from test_self_forcing_rollout import _tiny_image
import train_editing_dmd as trainer


class ConflictVariantTests(unittest.TestCase):
    def test_concat_control_keeps_raw_cycle_and_noop_histories_for_both_score_models(self):
        for kind in ['cycle', 'no-op', 'cumulative']:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                image = Path(tmp) / 'image.png'
                _tiny_image().save(image)
                local = ['Add a red hat.', 'Remove the hat.'] if kind != 'no-op' else ['Keep the image exactly as it is.'] * 2
                manifest = Path(tmp) / 'manifest.jsonl'
                manifest.write_text(json.dumps({'image': str(image), 'instructions': local, 'type': kind, 'aggregated_instructions': ['Unused rewrite.'] * 2}) + '\n')
                gen, fake, real = _build_trio()
                opts = make_optimizers(gen, fake, generator_lr=1e-3, fake_score_lr=1e-3)
                with patch.object(dmd_loss, 'run_score_step', wraps=dmd_loss.run_score_step) as ds, patch.object(fake_score_loss, 'run_score_step', wraps=fake_score_loss.run_score_step) as fs:
                    dataset_training_loop.run_dataset_training_loop(gen, fake, real, *opts, EditManifestDataset(manifest, 2), num_iterations=1,
                                                                   data_seed=0, score_prompt_mode='naive_concat', generator=torch.Generator().manual_seed(3))
                self.assertEqual(fs.call_args_list[1].args[5], local)
                self.assertEqual(ds.call_args_list[2].args[5], local)
                self.assertEqual(ds.call_args_list[3].args[5], local)

    def test_cli_records_the_score_prompt_mode(self):
        base = ['--manifest', 'unused', '--output-dir', 'unused', '--num-iterations', '505', '--num-edits', '10']
        for mode in ['naive_concat', 'aggregated']:
            args = trainer.parse_args(base + ['--score-prompt-mode', mode])
            trainer.validate_args(args)
            config = trainer.build_config(args, torch.bfloat16, (0, .999), (0, .999))
            self.assertEqual(config['score_prompt_mode'], mode)

if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
