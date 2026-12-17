"""Test the experiment's raw-state propagation without torch or weights."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_dog_pizza_cycle as experiment


class FakeLatents:
    shape = (1, 1, 8)

    def __init__(self, step):
        self.step = step

    def detach(self):
        return self

    def clone(self):
        return FakeLatents(self.step)


class FakeTransformer:
    config = SimpleNamespace(in_channels=8)

    def __init__(self):
        self.training = True

    def eval(self):
        self.training = False

    def train(self, training):
        self.training = training


class FakePipe:
    config = SimpleNamespace(is_distilled=True)
    vae_scale_factor = 8

    def __init__(self):
        self.transformer = FakeTransformer()
        self.calls = []
        self.hook_calls = 0

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        assert not self.transformer.training
        assert "image" not in kwargs
        for index in range(4):
            tensors = {"latents": FakeLatents(index)}
            returned = kwargs["callback_on_step_end"](self, index, index, tensors)
            assert returned is tensors
        # The returned unnormalized VAE-space value must never be propagated.
        return SimpleNamespace(images="not raw packed latents")

    def maybe_free_model_hooks(self):
        self.hook_calls += 1


class DogPizzaCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "run"
        self.pipe = FakePipe()
        self.generator = object()
        self.references = []
        self.states = []
        self.decoded_initial = []

    def decode(self, pipe, state):
        self.assertIs(pipe, self.pipe)
        self.assertEqual(state.latents.step, 3)
        self.assertEqual(state.spatial_shape, (8, 1, 1))
        self.decoded_initial.append(state)
        return Image.new("RGB", (16, 16), "white")

    def edit(self, pipe, instruction, **kwargs):
        self.assertIs(pipe, self.pipe)
        self.assertFalse(pipe.transformer.training)
        self.assertIsNone(kwargs["reference_image"])
        self.assertIs(kwargs["generator"], self.generator)
        self.assertEqual(kwargs["num_inference_steps"], 4)
        self.assertTrue(kwargs["decode_for_inspection"])
        self.assertEqual((kwargs["height"], kwargs["width"]), (16, 16))
        self.references.append(kwargs["reference_state"])
        if self.states:
            self.assertIs(kwargs["reference_state"], self.states[-1])
        else:
            self.assertIs(kwargs["reference_state"], self.decoded_initial[0])
        state = SimpleNamespace(latents=FakeLatents(len(self.states) + 4), spatial_shape=(8, 1, 1))
        self.states.append(state)
        return SimpleNamespace(state=state, image=Image.new("RGB", (16, 16), "red"))

    def run_experiment(self, edit_fn=None):
        with contextlib.redirect_stdout(io.StringIO()):
            experiment.run_experiment(
                self.pipe, self.output, generator=self.generator, height=16, width=16,
                edit_fn=edit_fn or self.edit, decode_fn=self.decode, state_cls=SimpleNamespace,
            )

    def test_all_40_edits_use_previous_raw_state_and_save_every_image(self):
        self.run_experiment()
        self.assertEqual(len(self.references), 40)
        self.assertEqual(len(self.decoded_initial), 1)
        self.assertEqual(len(self.pipe.calls), 1)
        initial_call = self.pipe.calls[0]
        self.assertEqual(initial_call["num_inference_steps"], 4)
        self.assertEqual(initial_call["output_type"], "latent")
        self.assertEqual(initial_call["guidance_scale"], 1)
        self.assertIs(initial_call["generator"], self.generator)
        self.assertEqual(len(list((self.output / "example_01").glob("*.png"))), 41)
        manifest = json.loads((self.output / "manifest.jsonl").read_text())
        self.assertEqual(manifest["instructions"], list(experiment.CYCLE) * 10)
        self.assertEqual(manifest["type"], "cycle")
        self.assertTrue((self.output / manifest["image"]).exists())
        log = [json.loads(line) for line in (self.output / "edits.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), 40)
        self.assertEqual(log[-1]["cycle_index"], 10)
        self.assertEqual(log[-1]["cycle_step"], 4)
        self.assertTrue(self.pipe.transformer.training)

    def test_failure_preserves_saved_images_and_restores_mode(self):
        def fail_second(pipe, instruction, **kwargs):
            if self.states:
                raise RuntimeError("edit failed")
            return self.edit(pipe, instruction, **kwargs)

        with self.assertRaisesRegex(RuntimeError, "edit failed"):
            self.run_experiment(fail_second)
        self.assertTrue(self.pipe.transformer.training)
        self.assertTrue((self.output / "example_01/original.png").exists())
        self.assertTrue((self.output / "example_01/edit_01.png").exists())
        self.assertFalse((self.output / "example_01/edit_02.png").exists())
        self.assertEqual(len((self.output / "edits.jsonl").read_text().splitlines()), 1)

    def test_no_overwrite_and_distilled_model_required(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_experiment()
        self.assertEqual(self.pipe.calls, [])
        self.output.rmdir()
        self.pipe.config = SimpleNamespace(is_distilled=False)
        with self.assertRaisesRegex(ValueError, "distilled"):
            self.run_experiment()
        self.assertFalse(self.output.exists())

    def test_invalid_dimensions_rejected_without_loading_dependencies(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                experiment.parse_args(["--output-dir", "unused", "--width", "1023"])
        defaults = experiment.parse_args(["--output-dir", "unused"])
        self.assertEqual((defaults.height, defaults.width, defaults.seed), (1024, 1024, 0))

    def test_initial_generation_must_supply_exactly_four_callbacks(self):
        class NoCallbacks(FakePipe):
            def __call__(self, **kwargs):
                return None

        self.pipe = NoCallbacks()
        with self.assertRaisesRegex(RuntimeError, "four denoising callbacks"):
            self.run_experiment()
        self.assertTrue(self.pipe.transformer.training)
        self.assertEqual(self.references, [])


if __name__ == "__main__":
    unittest.main()
