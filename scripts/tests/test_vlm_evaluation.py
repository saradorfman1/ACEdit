"""GPU-free tests for saved-run pairing, blinded scoring, and API transport."""

import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from editing_dmd.vlm_evaluation import (
    METRICS, ChatCompletionsJudge, build_messages, collect_comparisons,
    evaluate_comparison, parse_judgment, summarize,
)
import evaluate_vlm


def judgment(a=5, b=2):
    return {label: {**dict.fromkeys(METRICS, value), "rationale": "Visible evidence"}
            for label, value in (("A", a), ("B", b))}


class VLMEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.jsonl"
        self.manifest.write_text(json.dumps({"image": "/remote/source.png", "type": "cycle",
                                            "instructions": ["Add a hat", "Remove the hat"]}) + "\n")
        self.candidate, self.baseline = self.root / "candidate", self.root / "baseline"
        for run, color in ((self.candidate, "red"), (self.baseline, "blue")):
            directory = run / "example_01"
            directory.mkdir(parents=True)
            Image.new("RGB", (10, 8), "white").save(directory / "original.png")
            for index in (1, 2):
                Image.new("RGB", (10, 8), color).save(directory / f"edit_{index:02d}.png")

    def cases(self):
        return collect_comparisons(self.manifest, self.candidate, self.baseline)

    def argv(self):
        return ["--manifest", str(self.manifest), "--candidate-dir", str(self.candidate),
                "--baseline-dir", str(self.baseline), "--output-dir", str(self.root / "report"),
                "--model", "test-vlm", "--base-url", "http://localhost:8000/v1"]

    def test_history_and_previous_frames_are_paired_in_order(self):
        first, final = self.cases()
        self.assertEqual(first.history, ("Add a hat",))
        self.assertEqual(first.candidate_previous.name, "original.png")
        self.assertEqual(final.history, ("Add a hat", "Remove the hat"))
        self.assertEqual(final.baseline_previous, self.baseline / "example_01/edit_01.png")
        self.assertTrue(final.final_edit)
        self.assertFalse(first.final_edit)

    def test_mismatched_source_fails(self):
        Image.new("RGB", (10, 8), "black").save(self.baseline / "example_01/original.png")
        with self.assertRaisesRegex(ValueError, "originals differ"):
            self.cases()

    def test_missing_extra_and_corrupt_edits_fail_before_calls(self):
        edit = self.baseline / "example_01/edit_02.png"
        edit.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.cases()
        edit.write_bytes(b"not an image")
        with self.assertRaises(OSError):
            self.cases()
        Image.new("RGB", (10, 8)).save(edit)
        Image.new("RGB", (10, 8)).save(edit.with_name("edit_03.png"))
        with self.assertRaisesRegex(ValueError, "extra"):
            self.cases()

    def test_extra_examples_and_invalid_manifest_fail(self):
        (self.candidate / "example_02").mkdir()
        with self.assertRaisesRegex(ValueError, "expected examples"):
            self.cases()
        for raw in ([], {"image": "x", "instructions": []},
                    {"image": "x", "instructions": ["edit"], "type": "unknown"}):
            self.manifest.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "manifest.jsonl:1"):
                self.cases()

    def test_blinding_swaps_images_without_exposing_paths(self):
        case = self.cases()[1]
        normal = build_messages(case, True, 6)
        swapped = build_messages(case, False, 6)
        images = lambda messages: [p["image_url"]["url"] for p in messages[1]["content"] if p["type"] == "image_url"]
        a, b = images(normal), images(swapped)
        self.assertEqual(len(a), 5)
        self.assertEqual(a, [b[0], b[2], b[1], b[4], b[3]])
        with Image.open(io.BytesIO(base64.b64decode(a[0].split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (6, 5))
        self.assertNotIn(str(self.root), json.dumps(normal))
        self.assertIn("Remove the hat", json.dumps(normal))

    def test_swapped_scores_map_to_methods_and_average(self):
        responses = iter([judgment(5, 1), judgment(2, 4)])
        row = evaluate_comparison(self.cases()[0], lambda _: next(responses))
        self.assertEqual(row["scores"]["candidate"]["overall"], 4.5)
        self.assertEqual(row["scores"]["baseline"]["overall"], 1.5)
        self.assertEqual(row["delta"]["preservation"], 3)
        self.assertEqual(row["winner"], "candidate")
        self.assertEqual([r["candidate_label"] for r in row["judgments"]], ["A", "B"])

    def test_ties_and_baseline_wins(self):
        case = self.cases()[0]
        for a, b, margin, winner in ((3, 3, 0, "tie"), (2, 5, 0, "baseline"), (4, 3, 1, "tie")):
            row = evaluate_comparison(case, lambda _: judgment(a, b), swap_order=False, tie_margin=margin)
            self.assertEqual(row["winner"], winner)

    def test_summary_excludes_intermediate_edits_from_final_group(self):
        cases = self.cases()
        rows = [evaluate_comparison(cases[0], lambda _: judgment(5, 2), swap_order=False),
                evaluate_comparison(cases[1], lambda _: judgment(2, 5), swap_order=False)]
        summary = summarize(rows)
        self.assertEqual(summary["all_edits"]["candidate_win_rate"], 0.5)
        self.assertEqual(summary["final_edit"]["wins"]["baseline"], 1)
        self.assertEqual(summary["final_edit"]["count"], 1)
        self.assertEqual(summary["by_edit_index"]["1"]["mean_delta"]["overall"], 3)
        self.assertEqual(summary["by_type"]["cycle"]["count"], 2)

    def test_invalid_scores_and_non_json_rejected(self):
        for score in (True, 0, 6, 2.5, "5", float("nan")):
            result = judgment()
            result["A"]["preservation"] = score
            with self.assertRaises(ValueError):
                parse_judgment(json.dumps(result))
        for content in ("not JSON", "{}", 'null', '{"A": {}, "B": {}}'):
            with self.assertRaises(ValueError):
                parse_judgment(content)

    def test_transport_payload_retry_and_refusal(self):
        result = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(judgment())}}]}
        response = io.BytesIO(json.dumps(result).encode())
        transient = HTTPError("http://localhost", 429, "rate limit", {}, None)
        with patch("editing_dmd.vlm_evaluation.urlopen", side_effect=[transient, response]) as opener, \
                patch("editing_dmd.vlm_evaluation.time.sleep"):
            judge = ChatCompletionsJudge("test", "http://localhost/v1/", "secret")
            self.assertEqual(judge([]), judgment())
            self.assertEqual(opener.call_count, 2)
            request = opener.call_args.args[0]
            self.assertEqual(request.full_url, "http://localhost/v1/chat/completions")
            self.assertEqual(json.loads(request.data)["response_format"], {"type": "json_object"})
        result["choices"][0]["finish_reason"] = "length"
        with patch("editing_dmd.vlm_evaluation.urlopen", return_value=io.BytesIO(json.dumps(result).encode())):
            with self.assertRaisesRegex(ValueError, "did not complete"):
                judge([])
        with patch("editing_dmd.vlm_evaluation.urlopen", side_effect=HTTPError("x", 401, "bad key", {}, None)) as opener:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                judge([])
            self.assertEqual(opener.call_count, 1)

    def test_dry_run_does_not_call_api_or_write(self):
        with patch("evaluate_vlm.ChatCompletionsJudge") as judge:
            evaluate_vlm.main(self.argv() + ["--dry-run"])
            judge.assert_not_called()
        self.assertFalse((self.root / "report").exists())

    def test_local_server_without_json_mode_or_auth(self):
        response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(judgment())}}]}
        with patch("editing_dmd.vlm_evaluation.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as opener:
            judge = ChatCompletionsJudge("local-vlm", "http://localhost:8000/v1", json_mode=False)
            judge([])
            request = opener.call_args.args[0]
            self.assertNotIn("response_format", json.loads(request.data))
            self.assertNotIn("Authorization", dict(request.header_items()))

    def test_variable_chain_lengths_have_one_final_vote_per_example(self):
        with self.manifest.open("a") as stream:
            stream.write(json.dumps({"image": "other.png", "instructions": ["Keep unchanged"]}) + "\n")
        for run in (self.candidate, self.baseline):
            directory = run / "example_02"
            directory.mkdir()
            for name in ("original.png", "edit_01.png"):
                Image.new("RGB", (10, 8), "white").save(directory / name)
        rows = [evaluate_comparison(case, lambda _: judgment(4, 4), swap_order=False) for case in self.cases()]
        summary = summarize(rows)
        self.assertEqual(summary["all_edits"]["count"], 3)
        self.assertEqual(summary["final_edit"]["count"], 2)
        self.assertEqual(summary["by_type"]["unspecified"]["count"], 1)

    def test_cli_writes_complete_report_and_preserves_partial_failure(self):
        with patch("evaluate_vlm.ChatCompletionsJudge", return_value=lambda _: judgment(3, 3)):
            evaluate_vlm.main(self.argv())
        report = self.root / "report"
        self.assertEqual(len((report / "judgments.jsonl").read_text().splitlines()), 2)
        summary = json.loads((report / "summary.json").read_text())
        self.assertEqual(summary["all_edits"]["wins"]["tie"], 2)
        with self.assertRaises(FileExistsError):
            evaluate_vlm.main(self.argv())
        responses = iter([judgment(), ValueError("bad score")])

        def failing(_):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        args = self.argv()
        args[args.index("--output-dir") + 1] = str(self.root / "partial")
        with patch("evaluate_vlm.ChatCompletionsJudge", return_value=failing):
            with self.assertRaisesRegex(ValueError, "bad score"):
                evaluate_vlm.main(args + ["--single-order"])
        self.assertEqual(len((self.root / "partial/judgments.jsonl").read_text().splitlines()), 1)
        self.assertFalse((self.root / "partial/summary.json").exists())


if __name__ == "__main__":
    unittest.main()
