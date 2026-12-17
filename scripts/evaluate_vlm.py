"""Compare saved candidate and baseline edit chains using a VLM judge.

See docs/vlm_evaluation.md for usage and scoring details.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editing_dmd.vlm_evaluation import (  # noqa: E402
    RUBRIC, ChatCompletionsJudge, collect_comparisons, evaluate_comparison, summarize,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--candidate-dir", required=True, help="Run directory containing example_XX folders")
    parser.add_argument("--baseline-dir", required=True, help="Run directory containing example_XX folders")
    parser.add_argument("--output-dir", required=True, help="New directory for evaluation artifacts")
    parser.add_argument("--model", required=True, help="Vision-capable model ID served by the endpoint")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable holding the API key")
    parser.add_argument("--max-image-side", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--tie-margin", type=float, default=0, help="Maximum absolute overall-score difference counted as a tie")
    parser.add_argument("--single-order", action="store_true", help="One call per edit instead of two swapped A/B calls")
    parser.add_argument("--no-json-mode", action="store_true", help="For local servers without response_format support")
    parser.add_argument("--dry-run", action="store_true", help="Validate all input images and report call count without API calls or writes")
    args = parser.parse_args(argv)
    if args.max_image_side < 1 or args.retries < 0:
        parser.error("max-image-side must be positive and retries nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if not math.isfinite(args.tie_margin) or args.tie_margin < 0:
        parser.error("tie-margin must be finite and nonnegative")
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error("base-url must be an HTTP(S) API root without credentials, query, or fragment")
    return args


def main(argv=None):
    args = parse_args(argv)
    cases = collect_comparisons(args.manifest, args.candidate_dir, args.baseline_dir)
    calls = len(cases) * (1 if args.single_order else 2)
    print(f"Validated {len(cases)} paired edits; planned VLM calls: {calls}")
    if args.dry_run:
        return
    api_key = os.environ.get(args.api_key_env, "")
    if urlsplit(args.base_url).hostname == "api.openai.com" and not api_key:
        raise ValueError(f"Set {args.api_key_env} before using the OpenAI endpoint")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    config = {key: value for key, value in vars(args).items() if key != "dry_run"}
    config.update({"rubric": RUBRIC, "schema_version": 1,
                   "created_at": datetime.now(timezone.utc).isoformat(), "planned_calls": calls})
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    judge = ChatCompletionsJudge(args.model, args.base_url, api_key,
                               timeout=args.timeout, retries=args.retries, json_mode=not args.no_json_mode)
    rows = []
    with (output / "judgments.jsonl").open("w") as stream:
        for case in cases:
            row = evaluate_comparison(case, judge, max_image_side=args.max_image_side,
                                      swap_order=not args.single_order, tie_margin=args.tie_margin)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            rows.append(row)
            print(f"example_{case.example_index:02d} edit_{case.edit_index:02d}: {row['winner']}")
    summary = summarize(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["all_edits"], indent=2))


if __name__ == "__main__":
    main()
