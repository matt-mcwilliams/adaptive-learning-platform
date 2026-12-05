"""Benchmark taxonomy skill-pair judgments against hand-reviewed labels."""

import argparse
import json
import sys
from pathlib import Path

from benchmark_scoring import load_reviews, score, score_saved
from evaluation_cli import add_experiment_options, cli_config, lazy_access_token
from semantic_review import pair_verdict, review_pairs

from adaptive_math.chatgpt.responses import ResponsesClient

DEFAULT_REVIEW_FILE = (
    Path(__file__).resolve().parent / "outputs/run-2/skill-pair-review-50.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "review_file", nargs="?", type=Path, default=DEFAULT_REVIEW_FILE
    )
    parser.add_argument(
        "--live", action="store_true", help="also obtain fresh ChatGPT verdicts"
    )
    add_experiment_options(parser)
    args = parser.parse_args()

    if not args.live and any(
        value is not None
        for value in (args.model, args.reasoning_effort, args.experiment, args.config)
    ):
        parser.error("evaluator settings require --live")
    try:
        rows, digest = load_reviews(args.review_file)
        report: dict[str, object] = {
            "schema_version": 1,
            "review_file": str(args.review_file),
            "review_file_sha256": digest,
            "saved": score_saved(rows),
        }
        if args.live:
            experiment, config = cli_config(args)
            pairs = [row.pair() for row in rows]
            reviews, provenance = review_pairs(
                pairs,
                config,
                ResponsesClient(config.model, config.reasoning_effort),
                lazy_access_token(),
                experiment=experiment,
                progress=sys.stderr,
            )
            report["live"] = {
                **provenance,
                **score(rows, [pair_verdict(pair, reviews) for pair in pairs]),
            }
        print(json.dumps(report, indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
