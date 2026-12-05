"""Compare experiment 001 taxonomy generations and emit a JSON report."""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from evaluation_cli import (
    ChatGPTOAuth,
    add_experiment_options,
    cli_config,
    lazy_access_token,
)
from evaluation_config import EvaluationConfig
from semantic_review import review_pairs
from taxonomy_comparison import compare_taxonomies, pairs_to_review, validate_runs
from taxonomy_inputs import Run, load_run

from adaptive_math.chatgpt.responses import ResponsesClient


def evaluate(
    runs: list[Run],
    config: EvaluationConfig,
    client: ResponsesClient,
    access_token: Callable[[], str],
    *,
    experiment: str | None = None,
    progress: TextIO | None = None,
) -> dict[str, object]:
    runs = validate_runs(runs)
    reviews, provenance = review_pairs(
        pairs_to_review(runs),
        config,
        client,
        access_token,
        experiment=experiment,
        progress=progress,
    )
    report = compare_taxonomies(runs, reviews)
    report["semantic_review"] = provenance
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", metavar="TAXONOMY_OR_RUN")
    add_experiment_options(parser)
    parser.add_argument(
        "--sign-out", action="store_true", help="End the saved ChatGPT CLI session"
    )
    args = parser.parse_args()

    try:
        if args.sign_out:
            if args.inputs:
                parser.error("--sign-out does not take taxonomy inputs")
            ChatGPTOAuth.for_cli().sign_out_saved_session()
            print("Signed out of the ChatGPT CLI session.", file=sys.stderr)
            return
        if not args.inputs:
            parser.error("supply at least one taxonomy or run directory")
        experiment, config = cli_config(args)
        runs = [load_run(path) for path in args.inputs]
        client = ResponsesClient(config.model, config.reasoning_effort)
        report = evaluate(
            runs,
            config,
            client,
            lazy_access_token(),
            experiment=experiment,
            progress=sys.stderr,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
