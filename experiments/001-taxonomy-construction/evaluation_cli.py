"""CLI options and shared connection setup for the two evaluator commands."""

import argparse
import os
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

from evaluation_config import (
    DEFAULT_CONFIG_FILE,
    EvaluationConfig,
    configured_experiment,
)
from run import sign_in

from adaptive_math.chatgpt.oauth import ChatGPTOAuth


def add_experiment_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--experiment", metavar="NAME", help="select a named experiment"
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="TOML",
        help="read experiment settings from this file",
    )
    parser.add_argument("--model", help="override the evaluator model")
    parser.add_argument(
        "--reasoning-effort", help="override the evaluator reasoning effort"
    )


def cli_config(args: argparse.Namespace) -> tuple[str | None, EvaluationConfig]:
    name = args.experiment or ("default" if args.config is not None else None)
    overrides: dict[str, str] = {}
    for key in ("model", "reasoning_effort"):
        argument = getattr(args, key)
        if argument is not None:
            overrides[key] = argument
        elif name is None:
            value = os.getenv(f"ADAPTIVE_MATH_{key.upper()}")
            if value is not None:
                overrides[key] = value
    return name, configured_experiment(
        name, args.config or DEFAULT_CONFIG_FILE, overrides
    )


def lazy_access_token() -> Callable[[], str]:
    get_token: Callable[[], str] | None = None

    def access_token() -> str:
        nonlocal get_token
        if get_token is None:
            oauth = ChatGPTOAuth.for_cli()
            browser_id = sign_in(oauth, output=sys.stderr)
            get_token = partial(oauth.access_token, browser_id)
        return get_token()

    return access_token
