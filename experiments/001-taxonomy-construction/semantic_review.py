"""Send skill definitions for review and aggregate validated model judgments."""

import json
from collections import Counter
from collections.abc import Callable, Iterable
from hashlib import sha256
from itertools import batched
from random import Random
from typing import TextIO, TypedDict

from evaluation_config import (
    EvaluationConfig,
    Verdict,
    response_model,
    review_instructions,
)
from pydantic import ValidationError

from adaptive_math.chatgpt.responses import ResponsesClient

type Definition = tuple[str, str]
type Pair = tuple[Definition, Definition]

SCHEMA_NAME = "taxonomy_pair_review"


def skill_definition(name: str, specification: str) -> Definition:
    return name.strip(), specification.strip()


def skill_pair(left: Definition, right: Definition) -> Pair:
    return (left, right) if left <= right else (right, left)


def pair_verdict(pair: Pair, reviews: dict[Pair, Verdict]) -> Verdict:
    return "equivalent" if pair[0] == pair[1] else reviews[pair]


class BatchReport(TypedDict):
    repetition: int
    batch: int
    pairs: int
    model: str
    response_id: str
    usage: dict[str, object] | None
    request_sha256: str
    input_sha256: str
    input: str
    output: str


class ReviewReport(TypedDict):
    experiment: str | None
    configuration: dict[str, object]
    requested_model: str
    reasoning_effort: str
    instructions: str
    instructions_sha256: str
    response_schema_name: str
    response_schema: dict[str, object]
    response_schema_sha256: str
    pair_dataset_sha256: str
    reviewed_definition_pair_count: int
    verdict_counts: dict[Verdict, int]
    responses: list[BatchReport]
    rejected_responses: list[BatchReport]


def ordered_pairs(
    pairs: list[Pair], config: EvaluationConfig, repetition: int
) -> list[Pair]:
    if config.pair_order == "input":
        return pairs
    ordered = sorted(pairs, reverse=config.pair_order == "reversed")
    if config.pair_order == "shuffled":
        Random(config.seed + repetition - 1).shuffle(ordered)
    return ordered


def batch_input(pairs: tuple[Pair, ...], config: EvaluationConfig) -> str:
    content: dict[str, object]
    if config.input_representation == "inline":
        content = {
            "pairs": [
                {
                    "left": {"name": a[0], "specification": a[1]},
                    "right": {"name": b[0], "specification": b[1]},
                }
                for a, b in pairs
            ]
        }
    else:
        definitions = list(dict.fromkeys(skill for pair in pairs for skill in pair))
        indices = {skill: index for index, skill in enumerate(definitions)}
        content = {
            "definitions": definitions,
            "pairs": [[indices[a], indices[b]] for a, b in pairs],
        }
    return json.dumps(content, ensure_ascii=False)


class _InvalidJudgmentCoverage(ValueError):
    """The review response has missing, duplicate, or out-of-range pair indices."""


def parse_verdicts(text: str, count: int, config: EvaluationConfig) -> list[Verdict]:
    try:
        judgments = response_model(config).model_validate_json(text).judgments
    except ValidationError:
        raise ValueError("ChatGPT returned an invalid skill review.") from None
    ordered = sorted(judgments, key=lambda judgment: judgment.index)
    if [item.index for item in ordered] != list(range(count)):
        raise _InvalidJudgmentCoverage(
            "ChatGPT did not return exactly one judgment per skill pair."
        )
    return [item.verdict for item in ordered]


def aggregate(votes: list[Verdict], config: EvaluationConfig) -> Verdict:
    verdict, count = Counter(votes).most_common(1)[0]
    if config.aggregation == "unanimous":
        return verdict if count == len(votes) else "uncertain"
    return verdict if 2 * count > len(votes) else "uncertain"


def review_pairs(
    pairs: Iterable[Pair],
    config: EvaluationConfig,
    client: ResponsesClient,
    access_token: Callable[[], str],
    *,
    experiment: str | None = None,
    progress: TextIO | None = None,
) -> tuple[dict[Pair, Verdict], ReviewReport]:
    if (client.model, client.reasoning_effort) != (
        config.model,
        config.reasoning_effort,
    ):
        raise ValueError("The client and evaluator model settings differ.")
    submitted_pairs = list(dict.fromkeys(pair for pair in pairs if pair[0] != pair[1]))
    votes: dict[Pair, list[Verdict]] = {pair: [] for pair in submitted_pairs}
    instructions = review_instructions(config)
    schema = response_model(config).model_json_schema()
    responses: list[BatchReport] = []
    rejected_responses: list[BatchReport] = []

    for repetition in range(1, config.repetitions + 1):
        ordered = ordered_pairs(submitted_pairs, config, repetition)
        for number, batch in enumerate(batched(ordered, config.batch_size), start=1):
            start = (number - 1) * config.batch_size + 1
            pair_range = f"{start}–{start + len(batch) - 1} of {len(ordered)}"
            repetition_label = f"repetition {repetition}/{config.repetitions}"
            if progress is not None:
                print(
                    f"Reviewing skill pairs {pair_range} via ChatGPT"
                    f" ({repetition_label}).",
                    file=progress,
                    flush=True,
                )
            content = batch_input(batch, config)
            messages: list[dict[str, object]] = [
                {"role": "developer", "content": instructions},
                {"role": "user", "content": content},
            ]
            request = client.request_body(
                messages, schema=schema, schema_name=SCHEMA_NAME
            )
            request_hash = sha256(request).hexdigest()
            input_hash = sha256(content.encode()).hexdigest()
            attempt = 1
            while True:
                response = client.complete(
                    messages,
                    access_token=access_token(),
                    schema=schema,
                    schema_name=SCHEMA_NAME,
                )
                batch_report: BatchReport = {
                    "repetition": repetition,
                    "batch": number,
                    "pairs": len(batch),
                    "model": response.model,
                    "response_id": response.id,
                    "usage": response.usage,
                    "request_sha256": request_hash,
                    "input_sha256": input_hash,
                    "input": content,
                    "output": response.text,
                }
                try:
                    verdicts = parse_verdicts(response.text, len(batch), config)
                except _InvalidJudgmentCoverage as error:
                    rejected_responses.append(batch_report)
                    attempt += 1
                    if progress is not None:
                        print(
                            f"{error} Retrying skill pairs {pair_range}"
                            f" ({repetition_label}, attempt {attempt}).",
                            file=progress,
                            flush=True,
                        )
                else:
                    responses.append(batch_report)
                    break
            for pair, verdict in zip(batch, verdicts, strict=True):
                votes[pair].append(verdict)

    reviews = {pair: aggregate(judgments, config) for pair, judgments in votes.items()}
    return reviews, {
        "experiment": experiment,
        "configuration": config.model_dump(exclude={"instructions"}),
        "requested_model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "instructions": instructions,
        "instructions_sha256": sha256(instructions.encode()).hexdigest(),
        "response_schema_name": SCHEMA_NAME,
        "response_schema": schema,
        "response_schema_sha256": sha256(json.dumps(schema).encode()).hexdigest(),
        "pair_dataset_sha256": sha256(
            json.dumps(sorted(submitted_pairs), ensure_ascii=False).encode()
        ).hexdigest(),
        "reviewed_definition_pair_count": len(reviews),
        "verdict_counts": dict(sorted(Counter(reviews.values()).items())),
        "responses": responses,
        "rejected_responses": rejected_responses,
    }
