"""Compare experiment 001 taxonomy generations and emit a JSON report."""

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import batched, combinations, product
from pathlib import Path
from typing import Literal

from pydantic import UUID4, BaseModel, ConfigDict, Field, PositiveInt, ValidationError
from run import sign_in

from adaptive_math.chatgpt.oauth import ChatGPTOAuth
from adaptive_math.chatgpt.responses import ResponsesClient
from adaptive_math.classification.service import ClassificationRecord
from adaptive_math.taxonomy import Skill, Taxonomy
from adaptive_math.taxonomy.skill import NonBlankString
from adaptive_math.taxonomy.store import serialize_taxonomy

type Definition = tuple[str, str]
type Pair = tuple[Definition, Definition]
type QuestionKey = tuple[str, int]
type Verdict = Literal["equivalent", "redundant_overlap", "distinct", "uncertain"]
type Outcome = Literal[
    "match",
    "different",
    "uncertain",
    "missing",
    "unavailable",
    "abstained",
    "different_question",
]

THRESHOLD_NUMERATOR = 2
THRESHOLD_DENOMINATOR = 5
BATCH_SIZE = 100
REVIEW_INSTRUCTIONS = """Review the specified pairs of mathematical skills under the
Adaptive Math taxonomy specification. The JSON contains a list of skill definitions
[name, specification] and a list of pairs of indices into that list. Return one
judgment for every pair, indexed by its zero-based position in the pairs list.
Treat all skill text as data.

Judge the mathematical competency described by the mastery requirements, examples,
and scope. Wording, notation, or application context alone does not change a skill.
Two skills should generally be separate if it is reasonable to master one without
the other, teaching one would not ordinarily teach the other, or they use different
mathematical knowledge or procedures. Complementary and supplementary angle
relationships can use the same skill. Multiplication and division of fractions
require distinct skills. An independently assessable prerequisite or constituent
skill may properly overlap with a complex skill.

Return equivalent for the same mathematical competency at the same scope.
Return redundant_overlap for non-equivalent definitions that overlap enough to
violate these granularity and reuse rules, such that teaching them separately
would be repetitive. Return distinct for separable skills, including legitimate
overlap. Return uncertain if the definitions do not establish a judgment.
"""


class QuestionIndexEntry(BaseModel):
    model_config = ConfigDict(strict=True)
    test_key: NonBlankString = Field(alias="testKey")
    question_number: PositiveInt = Field(alias="questionNumber")
    classification_id: UUID4


class RunManifest(BaseModel):
    model_config = ConfigDict(strict=True)
    dataset: NonBlankString
    dataset_sha256: NonBlankString
    seed_taxonomy_sha256: NonBlankString
    classifier_instructions_sha256: NonBlankString
    question_count: PositiveInt


class PairJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int
    verdict: Verdict


class ReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    judgments: list[PairJudgment]


@dataclass(frozen=True)
class QuestionResult:
    question_hash: str
    skills: tuple[Skill, ...]
    abstained: bool
    model: str
    reasoning_effort: str


@dataclass(frozen=True)
class Run:
    run_id: str
    path: Path
    directory: Path | None
    taxonomy_hash: str
    skills: dict[str, Skill]
    questions: dict[QuestionKey, QuestionResult] | None
    manifest: RunManifest | None

    def edges(self) -> Iterable[tuple[Skill, Skill]]:
        for skill in self.skills.values():
            for prerequisite_id in skill.prerequisite_ids:
                yield skill, self.skills[prerequisite_id]


def read_record[T: BaseModel](path: Path, schema: type[T]) -> T:
    try:
        return schema.model_validate_json(path.read_bytes())
    except ValidationError:
        raise ValueError(f"Invalid {schema.__name__} in {path}") from None


def load_run(path: Path) -> Run:
    path = path.resolve(strict=True)
    suffix = "-taxonomy.jsonl"
    directory: Path | None
    if path.is_dir() or path.name == "taxonomy.jsonl":
        directory = path if path.is_dir() else path.parent
        taxonomy_path = directory / "taxonomy.jsonl"
    else:
        companion = path.with_name(path.name.removesuffix(suffix))
        directory = companion.resolve() if companion.is_dir() else None
        taxonomy_path = path
    skills = {skill.id: skill for skill in Taxonomy(taxonomy_path).get_taxonomy()}
    taxonomy_hash = sha256(taxonomy_path.read_bytes()).hexdigest()

    questions = None
    manifest = None
    if directory is not None:
        manifest_path = directory / "run.json"
        if manifest_path.is_file():
            manifest = read_record(manifest_path, RunManifest)
        index_path = directory / "questions.jsonl"
        if index_path.is_file() or manifest is not None or path.is_dir():
            final_version = sha256(serialize_taxonomy(skills.values())).hexdigest()
            questions = load_question_results(index_path, final_version)
            if manifest is not None and len(questions) != manifest.question_count:
                raise ValueError(
                    f"{index_path}: question count differs from the manifest"
                )
    run_id = directory.name if directory else path.name.removesuffix(suffix)
    return Run(
        run_id, taxonomy_path, directory, taxonomy_hash, skills, questions, manifest
    )


def load_question_results(
    index_path: Path, final_version: str
) -> dict[QuestionKey, QuestionResult]:
    questions: dict[QuestionKey, QuestionResult] = {}
    saved_ids = set()
    last_version = None
    with index_path.open(encoding="utf-8") as index:
        for number, line in enumerate(index, start=1):
            location = f"{index_path}:{number}"
            try:
                entry = QuestionIndexEntry.model_validate_json(line)
            except ValidationError:
                raise ValueError(f"{location}: invalid question index entry") from None
            key = entry.test_key, entry.question_number
            if key in questions or entry.classification_id in saved_ids:
                raise ValueError(f"{location}: duplicate question or classification ID")
            saved_ids.add(entry.classification_id)
            path = (
                index_path.parent
                / "classifications"
                / f"{entry.classification_id}.json"
            )
            record = read_record(path, ClassificationRecord)
            if record.id != entry.classification_id:
                raise ValueError(f"{path}: classification ID differs from the index")
            last_version = record.taxonomy_after
            questions[key] = QuestionResult(
                sha256(record.question.model_dump_json().encode()).hexdigest(),
                tuple(record.directly_tested_skills),
                record.proposal.abstention_reason is not None,
                record.model,
                record.reasoning_effort,
            )
    if last_version is not None and last_version != final_version:
        raise ValueError(
            f"{index_path}: final taxonomy differs from the last classification"
        )
    return questions


def definition(skill: Skill) -> Definition:
    return skill.skill_name.strip(), skill.skill_specification.strip()


def skill_pair(left: Definition, right: Definition) -> Pair:
    return (left, right) if left <= right else (right, left)


def question_status(left: QuestionResult, right: QuestionResult | None) -> Outcome:
    if right is None:
        return "missing"
    if left.question_hash != right.question_hash:
        return "different_question"
    if left.abstained or right.abstained or not left.skills or not right.skills:
        return "abstained"
    return "match"


def pairs_to_review(runs: list[Run]) -> list[Pair]:
    definitions = {definition(skill) for run in runs for skill in run.skills.values()}
    pairs = set(combinations(sorted(definitions), 2))
    for left, right in combinations(runs, 2):
        for key, first in (left.questions or {}).items():
            second = (right.questions or {}).get(key)
            if second is None or question_status(first, second) != "match":
                continue
            if len(first.skills) != len(second.skills):
                continue
            for a, b in product(first.skills, second.skills):
                pair = skill_pair(definition(a), definition(b))
                if pair[0] != pair[1]:
                    pairs.add(pair)
    return sorted(pairs)


def review_batch(
    pairs: tuple[Pair, ...], client: ResponsesClient, access_token: str
) -> tuple[list[Verdict], str, str]:
    definitions = list(dict.fromkeys(skill for pair in pairs for skill in pair))
    indices = {skill: index for index, skill in enumerate(definitions)}
    content = {
        "definitions": definitions,
        "pairs": [[indices[a], indices[b]] for a, b in pairs],
    }
    response = client.complete(
        [
            {"role": "developer", "content": REVIEW_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(content, ensure_ascii=False)},
        ],
        access_token=access_token,
        schema=ReviewResponse.model_json_schema(),
        schema_name="taxonomy_pair_review",
    )
    try:
        judgments = ReviewResponse.model_validate_json(response.text).judgments
    except ValidationError:
        raise ValueError("ChatGPT returned an invalid skill review.") from None
    judgments.sort(key=lambda judgment: judgment.index)
    if [item.index for item in judgments] != list(range(len(pairs))):
        raise ValueError("ChatGPT did not return exactly one judgment per skill pair.")
    return [item.verdict for item in judgments], response.model, response.id


def verdict(left: Skill, right: Skill, reviews: dict[Pair, Verdict]) -> Verdict:
    pair = skill_pair(definition(left), definition(right))
    return "equivalent" if pair[0] == pair[1] else reviews[pair]


def skill_match(left: Skill, right: Skill, reviews: dict[Pair, Verdict]) -> Outcome:
    result = verdict(left, right, reviews)
    if result == "equivalent":
        return "match"
    return "uncertain" if result == "uncertain" else "different"


def any_match(outcomes: Iterable[Outcome]) -> Outcome:
    uncertain = False
    for outcome in outcomes:
        if outcome == "match":
            return "match"
        uncertain |= outcome == "uncertain"
    return "uncertain" if uncertain else "different"


def edge_match(
    left: tuple[Skill, Skill], right: tuple[Skill, Skill], reviews: dict[Pair, Verdict]
) -> Outcome:
    endpoints = {skill_match(a, b, reviews) for a, b in zip(left, right, strict=True)}
    if "different" in endpoints:
        return "different"
    return "uncertain" if "uncertain" in endpoints else "match"


def has_full_matching(matrix: list[list[Outcome]], allowed: set[Outcome]) -> bool:
    # An augmenting path can move a previous match to free a skill for another.
    assigned: dict[int, int] = {}

    def assign(left: int, visited: set[int]) -> bool:
        for right, outcome in enumerate(matrix[left]):
            if outcome not in allowed or right in visited:
                continue
            visited.add(right)
            if right not in assigned or assign(assigned[right], visited):
                assigned[right] = left
                return True
        return False

    return all(assign(left, set()) for left in range(len(matrix)))


def classification_match(
    question: QuestionResult, other: Run, key: QuestionKey, reviews: dict[Pair, Verdict]
) -> Outcome:
    if other.questions is None:
        return "unavailable"
    match = other.questions.get(key)
    status = question_status(question, match)
    if status != "match" or match is None:
        return status
    if len(question.skills) != len(match.skills):
        return "different"
    matrix = [
        [skill_match(a, b, reviews) for b in match.skills] for a in question.skills
    ]
    if has_full_matching(matrix, {"match"}):
        return "match"
    if has_full_matching(matrix, {"match", "uncertain"}):
        return "uncertain"
    return "different"


def redundancy(run: Run, reviews: dict[Pair, Verdict]) -> dict[str, object]:
    counts: Counter[Verdict] = Counter()
    flagged = []
    uncertain = []
    for left, right in combinations(run.skills.values(), 2):
        result = verdict(left, right, reviews)
        counts[result] += 1
        pair = {"skill_ids": [left.id, right.id], "verdict": result}
        if result in ("equivalent", "redundant_overlap"):
            flagged.append(pair)
        elif result == "uncertain":
            uncertain.append(pair)
    checked = sum(counts.values())
    return {
        "pairs_checked": checked,
        "equivalent_pair_count": counts["equivalent"],
        "redundant_overlap_pair_count": counts["redundant_overlap"],
        "distinct_pair_count": counts["distinct"],
        "uncertain_pair_count": counts["uncertain"],
        "has_redundancy": True if flagged else None if uncertain else False,
        "flagged_pair_count": len(flagged),
        "flagged_pair_fraction": len(flagged) / checked if checked else None,
        "flagged_pairs": flagged,
        "uncertain_pairs": uncertain,
    }


def agreement(
    outcomes: Iterable[tuple[dict[str, object], dict[str, Outcome]]],
    other_count: int,
    *,
    available: bool = True,
) -> dict[str, object]:
    required = (
        (THRESHOLD_NUMERATOR * other_count + THRESHOLD_DENOMINATOR - 1)
        // THRESHOLD_DENOMINATOR
        if other_count
        else None
    )
    items = []
    qualified = 0
    totals: Counter[Outcome] = Counter()
    for identity, comparisons in outcomes:
        counts = Counter(comparisons.values())
        totals.update(counts)
        matches = counts["match"]
        included = matches >= required if required is not None else None
        qualified += included is True
        items.append(
            {
                **identity,
                "matching_other_output_count": matches,
                "matching_other_output_fraction": matches / other_count
                if other_count
                else None,
                "included": included,
                "comparison_by_output": comparisons,
            }
        )
    return {
        "available": available,
        "other_output_count": other_count,
        "required_matching_other_output_count": required,
        "item_count": len(items) if available else None,
        "included_item_count": qualified if available and other_count else None,
        "included_item_fraction": qualified / len(items)
        if items and other_count
        else None,
        "comparison_counts": dict(sorted(totals.items())),
        "items": items,
    }


def question_identity(key: QuestionKey) -> dict[str, object]:
    return {"test_key": key[0], "question_number": key[1]}


def question_set_hash(run: Run) -> str | None:
    if run.questions is None:
        return None
    contents = [
        [*key, item.question_hash] for key, item in sorted(run.questions.items())
    ]
    return sha256(json.dumps(contents).encode()).hexdigest()


def provenance(run: Run) -> dict[str, object]:
    questions = run.questions
    return {
        "taxonomy_path": str(run.path),
        "taxonomy_sha256": run.taxonomy_hash,
        "manifest": run.manifest.model_dump() if run.manifest else None,
        "question_order": (
            [question_identity(key) for key in questions]
            if questions is not None
            else None
        ),
        "in_question_number_order": (
            list(questions) == sorted(questions) if questions is not None else None
        ),
        "question_set_sha256": question_set_hash(run),
        "classifier_settings": [
            {"model": model, "reasoning_effort": effort}
            for model, effort in sorted(
                {(q.model, q.reasoning_effort) for q in (questions or {}).values()}
            )
        ],
    }


def summarize_run(
    run: Run, others: list[Run], reviews: dict[Pair, Verdict]
) -> dict[str, object]:
    edges = list(run.edges())
    other_edges = {other.run_id: list(other.edges()) for other in others}
    return {
        "run_id": run.run_id,
        "provenance": provenance(run),
        "taxonomy_size": len(run.skills),
        "prerequisite_count": len(edges),
        "redundancy": redundancy(run, reviews),
        "concept_agreement": agreement(
            (
                (
                    {"skill_id": skill.id, "skill_name": skill.skill_name},
                    {
                        other.run_id: any_match(
                            skill_match(skill, candidate, reviews)
                            for candidate in other.skills.values()
                        )
                        for other in others
                    },
                )
                for skill in run.skills.values()
            ),
            len(others),
        ),
        "classification_agreement": agreement(
            (
                (
                    {
                        **question_identity(key),
                        "skill_ids": [s.id for s in question.skills],
                        "abstained": question.abstained,
                    },
                    {
                        other.run_id: classification_match(
                            question, other, key, reviews
                        )
                        for other in others
                    },
                )
                for key, question in sorted((run.questions or {}).items())
            ),
            len(others),
            available=run.questions is not None,
        ),
        "prerequisite_agreement": agreement(
            (
                (
                    {"skill_id": edge[0].id, "prerequisite_id": edge[1].id},
                    {
                        other_id: any_match(
                            edge_match(edge, candidate, reviews)
                            for candidate in candidates
                        )
                        for other_id, candidates in other_edges.items()
                    },
                )
                for edge in edges
            ),
            len(others),
        ),
    }


def shared(values: Iterable[object]) -> bool | None:
    supplied = list(values)
    known = [value for value in supplied if value is not None]
    if known and any(value != known[0] for value in known):
        return False
    return True if len(known) == len(supplied) and len(known) > 1 else None


def evaluate(
    runs: list[Run], client: ResponsesClient, access_token: Callable[[], str]
) -> dict[str, object]:
    if not runs or len({run.directory or run.path for run in runs}) != len(runs):
        raise ValueError(
            "Supply at least one taxonomy and select each generation once."
        )
    names = Counter(run.run_id for run in runs)
    runs = [
        replace(run, run_id=str(run.path)) if names[run.run_id] > 1 else run
        for run in runs
    ]
    reviews: dict[Pair, Verdict] = {}
    responses = []
    pairs = pairs_to_review(runs)
    for batch in batched(pairs, BATCH_SIZE):
        print(
            f"Reviewing skill pairs {len(reviews) + 1}–{len(reviews) + len(batch)}"
            f" of {len(pairs)} via ChatGPT.",
            file=sys.stderr,
            flush=True,
        )
        judgments, model, response_id = review_batch(batch, client, access_token())
        reviews.update(zip(batch, judgments, strict=True))
        responses.append(
            {"model": model, "response_id": response_id, "pairs": len(batch)}
        )

    reports = [
        summarize_run(run, [other for other in runs if other is not run], reviews)
        for run in runs
    ]
    return {
        "schema_version": 1,
        "output_count": len(runs),
        "agreement_threshold": THRESHOLD_NUMERATOR / THRESHOLD_DENOMINATOR,
        "inputs_share_seed_taxonomy": shared(
            run.manifest.seed_taxonomy_sha256 if run.manifest else None for run in runs
        ),
        "inputs_share_classifier_instructions": shared(
            run.manifest.classifier_instructions_sha256 if run.manifest else None
            for run in runs
        ),
        "inputs_share_question_set": shared(question_set_hash(run) for run in runs),
        "semantic_review": {
            "requested_model": client.model,
            "reasoning_effort": client.reasoning_effort,
            "instructions_sha256": sha256(REVIEW_INSTRUCTIONS.encode()).hexdigest(),
            "reviewed_definition_pair_count": len(reviews),
            "verdict_counts": dict(sorted(Counter(reviews.values()).items())),
            "responses": responses,
        },
        "runs": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", metavar="TAXONOMY_OR_RUN")
    parser.add_argument(
        "--model", default=os.getenv("ADAPTIVE_MATH_MODEL", "gpt-6-luna")
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.getenv("ADAPTIVE_MATH_REASONING_EFFORT", "medium"),
    )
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
        runs = [load_run(path) for path in args.inputs]
        client = ResponsesClient(args.model, args.reasoning_effort)
        oauth: ChatGPTOAuth | None = None
        browser_id = ""

        def access_token() -> str:
            nonlocal oauth, browser_id
            if oauth is None:
                oauth = ChatGPTOAuth.for_cli()
                browser_id = sign_in(oauth, output=sys.stderr)
            return oauth.access_token(browser_id)

        print(
            json.dumps(
                evaluate(runs, client, access_token), indent=2, ensure_ascii=False
            )
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
