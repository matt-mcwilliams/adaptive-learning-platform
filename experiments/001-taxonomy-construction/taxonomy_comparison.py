"""Compare saved taxonomy generations using a supplied map of verdicts."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from itertools import combinations, product
from typing import Literal

from evaluation_config import Verdict
from semantic_review import Pair, pair_verdict, skill_definition, skill_pair
from taxonomy_inputs import (
    QuestionKey,
    QuestionResult,
    Run,
    question_identity,
    question_set_hash,
    run_provenance,
)

from adaptive_math.taxonomy import Skill

type Outcome = Literal[
    "match",
    "different",
    "uncertain",
    "missing",
    "unavailable",
    "abstained",
    "different_question",
]

type ItemComparisons = tuple[dict[str, object], dict[str, Outcome]]

THRESHOLD_NUMERATOR = 2
THRESHOLD_DENOMINATOR = 5


def definition(skill: Skill) -> tuple[str, str]:
    return skill_definition(skill.skill_name, skill.skill_specification)


def question_eligibility(
    left: QuestionResult, right: QuestionResult
) -> Literal["comparable", "different_question", "abstained"]:
    if left.question_hash != right.question_hash:
        return "different_question"
    if left.abstained or right.abstained or not left.skills or not right.skills:
        return "abstained"
    return "comparable"


def pairs_to_review(runs: list[Run]) -> list[Pair]:
    definitions = dict.fromkeys(
        definition(skill) for run in runs for skill in run.skills.values()
    )
    pairs = dict.fromkeys(skill_pair(a, b) for a, b in combinations(definitions, 2))
    for left, right in combinations(runs, 2):
        for key, first in (left.questions or {}).items():
            second = (right.questions or {}).get(key)
            if second is None or question_eligibility(first, second) != "comparable":
                continue
            if len(first.skills) != len(second.skills):
                continue
            for a, b in product(first.skills, second.skills):
                pair = skill_pair(definition(a), definition(b))
                if pair[0] != pair[1]:
                    pairs[pair] = None
    return list(pairs)


def skill_match(left: Skill, right: Skill, reviews: dict[Pair, Verdict]) -> Outcome:
    result = skill_verdict(left, right, reviews)
    if result == "equivalent":
        return "match"
    return "uncertain" if result == "uncertain" else "different"


def skill_verdict(left: Skill, right: Skill, reviews: dict[Pair, Verdict]) -> Verdict:
    return pair_verdict(skill_pair(definition(left), definition(right)), reviews)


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
    if match is None:
        return "missing"
    status = question_eligibility(question, match)
    if status != "comparable":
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
        result = skill_verdict(left, right, reviews)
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
    outcomes: Iterable[ItemComparisons],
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


def concept_comparisons(
    run: Run, others: list[Run], reviews: dict[Pair, Verdict]
) -> Iterable[ItemComparisons]:
    for skill in run.skills.values():
        comparisons = {
            other.run_id: any_match(
                skill_match(skill, candidate, reviews)
                for candidate in other.skills.values()
            )
            for other in others
        }
        yield {"skill_id": skill.id, "skill_name": skill.skill_name}, comparisons


def classification_comparisons(
    run: Run, others: list[Run], reviews: dict[Pair, Verdict]
) -> Iterable[ItemComparisons]:
    for key, question in sorted((run.questions or {}).items()):
        comparisons = {
            other.run_id: classification_match(question, other, key, reviews)
            for other in others
        }
        identity = {
            **question_identity(key),
            "skill_ids": [skill.id for skill in question.skills],
            "abstained": question.abstained,
        }
        yield identity, comparisons


def prerequisite_comparisons(
    edges: list[tuple[Skill, Skill]], others: list[Run], reviews: dict[Pair, Verdict]
) -> Iterable[ItemComparisons]:
    other_edges = {other.run_id: list(other.edges()) for other in others}
    for edge in edges:
        comparisons = {
            run_id: any_match(
                edge_match(edge, candidate, reviews) for candidate in candidates
            )
            for run_id, candidates in other_edges.items()
        }
        yield {"skill_id": edge[0].id, "prerequisite_id": edge[1].id}, comparisons


def summarize_run(
    run: Run, others: list[Run], reviews: dict[Pair, Verdict]
) -> dict[str, object]:
    edges = list(run.edges())
    other_count = len(others)
    return {
        "run_id": run.run_id,
        "provenance": run_provenance(run),
        "taxonomy_size": len(run.skills),
        "prerequisite_count": len(edges),
        "redundancy": redundancy(run, reviews),
        "concept_agreement": agreement(
            concept_comparisons(run, others, reviews), other_count
        ),
        "classification_agreement": agreement(
            classification_comparisons(run, others, reviews),
            other_count,
            available=run.questions is not None,
        ),
        "prerequisite_agreement": agreement(
            prerequisite_comparisons(edges, others, reviews), other_count
        ),
    }


def inputs_agree(values: Iterable[object]) -> bool | None:
    supplied = list(values)
    known = [value for value in supplied if value is not None]
    if known and any(value != known[0] for value in known):
        return False
    return True if len(known) == len(supplied) and len(known) > 1 else None


def validate_runs(runs: list[Run]) -> list[Run]:
    if not runs or len({run.directory or run.path for run in runs}) != len(runs):
        raise ValueError(
            "Supply at least one taxonomy and select each generation once."
        )
    names = Counter(run.run_id for run in runs)
    return [
        replace(run, run_id=str(run.path)) if names[run.run_id] > 1 else run
        for run in runs
    ]


def compare_taxonomies(
    runs: list[Run], reviews: dict[Pair, Verdict]
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "output_count": len(runs),
        "agreement_threshold": THRESHOLD_NUMERATOR / THRESHOLD_DENOMINATOR,
        "inputs_share_seed_taxonomy": inputs_agree(
            run.manifest.seed_taxonomy_sha256 if run.manifest else None for run in runs
        ),
        "inputs_share_classifier_instructions": inputs_agree(
            run.manifest.classifier_instructions_sha256 if run.manifest else None
            for run in runs
        ),
        "inputs_share_question_set": inputs_agree(
            question_set_hash(run) for run in runs
        ),
        "runs": [
            summarize_run(run, [other for other in runs if other is not run], reviews)
            for run in runs
        ],
    }
