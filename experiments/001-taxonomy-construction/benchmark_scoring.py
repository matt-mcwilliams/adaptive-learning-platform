"""Read hand-reviewed cases and score verdicts without a model client."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from evaluation_config import Verdict
from pydantic import BaseModel, ConfigDict, ValidationError
from semantic_review import Definition, Pair, skill_definition, skill_pair

from adaptive_math.taxonomy.skill import NonBlankString

VERDICTS: tuple[Verdict, ...] = (
    "equivalent",
    "redundant_overlap",
    "distinct",
    "uncertain",
)


class ReviewSkill(BaseModel):
    model_config = ConfigDict(strict=True)
    skill_name: NonBlankString
    skill_specification: NonBlankString

    def definition(self) -> Definition:
        return skill_definition(self.skill_name, self.skill_specification)


class SavedJudgment(BaseModel):
    model_config = ConfigDict(strict=True)
    verdict: Verdict
    model: NonBlankString
    reasoning_effort: NonBlankString
    response_id: object = None
    usage: object = None


class ReviewedPair(BaseModel):
    model_config = ConfigDict(strict=True)
    pair_id: NonBlankString
    category: NonBlankString
    manual_verdict: Verdict
    left: ReviewSkill
    right: ReviewSkill
    luna: SavedJudgment

    def pair(self) -> Pair:
        return skill_pair(self.left.definition(), self.right.definition())


def load_reviews(path: Path) -> tuple[list[ReviewedPair], str]:
    data = path.read_bytes()
    rows = []
    pair_ids = set()
    for line_number, line in enumerate(data.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = ReviewedPair.model_validate_json(line)
        except ValidationError:
            raise ValueError(
                f"{path}:{line_number}: invalid skill-pair review"
            ) from None
        if row.pair_id in pair_ids:
            raise ValueError(f"{path}:{line_number}: duplicate pair_id {row.pair_id}")
        pair_ids.add(row.pair_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no skill-pair reviews found")
    return rows, sha256(data).hexdigest()


def score(rows: list[ReviewedPair], predictions: list[Verdict]) -> dict[str, object]:
    matrix = {label: dict.fromkeys(VERDICTS, 0) for label in VERDICTS}
    category_totals: Counter[str] = Counter()
    category_matches: Counter[str] = Counter()
    pairs = []
    for row, predicted in zip(rows, predictions, strict=True):
        expected = row.manual_verdict
        matches = expected == predicted
        matrix[expected][predicted] += 1
        category_totals[row.category] += 1
        category_matches[row.category] += matches
        pairs.append(
            {
                "pair_id": row.pair_id,
                "category": row.category,
                "manual_verdict": expected,
                "evaluator_verdict": predicted,
                "matches": matches,
            }
        )

    by_verdict = {}
    for label in VERDICTS:
        support = sum(matrix[label].values())
        predicted_count = sum(counts[label] for counts in matrix.values())
        correct = matrix[label][label]
        by_verdict[label] = {
            "support": support,
            "predicted_count": predicted_count,
            "precision": correct / predicted_count if predicted_count else None,
            "recall": correct / support if support else None,
            "f1": 2 * correct / (support + predicted_count)
            if support + predicted_count
            else None,
        }
    match_count = sum(matrix[label][label] for label in VERDICTS)
    return {
        "pair_count": len(rows),
        "match_count": match_count,
        "accuracy": match_count / len(rows),
        "confusion_matrix": matrix,
        "by_verdict": by_verdict,
        "by_category": {
            category: {
                "pair_count": total,
                "match_count": category_matches[category],
                "accuracy": category_matches[category] / total,
            }
            for category, total in sorted(category_totals.items())
        },
        "pairs": pairs,
    }


def score_saved(rows: list[ReviewedPair]) -> dict[str, object]:
    # The legacy file format treated these fields as optional metadata.
    provenance = []
    for row in rows:
        saved = row.luna
        provenance.append(
            {
                "pair_id": row.pair_id,
                "model": saved.model,
                "reasoning_effort": saved.reasoning_effort,
                "response_id": saved.response_id
                if isinstance(saved.response_id, str)
                else None,
                "usage": saved.usage if isinstance(saved.usage, dict) else None,
            }
        )
    return {
        "settings": [
            {"model": model, "reasoning_effort": effort}
            for model, effort in sorted(
                {(row.luna.model, row.luna.reasoning_effort) for row in rows}
            )
        ],
        "judgment_provenance": provenance,
        **score(rows, [row.luna.verdict for row in rows]),
    }
