import json
import re
from pathlib import Path

import pytest

from adaptive_math.classification import (
    InvalidProposal,
    QuestionClassifier,
    QuestionData,
    TaxonomyChanged,
)
from adaptive_math.classification.openai import INSTRUCTIONS
from adaptive_math.classification.service import ModelProposal
from adaptive_math.taxonomy import Taxonomy

QUESTION = QuestionData(text="Solve √x − 9 = 8 for x.", images=[])


def skill(skill_id, *prerequisites):
    return {
        "id": skill_id,
        "skill_name": skill_id.replace("-", " ").capitalize(),
        "skill_specification": f"Apply {skill_id}.\nExample: Work a related problem.",
        "prerequisite_ids": list(prerequisites),
    }


def model_proposal(proposal):
    return ModelProposal(json.dumps(proposal), "test-model", "medium", "resp-test")


@pytest.fixture
def classifier(tmp_path):
    path = tmp_path / "taxonomy.jsonl"
    path.touch()
    taxonomy = Taxonomy(path)
    taxonomy.add_skill(skill("addition"))
    taxonomy.save()
    return QuestionClassifier(path, tmp_path / "history")


@pytest.mark.parametrize(
    ("index", "direct_id", "added_ids"),
    [
        (0, "evaluate-negative-integer-powers", []),
        (1, "linear-equation-two-step", []),
        (2, "evaluate-rational-powers-positive-bases", []),
        (3, "find-coordinate-midpoint", ["find-coordinate-midpoint"]),
    ],
)
def test_canonical_prompt_proposals_validate(classifier, index, direct_id, added_ids):
    examples = re.findall(
        r"^Item: ([^\n]+)\n.*?^```json\n(.*?)\n^```$",
        INSTRUCTIONS,
        re.MULTILINE | re.DOTALL,
    )
    assert len(examples) == 4
    item, output = examples[index]

    taxonomy = Taxonomy(classifier.taxonomy_path)
    for seed_skill in (
        skill("evaluate-positive-integer-powers"),
        skill("evaluate-negative-integer-powers", "evaluate-positive-integer-powers"),
        skill("evaluate-unit-fraction-powers"),
        skill(
            "evaluate-rational-powers-positive-bases",
            "evaluate-unit-fraction-powers",
            "evaluate-negative-integer-powers",
        ),
        skill("linear-equation-one-step-add-subtract"),
        skill("linear-equation-one-step-multiply-divide"),
        skill(
            "linear-equation-two-step",
            "linear-equation-one-step-add-subtract",
            "linear-equation-one-step-multiply-divide",
        ),
    ):
        taxonomy.add_skill(seed_skill)
    taxonomy.save()

    record = classifier.classify(
        QuestionData(text=item, images=[]),
        lambda *_: ModelProposal(output, "test-model", "medium", "resp-test"),
    )

    assert [skill.id for skill in record.directly_tested_skills] == [direct_id]
    assert [skill.id for skill in record.proposal.additions] == added_ids
    assert record.proposal.updates == []
    assert record.proposal.manual_review == []
    assert (record.taxonomy_before != record.taxonomy_after) == bool(added_ids)


@pytest.fixture
def proposal():
    return {
        "solutions": [
            {
                "name": "Isolate and square",
                "steps": [
                    {
                        "description": "Add 9 to both sides.",
                        "skill_id": "addition",
                        "test_taking_strategy": False,
                    },
                    {
                        "description": "Apply the inverse of the square root.",
                        "skill_id": "radical-equations",
                        "test_taking_strategy": False,
                    },
                    {
                        "description": "Evaluate the square of 17.",
                        "skill_id": "square",
                        "test_taking_strategy": False,
                    },
                ],
            }
        ],
        "directly_tested": [
            {
                "skill_id": "radical-equations",
                "reason": "The requested result solves the equation.",
            }
        ],
        "additions": [
            skill("radical-equations", "addition", "square"),
            skill("square"),
        ],
        "updates": [
            {
                "skill": {
                    **skill("addition"),
                    "skill_specification": "Add two numbers.\nExample: 8 + 9.",
                },
                "reason": "Provide a clearer scope.",
            }
        ],
        "manual_review": [
            {
                "operation": "split",
                "skill_ids": ["addition"],
                "reason": "Check the scope in review.",
            }
        ],
        "abstention_reason": None,
    }


def test_updates_existing_skill_and_returns_only_direct_objectives(
    classifier, proposal
):
    def propose(question, taxonomy):
        assert question == QUESTION
        assert [skill.id for skill in taxonomy] == ["addition"]
        return model_proposal(proposal)

    result = classifier.classify_question(QUESTION, propose)
    assert [skill.id for skill in result] == ["radical-equations"]
    taxonomy = Taxonomy(classifier.taxonomy_path)
    assert taxonomy.get_skill("addition").skill_specification.startswith(
        "Add two numbers."
    )
    assert [skill.id for skill in taxonomy.get_prerequisites("radical-equations")] == [
        "addition",
        "square",
    ]
    assert [skill.id for skill in taxonomy.get_taxonomy()] == [
        "addition",
        "radical-equations",
        "square",
    ]
    (path,) = (classifier.history_path / "classifications").glob("*.json")
    assert (
        json.loads(path.read_text())["proposal"]["manual_review"]
        == proposal["manual_review"]
    )

    before = classifier.taxonomy_path.stat().st_ino
    reuse = {**proposal, "additions": [], "updates": []}
    record = classifier.classify(QUESTION, lambda *_: model_proposal(reuse))
    assert record.taxonomy_before == record.taxonomy_after
    assert classifier.taxonomy_path.stat().st_ino == before


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate skill",
        "missing prerequisite",
        "cycle",
        "redundant prerequisite",
        "missing step skill",
        "missing direct skill",
        "unknown manual skill",
        "bad update",
        "duplicate direct skill",
        "abstention with changes",
        "step without a skill",
    ],
)
def test_invalid_proposal_does_not_save_any_part(classifier, proposal, problem):
    if problem == "duplicate skill":
        proposal["additions"].append(skill("addition"))
    elif problem == "missing prerequisite":
        proposal["additions"][1]["prerequisite_ids"] = ["absent"]
    elif problem == "cycle":
        proposal["additions"][1]["prerequisite_ids"] = ["radical-equations"]
    elif problem == "redundant prerequisite":
        proposal["additions"][1]["prerequisite_ids"] = ["addition"]
    elif problem == "missing step skill":
        proposal["solutions"][0]["steps"][0]["skill_id"] = "absent"
    elif problem == "missing direct skill":
        proposal["directly_tested"][0]["skill_id"] = "absent"
    elif problem == "unknown manual skill":
        proposal["manual_review"][0]["skill_ids"] = ["absent"]
    elif problem == "bad update":
        proposal["updates"][0]["skill"]["id"] = "absent"
    elif problem == "duplicate direct skill":
        proposal["directly_tested"] *= 2
    elif problem == "abstention with changes":
        proposal["abstention_reason"] = "The question is unclear."
    elif problem == "step without a skill":
        proposal["solutions"][0]["steps"][0]["skill_id"] = None

    before = classifier.taxonomy_path.read_bytes()
    with pytest.raises(InvalidProposal):
        classifier.classify(QUESTION, lambda *_: model_proposal(proposal))
    assert classifier.taxonomy_path.read_bytes() == before
    assert not (classifier.history_path / "versions").exists()
    assert not (classifier.history_path / "classifications").exists()


def test_abstention_preserves_taxonomy_and_keeps_reason(classifier, proposal):
    abstention = {field: [] for field in proposal}
    abstention["abstention_reason"] = "Part of the equation is missing."
    original = classifier.taxonomy_path.read_bytes()

    record = classifier.classify(QUESTION, lambda *_: model_proposal(abstention))
    assert record.directly_tested_skills == []
    assert record.taxonomy_before == record.taxonomy_after
    assert classifier.taxonomy_path.read_bytes() == original
    assert record.proposal.abstention_reason == abstention["abstention_reason"]


def test_rejects_stale_proposal(classifier, proposal):
    def propose(*_):
        taxonomy = Taxonomy(classifier.taxonomy_path)
        taxonomy.add_skill(skill("division"))
        taxonomy.save()
        return model_proposal(proposal)

    with pytest.raises(TaxonomyChanged):
        classifier.classify(QUESTION, propose)
    assert [
        skill.id for skill in Taxonomy(classifier.taxonomy_path).get_taxonomy()
    ] == ["addition", "division"]
    assert not (classifier.history_path / "classifications").exists()


def test_failed_live_save_can_be_retried(classifier, proposal, monkeypatch):
    original = classifier.taxonomy_path.read_bytes()

    def fail_save(self):
        raise OSError("injected save failure")

    with monkeypatch.context() as patch:
        patch.setattr(Taxonomy, "save", fail_save)
        with pytest.raises(OSError, match="injected save failure"):
            classifier.classify(QUESTION, lambda *_: model_proposal(proposal))

    assert classifier.taxonomy_path.read_bytes() == original
    assert not list((classifier.history_path / "classifications").glob("*.json"))
    classifier.classify(QUESTION, lambda *_: model_proposal(proposal))
    assert classifier.taxonomy_path.read_bytes() != original


def test_recovers_archive_if_publication_fails_after_live_save(
    classifier, proposal, monkeypatch
):
    original_replace = Path.replace

    def fail_publication(self, target):
        if self.name == "pending.json":
            raise OSError("injected publication failure")
        return original_replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_publication)
        with pytest.raises(OSError, match="injected publication failure"):
            classifier.classify(QUESTION, lambda *_: model_proposal(proposal))

    archive = classifier.history_path / "classifications"
    assert (archive / "pending.json").exists()
    assert Taxonomy(classifier.taxonomy_path).get_skill("radical-equations")

    reuse = {**proposal, "additions": [], "updates": []}
    classifier.classify(QUESTION, lambda *_: model_proposal(reuse))
    assert not (archive / "pending.json").exists()
    assert len(list(archive.glob("*.json"))) == 2
