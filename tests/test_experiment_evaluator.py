import importlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from adaptive_math.chatgpt.responses import ModelResponse, ResponsesClient
from adaptive_math.classification.service import ClassificationRecord
from adaptive_math.taxonomy import Skill
from adaptive_math.taxonomy.store import serialize_taxonomy

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments/001-taxonomy-construction/evaluate.py"
)


@pytest.fixture
def evaluator(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    return importlib.import_module("evaluate")


def skill(skill_id, specification, prerequisites=()):
    return Skill(
        id=skill_id,
        skill_name=specification,
        skill_specification=specification,
        prerequisite_ids=prerequisites,
    )


def make_generation(tmp_path, name, skills, questions=None, *, changed_text=()):
    output = tmp_path / f"{name}-taxonomy.jsonl"
    taxonomy = serialize_taxonomy(skills)
    output.write_bytes(taxonomy)
    if questions is None:
        return output

    directory = tmp_path / name
    history = directory / "classifications"
    history.mkdir(parents=True)
    version = sha256(taxonomy).hexdigest()
    index = []
    for number, directly_tested in questions.items():
        suffix = " (changed)" if number in changed_text else ""
        record = ClassificationRecord(
            id=uuid4(),
            created_at=datetime.now(UTC),
            question={
                "text": f"Private fixture {number}{suffix}",
                "images": [],
            },
            proposal={
                "solutions": [],
                "directly_tested": [
                    {"skill_id": s.id, "reason": "Fixture"}
                    for s in directly_tested or []
                ],
                "additions": [],
                "updates": [],
                "manual_review": [],
                "abstention_reason": "Fixture" if directly_tested is None else None,
            },
            directly_tested_skills=directly_tested or [],
            taxonomy_before=version,
            taxonomy_after=version,
            model="fixture-classifier",
            reasoning_effort="medium",
            response_id="fixture-classification",
        )
        (history / f"{record.id}.json").write_text(record.model_dump_json())
        index.append(
            {
                "testKey": "test",
                "questionNumber": number,
                "classification_id": str(record.id),
            }
        )
    (directory / "questions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in index)
    )
    (directory / "run.json").write_text(
        json.dumps(
            {
                "dataset": f"{name}.jsonl",
                "dataset_sha256": name,
                "question_count": len(questions),
                "seed_taxonomy_sha256": "seed"
                if name != "reversed"
                else "different seed",
                "classifier_instructions_sha256": "prompt",
            }
        )
    )
    (directory / "taxonomy.jsonl").write_bytes(taxonomy)
    return output


class FixtureReviewer(ResponsesClient):
    def __init__(self, verdicts=()):
        super().__init__()
        self.verdicts = {frozenset([a, b]): verdict for a, b, verdict in verdicts}
        self.calls = []

    def complete(self, messages, *, access_token, schema, schema_name):
        assert access_token == "fixture"
        assert schema_name == "taxonomy_pair_review"
        assert schema["additionalProperties"] is False
        assert "Private fixture" not in messages[1]["content"]
        content = json.loads(messages[1]["content"])
        definitions = content["definitions"]
        self.calls.extend(
            tuple(definitions[index][1] for index in pair) for pair in content["pairs"]
        )
        # Reverse response order to verify alignment by index.
        judgments = []
        for index, (a, b) in reversed(list(enumerate(content["pairs"]))):
            pair = frozenset([definitions[a][1], definitions[b][1]])
            judgments.append(
                {"index": index, "verdict": self.verdicts.get(pair, "distinct")}
            )
        return ModelResponse(json.dumps({"judgments": judgments}), self.model, "review")


def test_all_six_metrics_with_shuffled_and_partial_runs(evaluator, tmp_path):
    ratio = skill("ratio", "Interpret ratios")
    copy = skill("copy", ratio.skill_specification)
    rate = skill("rate", "Calculate a unit rate", ("ratio",))
    broad = skill("broad", "Interpret ratios and calculate rates")
    synonym_ratio = skill("renamed-ratio", "Interpret part-to-part ratios")
    synonym_rate = skill("renamed-rate", "Find rates per unit", ("renamed-ratio",))
    reverse_ratio = skill("reverse-ratio", ratio.skill_specification, ("reverse-rate",))
    reverse_rate = skill("reverse-rate", rate.skill_specification)
    distance = skill("distance", "Find a distance")
    paths = [
        make_generation(
            tmp_path,
            "ordered",
            [ratio, copy, rate, broad],
            {1: [rate, ratio], 2: [rate]},
        ),
        make_generation(
            tmp_path,
            "shuffled",
            [synonym_ratio, synonym_rate],
            {2: None, 1: [synonym_ratio, synonym_rate]},
        ),
        make_generation(
            tmp_path,
            "reversed",
            [reverse_ratio, reverse_rate],
            {2: [reverse_rate], 1: [reverse_ratio, reverse_rate]},
            changed_text=(2,),
        ),
        make_generation(tmp_path, "incomplete", [distance], {1: [distance]}),
        make_generation(tmp_path, "standalone", [distance]),
        make_generation(tmp_path, "empty", []),
    ]
    reviewer = FixtureReviewer(
        [
            (
                ratio.skill_specification,
                synonym_ratio.skill_specification,
                "equivalent",
            ),
            (rate.skill_specification, synonym_rate.skill_specification, "equivalent"),
            (ratio.skill_specification, broad.skill_specification, "redundant_overlap"),
            (rate.skill_specification, broad.skill_specification, "uncertain"),
        ]
    )
    runs = [evaluator.load_run(path) for path in paths]
    report = evaluator.evaluate(runs, reviewer, lambda: "fixture")
    ordered, shuffled, _, _, standalone, _ = report["runs"]

    assert report["output_count"] == 6
    assert report["inputs_share_seed_taxonomy"] is False
    assert report["inputs_share_classifier_instructions"] is None
    assert report["inputs_share_question_set"] is False
    assert ordered["provenance"]["in_question_number_order"] is True
    assert shuffled["provenance"]["in_question_number_order"] is False
    assert ordered["taxonomy_size"] == 4
    assert ordered["prerequisite_count"] == 1

    redundancy = ordered["redundancy"]
    assert redundancy["pairs_checked"] == 6
    assert redundancy["equivalent_pair_count"] == 1
    assert redundancy["redundant_overlap_pair_count"] == 2
    assert redundancy["uncertain_pair_count"] == 1
    assert redundancy["flagged_pair_fraction"] == 0.5
    assert redundancy["has_redundancy"] is True

    concepts = ordered["concept_agreement"]
    assert concepts["required_matching_other_output_count"] == 2
    assert concepts["included_item_count"] == 3
    ratio_result, _, _, broad_result = concepts["items"]
    assert ratio_result["matching_other_output_fraction"] == 0.4
    assert ratio_result["included"] is True
    assert broad_result["included"] is False

    classes = ordered["classification_agreement"]
    assert classes["included_item_count"] == 1
    first, second = classes["items"]
    assert first["matching_other_output_count"] == 2
    assert first["included"] is True
    assert second["comparison_by_output"] == {
        "shuffled": "abstained",
        "reversed": "different_question",
        "incomplete": "missing",
        "standalone": "unavailable",
        "empty": "unavailable",
    }
    assert standalone["classification_agreement"]["available"] is False

    prerequisites = ordered["prerequisite_agreement"]
    assert prerequisites["included_item_count"] == 0
    (edge,) = prerequisites["items"]
    assert edge["matching_other_output_count"] == 1
    assert edge["comparison_by_output"]["reversed"] == "different"
    assert edge["included"] is False
    assert len(reviewer.calls) == len(set(reviewer.calls))
    assert report["semantic_review"]["reviewed_definition_pair_count"] == len(
        reviewer.calls
    )


def test_classification_uses_the_recorded_scope(evaluator, tmp_path):
    rate = skill("rate", "Calculate a unit rate")
    changed = skill("rate", "Calculate any average")
    equivalent = skill("unit-rate", "Find rates per unit")
    a = make_generation(tmp_path, "a", [changed], {1: [rate]})
    b = make_generation(tmp_path, "b", [equivalent], {1: [equivalent]})
    reviewer = FixtureReviewer(
        [
            (rate.skill_specification, equivalent.skill_specification, "equivalent"),
        ]
    )
    left, _ = evaluator.evaluate(
        [evaluator.load_run(a), evaluator.load_run(b)], reviewer, lambda: "fixture"
    )["runs"]
    assert left["classification_agreement"]["included_item_count"] == 1
    assert left["concept_agreement"]["included_item_count"] == 0


def test_full_matching_can_reassign_a_match_and_requires_distinct_partners(evaluator):
    assert evaluator.has_full_matching(
        [["match", "match"], ["match", "different"]], {"match"}
    )
    matrix = [["match", "uncertain"], ["match", "different"]]
    assert not evaluator.has_full_matching(matrix, {"match"})
    assert evaluator.has_full_matching(matrix, {"match", "uncertain"})
    assert not evaluator.has_full_matching(
        [["match", "different"], ["match", "different"]], {"match", "uncertain"}
    )


def test_review_requires_one_symmetric_verdict_per_pair(evaluator):
    client = FixtureReviewer()
    client.complete = lambda *args, **kwargs: ModelResponse(
        '{"judgments":[{"index":0,"verdict":"distinct"},'
        '{"index":0,"verdict":"equivalent"}]}',
        "fixture",
        "response",
    )
    pairs = ((("One", "First skill"), ("Two", "Second skill")),)
    with pytest.raises(ValueError, match="exactly one judgment per skill pair"):
        evaluator.review_batch(pairs, client, "fixture")


def test_rejects_taxonomy_that_differs_from_its_classification_history(
    evaluator, tmp_path
):
    ratio = skill("ratio", "Interpret ratios")
    output = make_generation(tmp_path, "fixture", [ratio], {1: [ratio]})
    output.write_bytes(serialize_taxonomy([skill("units", "Convert units")]))
    with pytest.raises(ValueError, match="final taxonomy differs"):
        evaluator.load_run(output)


def test_same_generation_cannot_vote_twice(evaluator, tmp_path):
    ratio = skill("ratio", "Interpret ratios")
    output = make_generation(tmp_path, "fixture", [ratio], {1: [ratio]})
    runs = [evaluator.load_run(path) for path in [output, tmp_path / "fixture"]]
    with pytest.raises(ValueError, match="select each generation once"):
        evaluator.evaluate(
            runs, FixtureReviewer(), lambda: pytest.fail("unexpected sign-in")
        )


def test_cli_accepts_multiple_paths_and_writes_json(tmp_path):
    paths = [
        make_generation(tmp_path, name, [skill(name, "Interpret ratios")])
        for name in ("one", "two", "three")
    ]
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--model", "fixture-model", *map(str, paths)],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert result.stderr == ""
    assert report["output_count"] == 3
    assert report["semantic_review"]["requested_model"] == "fixture-model"
    assert report["semantic_review"]["responses"] == []
    assert report["runs"][0]["concept_agreement"]["included_item_count"] == 1


def test_cli_uses_chatgpt_for_semantic_review(evaluator, monkeypatch, tmp_path, capsys):
    paths = [
        make_generation(tmp_path, "first", [skill("ratio", "Interpret ratios")]),
        make_generation(tmp_path, "second", [skill("rate", "Find unit rates")]),
    ]
    reviewer = FixtureReviewer()

    class OAuthFixture:
        def access_token(self, browser_id):
            assert browser_id == "browser"
            return "fixture"

    def sign_in(oauth, *, output):
        assert isinstance(oauth, OAuthFixture)
        print("fixture sign-in prompt", file=output)
        return "browser"

    def client(model, reasoning_effort):
        assert (model, reasoning_effort) == ("gpt-6-luna", "medium")
        return reviewer

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *map(str, paths)])
    monkeypatch.delenv("ADAPTIVE_MATH_MODEL", raising=False)
    monkeypatch.delenv("ADAPTIVE_MATH_REASONING_EFFORT", raising=False)
    monkeypatch.setattr(evaluator.ChatGPTOAuth, "for_cli", lambda: OAuthFixture())
    monkeypatch.setattr(evaluator, "ResponsesClient", client)
    monkeypatch.setattr(evaluator, "sign_in", sign_in)

    evaluator.main()

    result = capsys.readouterr()
    assert "fixture sign-in prompt" in result.err
    review = json.loads(result.out)["semantic_review"]
    assert review["reviewed_definition_pair_count"] == 1
    assert review["verdict_counts"] == {"distinct": 1}


def test_cli_sign_out_ends_saved_session_without_loading_inputs(
    evaluator, monkeypatch, capsys
):
    oauth = Mock()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--sign-out"])
    monkeypatch.setattr(evaluator.ChatGPTOAuth, "for_cli", lambda: oauth)

    evaluator.main()

    oauth.sign_out_saved_session.assert_called_once_with()
    output = capsys.readouterr()
    assert output.out == ""
    assert "Signed out" in output.err


def test_cli_resumes_without_starting_browser_sign_in(evaluator, monkeypatch, capsys):
    runner = importlib.import_module("run")
    monkeypatch.setattr(runner, "HTTPServer", Mock(side_effect=AssertionError))
    oauth = Mock()
    oauth.resume.return_value = True

    browser_id = evaluator.sign_in(oauth)

    oauth.resume.assert_called_once_with(browser_id)
    oauth.start.assert_not_called()
    assert capsys.readouterr().out == ""


def test_single_run_has_no_cross_run_denominator(evaluator, tmp_path):
    path = make_generation(tmp_path, "only", [skill("ratio", "Interpret ratios")])
    report = evaluator.evaluate(
        [evaluator.load_run(path)],
        FixtureReviewer(),
        lambda: pytest.fail("unexpected sign-in"),
    )
    concept = report["runs"][0]["concept_agreement"]
    assert concept["other_output_count"] == 0
    assert concept["required_matching_other_output_count"] is None
    assert concept["items"][0]["included"] is None
