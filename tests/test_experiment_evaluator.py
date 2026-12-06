import importlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import DEFAULT, Mock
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
        super().__init__(model="gpt-6-luna")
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
    report = evaluator.evaluate(
        runs, evaluator.EvaluationConfig(), reviewer, lambda: "fixture"
    )
    ordered, shuffled, _, _, standalone, _ = report["runs"]

    assert report["output_count"] == 6
    assert report["inputs_share_seed_taxonomy"] is False
    assert report["inputs_share_classifier_instructions"] is None
    assert report["inputs_share_question_set"] is False
    assert ordered["provenance"]["in_question_number_order"] is True
    assert shuffled["provenance"]["in_question_number_order"] is False
    directory = paths[0].with_name("ordered")
    history = ordered["provenance"]["history_file_sha256"]
    artifacts = [directory / "run.json", directory / "questions.jsonl"]
    artifacts.extend((directory / "classifications").glob("*.json"))
    assert history == {
        str(path.relative_to(directory)): sha256(path.read_bytes()).hexdigest()
        for path in artifacts
    }
    assert (
        ordered["provenance"]["taxonomy_sha256"]
        == sha256(paths[0].read_bytes()).hexdigest()
    )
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
        [evaluator.load_run(a), evaluator.load_run(b)],
        evaluator.EvaluationConfig(),
        reviewer,
        lambda: "fixture",
    )["runs"]
    assert left["classification_agreement"]["included_item_count"] == 1
    assert left["concept_agreement"]["included_item_count"] == 0


def test_full_matching_can_reassign_a_match_and_requires_distinct_partners(evaluator):
    compare = importlib.import_module("taxonomy_comparison")
    assert compare.has_full_matching(
        [["match", "match"], ["match", "different"]], {"match"}
    )
    matrix = [["match", "uncertain"], ["match", "different"]]
    assert not compare.has_full_matching(matrix, {"match"})
    assert compare.has_full_matching(matrix, {"match", "uncertain"})
    assert not compare.has_full_matching(
        [["match", "different"], ["match", "different"]], {"match", "uncertain"}
    )


def test_review_retries_only_the_batch_with_invalid_judgment_indices(evaluator):
    client = FixtureReviewer()
    pairs = [((str(n), "First skill"), ("Z", "Second skill")) for n in range(5)]
    config = evaluator.EvaluationConfig(batch_size=2)
    progress = StringIO()
    judgments = [
        [(0, "distinct"), (1, "equivalent")],
        [(0, "equivalent"), (0, "equivalent")],
        [(0, "equivalent")],
        [(0, "equivalent"), (2, "equivalent")],
        [(1, "uncertain"), (0, "redundant_overlap")],
        [(0, "distinct")],
    ]
    attempts = [
        ModelResponse(
            json.dumps({"judgments": [{"index": i, "verdict": v} for i, v in batch]}),
            client.model,
            f"response-{number}",
            {"total_tokens": number},
        )
        for number, batch in enumerate(judgments, start=1)
    ]
    client.complete = Mock(side_effect=attempts)

    reviews, report = evaluator.review_pairs(
        pairs, config, client, lambda: "fixture", progress=progress
    )

    assert reviews == dict(
        zip(
            pairs,
            ["distinct", "equivalent", "redundant_overlap", "uncertain", "distinct"],
            strict=True,
        )
    )
    first, failed, missing, out_of_range, retried, last = client.complete.call_args_list
    assert failed == missing == out_of_range == retried
    assert first.args != retried.args != last.args
    assert [r["response_id"] for r in report["responses"]] == [
        "response-1",
        "response-5",
        "response-6",
    ]
    assert [r["output"] for r in report["rejected_responses"]] == [
        response.text for response in attempts[1:4]
    ]
    for attempt, rejected in enumerate(report["rejected_responses"], start=2):
        assert rejected["batch"] == 2
        assert rejected["request_sha256"] == report["responses"][1]["request_sha256"]
        assert rejected["usage"] == {"total_tokens": attempt}
    retry_lines = [
        line for line in progress.getvalue().splitlines() if "Retrying" in line
    ]
    assert [line.split(" Retrying ")[1] for line in retry_lines] == [
        f"skill pairs 3–4 of 5 (repetition 1/1, attempt {attempt})."
        for attempt in range(2, 5)
    ]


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
            runs,
            evaluator.EvaluationConfig(),
            FixtureReviewer(),
            lambda: pytest.fail("unexpected sign-in"),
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
    invalid = ModelResponse('{"judgments":[]}', reviewer.model, "invalid")
    reviewer.complete = Mock(wraps=reviewer.complete, side_effect=[invalid, DEFAULT])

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
    cli = importlib.import_module("evaluation_cli")
    monkeypatch.setattr(cli, "sign_in", sign_in)

    evaluator.main()

    result = capsys.readouterr()
    assert "fixture sign-in prompt" in result.err
    assert "ChatGPT did not return exactly one judgment per skill pair." in result.err
    assert "Retrying skill pairs" in result.err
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

    browser_id = runner.sign_in(oauth)

    oauth.resume.assert_called_once_with(browser_id)
    oauth.start.assert_not_called()
    assert capsys.readouterr().out == ""


def test_single_run_has_no_cross_run_denominator(evaluator, tmp_path):
    path = make_generation(tmp_path, "only", [skill("ratio", "Interpret ratios")])
    report = evaluator.evaluate(
        [evaluator.load_run(path)],
        evaluator.EvaluationConfig(),
        FixtureReviewer(),
        lambda: pytest.fail("unexpected sign-in"),
    )
    concept = report["runs"][0]["concept_agreement"]
    assert concept["other_output_count"] == 0
    assert concept["required_matching_other_output_count"] is None
    assert concept["items"][0]["included"] is None


@pytest.fixture
def benchmark_file(tmp_path):
    def write(rows):
        path = tmp_path / "review.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    return write


def review_row(pair_id, category, left, right, manual, saved):
    return {
        "pair_id": pair_id,
        "category": category,
        "manual_verdict": manual,
        "rationale": "Private fixture rationale",
        "left": {"skill_name": left, "skill_specification": left},
        "right": {"skill_name": right, "skill_specification": right},
        "luna": {
            "verdict": saved,
            "model": "saved-model",
            "reasoning_effort": "medium",
            "response_id": "saved-response",
        },
    }


def test_benchmark_scores_saved_judgments_via_cli(benchmark_file):
    path = benchmark_file(
        [
            review_row("pair-2", "related", "Rates", "Ratios", "distinct", "distinct"),
            review_row(
                "pair-1", "related", "Means", "Medians", "distinct", "uncertain"
            ),
            review_row(
                "pair-3", "equivalent", "Mean", "Average", "equivalent", "distinct"
            ),
        ]
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT.with_name("evaluator.py")), str(path)],
        capture_output=True,
        text=True,
        check=True,
    )

    report = json.loads(result.stdout)
    assert result.stderr == ""
    assert "live" not in report
    assert report["review_file_sha256"] == sha256(path.read_bytes()).hexdigest()
    saved = report["saved"]
    assert saved["pair_count"] == 3
    assert saved["match_count"] == 1
    assert saved["accuracy"] == pytest.approx(1 / 3)
    assert saved["confusion_matrix"]["distinct"] == {
        "equivalent": 0,
        "redundant_overlap": 0,
        "distinct": 1,
        "uncertain": 1,
    }
    assert saved["by_verdict"]["distinct"] == {
        "support": 2,
        "predicted_count": 2,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    assert saved["by_verdict"]["uncertain"]["recall"] is None
    assert saved["by_verdict"]["equivalent"]["precision"] is None
    assert saved["by_category"]["related"]["accuracy"] == 0.5
    assert [row["pair_id"] for row in saved["pairs"]] == ["pair-2", "pair-1", "pair-3"]


def test_live_benchmark_uses_evaluator_without_sending_labels(
    evaluator, benchmark_file, monkeypatch, capsys
):
    benchmark_cli = importlib.import_module("evaluator")
    cli = importlib.import_module("evaluation_cli")
    config_module = importlib.import_module("evaluation_config")
    path = benchmark_file(
        [
            review_row(
                "pair-2", "equivalent", "Rate", "Unit rate", "equivalent", "distinct"
            ),
            review_row("pair-1", "distinct", "Angle", "Mean", "distinct", "distinct"),
            review_row(
                "pair-3", "equivalent", "Sums", " Sums ", "equivalent", "equivalent"
            ),
        ]
    )
    reviewer = FixtureReviewer([("Rate", "Unit rate", "equivalent")])
    reviewer.model, reviewer.reasoning_effort = "fixture-model", "low"
    complete = Mock(wraps=reviewer.complete)
    monkeypatch.setattr(reviewer, "complete", complete)
    oauth = Mock()
    oauth.resume.return_value = True
    oauth.access_token.return_value = "fixture"
    monkeypatch.setattr(cli.ChatGPTOAuth, "for_cli", lambda: oauth)
    factory = Mock(return_value=reviewer)
    monkeypatch.setattr(benchmark_cli, "ResponsesClient", factory)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluator.py",
            str(path),
            "--live",
            "--model",
            "fixture-model",
            "--reasoning-effort",
            "low",
        ],
    )

    benchmark_cli.main()

    factory.assert_called_once_with("fixture-model", "low")
    complete.assert_called_once()
    messages = complete.call_args.args[0]
    assert messages[0]["content"] == config_module.REVIEW_INSTRUCTIONS
    assert json.loads(messages[1]["content"]) == {
        "definitions": [
            ["Angle", "Angle"],
            ["Mean", "Mean"],
            ["Rate", "Rate"],
            ["Unit rate", "Unit rate"],
        ],
        "pairs": [[0, 1], [2, 3]],
    }
    result = capsys.readouterr()
    assert "Reviewing skill pairs" in result.err
    report = json.loads(result.out)
    assert report["saved"]["accuracy"] == pytest.approx(2 / 3)
    assert report["live"]["accuracy"] == 1
    assert report["live"]["responses"][0]["pairs"] == 2
    assert report["live"]["pairs"][0]["evaluator_verdict"] == "equivalent"


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("invalid", "review.jsonl:1: invalid"),
        ("duplicate", "review.jsonl:2: duplicate"),
        ("empty", "no skill-pair reviews"),
    ],
)
def test_benchmark_rejects_invalid_annotations_before_chatgpt(
    evaluator, benchmark_file, monkeypatch, capsys, issue, message
):
    benchmark_cli = importlib.import_module("evaluator")
    cli = importlib.import_module("evaluation_cli")
    row = review_row("pair", "distinct", "Rate", "Mean", "distinct", "distinct")
    cases = {
        "invalid": [{**row, "manual_verdict": "typo"}],
        "duplicate": [row, row],
        "empty": [],
    }
    monkeypatch.setattr(cli.ChatGPTOAuth, "for_cli", Mock(side_effect=AssertionError))
    path = benchmark_file(cases[issue])
    monkeypatch.setattr(sys, "argv", ["evaluator.py", str(path), "--live"])
    with pytest.raises(SystemExit) as error:
        benchmark_cli.main()
    assert error.value.code == 1
    assert message in capsys.readouterr().err


def test_named_live_experiment_records_actual_requests(
    evaluator, benchmark_file, monkeypatch, capsys, tmp_path
):
    benchmark_cli = importlib.import_module("evaluator")
    transport = importlib.import_module("adaptive_math.chatgpt.responses")
    path = benchmark_file(
        [
            review_row("z", "synonyms", "Média", "Mean", "equivalent", "distinct"),
            review_row("a", "different", "Angle", "Area", "distinct", "distinct"),
        ]
    )
    config_path = tmp_path / "evaluation.toml"
    config_path.write_text(
        """
[experiments.trial]
model = "named-model"
reasoning_effort = "low"
batch_size = 1
pair_order = "input"
seed = 17
instructions = "Use the inline skill pairs and return a rationale."
input_representation = "inline"
response_schema = "indexed_with_rationale"
repetitions = 3
aggregation = "majority"
""",
        encoding="utf-8",
    )
    requests = []
    usage = {
        "input_tokens": 31,
        "output_tokens": 9,
        "output_tokens_details": {"reasoning_tokens": 4},
        "total_tokens": 40,
    }

    def fake_stream(request, *, timeout):
        requests.append(request.data)
        number = len(requests)
        payload = json.loads(request.data)
        pair = json.loads(payload["input"][1]["content"])["pairs"][0]
        from_mean_row = pair["left"]["name"] == "Mean"
        verdict = "equivalent" if from_mean_row and number < 5 else "distinct"
        text = json.dumps(
            {"judgments": [{"index": 0, "verdict": verdict, "rationale": "Fixture"}]}
        )
        event = {
            "type": "response.completed",
            "response": {
                "id": f"response-{number}",
                "model": "returned-model-version",
                "usage": usage,
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": text}],
                    }
                ],
            },
        }
        return BytesIO(f"data: {json.dumps(event)}\n\n".encode())

    monkeypatch.setattr(transport, "urlopen", fake_stream)
    monkeypatch.setattr(benchmark_cli, "lazy_access_token", lambda: lambda: "fixture")
    monkeypatch.setenv("ADAPTIVE_MATH_REASONING_EFFORT", "ignored-for-named-run")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluator.py",
            str(path),
            "--live",
            "--config",
            str(config_path),
            "--experiment",
            "trial",
            "--model",
            "overridden-model",
        ],
    )
    benchmark_cli.main()

    report = json.loads(capsys.readouterr().out)
    live = report["live"]
    assert report["saved"]["accuracy"] == 0.5
    assert report["saved"]["judgment_provenance"][0]["response_id"] == "saved-response"
    assert live["experiment"] == "trial"
    assert live["requested_model"] == "overridden-model"
    assert live["configuration"]["reasoning_effort"] == "low"
    assert live["configuration"]["repetitions"] == 3
    assert live["accuracy"] == 1
    assert [row["pair_id"] for row in live["pairs"]] == ["z", "a"]
    assert (
        live["instructions_sha256"] == sha256(live["instructions"].encode()).hexdigest()
    )
    assert (
        live["response_schema_sha256"]
        == sha256(json.dumps(live["response_schema"]).encode()).hexdigest()
    )
    canonical_pairs = [
        [["Angle", "Angle"], ["Area", "Area"]],
        [["Mean", "Mean"], ["Média", "Média"]],
    ]
    assert (
        live["pair_dataset_sha256"]
        == sha256(json.dumps(canonical_pairs, ensure_ascii=False).encode()).hexdigest()
    )
    assert len(requests) == 6
    for index, (body, metadata) in enumerate(
        zip(requests, live["responses"], strict=True)
    ):
        payload = json.loads(body)
        assert metadata["request_sha256"] == sha256(body).hexdigest()
        assert (
            metadata["input_sha256"] == sha256(metadata["input"].encode()).hexdigest()
        )
        assert metadata["input"] == payload["input"][1]["content"]
        assert payload["input"][0]["content"] == live["instructions"]
        assert payload["text"]["format"]["schema"] == live["response_schema"]
        assert payload["text"]["format"]["name"] == live["response_schema_name"]
        assert payload["reasoning"]["effort"] == "low"
        assert metadata["repetition"] == index // 2 + 1
        assert metadata["batch"] == index % 2 + 1
        assert metadata["model"] == "returned-model-version"
        assert metadata["response_id"] == f"response-{index + 1}"
        assert metadata["usage"] == usage
        assert json.loads(metadata["output"])["judgments"][0]["rationale"] == "Fixture"
        pair = json.loads(metadata["input"])["pairs"][0]
        assert pair["left"]["name"] == ("Mean", "Angle")[index % 2]
    assert requests[:2] == requests[2:4] == requests[4:]


def test_ordering_is_reproducible_and_aggregation_preserves_uncertainty(evaluator):
    semantic = importlib.import_module("semantic_review")
    base = evaluator.EvaluationConfig
    pairs = [((str(n), "First"), ("Z", "Second")) for n in range(9, -1, -1)]
    assert semantic.ordered_pairs(pairs, base(pair_order="input"), 1) == pairs
    assert semantic.ordered_pairs(pairs, base(), 1) == sorted(pairs)
    assert semantic.ordered_pairs(pairs, base(pair_order="reversed"), 1) == pairs
    config = base(pair_order="shuffled", seed=17)
    first = semantic.ordered_pairs(pairs, config, 1)
    assert first == semantic.ordered_pairs(list(reversed(pairs)), config, 1)
    assert sorted(first) == sorted(pairs)
    assert first != semantic.ordered_pairs(pairs, config, 2)
    assert first != semantic.ordered_pairs(
        pairs, base(pair_order="shuffled", seed=19), 1
    )
    split = ["equivalent", "distinct"]
    assert semantic.aggregate(split, base()) == "uncertain"
    assert semantic.aggregate([*split, "equivalent"], base()) == "equivalent"
    assert (
        semantic.aggregate([*split, "equivalent"], base(aggregation="unanimous"))
        == "uncertain"
    )
    assert (
        semantic.aggregate(["distinct", "distinct"], base(aggregation="unanimous"))
        == "distinct"
    )


@pytest.mark.parametrize(
    "settings",
    ["batch_size = 0", "repetitions = -1", 'pair_order = "typo"', "unknown = true"],
)
def test_experiment_rejects_invalid_settings(evaluator, tmp_path, settings):
    config = importlib.import_module("evaluation_config")
    path = tmp_path / "evaluation.toml"
    path.write_text(f"[experiments.invalid]\n{settings}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="validation error"):
        config.configured_experiment("invalid", path, {})


def test_explained_schema_rejects_missing_rationale(evaluator):
    config = evaluator.EvaluationConfig(response_schema="indexed_with_rationale")
    semantic = importlib.import_module("semantic_review")
    with pytest.raises(ValueError, match="invalid skill review"):
        semantic.parse_verdicts(
            '{"judgments":[{"index":0,"verdict":"distinct"}]}', 1, config
        )
