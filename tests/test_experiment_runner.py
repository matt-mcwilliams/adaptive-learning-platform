import json
import runpy
from hashlib import sha256
from pathlib import Path

import pytest

from adaptive_math.classification.service import ModelProposal
from adaptive_math.taxonomy import Taxonomy

RUNNER = (
    Path(__file__).resolve().parents[1] / "experiments/001-taxonomy-construction/run.py"
)


@pytest.fixture
def experiment(tmp_path):
    runner = runpy.run_path(str(RUNNER))
    seed = tmp_path / "seed.jsonl"
    seed.touch()
    dataset = tmp_path / "dataset.jsonl"
    diagram = b"\x89PNG\r\n\x1a\n"
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures/chart.png").write_bytes(diagram)
    rows = [
        {"testKey": "example", "questionNumber": 1, "latex": "Find $x$ if $2x=8$."},
        {
            "testKey": "example",
            "questionNumber": 2,
            "latex": "Find $x$ using the chart.",
            "imageUrls": ["figures/chart.png"],
        },
    ]
    dataset.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    questions, digest = runner["load_questions"](dataset)
    assert digest == sha256(dataset.read_bytes()).hexdigest()
    return (
        runner["run_experiment"],
        questions,
        {
            "dataset_path": dataset,
            "dataset_hash": digest,
            "seed_path": seed,
            "outputs_path": tmp_path / "outputs",
        },
    )


def test_batch_uses_previous_taxonomy_and_passes_diagram(experiment):
    run, questions, settings = experiment
    skill = {
        "id": "linear-equations",
        "skill_name": "Solve linear equations",
        "skill_specification": "Solve a linear equation using equivalent equations.",
        "prerequisite_ids": [],
    }
    seen = []

    def propose(question, skills):
        seen.append(question.text)
        if len(seen) == 1:
            assert skills == []
            assert question.images == []
        else:
            assert [item.id for item in skills] == [skill["id"]]
            assert question.images == ["data:image/png;base64,iVBORw0KGgo="]
        payload = {
            "solutions": [
                {
                    "name": "Solve algebraically",
                    "steps": [
                        {
                            "description": "Isolate the variable.",
                            "skill_id": skill["id"],
                            "test_taking_strategy": False,
                        }
                    ],
                }
            ],
            "directly_tested": [{"skill_id": skill["id"], "reason": "Solve for x."}],
            "additions": [] if skills else [skill],
            "updates": [],
            "manual_review": [],
            "abstention_reason": None,
        }
        return ModelProposal(json.dumps(payload), "fixture", "medium", "response")

    output = run(questions, propose=propose, **settings)
    assert seen == [question.text for _, question in questions]
    assert output.parent == settings["outputs_path"]
    assert settings["seed_path"].read_bytes() == b""
    assert [item.id for item in Taxonomy(output).get_taxonomy()] == [skill["id"]]
    directory = output.parent / output.name.removesuffix("-taxonomy.jsonl")
    lines = (directory / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["questionNumber"] for line in lines] == [1, 2]
    assert len(list((directory / "classifications").glob("*.json"))) == 2


def test_batch_failure_keeps_completed_records_private_and_withholds_final(experiment):
    run, questions, settings = experiment

    def propose(question, skills):
        if question.images:
            raise ValueError("test inference failure")
        payload = {
            "solutions": [],
            "directly_tested": [],
            "additions": [],
            "updates": [],
            "manual_review": [],
            "abstention_reason": "fixture",
        }
        return ModelProposal(json.dumps(payload), "fixture", "medium", "response")

    with pytest.raises(
        RuntimeError, match=r"example question 2: test inference failure"
    ):
        run(questions, propose=propose, **settings)
    outputs = settings["outputs_path"]
    assert not list(outputs.glob("*-taxonomy.jsonl"))
    (saved_record,) = outputs.glob("*/classifications/*.json")
    assert (
        json.loads(saved_record.read_bytes())["question"]["text"]
        == questions[0][1].text
    )
