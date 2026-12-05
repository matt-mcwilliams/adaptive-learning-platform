"""Load a taxonomy and its optional classification history from saved artifacts."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from uuid import UUID

from pydantic import UUID4, BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from adaptive_math.classification.service import ClassificationRecord
from adaptive_math.taxonomy import Skill
from adaptive_math.taxonomy.skill import NonBlankString
from adaptive_math.taxonomy.store import parse_taxonomy, serialize_taxonomy

type QuestionKey = tuple[str, int]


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
    history_hashes: dict[str, str]

    def edges(self) -> Iterable[tuple[Skill, Skill]]:
        for skill in self.skills.values():
            for prerequisite_id in skill.prerequisite_ids:
                yield skill, self.skills[prerequisite_id]


def parse_record[T: BaseModel](data: bytes, path: Path, schema: type[T]) -> T:
    try:
        return schema.model_validate_json(data)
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
    data = taxonomy_path.read_bytes()
    skills = parse_taxonomy(StringIO(data.decode(), newline=None), taxonomy_path)
    taxonomy_hash = sha256(data).hexdigest()

    questions = None
    manifest = None
    history_hashes: dict[str, str] = {}
    if directory is not None:
        manifest_path = directory / "run.json"
        if manifest_path.is_file():
            data = manifest_path.read_bytes()
            history_hashes[manifest_path.name] = sha256(data).hexdigest()
            manifest = parse_record(data, manifest_path, RunManifest)
        index_path = directory / "questions.jsonl"
        if index_path.is_file() or manifest is not None or path.is_dir():
            final_version = sha256(serialize_taxonomy(skills.values())).hexdigest()
            questions, record_hashes = load_question_results(index_path, final_version)
            history_hashes.update(record_hashes)
            if manifest is not None and len(questions) != manifest.question_count:
                raise ValueError(
                    f"{index_path}: question count differs from the manifest"
                )
    run_id = directory.name if directory else path.name.removesuffix(suffix)
    return Run(
        run_id,
        taxonomy_path,
        directory,
        taxonomy_hash,
        skills,
        questions,
        manifest,
        history_hashes,
    )


def load_question_results(
    index_path: Path, final_version: str
) -> tuple[dict[QuestionKey, QuestionResult], dict[str, str]]:
    questions: dict[QuestionKey, QuestionResult] = {}
    saved_ids: set[UUID] = set()
    last_version = None
    index_bytes = index_path.read_bytes()
    hashes = {index_path.name: sha256(index_bytes).hexdigest()}
    with StringIO(index_bytes.decode(), newline=None) as index:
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
            record_bytes = path.read_bytes()
            hashes[str(path.relative_to(index_path.parent))] = sha256(
                record_bytes
            ).hexdigest()
            record = parse_record(record_bytes, path, ClassificationRecord)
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
    return questions, hashes


def question_identity(key: QuestionKey) -> dict[str, object]:
    return {"test_key": key[0], "question_number": key[1]}


def question_set_hash(run: Run) -> str | None:
    if run.questions is None:
        return None
    contents = [
        [*key, item.question_hash] for key, item in sorted(run.questions.items())
    ]
    return sha256(json.dumps(contents).encode()).hexdigest()


def run_provenance(run: Run) -> dict[str, object]:
    questions = run.questions
    return {
        "taxonomy_path": str(run.path),
        "taxonomy_sha256": run.taxonomy_hash,
        "history_directory": str(run.directory) if run.directory else None,
        "history_file_sha256": run.history_hashes,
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
