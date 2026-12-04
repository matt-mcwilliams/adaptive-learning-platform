"""Validate classification proposals and record accepted taxonomy changes."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import UUID4, BaseModel, ConfigDict, ValidationError

from ..taxonomy import Skill, Taxonomy
from ..taxonomy.skill import NonBlankString
from ..taxonomy.store import serialize_taxonomy, write_atomic


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class QuestionData(_Record):
    """Question text and original images as base64 data URLs."""

    text: str
    images: list[str]


class SolutionStep(_Record):
    description: NonBlankString
    skill_id: NonBlankString | None
    test_taking_strategy: bool


class Solution(_Record):
    name: NonBlankString
    steps: list[SolutionStep]


class DirectSkill(_Record):
    skill_id: NonBlankString
    reason: NonBlankString


class SkillUpdate(_Record):
    skill: Skill
    reason: NonBlankString


class ManualReview(_Record):
    operation: Literal["merge", "split"]
    skill_ids: list[NonBlankString]
    reason: NonBlankString


class ClassificationProposal(_Record):
    solutions: list[Solution]
    directly_tested: list[DirectSkill]
    additions: list[Skill]
    updates: list[SkillUpdate]
    manual_review: list[ManualReview]
    abstention_reason: NonBlankString | None


@dataclass(frozen=True)
class ModelProposal:
    text: str
    model: str
    reasoning_effort: str
    response_id: str


class ClassificationRecord(_Record):
    id: UUID4
    created_at: datetime
    question: QuestionData
    proposal: ClassificationProposal
    directly_tested_skills: list[Skill]
    taxonomy_before: str
    taxonomy_after: str
    model: str
    reasoning_effort: str
    response_id: str


class InvalidProposal(ValueError):
    """The model's proposal violates the classification schema or invariants."""


class TaxonomyChanged(ValueError):
    """The taxonomy changed while inference was underway."""


Propose = Callable[[QuestionData, list[Skill]], ModelProposal]


class QuestionClassifier:
    def __init__(self, taxonomy_path: Path, history_path: Path) -> None:
        self.taxonomy_path = taxonomy_path
        self.history_path = history_path

    def classify_question(
        self, question_data: QuestionData, propose: Propose
    ) -> list[Skill]:
        """Apply a valid proposal and return the directly tested skills."""
        return self.classify(question_data, propose).directly_tested_skills

    def classify(
        self, question: QuestionData, propose: Propose
    ) -> ClassificationRecord:
        """Classify a question and return its complete review record."""
        with self._storage_lock():
            skills = Taxonomy(self.taxonomy_path).get_taxonomy()
            before = serialize_taxonomy(skills)
            before_version = _version(before)
            self._recover(before_version)

        model_proposal = propose(question, skills)
        try:
            proposal = ClassificationProposal.model_validate_json(model_proposal.text)
        except ValidationError as error:
            raise InvalidProposal(
                "The model returned an invalid classification."
            ) from error

        with self._storage_lock():
            taxonomy = Taxonomy(self.taxonomy_path)
            current_version = _version(serialize_taxonomy(taxonomy.get_taxonomy()))
            self._recover(current_version)
            if before_version != current_version:
                raise TaxonomyChanged(
                    "The taxonomy changed during classification. Upload again."
                )

            try:
                direct_skills = _apply_proposal(taxonomy, proposal)
            except ValueError as error:
                raise InvalidProposal(
                    "The model proposed an invalid taxonomy or classification."
                ) from error

            after = serialize_taxonomy(taxonomy.get_taxonomy())
            record = ClassificationRecord(
                id=uuid4(),
                created_at=datetime.now(UTC),
                question=question,
                proposal=proposal,
                directly_tested_skills=direct_skills,
                taxonomy_before=before_version,
                taxonomy_after=_version(after),
                model=model_proposal.model,
                reasoning_effort=model_proposal.reasoning_effort,
                response_id=model_proposal.response_id,
            )
            self._save(taxonomy, record, before, after)
            return record

    @contextmanager
    def _storage_lock(self) -> Iterator[None]:
        self.history_path.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.history_path / "write.lock").open("ab") as lock:
            flock(lock, LOCK_EX)
            yield

    @property
    def _pending(self) -> Path:
        return self.history_path / "classifications" / "pending.json"

    def _recover(self, current_version: str) -> None:
        """Finish or discard the journal entry left by an interrupted write."""
        try:
            record = ClassificationRecord.model_validate_json(
                self._pending.read_bytes()
            )
        except FileNotFoundError:
            return
        if current_version == record.taxonomy_after:
            self._pending.replace(self._pending.with_name(f"{record.id}.json"))
        elif current_version == record.taxonomy_before:
            self._pending.unlink()
        else:
            raise OSError(
                "The taxonomy changed outside the classifier during a pending write."
            )

    def _save(
        self,
        taxonomy: Taxonomy,
        record: ClassificationRecord,
        before: bytes,
        after: bytes,
    ) -> None:
        versions = self.history_path / "versions"
        versions.mkdir(mode=0o700, exist_ok=True)
        for version, content in (
            (record.taxonomy_before, before),
            (record.taxonomy_after, after),
        ):
            snapshot = versions / f"{version}.jsonl"
            if not snapshot.is_file():
                write_atomic(snapshot, content)

        self._pending.parent.mkdir(mode=0o700, exist_ok=True)
        content = record.model_dump_json().encode() + b"\n"
        path = self._pending.with_name(f"{record.id}.json")
        if before == after:
            write_atomic(path, content)
            return

        # The live JSONL rename commits the change. The journal makes the matching
        # record recoverable if the process stops before publishing its filename.
        write_atomic(self._pending, content)
        try:
            taxonomy.save()
        except OSError:
            self._pending.unlink()
            raise
        self._pending.replace(path)


def _version(content: bytes) -> str:
    return sha256(content).hexdigest()


def _apply_proposal(
    taxonomy: Taxonomy, proposal: ClassificationProposal
) -> list[Skill]:
    if proposal.abstention_reason is not None:
        if any(
            (
                proposal.solutions,
                proposal.directly_tested,
                proposal.additions,
                proposal.updates,
                proposal.manual_review,
            )
        ):
            raise ValueError(
                "An abstention cannot contain classification claims or changes"
            )
        return []
    if not proposal.solutions or any(
        not solution.steps for solution in proposal.solutions
    ):
        raise ValueError("A classification must include a worked solution")

    existing_ids = {skill.id for skill in taxonomy.get_taxonomy()}
    for review in proposal.manual_review:
        ids = set(review.skill_ids)
        if (
            len(ids) != len(review.skill_ids)
            or not ids <= existing_ids
            or (review.operation == "merge" and len(ids) < 2)
            or (review.operation == "split" and len(ids) != 1)
        ):
            raise ValueError("A manual review must refer to existing skills")

    taxonomy.apply_changes(
        proposal.additions, (update.skill for update in proposal.updates)
    )
    skills = {skill.id: skill for skill in taxonomy.get_taxonomy()}
    for solution in proposal.solutions:
        for step in solution.steps:
            if step.test_taking_strategy != (step.skill_id is None):
                raise ValueError(
                    "Each step must identify either its skill or its test strategy"
                )
            if step.skill_id is not None and step.skill_id not in skills:
                raise ValueError(f"Unknown skill used in a solution: {step.skill_id!r}")

    direct_ids = [direct.skill_id for direct in proposal.directly_tested]
    if len(direct_ids) != len(set(direct_ids)) or not skills.keys() >= set(direct_ids):
        raise ValueError("Directly tested skills must exist and be listed once")
    return [skills[skill_id] for skill_id in direct_ids]
