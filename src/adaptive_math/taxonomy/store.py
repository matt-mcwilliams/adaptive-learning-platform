"""Load, validate, query, and save the skill graph."""

from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from pydantic import ValidationError

from .skill import Skill


class Taxonomy:
    """An in-memory skill graph backed by a UTF-8 JSON Lines file."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path).absolute()
        self._skills: dict[str, Skill] | None = None
        self._lock = Lock()

    def get_skill(self, skill_id: str) -> Skill:
        """Return the skill with this ID, or raise KeyError."""
        with self._lock:
            return self._current_skills[skill_id]

    def add_skill(self, skill: Skill | Mapping[str, object]) -> None:
        """Add a new skill to the working copy after validating the graph."""
        with self._lock:
            skills = self._current_skills
            record = Skill.model_validate(skill)
            if record.id in skills:
                raise ValueError(f"Duplicate skill ID {record.id!r}")
            updated = {**skills, record.id: record}
            _validate_graph(updated)
            self._skills = updated

    def update_skill(self, skill: Skill | Mapping[str, object]) -> None:
        """Replace the record for an existing ID, or raise KeyError."""
        with self._lock:
            skills = self._current_skills
            record = Skill.model_validate(skill)
            if record.id not in skills:
                raise KeyError(record.id)
            updated = {**skills, record.id: record}
            _validate_graph(updated)
            self._skills = updated

    def get_prerequisites(self, skill_id: str, recursive: bool = False) -> list[Skill]:
        """Return direct prerequisites in stored order, or walk all prerequisites."""
        with self._lock:
            skills = self._current_skills
            prerequisite_ids: Iterable[str] = skills[skill_id].prerequisite_ids
            if recursive:
                prerequisite_ids = _walk_prerequisites(skills, prerequisite_ids)
            return [skills[prerequisite_id] for prerequisite_id in prerequisite_ids]

    def get_dependents(self, skill_id: str) -> list[Skill]:
        """Return skills that list this ID as a direct prerequisite."""
        with self._lock:
            skills = self._current_skills
            if skill_id not in skills:
                raise KeyError(skill_id)
            return [
                skill for skill in skills.values() if skill_id in skill.prerequisite_ids
            ]

    def validate(self) -> None:
        """Raise ValueError if the working copy violates a graph invariant."""
        with self._lock:
            _validate_graph(self._current_skills)

    def load(self) -> None:
        """Replace the working copy once the entire file has been validated."""
        with self._lock:
            self._skills = self._read()

    def save(self) -> None:
        """Validate the working copy and atomically replace the backing file."""
        with self._lock:
            skills = self._current_skills
            _validate_graph(skills)
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self._path.parent,
                delete_on_close=False,
            ) as temporary:
                for skill in skills.values():
                    temporary.write(skill.model_dump_json() + "\n")
                temporary.close()
                Path(temporary.name).replace(self._path)

    @property
    def _current_skills(self) -> dict[str, Skill]:
        if self._skills is None:
            self._skills = self._read()
        return self._skills

    def _read(self) -> dict[str, Skill]:
        skills: dict[str, Skill] = {}
        with self._path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                location = f"{self._path}:{line_number}"
                try:
                    skill = Skill.model_validate_json(line)
                except ValidationError as error:
                    raise ValueError(
                        f"{location}: Invalid skill record: {error}"
                    ) from error
                if skill.id in skills:
                    raise ValueError(f"{location}: Duplicate skill ID {skill.id!r}")
                skills[skill.id] = skill
        _validate_graph(skills)
        return skills


def _walk_prerequisites(
    skills: Mapping[str, Skill], skill_ids: Iterable[str]
) -> Iterator[str]:
    pending = deque(skill_ids)
    seen: set[str] = set()
    while pending:
        skill_id = pending.popleft()
        if skill_id not in seen:
            seen.add(skill_id)
            yield skill_id
            pending.extend(skills[skill_id].prerequisite_ids)


def _validate_graph(skills: Mapping[str, Skill]) -> None:
    graph = {skill.id: skill.prerequisite_ids for skill in skills.values()}
    for skill_id, prerequisites in graph.items():
        if len(set(prerequisites)) != len(prerequisites):
            raise ValueError(f"Skill {skill_id!r} lists a prerequisite more than once")
        for prerequisite_id in prerequisites:
            if prerequisite_id not in skills:
                raise ValueError(
                    f"Unknown prerequisite {prerequisite_id!r} for {skill_id!r}"
                )

    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        cycle = " -> ".join(error.args[1])
        raise ValueError(f"Prerequisite cycle: {cycle}") from error

    for skill_id, prerequisites in graph.items():
        if len(prerequisites) < 2:
            continue
        direct_ids = set(prerequisites)
        indirect_ids = (
            ancestor
            for prerequisite_id in prerequisites
            for ancestor in graph[prerequisite_id]
        )
        for indirect_id in _walk_prerequisites(skills, indirect_ids):
            if indirect_id in direct_ids:
                raise ValueError(
                    f"Redundant prerequisite {indirect_id!r} for {skill_id!r}"
                )
