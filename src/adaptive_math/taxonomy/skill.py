"""The schema for one skill in the taxonomy."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

NonBlankString = Annotated[str, StringConstraints(pattern=r"\S")]


class Skill(BaseModel):
    """An immutable skill record with a stable identifier."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, revalidate_instances="always", strict=True
    )

    id: NonBlankString
    skill_name: NonBlankString
    skill_specification: NonBlankString
    prerequisite_ids: tuple[NonBlankString, ...]

    @field_validator("prerequisite_ids", mode="before")
    @classmethod
    def _accept_json_array(cls, value: object) -> object:
        if isinstance(value, list):
            return tuple(value)
        return value
