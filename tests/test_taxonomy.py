import json
from pathlib import Path

import pytest

from adaptive_math import taxonomy as default_taxonomy
from adaptive_math.taxonomy import Skill, Taxonomy


def make_skill(skill_id: str, *prerequisite_ids: str) -> dict[str, object]:
    return {
        "id": skill_id,
        "skill_name": f"Skill {skill_id}",
        "skill_specification": "Describe the procedure.\nExample: simplify 2 × 3.",
        "prerequisite_ids": list(prerequisite_ids),
    }


@pytest.fixture
def taxonomy_file(tmp_path: Path) -> Path:
    path = tmp_path / "taxonomy.jsonl"
    path.touch()
    return path


def test_default_api_loads_checked_in_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    default_taxonomy.load()
    default_taxonomy.validate()


def test_current_taxonomy_includes_seed_skill_ids() -> None:
    seed_path = default_taxonomy.DEFAULT_TAXONOMY_PATH.with_name("seed-taxonomy.jsonl")
    seed = Taxonomy(seed_path)
    seed.validate()
    seed_ids = {skill.id for skill in seed.get_taxonomy()}
    current_ids = {skill.id for skill in default_taxonomy.get_taxonomy()}

    assert seed_ids
    assert seed_ids <= current_ids


def test_round_trip_and_explicit_save(taxonomy_file: Path) -> None:
    taxonomy = Taxonomy(taxonomy_file)
    taxonomy.validate()
    record = make_skill("fraction-multiplication")
    taxonomy.add_skill(record)
    taxonomy.update_skill(
        Skill.model_validate({**record, "skill_name": "Multiply fractions"})
    )

    assert taxonomy_file.read_bytes() == b""
    taxonomy.save()
    lines = taxonomy_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {**record, "skill_name": "Multiply fractions"}
    assert Taxonomy(taxonomy_file).get_skill(
        "fraction-multiplication"
    ) == taxonomy.get_skill("fraction-multiplication")

    taxonomy.update_skill(record)
    taxonomy.load()
    assert (
        taxonomy.get_skill("fraction-multiplication").skill_name == "Multiply fractions"
    )


def test_relationships_and_forward_references(taxonomy_file: Path) -> None:
    records = [
        make_skill("area", "multiplication", "units"),
        make_skill("units", "addition"),
        make_skill("multiplication", "addition"),
        make_skill("addition"),
    ]
    taxonomy_file.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    taxonomy = Taxonomy(taxonomy_file)

    assert [skill.id for skill in taxonomy.get_prerequisites("area")] == [
        "multiplication",
        "units",
    ]
    assert [
        skill.id for skill in taxonomy.get_prerequisites("area", recursive=True)
    ] == ["multiplication", "units", "addition"]
    assert [skill.id for skill in taxonomy.get_dependents("addition")] == [
        "units",
        "multiplication",
    ]
    assert taxonomy.get_dependents("area") == []
    assert taxonomy.get_prerequisites("addition") == []


def test_missing_ids_and_duplicate_add(taxonomy_file: Path) -> None:
    taxonomy = Taxonomy(taxonomy_file)
    for lookup in (
        taxonomy.get_skill,
        taxonomy.get_prerequisites,
        taxonomy.get_dependents,
    ):
        with pytest.raises(KeyError, match="missing"):
            lookup("missing")
    with pytest.raises(KeyError, match="missing"):
        taxonomy.update_skill(make_skill("missing"))

    taxonomy.add_skill(make_skill("addition"))
    with pytest.raises(ValueError, match="Duplicate skill ID"):
        taxonomy.add_skill({**make_skill("addition"), "skill_name": "Different name"})
    assert taxonomy.get_skill("addition").skill_name == "Skill addition"


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (make_skill("division", "missing"), "Unknown prerequisite"),
        (make_skill("division", "addition", "addition"), "more than once"),
        (make_skill("division", "division"), "Prerequisite cycle"),
        (
            make_skill("division", "multiplication", "addition"),
            "Redundant prerequisite",
        ),
        ({**make_skill("division"), "skill_name": " "}, "skill_name"),
        (
            {**make_skill("division"), "prerequisite_ids": "addition"},
            "prerequisite_ids",
        ),
        ({**make_skill("division"), "id": 10}, "id"),
        ({"id": "division"}, "skill_specification"),
    ],
)
def test_invalid_add_leaves_working_copy_unchanged(
    taxonomy_file: Path, record: dict[str, object], message: str
) -> None:
    taxonomy = Taxonomy(taxonomy_file)
    taxonomy.add_skill(make_skill("addition"))
    taxonomy.add_skill(make_skill("multiplication", "addition"))

    with pytest.raises(ValueError, match=message):
        taxonomy.add_skill(record)
    with pytest.raises(KeyError, match="division"):
        taxonomy.get_skill("division")
    taxonomy.validate()


def test_invalid_update_leaves_working_copy_unchanged(taxonomy_file: Path) -> None:
    taxonomy = Taxonomy(taxonomy_file)
    taxonomy.add_skill(make_skill("addition"))
    taxonomy.add_skill(make_skill("multiplication", "addition"))
    taxonomy.add_skill(make_skill("division", "addition"))
    taxonomy.add_skill(make_skill("mixed operations", "multiplication", "division"))

    with pytest.raises(ValueError, match="Prerequisite cycle"):
        taxonomy.update_skill(make_skill("addition", "multiplication"))
    with pytest.raises(ValueError, match="Redundant prerequisite"):
        taxonomy.update_skill(make_skill("multiplication", "division"))

    assert taxonomy.get_prerequisites("addition") == []
    assert [skill.id for skill in taxonomy.get_prerequisites("multiplication")] == [
        "addition"
    ]


@pytest.mark.parametrize(
    ("invalid_line", "message"),
    [
        ("{", "Invalid skill record"),
        ("", "Invalid skill record"),
        (json.dumps(make_skill("addition")), "Duplicate skill ID"),
        (json.dumps(make_skill("division", "missing")), "Unknown prerequisite"),
    ],
)
def test_failed_reload_keeps_working_copy(
    taxonomy_file: Path, invalid_line: str, message: str
) -> None:
    taxonomy = Taxonomy(taxonomy_file)
    taxonomy.add_skill(make_skill("multiplication"))
    taxonomy_file.write_text(
        json.dumps(make_skill("addition")) + f"\n{invalid_line}\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=message):
        taxonomy.load()
    assert taxonomy.get_skill("multiplication").id == "multiplication"
    with pytest.raises(KeyError, match="addition"):
        taxonomy.get_skill("addition")


def test_failed_save_preserves_file_and_can_be_retried(
    taxonomy_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    taxonomy = Taxonomy(taxonomy_file)
    taxonomy.add_skill(make_skill("addition"))
    taxonomy.save()
    original = taxonomy_file.read_bytes()
    taxonomy.add_skill(make_skill("multiplication", "addition"))

    def fail_replace(self: Path, target: Path) -> Path:
        raise PermissionError("Cannot replace taxonomy file")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(PermissionError, match="Cannot replace taxonomy file"):
            taxonomy.save()

    assert taxonomy_file.read_bytes() == original
    assert list(taxonomy_file.parent.iterdir()) == [taxonomy_file]
    taxonomy.save()
    assert Taxonomy(taxonomy_file).get_skill("multiplication").id == "multiplication"
