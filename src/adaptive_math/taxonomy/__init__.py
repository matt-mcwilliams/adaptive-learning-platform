"""Public functions for the project's default skill taxonomy."""

from pathlib import Path

from .skill import Skill
from .store import Taxonomy

__all__ = [
    "Skill",
    "Taxonomy",
    "add_skill",
    "get_dependents",
    "get_prerequisites",
    "get_skill",
    "get_taxonomy",
    "load",
    "save",
    "update_skill",
    "validate",
]

_source_root = Path(__file__).resolve().parents[2]
_data_root = _source_root.parent if _source_root.name == "src" else Path.cwd()
DEFAULT_TAXONOMY_PATH = _data_root / "data" / "taxonomy.jsonl"
_default = Taxonomy(DEFAULT_TAXONOMY_PATH)

get_skill = _default.get_skill
get_taxonomy = _default.get_taxonomy
add_skill = _default.add_skill
update_skill = _default.update_skill
get_prerequisites = _default.get_prerequisites
get_dependents = _default.get_dependents
validate = _default.validate
load = _default.load
save = _default.save
