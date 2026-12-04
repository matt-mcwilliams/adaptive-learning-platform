# Implementation Log

## 2026-12-04 — Local taxonomy storage

Added an empty `data/taxonomy.jsonl` and an `adaptive_math.taxonomy` package for reading, editing, and validating the skill graph. The stored records use stable IDs and the four fields defined in the taxonomy specification. The API returns immutable records and direct relationships by default. Prerequisite lookup can also traverse the full graph.

Edits validate the candidate graph before replacing the working copy. A reload only replaces the working copy after validating the full file. A save writes one JSON object per line and atomically replaces the prior file.

Verification used pytest on Python 3.12 and 3.13, Ruff lint and format checks, and mypy. The tests cover JSONL round trips, relationship queries, invalid records and graphs, reload behavior, and recovery from a failed save.

The API validates graph structure. Skill definitions and whether a prerequisite is mathematically necessary still require review. Independent writers targeting one file can overwrite each other's saved snapshots. Proposal-level transactions and taxonomy version tracking remain part of the classifier milestone.
