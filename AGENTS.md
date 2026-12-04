# AGENTS.md

## Project purpose

Adaptive Math is an open-source research project investigating computational representations of mathematical knowledge for adaptive instruction. ACT mathematics is the initial domain, not a permanent constraint on the architecture.

Prioritize correctness, explicit reasoning, reproducibility, and maintainability over feature count or development speed.

## Current milestone: 001 — Dynamic taxonomy construction

Build a pipeline that accepts a mathematics assessment item, identifies valid solution paths, decomposes them into reasoning steps, maps those steps to existing constructs, and proposes taxonomy extensions when existing constructs are insufficient.

The deliverable includes a technical specification, a working classification pipeline, controlled taxonomy updates, and a reproducible evaluation against a fixed-taxonomy baseline.

Do not introduce student modeling, mastery estimation, lesson generation, instructional sequencing, or frontend infrastructure during this milestone unless explicitly requested.

## Working procedure

- Inspect the relevant implementation, specifications, and tests before making changes. Do not assume that planned files or features already exist.
- For substantial changes, establish the objective, affected components, assumptions, and acceptance criteria before implementation.
- Keep changes focused on the requested task. Avoid unrelated refactoring, speculative abstractions, and unnecessary dependencies.
- Follow existing project conventions. If the specification is ambiguous, identify the ambiguity rather than silently inventing a consequential rule.
- Record staged, unstaged, and untracked files before editing. Preserve pre-existing changes unless explicitly authorized to include them.
- The staging, commit, and push rules in this section override the personal Codex defaults for this repository, including during `/init`.
- Leave changes unstaged by default. Commit only when the user explicitly requests a commit for the current task.
- When the user requests staging or a commit, stage only the explicit paths changed for the task and review the staged diff.
- Push, publish, or perform destructive operations only when explicitly requested for the task.
- After each substantive change, record the objective, implementation, design decisions, verification performed, and remaining limitations in the project implementation log (docs/implementation-log.md, unless an existing log is established).

## Specifications and taxonomy integrity

Treat specs/ as the source of truth for domain definitions, invariants, and intended behavior. Update specifications alongside deliberate changes to the underlying model; do not silently redefine concepts to accommodate implementation shortcuts.
- Keep construct identity separate from display labels and descriptions. Use stable identifiers and explicit migration records for identity changes.
- Follow the specified rules for construct granularity, equivalence, and relationships. Do not equate semantic similarity with construct equivalence.
- Distinguish constructs from their applications, solution steps, and misconceptions. Do not infer prerequisite relationships solely from co-occurrence or solution order.
- Represent alternative valid solution paths where relevant. Do not claim that a construct used by one path is necessary for every solution.
- Separate proposed taxonomy modifications from accepted modifications. Validate proposals against the applicable schema and invariants before acceptance.
- Preserve taxonomy versions, provenance, and the traceability of question mappings. Record merges, splits, and other structural changes explicitly.
- Preserve uncertainty and allow abstention when evidence is insufficient. Do not force a classification or create a new construct merely to produce an answer.

## Architecture and code quality

- Keep reusable implementation under src/adaptive_math/, experiments under experiments/, specifications under specs/, and public-facing articles under writeups/, where applicable.
- Separate domain models, taxonomy storage and validation, retrieval, solution decomposition, construct matching, and experiment orchestration. Introduce modules only when justified by actual complexity.
- Keep deterministic domain logic independent of external model APIs wherever practical. Validate structured LLM outputs at system boundaries; treat model outputs as fallible.
- Prefer small, composable functions, explicit interfaces, meaningful names, and type annotations. Avoid duplicated business logic, hidden global state, and premature generalization.
- Use the project's configured Python version and tools. The initial defaults are Python 3.12+, uv, pytest, ruff, and mypy; do not change tooling without justification.
- Explain non-obvious design decisions and mathematical assumptions in comments or documentation, not obvious operations.

## Testing and verification

Add or update tests for new behavior, bug fixes, and changes to domain invariants. Include invalid inputs, boundary cases, and plausible failure modes.

Test deterministic logic without live API calls. Use fixtures or mocks for external services; keep paid or nondeterministic integration tests separate and opt-in.

Where configured, run the relevant checks before declaring a task complete:
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src

Do not weaken tests, suppress failures, or change expected results merely to make checks pass. Report any checks that could not be run or did not pass.

## Research integrity and reproducibility

- Distinguish hypotheses, implementation behavior, measured results, and interpretations. Never fabricate data, citations, evaluation results, or claims of effectiveness.
- Define evaluation criteria before inspecting held-out results. Keep development examples separate from evaluation examples and disclose contamination or protocol changes.
- Record dataset provenance and versions, taxonomy versions, code revisions, model identifiers, prompts, sampling parameters, and relevant costs for experiments.
- Preserve raw results where lawful and appropriate. Do not overwrite published results silently; use new run identifiers or explicit corrections.
- Document failure cases, uncertainty, and limitations. Technical classification performance is not evidence of improved student learning.
- Avoid unnecessary paid API calls. Ask before initiating substantial runs with unclear cost or scope.

## Public repository and data

- Never commit API keys, credentials, .env files, identifiable student records, or other private information. Use placeholders and .env.example for configuration documentation.
- Do not publish copyrighted assessment questions or restricted third-party materials without permission. Use original ACT-style items for public examples and benchmarks.
- Preserve third-party attribution, license notices, dataset provenance, and documentation of modifications. Do not assume the repository's software license applies to external datasets or assets.
- Do not send identifiable student information or restricted materials to external services without explicit authorization and an appropriate data-handling process.

## Definition of done

A change is complete when it satisfies the requested acceptance criteria, respects the specifications, has appropriate tests, updates affected documentation, and includes a concise record of what was verified and what remains uncertain. Do not claim success for work that has not been verified.
