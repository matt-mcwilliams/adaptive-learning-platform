# Implementation Log

## 2026-12-04 — Local taxonomy storage

Added an empty `data/taxonomy.jsonl` and an `adaptive_math.taxonomy` package for reading, editing, and validating the skill graph. The stored records use stable IDs and the four fields defined in the taxonomy specification. The API returns immutable records and direct relationships by default. Prerequisite lookup can also traverse the full graph.

Edits validate the candidate graph before replacing the working copy. A reload only replaces the working copy after validating the full file. A save writes one JSON object per line and atomically replaces the prior file.

Verification used pytest on Python 3.12 and 3.13, Ruff lint and format checks, and mypy. The tests cover JSONL round trips, relationship queries, invalid records and graphs, reload behavior, and recovery from a failed save.

The API validates graph structure. Skill definitions and whether a prerequisite is mathematically necessary still require review. Independent writers targeting one file can overwrite each other's saved snapshots. Proposal-level transactions and taxonomy version tracking remain part of the classifier milestone.

## 2026-12-04 — Taxonomy experiment scaffold and local prototype

Created the milestone 001 placeholders for the runner, evaluation, annotations,
and results. The temporary Flask interface accepts pasted text, UTF-8 text files,
and images on the loopback interface. It reports receipt and discards the upload
after responding. The classification and evaluation logic is still pending.

`adaptive_math.chatgpt_oauth` uses OpenAI's local open-source registration flow
with PKCE and signed ID token validation. The prototype stores the registration
identifiers in owner-only local state and holds the refresh token in memory for
sign-out. It supports one ChatGPT account per local registration and makes zero
model requests.

Verification covered pytest, Ruff lint and formatting, and mypy. A Chromium
check submitted text and an image, followed a simulated OAuth denial, and
confirmed that the original tab kept its draft. Signed test tokens exercised the
successful callback and token validation. Live sign-in remains unverified after
OpenAI returned a browser challenge during automated verification.
