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

## 2026-12-04 — Classification on upload

The prototype now sends assessment text and images with the current taxonomy to
GPT-6.2 Sol at medium reasoning effort through the signed-in ChatGPT account.
Model and reasoning effort can be configured at launch. OAuth credentials and
Responses API transport live in `adaptive_math.chatgpt`. The classification
package builds and validates proposals and records the result. The taxonomy
package owns the skill schema and graph operations.

A proposal is validated as a batch before changing the working JSONL. The page
shows directly tested skills, worked solutions, accepted edits, and merge or
split suggestions for review. Each accepted classification saves question data,
the proposal, returned skills, model metadata, and both versions under
`data/private/taxonomy-classifier/`. A prepared record makes the publication
recoverable if it stops after updating the taxonomy. Concurrent classifier
requests reject stale proposals.

Pytest uses fixture OpenAI responses to exercise a multipart upload, the OAuth
refresh flow, schema and graph validation, and recovery from interrupted writes.
Chromium verified that clicking Upload renders the directly tested skill and
shows it in the updated taxonomy using a fixture OpenAI response. Ruff lint and
format checks and mypy passed. OpenAI documents the model and OAuth inference
flow. Live sign-in, account-level model access, and classification quality still
need live verification.

## 2026-12-04 — Batch taxonomy construction

Added a command-line runner for the first taxonomy experiment. It validates
the private JSONL and loads linked PNGs before sign-in. The runner classifies
items in file order against a copy of the project taxonomy. Each accepted
proposal becomes the starting point for the next item. The runner writes a new
taxonomy JSONL in the experiment's ignored outputs after the last item.

Each run keeps its question index, classifier records, version snapshots, and
input and seed hashes together. The question index records elapsed time and
validation retries. Token counts are unavailable through the existing
classifier transport. A failed run retains its saved records for review.

Pytest covers cumulative taxonomy updates, diagram attachments, and a failed
batch. A simulated CLI run through the existing Responses client processed all
20 input records and attached the three linked images. Ruff lint, format checks,
and mypy passed.

The live GPT-6.2 Sol run at medium reasoning effort processed all 20 items with
three diagram attachments, zero abstentions, and zero validation retries. It
produced 39 skills. The final JSONL passed graph validation and matched the
last recorded taxonomy version. The assessment and run artifacts are local.

## 2026-12-04 — Shuffled assessment run

Repeated the live batch with a new order to inspect how the resulting taxonomy
varies across runs. Python's `random.Random(42).shuffle` reordered the original
JSONL records without changing their bytes or diagram references. The shuffled
copy sits beside the original in the private data directory so the relative
diagram paths still resolve.

Run `26MC1-questions-01-20-shuffled-yqrcjitj` used code revision `84715e0`,
GPT-6.2 Sol at medium reasoning effort, and the same classifier prompt and
empty initial taxonomy as run `26MC1-questions-01-20-7yuvel2k`. Both processed
20 questions and three diagram attachments with zero abstentions and zero
validation retries. The shuffled run produced 26 skills. The original run
produced 39. With one live run per order, differences may reflect both item
order and model variability. The client records no token counts.

Verified the exact record permutation, the question and diagram inputs saved
for each classification, and the hashes and graph validity of each taxonomy
snapshot. Both final JSONLs matched their last recorded version. The run
manifests, question indexes, and taxonomies remain in the ignored outputs
directory. All 57 tests, Ruff lint and formatting, and mypy passed.

## 2026-12-04 — Skill design principles

Added a seven-rule table to §2.1.6 of the taxonomy specification to guide how
skills are defined, assessed, and reused. Placing it after the taxonomy update
rules preserves the numbering of the existing sections. Applying the principles
to individual skills still requires mathematical judgment.

Reviewed the table against the requested principles and existing taxonomy
rules. All 57 tests, Ruff lint and formatting, and mypy passed.

## 2026-12-04 — Seed taxonomy

Defined the 21 requested reference skills in `data/seed-taxonomy.jsonl` and
copied the validated records into the previously empty `data/taxonomy.jsonl`.
Each skill has a stable ID, a mastery description, original worked examples,
and a scope statement that distinguishes it from nearby skills.

Prerequisite links encode knowledge needed for the stated skill. For example,
two-step equations require both kinds of one-step equation solving. Binomial
squares can be mastered through the square identity, so general binomial
multiplication is an alternative method. Fraction comparison can likewise be
mastered using multiple methods, including equivalent fractions or
cross-products with positive denominators.

Checked that both files contain all 21 requested skills, validated both
graphs, and confirmed that the files are byte-identical at initialization.
Added a test that verifies the seed loads and its IDs are available in the
working taxonomy as its records evolve. All 58 tests, Ruff lint and
formatting, and mypy passed. Classifier behavior with this seed remains
unevaluated.

## 2026-12-04 — Canonical classifier prompt examples

Added four complete JSON proposals to the classifier prompt to illustrate the
taxonomy's rules for reuse, directly tested skills, and additions. The negative
integer power already fits its existing specification. The two-step equation
and the negative rational power each assess a combined procedure, with their
prerequisites represented in the worked steps. The midpoint item uses concrete
endpoints and proposes a reusable coordinate geometry skill absent from the seed.
The prompt directs the classifier to reuse any adequate midpoint skill supplied
in a later taxonomy.

The four examples passed schema and graph validation through `QuestionClassifier`
using temporary copies of the seed taxonomy. The midpoint example was the only
one to produce a taxonomy change. All 62 tests, Ruff lint and formatting, and
mypy passed. Live model behavior with the revised prompt remains unevaluated.

## 2026-12-04 — Seeded taxonomy experiment reruns

Reran experiment 001 on the original 26MC1 questions 1–20 and the saved
seed-42 shuffle at revision `c935b4c`. Each run started from the same 21-skill
taxonomy and used the revised classifier prompt with GPT-6.2 Sol at medium
reasoning effort through the ChatGPT plan. The dataset hashes match the earlier
runs. The run manifests record the dataset, starting taxonomy, and prompt hashes.

| Order | Run ID | Questions | Skills added | Final skills | Processing time |
| --- | --- | ---: | ---: | ---: | ---: |
| Unshuffled | `26MC1-questions-01-20-tryp8yuj` | 20 | 20 | 41 | 378.9 s |
| Shuffled | `26MC1-questions-01-20-shuffled-02v0yilb` | 20 | 21 | 42 | 382.7 s |

Each run processed three diagram attachments with zero abstentions and zero
validation retries. Verified each saved question and diagram against its input,
the taxonomy graph and hash at every saved version, and the final JSONL against
the last recorded taxonomy version. The new artifacts are in the experiment's
Git-ignored `outputs/` directory. All 62 tests, Ruff lint and formatting, and
mypy passed.

One live run per order leaves item order and model variability confounded.
Classification accuracy and fixed-taxonomy baseline performance remain
unmeasured. Token usage is unavailable through the batch client.

## 2026-12-04 — Taxonomy consistency evaluator

Added a CLI that accepts any number of saved taxonomy generations and reports
taxonomy size, prerequisite count, redundancy, concept agreement,
classification agreement, and prerequisite agreement as JSON. Taxonomy file
arguments use their companion question indexes and classification histories
when available. The evaluator verifies the final taxonomy against the last
saved classification version and records seed, prompt, and question provenance.

The existing ChatGPT sign-in supplies structured semantic judgments with
GPT-6.2 Sol and medium reasoning effort by default. Skill definitions drive
the judgments. The evaluator uses saved question content locally to pair the
same items across runs. Classification agreement uses a one-to-one match of
directly tested skill definitions at classification time. A prerequisite vote
requires equivalent endpoints in the same direction. Each other output
contributes at most one vote per item. Uncertain or unavailable comparisons
contribute zero votes to the 40% threshold.

All 71 tests, Ruff lint and formatting, and mypy passed. Synthetic fixtures
covered the inclusive cutoff, skill scope changes, overlap, edge direction,
unavailable classifications, and the CLI with simulated ChatGPT sign-in.
Live semantic judgments and the reports for the four saved generations remain
unverified. Comparing all four combines the earlier empty-seed and later
seeded configurations. Evaluation within either ordered/shuffled pair holds
the seed and classifier instructions constant.

## 2026-12-04 — GPT-6 Luna and saved CLI sign-in

Switched the evaluator to GPT-6 Luna with medium reasoning effort. The
evaluator and batch runner now share a saved ChatGPT session under
`$XDG_STATE_HOME/adaptive-math/`. The owner-only credential file stores the
access token, refresh token, and expiry. An interprocess file lock protects
refresh and its atomic token replacement. A rejected or expired refresh token
is cleared so the CLI can prompt again. Temporary request failures preserve
the saved session. The evaluator's `--sign-out` command removes the saved
credentials and attempts revocation.

All 80 tests, Ruff lint and formatting, and mypy passed. Mocked OAuth covered
reuse after restart, concurrent access during rotation, file permissions,
terminal and temporary refresh errors, and sign-out. Git ignore checks
covered the credential, temporary write, and lock filenames. Live sign-in,
account-level Luna access, and the four saved generations remain unverified.

## 2026-12-04 — Private datasets for the second experiment run

Prepared 25MC4 Math questions 1–30 for the item-order comparison from the local
`data/private/master-test-map-math.json` export. Its SHA-256 is
`3b7dfaeae57d0cb4cbf30bc317da26335f7a2940f8d8a1e49660409d47463673`.
The five private `run-2` JSONLs use the first run's LaTeX format with A–D
choices, optional local diagram links, and no answer keys. The ordered file's
SHA-256 is `5db96d958c78add787969d922e78ae06d3fac55e83613eb1024ef9c5c5ff3b81`.
The reversed file runs from question 30 to question 1. The three shuffles
independently use Python 3.13's `random.Random(seed).shuffle` on the ordered
records with seeds 42, 43, and 44 in filename order.

Updated the LaTeX and image paths in both 26MC1 files for their move into
`run-1` and pointed the batch runner's default at the moved ordered file.
The path updates change the dataset hashes. Saved experiment outputs retain
the hashes of the files used for those runs.

Verified all five run-2 orders contain the same 30 records and that the runner
loads five PNGs in each. Both run-1 files load 20 records and three PNGs each.
Verified the default and explicit dataset paths through the CLI with model
calls mocked. All 80 tests, Ruff lint and formatting, and mypy passed.
Classification behavior with the new datasets remains unevaluated. The forms
share two items. 25MC4 question 3 matches 26MC1 question 7, and question 16
appears on both forms.

## 2026-12-05 — Hand-reviewed skill-pair benchmark

Added `experiments/001-taxonomy-construction/evaluator.py` to measure exact
verdict agreement with the 50 hand-reviewed skill pairs in the local run-2
JSONL. The command scores the saved Luna judgments locally by default.
`--live` adds fresh judgments through the same pairing, review prompt, and
batching code as the taxonomy evaluator. The report records confusion counts,
per-verdict precision, recall and F1, and agreement by category and pair.

The source JSONL has SHA-256
`e56174c312b204f428c5c855ce1150a36d4e639fb0271cdbe8f7e8dfad04ccf5`.
The saved GPT-6 Luna judgments at medium reasoning effort agreed with 36 of 50
hand labels. All ten pairs selected for suspicious Luna judgments disagreed.
The selected sample and the original full-evaluation batches limit how this
score can be compared with fresh runs on the 50 pairs alone.

Verified the command against the local file and tested live mode with a mocked
ChatGPT session, including the exact skill-only request and response alignment.
All 85 tests, Ruff lint and formatting, and mypy passed. Fresh model performance
on the benchmark remains unmeasured.

## 2026-12-05 — Taxonomy evaluator refactor and experiment profiles

Split taxonomy artifact loading and comparison, benchmark scoring, evaluator
configuration, semantic requests, and shared CLI setup into separate modules.
Both CLI commands retain their defaults. Named TOML profiles control model,
effort, batch size, ordering, seed, instructions, input and response formats,
repetitions, and aggregation. Default repetition yields the original verdict.
Additional repetitions can require a strict majority or unanimity, with
unresolved votes reported as uncertain.

Reports now retain the exact prompt, schema, and batch input with SHA-256
fingerprints for each, the serialized request body, and the input data. A batch
also records its response ID, returned model, raw output, and available token
usage. Taxonomy history hashes are based on the bytes the evaluator parsed.
The HTML maintenance guide explains request flow, the four comparison metrics,
benchmark scoring, experiment setup, and interpretation limits.

Compared the previous evaluator and the refactor on all five local run-2
generations with mocked judgments. All 435 default request bodies were
byte-identical, and all existing report fields matched. Offline rescoring
preserved the saved benchmark’s 36 of 50 matches and all previous metrics.
The 92 tests include a mocked Responses stream that verifies body hashes,
token usage, repetition, and scoring. Ruff checks and mypy passed. The HTML
guide was checked in Chromium at desktop and mobile widths.

Fresh model performance remains unmeasured. Pair selection remains
quadratic, and the CLI aborts on an invalid batch. The historical local
run-2 checkpoint scripts depend on the evaluator at revision 01e189e.

## 2026-12-05 — Skill-pair judgment retries

Both live evaluator commands retry the affected batch when ChatGPT returns
missing, duplicate, or out-of-range judgment indices. Each retry sends the
same request and prints the pair range, repetition, and attempt to stderr.
Retries continue until the batch validates or the run is interrupted. The JSON
report records rejected replies and their available usage in
`rejected_responses`. Only validated judgments enter the scores.

All 92 tests, Ruff lint and formatting, and mypy passed. Mocked replies covered
consecutive failures, recovery, and continued processing of later batches. A
CLI test verified that retry messages go to stderr and the report goes to
stdout. Live recovery remains unverified. The retry applies to judgment
indices in replies that pass schema validation.
