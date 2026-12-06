# 001 — Taxonomy construction

[Open the evaluation guide](evaluation.html) for the architecture, file map,
worked skill-pair example, metric definitions, and experiment settings. Open it
directly in a browser. It needs no server or external assets.

Run these commands from the repository root.

```sh
exp=experiments/001-taxonomy-construction

# Build a taxonomy from a dataset
uv run python "$exp/run.py" --dataset path/to/questions.jsonl

# Compare saved taxonomy generations
uv run python "$exp/evaluate.py" path/to/run-a path/to/run-b-taxonomy.jsonl

# Score the saved Luna judgments against the local hand review
uv run python "$exp/evaluator.py"

# Score fresh judgments on an alternate review file
uv run python "$exp/evaluator.py" path/to/review.jsonl --live \
  --experiment order_check
```

The runner uses the private 26MC1 questions 1–20 by default. It starts from a
copy of `data/taxonomy.jsonl` and writes a run directory and taxonomy export
under `outputs/`. A stopped run retains the saved records.

The taxonomy comparison reports size, redundancy, and consistency across skills,
classifications, and direct prerequisites. The benchmark measures verdict
agreement with hand labels. Its default input is the local
`outputs/run-2/skill-pair-review-50.jsonl`. That sample includes pairs chosen
because the saved judgments looked suspicious. The fixed-taxonomy baseline and
its annotations are pending.

Both evaluator commands use the same settings in
[`evaluation.toml`](evaluation.toml). Use `--experiment NAME` to select a table
and `--config PATH` for a different TOML file. Live requests use skill definitions.
If a reply has missing, duplicate, or out-of-range judgment indices, the evaluator
retries the same batch until it receives a complete reply. Press Ctrl+C to stop
the run. Progress, retry messages, and ChatGPT sign-in prompts go to stderr.
JSON goes to stdout. Store reports from private inputs in the ignored
`outputs/` directory. Use `evaluate.py --sign-out` to end the shared CLI session.

The separate local prototype starts with
`uv run --extra prototype python experiments/temporary_frontend.py` and serves
[the upload form](http://127.0.0.1:8765). It sends submitted items and the current
taxonomy to the signed-in ChatGPT account. Validated changes update
`data/taxonomy.jsonl`. Classification records and snapshots are kept in
`data/private/taxonomy-classifier/`. Use original or authorized items.
