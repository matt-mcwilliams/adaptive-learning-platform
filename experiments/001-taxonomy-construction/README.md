# 001 — Taxonomy construction

The experiment evaluates how consistently repeated classifications construct a
taxonomy. The fixed-taxonomy baseline and its annotations are pending.

## Batch classification

Run from the repository root:

```sh
uv run python experiments/001-taxonomy-construction/run.py
```

Open the local link if the runner prompts you to sign in with ChatGPT. The
default input is the private 26MC1 questions 1–20 JSONL in `data/private/run-1/`
under the experiment directory. The runner submits the LaTeX and linked PNGs
to OpenAI in dataset order. Use only items you are authorized to send. Pass
`--dataset PATH` to select another file, such as one of the five 25MC4 orders
in `data/private/run-2/`.

Each run starts from a copy of `data/taxonomy.jsonl`. After processing the dataset,
the runner writes a new `*-taxonomy.jsonl` under the experiment's Git-ignored
`outputs/`. The corresponding run directory holds the working taxonomy,
classification records, and a question index. If a run stops early, its
directory retains the records saved so far.

## Evaluate saved generations

Run from the repository root. This command selects the four saved generations
and writes the JSON report to the ignored outputs directory.

```sh
experiment=experiments/001-taxonomy-construction
prefix="$experiment/outputs/26MC1-questions-01-20"
uv run python "$experiment/evaluate.py" \
  "$prefix-7yuvel2k-taxonomy.jsonl" \
  "$prefix-shuffled-yqrcjitj-taxonomy.jsonl" \
  "$prefix-tryp8yuj-taxonomy.jsonl" \
  "$prefix-shuffled-02v0yilb-taxonomy.jsonl" \
  > "$experiment/outputs/evaluation-four.json"
```

Pass any subset or additional taxonomy JSONL files as positional arguments.
A run directory also works. For an exported `NAME-taxonomy.jsonl`, the
evaluator looks in the sibling `NAME/` directory for the question index and
classification records. A standalone taxonomy supports the graph and skill
metrics. Its classification agreement is unavailable.

To compare the seeded ordered and shuffled generations with each other, use
only the last two inputs in the command and choose a separate report filename.
The first two inputs share the earlier empty seed and classifier prompt. The
report records the question order, hashes, and classifier settings for each run.
Comparing within a pair holds the seed and prompt constant. Each generation
still reflects model variability.

For semantic comparisons, open the ChatGPT sign-in link if prompted. The evaluator
uses GPT-6 Luna with medium reasoning effort by default. Use `--model MODEL`
and `--reasoning-effort EFFORT`, or the same environment variables as the
runner, to override these settings. Semantic requests contain skill names and
specifications, including their examples. The saved assessment text and
diagrams are used locally to verify question identity. Sign-in and progress go
to stderr, and the report goes to stdout.

### Reuse your ChatGPT sign-in

The evaluator and batch runner share a saved CLI session. Sign in once when
prompted. Later commands reuse the session and refresh it as needed. The
credential file is `adaptive-math/chatgpt-cli-session.json` under
`$XDG_STATE_HOME` (default `~/.local/state`). It has owner-only permissions.
The CLI prompts again if OpenAI rejects the saved refresh token as expired or
revoked. [OpenAI's session guidance](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions)

To end the saved CLI session and revoke its refresh token, run this command
from the repository root.

```sh
uv run python experiments/001-taxonomy-construction/evaluate.py --sign-out
```

### How to read the report

- **Taxonomy size and prerequisite count** count skill records and directed
  direct prerequisite relationships in the final taxonomy.
- **Redundancy** counts equivalent pairs and pairs whose overlap exceeds the
  skill granularity and reuse rules. Pairs with insufficient evidence are
  marked uncertain. [Taxonomy specification](../../specs/taxonomy.md)
- **Concept agreement** checks whether each final skill has an equivalent
  definition in each other run. Each other run contributes at most one match.
- **Classification agreement** matches questions by test key and number and
  verifies their saved content. A match requires a one-to-one equivalence between
  the sets of directly tested skills recorded when those questions were classified.
- **Prerequisite agreement** requires the same direction and equivalent skills
  at both endpoints of a direct prerequisite relationship.

Each agreement metric lists per-item support and flags `included` when support
reaches 40% of all other supplied runs. Four runs require two matches among the
three others. Uncertain matches, missing classifications, and abstentions
contribute zero support. Agreement is undefined for a single run.

## Local prototype

Run from the repository root and open `http://127.0.0.1:8765` in your browser.

```sh
uv run --extra prototype python experiments/temporary_frontend.py
```

Select **Continue with ChatGPT** and sign in in the new tab, then return to the
prototype. Paste item text, attach a UTF-8 text file, or select images. **Upload
item** sends the material and the current taxonomy to OpenAI using the signed-in
account's ChatGPT plan. The default is GPT-6.2 Sol with medium reasoning effort.
Set `ADAPTIVE_MATH_MODEL` or `ADAPTIVE_MATH_REASONING_EFFORT` before starting the
server to use a different setting available to your account.
[OpenAI's sign-in guide](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)
[OpenAI's model and inference guide](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

The page lists directly tested skills and shows worked examples, accepted taxonomy
changes, and any merge or split suggestions for manual review. Open **Current
taxonomy** to see skill specifications and direct prerequisites.

Validated changes update `data/taxonomy.jsonl`. Classification records and
recoverable taxonomy snapshots are stored under the Git-ignored directory
`data/private/taxonomy-classifier/`. These records include the uploaded question
and images. Use original or authorized assessment items without student records.

The local registration is saved in `adaptive-math/chatgpt-oauth.json` under
`$XDG_STATE_HOME` (default `~/.local/state`). Access and refresh tokens stay in
the prototype server's memory. Sign-in lasts until sign-out or until the
server stops. The prototype supports one ChatGPT account per local registration.
