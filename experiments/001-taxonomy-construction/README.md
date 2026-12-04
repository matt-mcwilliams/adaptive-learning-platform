# 001 — Taxonomy construction

The experiment will compare dynamic taxonomy construction with a fixed-taxonomy
baseline. Evaluation, annotations, and published results are placeholders.

## Batch classification

Run from the repository root:

```sh
uv run python experiments/001-taxonomy-construction/run.py
```

Open the local link printed by the runner and sign in with ChatGPT. The default
input is the private 26MC1 questions 1–20 JSONL. The runner submits the LaTeX and
linked PNGs to OpenAI in dataset order. Use only items you are authorized to
send. To select another dataset with the same fields, pass `--dataset PATH`.

Each run starts from a copy of `data/taxonomy.jsonl`. After processing the dataset,
the runner writes a new `*-taxonomy.jsonl` under the experiment's Git-ignored
`outputs/`. The corresponding run directory holds the working taxonomy,
classification records, and a question index. If a run stops early, its
directory retains the records saved so far.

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
server memory. Sign-in lasts until sign-out or until the server stops. The
prototype supports one ChatGPT account per local registration.
