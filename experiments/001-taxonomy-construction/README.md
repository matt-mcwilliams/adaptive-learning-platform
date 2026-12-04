# 001 — Taxonomy construction

The runner, evaluation, annotations, and results are placeholders. The experiment
will compare dynamic taxonomy construction with a fixed-taxonomy baseline.

## Local prototype

Run from the repository root and open `http://127.0.0.1:8765` in your browser.

```sh
uv run --extra prototype python experiments/temporary_frontend.py
```

Paste item text, attach a UTF-8 text file, or select images. **Upload item** checks
the submission and reports what the local server received. The server discards the
submission after responding.

**Continue with ChatGPT** opens OpenAI sign-in in a separate tab. Once OpenAI
returns you to the local prototype, return to the original tab. The prototype uses
OpenAI's local open-source registration flow and makes zero model requests.
[OpenAI's registration and sign-in guide](https://developers.openai.com/siwc/token-sharing-open-source/sign-in)

The local registration is saved in `adaptive-math/chatgpt-oauth.json` under
`$XDG_STATE_HOME` (default `~/.local/state`). Sign-in lasts until sign-out or until
the server stops. The prototype supports one ChatGPT account per local registration.
