"""Run the temporary taxonomy interface on this machine."""

import argparse
import logging
import os
import secrets
from base64 import b64encode
from functools import partial
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    flash,
    redirect,
    render_template_string,
    request,
    session,
    url_for,
)

from adaptive_math.chatgpt.oauth import (
    CALLBACK_PATH,
    ChatGPTOAuth,
    OAuthError,
    SignInRequired,
)
from adaptive_math.chatgpt.responses import InferenceError, ResponsesClient
from adaptive_math.classification import (
    InvalidProposal,
    QuestionClassifier,
    QuestionData,
    TaxonomyChanged,
)
from adaptive_math.classification.openai import propose_classification
from adaptive_math.taxonomy import DEFAULT_TAXONOMY_PATH, Taxonomy

MAX_TEXT_BYTES = 100_000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Taxonomy construction | Adaptive Math</title>
<style>
    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    body {
        margin: 0;
        background: #f6f5ef;
        color: #21332e;
        font: 1rem/1.55 system-ui, sans-serif;
    }
    main { width: min(43rem, 100%); margin: auto; padding: 2.5rem 1rem; }
    header p { margin: 0; color: #486158; }
    h1 {
        margin: .15rem 0 1.5rem;
        font: 500 clamp(2rem, 7vw, 3.25rem)/1.1 Georgia, serif;
        letter-spacing: -.035em;
    }
    h2 { margin: 0 0 1rem; font-size: 1.2rem; }
    section {
        background: #fff;
        border: 1px solid #d3ded6;
        border-radius: .8rem;
        padding: clamp(1rem, 4vw, 1.5rem);
        margin-bottom: 1rem;
    }
    .account { display: flex; align-items: center; flex-wrap: wrap; gap: .65rem 1rem; }
    .account h2, .account p { margin: 0; }
    .account h2 { margin-right: auto; }
    label { display: block; font-weight: 650; margin: .85rem 0 .3rem; }
    textarea, input, button { font: inherit; }
    textarea, input[type=file] {
        display: block;
        width: 100%;
        padding: .6rem;
        border: 1px solid #879c91;
        border-radius: .4rem;
        background: #fcfdfb;
        color: inherit;
    }
    textarea { min-height: 8rem; resize: vertical; }
    button {
        border: 1px solid transparent;
        border-radius: .4rem;
        padding: .45rem .85rem;
        color: #fff;
        background: #225746;
        cursor: pointer;
    }
    button:disabled { opacity: .65; cursor: wait; }
    .secondary { color: #21332e; border-color: #879c91; background: #fff; }
    a { color: #225746; }
    :focus-visible { outline: 3px solid #78651a; outline-offset: 2px; }
    .muted { font-size: .875rem; color: #486158; }
    details { margin-top: .75rem; }
    summary { cursor: pointer; font-weight: 650; }
    .skill-specification { white-space: pre-wrap; }
    [role=status]:empty { display: none; }
</style>
<main>
    <header>
        <p>Adaptive Math</p>
        <h1>Taxonomy construction</h1>
    </header>
    {% if auth_result %}
    <section>
        <h2>ChatGPT sign-in</h2>
        {% for message in get_flashed_messages() %}<p>{{ message }}</p>{% endfor %}
        <p><a href="/">Return to the experiment</a></p>
    </section>
    {% else %}
    <section class="account" aria-labelledby="account-heading">
        <h2 id="account-heading">ChatGPT account</h2>
        <p class="muted" id="account-state" role="status">
            {{ 'Signed in' if signed_in else 'Signed out' }}
        </p>
        <form id="sign-in" method="post" action="/auth/start" target="_blank"
              rel="noopener" {% if signed_in %}hidden{% endif %}>
            <input type="hidden" name="csrf" value="{{ csrf }}">
            <button class="secondary" type="submit" data-oai-siwc-button>
                Continue with ChatGPT
            </button>
        </form>
        <form id="sign-out" method="post" action="/auth/sign-out"
              {% if not signed_in %}hidden{% endif %}>
            <input type="hidden" name="csrf" value="{{ csrf }}">
            <button class="secondary" type="submit">Sign out</button>
        </form>
        <p id="sign-out-message" class="muted" role="status"></p>
    </section>
    <section aria-labelledby="item-heading">
        <h2 id="item-heading">Assessment item</h2>
        <form id="upload" method="post" action="/upload" enctype="multipart/form-data">
            <input type="hidden" name="csrf" value="{{ csrf }}">
            <label for="text">Item text</label>
            <textarea id="text" name="text" maxlength="{{ max_text }}"></textarea>
            <label for="text-file">Text file</label>
            <input id="text-file" name="text_file" type="file" accept=".txt,text/plain">
            <label for="images">Images</label>
            <input id="images" name="images" type="file" multiple
                   accept="image/png,image/jpeg,image/gif,image/webp"
                   aria-describedby="upload-limit">
            <p id="upload-limit" class="muted">
                PNG, JPEG, non-animated GIF or WebP. Up to 20 MiB per upload.
                Upload sends the question and images to OpenAI for classification.
            </p>
            <button type="submit">Upload item</button>
            <p id="upload-result" role="status"></p>
        </form>
    </section>
    <section id="classification" aria-label="Classification result" hidden></section>
    <section>
        <details id="taxonomy">
            <summary>Current taxonomy</summary>
            <div id="taxonomy-skills"></div>
        </details>
    </section>
    <script>
        const signIn = document.querySelector('#sign-in');
        const signOut = document.querySelector('#sign-out');
        const accountState = document.querySelector('#account-state');
        const upload = document.querySelector('#upload');
        const classification = document.querySelector('#classification');
        const taxonomy = document.querySelector('#taxonomy');
        const taxonomySkills = document.querySelector('#taxonomy-skills');

        async function refreshAccount() {
            try {
                const response = await fetch('/auth/status');
                if (!response.ok) return;
                const {signed_in} = await response.json();
                signIn.hidden = signed_in;
                signOut.hidden = !signed_in;
                accountState.textContent = signed_in ? 'Signed in' : 'Signed out';
            } catch {
                accountState.textContent = 'Local server unavailable';
            }
        }

        async function loadTaxonomy() {
            try {
                const response = await fetch('/taxonomy');
                if (response.ok) taxonomySkills.innerHTML = await response.text();
                else taxonomySkills.textContent = await response.text();
            } catch {
                taxonomySkills.textContent = 'Could not reach the local server.';
            }
        }

        async function submit(form, output, onSuccess) {
            const button = form.querySelector('button');
            button.disabled = true;
            output.textContent = onSuccess ? 'Classifying question…' : '';
            try {
                const response = await fetch(form.action, {
                    method: 'POST', body: new FormData(form),
                });
                const body = await response.text();
                if (response.ok && onSuccess) {
                    onSuccess(body);
                    output.textContent = 'Classification complete.';
                } else {
                    output.textContent = body;
                }
            } catch {
                output.textContent = 'Could not reach the local server.';
            } finally {
                button.disabled = false;
            }
        }

        window.addEventListener('focus', refreshAccount);
        window.addEventListener('pageshow', refreshAccount);
        taxonomy.addEventListener('toggle', () => {
            if (taxonomy.open) loadTaxonomy();
        });
        upload.addEventListener('submit', async event => {
            event.preventDefault();
            classification.hidden = true;
            await submit(upload, document.querySelector('#upload-result'), body => {
                classification.innerHTML = body;
                classification.hidden = false;
                if (taxonomy.open) loadTaxonomy();
            });
            await refreshAccount();
        });
        signOut.addEventListener('submit', async event => {
            event.preventDefault();
            await submit(signOut, document.querySelector('#sign-out-message'));
            await refreshAccount();
        });
    </script>
    {% endif %}
</main>
</html>"""

CLASSIFICATION = """
<h2>Skills directly tested</h2>
{% if proposal.abstention_reason %}
    <p>{{ proposal.abstention_reason }}</p>
{% elif record.directly_tested_skills %}
    <ul>
    {% for skill in record.directly_tested_skills %}
        <li>
            <strong>{{ skill.skill_name }}</strong>
            · {{ proposal.directly_tested[loop.index0].reason }}
        </li>
    {% endfor %}
    </ul>
{% else %}
    <p>No directly tested skills were identified.</p>
{% endif %}
{% if proposal.solutions %}
    <details>
        <summary>Example solutions</summary>
        {% for solution in proposal.solutions %}
            <h3>{{ solution.name }}</h3>
            <ol>
            {% for step in solution.steps %}
                <li>{{ step.description }}
                    {% set step_skill = step.skill_id or 'Test-taking strategy' %}
                    <span class="muted">({{ step_skill }})</span>
                </li>
            {% endfor %}
            </ol>
        {% endfor %}
    </details>
{% endif %}
{% if proposal.additions or proposal.updates %}
    <details>
        <summary>Taxonomy changes</summary>
        <ul>
        {% for skill in proposal.additions %}
            <li>Added {{ skill.skill_name }}</li>
        {% endfor %}
        {% for update in proposal.updates %}
            <li>Updated {{ update.skill.skill_name }} · {{ update.reason }}</li>
        {% endfor %}
        </ul>
    </details>
{% endif %}
{% if proposal.manual_review %}
    <details>
        <summary>Suggestions for manual review</summary>
        <ul>
        {% for review in proposal.manual_review %}
            <li>
                {{ review.operation|capitalize }} {{ review.skill_ids|join(', ') }}
                · {{ review.reason }}
            </li>
        {% endfor %}
        </ul>
    </details>
{% endif %}
"""

TAXONOMY = """
{% for skill in skills %}
    <details>
        <summary>{{ skill.skill_name }}</summary>
        <p class="muted">{{ skill.id }}</p>
        <p class="skill-specification">{{ skill.skill_specification }}</p>
        <p>Prerequisites</p>
        {% if skill.prerequisite_ids %}
            <ul>
            {% for id in skill.prerequisite_ids %}<li>{{ names[id] }}</li>{% endfor %}
            </ul>
        {% else %}<p>None</p>{% endif %}
    </details>
{% else %}
    <p>The taxonomy is empty.</p>
{% endfor %}
"""


def create_app(
    oauth: ChatGPTOAuth,
    classifier: QuestionClassifier | None = None,
    model: ResponsesClient | None = None,
) -> Flask:
    classifier = classifier or QuestionClassifier(
        DEFAULT_TAXONOMY_PATH,
        DEFAULT_TAXONOMY_PATH.parent / "private" / "taxonomy-classifier",
    )
    model = model or ResponsesClient(
        model=os.getenv("ADAPTIVE_MATH_MODEL", "gpt-6.2-sol"),
        reasoning_effort=os.getenv("ADAPTIVE_MATH_REASONING_EFFORT", "medium"),
    )
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_bytes(32),
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
        SESSION_COOKIE_NAME="adaptive_math_prototype",
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
    )

    @app.before_request
    def verify_form() -> None:
        if request.method == "POST":
            csrf = session.get("browser_id")
            submitted = request.form.get("csrf", "")
            if not csrf or not secrets.compare_digest(
                csrf.encode(), submitted.encode()
            ):
                abort(403)

    @app.after_request
    def protect_response(response: Response) -> Response:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.errorhandler(403)
    def invalid_form(_error):
        return Response(
            "Reload the experiment and try again.", 403, mimetype="text/plain"
        )

    @app.errorhandler(413)
    def upload_too_large(_error):
        return Response("Keep the upload under 20 MiB.", 413, mimetype="text/plain")

    @app.get("/")
    def index() -> str:
        if "browser_id" not in session:
            session["browser_id"] = secrets.token_urlsafe(32)
        browser_id = session["browser_id"]
        return render_template_string(
            PAGE,
            csrf=browser_id,
            signed_in=oauth.signed_in(browser_id),
            max_text=MAX_TEXT_BYTES,
        )

    @app.post("/auth/start")
    def start_auth() -> Response:
        try:
            url = oauth.start(
                session["browser_id"], url_for("callback", _external=True)
            )
        except OAuthError as error:
            flash(str(error))
            return redirect(url_for("auth_result"), code=303)
        return redirect(url, code=303)

    @app.get(CALLBACK_PATH)
    def callback() -> Response:
        try:
            oauth.complete(
                session.get("browser_id", ""), request.args.to_dict(flat=False)
            )
        except OAuthError as error:
            flash(str(error))
        else:
            flash("Signed in. You can close this tab and return to the experiment.")
        return redirect(url_for("auth_result"), code=303)

    @app.get("/auth/result")
    def auth_result() -> str:
        return render_template_string(PAGE, auth_result=True)

    @app.get("/auth/status")
    def auth_status() -> dict[str, bool]:
        return {"signed_in": oauth.signed_in(session.get("browser_id", ""))}

    @app.post("/auth/sign-out")
    def sign_out() -> Response:
        try:
            oauth.sign_out(session["browser_id"])
        except OAuthError as error:
            return Response(str(error), 502, mimetype="text/plain")
        return Response("Signed out of the prototype.", mimetype="text/plain")

    @app.post("/upload")
    def upload() -> str | Response:
        try:
            question = receive_item()
        except ValueError as error:
            return Response(str(error), 400, mimetype="text/plain")
        try:
            token = oauth.access_token(session["browser_id"])
            propose = partial(propose_classification, model, access_token=token)
            record = classifier.classify(question, propose)
        except SignInRequired as error:
            return Response(str(error), 401, mimetype="text/plain")
        except TaxonomyChanged as error:
            return Response(str(error), 409, mimetype="text/plain")
        except (InvalidProposal, InferenceError, OAuthError) as error:
            return Response(str(error), 502, mimetype="text/plain")
        except (OSError, ValueError):
            return Response(
                "Could not load or save classification data.",
                500,
                mimetype="text/plain",
            )
        return render_template_string(
            CLASSIFICATION, record=record, proposal=record.proposal
        )

    @app.get("/taxonomy")
    def browse_taxonomy() -> str | Response:
        try:
            skills = Taxonomy(classifier.taxonomy_path).get_taxonomy()
        except (OSError, ValueError):
            return Response("Could not load the taxonomy.", 500, mimetype="text/plain")
        return render_template_string(
            TAXONOMY,
            skills=skills,
            names={skill.id: skill.skill_name for skill in skills},
        )

    return app


def receive_item() -> QuestionData:
    text = request.form.get("text", "")
    text_file = request.files.get("text_file")
    if text_file and text_file.filename:
        raw = text_file.read(MAX_TEXT_BYTES + 1)
        if len(raw) > MAX_TEXT_BYTES:
            raise ValueError("Keep the text under 100 KB.")
        try:
            text = "\n".join(filter(None, (text, raw.decode("utf-8-sig"))))
        except UnicodeDecodeError:
            raise ValueError("Choose a UTF-8 text file.") from None

    text = text.strip()
    if len(text.encode()) > MAX_TEXT_BYTES:
        raise ValueError("Keep the text under 100 KB.")
    images = []
    for file in request.files.getlist("images"):
        if not file.filename:
            continue
        image = file.read()
        if image.startswith(b"\x89PNG\r\n\x1a\n"):
            media_type = "png"
        elif image.startswith(b"\xff\xd8\xff"):
            media_type = "jpeg"
        elif image.startswith((b"GIF87a", b"GIF89a")):
            media_type = "gif"
        elif image.startswith(b"RIFF") and image[8:12] == b"WEBP":
            media_type = "webp"
        else:
            raise ValueError("Choose PNG, JPEG, GIF or WebP images.")
        images.append(f"data:image/{media_type};base64,{b64encode(image).decode()}")
    if not text and not images:
        raise ValueError("Enter text or choose a file to upload.")
    return QuestionData(text=text, images=images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    state_home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    oauth = ChatGPTOAuth(state_home / "adaptive-math" / "chatgpt-oauth.json")
    # The default access log includes OAuth callback query strings.
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    create_app(oauth).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
