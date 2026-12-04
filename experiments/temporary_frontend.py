"""Run the temporary taxonomy interface on this machine."""

import argparse
import logging
import os
import secrets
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

from adaptive_math.chatgpt_oauth import CALLBACK_PATH, ChatGPTOAuth, OAuthError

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
                PNG, JPEG, GIF or WebP. Up to 20 MiB per upload.
                Files stay on this machine.
            </p>
            <button type="submit">Upload item</button>
            <p id="upload-result" role="status"></p>
        </form>
    </section>
    <script>
        const signIn = document.querySelector('#sign-in');
        const signOut = document.querySelector('#sign-out');
        const accountState = document.querySelector('#account-state');
        const upload = document.querySelector('#upload');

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

        async function submit(form, output) {
            const button = form.querySelector('button');
            button.disabled = true;
            output.textContent = '';
            try {
                const response = await fetch(form.action, {
                    method: 'POST', body: new FormData(form),
                });
                output.textContent = await response.text();
            } catch {
                output.textContent = 'Could not reach the local server.';
            } finally {
                button.disabled = false;
            }
        }

        window.addEventListener('focus', refreshAccount);
        window.addEventListener('pageshow', refreshAccount);
        upload.addEventListener('submit', async event => {
            event.preventDefault();
            await submit(upload, document.querySelector('#upload-result'));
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


def create_app(oauth: ChatGPTOAuth) -> Flask:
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
    def upload() -> Response:
        try:
            message = receive_item()
        except ValueError as error:
            return Response(str(error), 400, mimetype="text/plain")
        return Response(message, mimetype="text/plain")

    return app


def receive_item() -> str:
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
    images = [file for file in request.files.getlist("images") if file.filename]
    for image in images:
        header = image.read(16)
        if not (
            header.startswith(
                (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")
            )
            or (header.startswith(b"RIFF") and header[8:12] == b"WEBP")
        ):
            raise ValueError("Choose PNG, JPEG, GIF or WebP images.")
    if not text and not images:
        raise ValueError("Enter text or choose a file to upload.")
    count = len(images)
    image_label = "image" if count == 1 else "images"
    return f"Received {len(text):,} text characters and {count} {image_label}."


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
