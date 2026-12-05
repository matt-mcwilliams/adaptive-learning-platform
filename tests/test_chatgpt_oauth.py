import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from time import time
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from adaptive_math.chatgpt import oauth

CALLBACK = "http://127.0.0.1:8765/auth/callback"
CLIENT = "oaiapp_fixture"
BROWSER = "local-browser"


def authorization(flow: oauth.ChatGPTOAuth, callback: str = CALLBACK) -> dict[str, str]:
    url = urlsplit(flow.start(BROWSER, callback))
    assert url.scheme == "https"
    assert url.netloc == "auth.openai.com"
    assert url.path == "/api/accounts/authorize"
    return {field: values[0] for field, values in parse_qs(url.query).items()}


@pytest.fixture
def provider(monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    signing_keys = Mock()
    signing_keys.get_signing_key_from_jwt.return_value = SimpleNamespace(
        key=key.public_key()
    )
    monkeypatch.setattr(oauth.jwt, "PyJWKClient", lambda *args, **kwargs: signing_keys)
    post = Mock()
    monkeypatch.setattr(oauth, "_post_form", post)

    def issue(nonce, **overrides):
        now = int(time())
        claims = {
            "iss": oauth.ISSUER,
            "aud": CLIENT,
            "sub": "chatgpt-subject",
            "iat": now,
            "exp": now + 120,
            "nonce": nonce,
        }
        claims.update(overrides)
        token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test-key"})
        post.return_value = json.dumps(
            {
                "id_token": token,
                "access_token": "test-access-token",
                "refresh_token": "test-refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
            }
        ).encode()

    return issue, post


def test_sign_in_sign_out_and_reuse_registration(tmp_path: Path, provider):
    issue, post = provider
    path = tmp_path / "state.json"
    flow = oauth.ChatGPTOAuth(path)
    pending = authorization(flow)
    assert pending["client_id"] == oauth.DYNAMIC_CLIENT_ID
    assert pending["agent_name_hint"] == "Adaptive Math"
    assert pending["code_challenge_method"] == "S256"
    assert pending["redirect_uri"] == CALLBACK
    issue(pending["nonce"])
    callback = {"state": [pending["state"]], "client_id": [CLIENT], "code": ["code"]}

    with pytest.raises(oauth.OAuthError, match="invalid or expired"):
        flow.complete("other-browser", callback)
    post.assert_not_called()
    flow.complete(BROWSER, callback)
    assert flow.signed_in(BROWSER)
    assert not flow.signed_in("other-browser")
    assert flow.access_token(BROWSER) == "test-access-token"
    with pytest.raises(oauth.SignInRequired):
        flow.access_token("other-browser")
    with pytest.raises(oauth.OAuthError, match="invalid or expired"):
        flow.complete(BROWSER, callback)

    url, grant = post.call_args.args
    assert url == oauth.TOKEN_URL
    assert grant["client_id"] == CLIENT
    assert grant["redirect_uri"] == CALLBACK
    assert grant["resource"] == oauth.RESOURCE
    hashed_verifier = hashlib.sha256(grant["code_verifier"].encode()).digest()
    assert pending["code_challenge"] == (
        base64.urlsafe_b64encode(hashed_verifier).decode().rstrip("=")
    )
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text()) == {
        "host_id": pending["ext_agent_host_id"].removeprefix("urn:uuid:"),
        "registration": {"client_id": CLIENT, "subject": "chatgpt-subject"},
    }

    flow.sign_out(BROWSER)
    assert not flow.signed_in(BROWSER)
    with pytest.raises(oauth.SignInRequired):
        flow.access_token(BROWSER)
    post.assert_called_with(
        oauth.REVOCATION_URL,
        {
            "token": "test-refresh-token",
            "token_type_hint": "refresh_token",
            "client_id": CLIENT,
        },
    )

    restarted = oauth.ChatGPTOAuth(path)
    new_callback = CALLBACK.replace(":8765", ":8766")
    returning = authorization(restarted, new_callback)
    assert returning["client_id"] == CLIENT
    assert returning["ext_agent_host_id"] == pending["ext_agent_host_id"]
    assert "agent_name_hint" not in returning
    issue(returning["nonce"])
    restarted.complete(BROWSER, {"state": [returning["state"]], "code": ["code"]})
    assert restarted.signed_in(BROWSER)
    assert post.call_args.args[1]["redirect_uri"] == new_callback


def test_refreshes_expiring_access_and_revokes_replacement(
    tmp_path, provider, monkeypatch
):
    issue, post = provider
    clock = Mock(return_value=10)
    monkeypatch.setattr(oauth, "monotonic", clock)
    flow = oauth.ChatGPTOAuth(tmp_path / "state.json")
    pending = authorization(flow)
    issue(pending["nonce"])
    flow.complete(
        BROWSER, {"state": [pending["state"]], "client_id": [CLIENT], "code": ["code"]}
    )
    clock.return_value += 3590
    post.return_value = b"""{
        "access_token": "rotated-access-token",
        "refresh_token": "rotated-refresh-token",
        "token_type": "Bearer", "expires_in": 3600
    }"""
    assert flow.access_token(BROWSER) == "rotated-access-token"
    post.assert_called_with(
        oauth.TOKEN_URL,
        {
            "grant_type": "refresh_token",
            "client_id": CLIENT,
            "refresh_token": "test-refresh-token",
            "resource": oauth.RESOURCE,
        },
    )
    assert flow.access_token(BROWSER) == "rotated-access-token"
    assert post.call_count == 2
    flow.sign_out(BROWSER)
    assert post.call_args.args[1]["token"] == "rotated-refresh-token"


@pytest.fixture
def saved_cli(monkeypatch, tmp_path, provider):
    issue, post = provider
    clock = Mock(return_value=1000)
    monkeypatch.setattr(oauth, "time", clock)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    app_dir = tmp_path / "adaptive-math"
    path = app_dir / "chatgpt-cli-session.json"
    flow = oauth.ChatGPTOAuth.for_cli()
    pending = authorization(flow)
    issue(pending["nonce"])
    flow.complete(
        BROWSER, {"state": [pending["state"]], "client_id": [CLIENT], "code": ["code"]}
    )
    return path, post, clock


def test_cli_reuses_session_on_restart_and_serializes_rotation(saved_cli):
    path, post, clock = saved_cli
    assert path.stat().st_mode & 0o777 == 0o600
    assert "id_token" not in json.loads(path.read_bytes())["tokens"]
    a = oauth.ChatGPTOAuth.for_cli()
    b = oauth.ChatGPTOAuth.for_cli()
    assert a.resume("first-cli")
    assert b.resume("second-cli")
    assert a.access_token("first-cli") == "test-access-token"
    assert b.access_token("second-cli") == "test-access-token"
    assert post.call_count == 1

    clock.return_value += 3590
    post.return_value = b"""{
        "access_token": "new-access-token", "refresh_token": "new-refresh-token",
        "token_type": "Bearer", "expires_in": 3600
    }"""
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(a.access_token, "first-cli")
        second = executor.submit(b.access_token, "second-cli")
        assert first.result() == second.result() == "new-access-token"
    assert post.call_count == 2
    assert post.call_args.args[1]["refresh_token"] == "test-refresh-token"
    assert path.stat().st_mode & 0o777 == 0o600
    assert (
        json.loads(path.read_bytes())["tokens"]["refresh_token"] == "new-refresh-token"
    )

    oauth.ChatGPTOAuth.for_cli().sign_out_saved_session()
    assert post.call_args.args[0] == oauth.REVOCATION_URL
    assert post.call_args.args[1]["token"] == "new-refresh-token"
    assert not path.exists()
    assert (path.parent / "chatgpt-oauth.json").is_file()
    with pytest.raises(oauth.SignInRequired, match="saved ChatGPT session ended"):
        a.access_token("first-cli")
    assert oauth.ChatGPTOAuth.for_cli().resume("third-cli") is False


def test_cli_keeps_cache_for_temporary_failure_and_clears_it_after_revocation(
    saved_cli,
):
    path, post, clock = saved_cli
    clock.return_value += 3600
    flow = oauth.ChatGPTOAuth.for_cli()
    post.side_effect = oauth.OAuthError("temporary failure")
    with pytest.raises(oauth.OAuthError, match="temporary failure"):
        flow.resume("new-cli")
    assert path.is_file()

    post.side_effect = oauth.SignInRequired("expired")
    assert not flow.resume("new-cli")
    assert not path.exists()
    assert authorization(flow)["client_id"] == CLIENT


def test_cli_rejects_credentials_readable_by_other_users(saved_cli):
    path, post, _ = saved_cli
    path.chmod(0o644)
    with pytest.raises(oauth.OAuthError, match="private to its owner"):
        oauth.ChatGPTOAuth.for_cli().resume(BROWSER)
    assert post.call_count == 1


@pytest.mark.parametrize(
    "status, response, exception",
    [
        (400, {"error": "invalid_grant"}, oauth.SignInRequired),
        (401, {"error": {"code": "refresh_token_reused"}}, oauth.SignInRequired),
        (503, {"error": "invalid_grant"}, oauth.OAuthError),
        (400, {"error": "refresh_too_early"}, oauth.OAuthError),
    ],
)
def test_refresh_http_errors_only_clear_confirmed_invalid_tokens(
    monkeypatch, status, response, exception
):
    opener = Mock()
    opener.open.side_effect = HTTPError(
        oauth.TOKEN_URL, status, "fixture", {}, BytesIO(json.dumps(response).encode())
    )
    monkeypatch.setattr(oauth, "build_opener", lambda _: opener)
    with pytest.raises(exception) as exc:
        oauth._post_form(oauth.TOKEN_URL, {"grant_type": "refresh_token"})
    assert type(exc.value) is exception


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"error": ["access_denied"]}, "canceled or denied"),
        ({"code": ["code"]}, "invalid client ID"),
        (
            {"code": ["code"], "client_id": [oauth.DYNAMIC_CLIENT_ID]},
            "invalid client ID",
        ),
        (
            {"code": ["first", "second"], "client_id": [CLIENT]},
            "invalid sign-in response",
        ),
    ],
)
def test_rejects_bad_callbacks(tmp_path, provider, extra, message):
    _, post = provider
    flow = oauth.ChatGPTOAuth(tmp_path / "state.json")
    pending = authorization(flow)
    with pytest.raises(oauth.OAuthError, match=message):
        flow.complete(BROWSER, {"state": [pending["state"]], **extra})
    assert not flow.signed_in(BROWSER)
    post.assert_not_called()


@pytest.mark.parametrize(
    "claim, value",
    [("aud", "oaiapp_other"), ("iss", "invalid"), ("exp", 0), ("nonce", "wrong")],
)
def test_rejects_invalid_identity(tmp_path, provider, claim, value):
    issue, _ = provider
    path = tmp_path / "state.json"
    flow = oauth.ChatGPTOAuth(path)
    pending = authorization(flow)
    if claim == "nonce":
        issue(value)
    else:
        issue(pending["nonce"], **{claim: value})
    with pytest.raises(oauth.OAuthError, match="Could not verify"):
        flow.complete(
            BROWSER,
            {"state": [pending["state"]], "client_id": [CLIENT], "code": ["code"]},
        )
    assert not flow.signed_in(BROWSER)
    assert json.loads(path.read_text())["registration"] is None


def test_attempt_expires_and_can_be_retried(tmp_path, monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(oauth, "monotonic", clock)
    flow = oauth.ChatGPTOAuth(tmp_path / "state.json")
    pending = authorization(flow)
    clock.return_value = 600
    with pytest.raises(oauth.OAuthError, match="invalid or expired"):
        flow.complete(
            BROWSER, {"state": [pending["state"]], "error": ["access_denied"]}
        )
    assert authorization(flow)["state"] != pending["state"]
