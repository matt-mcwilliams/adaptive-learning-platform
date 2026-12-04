"""Sign in with ChatGPT using OpenAI's local open-source registration flow."""

import base64
import hashlib
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

import jwt
from pydantic import UUID4, BaseModel, PositiveInt, ValidationError

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
REVOCATION_URL = f"{ISSUER}/api/accounts/oauth/revoke"
CALLBACK_PATH = "/auth/callback"
RESOURCE = "https://api.openai.com/v1"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"


class OAuthError(ValueError):
    """A sign-in or sign-out failure safe to display to the user."""


class SignInRequired(OAuthError):
    """The current browser needs to sign in before using ChatGPT."""


class _Tokens(BaseModel):
    access_token: str
    token_type: str
    expires_in: PositiveInt
    refresh_token: str | None = None
    id_token: str | None = None

    @classmethod
    def from_response(cls, data: bytes) -> "_Tokens":
        tokens = cls.model_validate_json(data, strict=True)
        if (
            not tokens.access_token.strip()
            or tokens.token_type.lower() != "bearer"
            or not tokens.access_token.isascii()
            or any(character.isspace() for character in tokens.access_token)
        ):
            raise ValueError("Invalid bearer token")
        return tokens


class _Registration(BaseModel):
    client_id: str
    subject: str


class _LocalState(BaseModel):
    host_id: UUID4
    registration: _Registration | None = None


@dataclass(frozen=True, repr=False)
class _Attempt:
    browser_id: str
    state: str
    verifier: str
    nonce: str
    redirect_uri: str
    expires_at: float
    local: _LocalState


@dataclass(frozen=True, repr=False)
class _Session:
    browser_id: str
    client_id: str
    tokens: _Tokens
    expires_at: float


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post_form(url: str, fields: dict[str, str]) -> bytes:
    request = Request(
        url, data=urlencode(fields).encode(), headers={"Accept": "application/json"}
    )
    try:
        with build_opener(_NoRedirect()).open(request, timeout=10) as response:
            return response.read(1024 * 1024)
    except OSError:
        raise OAuthError("OpenAI could not complete the request. Try again.") from None


class ChatGPTOAuth:
    """Manage one local browser session and reuse its OpenAI client registration."""

    def __init__(self, state_file: Path) -> None:
        self._state_file = state_file
        self._jwks = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json", timeout=5)
        self._lock = Lock()
        self._pending: _Attempt | None = None
        self._session: _Session | None = None

    def _load_state(self) -> _LocalState:
        try:
            return _LocalState.model_validate_json(self._state_file.read_bytes())
        except FileNotFoundError:
            state = _LocalState(host_id=uuid4())
            self._save_state(state)
            return state
        except (OSError, ValidationError):
            raise OAuthError("Could not read the local ChatGPT registration.") from None

    def _save_state(self, state: _LocalState) -> None:
        temporary_path = None
        try:
            self._state_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self._state_file.parent, delete=False) as file:
                temporary_path = Path(file.name)
                file.write(state.model_dump_json().encode())
            temporary_path.replace(self._state_file)
        except OSError:
            raise OAuthError("Could not save the local ChatGPT registration.") from None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def start(self, browser_id: str, redirect_uri: str) -> str:
        callback = urlsplit(redirect_uri)
        if (
            callback.scheme != "http"
            or re.fullmatch(r"127\.0\.0\.1:\d+", callback.netloc) is None
            or callback.path != CALLBACK_PATH
            or callback.query
            or callback.fragment
        ):
            raise OAuthError("Sign-in requires the local 127.0.0.1 callback.")

        with self._lock:
            pending = self._pending
            if self._session or (
                pending
                and pending.expires_at > monotonic()
                and pending.browser_id != browser_id
            ):
                raise OAuthError("There is already a sign-in in progress or active.")

            local = self._load_state()
            attempt = _Attempt(
                browser_id=browser_id,
                state=secrets.token_urlsafe(32),
                verifier=secrets.token_urlsafe(64),
                nonce=secrets.token_urlsafe(32),
                redirect_uri=redirect_uri,
                expires_at=monotonic() + 600,
                local=local,
            )
            self._pending = attempt

        challenge = hashlib.sha256(attempt.verifier.encode()).digest()
        fields = {
            "client_id": (
                local.registration.client_id
                if local.registration
                else DYNAMIC_CLIENT_ID
            ),
            "ext_agent_host_id": local.host_id.urn,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "scope": SCOPES,
            "resource": RESOURCE,
            "state": attempt.state,
            "nonce": attempt.nonce,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(challenge).decode().rstrip("="),
        }
        if local.registration is None:
            fields["agent_name_hint"] = "Adaptive Math"
        return f"{AUTHORIZE_URL}?{urlencode(fields)}"

    def complete(self, browser_id: str, query: dict[str, list[str]]) -> None:
        def parameter(name: str) -> str | None:
            values = query.get(name)
            if values is None:
                return None
            if len(values) != 1 or not values[0]:
                raise OAuthError("OpenAI returned an invalid sign-in response.")
            return values[0]

        with self._lock:
            attempt = self._pending
            state = parameter("state")
            if (
                attempt is None
                or attempt.browser_id != browser_id
                or attempt.expires_at <= monotonic()
                or state is None
                or not secrets.compare_digest(attempt.state.encode(), state.encode())
            ):
                raise OAuthError("This sign-in attempt is invalid or expired.")
            self._pending = None
            if parameter("error"):
                raise OAuthError("ChatGPT sign-in was canceled or denied.")

            previous = attempt.local.registration
            client_id = parameter("client_id") or (
                previous.client_id if previous else ""
            )
            code = parameter("code")
            if (
                not code
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,256}", client_id)
                or client_id == DYNAMIC_CLIENT_ID
                or (previous is not None and client_id != previous.client_id)
            ):
                raise OAuthError("OpenAI returned an invalid client ID or code.")

            data = _post_form(
                TOKEN_URL,
                {
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "code": code,
                    "code_verifier": attempt.verifier,
                    "redirect_uri": attempt.redirect_uri,
                    "resource": RESOURCE,
                },
            )
            try:
                tokens = _Tokens.from_response(data)
                if tokens.id_token is None:
                    raise ValueError
                subject = self._verify_identity(tokens.id_token, client_id, attempt)
            except (TypeError, ValueError, jwt.PyJWTError):
                raise OAuthError("Could not verify the ChatGPT identity.") from None

            if previous is not None and subject != previous.subject:
                raise OAuthError(
                    "Choose the ChatGPT account registered on this device."
                )
            if previous is None:
                attempt.local.registration = _Registration(
                    client_id=client_id, subject=subject
                )
                self._save_state(attempt.local)

            self._session = _Session(
                browser_id, client_id, tokens, monotonic() + tokens.expires_in
            )

    def _verify_identity(self, token: str, client_id: str, attempt: _Attempt) -> str:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
            raise ValueError
        key = self._jwks.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            key.key,
            algorithms=["RS256"],
            issuer=ISSUER,
            audience=client_id,
            options={"require": ["iss", "aud", "sub", "exp", "iat", "nonce"]},
            leeway=5,
        )
        nonce, subject = claims["nonce"], claims["sub"]
        if (
            not isinstance(nonce, str)
            or not secrets.compare_digest(nonce.encode(), attempt.nonce.encode())
            or not isinstance(subject, str)
            or not subject.strip()
        ):
            raise ValueError
        return subject

    def signed_in(self, browser_id: str) -> bool:
        with self._lock:
            return self._session is not None and self._session.browser_id == browser_id

    def access_token(self, browser_id: str) -> str:
        """Return a server-side bearer token, renewing an expired session once."""
        with self._lock:
            session = self._session
            if session is None or session.browser_id != browser_id:
                raise SignInRequired("Sign in with ChatGPT to classify the question.")
            now = monotonic()
            refresh_token = session.tokens.refresh_token
            if session.expires_at > now + (30 if refresh_token else 0):
                return session.tokens.access_token
            if not refresh_token:
                self._session = None
                raise SignInRequired("Your ChatGPT session expired. Sign in again.")

            data = _post_form(
                TOKEN_URL,
                {
                    "grant_type": "refresh_token",
                    "client_id": session.client_id,
                    "refresh_token": refresh_token,
                    "resource": RESOURCE,
                },
            )
            try:
                tokens = _Tokens.from_response(data)
                if not tokens.refresh_token:
                    raise ValueError("Missing replacement refresh token")
            except ValueError:
                raise OAuthError("Could not renew your ChatGPT session.") from None
            self._session = _Session(
                browser_id, session.client_id, tokens, monotonic() + tokens.expires_in
            )
            return tokens.access_token

    def sign_out(self, browser_id: str) -> None:
        with self._lock:
            if self._session is None or self._session.browser_id != browser_id:
                return
            session = self._session
            self._session = None
            if session.tokens.refresh_token:
                try:
                    _post_form(
                        REVOCATION_URL,
                        {
                            "token": session.tokens.refresh_token,
                            "token_type_hint": "refresh_token",
                            "client_id": session.client_id,
                        },
                    )
                except OAuthError:
                    raise OAuthError(
                        "Signed out locally. Disconnect the app in ChatGPT settings."
                    ) from None
