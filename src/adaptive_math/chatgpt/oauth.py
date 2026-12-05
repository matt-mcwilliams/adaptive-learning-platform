"""Sign in with ChatGPT using OpenAI's local open-source registration flow."""

import base64
import hashlib
import json
import os
import re
import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fcntl import LOCK_EX, flock
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

import jwt
from pydantic import (
    UUID4,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
REVOCATION_URL = f"{ISSUER}/api/accounts/oauth/revoke"
CALLBACK_PATH = "/auth/callback"
RESOURCE = "https://api.openai.com/v1"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
UNUSABLE_REFRESH_TOKENS = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}


class OAuthError(ValueError):
    """A sign-in or sign-out failure safe to display to the user."""


class SignInRequired(OAuthError):
    """The current browser needs to sign in before using ChatGPT."""


class _Tokens(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, strict=True)

    access_token: str = Field(repr=False)
    token_type: str
    expires_in: PositiveInt
    refresh_token: str | None = Field(default=None, repr=False)
    id_token: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_bearer_token(self) -> "_Tokens":
        if (
            not self.access_token.strip()
            or self.token_type.lower() != "bearer"
            or not self.access_token.isascii()
            or any(character.isspace() for character in self.access_token)
        ):
            raise ValueError("Invalid bearer token")
        return self


class _Registration(BaseModel):
    client_id: str
    subject: str


class _LocalState(BaseModel):
    host_id: UUID4
    registration: _Registration | None = None


class _Credentials(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True, strict=True)

    session_id: UUID4
    client_id: str
    tokens: _Tokens
    expires_at: FiniteFloat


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
    credentials: _Credentials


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
    except HTTPError as error:
        with error:
            if fields.get("grant_type") == "refresh_token" and error.code in (400, 401):
                try:
                    detail = json.loads(error.read(16_384)).get("error")
                    code = detail.get("code") if isinstance(detail, dict) else detail
                except (OSError, ValueError, AttributeError):
                    code = None
                if isinstance(code, str) and code in UNUSABLE_REFRESH_TOKENS:
                    raise SignInRequired(
                        "Your ChatGPT session expired. Sign in again."
                    ) from None
        raise OAuthError("OpenAI could not complete the request. Try again.") from None
    except OSError:
        raise OAuthError("OpenAI could not complete the request. Try again.") from None


def _write_private_file(path: Path, content: str) -> None:
    temporary_path = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as file:
            temporary_path = Path(file.name)
            file.write(content.encode())
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class ChatGPTOAuth:
    """Manage one local browser session and reuse its OpenAI client registration."""

    def __init__(self, state_file: Path, *, session_file: Path | None = None) -> None:
        self._state_file = state_file
        self._session_file = session_file
        self._jwks = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json", timeout=5)
        self._lock = Lock()
        self._pending: _Attempt | None = None
        self._session: _Session | None = None

    @classmethod
    def for_cli(cls) -> "ChatGPTOAuth":
        state_home = Path(
            os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
        )
        directory = state_home / "adaptive-math"
        return cls(
            directory / "chatgpt-oauth.json",
            session_file=directory / "chatgpt-cli-session.json",
        )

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
        try:
            _write_private_file(self._state_file, state.model_dump_json())
        except OSError:
            raise OAuthError("Could not save the local ChatGPT registration.") from None

    @contextmanager
    def _lock_saved_session(self, path: Path) -> Iterator[None]:
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock_fd = os.open(
                path.with_suffix(".lock"),
                os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(lock_fd, "wb") as lock:
                flock(lock, LOCK_EX)
                yield
        except OSError:
            raise OAuthError(
                "Could not access the saved ChatGPT CLI session."
            ) from None

    def _read_saved_session(self, path: Path) -> _Credentials | None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as file:
            stat = os.fstat(file.fileno())
            if (
                not S_ISREG(stat.st_mode)
                or stat.st_uid != os.getuid()
                or stat.st_mode & 0o077
            ):
                raise OAuthError(
                    "The saved ChatGPT session file must be private to its owner."
                )
            try:
                credentials = _Credentials.model_validate_json(file.read(1024 * 1024))
                if not credentials.tokens.refresh_token:
                    raise ValueError
            except ValueError:
                raise OAuthError("The saved ChatGPT session is invalid.") from None
            return credentials

    def resume(self, browser_id: str) -> bool:
        """Attach the saved CLI credentials to this process, refreshing if needed."""
        path = self._session_file
        if path is None:
            return False
        with self._lock, self._lock_saved_session(path):
            credentials = self._read_saved_session(path)
            if credentials is None:
                return False
            try:
                credentials = self._refresh_saved_session(path, credentials)
            except SignInRequired:
                return False
            self._session = _Session(browser_id, credentials)
            return True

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

            if self._session_file is None:
                local = self._load_state()
            else:
                with self._lock_saved_session(self._session_file):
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
                tokens = _Tokens.model_validate_json(data)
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

            session_path = self._session_file if tokens.refresh_token else None
            clock = time if session_path is not None else monotonic
            credentials = _Credentials(
                session_id=uuid4(),
                client_id=client_id,
                tokens=tokens,
                expires_at=clock() + tokens.expires_in,
            )
            if session_path is not None:
                with self._lock_saved_session(session_path):
                    current = self._load_state()
                    if current.host_id != attempt.local.host_id or (
                        current.registration is not None
                        and current.registration != attempt.local.registration
                    ):
                        raise OAuthError(
                            "The local ChatGPT registration changed. Sign in again."
                        )
                    if current.registration is None:
                        self._save_state(attempt.local)
                    self._write_saved_session(session_path, credentials)
            elif previous is None:
                self._save_state(attempt.local)
            self._session = _Session(browser_id, credentials)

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

    def _renew(
        self, credentials: _Credentials, clock: Callable[[], float]
    ) -> _Credentials:
        refresh_token = credentials.tokens.refresh_token
        if credentials.expires_at > clock() + (30 if refresh_token else 0):
            return credentials
        if not refresh_token:
            raise SignInRequired("Your ChatGPT session expired. Sign in again.")
        data = _post_form(
            TOKEN_URL,
            {
                "grant_type": "refresh_token",
                "client_id": credentials.client_id,
                "refresh_token": refresh_token,
                "resource": RESOURCE,
            },
        )
        try:
            tokens = _Tokens.model_validate_json(data)
            if not tokens.refresh_token:
                raise ValueError("Missing replacement refresh token")
        except ValueError:
            raise OAuthError("Could not renew your ChatGPT session.") from None
        return credentials.model_copy(
            update={"tokens": tokens, "expires_at": clock() + tokens.expires_in}
        )

    def _write_saved_session(self, path: Path, credentials: _Credentials) -> None:
        _write_private_file(
            path, credentials.model_dump_json(exclude={"tokens": {"id_token"}})
        )

    def _refresh_saved_session(self, path: Path, saved: _Credentials) -> _Credentials:
        # Hold the lock through rotation so other processes read the new token.
        try:
            credentials = self._renew(saved, time)
        except SignInRequired:
            path.unlink(missing_ok=True)
            raise
        if credentials is not saved:
            self._write_saved_session(path, credentials)
        return credentials

    def access_token(self, browser_id: str) -> str:
        """Return a server-side bearer token, renewing an expired session once."""
        with self._lock:
            session = self._session
            if session is None or session.browser_id != browser_id:
                raise SignInRequired("Sign in with ChatGPT to classify the question.")
            credentials = session.credentials
            path = self._session_file
            try:
                if path is None or not credentials.tokens.refresh_token:
                    credentials = self._renew(credentials, monotonic)
                else:
                    with self._lock_saved_session(path):
                        saved = self._read_saved_session(path)
                        if saved is None or saved.session_id != credentials.session_id:
                            raise SignInRequired(
                                "Your saved ChatGPT session ended. Sign in again."
                            )
                        credentials = self._refresh_saved_session(path, saved)
            except SignInRequired:
                self._session = None
                raise
            self._session = replace(session, credentials=credentials)
            return credentials.tokens.access_token

    def _revoke(self, credentials: _Credentials) -> None:
        if credentials.tokens.refresh_token:
            try:
                _post_form(
                    REVOCATION_URL,
                    {
                        "token": credentials.tokens.refresh_token,
                        "token_type_hint": "refresh_token",
                        "client_id": credentials.client_id,
                    },
                )
            except OAuthError:
                raise OAuthError(
                    "Signed out locally. Disconnect the app in ChatGPT settings."
                ) from None

    def sign_out_saved_session(self) -> None:
        """Clear and revoke the saved CLI session, including after a restart."""
        path = self._session_file
        if path is not None:
            with self._lock, self._lock_saved_session(path):
                saved = self._read_saved_session(path)
                self._session = None
                if saved is not None:
                    path.unlink()
                    self._revoke(saved)

    def sign_out(self, browser_id: str) -> None:
        with self._lock:
            if self._session is None or self._session.browser_id != browser_id:
                return
            session = self._session
            self._session = None
            credentials = session.credentials
            path = self._session_file
            if path is None or not credentials.tokens.refresh_token:
                self._revoke(credentials)
            else:
                with self._lock_saved_session(path):
                    saved = self._read_saved_session(path)
                    if saved is not None and saved.session_id == credentials.session_id:
                        path.unlink()
                        self._revoke(saved)
