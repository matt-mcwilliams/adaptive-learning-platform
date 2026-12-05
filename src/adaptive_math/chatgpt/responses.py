"""Request a structured classification using the user's ChatGPT plan."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .oauth import RESOURCE, SignInRequired


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    id: str
    usage: dict[str, object] | None = None


class InferenceError(ValueError):
    """An inference failure safe to display to the user."""


class ResponsesClient:
    def __init__(
        self, model: str = "gpt-6.2-sol", reasoning_effort: str = "medium"
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort

    def request_body(
        self,
        messages: list[dict[str, object]],
        *,
        schema: dict[str, Any],
        schema_name: str,
    ) -> bytes:
        """Serialize the exact JSON body sent to the Responses endpoint."""
        payload = {
            "model": self.model,
            "reasoning": {"effort": self.reasoning_effort},
            "input": messages,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                }
            },
            "store": False,
            "stream": True,
            "max_output_tokens": 16_384,
        }
        return json.dumps(payload).encode()

    def complete(
        self,
        messages: list[dict[str, object]],
        *,
        access_token: str,
        schema: dict[str, Any],
        schema_name: str,
    ) -> ModelResponse:
        request = Request(
            f"{RESOURCE}/responses",
            data=self.request_body(messages, schema=schema, schema_name=schema_name),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        request.add_unredirected_header("Authorization", f"Bearer {access_token}")
        try:
            with urlopen(request, timeout=120) as stream:
                return self._completed_proposal(stream)
        except HTTPError as error:
            with error:
                try:
                    detail = json.loads(error.read(16_384)).get("error", {})
                    code = detail.get("code")
                except (OSError, ValueError, AttributeError):
                    code = None
            raise _inference_error(code, error.code) from None
        except OSError:
            raise InferenceError(
                "Could not reach OpenAI. Try uploading again."
            ) from None
        except (TypeError, ValueError, KeyError, AttributeError) as error:
            if isinstance(error, (InferenceError, SignInRequired)):
                raise
            raise InferenceError(
                "OpenAI returned an invalid classification response."
            ) from None

    def _completed_proposal(self, stream: Iterable[bytes]) -> ModelResponse:
        for event in _stream_events(stream):
            kind = event["type"]
            if kind == "response.completed":
                response = event["response"]
                parts = [
                    part
                    for item in response["output"]
                    if item["type"] == "message"
                    for part in item["content"]
                ]
                if any(part["type"] == "refusal" for part in parts):
                    raise InferenceError(
                        "The model declined to classify this question."
                    )
                answers = [
                    part["text"] for part in parts if part["type"] == "output_text"
                ]
                if len(answers) != 1 or not isinstance(answers[0], str):
                    raise InferenceError("OpenAI returned no complete classification.")
                usage = response.get("usage")
                return ModelResponse(
                    answers[0],
                    response["model"],
                    response["id"],
                    usage if isinstance(usage, dict) else None,
                )
            if kind == "response.incomplete":
                raise InferenceError("OpenAI did not finish the classification.")
            if kind == "response.failed":
                raise _inference_error(
                    (event["response"].get("error") or {}).get("code")
                )
            if kind == "error":
                raise _inference_error(event.get("code"))
        raise InferenceError(
            "The OpenAI connection ended before classification finished."
        )


def _stream_events(lines: Iterable[bytes]) -> Iterator[dict[str, Any]]:
    data: list[bytes] = []
    for line in lines:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip(b" "))
        elif not line and data:
            yield json.loads(b"\n".join(data))
            data.clear()


def _inference_error(code: object, status: int | None = None) -> ValueError:
    if status == 401 or code == "subscription_sharing_invalid_user":
        return SignInRequired(
            "Your ChatGPT access was rejected. Sign out and sign in again."
        )
    if status == 429 or code in (
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_usage_unavailable",
    ):
        return InferenceError(
            "ChatGPT plan usage is limited or unavailable. Try again later."
        )
    if status == 404 or code in (
        "model_not_found",
        "subscription_sharing_unsupported_capability",
    ):
        return InferenceError(
            "The configured model or request settings are unavailable for this account."
        )
    if status == 403 or code == "subscription_sharing_user_not_eligible":
        return InferenceError(
            "This ChatGPT account could not authorize classification."
        )
    return InferenceError(
        "OpenAI could not classify the question. Try uploading again."
    )
