import json
import re
import runpy
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from adaptive_math.chatgpt import responses
from adaptive_math.chatgpt.oauth import ChatGPTOAuth
from adaptive_math.classification import QuestionClassifier
from adaptive_math.taxonomy import Taxonomy

BASE_URL = "http://127.0.0.1:8765"
PROTOTYPE = Path(__file__).resolve().parents[1] / "experiments/temporary_frontend.py"


@pytest.fixture
def frontend(tmp_path):
    pytest.importorskip("flask")
    create_app = runpy.run_path(str(PROTOTYPE))["create_app"]
    taxonomy = tmp_path / "taxonomy.jsonl"
    taxonomy.touch()
    classifier = QuestionClassifier(taxonomy, tmp_path / "history")
    app = create_app(ChatGPTOAuth(tmp_path / "oauth.json"), classifier)
    app.testing = True
    client = app.test_client()
    page = client.get("/", base_url=BASE_URL)
    csrf = re.search(r'name="csrf" value="([\w-]+)"', page.get_data(as_text=True))
    assert csrf is not None
    return client, csrf.group(1)


def test_upload_text_and_images(frontend, monkeypatch, tmp_path):
    client, csrf = frontend
    skill = {
        "id": "linear-equations",
        "skill_name": "Solve one-variable linear equations <practice>",
        "skill_specification": "Solve for a variable using equivalent equations.",
        "prerequisite_ids": [],
    }
    proposal = {
        "solutions": [
            {
                "name": "Balance the equation",
                "steps": [
                    {
                        "description": "Divide both sides by two.",
                        "skill_id": skill["id"],
                        "test_taking_strategy": False,
                    }
                ],
            }
        ],
        "directly_tested": [
            {"skill_id": skill["id"], "reason": "The item asks for x."}
        ],
        "additions": [skill],
        "updates": [],
        "manual_review": [],
        "abstention_reason": None,
    }
    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp-example",
            "model": "gpt-6.2-sol",
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": json.dumps(proposal)}],
                },
            ],
        },
    }
    provider = Mock(return_value=BytesIO(f"data: {json.dumps(completed)}\n\n".encode()))
    monkeypatch.setattr(responses, "urlopen", provider)
    monkeypatch.setattr(
        ChatGPTOAuth, "access_token", lambda self, browser_id: "oauth-token"
    )
    result = client.post(
        "/upload",
        base_url=BASE_URL,
        data={
            "csrf": csrf,
            "text": "Solve for x.",
            "text_file": (BytesIO(b"2x = 16"), "item.txt"),
            "images": [
                (BytesIO(b"GIF89a"), "a.gif"),
                (BytesIO(b"\xff\xd8\xff"), "b.jpg"),
            ],
        },
    )
    assert result.status_code == 200
    body = result.get_data(as_text=True)
    assert "Skills directly tested" in body
    assert "Solve one-variable linear equations &lt;practice&gt;" in body
    assert "Example solutions" in body
    assert "Taxonomy changes" in body

    request = provider.call_args.args[0]
    assert request.full_url == "https://api.openai.com/v1/responses"
    assert request.get_header("Authorization") == "Bearer oauth-token"
    payload = json.loads(request.data)
    assert payload["model"] == "gpt-6.2-sol"
    assert payload["reasoning"] == {"effort": "medium"}
    assert not payload["store"] and payload["stream"]
    assert payload["text"]["format"]["strict"]
    content = payload["input"][1]["content"]
    assert content[0]["text"].endswith("[]")
    assert content[1]["text"].endswith("Solve for x.\n2x = 16")
    assert [image["image_url"] for image in content[2:]] == [
        "data:image/gif;base64,R0lGODlh",
        "data:image/jpeg;base64,/9j/",
    ]

    assert (
        Taxonomy(tmp_path / "taxonomy.jsonl").get_skill(skill["id"]).skill_name
        == skill["skill_name"]
    )
    (archive,) = (tmp_path / "history" / "classifications").glob("*.json")
    record = json.loads(archive.read_text())
    assert record["proposal"] == proposal
    assert record["question"]["text"] == "Solve for x.\n2x = 16"
    assert record["question"]["images"][1] == content[3]["image_url"]
    assert record["response_id"] == "resp-example"
    versions = tmp_path / "history" / "versions"
    assert (versions / f"{record['taxonomy_before']}.jsonl").read_bytes() == b""
    assert (versions / f"{record['taxonomy_after']}.jsonl").read_bytes() == (
        tmp_path / "taxonomy.jsonl"
    ).read_bytes()

    taxonomy_page = client.get("/taxonomy", base_url=BASE_URL)
    assert (
        "Solve one-variable linear equations &lt;practice&gt;"
        in taxonomy_page.get_data(as_text=True)
    )


def test_upload_requires_chatgpt_sign_in(frontend, monkeypatch, tmp_path):
    client, csrf = frontend
    provider = Mock()
    monkeypatch.setattr(responses, "urlopen", provider)
    result = client.post(
        "/upload", base_url=BASE_URL, data={"csrf": csrf, "text": "2x = 16"}
    )
    assert result.status_code == 401
    assert "Sign in with ChatGPT" in result.get_data(as_text=True)
    provider.assert_not_called()
    assert (tmp_path / "taxonomy.jsonl").read_bytes() == b""


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.output_text.delta", "delta": "{}"},
        {"type": "response.incomplete"},
        {
            "type": "response.failed",
            "response": {
                "error": {"code": "subscription_sharing_usage_limit_exceeded"}
            },
        },
    ],
)
def test_incomplete_inference_cannot_change_taxonomy(
    frontend, monkeypatch, tmp_path, event
):
    client, csrf = frontend
    stream = BytesIO(f"data: {json.dumps(event)}\n\n".encode())
    monkeypatch.setattr(
        ChatGPTOAuth, "access_token", lambda self, browser_id: "oauth-token"
    )
    monkeypatch.setattr(responses, "urlopen", Mock(return_value=stream))

    result = client.post(
        "/upload", base_url=BASE_URL, data={"csrf": csrf, "text": "2x = 16"}
    )
    assert result.status_code == 502
    assert (tmp_path / "taxonomy.jsonl").read_bytes() == b""
    assert not (tmp_path / "history" / "classifications").exists()


@pytest.mark.parametrize(
    "kind", ["empty", "invalid image", "invalid UTF-8", "too large"]
)
def test_rejects_bad_uploads(frontend, kind):
    client, csrf = frontend
    data = {"csrf": csrf}
    if kind == "invalid image":
        data["images"] = (BytesIO(b"text"), "item.png")
    if kind == "invalid UTF-8":
        data["text_file"] = (BytesIO(b"\xff"), "item.txt")
    if kind == "too large":
        data["images"] = (BytesIO(b"\x00" * (20 * 1024 * 1024)), "large.png")
    result = client.post("/upload", base_url=BASE_URL, data=data)
    assert result.status_code == (413 if kind == "too large" else 400)


def test_authorization_redirect_and_denied_callback(frontend):
    client, csrf = frontend
    assert client.post("/auth/start", base_url=BASE_URL).status_code == 403
    result = client.post("/auth/start", base_url=BASE_URL, data={"csrf": csrf})
    assert result.status_code == 303
    url = urlsplit(result.location)
    assert url.netloc == "auth.openai.com"
    query = parse_qs(url.query)
    assert query["redirect_uri"] == [f"{BASE_URL}/auth/callback"]

    result = client.get(
        "/auth/callback",
        base_url=BASE_URL,
        query_string={"state": query["state"][0], "error": "access_denied"},
        follow_redirects=True,
    )
    assert "ChatGPT sign-in was canceled or denied." in result.get_data(as_text=True)
    assert client.get("/auth/status", base_url=BASE_URL).json == {"signed_in": False}
