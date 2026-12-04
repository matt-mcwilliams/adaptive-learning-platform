import re
import runpy
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from adaptive_math.chatgpt_oauth import ChatGPTOAuth

BASE_URL = "http://127.0.0.1:8765"
PROTOTYPE = Path(__file__).resolve().parents[1] / "experiments/temporary_frontend.py"


@pytest.fixture
def frontend(tmp_path):
    pytest.importorskip("flask")
    create_app = runpy.run_path(str(PROTOTYPE))["create_app"]
    app = create_app(ChatGPTOAuth(tmp_path / "oauth.json"))
    app.testing = True
    client = app.test_client()
    page = client.get("/", base_url=BASE_URL)
    csrf = re.search(r'name="csrf" value="([\w-]+)"', page.get_data(as_text=True))
    assert csrf is not None
    return client, csrf.group(1)


def test_upload_text_and_images(frontend):
    client, csrf = frontend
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
    assert result.get_data(as_text=True) == "Received 20 text characters and 2 images."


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
