"""Build an experiment taxonomy from the local assessment dataset."""

import argparse
import json
import os
from base64 import b64encode
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from secrets import token_urlsafe
from tempfile import mkdtemp
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from adaptive_math.chatgpt.oauth import CALLBACK_PATH, ChatGPTOAuth, OAuthError
from adaptive_math.chatgpt.responses import ResponsesClient
from adaptive_math.classification import (
    InvalidProposal,
    QuestionClassifier,
    QuestionData,
)
from adaptive_math.classification.openai import INSTRUCTIONS, propose_classification
from adaptive_math.classification.service import ModelProposal, Propose
from adaptive_math.taxonomy import DEFAULT_TAXONOMY_PATH, Skill, Taxonomy
from adaptive_math.taxonomy.skill import NonBlankString
from adaptive_math.taxonomy.store import serialize_taxonomy, write_atomic

EXPERIMENT = Path(__file__).resolve().parent
DATASET_PATH = EXPERIMENT / "data/private/26MC1-questions-01-20.jsonl"
OUTPUTS_PATH = EXPERIMENT / "outputs"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class DatasetQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    test_key: NonBlankString = Field(alias="testKey")
    question_number: PositiveInt = Field(alias="questionNumber")
    latex: NonBlankString
    image_urls: list[NonBlankString] = Field(default_factory=list, alias="imageUrls")

    def question_data(self, directory: Path) -> QuestionData:
        images = []
        for url in self.image_urls:
            path = directory / url
            if Path(url).is_absolute() or urlsplit(url).scheme:
                raise ValueError(
                    "Image links must be local paths relative to the dataset."
                )
            raw = path.read_bytes()
            if not raw.startswith(PNG_SIGNATURE):
                raise ValueError(f"Expected a PNG image at {path}")
            images.append(f"data:image/png;base64,{b64encode(raw).decode('ascii')}")
        return QuestionData(text=self.latex, images=images)


def load_questions(
    path: Path,
) -> tuple[list[tuple[DatasetQuestion, QuestionData]], str]:
    encoded = path.read_bytes()
    questions = []
    seen = set()
    for number, line in enumerate(encoded.decode("utf-8").splitlines(), start=1):
        try:
            item = DatasetQuestion.model_validate_json(line)
        except ValidationError:
            raise ValueError(f"{path}:{number}: Invalid question record") from None
        key = (item.test_key, item.question_number)
        if key in seen:
            raise ValueError(f"{path}:{number}: Duplicate question {key}")
        seen.add(key)
        questions.append((item, item.question_data(path.parent)))
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return questions, sha256(encoded).hexdigest()


def run_experiment(
    questions: list[tuple[DatasetQuestion, QuestionData]],
    *,
    dataset_path: Path,
    dataset_hash: str,
    seed_path: Path,
    outputs_path: Path,
    propose: Propose,
) -> Path:
    seed = serialize_taxonomy(Taxonomy(seed_path).get_taxonomy())
    outputs_path.mkdir(mode=0o700, parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"{dataset_path.stem}-", dir=outputs_path))
    classifier = QuestionClassifier(run_dir / "taxonomy.jsonl", run_dir)
    write_atomic(classifier.taxonomy_path, seed)
    manifest = {
        "dataset": dataset_path.name,
        "dataset_sha256": dataset_hash,
        "seed_taxonomy_sha256": sha256(seed).hexdigest(),
        "classifier_instructions_sha256": sha256(INSTRUCTIONS.encode()).hexdigest(),
        "question_count": len(questions),
    }
    write_atomic(run_dir / "run.json", (json.dumps(manifest, indent=2) + "\n").encode())
    print(f"Run records will be saved in {run_dir}", flush=True)

    with (run_dir / "questions.jsonl").open("w", encoding="utf-8") as index:
        for position, (item, question) in enumerate(questions, start=1):
            label = f"{item.test_key} question {item.question_number}"
            print(f"[{position}/{len(questions)}] Classifying {label}", flush=True)
            started = monotonic()
            validation_failures = 0
            try:
                try:
                    record = classifier.classify(question, propose)
                except InvalidProposal:
                    validation_failures = 1
                    print("Retrying after an invalid proposal.", flush=True)
                    record = classifier.classify(question, propose)
            except (OSError, ValueError) as error:
                raise RuntimeError(f"{label}: {error}") from error
            index.write(
                json.dumps(
                    {
                        "testKey": item.test_key,
                        "questionNumber": item.question_number,
                        "classification_id": str(record.id),
                        "elapsed_seconds": round(monotonic() - started, 3),
                        "validation_failures": validation_failures,
                    }
                )
                + "\n"
            )
            index.flush()
            if record.proposal.abstention_reason is not None:
                print(f"{label}: classifier abstained.", flush=True)

    taxonomy = Taxonomy(classifier.taxonomy_path).get_taxonomy()
    output = outputs_path / f"{run_dir.name}-taxonomy.jsonl"
    write_atomic(output, serialize_taxonomy(taxonomy))
    print(f"Wrote {len(taxonomy)} skills to {output}", flush=True)
    return output


def sign_in(oauth: ChatGPTOAuth) -> str:
    browser_id = token_urlsafe(32)
    sign_in_path = f"/sign-in/{token_urlsafe(18)}"
    callback_error: OAuthError | None = None

    class Callback(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, format: str, *args: object) -> None:
            # The callback query includes an authorization code.
            pass

        def do_GET(self) -> None:
            nonlocal callback_error
            target = urlsplit(self.path)
            if target.path == sign_in_path:
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Location", authorization_url)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            if target.path != CALLBACK_PATH:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                oauth.complete(
                    browser_id, parse_qs(target.query, keep_blank_values=True)
                )
            except OAuthError as error:
                callback_error = error
                status = HTTPStatus.BAD_REQUEST
                message = str(error)
            else:
                status = HTTPStatus.OK
                message = (
                    "Signed in. You can close this tab. The experiment will run now."
                )
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(message.encode())

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        base_url = f"http://127.0.0.1:{server.server_port}"
        authorization_url = oauth.start(browser_id, base_url + CALLBACK_PATH)
        print(
            f"Open this link to continue with ChatGPT: {base_url}{sign_in_path}",
            flush=True,
        )
        deadline = monotonic() + 600
        server.timeout = 1
        while monotonic() < deadline:
            server.handle_request()
            if callback_error is not None:
                raise callback_error
            if oauth.signed_in(browser_id):
                return browser_id
    raise OAuthError("ChatGPT sign-in timed out.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    args = parser.parse_args()

    try:
        dataset_path = args.dataset.resolve()
        questions, dataset_hash = load_questions(dataset_path)
        state_home = Path(
            os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
        )
        oauth = ChatGPTOAuth(state_home / "adaptive-math" / "chatgpt-oauth.json")
        model = ResponsesClient(
            model=os.getenv("ADAPTIVE_MATH_MODEL", "gpt-6.2-sol"),
            reasoning_effort=os.getenv("ADAPTIVE_MATH_REASONING_EFFORT", "medium"),
        )
        print(
            f"Loaded {len(questions)} questions from {dataset_path.name}.", flush=True
        )
        browser_id = sign_in(oauth)

        def propose(question: QuestionData, skills: list[Skill]) -> ModelProposal:
            return propose_classification(
                model, question, skills, access_token=oauth.access_token(browser_id)
            )

        run_experiment(
            questions,
            dataset_path=dataset_path,
            dataset_hash=dataset_hash,
            seed_path=DEFAULT_TAXONOMY_PATH,
            outputs_path=OUTPUTS_PATH,
            propose=propose,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
