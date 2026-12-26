import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from svu.memory import KeepAll
from svu.pipeline import run_frames
from svu.qa import OpenAIAnswerer, Question, Retriever
from tests.doubles import FakePerceiver, FakeTextEncoder, Scene, frames

SCENES = [
    Scene("street", 0, 19, labels=("car", "person")),
    Scene("park", 20, 39, labels=("dog", "person")),
    Scene("harbour", 40, 59, labels=("boat",)),
]


class _Handler(BaseHTTPRequestHandler):
    """Answers like a small instruction model would: cites the first listed timestamp."""

    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.requests.append(body)
        user = body["messages"][-1]["content"]
        lines = [ln for ln in user.splitlines() if ln.startswith("[t=")]
        question = user.rsplit("Question:", 1)[-1].strip().lower()
        first = lines[0].split("]")[0] + "]" if lines else ""
        if question.startswith("is there"):
            content = (
                f"Yes, at {first}." if "dog" in question else f"No, nothing like that {first}."
            )
        elif question.startswith("what"):
            content = f"A dog and a person are visible {first}; also [t=999.0s]."
        else:
            content = f"It first appears at {first}."
        out = {"choices": [{"message": {"role": "assistant", "content": content}}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture(scope="module")
def endpoint():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


@pytest.fixture(scope="module")
def retriever():
    r = run_frames(frames(60), KeepAll(), FakePerceiver(SCENES))
    return Retriever(r.store, FakeTextEncoder(["street", "park", "harbour"]))


def test_free_question_parsing():
    q = Question.free("When does a boat first appear?")
    assert (q.type, q.label) == ("when", "boat")
    q = Question.free("Is there a traffic light in the video?")
    assert (q.type, q.label) == ("exists", "traffic_light")
    q = Question.free("What is visible at 3:20?")
    assert (q.type, q.t) == ("objects_at", 200.0)
    q = Question.free("What objects are there at 12.5 s?")
    assert (q.type, q.t) == ("objects_at", 12.5)


def test_retriever_by_text_label_and_time(retriever: Retriever):
    items = retriever.by_text("the harbour", k=3)
    assert all(40 <= it.frame_index <= 59 for it, _ in items)
    dogs = retriever.by_label("dog")
    assert dogs[0].frame_index == 20 and len(dogs) == 20
    assert retriever.at_time(10.3).frame_index == 21


def test_openai_answerer_cites_only_retrieved_frames(endpoint: str, retriever: Retriever):
    a = OpenAIAnswerer(retriever, base_url=endpoint, model="test", k=3)
    ans = a.answer(
        Question(id="q1", text="When does the park scene start?", type="when", query="park")
    )
    assert ans.answerer == "openai"
    assert len(ans.evidence) == 1
    assert 20 <= ans.evidence[0].frame_index <= 39
    assert ans.value == ans.evidence[0].t
    sent = _Handler.requests[-1]
    assert sent["model"] == "test" and sent["temperature"] == 0
    assert "[t=" in sent["messages"][-1]["content"]


def test_openai_answerer_exists_and_objects_at(endpoint: str, retriever: Retriever):
    a = OpenAIAnswerer(retriever, base_url=endpoint, model="test", k=2)
    yes = a.answer(
        Question(id="q2", text="Is there a dog?", type="exists", label="dog", query="park")
    )
    assert yes.value is True and yes.evidence
    no = a.answer(
        Question(id="q3", text="Is there a zebra?", type="exists", label="zebra", query="x")
    )
    assert no.value is False
    at = a.answer(
        Question(id="q4", text="What is visible at 0:15?", type="objects_at", t=15.0, query="park")
    )
    assert at.value == ["dog", "person"]
    # The made-up [t=999.0s] citation is dropped: it is not a remembered frame.
    assert all(e.t != 999.0 for e in at.evidence)


def test_context_includes_label_and_time_hits(retriever: Retriever):
    a = OpenAIAnswerer(retriever, base_url="http://127.0.0.1:9/v1", k=2)
    ctx = a.context(
        Question(id="q", text="boat?", type="when", label="boat", query="street", t=12.0)
    )
    idx = {it.frame_index for it in ctx}
    assert 24 in idx  # nearest in time to 12.0 s
    assert any(40 <= i <= 59 for i in idx)  # boat by label
    assert any(i <= 19 for i in idx)  # street by text
    assert ctx == sorted(ctx, key=lambda it: it.t)
    assert isinstance(a.r.text_embedding("street"), np.ndarray)


def test_context_holds_first_and_last_sighting(retriever: Retriever):
    a = OpenAIAnswerer(retriever, base_url="http://127.0.0.1:9/v1", k=1)
    ctx = a.context(Question(id="q", text="last dog?", type="when", label="dog", query="harbour"))
    idx = {it.frame_index for it in ctx}
    assert {20, 39} <= idx


def test_citations_are_read_in_any_bracket_style():
    text = "Seen at [t=1.0s, t=2.5s] and again at t = 40."
    assert OpenAIAnswerer._cite.findall(text) == ["1.0", "2.5", "40"]
