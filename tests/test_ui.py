"""The server behind ``svu ui``, without a browser."""

import http.client
import json
from urllib.parse import urlsplit

import pytest

from svu.ingest import Frame
from svu.ui import session as ui_session
from svu.ui.session import POLICIES
from tests.doubles import Scene
from tests.ui_doubles import SCENES, ScenePerceiver, answering, film, serving, session

QUESTION = "When is the dog there?"


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    return film(tmp_path_factory.mktemp("ui") / "film.webm")


@pytest.fixture(scope="module")
def url(path):
    with serving(session(path)) as u:
        yield u


def get(url, path, body=None, **headers):
    c = http.client.HTTPConnection(urlsplit(url).netloc, timeout=10)
    if body is not None:
        headers.setdefault("Content-Type", "application/json")
        body = body if isinstance(body, str) else json.dumps(body)
    c.request("GET" if body is None else "POST", path, body, headers)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, (json.loads(data) if r.headers["Content-Type"] == "application/json" else data)


def test_every_policy_sees_every_frame_and_keeps_its_budget(url):
    _, state = get(url, "/api/state")
    _, line = get(url, "/api/timeline")
    assert [p["name"] for p in state["policies"]] == list(POLICIES)
    assert state["sampled"] == len(line["frames"]) == 60 and state["status"] == "finished"
    for p in state["policies"]:
        fate = line["fate"][p["name"]]
        assert len(fate) == 60 and fate.count("2") == p["items"] <= 10
        assert fate.count("1") == p["forgotten"] and fate.count("0") == p["skipped"]


def test_search_shows_frames_and_never_an_answer_without_a_model(url):
    _, found = get(url, "/api/search", {"question": QUESTION})
    top = found["found"]["uniform"][0]
    assert 15 <= top["t"] <= 18 and top["moment"] and "detector saw dog" in top["why"]
    assert found["moments"] == [[15, 18]]
    _, answer = get(url, "/api/answer", {"question": QUESTION, "policy": "uniform"})
    assert answer == {"text": None, "why": "No answering model is connected."}


def test_the_model_answers_from_remembered_frames_and_cites_them(path):
    s = session(path)
    t = next(i.t for i in s.stores["uniform"].items if i.labels == {"dog"})
    with answering(f"It is there at [t={t:.1f}s] and [t=99.0s].") as (endpoint, sent):
        s.model = ui_session.Model(endpoint)
        a = s.answer(QUESTION, "uniform")
    assert [c["t"] for c in a["cited"]] == [t]  # 99.0 is no remembered frame
    assert s.model.name == "test-model" == sent[0]["model"]
    assert "windows" not in json.dumps(sent)  # the labelled moment is not given away


def test_a_failing_model_is_reported_and_not_replaced(path):
    s = session(path)
    s.model.connected = True  # it answered a moment ago and is gone now
    a = s.answer(QUESTION, "uniform")
    assert a["text"] is None and "failed" in a["why"] and s.model.connected is False


def test_a_question_that_was_not_recorded_is_searched_by_object_only(path):
    s = session(path)

    class Recorded(dict):
        def embed_text(self, text):
            return self[text]

    s.encoder = Recorded()
    found = s.search("When does a dog run past?")
    assert not found["by_content"] and found["found"]["uniform"]
    assert all(f["similarity"] is None for f in found["found"]["uniform"])
    assert not any(s.search("When does it rain?")["found"].values())


def test_pictures_come_from_memory_or_from_the_film(url):
    _, line = get(url, "/api/timeline")
    for digit in "120":
        name = next(n for n, f in line["fate"].items() if digit in f)
        index = line["frames"][line["fate"][name].index(digit)][0]
        r, data = get(url, f"/api/picture?policy={name}&index={index}")
        assert r.status == 200 and data[:2] == b"\xff\xd8"
        _, frame = get(url, f"/api/frame?policy={name}&index={index}")
        assert frame["fate"] == digit and frame["why"]


def test_a_live_stream_has_no_picture_of_what_it_forgot(path):
    s = session(path)
    s._stills = None
    line = s.timeline()
    i = line["fate"]["every_n"].index("0")
    assert s.picture("every_n", line["frames"][i][0]) is None


def test_the_picture_behind_an_answer_outlives_the_frame_in_memory(path):
    s = session(path)
    s._stills = None
    index = s.search(QUESTION)["found"]["every_n"][0]["index"]
    image = s._last.image
    perceiver = ScenePerceiver([*SCENES, Scene("street", 300, 500, ("car",))])
    for i in range(300, 400):
        s.offer(Frame(i, i / 10, image), perceiver)
    assert s.frame("every_n", index)["fate"] == "1"
    assert s.picture("every_n", index)[:2] == b"\xff\xd8"


def test_the_log_of_an_endless_stream_is_bounded(monkeypatch, path):
    monkeypatch.setattr(ui_session, "LOG", 100)
    s = session(path)
    image = s._last.image
    perceiver = ScenePerceiver([*SCENES, Scene("street", 300, 1300, ("car",))])
    for i in range(300, 1300):
        s.offer(Frame(i, i / 10, image), perceiver)
    line = s.timeline()
    assert len(line["frames"]) == 100
    for name, store in s.stores.items():
        assert line["fate"][name].count("2") == len(store)


def test_only_this_machine_is_answered(url):
    assert get(url, "/api/state", Host="evil.example")[0].status == 403
    assert get(url, "/", Origin="https://evil.example")[0].status == 403
    r, _ = get(url, "/api/search", {"question": "x"}, **{"Content-Type": "text/plain"})
    assert r.status == 415


@pytest.mark.parametrize("body", ["{", "[]", '{"question": 5}', '{"question": "  "}', "null"])
def test_bad_questions_are_refused(url, body):
    assert get(url, "/api/search", body)[0].status == 400


def test_bad_requests_are_refused(url):
    assert get(url, "/api/search", {"question": "x" * 1001})[0].status == 400
    assert get(url, "/api/search", {"question": "x" * 20_000})[0].status == 413
    assert get(url, "/api/answer", {"question": "x", "policy": "nope"})[0].status == 400
    assert get(url, "/api/picture?policy=uniform&index=../x")[0].status == 400
    assert get(url, "/api/picture?policy=uniform&index=7777777")[0].status == 404
    assert get(url, "/../pyproject.toml")[0].status == 404


def test_the_video_is_served_in_ranges(url, path):
    whole = path.read_bytes()
    r, data = get(url, "/media")
    assert r.status == 200 and data == whole
    for asked, part in (("10-19", whole[10:20]), ("100-", whole[100:]), ("-7", whole[-7:])):
        r, data = get(url, "/media", Range=f"bytes={asked}")
        assert r.status == 206 and data == part
    assert get(url, "/media", Range=f"bytes={len(whole)}-")[0].status == 416


def test_the_page_loads_nothing_from_elsewhere(url):
    for name in ("/", "/app.css", "/app.js"):
        r, data = get(url, name)
        assert r.status == 200
        text = data.decode().replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in text and "https://" not in text and "innerHTML" not in text
