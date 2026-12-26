import json
from collections import Counter
from pathlib import Path

import pytest

from svu.data import CLIPS
from svu.evaluate import (
    evaluate,
    in_windows,
    is_correct,
    load_questions,
    miss_reason,
    plan_runs,
    write_results,
)
from svu.memory import EveryN, KeepAll
from svu.perception import COCO_LABELS
from svu.pipeline import run_frames
from svu.qa import Answer, Evidence, OpenAIAnswerer, Question
from tests.doubles import FakePerceiver, FakeTextEncoder, Scene, frames
from tests.test_qa import endpoint  # noqa: F401 - fixture

DATA = Path(__file__).parent.parent / "data"
SCENES = [
    Scene("street", 0, 19, labels=("car",)),
    Scene("park", 20, 39, labels=("dog", "person")),
    Scene("harbour", 40, 59, labels=("boat",)),
]


def answer(q: Question, value: object, *times: float) -> Answer:
    return Answer(q, "", [Evidence(t, 0, "") for t in times], value)


@pytest.mark.parametrize(
    ("file", "size", "types"),
    [
        ("questions.json", 50, {"when", "exists", "objects_at"}),
        ("questions_heldout.json", 68, {"when", "objects_at"}),
    ],
)
def test_question_set_is_well_formed(file, size, types):
    qs = load_questions(DATA / file)
    assert len(qs) == size and len({q.id for q in qs}) == size
    assert set(Counter(q.type for q in qs)) == types
    for q in qs:
        assert q.clip in CLIPS, q.id
        assert q.label is None or q.label in COCO_LABELS, q.id
        for a, b in q.windows or []:
            assert 0 <= a < b <= CLIPS[q.clip].duration_s + 1, q.id
        if q.type == "exists":
            assert isinstance(q.answer, bool) and bool(q.windows) == q.answer, q.id
        else:
            assert q.windows, q.id
        if q.type == "objects_at":
            assert set(q.answer) <= set(COCO_LABELS) and in_windows(q.t, q.windows, 0), q.id


def test_held_out_questions_do_not_overlap_the_development_set():
    dev = load_questions(DATA / "questions.json")
    for q in json.loads((DATA / "questions_heldout.json").read_text(encoding="utf-8")):
        assert in_windows(q["moment"], q["windows"]), q["id"]
        assert not any(d.clip == q["clip"] and in_windows(q["moment"], d.windows, 0) for d in dev)


def test_scoring_needs_the_right_answer_and_evidence_in_the_window():
    when = Question("w", "", type="when", windows=[[10, 12]])
    assert is_correct(when, answer(when, 11.0, 11.0))
    assert is_correct(when, answer(when, 13.0, 13.0))  # inside the one second tolerance
    assert not is_correct(when, answer(when, 13.5, 13.5))
    assert not is_correct(when, answer(when, None))
    yes = Question("y", "", type="exists", answer=True, windows=[[10, 12]])
    assert is_correct(yes, answer(yes, True, 3.0, 11.0))
    assert not is_correct(yes, answer(yes, True, 3.0))  # right word, wrong evidence
    no = Question("n", "", type="exists", answer=False, windows=[])
    assert is_correct(no, answer(no, False)) and not is_correct(no, answer(no, True, 1.0))
    at = Question("a", "", type="objects_at", answer=["dog"], t=11, windows=[[10, 12]])
    assert is_correct(at, answer(at, ["dog", "person"], 11.0))
    assert not is_correct(at, answer(at, ["person"], 11.0))


def test_misses_are_attributed_to_the_stage_that_lost_them():
    items = run_frames(frames(60), KeepAll(), FakePerceiver(SCENES)).store.items
    q = Question("w", "", type="when", windows=[[10, 12]])
    near = [i for i in items if 10 <= i.t <= 12]
    far = [i for i in items if i.t > 20]
    assert miss_reason(q, [1.0], items, near) == "unseen"
    assert miss_reason(q, [11.0], far, []) == "forgotten"
    assert miss_reason(q, [11.0], items, far) == "not_retrieved"
    assert miss_reason(q, [11.0], items, near) == "answer"


@pytest.fixture(scope="module")
def cache():
    r = run_frames(frames(60), KeepAll(), FakePerceiver(SCENES), record_features=True)
    assert r.features is not None
    return r.features


def test_evaluate_separates_forgetting_from_answering(cache, endpoint: str):  # noqa: F811
    qs = [
        Question(
            "1", "When is the street shown?", "when", query="street", clip="c", windows=[[0, 9]]
        ),
        Question(
            "2", "When is the park shown?", "when", query="park", clip="c", windows=[[10, 18]]
        ),
    ]
    enc = FakeTextEncoder(["street", "park", "harbour"])

    def make(r):
        return OpenAIAnswerer(r, base_url=endpoint, model="m", k=2)

    full, rows = evaluate(qs, {"c": cache}, KeepAll, None, make, enc)
    assert full["correct"] == 2 and full["items_kept"] == 60
    assert all(r["evidence"] for r in rows)
    # Keeping one frame in five and only the newest four forgets the street and the park.
    small, _ = evaluate(qs, {"c": cache}, lambda: EveryN(5), 4, make, enc)
    assert small["correct"] == 0 and small["miss_forgotten"] == 2
    assert small["gpu_s"] == pytest.approx(full["gpu_s"] / 5)


def test_plan_runs_gives_the_baseline_no_budget():
    assert plan_runs(["keep_all", "every_n"], [25, 0]) == [
        ("keep_all", None),
        ("every_n", 25),
        ("every_n", None),
    ]


def test_results_merge_by_configuration(tmp_path: Path):
    base = {"fps": 2.0, "model": "m", "live": False}
    write_results(tmp_path, [{"policy": "keep_all", "budget_items": None, **base, "correct": 1}])
    write_results(tmp_path, [{"policy": "every_n", "budget_items": 50, **base, "correct": 2}])
    write_results(tmp_path, [{"policy": "every_n", "budget_items": 50, **base, "correct": 3}])
    rows = json.loads((tmp_path / "eval.json").read_text())
    assert [(r["policy"], r["correct"]) for r in rows] == [("every_n", 3), ("keep_all", 1)]
    assert len((tmp_path / "eval.csv").read_text().splitlines()) == 3
