"""Compare memory policies on the recorded features, without an answering model.

For every question with a ground-truth window this asks two things after the film has been
streamed through a policy: does memory still hold a frame from the window (``kept``), and
does retrieval put one in front of the answering model (``offered``)? ``offered`` is an upper
bound on the accuracy any answering model can reach with that memory.

The recordings have two frames per second and each run uses every second one. Which frames a
policy ends up with depends a lot on where the stream starts, so every run is repeated from
eight starting frames, half a second apart, and a question scores the share of runs.

    uv run python scripts/compare_policies.py dev
    uv run python scripts/compare_policies.py heldout
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

import numpy as np

from svu.evaluate import in_windows, load_questions
from svu.memory import Coverage, Policy, make_policy
from svu.pipeline import CachedPerceiver, FeatureCache, run_frames
from svu.qa import OpenAIAnswerer, Question, Retriever

DATA = Path("data")
SETS = {"dev": "questions.json", "heldout": "questions_heldout.json"}
SINGLE_TAKE = {"TripDown1905", "Subway1905"}
BUDGETS = (25, 50, 100, 200)
STARTS = 8
STEP = 2  # recorded frames per frame used

POLICIES: dict[str, Callable[[], Policy]] = {
    n: partial(make_policy, n)
    for n in ("every_n", "scene_change", "new_class", "importance", "uniform", "coverage")
}
ABLATIONS: dict[str, Callable[[], Policy]] = {
    "coverage": Coverage,
    "without time": partial(Coverage, use_time=False),
    "without change": partial(Coverage, use_change=False),
    "without floor": partial(Coverage, floor=0.0),
    "with labels": partial(Coverage, label_weight=1.0),
    "without gate": partial(Coverage, use_gate=False),
    "floor 0.02": partial(Coverage, floor=0.02),
    "floor 0.1": partial(Coverage, floor=0.1),
    "floor 0.2": partial(Coverage, floor=0.2),
}


class RecordedQueries:
    """Text embeddings recorded with the features, in place of the CLIP text encoder."""

    def __init__(self, path: Path) -> None:
        z = np.load(path, allow_pickle=False)
        self._by_text = dict(zip(z["texts"].tolist(), z["embeddings"], strict=True))

    def embed_text(self, text: str) -> np.ndarray:
        return self._by_text[text]


@cache
def recording(film: str) -> FeatureCache:
    return FeatureCache.load(DATA / "features" / f"{film}.npz")


def run_film(
    film: str, questions: list[Question], make: Callable[[], Policy], budget: int | None
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """One film under one policy: a row per question, averaged over the starts, and costs."""
    whole = recording(film)
    encoder = RecordedQueries(DATA / "features" / "queries.npz")
    hits = {q.id: [0.0, 0.0] for q in questions}
    cost = {"frames": 0.0, "clip_calls": 0.0, "detector_calls": 0.0}
    for start in range(STARTS):
        part = FeatureCache(whole.records[start::STEP], whole.meta)
        policy = make()
        run = run_frames(part.frames(), policy, CachedPerceiver(part), max_items=budget)
        stats = run.store.stats
        cost["frames"] += stats.offered / STARTS
        for need, name in (("embedding", "clip_calls"), ("detections", "detector_calls")):
            calls = stats.offered if need in policy.needs else stats.kept
            cost[name] += calls / STARTS
        answerer = OpenAIAnswerer(Retriever(run.store, encoder))  # type: ignore[arg-type]
        for q in questions:
            hits[q.id][0] += any(in_windows(i.t, q.windows) for i in run.store.items) / STARTS
            offered = answerer.context(q)
            hits[q.id][1] += any(in_windows(i.t, q.windows) for i in offered) / STARTS
    rows = [{"id": k, "film": film, "kept": a, "offered": b} for k, (a, b) in hits.items()]
    return rows, cost


def run_policy(
    questions: list[Question], make: Callable[[], Policy], budget: int | None
) -> tuple[list[dict[str, object]], dict[str, float]]:
    rows: list[dict[str, object]] = []
    total: dict[str, float] = {}
    for film in sorted({str(q.clip) for q in questions}):
        r, cost = run_film(film, [q for q in questions if q.clip == film], make, budget)
        rows += r
        for k, v in cost.items():
            total[k] = total.get(k, 0.0) + v
    return rows, total


def _job(args: tuple[list[Question], Callable[[], Policy], int | None]):  # noqa: ANN202
    return run_policy(*args)


def interval(a: list[float], b: list[float], seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean paired difference ``a - b`` over questions."""
    d = np.array(a) - np.array(b)
    draws = np.random.default_rng(seed).integers(0, len(d), size=(10_000, len(d)))
    low, high = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summary(name: str, budget: int | None, rows: list, cost: dict[str, float]) -> dict:
    single = [r for r in rows if r["film"] in SINGLE_TAKE]
    cut = [r for r in rows if r["film"] not in SINGLE_TAKE]

    def pct(rs: list, key: str) -> float | None:
        return round(100 * sum(r[key] for r in rs) / len(rs), 1) if rs else None

    return {
        "policy": name,
        "budget_items": budget,
        "questions": len(rows),
        "kept_pct": pct(rows, "kept"),
        "offered_pct": pct(rows, "offered"),
        "single_take_offered_pct": pct(single, "offered"),
        "edited_offered_pct": pct(cut, "offered"),
        **{k: round(v) for k, v in cost.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("set", choices=sorted(SETS))
    p.add_argument("--out", type=Path, default=Path("results/policies"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    questions = [q for q in load_questions(DATA / SETS[args.set]) if q.windows]
    variants = POLICIES | {k: v for k, v in ABLATIONS.items() if k != "coverage"}
    plan = [("keep_all", None)] + [(n, b) for b in BUDGETS for n in variants]
    makers = variants | {"keep_all": partial(make_policy, "keep_all")}
    with ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(_job, [(questions, makers[n], b) for n, b in plan]))
    table = [summary(n, b, *d) for (n, b), d in zip(plan, done, strict=True)]
    detail = {f"{n}@{b or 'all'}": d[0] for (n, b), d in zip(plan, done, strict=True)}
    pairs = []
    for other in [n for n in variants if n != "coverage"]:
        for scope in ("all", "single_take"):
            ours: list[float] = []
            theirs: list[float] = []
            for i in range(len(questions)):
                a = [detail[f"coverage@{b}"][i] for b in BUDGETS]
                c = [detail[f"{other}@{b}"][i] for b in BUDGETS]
                if scope == "all" or a[0]["film"] in SINGLE_TAKE:
                    ours.append(float(np.mean([r["offered"] for r in a])))
                    theirs.append(float(np.mean([r["offered"] for r in c])))
            low, high = interval(ours, theirs)
            pairs.append(
                {
                    "coverage_minus": other,
                    "films": scope,
                    "questions": len(ours),
                    "points": round(100 * float(np.mean(ours) - np.mean(theirs)), 1),
                    "low": round(100 * low, 1),
                    "high": round(100 * high, 1),
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    for stem, data in (("policies", table), ("differences", pairs)):
        with (args.out / f"{args.set}_{stem}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    (args.out / f"{args.set}_questions.json").write_text(
        json.dumps(detail, indent=None, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    for r in table:
        print(
            f"{r['policy']:15s} {r['budget_items'] or 'all':>4}  kept {r['kept_pct']:5.1f}  "
            f"offered {r['offered_pct']:5.1f}  single-take {r['single_take_offered_pct']}  "
            f"edited {r['edited_offered_pct']}  detector {r['detector_calls']}"
        )
    for r in pairs:
        print(r)


if __name__ == "__main__":
    main()
