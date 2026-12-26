"""Score memory policies and budgets on the question set.

The models run once per film (:func:`build_cache`); every policy and budget is then replayed
over those features. A question is correct only if the answer is right *and* a cited frame
lies in a window where the answer can be seen. Each miss is attributed to the stage that
lost it, so the cost of forgetting is separate from the errors of the models:

- ``unseen``: no sampled frame fell in the window, so no policy could have helped.
- ``forgotten``: a frame in the window was sampled, but memory no longer holds one.
- ``not_retrieved``: memory holds one, but it was not offered to the answering model.
- ``answer``: the evidence was offered and the answer was still wrong.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from svu.memory import KeepAll, MemoryItem, Policy, make_policy
from svu.pipeline import CachedPerceiver, FeatureCache, LivePerceiver, run_frames, run_source
from svu.qa import Answer, OpenAIAnswerer, Question, Retriever

TOLERANCE_S = 1.0
MISSES = ("unseen", "forgotten", "not_retrieved", "answer")
KEY = ("policy", "budget_items", "fps", "model", "live")


def load_questions(path: Path) -> list[Question]:
    return [Question.from_dict(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def in_windows(t: float, windows: list[list[float]] | None, tol: float = TOLERANCE_S) -> bool:
    return any(a - tol <= t <= b + tol for a, b in windows or [])


def is_correct(q: Question, a: Answer) -> bool:
    """Right answer, supported by at least one cited frame inside a ground-truth window."""
    if q.type == "exists" and q.answer is False:
        return a.value is False
    if q.type == "when":
        return isinstance(a.value, float) and in_windows(a.value, q.windows)
    supported = any(in_windows(t, q.windows) for t in a.timestamps)
    if q.type == "exists":
        return a.value is True and supported
    if q.type == "objects_at":
        assert isinstance(q.answer, list) and isinstance(a.value, list)
        return supported and set(q.answer) <= set(a.value)
    raise ValueError(f"{q.id}: type {q.type!r} has no scoring rule")


def miss_reason(
    q: Question, sampled: list[float], kept: list[MemoryItem], offered: list[MemoryItem]
) -> str:
    if not q.windows:
        return "answer"
    if not any(in_windows(t, q.windows) for t in sampled):
        return "unseen"
    if not any(in_windows(i.t, q.windows) for i in kept):
        return "forgotten"
    if not any(in_windows(i.t, q.windows) for i in offered):
        return "not_retrieved"
    return "answer"


def score_run(
    questions: list[Question], result, sampled: list[float], answerer: OpenAIAnswerer
) -> list[dict[str, object]]:
    out = []
    for q in questions:
        a = answerer.answer(q)
        ok = is_correct(q, a)
        row = a.as_dict() | {"clip": q.clip, "correct": ok, "miss": None}
        if not ok:
            row["miss"] = miss_reason(q, sampled, result.store.items, answerer.context(q))
        out.append(row)
    return out


def summarise(rows: list[dict[str, object]], runs: list) -> dict[str, object]:
    n = len(rows)
    correct = sum(bool(r["correct"]) for r in rows)
    model_s = sum(r.perception_s["embed"] + r.perception_s["detect"] for r in runs)
    misses = Counter(r["miss"] for r in rows if r["miss"])
    by_type = {
        t: [sum(bool(r["correct"]) for r in rows if r["type"] == t), total]
        for t, total in sorted(Counter(r["type"] for r in rows).items())
    }
    return {
        "questions": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else None,
        "gpu_s": round(model_s, 3),
        "accuracy_per_gpu_s": round(correct / n / model_s, 5) if n and model_s else None,
        "frames_seen": sum(r.frames_seen for r in runs),
        "items_kept": sum(len(r.store) for r in runs),
        "bytes_kept": sum(r.store.nbytes for r in runs),
        "evictions": sum(len(r.store.evictions) for r in runs),
        "correct_by_type": by_type,
        **{f"miss_{m}": misses.get(m, 0) for m in MISSES},
    }


def evaluate(
    questions: list[Question],
    caches: dict[str, FeatureCache],
    make: Callable[[], Policy],
    budget: int | None,
    make_answerer: Callable[[Retriever], OpenAIAnswerer],
    encoder,
    live: Callable[[str, Policy, int | None], object] | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """One policy at one per-film item budget. ``live`` replaces the replay when given."""
    rows: list[dict[str, object]] = []
    runs = []
    for clip, cache in caches.items():
        if live is not None:
            run = live(clip, make(), budget)
        else:
            run = run_frames(cache.frames(), make(), CachedPerceiver(cache), max_items=budget)
        runs.append(run)
        asked = [q for q in questions if q.clip == clip]
        sampled = [r.t for r in cache.records]
        rows += score_run(asked, run, sampled, make_answerer(Retriever(run.store, encoder)))
    return summarise(rows, runs), rows


def build_cache(clip: str, fps: float, device: int, out: Path) -> FeatureCache:
    """Load the recorded features of ``clip``, or run the models once and record them."""
    from svu.data import ensure_clip

    path = out / "raw" / "features" / f"{clip}_{fps:g}fps.npz"
    if path.exists():
        return FeatureCache.load(path)
    print(f"recording features of {clip} at {fps:g} fps", flush=True)
    result = run_source(
        str(ensure_clip(clip)),
        KeepAll(),
        fps=fps,
        perceiver=LivePerceiver(device_id=device),
        record_features=True,
        progress=200,
    )
    assert result.features is not None
    result.features.meta |= environment()
    path.parent.mkdir(parents=True, exist_ok=True)
    result.features.save(path)
    return result.features


def _output(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment() -> dict[str, object]:
    import onnxruntime

    commit = _output("git", "rev-parse", "--short", "HEAD")
    if commit and _output("git", "status", "--porcelain", "--untracked-files=no", "--", "src"):
        commit += "-dirty"
    gpu = _output("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    return {
        "commit": commit,
        "hardware": gpu.splitlines()[0] if gpu else "",
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
    }


def write_results(out: Path, rows: list[dict[str, object]]) -> None:
    """Merge ``rows`` into ``eval.json`` and ``eval.csv``; a repeated run replaces its row."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eval.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    merged = {tuple(r[k] for k in KEY): r for r in old}
    merged |= {tuple(r[k] for k in KEY): r for r in rows}
    final = sorted(merged.values(), key=lambda r: (r["budget_items"] or 10**9, r["policy"]))
    path.write_text(json.dumps(final, indent=1) + "\n", encoding="utf-8", newline="\n")
    with (out / "eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(final[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(final)


def plan_runs(policies: list[str], budgets: list[int]) -> list[tuple[str, int | None]]:
    """Every policy at every budget; ``keep_all`` once, because it has no budget."""
    runs: list[tuple[str, int | None]] = []
    for name in policies:
        if name == "keep_all":
            runs.append((name, None))
        else:
            runs += [(name, b or None) for b in budgets]
    return runs


def main(args: argparse.Namespace) -> int:
    from svu.data import ensure_clip
    from svu.perception import ClipEncoder

    questions = load_questions(args.questions)
    clips = args.clips.split(",") if args.clips else sorted({q.clip for q in questions if q.clip})
    questions = [q for q in questions if q.clip in clips]
    caches = {c: build_cache(c, args.fps, args.device, args.out) for c in clips}
    encoder = ClipEncoder(device_id=args.device)

    def answerer(r: Retriever) -> OpenAIAnswerer:
        return OpenAIAnswerer(r, base_url=args.base_url, model=args.model)

    def live(clip: str, policy: Policy, budget: int | None):  # noqa: ANN202
        return run_source(
            str(ensure_clip(clip)),
            policy,
            fps=args.fps,
            max_items=budget,
            perceiver=LivePerceiver(device_id=args.device),
        )

    env = environment()
    budgets = [int(b) for b in args.budgets.split(",")]
    for name, budget in plan_runs(args.policies.split(","), budgets):
        summary, rows = evaluate(
            questions,
            caches,
            lambda name=name: make_policy(name),
            budget,
            answerer,
            encoder,
            live if args.no_cache else None,
        )
        row = {
            "policy": name,
            "budget_items": budget,
            "fps": args.fps,
            "model": answerer(Retriever(None, None)).model,  # type: ignore[arg-type]
            "live": args.no_cache,
            **summary,
            **env,
        }
        write_results(args.out, [row])
        label = f"{name}_{budget or 'all'}{'_live' if args.no_cache else ''}"
        answers = args.out / "answers" / f"{label}.json"
        answers.parent.mkdir(parents=True, exist_ok=True)
        answers.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
        lost = ", ".join(f"{m} {summary[f'miss_{m}']}" for m in MISSES)
        print(
            f"{name:13s} budget {budget or 'all':>4}  {summary['correct']}/{summary['questions']} "
            f"correct  {summary['gpu_s']:.1f} GPU-s  misses: {lost}",
            flush=True,
        )
    print(f"wrote {args.out / 'eval.json'} and {args.out / 'eval.csv'}")
    return 0
