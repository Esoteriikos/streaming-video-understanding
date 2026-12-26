"""Command line: ``svu models``, ``svu data``, ``svu run``, ``svu demo``, ``svu eval``,
``svu ui``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from svu import __version__


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--policy",
        default="uniform",
        help="keep_all, every_n, uniform, scene_change, new_class, importance, coverage",
    )
    p.add_argument("--n", type=int, default=5, help="every_n: keep one frame in N")
    p.add_argument(
        "--threshold", type=float, default=None, help="scene_change or importance threshold"
    )
    p.add_argument(
        "--cooldown",
        type=float,
        default=30.0,
        help="new_class: seconds before a class is new again",
    )
    p.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="memory item budget; a camera gets 1000 when no budget is given",
    )
    p.add_argument("--max-bytes", type=int, default=None, help="memory byte budget")
    p.add_argument("--fps", type=float, default=2.0, help="frames sampled per second of video")
    p.add_argument(
        "--max-frames", type=int, default=None, help="stop after this many sampled frames"
    )
    p.add_argument(
        "--realtime", action="store_true", help="treat a file like a camera: drop, never wait"
    )
    p.add_argument(
        "--queue", type=int, default=8, help="bounded queue size between reader and perception"
    )
    p.add_argument(
        "--reconnect",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="how long to keep trying to reopen a camera or stream that went away",
    )
    p.add_argument("--device", type=int, default=0, help="CUDA device id")
    p.add_argument(
        "--ask", action="append", default=[], metavar="QUESTION", help="a question; repeatable"
    )
    p.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL for the answering model ($SVU_OPENAI_BASE_URL, "
        "default http://localhost:8000/v1)",
    )
    p.add_argument("--model", default=None, help="model name at that endpoint ($SVU_OPENAI_MODEL)")
    p.add_argument(
        "--save", type=Path, default=None, help="write memory, evictions and answers as JSON"
    )
    p.add_argument(
        "--decisions", action="store_true", help="include every keep/drop decision in --save"
    )
    p.add_argument("--progress", type=int, default=0, help="print a progress line every N frames")
    p.add_argument("--json", action="store_true", help="print the summary as JSON instead of text")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="svu", description=__doc__)
    p.add_argument("--version", action="version", version=f"svu {__version__}")
    sub = p.add_subparsers(dest="command")

    m = sub.add_parser("models", help="download and verify the models")
    m.add_argument("--check", action="store_true", help="only report whether they are present")

    d = sub.add_parser("data", help="download the public domain clips")
    d.add_argument("names", nargs="*", help="clip names; default all")
    d.add_argument("--check", action="store_true")

    r = sub.add_parser("run", help="ingest a video or stream into a budgeted memory and ask it")
    r.add_argument("source", help="video file, webcam index (0) or rtsp:// URL")
    _add_run_args(r)

    demo = sub.add_parser("demo", help="models + a 24 s clip + three questions, end to end")
    _add_run_args(demo)

    e = sub.add_parser("eval", help="score policies and budgets on data/questions.json")
    e.add_argument("--questions", type=Path, default=Path("data/questions.json"))
    e.add_argument(
        "--policies", default="keep_all,every_n,uniform,scene_change,new_class,importance,coverage"
    )
    e.add_argument("--budgets", default="25,50,100,200", help="item budgets, comma separated")
    e.add_argument("--fps", type=float, default=2.0)
    e.add_argument("--clips", default=None, help="subset of clip names, comma separated")
    e.add_argument("--out", type=Path, default=Path("results"))
    e.add_argument("--base-url", default=None)
    e.add_argument("--model", default=None)
    e.add_argument(
        "--no-cache", action="store_true", help="re-run the models instead of replaying the cache"
    )
    e.add_argument("--device", type=int, default=0)

    u = sub.add_parser("ui", help="a local page to watch, ask and compare memory policies")
    what = u.add_mutually_exclusive_group(required=True)
    what.add_argument("source", nargs="?", help="video file, webcam index (0) or rtsp:// URL")
    what.add_argument(
        "--recorded",
        metavar="FILM",
        help="replay the model outputs recorded in data/features/, for example TripDown1905",
    )
    u.add_argument("--port", type=int, default=8791, help="port on 127.0.0.1")
    u.add_argument("--max-items", type=int, default=100, help="item budget of each policy")
    u.add_argument("--max-bytes", type=int, default=None, help="byte budget of each policy")
    u.add_argument("--fps", type=float, default=2.0, help="frames sampled per second of video")
    u.add_argument("--queue", type=int, default=8)
    u.add_argument("--reconnect", type=float, default=300.0, metavar="SECONDS")
    u.add_argument("--device", type=int, default=0, help="CUDA device id")
    u.add_argument("--base-url", default=None, help="answering model, as for `svu run`")
    u.add_argument("--model", default=None)
    return p


LIVE_ITEMS = 1000  # budget for a camera when none is given, because it never ends


def _policy_from_args(args: argparse.Namespace):  # noqa: ANN202
    from svu.memory import make_policy

    kw: dict[str, object] = {}
    if args.policy == "every_n":
        kw["n"] = args.n
    elif args.policy == "scene_change":
        kw["threshold"] = 0.15 if args.threshold is None else args.threshold
    elif args.policy == "importance":
        kw["threshold"] = 0.25 if args.threshold is None else args.threshold
    elif args.policy == "new_class":
        kw["cooldown_s"] = args.cooldown
    return make_policy(args.policy, **kw)


def cmd_models(args: argparse.Namespace) -> int:
    from svu.models import MODELS, ensure_all, models_dir, models_present

    if args.check:
        ok = models_present()
        print(f"models {'present' if ok else 'missing'} in {models_dir()}")
        return 0 if ok else 1
    paths = ensure_all()
    for name, spec in MODELS.items():
        print(f"{name:24s} {spec.size / 1e6:7.1f} MB  {spec.licence:45s} {paths[name]}")
    return 0


def cmd_data(args: argparse.Namespace) -> int:
    from svu.data import CLIPS, clip_path, clips_present, ensure_clip

    names = args.names or list(CLIPS)
    if args.check:
        ok = clips_present(names)
        print(f"clips {'present' if ok else 'missing'}: {', '.join(names)}")
        return 0 if ok else 1
    for n in names:
        p = ensure_clip(n)
        c = CLIPS[n]
        print(f"{n:20s} {c.size / 1e6:6.1f} MB {c.duration_s:7.1f} s  {c.title} ({c.year})  {p}")
    _ = clip_path
    return 0


def _run(source: str, args: argparse.Namespace) -> int:
    from svu.ingest import is_live_source
    from svu.pipeline import LivePerceiver, run_source
    from svu.qa import OpenAIAnswerer, Question, Retriever

    if args.max_items is None and args.max_bytes is None and is_live_source(source):
        args.max_items = LIVE_ITEMS
    policy = _policy_from_args(args)
    perceiver = LivePerceiver(device_id=args.device)
    if not args.json:
        print(
            f"source {source}  policy {policy.describe()}  "
            f"budget items={args.max_items} bytes={args.max_bytes}"
        )
    result = run_source(
        source,
        policy,
        fps=args.fps,
        max_items=args.max_items,
        max_bytes=args.max_bytes,
        max_frames=args.max_frames,
        max_queue=args.queue,
        realtime=args.realtime or None,
        perceiver=perceiver,
        log_decisions=args.decisions,
        progress=args.progress,
        reconnect_s=args.reconnect,
    )
    store = result.store
    summary = result.as_dict()
    answers = []
    if args.ask:
        retriever = Retriever(store, perceiver.clip)
        answerer = OpenAIAnswerer(retriever, base_url=args.base_url, model=args.model)
        for text in args.ask:
            answers.append(answerer.answer(Question.free(text)))
    if args.json:
        print(json.dumps({"run": summary, "answers": [a.as_dict() for a in answers]}, indent=1))
    else:
        ing = result.ingest
        assert ing is not None
        print(
            f"ingest: read {ing.frames_read} frames, sampled {ing.frames_sampled} "
            f"at {args.fps} fps, dropped {ing.frames_dropped}, delivered {ing.frames_delivered}"
            f"{' (live)' if ing.live else ''}"
        )
        if ing.reconnects or ing.ended == "connection_lost":
            print(
                f"stream: reconnected {ing.reconnects} times after {ing.outage_s:.1f}s of outage"
                f"{'; then the connection was lost' if ing.ended == 'connection_lost' else ''}"
            )
        st = store.stats
        print(
            f"memory: offered {st.offered}, kept {st.kept}, evicted {st.evicted}, "
            f"rejected {st.rejected}; now {len(store)} items, {store.nbytes / 1024:.1f} KiB"
        )
        per = result.perception_s
        print(
            f"models: embed {per['embed']:.1f}s, detect {per['detect']:.1f}s, "
            f"policy {st.policy_s:.2f}s; wall {result.wall_s:.1f}s "
            f"for {result.stream_s:.1f}s of video"
        )
        if store.evictions:
            ev = store.evictions[-1]
            print(f"last eviction: frame at {ev.t:.1f}s, {ev.reason}")
        for a in answers:
            print(f"\nQ: {a.question.text}")
            print(f"A: {a.text}")
            for e in a.evidence:
                sim = f" sim={e.similarity:.3f}" if e.similarity is not None else ""
                print(
                    f"   evidence t={e.t:.1f}s frame={e.frame_index} "
                    f"[{', '.join(e.labels) or '-'}]{sim}: {e.why}"
                )
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run": summary,
            "items": [i.as_dict() for i in store.items],
            "evictions": [e.as_dict() for e in store.evictions],
            "decisions": result.decisions,
            "answers": [a.as_dict() for a in answers],
        }
        args.save.write_text(json.dumps(payload, indent=1))
        if not args.json:
            print(f"\nsaved {args.save}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    return _run(args.source, args)


def cmd_demo(args: argparse.Namespace) -> int:
    from svu.data import ensure_clip
    from svu.models import ensure_all

    ensure_all()
    clip = ensure_clip("DogCart1947")
    if not args.ask:
        args.ask = [
            "When does a dog first appear?",
            "Is there a person in the video?",
            "What is visible at 0:15?",
        ]
    if args.max_items is None:
        args.max_items = 12
    return _run(str(clip), args)


def cmd_eval(args: argparse.Namespace) -> int:
    from svu.evaluate import main as eval_main

    return eval_main(args)


def cmd_ui(args: argparse.Namespace) -> int:
    from svu.ui.server import main as serve

    return serve(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    return {
        "models": cmd_models,
        "data": cmd_data,
        "run": cmd_run,
        "demo": cmd_demo,
        "eval": cmd_eval,
        "ui": cmd_ui,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
