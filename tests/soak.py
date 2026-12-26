"""Soak and fault tests of ingest and memory against a real RTSP server.

The stream is real: MediaMTX serves what ffmpeg publishes, and OpenCV reads it over TCP. The
detector and CLIP are replaced by :class:`PixelPerceiver`, because what is tested here is the
queue, the reconnects and the memory bounds. Needs ``ffmpeg`` and ``mediamtx`` on the PATH and
Linux (it stops processes with SIGSTOP and reads ``/proc``).

    python -m tests.soak steady --minutes 60
    python -m tests.soak overload | outage | lost | endless

Each scenario writes ``results/soak/<name>.json`` and exits with 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from svu.ingest import Frame, FrameSource
from svu.memory import make_policy
from svu.perception import motion_score, small_grey, thumbnail_jpeg
from svu.pipeline import run_frames

URL = "rtsp://127.0.0.1:8554/cam"
ITEMS = 200
MB = 1024 * 1024


class PixelPerceiver:
    """512 numbers from a 32x16 picture, and a pause that stands for the models' time."""

    def __init__(self, service_s: float = 0.0) -> None:
        self.service_s = service_s
        self.cost_s = {"motion": 0.0, "embed": 0.0, "detect": 0.0, "thumb": 0.0}
        self._previous: np.ndarray | None = None

    def motion(self, frame: Frame) -> float:
        small = small_grey(frame.image)
        score = motion_score(self._previous, small)
        self._previous = small
        return score

    def embed(self, frame: Frame) -> np.ndarray:
        time.sleep(self.service_s)
        grey = cv2.cvtColor(cv2.resize(frame.image, (32, 16)), cv2.COLOR_BGR2GRAY)
        v = grey.astype(np.float32).ravel() + 1.0
        return v / np.linalg.norm(v)

    def detect(self, frame: Frame) -> tuple:
        return ()

    def thumbnail(self, frame: Frame) -> bytes:
        return thumbnail_jpeg(frame.image)


@dataclass
class Rtsp:
    """The server and the publisher, which can be killed, frozen and started again."""

    log: Path
    running: dict[str, subprocess.Popen] = field(default_factory=dict)

    def config(self) -> Path:
        """Without a config file the server accepts no published stream."""
        path = self.log.parent / "mediamtx.yml"
        path.write_text("paths:\n  all_others:\n", encoding="utf-8")
        return path

    def start(self, name: str) -> None:
        cmd = {
            "server": ["mediamtx", str(self.config())],
            "publisher": [
                *("ffmpeg", "-loglevel", "error", "-re", "-f", "lavfi"),
                *("-i", "testsrc2=size=640x480:rate=25", "-c:v", "libx264"),
                *("-preset", "ultrafast", "-tune", "zerolatency", "-g", "25"),
                *("-f", "rtsp", "-rtsp_transport", "tcp", URL),
            ],
        }[name]
        with self.log.open("ab") as out:
            self.running[name] = subprocess.Popen(cmd, stdout=out, stderr=out, cwd=self.log.parent)
        time.sleep(1.0)

    def kill(self, name: str) -> None:
        p = self.running.pop(name, None)
        if p is not None:
            p.send_signal(signal.SIGCONT)
            p.kill()
            p.wait()

    def hang_server(self, seconds: float) -> None:
        """Freeze the server. ffmpeg gives up on a frozen server sooner or later, and when is
        a matter of luck, so the publisher is replaced before the server wakes up."""
        self.running["server"].send_signal(signal.SIGSTOP)
        time.sleep(seconds)
        self.kill("publisher")
        self.running["server"].send_signal(signal.SIGCONT)
        self.start("publisher")

    def up(self) -> None:
        self.start("server")
        self.start("publisher")
        for _ in range(20):
            cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
            ok = cap.isOpened()
            cap.release()
            if ok:
                return
            time.sleep(0.5)
        raise RuntimeError(f"no stream at {URL}: {self.log.read_text()[-2000:]}")

    def down(self) -> None:
        for name in list(self.running):
            self.kill(name)


def rss_mb() -> float:
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") / MB


@dataclass
class Watch:
    """Passes frames on until ``seconds`` are over and notes times, lag and memory use."""

    source: FrameSource
    seconds: float
    times: list[float] = field(default_factory=list)
    arrivals: list[float] = field(default_factory=list)
    rss: list[tuple[float, float]] = field(default_factory=list)

    def __iter__(self) -> Iterator[Frame]:
        began = time.perf_counter()
        for frame in self.source:
            now = time.perf_counter() - began
            self.times.append(frame.t)
            self.arrivals.append(now)
            if not self.rss or now - self.rss[-1][0] >= 5.0:
                self.rss.append((round(now, 1), round(rss_mb(), 1)))
            yield frame
            if now >= self.seconds:
                return

    def lag_s(self) -> np.ndarray:
        """How long each frame waited, against the frame that waited least."""
        d = np.array(self.arrivals) - np.array(self.times)
        return d - d.min()

    def growth_mb(self) -> float:
        """Median memory use of the last quarter against the second quarter of the run."""
        use = np.array([m for _, m in self.rss])
        n = len(use)
        return float(np.median(use[3 * n // 4 :]) - np.median(use[n // 4 : n // 2]))

    def gaps(self, longer_than: float) -> list[tuple[float, float]]:
        t = np.array(self.times)
        return [
            (round(float(a), 1), round(float(b - a), 1))
            for a, b in zip(t, t[1:], strict=False)
            if b - a > longer_than
        ]


def interruptions(gaps: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Join gaps less than 5 s apart: from the start of the first to the end of the last.

    One fault can interrupt the stream twice. A server that wakes from a hang first serves what
    is left of the old publisher's stream and ends it when the new publisher takes over.
    """
    joined: list[tuple[float, float]] = []
    for at, length in gaps:
        if joined and at - sum(joined[-1]) < 5.0:
            start = joined.pop()[0]
            joined.append((start, round(at + length - start, 1)))
        else:
            joined.append((at, length))
    return joined


def watch(seconds: float, fps: float, service_s: float = 0.0, policy: str = "coverage", **kw):  # noqa: ANN003, ANN201
    source = FrameSource(URL, target_fps=fps, **kw)
    w = Watch(source, seconds)
    with source:
        run = run_frames(w, make_policy(policy), PixelPerceiver(service_s), max_items=ITEMS)
    return w, run, source.stats


def steady(rtsp: Rtsp, minutes: float) -> tuple[dict, dict]:
    w, run, stats = watch(minutes * 60, fps=10)
    lag = w.lag_s()
    measured = {
        "minutes": minutes,
        "frames_read": stats.frames_read,
        "sampled": stats.frames_sampled,
        "dropped": stats.frames_dropped,
        "reconnects": stats.reconnects,
        "items": len(run.store),
        "memory_kib": round(run.store.nbytes / 1024),
        "evicted": run.store.stats.evicted,
        "lag_p50_s": round(float(np.percentile(lag, 50)), 3),
        "lag_p99_s": round(float(np.percentile(lag, 99)), 3),
        "rss_start_mb": w.rss[0][1],
        "rss_end_mb": w.rss[-1][1],
        "rss_growth_mb": round(w.growth_mb(), 1),
    }
    return measured, {
        "at least 99% of the expected frames were sampled": stats.frames_sampled
        >= 0.99 * minutes * 600,
        "under 0.1% dropped": stats.frames_dropped <= 0.001 * stats.frames_sampled,
        "never reconnected": stats.reconnects == 0,
        "within the item budget": len(run.store) <= ITEMS,
        "memory use grew less than 20 MB": w.growth_mb() < 20,
    }


def overload(rtsp: Rtsp, minutes: float) -> tuple[dict, dict]:
    service, queue_size = 0.4, 8
    w, run, stats = watch(120, fps=10, service_s=service, max_queue=queue_size)
    lag = w.lag_s()
    waiting = stats.frames_sampled - stats.frames_dropped - stats.frames_delivered
    bound = (queue_size + 1) * service
    measured = {
        "offered_fps": 10,
        "capacity_fps": 1 / service,
        "queue": queue_size,
        "sampled": stats.frames_sampled,
        "dropped": stats.frames_dropped,
        "delivered": stats.frames_delivered,
        "left_in_queue": waiting,
        "lag_p50_s": round(float(np.percentile(lag, 50)), 2),
        "lag_max_s": round(float(lag.max()), 2),
        "lag_bound_s": round(bound, 2),
        "items": len(run.store),
        "rss_growth_mb": round(w.growth_mb(), 1),
    }
    return measured, {
        "every sampled frame is accounted for": 0 <= waiting <= queue_size + 1,
        "about three quarters were dropped": 0.65 <= stats.frames_dropped / stats.frames_sampled,
        "lag stayed under queue length times service time": lag.max() <= bound + 0.5,
        "frames stayed in order": w.times == sorted(w.times),
        "memory use grew less than 20 MB": w.growth_mb() < 20,
    }


def outage(rtsp: Rtsp, minutes: float) -> tuple[dict, dict]:
    """The publisher is killed for 8 s, the server for 15 s, then the server hangs for 20 s."""

    def faults() -> None:
        time.sleep(20)
        rtsp.kill("publisher")
        time.sleep(8)
        rtsp.start("publisher")
        time.sleep(25)
        rtsp.kill("server")
        rtsp.kill("publisher")
        time.sleep(15)
        rtsp.start("server")
        rtsp.start("publisher")
        time.sleep(25)
        rtsp.hang_server(20)

    thread = threading.Thread(target=faults, daemon=True)
    thread.start()
    w, run, stats = watch(170, fps=5, reconnect_s=60)
    thread.join(timeout=30)
    gaps = w.gaps(longer_than=1.0)
    lost = interruptions(gaps)
    kept = [i.t for i in run.store.items]
    measured = {
        "outages_s": [8, 15, 20],
        "gaps_at_and_length_s": gaps,
        "interruptions_at_and_length_s": lost,
        "reconnects": stats.reconnects,
        "outage_s": round(stats.outage_s, 1),
        "dropped": stats.frames_dropped,
        "delivered": stats.frames_delivered,
        "items": len(run.store),
        "ended": stats.ended,
    }
    allowed = 16.0  # the longest pause between two attempts, a read timeout and a restart
    return measured, {
        "three interruptions, one per fault": len(lost) == 3,
        "each covers its outage and little more": len(lost) == 3
        and all(o <= g <= o + allowed for o, (_, g) in zip((8, 15, 20), lost, strict=True)),
        "frames arrived after the last fault": w.times[-1] > sum(lost[-1]) + 5,
        "memory from before the first fault survived": min(kept) < 20,
        "frames stayed in order": w.times == sorted(w.times),
    }


def lost(rtsp: Rtsp, minutes: float) -> tuple[dict, dict]:
    threading.Timer(15, rtsp.down).start()
    began = time.perf_counter()
    w, run, stats = watch(300, fps=5, reconnect_s=20)
    took = time.perf_counter() - began
    measured = {
        "server_gone_after_s": 15,
        "reconnect_s": 20,
        "run_ended_after_s": round(took, 1),
        "ended": stats.ended,
        "items": len(run.store),
    }
    return measured, {
        "the run ended by itself": stats.ended == "connection_lost",
        "it ended within 15 s of the limit": 35 <= took <= 50,
        "what was remembered is still there": len(run.store) > 0,
    }


def endless(rtsp: Rtsp | None, minutes: float) -> tuple[dict, dict]:
    """One day of stream at two frames per second, as fast as it goes, for two policies."""
    frames = 172_800
    measured: dict = {"frames": frames, "stream_hours": 24}
    checks = {}
    for policy in ("uniform", "coverage"):
        rng = np.random.default_rng(0)
        picture = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        use: list[float] = []

        def stream(picture: np.ndarray = picture, use: list[float] = use, rng=rng):  # noqa: ANN001, ANN202
            for i in range(frames):
                row = int(rng.integers(0, 48))
                picture[row] = rng.integers(0, 255, (64, 3), dtype=np.uint8)
                if i % 1000 == 0:
                    use.append(rss_mb())
                yield Frame(i, i / 2.0, picture)

        began = time.perf_counter()
        run = run_frames(stream(), make_policy(policy), PixelPerceiver(), max_items=ITEMS)
        growth = float(np.median(use[-20:]) - np.median(use[20:40]))
        measured[policy] = {
            "items": len(run.store),
            "kept": run.store.stats.kept,
            "evicted": run.store.stats.evicted,
            "eviction_log": len(run.store.evictions),
            "policy_ms_per_frame": round(1000 * run.store.stats.policy_s / frames, 3),
            "wall_s": round(time.perf_counter() - began, 1),
            "rss_growth_mb": round(growth, 1),
        }
        checks[f"{policy}: within the item budget"] = len(run.store) <= ITEMS
        checks[f"{policy}: memory use grew less than 20 MB"] = growth < 20
        checks[f"{policy}: the log is bounded"] = len(run.store.evictions) <= 10_000
    return measured, checks


SCENARIOS = {f.__name__: f for f in (steady, overload, outage, lost, endless)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("scenario", choices=sorted(SCENARIOS))
    p.add_argument("--minutes", type=float, default=3.0, help="length of the steady run")
    p.add_argument("--out", type=Path, default=Path("results/soak"))
    args = p.parse_args()
    if args.scenario != "endless" and not (shutil.which("mediamtx") and shutil.which("ffmpeg")):
        sys.exit("this needs mediamtx and ffmpeg on the PATH")
    with tempfile.TemporaryDirectory() as tmp:
        rtsp = Rtsp(Path(tmp) / "rtsp.log")
        try:
            if args.scenario != "endless":
                rtsp.up()
            measured, checks = SCENARIOS[args.scenario](rtsp, args.minutes)
            if not all(checks.values()) and rtsp.log.exists():
                print(rtsp.log.read_text(errors="replace")[-20_000:], file=sys.stderr)
        finally:
            rtsp.down()
    result = {
        "scenario": args.scenario,
        "measured": measured,
        "checks": {k: bool(v) for k, v in checks.items()},
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "commit": os.environ.get("GITHUB_SHA", "")[:7],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1)
    (args.out / f"{args.scenario}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
