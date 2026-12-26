"""Read frames from a file, webcam or RTSP stream at a target rate with a bounded queue.

The reader runs in its own thread and samples frames at ``target_fps``. Sampled frames go
into a bounded queue. For a file the reader waits when the queue is full, so nothing is
lost. For a live source (webcam, RTSP, or a file opened with ``realtime=True``) the reader
never waits: a frame that finds the queue full is dropped and counted.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_SENTINEL = object()


@dataclass(frozen=True)
class Frame:
    """One sampled frame. ``t`` is seconds from the start of the stream."""

    index: int
    t: float
    image: np.ndarray


@dataclass
class IngestStats:
    frames_read: int = 0
    frames_sampled: int = 0
    frames_dropped: int = 0
    frames_delivered: int = 0
    source_fps: float = 0.0
    width: int = 0
    height: int = 0
    duration_s: float = 0.0
    live: bool = False
    read_errors: int = 0
    wall_s: float = 0.0

    def as_dict(self) -> dict[str, float | int | bool]:
        return dict(self.__dict__)


@dataclass
class _Sampler:
    """Decide which frame indices to keep so that the output rate is ``target_fps``."""

    source_fps: float
    target_fps: float
    _next_t: float = field(default=0.0, init=False)

    def take(self, t: float) -> bool:
        if self.target_fps <= 0 or self.target_fps >= self.source_fps:
            return True
        if t + 1e-9 >= self._next_t:
            self._next_t += 1.0 / self.target_fps
            # If the source skipped ahead (dropped frames upstream), catch up.
            while self._next_t <= t:
                self._next_t += 1.0 / self.target_fps
            return True
        return False


def is_live_source(source: str | int) -> bool:
    if isinstance(source, int):
        return True
    s = str(source).lower()
    return s.isdigit() or s.startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://"))


class FrameSource:
    """Iterate over sampled frames from ``source``.

    ``source`` is a file path, a webcam index (``0``, ``"0"``) or a stream URL.
    ``max_queue`` bounds how many sampled frames can wait for the consumer.
    ``realtime`` plays a file at its own frame rate and drops instead of waiting, which
    rehearses a camera on recorded footage. ``max_frames`` stops after that many sampled frames.
    """

    def __init__(
        self,
        source: str | int,
        target_fps: float = 2.0,
        max_queue: int = 8,
        realtime: bool | None = None,
        max_frames: int | None = None,
        start_s: float = 0.0,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.target_fps = target_fps
        self.max_queue = max_queue
        self.max_frames = max_frames
        self.start_s = start_s
        self.live = is_live_source(self.source) if realtime is None else realtime
        self.stats = IngestStats(live=self.live)
        self._q: queue.Queue[Frame | object] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._paced = False  # a file replayed at its own frame rate, as a camera would

    # -- reader thread -----------------------------------------------------------------
    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise OSError(f"cannot open video source {self.source!r}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.stats.source_fps = fps if fps and fps > 0 and fps < 1000 else 30.0
        self.stats.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.stats.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._paced = self.live and isinstance(self.source, str) and Path(self.source).is_file()
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if n and n > 0 and not self.live:
            self.stats.duration_s = n / self.stats.source_fps
        if self.start_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_s * 1000.0)
        return cap

    def _run(self) -> None:
        t0 = time.perf_counter()
        try:
            cap = self._open()
        except BaseException as e:  # noqa: BLE001 - surfaced to the consumer
            self._error = e
            self._q.put(_SENTINEL)
            return
        sampler = _Sampler(self.stats.source_fps, self.target_fps)
        start_frame = int(round(self.start_s * self.stats.source_fps))
        index = start_frame
        errors_in_a_row = 0
        opened = time.perf_counter()
        try:
            while not self._stop.is_set():
                ok, image = cap.read()
                if not ok:
                    if self.live and not self._paced:
                        self.stats.read_errors += 1
                        errors_in_a_row += 1
                        if errors_in_a_row > 50:
                            break
                        time.sleep(0.02)
                        continue
                    break
                self.stats.frames_read += 1
                errors_in_a_row = 0
                if self.live and not self._paced:
                    t = time.perf_counter() - opened
                else:
                    t = index / self.stats.source_fps
                    if self._paced:
                        due = opened + (index - start_frame) / self.stats.source_fps
                        self._stop.wait(max(0.0, due - time.perf_counter()))
                index += 1
                if not sampler.take(t):
                    continue
                self.stats.frames_sampled += 1
                frame = Frame(index=index - 1, t=t, image=image)
                if self.live:
                    try:
                        self._q.put_nowait(frame)
                    except queue.Full:
                        self.stats.frames_dropped += 1
                else:
                    while not self._stop.is_set():
                        try:
                            self._q.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                if self.max_frames is not None and self.stats.frames_sampled >= self.max_frames:
                    break
        finally:
            cap.release()
            self.stats.wall_s = time.perf_counter() - t0
            while True:
                try:
                    self._q.put(_SENTINEL, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    # -- consumer side -----------------------------------------------------------------
    def start(self) -> FrameSource:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="svu-ingest", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        # Drain so a blocked reader can finish.
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __iter__(self) -> Iterator[Frame]:
        self.start()
        while True:
            try:
                # A timeout keeps Ctrl-C deliverable while waiting on a quiet stream.
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is _SENTINEL:
                if self._error is not None:
                    raise self._error
                return
            self.stats.frames_delivered += 1
            yield item  # type: ignore[misc]

    def __enter__(self) -> FrameSource:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def write_test_video(
    path: str,
    seconds: float = 4.0,
    fps: float = 10.0,
    size: tuple[int, int] = (160, 120),
    scene_change_at: float | None = 2.0,
) -> None:
    """Write a small synthetic clip: a moving square, with a background change half way.

    Used by the tests so they need no download.
    """
    w, h = size
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not out.isOpened():
        raise OSError(f"cannot write {path}")
    n = int(seconds * fps)
    for i in range(n):
        t = i / fps
        bg = (30, 30, 30) if scene_change_at is None or t < scene_change_at else (200, 180, 120)
        img = np.full((h, w, 3), bg, dtype=np.uint8)
        x = int((i / max(n - 1, 1)) * (w - 30))
        cv2.rectangle(img, (x, h // 2 - 15), (x + 30, h // 2 + 15), (0, 0, 255), -1)
        out.write(img)
    out.release()
