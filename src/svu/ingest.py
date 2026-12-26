"""Read frames from a file, webcam or RTSP stream at a target rate with a bounded queue.

The reader runs in its own thread and samples frames at ``target_fps``. Sampled frames go
into a bounded queue. For a file the reader waits when the queue is full, so nothing is
lost. For a live source (webcam, RTSP, or a file opened with ``realtime=True``) the reader
never waits: a frame that finds the queue full is dropped and counted.

A camera that stops answering is reopened with growing pauses until ``reconnect_s`` seconds
have passed without a frame. Stream time keeps running meanwhile, so frames after the outage
carry the right times and the outage shows as a gap.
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
_READ_TIMEOUT_S = 5.0  # a stream that is connected but silent counts as failed after this
_RETRY_READS_S = 1.0  # how long to keep reading a failing source before reopening it
_FIRST_PAUSE_S = 0.5
_LONGEST_PAUSE_S = 10.0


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
    reconnects: int = 0
    outage_s: float = 0.0
    ended: str = ""  # end_of_source, max_frames, stopped or connection_lost
    wall_s: float = 0.0

    def as_dict(self) -> dict[str, float | int | bool | str]:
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
    ``reconnect_s`` is how long to keep trying to reopen a live source that went away.
    """

    def __init__(
        self,
        source: str | int,
        target_fps: float = 2.0,
        max_queue: int = 8,
        realtime: bool | None = None,
        max_frames: int | None = None,
        start_s: float = 0.0,
        reconnect_s: float = 300.0,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.target_fps = target_fps
        self.max_queue = max_queue
        self.max_frames = max_frames
        self.start_s = start_s
        self.reconnect_s = reconnect_s
        self.live = is_live_source(self.source) if realtime is None else realtime
        self.stats = IngestStats(live=self.live)
        self._q: queue.Queue[Frame | object] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._paced = False  # a file replayed at its own frame rate, as a camera would
        self._endless = False  # a camera: when reads fail, it went away rather than ended

    # -- reader thread -----------------------------------------------------------------
    def _capture(self) -> cv2.VideoCapture:
        if isinstance(self.source, str) and "://" in self.source:
            ms = int(_READ_TIMEOUT_S * 1000)
            timeouts = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms]
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, timeouts)
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise OSError(f"cannot open video source {self.source!r}")
        return cap

    def _open(self) -> cv2.VideoCapture:
        cap = self._capture()
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.stats.source_fps = fps if fps and fps > 0 and fps < 1000 else 30.0
        self.stats.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.stats.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._paced = self.live and isinstance(self.source, str) and Path(self.source).is_file()
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self._endless = self.live and not self._paced and not (n and n > 0)
        if n and n > 0 and not self.live:
            self.stats.duration_s = n / self.stats.source_fps
        if self.start_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_s * 1000.0)
        return cap

    def _reconnect(self, lost_at: float) -> cv2.VideoCapture | None:
        """Reopen the source, or return ``None`` when stopped or out of time."""
        pause = _FIRST_PAUSE_S
        while not self._stop.is_set():
            try:
                return self._capture()
            except OSError:
                left = self.reconnect_s - (time.perf_counter() - lost_at)
                if left <= 0:
                    return None
                self._stop.wait(min(pause, left))
                pause = min(2 * pause, _LONGEST_PAUSE_S)
        return None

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
        failing_since: float | None = None
        reopened = False
        self.stats.ended = "stopped"
        opened = time.perf_counter()
        try:
            while not self._stop.is_set():
                asked = time.perf_counter()
                ok, image = cap.read()
                if self._endless and time.perf_counter() - asked >= 0.9 * _READ_TIMEOUT_S:
                    # The stream went silent. OpenCV can still hand out a frame that was left in
                    # the decoder; it is from before the silence, so its time would be wrong.
                    ok = False
                if not ok:
                    if not self._endless:
                        self.stats.ended = "end_of_source"
                        break
                    self.stats.read_errors += 1
                    now = time.perf_counter()
                    if failing_since is None:
                        failing_since = asked
                    if now - failing_since > self.reconnect_s:
                        self.stats.ended = "connection_lost"
                        break
                    if now - failing_since < _RETRY_READS_S:
                        time.sleep(0.02)
                        continue
                    cap.release()
                    # Without a pause a source that opens but never delivers would spin.
                    self._stop.wait(_FIRST_PAUSE_S)
                    again = self._reconnect(failing_since)
                    if again is None:
                        if not self._stop.is_set():
                            self.stats.ended = "connection_lost"
                        break
                    cap = again
                    reopened = True
                    continue
                self.stats.frames_read += 1
                if failing_since is not None:
                    if reopened:
                        self.stats.reconnects += 1
                        self.stats.outage_s += time.perf_counter() - failing_since
                    failing_since, reopened = None, False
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
                    self.stats.ended = "max_frames"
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
            self._thread.join(timeout=_READ_TIMEOUT_S + 1.0)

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
