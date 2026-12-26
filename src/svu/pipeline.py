"""Run a frame source through perception and a budgeted memory.

Perception is lazy: a policy only pays for what it needs to decide (``Policy.needs``), and
the rest is computed for frames that are kept. That is what makes the policies differ in
compute cost and not only in what they remember.

A :class:`Perceiver` is either live (the models on real frames) or a replay of a
:class:`FeatureCache` recorded by an earlier live pass. The replay charges the recorded
per-frame latencies, so a sweep over policies and budgets costs one pass of the models.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from svu.ingest import Frame, FrameSource, IngestStats
from svu.memory import Candidate, Detection, MemoryItem, MemoryStore, Policy
from svu.perception import ClipEncoder, Detector, motion_score, small_grey, thumbnail_jpeg


class Perceiver(Protocol):
    cost_s: dict[str, float]

    def motion(self, frame: Frame) -> float: ...
    def embed(self, frame: Frame) -> np.ndarray: ...
    def detect(self, frame: Frame) -> tuple[Detection, ...]: ...
    def thumbnail(self, frame: Frame) -> bytes: ...


class LivePerceiver:
    """Runs the real models. Loads them once, lazily."""

    def __init__(self, device_id: int = 0, det_conf: float = 0.3) -> None:
        self.device_id = device_id
        self.det_conf = det_conf
        self._clip: ClipEncoder | None = None
        self._det: Detector | None = None
        self._prev_small: np.ndarray | None = None
        self.cost_s: dict[str, float] = {"motion": 0.0, "embed": 0.0, "detect": 0.0, "thumb": 0.0}

    @property
    def clip(self) -> ClipEncoder:
        if self._clip is None:
            self._clip = ClipEncoder(device_id=self.device_id)
        return self._clip

    @property
    def detector(self) -> Detector:
        if self._det is None:
            self._det = Detector(conf=self.det_conf, device_id=self.device_id)
        return self._det

    def warm_up(self) -> None:
        """Run each model once so the first real frame is not charged for initialisation."""
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.clip.embed_image(blank)
        self.detector(blank)

    def motion(self, frame: Frame) -> float:
        t0 = time.perf_counter()
        small = small_grey(frame.image)
        m = motion_score(self._prev_small, small)
        self._prev_small = small
        self.cost_s["motion"] += time.perf_counter() - t0
        return m

    def embed(self, frame: Frame) -> np.ndarray:
        t0 = time.perf_counter()
        e = self.clip.embed_image(frame.image)
        self.cost_s["embed"] += time.perf_counter() - t0
        return e

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        t0 = time.perf_counter()
        d = self.detector(frame.image)
        self.cost_s["detect"] += time.perf_counter() - t0
        return d

    def thumbnail(self, frame: Frame) -> bytes:
        t0 = time.perf_counter()
        b = thumbnail_jpeg(frame.image)
        self.cost_s["thumb"] += time.perf_counter() - t0
        return b


@dataclass
class FeatureRecord:
    """Everything perception produced for one sampled frame, with how long it took."""

    frame_index: int
    t: float
    embedding: np.ndarray  # float16 [512]
    detections: tuple[Detection, ...]
    motion: float
    thumbnail: bytes
    embed_s: float
    detect_s: float


class FeatureCache:
    """Per-frame features from one live pass, saved to a ``.npz`` without pickling."""

    def __init__(self, records: list[FeatureRecord], meta: dict[str, object]) -> None:
        self.records = records
        self.meta = meta
        self.by_index = {r.frame_index: r for r in records}

    def frames(self) -> Iterable[Frame]:
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        for r in self.records:
            yield Frame(index=r.frame_index, t=r.t, image=empty)

    def save(self, path: Path) -> None:
        rs = self.records
        thumbs = b"".join(r.thumbnail for r in rs)
        offsets = np.cumsum([0] + [len(r.thumbnail) for r in rs])
        dets = json.dumps([[d.as_dict() for d in r.detections] for r in rs])
        np.savez_compressed(
            path,
            frame_index=np.array([r.frame_index for r in rs], dtype=np.int64),
            t=np.array([r.t for r in rs], dtype=np.float64),
            embedding=np.stack([r.embedding for r in rs]).astype(np.float16)
            if rs
            else np.zeros((0, 512), np.float16),
            motion=np.array([r.motion for r in rs], dtype=np.float32),
            embed_s=np.array([r.embed_s for r in rs], dtype=np.float64),
            detect_s=np.array([r.detect_s for r in rs], dtype=np.float64),
            thumbs=np.frombuffer(thumbs, dtype=np.uint8),
            thumb_offsets=offsets.astype(np.int64),
            detections=np.array(dets),
            meta=np.array(json.dumps(self.meta)),
        )

    @classmethod
    def load(cls, path: Path) -> FeatureCache:
        with np.load(path, allow_pickle=False) as npz:
            z = {k: npz[k] for k in npz.files}  # indexing the archive decompresses each time
        dets = json.loads(str(z["detections"]))
        thumbs = z["thumbs"].tobytes()
        off = z["thumb_offsets"]
        records = []
        for i in range(len(z["frame_index"])):
            records.append(
                FeatureRecord(
                    frame_index=int(z["frame_index"][i]),
                    t=float(z["t"][i]),
                    embedding=z["embedding"][i],
                    detections=tuple(
                        Detection(d["label"], d["score"], tuple(d["box"])) for d in dets[i]
                    ),
                    motion=float(z["motion"][i]),
                    thumbnail=thumbs[off[i] : off[i + 1]],
                    embed_s=float(z["embed_s"][i]),
                    detect_s=float(z["detect_s"][i]),
                )
            )
        return cls(records, json.loads(str(z["meta"])))


class CachedPerceiver:
    """Replays a :class:`FeatureCache`, charging the recorded latency of each call."""

    def __init__(self, cache: FeatureCache) -> None:
        self.cache = cache
        self.cost_s: dict[str, float] = {"motion": 0.0, "embed": 0.0, "detect": 0.0, "thumb": 0.0}

    def motion(self, frame: Frame) -> float:
        return self.cache.by_index[frame.index].motion

    def embed(self, frame: Frame) -> np.ndarray:
        r = self.cache.by_index[frame.index]
        self.cost_s["embed"] += r.embed_s
        return r.embedding.astype(np.float32)

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        r = self.cache.by_index[frame.index]
        self.cost_s["detect"] += r.detect_s
        return r.detections

    def thumbnail(self, frame: Frame) -> bytes:
        return self.cache.by_index[frame.index].thumbnail


class RecordedQueries:
    """Text embeddings recorded with the features, in place of the CLIP text encoder."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            self._by_text = dict(zip(z["texts"].tolist(), z["embeddings"], strict=True))

    def __contains__(self, text: str) -> bool:
        return text in self._by_text

    def embed_text(self, text: str) -> np.ndarray:
        return self._by_text[text]


def make_item(cand: Candidate, thumbnail: bytes, reason: str) -> MemoryItem:
    """The memory item for a candidate whose features have all been computed."""
    assert cand.embedding is not None and cand.detections is not None
    assert cand.novelty is not None
    return MemoryItem(
        frame_index=cand.frame_index,
        t=cand.t,
        embedding=cand.embedding.astype(np.float16),
        detections=cand.detections,
        thumbnail=thumbnail,
        motion=cand.motion or 0.0,
        novelty=cand.novelty,
        reason=reason,
    )


@dataclass
class RunResult:
    store: MemoryStore
    frames_seen: int
    stream_s: float
    wall_s: float
    perception_s: dict[str, float]
    ingest: IngestStats | None = None
    decisions: list[dict[str, object]] = field(default_factory=list)
    features: FeatureCache | None = None
    interrupted: bool = False

    @property
    def compute_s(self) -> float:
        """Seconds charged: model time (GPU-seconds) plus policy decisions."""
        return sum(self.perception_s.values()) + self.store.stats.policy_s

    def as_dict(self) -> dict[str, object]:
        return {
            "frames_seen": self.frames_seen,
            "stream_s": round(self.stream_s, 3),
            "wall_s": round(self.wall_s, 3),
            "compute_s": round(self.compute_s, 3),
            "perception_s": {k: round(v, 3) for k, v in self.perception_s.items()},
            "interrupted": self.interrupted,
            "memory": self.store.describe(),
            "ingest": self.ingest.as_dict() if self.ingest else None,
        }


class _Interruptible:
    """Iterate until the source ends or Ctrl-C arrives while waiting for a frame."""

    def __init__(self, frames: Iterable[Frame]) -> None:
        self._it = iter(frames)
        self.interrupted = False

    def __iter__(self) -> _Interruptible:
        return self

    def __next__(self) -> Frame:
        try:
            return next(self._it)
        except KeyboardInterrupt:
            self.interrupted = True
            raise StopIteration from None


def run_frames(
    frames: Iterable[Frame],
    policy: Policy,
    perceiver: Perceiver,
    max_items: int | None = None,
    max_bytes: int | None = None,
    record_features: bool = False,
    log_decisions: bool = False,
    progress: int = 0,
) -> RunResult:
    """Feed ``frames`` through ``policy`` into a new :class:`MemoryStore`.

    Ctrl-C ends the stream, not the run: what was remembered so far is returned, so an
    endless camera can still be asked questions.
    """
    store = MemoryStore(policy, max_items=max_items, max_bytes=max_bytes)
    needs = policy.needs
    t_wall = time.perf_counter()
    n = 0
    last_t = 0.0
    decisions: list[dict[str, object]] = []
    records: list[FeatureRecord] = []
    stream = _Interruptible(frames)
    for frame in stream:
        n += 1
        last_t = frame.t
        cand = Candidate(frame_index=frame.index, t=frame.t)
        cand.motion = perceiver.motion(frame)
        if "embedding" in needs or record_features:
            e0 = perceiver.cost_s["embed"]
            cand.embedding = perceiver.embed(frame)
            embed_s = perceiver.cost_s["embed"] - e0
        if "detections" in needs or record_features:
            d0 = perceiver.cost_s["detect"]
            cand.detections = perceiver.detect(frame)
            detect_s = perceiver.cost_s["detect"] - d0
        keep, reason = store.wants(cand)
        if keep:
            if cand.embedding is None:
                cand.embedding = perceiver.embed(frame)
            if cand.detections is None:
                cand.detections = perceiver.detect(frame)
            if cand.novelty is None:
                cand.novelty = store.novelty(cand.embedding)
            evicted = store.add(make_item(cand, perceiver.thumbnail(frame), reason))
        else:
            evicted = []
        if log_decisions:
            decisions.append(
                {
                    "frame_index": frame.index,
                    "t": round(frame.t, 3),
                    "kept": keep,
                    "reason": reason,
                    "evicted": [round(e.t, 3) for e in evicted],
                }
            )
        if record_features:
            assert cand.embedding is not None and cand.detections is not None
            records.append(
                FeatureRecord(
                    frame_index=frame.index,
                    t=frame.t,
                    embedding=cand.embedding.astype(np.float16),
                    detections=cand.detections,
                    motion=cand.motion or 0.0,
                    thumbnail=perceiver.thumbnail(frame),
                    embed_s=embed_s,
                    detect_s=detect_s,
                )
            )
        if progress and n % progress == 0:
            print(
                f"  t={frame.t:7.1f}s frames={n} kept={len(store)} "
                f"evicted={store.stats.evicted} bytes={store.nbytes}",
                flush=True,
            )
    return RunResult(
        store=store,
        frames_seen=n,
        stream_s=last_t,
        wall_s=time.perf_counter() - t_wall,
        perception_s=dict(perceiver.cost_s),
        decisions=decisions,
        features=FeatureCache(records, {}) if record_features else None,
        interrupted=stream.interrupted,
    )


def run_source(
    source: str | int,
    policy: Policy,
    fps: float = 2.0,
    max_items: int | None = None,
    max_bytes: int | None = None,
    max_frames: int | None = None,
    max_queue: int = 8,
    realtime: bool | None = None,
    perceiver: Perceiver | None = None,
    record_features: bool = False,
    log_decisions: bool = False,
    progress: int = 0,
    reconnect_s: float = 300.0,
) -> RunResult:
    """Open ``source`` with :class:`FrameSource` and run it."""
    perceiver = perceiver or LivePerceiver()
    if isinstance(perceiver, LivePerceiver):
        perceiver.warm_up()
    src = FrameSource(
        source,
        target_fps=fps,
        max_queue=max_queue,
        realtime=realtime,
        max_frames=max_frames,
        reconnect_s=reconnect_s,
    )
    with src:
        result = run_frames(
            src,
            policy,
            perceiver,
            max_items=max_items,
            max_bytes=max_bytes,
            record_features=record_features,
            log_decisions=log_decisions,
            progress=progress,
        )
    result.ingest = src.stats
    if result.features is not None:
        result.features.meta = {"source": str(source), "fps": fps, "ingest": src.stats.as_dict()}
    return result
