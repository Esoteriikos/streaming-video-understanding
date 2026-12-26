"""A budgeted memory of frames and the policies that decide what to keep.

Each :class:`MemoryItem` holds what the system knows about one sampled frame: its CLIP
embedding, its detections, a small JPEG thumbnail and the scores that led to keeping it.
The store enforces an item budget and a byte budget. A :class:`Policy` decides whether a
new frame is admitted and, when the store is over budget, which item is evicted first.
Every eviction is logged with its reason.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

Need = Literal["embedding", "detections", "motion"]


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the source frame

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "box": [round(v, 1) for v in self.box],
        }


@dataclass
class MemoryItem:
    frame_index: int
    t: float
    embedding: np.ndarray | None  # float16, unit norm
    detections: tuple[Detection, ...]
    thumbnail: bytes
    motion: float = 0.0
    novelty: float = 0.0
    importance: float = 0.0
    reason: str = ""

    @property
    def labels(self) -> frozenset[str]:
        return frozenset(d.label for d in self.detections)

    def nbytes(self) -> int:
        n = len(self.thumbnail) + 8 * 6
        if self.embedding is not None:
            n += self.embedding.nbytes
        n += sum(len(d.label) + 4 + 16 for d in self.detections)
        return n

    def as_dict(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "t": round(self.t, 3),
            "labels": sorted(self.labels),
            "n_detections": len(self.detections),
            "motion": round(self.motion, 4),
            "novelty": round(self.novelty, 4),
            "importance": round(self.importance, 4),
            "reason": self.reason,
            "bytes": self.nbytes(),
        }


@dataclass(frozen=True)
class Eviction:
    frame_index: int
    t: float
    at_t: float  # stream time when evicted
    reason: str
    importance: float
    labels: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__, labels=list(self.labels))


@dataclass
class Candidate:
    """What the pipeline knows about the incoming frame when the policy is asked."""

    frame_index: int
    t: float
    embedding: np.ndarray | None = None  # float32 unit norm
    detections: tuple[Detection, ...] | None = None
    motion: float | None = None
    novelty: float | None = None


class Policy:
    """Base class. ``needs`` lists what must be computed before :meth:`admit`."""

    name = "base"
    needs: frozenset[Need] = frozenset()

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        raise NotImplementedError

    def evict_key(self, item: MemoryItem) -> float:
        """Lower key is evicted first. Default: oldest first."""
        return item.t

    def victim(self, store: MemoryStore) -> tuple[int, float]:
        """Index into ``store.items`` of the item to evict, and its key."""
        keys = [self.evict_key(i) for i in store.items]
        k = min(range(len(keys)), key=keys.__getitem__)
        return k, keys[k]

    def describe(self) -> dict[str, object]:
        return {"name": self.name}


class KeepAll(Policy):
    name = "keep_all"

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        return True, "keep_all"


class EveryN(Policy):
    name = "every_n"

    def __init__(self, n: int = 5) -> None:
        self.n = max(1, n)
        self._seen = 0

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        keep = self._seen % self.n == 0
        self._seen += 1
        return keep, f"every_{self.n}"

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "n": self.n}


class SceneChange(Policy):
    """Keep a frame whose embedding is at least ``threshold`` (cosine distance) from the
    last kept frame. The first frame is always kept."""

    name = "scene_change"
    needs = frozenset({"embedding"})

    def __init__(self, threshold: float = 0.15) -> None:
        self.threshold = threshold
        self._last: np.ndarray | None = None

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        assert cand.embedding is not None
        if self._last is None:
            self._last = cand.embedding
            return True, "first_frame"
        dist = 1.0 - float(np.dot(self._last, cand.embedding))
        if dist >= self.threshold:
            self._last = cand.embedding
            return True, f"scene_change d={dist:.3f}"
        return False, f"same_scene d={dist:.3f}"

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "threshold": self.threshold}


class NewClass(Policy):
    """Keep a frame when the detector reports a class not seen in the last ``cooldown_s``
    seconds. Evicts the oldest frame, like every policy that has no score."""

    name = "new_class"
    needs = frozenset({"detections"})

    def __init__(self, cooldown_s: float = 30.0, min_score: float = 0.3) -> None:
        self.cooldown_s = cooldown_s
        self.min_score = min_score
        self._last_seen: dict[str, float] = {}

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        assert cand.detections is not None
        fresh = []
        for d in cand.detections:
            if d.score < self.min_score:
                continue
            last = self._last_seen.get(d.label)
            if last is None or cand.t - last >= self.cooldown_s:
                fresh.append(d.label)
            self._last_seen[d.label] = cand.t
        if not store.items:
            return True, "first_frame"
        if fresh:
            return True, "new_class " + ",".join(sorted(set(fresh)))
        return False, "no_new_class"

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "cooldown_s": self.cooldown_s, "min_score": self.min_score}


class Importance(Policy):
    """Keep by ``motion + novelty`` against a threshold; evict the least important.

    ``motion`` is the mean absolute difference from the previous sampled frame (0..1).
    ``novelty`` is one minus the highest cosine similarity to anything in memory (0..2).
    Both are free in the sense of needing no training.
    """

    name = "importance"
    needs = frozenset({"embedding", "motion"})

    def __init__(self, threshold: float = 0.25, w_motion: float = 1.0, w_novelty: float = 1.0):
        self.threshold = threshold
        self.w_motion = w_motion
        self.w_novelty = w_novelty

    def score(self, motion: float, novelty: float) -> float:
        return self.w_motion * motion + self.w_novelty * novelty

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        assert cand.motion is not None and cand.novelty is not None
        s = self.score(cand.motion, cand.novelty)
        if not store.items:
            return True, "first_frame"
        if s >= self.threshold:
            return True, f"important s={s:.3f}"
        # When memory is full, still admit if more important than the least important.
        if store.is_full() and store.items and s > min(i.importance for i in store.items):
            return True, f"displaces s={s:.3f}"
        return False, f"unimportant s={s:.3f}"

    def evict_key(self, item: MemoryItem) -> float:
        return item.importance

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "w_motion": self.w_motion,
            "w_novelty": self.w_novelty,
        }


class Coverage(Policy):
    """Evict the frame whose neighbours can best stand in for it.

    A remembered frame stands for the stretch of stream between its two neighbours in
    memory. Dropping it loses ``span * (floor + change)``: the length of that stretch in
    seconds, times how badly the nearer-looking neighbour would replace it (cosine distance
    of the embeddings). ``floor`` is the change assumed even when nothing seems to change,
    so a long still stretch keeps some frames.

    A full memory admits a frame only if it is worth more than the cheapest one there. That
    bar rises as the stream gets longer, so the detector, which runs on admitted frames
    only, is called less and less often.

    The other arguments switch single parts off or on for the ablation. ``label_weight``
    makes a frame with the earliest or latest remembered sighting of an object class count
    ``1 + label_weight`` times. It did not help and is off.
    """

    name = "coverage"
    needs = frozenset({"embedding"})

    def __init__(
        self,
        floor: float = 0.05,
        label_weight: float = 0.0,
        use_time: bool = True,
        use_change: bool = True,
        use_gate: bool = True,
        min_score: float = 0.3,
    ) -> None:
        self.floor = floor
        self.label_weight = label_weight
        self.use_time = use_time
        self.use_change = use_change
        self.use_gate = use_gate
        self.min_score = min_score
        self._last_offered = 0.0

    def _value(self, span: np.ndarray, change: np.ndarray) -> np.ndarray:
        value = np.ones_like(span)
        if self.use_time:
            value = value * span
        if self.use_change:
            value = value * (self.floor + change)
        return value

    def values(self, store: MemoryStore) -> np.ndarray:
        """What is lost by dropping each item, in the order of ``store.items``."""
        t = np.array([i.t for i in store.items], dtype=np.float64)
        now = max(self._last_offered, t[-1])
        span = np.append(t[1:], now) - np.insert(t[:-1], 0, 0.0)
        m = store.embedding_matrix()
        assert m is not None
        step = 1.0 - np.einsum("ij,ij->i", m[1:], m[:-1])  # change between neighbours
        change = np.minimum(np.append(step, np.inf), np.insert(step, 0, np.inf))
        change = np.where(np.isfinite(change), np.maximum(change, 0.0), 1.0)
        value = self._value(span, change)
        if self.label_weight:
            value[sorted(self._sightings(store))] *= 1.0 + self.label_weight
        return value

    def _sightings(self, store: MemoryStore) -> set[int]:
        first: dict[str, int] = {}
        last: dict[str, int] = {}
        for k, item in enumerate(store.items):
            for d in item.detections:
                if d.score >= self.min_score:
                    first.setdefault(d.label, k)
                    last[d.label] = k
        return set(first.values()) | set(last.values())

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        assert cand.embedding is not None
        self._last_offered = cand.t
        if not store.items:
            return True, "first_frame"
        if not self.use_gate or not store.is_full():
            return True, "room"
        last = store.items[-1]
        assert last.embedding is not None
        change = max(0.0, 1.0 - float(last.embedding.astype(np.float32) @ cand.embedding))
        value = float(self._value(np.array([cand.t - last.t]), np.array([change]))[0])
        bar = float(self.values(store).min())
        return value > bar, f"{'covers' if value > bar else 'covered'} v={value:.3f} bar={bar:.3f}"

    def victim(self, store: MemoryStore) -> tuple[int, float]:
        # The newest frame was just admitted and has no right-hand neighbour to replace it.
        values = self.values(store)[:-1]
        k = int(values.argmin())
        return k, float(values[k])

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "floor": self.floor,
            "label_weight": self.label_weight,
            "use_time": self.use_time,
            "use_change": self.use_change,
            "use_gate": self.use_gate,
        }


class Uniform(Policy):
    """Spread the budget evenly over the whole stream so far.

    Keeps every ``stride``-th frame. When memory is over budget the stride doubles and the
    frames off the new grid become the first to go. The models run on kept frames only, so
    this is the strongest baseline that never looks at the picture.
    """

    name = "uniform"

    def __init__(self) -> None:
        self.stride = 1
        self._seen = 0
        self._order: dict[int, int] = {}  # frame_index -> position in the offered stream

    def admit(self, cand: Candidate, store: MemoryStore) -> tuple[bool, str]:
        position = self._seen
        self._seen += 1
        keep = position % self.stride == 0
        if keep:
            self._order[cand.frame_index] = position
        return keep, f"every_{self.stride}"

    def victim(self, store: MemoryStore) -> tuple[int, float]:
        while True:
            for k, item in enumerate(store.items):
                if self._order[item.frame_index] % self.stride:
                    del self._order[item.frame_index]
                    return k, float(self.stride)
            self.stride *= 2

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "stride": self.stride}


POLICIES: dict[str, type[Policy]] = {
    p.name: p for p in (KeepAll, EveryN, Uniform, SceneChange, NewClass, Importance, Coverage)
}


def make_policy(name: str, **kwargs: object) -> Policy:
    try:
        cls = POLICIES[name]
    except KeyError as e:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}") from e
    return cls(**kwargs)  # type: ignore[arg-type]


@dataclass
class MemoryStats:
    offered: int = 0
    kept: int = 0
    evicted: int = 0
    rejected: int = 0
    policy_s: float = 0.0

    def as_dict(self) -> dict[str, float | int]:
        return dict(self.__dict__)


class MemoryStore:
    """Items under an item budget and a byte budget. ``None`` means unlimited.

    ``eviction_log`` bounds how many evictions are remembered, so that an endless stream does
    not grow the log for ever. ``stats.evicted`` counts all of them.
    """

    def __init__(
        self,
        policy: Policy,
        max_items: int | None = None,
        max_bytes: int | None = None,
        eviction_log: int = 10_000,
    ) -> None:
        self.policy = policy
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.items: list[MemoryItem] = []
        self.evictions: deque[Eviction] = deque(maxlen=eviction_log)
        self.stats = MemoryStats()
        self._matrix: np.ndarray | None = None  # float32 [n, d], rebuilt lazily
        self._dirty = False

    # -- queries -----------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.items)

    @property
    def nbytes(self) -> int:
        return sum(i.nbytes() for i in self.items)

    def is_full(self) -> bool:
        if self.max_items is not None and len(self.items) >= self.max_items:
            return True
        return self.max_bytes is not None and self.nbytes >= self.max_bytes

    def embedding_matrix(self) -> np.ndarray | None:
        if self._dirty or self._matrix is None:
            embs = [i.embedding for i in self.items if i.embedding is not None]
            self._matrix = np.stack(embs).astype(np.float32) if embs else None
            self._dirty = False
        return self._matrix

    def novelty(self, embedding: np.ndarray) -> float:
        m = self.embedding_matrix()
        if m is None:
            return 1.0
        return float(1.0 - np.max(m @ embedding.astype(np.float32)))

    def similarities(self, embedding: np.ndarray) -> np.ndarray:
        m = self.embedding_matrix()
        if m is None:
            return np.zeros(0, dtype=np.float32)
        return m @ embedding.astype(np.float32)

    def labels_seen(self) -> set[str]:
        out: set[str] = set()
        for i in self.items:
            out |= i.labels
        return out

    # -- updates -----------------------------------------------------------------------
    def wants(self, cand: Candidate) -> tuple[bool, str]:
        """Ask the policy. Fills ``cand.novelty`` if an embedding is present."""
        t0 = time.perf_counter()
        if cand.embedding is not None and cand.novelty is None:
            cand.novelty = self.novelty(cand.embedding)
        keep, reason = self.policy.admit(cand, self)
        self.stats.policy_s += time.perf_counter() - t0
        self.stats.offered += 1
        if not keep:
            self.stats.rejected += 1
        return keep, reason

    def add(self, item: MemoryItem) -> list[Eviction]:
        """Insert ``item`` and evict until within budget. Returns the evictions made."""
        if isinstance(self.policy, Importance):
            item.importance = self.policy.score(item.motion, item.novelty)
        else:
            item.importance = item.motion + item.novelty
        self.items.append(item)
        self._dirty = True
        self.stats.kept += 1
        made: list[Eviction] = []
        while self._over_budget() and len(self.items) > 1:
            made.append(self._evict_one(item.t))
        return made

    def _over_budget(self) -> bool:
        if self.max_items is not None and len(self.items) > self.max_items:
            return True
        return self.max_bytes is not None and self.nbytes > self.max_bytes

    def _evict_one(self, at_t: float) -> Eviction:
        index, key = self.policy.victim(self)
        victim = self.items.pop(index)
        self._dirty = True
        why = (
            "over_item_budget"
            if (self.max_items is not None and len(self.items) >= self.max_items)
            else "over_byte_budget"
        )
        ev = Eviction(
            frame_index=victim.frame_index,
            t=victim.t,
            at_t=at_t,
            reason=f"{why} ({self.policy.name}: {key:.3f})",
            importance=victim.importance,
            labels=tuple(sorted(victim.labels)),
        )
        self.evictions.append(ev)
        self.stats.evicted += 1
        return ev

    def nearest_in_time(self, t: float) -> MemoryItem | None:
        if not self.items:
            return None
        return min(self.items, key=lambda i: abs(i.t - t))

    def describe(self) -> dict[str, object]:
        return {
            "policy": self.policy.describe(),
            "max_items": self.max_items,
            "max_bytes": self.max_bytes,
            "items": len(self.items),
            "bytes": self.nbytes,
            "evictions": self.stats.evicted,
            "stats": self.stats.as_dict(),
        }
