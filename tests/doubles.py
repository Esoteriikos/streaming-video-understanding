"""Test doubles for the pure logic: a perceiver and a text encoder with no models.

Frames belong to named clusters. Every frame in a cluster gets an embedding near that
cluster's centre, so scene-change and novelty behave as they would on real footage, and the
fake text encoder maps a word to the same centre, so retrieval by text works too.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from svu.ingest import Frame
from svu.memory import Detection

DIM = 32


def centre(name: str) -> np.ndarray:
    v = np.random.default_rng(zlib.crc32(name.encode())).normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def near(name: str, seed: int, noise: float = 0.05) -> np.ndarray:
    v = centre(name) + noise * np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


@dataclass
class Scene:
    """Frames ``start`` to ``end`` (inclusive) show ``name`` with ``labels`` and ``motion``."""

    name: str
    start: int
    end: int
    labels: tuple[str, ...] = ()
    motion: float = 0.05


@dataclass
class FakePerceiver:
    scenes: list[Scene]
    embed_cost: float = 0.010
    detect_cost: float = 0.020
    cost_s: dict[str, float] = field(
        default_factory=lambda: {"motion": 0.0, "embed": 0.0, "detect": 0.0, "thumb": 0.0}
    )
    calls: dict[str, int] = field(default_factory=lambda: {"embed": 0, "detect": 0})

    def scene(self, index: int) -> Scene:
        for s in self.scenes:
            if s.start <= index <= s.end:
                return s
        raise KeyError(index)

    def motion(self, frame: Frame) -> float:
        s = self.scene(frame.index)
        return 1.0 if frame.index == s.start else s.motion

    def embed(self, frame: Frame) -> np.ndarray:
        self.cost_s["embed"] += self.embed_cost
        self.calls["embed"] += 1
        return near(self.scene(frame.index).name, frame.index)

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        self.cost_s["detect"] += self.detect_cost
        self.calls["detect"] += 1
        return tuple(
            Detection(lb, 0.9, (0.0, 0.0, 10.0, 10.0)) for lb in self.scene(frame.index).labels
        )

    def thumbnail(self, frame: Frame) -> bytes:
        return b"\xff\xd8" + bytes([frame.index % 256]) * 100


class FakeTextEncoder:
    """``embed_text`` returns the centre of the first scene name found in the text."""

    def __init__(self, names: list[str]) -> None:
        self.names = names

    def embed_text(self, text: str) -> np.ndarray:
        low = text.lower()
        for n in self.names:
            if n in low:
                return centre(n)
        return centre("nothing")


def frames(n: int, fps: float = 2.0) -> list[Frame]:
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    return [Frame(index=i, t=i / fps, image=empty) for i in range(n)]
