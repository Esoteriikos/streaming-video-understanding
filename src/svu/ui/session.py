"""One stream, remembered by every policy at once, ready to be searched and asked.

All policies see the same frames with the same model outputs, so what differs between them
is only what they kept. Both models run on every sampled frame here, which `svu run` avoids.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from svu.evaluate import in_windows
from svu.ingest import Frame, FrameSource
from svu.memory import Candidate, MemoryStore, make_policy
from svu.pipeline import Perceiver, make_item
from svu.qa import OpenAIAnswerer, Question, Retriever

POLICIES = {
    "uniform": "every k-th frame, k doubles when full",
    "coverage": "drops what its neighbours can replace",
    "importance": "keeps motion and novelty",
    "new_class": "keeps newly seen object classes, drops the oldest",
    "scene_change": "keeps changes of view, drops the oldest",
    "every_n": "every 5th frame, drops the oldest",
}
SKIPPED, FORGOTTEN, IN_MEMORY = "0", "1", "2"
LOG = 20_000  # sampled frames whose fate is remembered for the timeline


class Encoder(Protocol):
    def embed_text(self, text: str) -> np.ndarray: ...


class Stills:
    """Single frames read from the video file, for pictures that memory does not hold."""

    def __init__(self, path: Path, keep: int = 256) -> None:
        self._cap = cv2.VideoCapture(str(path))
        self._lock = threading.Lock()
        self._keep = keep
        self._seen: OrderedDict[int, bytes] = OrderedDict()

    def jpeg(self, index: int) -> bytes | None:
        with self._lock:
            if index in self._seen:
                self._seen.move_to_end(index)
                return self._seen[index]
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self._cap.read()
            if not ok:
                return None
            data = jpeg(image, 320)
            self._seen[index] = data
            while len(self._seen) > self._keep:
                self._seen.popitem(last=False)
            return data


def jpeg(image: np.ndarray, width: int) -> bytes:
    h, w = image.shape[:2]
    if w > width:
        image = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("cannot encode a JPEG")
    return data.tobytes()


class Model:
    """The answering model's endpoint, and whether anything answers there."""

    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        probe = OpenAIAnswerer(None, base_url=base_url, model=model)  # type: ignore[arg-type]
        self.base_url = probe.base_url
        self.name = probe.model
        self.connected: bool | None = None  # not known yet
        self._key = probe.api_key

    def check(self) -> bool:
        req = urllib.request.Request(
            self.base_url + "/models", headers={"Authorization": f"Bearer {self._key}"}
        )
        try:
            with urllib.request.urlopen(req, timeout=3.0) as r:  # noqa: S310
                served = [str(m["id"]) for m in json.load(r)["data"]]
        except (OSError, ValueError, KeyError, TypeError):
            self.connected = False
            return False
        if self.name == "default" and served:
            self.name = served[0]
        self.connected = True
        return True

    def watch(self, every_s: float = 10.0) -> None:
        def loop() -> None:
            while True:
                self.check()
                time.sleep(every_s)

        threading.Thread(target=loop, daemon=True, name="svu-ui-model").start()


@dataclass
class Session:
    name: str
    kind: str  # file | live | recorded
    encoder: Encoder | None
    model: Model
    max_items: int | None = 100
    max_bytes: int | None = None
    duration_s: float | None = None
    media: Path | None = None
    known: list[Question] = field(default_factory=list)  # questions with labelled moments
    note: str = ""

    def __post_init__(self) -> None:
        self.stores = {
            p: MemoryStore(make_policy(p), max_items=self.max_items, max_bytes=self.max_bytes)
            for p in POLICIES
        }
        self.status = "starting"  # starting | running | finished | failed
        self.error = ""
        self.source: FrameSource | None = None
        self.now = 0.0
        self._frames: OrderedDict[int, float] = OrderedDict()
        self._fate: dict[str, dict[int, tuple[str, str]]] = {p: {} for p in POLICIES}
        self._last: Frame | None = None
        # Pictures behind recent questions, which a live stream may have forgotten since.
        self._evidence: deque[dict[int, bytes]] = deque(maxlen=16)
        self._lock = threading.RLock()
        self._stills = Stills(self.media) if self.media else None

    # -- filling the memories ------------------------------------------------------------
    def offer(self, frame: Frame, perceiver: Perceiver) -> None:
        motion = perceiver.motion(frame)
        embedding = perceiver.embed(frame)
        detections = perceiver.detect(frame)
        thumbnail = perceiver.thumbnail(frame)
        with self._lock:
            self.now = frame.t
            self._last = frame
            self._frames[frame.index] = frame.t
            for name, store in self.stores.items():
                fate = self._fate[name]
                cand = Candidate(
                    frame.index,
                    frame.t,
                    embedding=embedding,
                    detections=detections,
                    motion=motion,
                )
                keep, reason = store.wants(cand)
                if not keep:
                    fate[frame.index] = (SKIPPED, reason)
                    continue
                fate[frame.index] = (IN_MEMORY, reason)
                for ev in store.add(make_item(cand, thumbnail, reason)):
                    fate[ev.frame_index] = (FORGOTTEN, f"at {ev.at_t:.1f} s, {ev.reason}")
            self._trim()

    def _trim(self) -> None:
        """Drop the oldest frame that no policy remembers once the log is full."""
        while len(self._frames) > LOG:
            old = next(
                (i for i in self._frames if all(f[i][0] != IN_MEMORY for f in self._fate.values())),
                None,
            )
            if old is None:
                return
            del self._frames[old]
            for f in self._fate.values():
                del f[old]

    def run(self, frames: Iterable[Frame], perceiver: Perceiver) -> None:
        self.status = "running"
        try:
            for frame in frames:
                self.offer(frame, perceiver)
        except Exception as e:  # noqa: BLE001 - shown on the page
            self.status, self.error = "failed", f"{type(e).__name__}: {e}"
        else:
            lost = self.source is not None and self.source.stats.ended == "connection_lost"
            self.status = "failed" if lost else "finished"
            self.error = "The connection was lost and did not come back." if lost else ""

    def start(self, frames: Iterable[Frame], perceiver: Perceiver) -> threading.Thread:
        t = threading.Thread(target=self.run, args=(frames, perceiver), daemon=True)
        t.start()
        return t

    # -- what the page shows -------------------------------------------------------------
    def state(self) -> dict[str, object]:
        ingest = self.source.stats if self.source is not None else None
        with self._lock:
            return {
                "name": self.name,
                "kind": self.kind,
                "note": self.note,
                "status": self.status,
                "seen": self._last is not None,
                "error": self.error,
                "now": round(self.now, 2),
                "duration": self.duration_s,
                "media": self.media is not None,
                "max_items": self.max_items,
                "max_bytes": self.max_bytes,
                "sampled": ingest.frames_sampled if ingest else len(self._frames),
                "dropped": ingest.frames_dropped if ingest else None,
                "reconnects": ingest.reconnects if ingest else None,
                "outage_s": round(ingest.outage_s, 1) if ingest else None,
                "model": {"connected": self.model.connected, "name": self.model.name},
                "questions": [q.text for q in self.known],
                "policies": [
                    {
                        "name": p,
                        "about": POLICIES[p],
                        "items": len(s),
                        "bytes": s.nbytes,
                        "forgotten": s.stats.evicted,
                        "skipped": s.stats.rejected,
                    }
                    for p, s in self.stores.items()
                ],
            }

    def timeline(self) -> dict[str, object]:
        """Sampled frames as ``[index, seconds]`` and, per policy, one digit per frame."""
        with self._lock:
            return {
                "frames": [[i, round(t, 2)] for i, t in self._frames.items()],
                "fate": {p: "".join(f[i][0] for i in self._frames) for p, f in self._fate.items()},
            }

    def frame(self, policy: str, index: int) -> dict[str, object] | None:
        with self._lock:
            if index not in self._frames:
                return None
            fate, why = self._fate[policy][index]
            item = next((i for i in self.stores[policy].items if i.frame_index == index), None)
            return {
                "index": index,
                "t": round(self._frames[index], 2),
                "fate": fate,
                "why": why,
                "labels": sorted(item.labels) if item else None,
            }

    def picture(self, policy: str, index: int) -> bytes | None:
        """The remembered thumbnail, or the frame from the film, or nothing."""
        with self._lock:
            known = index in self._frames
            shown = next((e[index] for e in reversed(self._evidence) if index in e), b"")
            item = next((i for i in self.stores[policy].items if i.frame_index == index), None)
        if item is not None and item.thumbnail[:2] == b"\xff\xd8":
            return item.thumbnail
        if shown[:2] == b"\xff\xd8":
            return shown
        return self._stills.jpeg(index) if self._stills is not None and known else None

    def latest(self) -> bytes | None:
        with self._lock:
            last = self._last
        return jpeg(last.image, 960) if last is not None and last.image.size else None

    # -- questions -----------------------------------------------------------------------
    def question(self, text: str) -> Question:
        text = text.strip()
        for q in self.known:
            if q.text.casefold() == text.casefold():
                return q
        return Question.free(text)

    def _encoder_for(self, q: Question) -> Encoder | None:
        if hasattr(self.encoder, "__contains__") and (q.query or q.text) not in self.encoder:
            return None
        return self.encoder

    def _snapshot(self, policy: str) -> MemoryStore:
        with self._lock:
            copy = MemoryStore(self.stores[policy].policy)
            copy.items = list(self.stores[policy].items)
        return copy

    def search(self, text: str) -> dict[str, object]:
        """What each policy's memory offers for the question, closest first. No model involved."""
        q = self.question(text)
        encoder = self._encoder_for(q)
        found: dict[str, list[dict[str, object]]] = {}
        pictures: dict[int, bytes] = {}
        for policy in self.stores:
            r = Retriever(self._snapshot(policy), encoder)  # type: ignore[arg-type]
            target = r.text_embedding(q.query or q.text)
            near = r.at_time(q.t) if q.t is not None else None
            labelled = {i.frame_index for i in r.by_label(q.label)} if q.label else set()
            rows = []
            for item in OpenAIAnswerer(r).context(q):
                pictures[item.frame_index] = item.thumbnail
                sim = None
                if target is not None and item.embedding is not None:
                    sim = round(float(item.embedding.astype(np.float32) @ target), 3)
                why = []
                if near is not None and item.frame_index == near.frame_index:
                    why.append("nearest to the time asked")
                if item.frame_index in labelled:
                    why.append(f"detector saw {str(q.label).replace('_', ' ')}")
                rows.append(
                    {
                        "index": item.frame_index,
                        "t": round(item.t, 2),
                        "similarity": sim,
                        "labels": sorted(item.labels),
                        "why": why or ["looks like the question"],
                        "moment": in_windows(item.t, q.windows),
                    }
                )
            rows.sort(key=lambda x: (-(x["similarity"] or 0.0), x["t"]))
            found[policy] = rows
        with self._lock:
            self._evidence.append(pictures)
        return {
            "question": q.text,
            "at": round(self.now, 2),
            "by_content": encoder is not None,
            "moments": q.windows or [],
            "found": found,
        }

    def answer(self, text: str, policy: str) -> dict[str, object]:
        """The model's answer. ``text`` is ``None`` when there is no model to give one."""
        q = self.question(text)
        if not (self.model.connected or self.model.check()):
            return {"text": None, "why": "No answering model is connected."}
        r = Retriever(self._snapshot(policy), self._encoder_for(q))  # type: ignore[arg-type]
        a = OpenAIAnswerer(r, base_url=self.model.base_url, model=self.model.name)
        context = a.context(q)
        with self._lock:
            self._evidence.append({i.frame_index: i.thumbnail for i in context})
        if not context:
            return {"text": None, "why": "No remembered frame matches, so nothing was asked."}
        try:
            got = a.answer(q)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            self.model.check()
            return {"text": None, "why": f"The answering model failed: {e}"}
        cited = [
            {"index": e.frame_index, "t": round(e.t, 2), "labels": e.labels} for e in got.evidence
        ]
        return {"text": got.text, "cited": cited}
