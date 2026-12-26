"""Answer questions over a memory, always citing the frame timestamps used.

Three question types are understood, matching ``data/questions.json``:

- ``when``: "When does a boat first appear?" Needs ``label`` (a COCO class) and/or ``query``
  (text for CLIP). The answer is a timestamp.
- ``exists``: "Is there a dog in the video?" Needs ``label``. The answer is yes or no.
- ``objects_at``: "What is visible at 3:20?" Needs ``t``. The answer is a set of labels.

The answerer sends the retrieved items to an OpenAI-compatible chat endpoint (vLLM by
default on ``http://localhost:8000/v1``) and parses the timestamps the model cites. It can
phrase the answer but cannot cite a frame that was not retrieved: every piece of evidence
is a remembered frame with its timestamp.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from svu.memory import MemoryItem, MemoryStore
from svu.perception import COCO_LABELS, ClipEncoder


@dataclass
class Question:
    id: str
    text: str
    type: str = "free"  # when | exists | objects_at | free
    label: str | None = None
    query: str | None = None
    t: float | None = None
    clip: str | None = None
    answer: object = None  # ground truth for evaluation
    window: list[float] | None = None
    windows: list[list[float]] | None = None

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> Question:
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)  # type: ignore[arg-type]

    @classmethod
    def free(cls, text: str) -> Question:
        """Guess the type of a free-form question from its words."""
        low = text.lower()
        label = None
        for lb in sorted(COCO_LABELS, key=len, reverse=True):
            if re.search(rf"\b{lb.replace('_', ' ')}s?\b", low) or re.search(rf"\b{lb}s?\b", low):
                label = lb
                break
        m = re.search(r"at\s+(\d+):(\d\d)|at\s+t\s*=\s*([\d.]+)|at\s+([\d.]+)\s*s", low)
        if m and low.startswith(("what", "which")):
            if m.group(1):
                t = int(m.group(1)) * 60 + int(m.group(2))
            else:
                t = float(m.group(3) or m.group(4))
            return cls(id="free", text=text, type="objects_at", t=float(t))
        if low.startswith(("is there", "are there", "does", "do ", "was there", "were there")):
            return cls(id="free", text=text, type="exists", label=label, query=text)
        if low.startswith("when") or "first" in low or "moment" in low:
            return cls(id="free", text=text, type="when", label=label, query=text)
        return cls(id="free", text=text, type="when", label=None, query=text)


@dataclass
class Evidence:
    t: float
    frame_index: int
    why: str
    similarity: float | None = None
    labels: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "t": round(self.t, 2),
            "frame_index": self.frame_index,
            "why": self.why,
            "similarity": None if self.similarity is None else round(self.similarity, 4),
            "labels": self.labels,
        }


@dataclass
class Answer:
    question: Question
    text: str
    evidence: list[Evidence]
    value: object = None  # typed answer: float t, bool, or list[str]
    answerer: str = "openai"

    @property
    def timestamps(self) -> list[float]:
        return [e.t for e in self.evidence]

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.question.id,
            "question": self.question.text,
            "type": self.question.type,
            "answer": self.text,
            "value": self.value,
            "evidence": [e.as_dict() for e in self.evidence],
            "answerer": self.answerer,
        }


def _ev(item: MemoryItem, why: str, sim: float | None = None) -> Evidence:
    return Evidence(item.t, item.frame_index, why, sim, sorted(item.labels))


class Retriever:
    """CLIP text to memory retrieval plus label and time lookups."""

    def __init__(self, store: MemoryStore, clip: ClipEncoder | None) -> None:
        self.store = store
        self.clip = clip
        self._text_cache: dict[str, np.ndarray] = {}

    def text_embedding(self, text: str) -> np.ndarray | None:
        if self.clip is None:
            return None
        if text not in self._text_cache:
            self._text_cache[text] = self.clip.embed_text(text)
        return self._text_cache[text]

    def by_text(self, text: str, k: int = 5) -> list[tuple[MemoryItem, float]]:
        q = self.text_embedding(text)
        if q is None or not self.store.items:
            return []
        sims = self.store.similarities(q)
        order = np.argsort(-sims)[:k]
        return [(self.store.items[i], float(sims[i])) for i in order]

    def by_label(self, label: str, min_score: float = 0.3) -> list[MemoryItem]:
        return sorted(
            (
                i
                for i in self.store.items
                if any(d.label == label and d.score >= min_score for d in i.detections)
            ),
            key=lambda i: i.t,
        )

    def at_time(self, t: float) -> MemoryItem | None:
        return self.store.nearest_in_time(t)


class OpenAIAnswerer:
    """Chat completion against an OpenAI-compatible endpoint such as vLLM."""

    name = "openai"
    _cite = re.compile(r"\bt\s*=\s*(\d+(?:\.\d+)?)")

    def __init__(
        self,
        retriever: Retriever,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        k: int = 8,
        timeout: float = 120.0,
    ) -> None:
        self.r = retriever
        self.base_url = (
            base_url or os.environ.get("SVU_OPENAI_BASE_URL", "http://localhost:8000/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("SVU_OPENAI_MODEL", "default")
        self.api_key = api_key or os.environ.get("SVU_OPENAI_API_KEY", "none")
        self.k = k
        self.timeout = timeout

    def context(self, q: Question) -> list[MemoryItem]:
        items: dict[int, MemoryItem] = {}
        for item, _ in self.r.by_text(q.query or q.text, self.k):
            items[item.frame_index] = item
        if q.label:
            # Both ends, so "first" and "last" questions can each be supported.
            hits = self.r.by_label(q.label)
            for item in hits[:3] + hits[-3:]:
                items[item.frame_index] = item
        if q.t is not None:
            near = self.r.at_time(q.t)
            if near is not None:
                items[near.frame_index] = near
        return sorted(items.values(), key=lambda i: i.t)

    def answer(self, q: Question) -> Answer:
        items = self.context(q)
        if not items:
            return Answer(q, "Unknown: memory is empty.", [], None, self.name)
        qemb = self.r.text_embedding(q.query or q.text)
        lines = []
        for it in items:
            sim = (
                float(np.dot(it.embedding.astype(np.float32), qemb))
                if (qemb is not None and it.embedding is not None)
                else None
            )
            counts: dict[str, int] = {}
            for d in it.detections:
                counts[d.label] = counts.get(d.label, 0) + 1
            objs = (
                ", ".join(f"{k}x{v}" if v > 1 else k for k, v in sorted(counts.items())) or "none"
            )
            sim_s = f", similarity {sim:.3f}" if sim is not None else ""
            lines.append(f"[t={it.t:.1f}s] objects: {objs}{sim_s}")
        system = (
            "You answer questions about a video using only the remembered frames listed. "
            "Each frame has a timestamp, the objects a detector found, and a similarity to the "
            "question. Answer in one or two sentences. Cite every timestamp you rely on exactly "
            "as written, like [t=12.5s], with the best one first. For yes/no questions start "
            "with Yes or No. If a question asks when something first or last appears, use the "
            "earliest or latest frame that lists that object. If it asks when an event happens, "
            "use the frame with the highest similarity. If the frames do not support an answer, "
            "say so."
        )
        user = "Remembered frames:\n" + "\n".join(lines) + f"\n\nQuestion: {q.text}"
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
                "max_tokens": 200,
            }
        ).encode()
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            text = json.load(resp)["choices"][0]["message"]["content"].strip()
        by_t = {round(it.t, 1): it for it in items}
        cited: list[Evidence] = []
        for m in self._cite.finditer(text):
            it = by_t.get(round(float(m.group(1)), 1))
            if it is not None and all(e.frame_index != it.frame_index for e in cited):
                cited.append(_ev(it, "cited by the language model"))
        value = self._parse_value(q, text, cited)
        return Answer(q, text, cited, value, self.name)

    def _parse_value(self, q: Question, text: str, cited: list[Evidence]) -> object:
        low = text.lower().strip()
        if q.type == "exists":
            return low.startswith("yes")
        if q.type == "objects_at":
            return sorted(
                {
                    lb
                    for lb in COCO_LABELS
                    if re.search(rf"\b{lb.replace('_', ' ')}s?\b|\b{lb}s?\b", low)
                }
            )
        return cited[0].t if cited else None
