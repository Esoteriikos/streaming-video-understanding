"""A small film, a page over it, and an answering endpoint, for the tests of ``svu ui``."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from svu.ingest import Frame, FrameSource
from svu.perception import thumbnail_jpeg
from svu.qa import Question
from svu.ui.server import make_server
from svu.ui.session import Model, Session
from tests.doubles import FakePerceiver, FakeTextEncoder, Scene

FPS = 10
SCENES = [
    Scene("street", 0, 149, ("car",)),
    Scene("dog", 150, 179, ("dog",)),
    Scene("garden", 180, 299, ("person",)),
]
COLOURS = {"street": (90, 90, 90), "dog": (40, 90, 200), "garden": (60, 160, 60)}
NOWHERE = "http://127.0.0.1:9/v1"


class ScenePerceiver(FakePerceiver):
    def thumbnail(self, frame: Frame) -> bytes:
        return thumbnail_jpeg(frame.image)


def film(path: Path) -> Path:
    """30 s of WebM, which every browser can play, with the time written on each frame."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), FPS, (320, 240))
    assert out.isOpened()
    for i in range(300):
        name = next(s.name for s in SCENES if s.start <= i <= s.end)
        image = np.full((240, 320, 3), COLOURS[name], np.uint8)
        cv2.putText(image, f"{name} {i / FPS:.1f}", (20, 130), 0, 1, (255, 255, 255), 2)
        out.write(image)
    out.release()
    return path


def session(path: Path, url: str = NOWHERE, live: bool = False, wait: bool = True) -> Session:
    s = Session(
        name=path.name,
        kind="live" if live else "file",
        encoder=FakeTextEncoder([x.name for x in SCENES]),
        model=Model(url, None),
        max_items=10,
        max_bytes=200_000,
        duration_s=None if live else 30.0,
        media=None if live else path,
        known=[Question("d", "When is the dog there?", "when", "dog", "dog", windows=[[15, 18]])],
    )
    s.model.connected = None if url != NOWHERE else False
    s.source = FrameSource(str(path), target_fps=2.0, realtime=live)
    thread = s.start(s.source, ScenePerceiver(SCENES))
    if wait:
        thread.join(timeout=30)
        assert s.status == "finished", s.error
    return s


@contextmanager
def serving(s: Session) -> Iterator[str]:
    server = make_server(s)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        if s.source is not None:
            s.source.stop()


@contextmanager
def answering(reply: str) -> Iterator[tuple[str, list[dict]]]:
    """An OpenAI-compatible endpoint that always says ``reply`` and records what it was sent."""
    sent: list[dict] = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _json(self, value: object) -> None:
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            self._json({"data": [{"id": "test-model"}]})

        def do_POST(self) -> None:  # noqa: N802
            sent.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._json({"choices": [{"message": {"content": reply}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", sent
    finally:
        server.shutdown()
        server.server_close()
