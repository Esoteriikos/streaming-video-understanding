"""Serves the page on 127.0.0.1 with the standard library only."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from svu.ui.session import Model, Session

STATIC = Path(__file__).parent / "static"
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
HOSTS = {"127.0.0.1", "localhost"}
MAX_BODY = 16_384
MAX_QUESTION = 1_000


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    session: Session

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, code: int, body: bytes, kind: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "media-src 'self'; connect-src 'self'; form-action 'none'; base-uri 'none'; "
            "frame-ancestors 'none'",
        )
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: object, code: int = 200) -> None:
        self._send(code, json.dumps(value).encode(), "application/json")

    def _error(self, code: int, text: str) -> None:
        self.close_connection = True  # a refused request may have an unread body
        self._json({"error": text}, code)

    def _local(self) -> bool:
        """Refuse other host names, so that no website can reach the page by DNS rebinding."""
        host = urlsplit("//" + self.headers.get("Host", "")).hostname
        origin = self.headers.get("Origin")
        if host in HOSTS and (origin is None or urlsplit(origin).hostname in HOSTS):
            return True
        self._error(403, "This page answers on 127.0.0.1 and localhost only.")
        return False

    def _policy(self, value: object) -> str | None:
        if value in self.session.stores:
            return str(value)
        self._error(400, "Unknown memory policy.")
        return None

    def do_GET(self) -> None:  # noqa: N802
        if not self._local():
            return
        url = urlsplit(self.path)
        args = {k: v[0] for k, v in parse_qs(url.query).items()}
        s = self.session
        if url.path in FILES:
            name, kind = FILES[url.path]
            self._send(200, (STATIC / name).read_bytes(), kind)
        elif url.path == "/api/state":
            self._json(s.state())
        elif url.path == "/api/timeline":
            self._json(s.timeline())
        elif url.path == "/api/latest.jpg":
            self._picture(s.latest())
        elif url.path in ("/api/frame", "/api/picture"):
            if (policy := self._policy(args.get("policy"))) is None:
                return
            if not re.fullmatch(r"\d{1,12}", args.get("index", "")):
                self._error(400, "Unknown frame.")
            elif url.path == "/api/picture":
                self._picture(s.picture(policy, int(args["index"])))
            elif (frame := s.frame(policy, int(args["index"]))) is None:
                self._error(404, "Unknown frame.")
            else:
                self._json(frame)
        elif url.path == "/media" and s.media is not None:
            self._media(s.media)
        else:
            self._error(404, "Not found.")

    def do_POST(self) -> None:  # noqa: N802
        if not self._local():
            return
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or int(size) > MAX_BODY:
            self._error(413, "The question is too long.")
            return
        if self.headers.get_content_type() != "application/json":
            self._error(415, "Send JSON.")
            return
        try:
            body = json.loads(self.rfile.read(int(size)))
            text = body["question"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            self._error(400, "Send a question.")
            return
        if not 0 < len(text) <= MAX_QUESTION:
            self._error(400, f"A question has 1 to {MAX_QUESTION} characters.")
        elif self.path == "/api/search":
            self._json(self.session.search(text))
        elif self.path == "/api/answer":
            if (policy := self._policy(body.get("policy"))) is not None:
                self._json(self.session.answer(text, policy))
        else:
            self._error(404, "Not found.")

    def _picture(self, data: bytes | None) -> None:
        if data is None:
            self._error(404, "No picture.")
        else:
            self._send(200, data, "image/jpeg")

    def _media(self, path: Path) -> None:
        """The video file, with byte ranges so that the browser can seek."""
        size = path.stat().st_size
        first, last, code = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and (m[1] or m[2]):
            code = 206
            if m[1]:
                first = int(m[1])
                last = min(int(m[2]), last) if m[2] else last
            else:
                first = max(0, size - int(m[2]))
            if first > last:
                self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
                return
        self.send_response(code)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "video/mp4")
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        left = last - first + 1
        try:
            with path.open("rb") as f:
                f.seek(first)
                while left > 0 and (chunk := f.read(min(262_144, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except ConnectionError:
            self.close_connection = True  # the browser seeked elsewhere


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two programs share the port.
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request: object, client_address: object) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_server(session: Session, port: int = 0) -> Server:
    return Server(("127.0.0.1", port), type("BoundHandler", (Handler,), {"session": session}))


def recorded_session(film: str, args: argparse.Namespace) -> Session:
    from svu.data import CLIPS, clip_path, clips_present
    from svu.evaluate import load_questions
    from svu.pipeline import CachedPerceiver, FeatureCache, RecordedQueries

    path = Path("data/features") / f"{film}.npz"
    if film not in CLIPS or not path.exists():
        names = ", ".join(sorted(p.stem for p in path.parent.glob("*.npz") if p.stem in CLIPS))
        raise SystemExit(f"no recording of {film!r}; there are: {names or 'none here'}")
    cache = FeatureCache.load(path)
    questions = [
        q
        for name in ("questions.json", "questions_heldout.json")
        for q in load_questions(Path("data") / name)
        if q.clip == film
    ]
    clip = CLIPS[film]
    here = clips_present([film])
    note = (
        "Recorded run: the detector and CLIP outputs were recorded earlier. "
        "Memory and search run now."
    )
    if not here:
        note += f" For the picture, run: uv run svu data {film}"
    session = Session(
        name=f"{clip.title} ({clip.year})",
        kind="recorded",
        encoder=RecordedQueries(path.parent / "queries.npz"),
        model=Model(args.base_url, args.model),
        max_items=args.max_items or None,
        max_bytes=args.max_bytes,
        duration_s=clip.duration_s,
        media=clip_path(film) if here else None,
        known=questions,
        note=note,
    )
    session.start(cache.frames(), CachedPerceiver(cache))
    return session


def live_session(source: str, args: argparse.Namespace) -> Session:
    import cv2

    from svu.ingest import FrameSource, is_live_source
    from svu.pipeline import LivePerceiver

    live = is_live_source(source)
    media = Path(source) if not live and "://" not in source else None
    duration = None
    if media is not None:
        if not media.is_file():
            raise SystemExit(f"no such file: {source}")
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else None
        cap.release()
    perceiver = LivePerceiver(device_id=args.device)
    perceiver.warm_up()
    name = media.name if media else re.sub(r"//[^/@]*@", "//", source)  # no camera password
    session = Session(
        name=name,
        kind="live" if live else "file",
        encoder=perceiver.clip,
        model=Model(args.base_url, args.model),
        max_items=args.max_items or None,
        max_bytes=args.max_bytes,
        duration_s=duration,
        media=media,
    )
    session.source = FrameSource(
        source, target_fps=args.fps, max_queue=args.queue, reconnect_s=args.reconnect
    )
    session.start(session.source, perceiver)
    return session


def main(args: argparse.Namespace) -> int:
    try:  # before the models are loaded
        Server(("127.0.0.1", args.port), Handler).server_close()
    except OSError as e:
        raise SystemExit(f"cannot use port {args.port} ({e}); choose another with --port") from e
    if args.recorded:
        session = recorded_session(args.recorded, args)
    else:
        session = live_session(args.source, args)
    session.model.watch()
    server = make_server(session, args.port)
    print(f"open http://127.0.0.1:{server.server_port}/  (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if session.source is not None:
            session.source.stop()
    return 0
