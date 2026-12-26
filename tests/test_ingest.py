import time

import numpy as np
import pytest

import svu.ingest
from svu.ingest import FrameSource, _Sampler, write_test_video


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("clip") / "clip.mp4"
    write_test_video(str(p), seconds=4.0, fps=10.0)
    return str(p)


def test_sampler_rate():
    s = _Sampler(source_fps=30.0, target_fps=2.0)
    taken = [i for i in range(300) if s.take(i / 30.0)]
    assert len(taken) == 20
    assert taken[:3] == [0, 15, 30]


def test_sampler_passthrough_when_target_higher():
    s = _Sampler(source_fps=10.0, target_fps=30.0)
    assert all(s.take(i / 10.0) for i in range(10))


def test_file_source_samples_at_rate_without_drops(clip):
    with FrameSource(clip, target_fps=2.0, max_queue=2) as src:
        frames = list(src)
    assert len(frames) == 8  # 4 s at 2 fps
    assert [round(f.t, 1) for f in frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    assert src.stats.frames_read == 40
    assert src.stats.frames_sampled == 8
    assert src.stats.frames_dropped == 0
    assert src.stats.frames_delivered == 8
    assert frames[0].image.shape == (120, 160, 3)
    assert src.stats.duration_s == pytest.approx(4.0)


def test_realtime_file_is_paced_and_drops_when_consumer_is_slow(clip):
    src = FrameSource(clip, target_fps=10.0, max_queue=1, realtime=True)
    started = time.perf_counter()
    times = []
    for frame in src:
        times.append(frame.t)
        time.sleep(0.25)  # slower than the 10 fps source
    assert time.perf_counter() - started >= 3.8  # 4 s of video takes about 4 s
    assert src.stats.frames_sampled == 40
    assert src.stats.frames_dropped > 0
    assert src.stats.frames_dropped + len(times) == src.stats.frames_sampled
    assert max(times) <= 3.9 and times == sorted(times)  # stream time, not wall time
    assert src.stats.live is True


def test_realtime_keeps_the_sampling_rate(clip):
    src = FrameSource(clip, target_fps=2.0, max_queue=8, realtime=True)
    assert [round(f.t, 1) for f in src] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    assert src.stats.frames_dropped == 0


def test_stop_releases_a_blocked_reader(clip):
    src = FrameSource(clip, target_fps=10.0, max_queue=1).start()
    time.sleep(0.3)
    src.stop()
    assert src._thread is not None and not src._thread.is_alive()


def test_max_frames_stops_early(clip):
    frames = list(FrameSource(clip, target_fps=10.0, max_frames=5))
    assert len(frames) == 5


def test_missing_file_raises():
    with pytest.raises(OSError):
        list(FrameSource("does-not-exist.mp4"))


class Camera:
    """Stands in for ``cv2.VideoCapture``. ``script`` has one entry per opening: how many
    frames it gives before every read fails, or ``None`` if it cannot be opened. ``stalls``
    makes the first connection go silent instead: each read then blocks until the timeout and
    returns a leftover frame, as OpenCV does."""

    def __init__(self, script, frame_count=-1, stalls=False):
        self.script = iter(script)
        self.stalls = stalls
        self.frame_count = frame_count
        self.openings = 0

    def __call__(self, *args):
        self.openings += 1
        stalls = self.stalls and self.openings == 1
        return Connection(next(self.script, None), self.frame_count, stalls)


class Connection:
    def __init__(self, frames, frame_count, stalls):
        self.frames, self.frame_count, self.stalls = frames, frame_count, stalls

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return self.frames is not None

    def get(self, prop):
        return {svu.ingest.cv2.CAP_PROP_FRAME_COUNT: self.frame_count}.get(prop, 25.0)

    def read(self):
        if not self.frames:
            if self.stalls:
                time.sleep(svu.ingest._READ_TIMEOUT_S)
                return True, np.full((4, 4, 3), 99, np.uint8)
            return False, None
        self.frames -= 1
        time.sleep(0.002)
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        pass


@pytest.fixture
def camera(monkeypatch):
    def install(script, **kw):
        cam = Camera(script, **kw)
        monkeypatch.setattr(svu.ingest.cv2, "VideoCapture", cam)
        return cam

    monkeypatch.setattr(svu.ingest, "_RETRY_READS_S", 0.05)
    monkeypatch.setattr(svu.ingest, "_FIRST_PAUSE_S", 0.05)
    return install


def test_a_lost_stream_is_reopened_and_time_keeps_running(camera):
    cam = camera([5, None, None, 5])
    src = FrameSource("rtsp://cam", target_fps=0, max_queue=50, reconnect_s=5.0, max_frames=10)
    frames = list(src)
    assert [f.index for f in frames] == list(range(10))
    assert cam.openings == 4 and src.stats.reconnects == 1
    gap = frames[5].t - frames[4].t
    assert gap > 0.2 and gap == pytest.approx(src.stats.outage_s, abs=0.05)
    assert src.stats.ended == "max_frames"


def test_leftover_frames_of_a_silent_stream_are_discarded(camera, monkeypatch):
    monkeypatch.setattr(svu.ingest, "_READ_TIMEOUT_S", 0.3)
    cam = camera([5, 5], stalls=True)
    src = FrameSource("rtsp://cam", target_fps=0, max_queue=50, reconnect_s=5.0, max_frames=10)
    frames = list(src)
    assert len(frames) == 10 and all(f.image.max() == 0 for f in frames)
    assert cam.openings == 2 and src.stats.reconnects == 1
    gap = frames[5].t - frames[4].t
    assert gap == pytest.approx(src.stats.outage_s, abs=0.05) and 0.3 <= gap < 0.6


def test_a_stream_that_stays_away_ends_the_run(camera):
    camera([5])
    src = FrameSource("rtsp://cam", target_fps=0, max_queue=50, reconnect_s=0.4)
    started = time.perf_counter()
    assert len(list(src)) == 5
    assert 0.4 <= time.perf_counter() - started < 3.0
    assert src.stats.ended == "connection_lost" and src.stats.reconnects == 0


def test_a_stream_that_opens_but_sends_nothing_ends_too(camera):
    cam = camera([3] + [0] * 1000)
    src = FrameSource("rtsp://cam", target_fps=0, max_queue=50, reconnect_s=0.5)
    assert len(list(src)) == 3
    assert src.stats.ended == "connection_lost" and cam.openings < 20


def test_a_remote_file_is_not_replayed_when_it_ends(camera):
    cam = camera([5, 5], frame_count=5)
    src = FrameSource("https://host/film.mp4", target_fps=0, max_queue=50)
    assert len(list(src)) == 5
    assert cam.openings == 1 and src.stats.ended == "end_of_source"


def test_stop_interrupts_reconnecting(camera):
    camera([1])
    src = FrameSource("rtsp://cam", target_fps=0, reconnect_s=60.0).start()
    time.sleep(0.4)
    src.stop()
    assert not src._thread.is_alive() and src.stats.ended == "stopped"
