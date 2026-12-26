import time

import pytest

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
