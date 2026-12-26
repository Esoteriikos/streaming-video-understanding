from pathlib import Path

import numpy as np
import pytest

from svu.ingest import write_test_video
from svu.memory import EveryN, Importance, KeepAll, NewClass, SceneChange
from svu.pipeline import CachedPerceiver, FeatureCache, run_frames, run_source
from tests.doubles import FakePerceiver, Scene, frames

SCENES = [
    Scene("street", 0, 19, labels=("car", "person")),
    Scene("park", 20, 39, labels=("dog", "person")),
    Scene("harbour", 40, 59, labels=("boat",)),
]


def test_keep_all_keeps_every_frame_and_records_features():
    p = FakePerceiver(SCENES)
    r = run_frames(frames(60), KeepAll(), p, record_features=True, log_decisions=True)
    assert len(r.store) == 60
    assert r.frames_seen == 60 and r.stream_s == 59 / 2.0
    assert p.calls == {"embed": 60, "detect": 60}
    assert r.features is not None and len(r.features.records) == 60
    assert all(d["kept"] for d in r.decisions)
    assert r.compute_s == sum(p.cost_s.values()) + r.store.stats.policy_s


def test_every_n_only_pays_for_kept_frames():
    p = FakePerceiver(SCENES)
    r = run_frames(frames(60), EveryN(5), p)
    assert len(r.store) == 12
    assert p.calls == {"embed": 12, "detect": 12}
    assert r.perception_s["embed"] == pytest.approx(12 * p.embed_cost)


def test_scene_change_keeps_one_frame_per_scene_and_pays_for_embeddings_only():
    p = FakePerceiver(SCENES)
    r = run_frames(frames(60), SceneChange(threshold=0.2), p)
    kept = sorted(i.frame_index for i in r.store.items)
    assert kept == [0, 20, 40]
    assert p.calls["embed"] == 60  # every frame is embedded to detect the change
    assert p.calls["detect"] == 3  # the detector runs only on kept frames


def test_new_class_keeps_frames_that_introduce_labels():
    p = FakePerceiver(SCENES)
    r = run_frames(frames(60), NewClass(cooldown_s=1000), p)
    kept = sorted(i.frame_index for i in r.store.items)
    assert kept == [0, 20, 40]
    assert p.calls["detect"] == 60 and p.calls["embed"] == 3
    assert r.store.labels_seen() == {"car", "person", "dog", "boat"}


def test_importance_under_budget_logs_evictions():
    p = FakePerceiver(SCENES)
    r = run_frames(frames(60), Importance(threshold=0.3), p, max_items=4, log_decisions=True)
    assert len(r.store) <= 4
    kept = {i.frame_index for i in r.store.items}
    # The scene starts have motion 1.0 and high novelty: they survive.
    assert {0, 20, 40} <= kept
    assert r.store.stats.evicted == len(r.store.evictions)
    assert all("importance" in e.reason for e in r.store.evictions)


def test_feature_cache_round_trip_and_replay(tmp_path: Path):
    p = FakePerceiver(SCENES)
    r = run_frames(frames(60), KeepAll(), p, record_features=True)
    path = tmp_path / "features.npz"
    assert r.features is not None
    r.features.meta = {"source": "fake", "fps": 2.0}
    r.features.save(path)
    cache = FeatureCache.load(path)
    assert cache.meta["fps"] == 2.0
    a, b = r.features.records[21], cache.records[21]
    assert a.frame_index == b.frame_index and a.t == b.t
    assert np.allclose(a.embedding.astype(np.float32), b.embedding.astype(np.float32))
    assert a.detections == b.detections and a.thumbnail == b.thumbnail
    # Replaying charges the recorded latencies, only where the policy would have run them.
    replay = CachedPerceiver(cache)
    r2 = run_frames(cache.frames(), EveryN(5), replay)
    assert len(r2.store) == 12
    assert r2.perception_s["embed"] == pytest.approx(12 * p.embed_cost)
    assert r2.perception_s["detect"] == pytest.approx(12 * p.detect_cost)


def test_run_source_reads_a_file_through_the_fake_perceiver(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    write_test_video(str(clip), seconds=5.0, fps=10.0)
    p = FakePerceiver([Scene("street", 0, 100, labels=("car",))])
    r = run_source(str(clip), KeepAll(), fps=2.0, perceiver=p)
    assert r.ingest is not None and r.ingest.frames_sampled == 10
    assert len(r.store) == 10
    assert r.as_dict()["ingest"]["frames_dropped"] == 0


def test_ctrl_c_ends_the_stream_and_keeps_the_memory():
    def endless():
        yield from frames(30)
        raise KeyboardInterrupt

    r = run_frames(endless(), KeepAll(), FakePerceiver(SCENES))
    assert r.interrupted is True
    assert len(r.store) == 30
