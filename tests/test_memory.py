import numpy as np
import pytest

from svu.memory import (
    Candidate,
    Coverage,
    Detection,
    EveryN,
    Importance,
    KeepAll,
    MemoryItem,
    MemoryStore,
    NewClass,
    SceneChange,
    Uniform,
    make_policy,
)


def unit(seed: int, d: int = 8) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=d).astype(np.float32)
    return v / np.linalg.norm(v)


def item(i: int, emb: np.ndarray | None = None, labels=(), motion=0.0, novelty=0.0, thumb=100):
    return MemoryItem(
        frame_index=i,
        t=float(i),
        embedding=None if emb is None else emb.astype(np.float16),
        detections=tuple(Detection(lb, 0.9, (0, 0, 10, 10)) for lb in labels),
        thumbnail=b"x" * thumb,
        motion=motion,
        novelty=novelty,
    )


def test_item_budget_evicts_oldest_and_logs():
    store = MemoryStore(KeepAll(), max_items=3)
    for i in range(5):
        store.add(item(i, labels=("car",)))
    assert [it.frame_index for it in store.items] == [2, 3, 4]
    assert len(store.evictions) == 2
    assert store.evictions[0].frame_index == 0
    assert "over_item_budget" in store.evictions[0].reason
    assert store.evictions[0].labels == ("car",)
    assert store.stats.kept == 5 and store.stats.evicted == 2


def test_byte_budget_counts_real_bytes():
    store = MemoryStore(KeepAll(), max_bytes=350)
    for i in range(4):
        store.add(item(i, thumb=100))  # each item ~148 bytes
    assert store.nbytes <= 350
    assert len(store.items) == 2
    assert "over_byte_budget" in store.evictions[-1].reason


def test_every_n_admits_one_in_n():
    store = MemoryStore(EveryN(3))
    kept = [store.wants(Candidate(i, float(i)))[0] for i in range(7)]
    assert kept == [True, False, False, True, False, False, True]
    assert store.stats.offered == 7 and store.stats.rejected == 4


def test_scene_change_keeps_far_embeddings_only():
    pol = SceneChange(threshold=0.2)
    store = MemoryStore(pol)
    a, b = unit(1), unit(2)
    assert store.wants(Candidate(0, 0.0, embedding=a))[0] is True
    store.add(item(0, a))
    keep, reason = store.wants(Candidate(1, 1.0, embedding=a))
    assert keep is False and reason.startswith("same_scene")
    keep, reason = store.wants(Candidate(2, 2.0, embedding=b))
    assert keep is True and reason.startswith("scene_change")


def test_new_class_keeps_unseen_labels_with_cooldown():
    pol = NewClass(cooldown_s=10.0)
    store = MemoryStore(pol)
    det = (Detection("dog", 0.9, (0, 0, 1, 1)),)
    assert store.wants(Candidate(0, 0.0, detections=det))[0] is True
    store.add(item(0, labels=("dog",)))
    assert store.wants(Candidate(1, 1.0, detections=det))[0] is False
    keep, reason = store.wants(
        Candidate(2, 2.0, detections=det + (Detection("car", 0.8, (0, 0, 1, 1)),))
    )
    assert keep is True and "car" in reason
    # dog again after the cooldown is new again
    assert store.wants(Candidate(3, 20.0, detections=det))[0] is True


def test_importance_evicts_least_important():
    pol = Importance(threshold=0.5)
    store = MemoryStore(pol, max_items=2)
    store.add(item(0, unit(1), motion=0.9, novelty=0.9))
    store.add(item(1, unit(2), motion=0.1, novelty=0.1))
    store.add(item(2, unit(3), motion=0.5, novelty=0.5))
    assert sorted(i.frame_index for i in store.items) == [0, 2]
    assert store.evictions[0].frame_index == 1


def test_importance_admit_uses_novelty_from_store():
    pol = Importance(threshold=0.3)
    store = MemoryStore(pol, max_items=10)
    a = unit(1)
    store.add(item(0, a, motion=0.0, novelty=1.0))
    # Same embedding, no motion: novelty ~0, rejected.
    keep, reason = store.wants(Candidate(1, 1.0, embedding=a, motion=0.0))
    assert keep is False and reason.startswith("unimportant")
    # Very different embedding: novelty high, kept.
    keep, _ = store.wants(Candidate(2, 2.0, embedding=-a, motion=0.0))
    assert keep is True


def test_make_policy_and_unknown():
    assert make_policy("every_n", n=4).describe() == {"name": "every_n", "n": 4}
    with pytest.raises(ValueError):
        make_policy("nope")


def test_nearest_in_time_and_labels():
    store = MemoryStore(KeepAll())
    store.add(item(0, labels=("car",)))
    store.add(item(5, labels=("dog", "person")))
    assert store.nearest_in_time(3.9).frame_index == 5
    assert store.labels_seen() == {"car", "dog", "person"}


def stream(policy, scenes, max_items):
    """Offer one frame per second; ``scenes`` is a list of (seconds, seed) stretches."""
    store = MemoryStore(policy, max_items=max_items)
    t = 0
    for seconds, seed in scenes:
        for _ in range(seconds):
            cand = Candidate(t, float(t), embedding=unit(seed), motion=0.0)
            if store.wants(cand)[0]:
                store.add(item(t, unit(seed)))
            t += 1
    return store


def test_uniform_covers_the_whole_stream_evenly():
    store = stream(Uniform(), [(1000, 1)], max_items=10)
    times = [i.t for i in store.items]
    gaps = {b - a for a, b in zip(times, times[1:], strict=False)}
    assert 5 <= len(times) <= 10 and times[0] == 0
    assert len(gaps) <= 2 and max(gaps) <= 2 * min(gaps)  # mid-way through a doubling at most
    assert 1000 - times[-1] <= 2 * max(gaps)


def test_coverage_keeps_a_short_event_in_a_long_still_stream():
    scenes = [(300, 1), (3, 2), (300, 1)]
    kept = [i.t for i in stream(Coverage(), scenes, max_items=8).items]
    assert any(300 <= t < 303 for t in kept)
    assert not any(300 <= i.t < 303 for i in stream(Uniform(), scenes, max_items=8).items)


def test_coverage_spreads_over_time_when_nothing_changes():
    times = [i.t for i in stream(Coverage(), [(600, 1)], max_items=10).items]
    gaps = [b - a for a, b in zip([0.0, *times], [*times, 600.0], strict=True)]
    assert len(times) == 10 and max(gaps) <= 150


def test_coverage_admits_less_often_as_the_stream_grows():
    store = MemoryStore(Coverage(), max_items=20)
    admitted = []
    for t in range(4000):
        e = unit(t % 50)
        keep, _ = store.wants(Candidate(t, float(t), embedding=e, motion=0.0))
        if keep:
            store.add(item(t, e))
        admitted.append(keep)
    assert len(store) == 20
    assert sum(admitted[3000:]) < sum(admitted[20:1020]) / 2


def test_coverage_evicts_the_frame_its_neighbour_can_replace():
    store = MemoryStore(Coverage(), max_items=3)
    for t, seed in ((0, 1), (10, 2), (20, 2), (30, 3)):
        store.add(item(t, unit(seed)))
    assert [i.t for i in store.items] in ([0, 10, 30], [0, 20, 30])


def test_coverage_works_with_a_byte_budget_and_one_item():
    assert len(stream(Coverage(), [(50, 1), (50, 2)], max_items=1)) == 1
    store = MemoryStore(Coverage(), max_bytes=400)
    for t in range(20):
        store.add(item(t, unit(t)))
    assert 1 <= len(store) and store.nbytes <= 400


@pytest.mark.parametrize("name", ["uniform", "coverage"])
def test_new_policies_are_selectable(name):
    assert make_policy(name).describe()["name"] == name


def test_eviction_log_is_bounded_but_counts_everything():
    store = MemoryStore(KeepAll(), max_items=2, eviction_log=5)
    for i in range(50):
        store.add(item(i))
    assert len(store.evictions) == 5 and store.stats.evicted == 48
    assert store.describe()["evictions"] == 48
