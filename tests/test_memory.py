import numpy as np
import pytest

from svu.memory import (
    Candidate,
    Detection,
    EveryN,
    Importance,
    KeepAll,
    MemoryItem,
    MemoryStore,
    NewClass,
    SceneChange,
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
