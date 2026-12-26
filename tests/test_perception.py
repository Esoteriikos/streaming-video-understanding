import numpy as np
import pytest

from svu.models import MODELS, models_dir
from svu.perception import (
    COCO_LABELS,
    ClipEncoder,
    Detector,
    motion_score,
    small_grey,
    thumbnail_jpeg,
)


def test_coco_labels_and_helpers():
    assert len(COCO_LABELS) == 80 and COCO_LABELS[0] == "person" and COCO_LABELS[-1] == "toothbrush"
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    g = small_grey(img)
    assert g.shape == (48, 64)
    assert motion_score(None, g) == 1.0
    assert motion_score(g, g) == 0.0
    other = np.full_like(g, 255)
    assert motion_score(g, other) == 1.0
    thumb = thumbnail_jpeg(img)
    assert thumb[:2] == b"\xff\xd8" and len(thumb) < 5000


def test_model_registry_is_consistent():
    for name, m in MODELS.items():
        assert (
            m.name == name and len(m.sha256) == 64 and m.size > 0 and m.url.startswith("https://")
        )


@pytest.mark.gpu
def test_detector_and_clip_on_cuda():
    det = Detector()
    img = np.full((480, 640, 3), 114, dtype=np.uint8)
    out = det(img)
    assert isinstance(out, tuple)
    clip = ClipEncoder()
    e = clip.embed_images([img, img])
    assert e.shape == (2, 512) and np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-3)
    t = clip.embed_texts(["a photo of a dog", "a photo of a car"])
    assert t.shape == (2, 512) and np.allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-3)
    assert (models_dir() / "yolox_nano.onnx").exists()
