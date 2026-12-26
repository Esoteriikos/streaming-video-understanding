"""Perception on CUDA: a YOLOX-Nano detector and CLIP ViT-B/32 embeddings via ONNX Runtime.

Sessions are created with the CUDA execution provider only. Creating one on a machine
without CUDA raises, so a missing GPU is an error, never a silent slowdown.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from svu.memory import Detection
from svu.models import ensure_model

COCO_LABELS = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant "
    "stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe "
    "backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite "
    "baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork "
    "knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake "
    "chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
    "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear "
    "hair_drier toothbrush"
).split()
assert len(COCO_LABELS) == 80


CUDA_PROVIDER = "CUDAExecutionProvider"


def cuda_available() -> bool:
    """True when a CUDA driver with at least one device is present.

    ONNX Runtime lists the CUDA provider whenever it was compiled in, so the driver itself
    is asked: ``cuInit`` and ``cuDeviceGetCount`` through ctypes, no torch needed.
    """
    import ctypes
    import sys

    names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        if lib.cuInit(0) != 0:
            return False
        count = ctypes.c_int(0)
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return False
        return count.value > 0
    return False


def _session(path: Path, device_id: int):  # noqa: ANN202 - onnxruntime is imported lazily
    import onnxruntime as ort

    if CUDA_PROVIDER not in ort.get_available_providers():
        raise RuntimeError(
            f"{CUDA_PROVIDER} is not available in this onnxruntime build "
            f"({ort.get_available_providers()}); install onnxruntime-gpu with CUDA"
        )
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # finds the CUDA libraries installed by the `cuda` extra
    so = ort.SessionOptions()
    so.log_severity_level = 3
    session = ort.InferenceSession(
        str(path),
        sess_options=so,
        providers=[(CUDA_PROVIDER, {"device_id": device_id})],
    )
    if session.get_providers()[0] != CUDA_PROVIDER:
        raise RuntimeError(
            f"{path.name} did not load on {CUDA_PROVIDER}: {session.get_providers()}"
        )
    return session


@dataclass
class Timings:
    """Per-call latencies in seconds, kept so results can report GPU-seconds per stage."""

    detector: list[float] = field(default_factory=list)
    clip_image: list[float] = field(default_factory=list)
    clip_text: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for k, v in self.__dict__.items():
            if v:
                a = np.array(v)
                out[k] = {
                    "n": int(a.size),
                    "total_s": float(a.sum()),
                    "median_ms": float(np.median(a) * 1000),
                    "p95_ms": float(np.percentile(a, 95) * 1000),
                }
        return out


class Detector:
    """YOLOX-Nano at 416x416. Input is BGR as OpenCV reads it, no mean/std (YOLOX >= 0.1.1)."""

    input_size = 416
    strides = (8, 16, 32)

    def __init__(self, conf: float = 0.3, nms_iou: float = 0.45, device_id: int = 0):
        self.conf = conf
        self.nms_iou = nms_iou
        self.session = _session(ensure_model("yolox_nano.onnx"), device_id)
        self.input_name = self.session.get_inputs()[0].name
        self.timings: list[float] = []
        self._grids, self._strides = self._make_grids()

    def _make_grids(self) -> tuple[np.ndarray, np.ndarray]:
        grids, strides = [], []
        for s in self.strides:
            n = self.input_size // s
            yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xv, yv), -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        s = self.input_size
        r = min(s / image.shape[0], s / image.shape[1])
        nh, nw = int(round(image.shape[0] * r)), int(round(image.shape[1] * r))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((s, s, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = resized
        x = padded.transpose(2, 0, 1)[None].astype(np.float32)
        return np.ascontiguousarray(x), r

    def __call__(self, image: np.ndarray) -> tuple[Detection, ...]:
        t0 = time.perf_counter()
        x, r = self.preprocess(image)
        out = self.session.run(None, {self.input_name: x})[0][0]  # [3549, 85]
        xy = (out[:, :2] + self._grids) * self._strides
        wh = np.exp(out[:, 2:4]) * self._strides
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        dets: list[Detection] = []
        if keep.any():
            xy, wh, cls, conf = xy[keep], wh[keep], cls[keep], conf[keep]
            x1y1 = (xy - wh / 2) / r
            boxes_xywh = np.concatenate([x1y1, wh / r], 1)
            idx = cv2.dnn.NMSBoxesBatched(
                boxes_xywh.tolist(), conf.tolist(), cls.tolist(), self.conf, self.nms_iou
            )
            h, w = image.shape[:2]
            for i in np.array(idx).reshape(-1):
                bx, by, bw, bh = boxes_xywh[i]
                dets.append(
                    Detection(
                        label=COCO_LABELS[int(cls[i])],
                        score=float(conf[i]),
                        box=(
                            float(max(0, bx)),
                            float(max(0, by)),
                            float(min(w, bx + bw)),
                            float(min(h, by + bh)),
                        ),
                    )
                )
        dets.sort(key=lambda d: -d.score)
        self.timings.append(time.perf_counter() - t0)
        return tuple(dets)


_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_CLIP_CONTEXT = 77
_CLIP_EOS = 49407


class ClipEncoder:
    """CLIP ViT-B/32, image and text towers, unit-norm 512-d outputs."""

    size = 224

    def __init__(self, device_id: int = 0, text: bool = True) -> None:
        self.vision = _session(ensure_model("clip_vision_fp32.onnx"), device_id)
        self.text = _session(ensure_model("clip_text_fp32.onnx"), device_id) if text else None
        self._tok = None
        self.image_timings: list[float] = []
        self.text_timings: list[float] = []

    def _tokenizer(self):  # noqa: ANN202 - tokenizers has changed its public types
        if self._tok is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(ensure_model("clip_tokenizer.json")))
            # tokenizers 1.x returns an encoder from compile(); 0.x encodes directly.
            self._tok = tok.compile() if hasattr(tok, "compile") else tok
        return self._tok

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        r = self.size / min(h, w)
        nh, nw = max(self.size, int(round(h * r))), max(self.size, int(round(w * r)))
        img = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
        y0, x0 = (nh - self.size) // 2, (nw - self.size) // 2
        img = img[y0 : y0 + self.size, x0 : x0 + self.size, ::-1]  # BGR -> RGB
        x = (img.astype(np.float32) / 255.0 - _CLIP_MEAN) / _CLIP_STD
        return x.transpose(2, 0, 1)

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        if not images:
            return np.zeros((0, 512), dtype=np.float32)
        t0 = time.perf_counter()
        x = np.stack([self.preprocess(im) for im in images]).astype(np.float32)
        emb = self.vision.run(None, {"pixel_values": x})[0]
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        dt = time.perf_counter() - t0
        self.image_timings.extend([dt / len(images)] * len(images))
        return emb.astype(np.float32)

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        return self.embed_images([image])[0]

    def tokenize(self, texts: list[str]) -> np.ndarray:
        tok = self._tokenizer()
        ids = np.full((len(texts), _CLIP_CONTEXT), _CLIP_EOS, dtype=np.int64)
        for i, t in enumerate(texts):
            seq = list(tok.encode(t).ids)
            if len(seq) > _CLIP_CONTEXT:
                seq = seq[: _CLIP_CONTEXT - 1] + [_CLIP_EOS]
            ids[i, : len(seq)] = seq
        return ids

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if self.text is None:
            raise RuntimeError("text tower not loaded")
        t0 = time.perf_counter()
        emb = self.text.run(None, {"input_ids": self.tokenize(texts)})[0]
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        self.text_timings.append(time.perf_counter() - t0)
        return emb.astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]


def motion_score(prev_small: np.ndarray | None, small: np.ndarray) -> float:
    """Mean absolute difference between two small grey frames, scaled to 0..1."""
    if prev_small is None:
        return 1.0
    return float(np.mean(cv2.absdiff(prev_small, small)) / 255.0)


def small_grey(image: np.ndarray, width: int = 64) -> np.ndarray:
    h = max(1, int(round(image.shape[0] * width / image.shape[1])))
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA)


def thumbnail_jpeg(image: np.ndarray, width: int = 160, quality: int = 70) -> bytes:
    h = max(1, int(round(image.shape[0] * width / image.shape[1])))
    small = cv2.resize(image, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()
