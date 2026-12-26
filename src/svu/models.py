"""Where the model files come from and where they live.

Models are downloaded on first use into ``models/`` under the current directory (or
``$SVU_MODELS_DIR``) and checked against a SHA-256 recorded here.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    size: int
    licence: str
    note: str


MODELS: dict[str, ModelFile] = {
    "yolox_nano.onnx": ModelFile(
        name="yolox_nano.onnx",
        url="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        sha256="c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        size=3659407,
        licence="Apache-2.0",
        note="YOLOX-Nano, 416x416, 80 COCO classes (Megvii release 0.1.1rc0)",
    ),
    "clip_vision_fp32.onnx": ModelFile(
        name="clip_vision_fp32.onnx",
        url="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx",
        sha256="fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40",
        size=351685709,
        licence="MIT (OpenAI CLIP weights), ONNX export by Xenova",
        note="CLIP ViT-B/32 image tower with projection, 512-d, fp32",
    ),
    "clip_text_fp32.onnx": ModelFile(
        name="clip_text_fp32.onnx",
        url="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model.onnx",
        sha256="3f6571f5bad13a97c469c1622e1cfc4d9aef78b79fdbfcff804ca357bfada8cc",
        size=254058553,
        licence="MIT (OpenAI CLIP weights), ONNX export by Xenova",
        note="CLIP ViT-B/32 text tower with projection, 512-d, fp32",
    ),
    "clip_tokenizer.json": ModelFile(
        name="clip_tokenizer.json",
        url="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/tokenizer.json",
        sha256="f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
        size=2224119,
        licence="MIT",
        note="CLIP byte-level BPE tokenizer",
    ),
}


def models_dir() -> Path:
    return Path(os.environ.get("SVU_MODELS_DIR", "models"))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha256: str | None = None, quiet: bool = False) -> Path:
    """Download ``url`` to ``dest`` atomically and verify its hash."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"downloading {url} -> {dest}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "svu/0.1 (urllib)"})
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:  # noqa: S310
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if expected_sha256 is not None:
        got = sha256_of(tmp)
        if got != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"{dest.name}: sha256 {got} does not match expected {expected_sha256}")
    tmp.replace(dest)
    return dest


def ensure_model(name: str, quiet: bool = False) -> Path:
    spec = MODELS[name]
    path = models_dir() / name
    if path.exists() and path.stat().st_size == spec.size:
        return path
    return download(spec.url, path, spec.sha256, quiet=quiet)


def ensure_all(quiet: bool = False) -> dict[str, Path]:
    return {name: ensure_model(name, quiet=quiet) for name in MODELS}


def models_present() -> bool:
    d = models_dir()
    return all((d / n).exists() and (d / n).stat().st_size == m.size for n, m in MODELS.items())
