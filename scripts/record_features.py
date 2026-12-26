"""Record what the detector and CLIP see in the evaluation films, for memory studies.

A memory policy decides from embeddings, detections and motion. Those are the same on any
ONNX Runtime provider up to rounding, so the question "which frames did the policy keep?"
needs the models to have run once, somewhere. This script does that and writes
``data/features/<film>.npz``, which lets memory policies be compared in seconds.

Latencies are written as zero: GPU-seconds come only from ``svu eval`` on a GPU machine.
Thumbnails are replaced by zero bytes of the same length, so byte budgets stay true without
storing the pictures.

    uv run python scripts/record_features.py film TripDown1905
    uv run python scripts/record_features.py queries
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort

import svu.perception
from svu.data import ensure_clip
from svu.memory import KeepAll
from svu.pipeline import LivePerceiver, run_source

FPS = 2.0


def use_provider(name: str) -> None:
    """Point the perception sessions at ``name`` for this process only."""

    def session(path: Path, device_id: int) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        return ort.InferenceSession(str(path), sess_options=options, providers=[name])

    svu.perception._session = session


def record_film(name: str, out: Path, provider: str) -> None:
    result = run_source(
        str(ensure_clip(name)),
        KeepAll(),
        fps=FPS,
        perceiver=LivePerceiver(),
        record_features=True,
        progress=200,
    )
    cache = result.features
    assert cache is not None
    cache.records = [
        replace(r, embed_s=0.0, detect_s=0.0, thumbnail=bytes(len(r.thumbnail)))
        for r in cache.records
    ]
    cache.meta = {"film": name, "fps": FPS, "provider": provider, "onnxruntime": ort.__version__}
    cache.save(out / f"{name}.npz")
    print(f"wrote {out / name}.npz: {len(cache.records)} frames")


def record_queries(out: Path) -> None:
    texts = sorted(
        {
            q["query"]
            for p in Path("data").glob("questions*.json")
            for q in json.loads(p.read_text(encoding="utf-8"))
        }
    )
    clip = svu.perception.ClipEncoder()
    embeddings = np.stack([clip.embed_text(t) for t in texts])
    np.savez_compressed(out / "queries.npz", texts=np.array(texts), embeddings=embeddings)
    print(f"wrote {out / 'queries.npz'}: {len(texts)} queries")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["film", "queries"])
    p.add_argument("name", nargs="?", help="film name, for `film`")
    p.add_argument("--provider", default="CPUExecutionProvider")
    p.add_argument("--out", type=Path, default=Path("data/features"))
    args = p.parse_args()
    use_provider(args.provider)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.what == "film":
        record_film(args.name, args.out, args.provider)
    else:
        record_queries(args.out)


if __name__ == "__main__":
    main()
