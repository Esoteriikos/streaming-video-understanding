"""The public domain clips used by the demo and the evaluation set.

All four are Prelinger Archives films on archive.org marked public domain
(``licenseurl: creativecommons.org/licenses/publicdomain``). They are downloaded on first
use into ``data/clips/`` (or ``$SVU_DATA_DIR/clips``) and checked by SHA-256.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from svu.models import download


@dataclass(frozen=True)
class Clip:
    name: str
    url: str
    sha256: str
    size: int
    duration_s: float
    title: str
    year: str
    source: str


CLIPS: dict[str, Clip] = {
    "DogCart1947": Clip(
        name="DogCart1947",
        url="https://archive.org/download/DogCart1947/DogCart1947.mp4",
        sha256="5ae266122e86b1e3ce66749c3ea0dc3d9d6ee9f2ad665db8dffcbf3ece650742",
        size=2506681,
        duration_s=23.7,
        title="Amateur film: Dog Cart",
        year="ca. 1947",
        source="https://archive.org/details/DogCart1947",
    ),
    "frank_and_his_dog": Clip(
        name="frank_and_his_dog",
        url="https://archive.org/download/frank_and_his_dog/frank_and_his_dog.mp4",
        sha256="4bed89113d8ba24f313bfcd1c83117197b2528736fcd367b729e3f052cc81b98",
        size=35291177,
        duration_s=338.3,
        title="Frank and His Dog",
        year="1952",
        source="https://archive.org/details/frank_and_his_dog",
    ),
    "Arteries1941": Clip(
        name="Arteries1941",
        url="https://archive.org/download/Arteries1941/Arteries1941.mp4",
        sha256="6d2498e9a60b14b822c31b0a268905dcd988fc13827b331901086e62717dbdf4",
        size=59039349,
        duration_s=567.6,
        title="Arteries of New York City",
        year="1941",
        source="https://archive.org/details/Arteries1941",
    ),
    "TripDown1905": Clip(
        name="TripDown1905",
        url="https://archive.org/download/TripDown1905/TripDown1905.mp4",
        sha256="8cb6cc255e15ef043ec698945db417d0cb4b8a2e3799ef7b6656a01a8d660cc3",
        size=86528037,
        duration_s=832.8,
        title="A Trip Down Market Street Before the Fire",
        year="1906",
        source="https://archive.org/details/TripDown1905",
    ),
}


def data_dir() -> Path:
    return Path(os.environ.get("SVU_DATA_DIR", "data"))


def clip_path(name: str) -> Path:
    return data_dir() / "clips" / f"{name}.mp4"


def ensure_clip(name: str, quiet: bool = False) -> Path:
    spec = CLIPS[name]
    path = clip_path(name)
    if path.exists() and path.stat().st_size == spec.size:
        return path
    return download(spec.url, path, spec.sha256, quiet=quiet)


def clips_present(names: list[str] | None = None) -> bool:
    return all(
        clip_path(n).exists() and clip_path(n).stat().st_size == CLIPS[n].size
        for n in (names or list(CLIPS))
    )
