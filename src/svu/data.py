"""The public domain clips used by the demo and the evaluation set.

All are films on archive.org whose item page marks them public domain (a
``creativecommons.org`` public domain ``licenseurl``). They are downloaded on first use into
``data/clips/`` (or ``$SVU_DATA_DIR/clips``) and checked by SHA-256.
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
    "Subway1905": Clip(
        name="Subway1905",
        url="https://archive.org/download/new-york-city-subway-ride/"
        "Interior%20NY%20Subway%2014th%20St%20To%2042nd%20St%20%28Full%29.mp4",
        sha256="2056c7da3421aaf70e660e3861a30aa558837167765989f94a06461b378742f5",
        size=103021975,
        duration_s=373.6,
        title="Interior N.Y. Subway, 14th St. to 42nd St.",
        year="1905",
        source="https://archive.org/details/new-york-city-subway-ride",
    ),
    "AirportT1948": Clip(
        name="AirportT1948",
        url="https://archive.org/download/AirportT1948/AirportT1948.mp4",
        sha256="fbfee139466bc8e51d6d65d304c87d5a2639e407199a711ef418a31822a894ac",
        size=65410298,
        duration_s=631.4,
        title="The Airport",
        year="1948",
        source="https://archive.org/details/AirportT1948",
    ),
    "UncleJim1963": Clip(
        name="UncleJim1963",
        url="https://archive.org/download/UncleJim1963/UncleJim1963.mp4",
        sha256="ae33d44566c7323d72bbabce201483776f623db54c64a9dbefa7c9a46e2dc01f",
        size=75775150,
        duration_s=728.8,
        title="Uncle Jim's Dairy Farm",
        year="1963",
        source="https://archive.org/details/UncleJim1963",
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
