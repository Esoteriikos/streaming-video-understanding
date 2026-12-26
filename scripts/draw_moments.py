"""Draw the moments the held-out questions are about, before anyone looks at the films.

Each film is cut into equal slices and one moment is drawn uniformly in each. The question
is then written about whatever is on screen at that moment, so the choice of what to ask
about cannot favour a memory policy.
"""

import numpy as np

SEED = 20261226
FILMS = {
    "TripDown1905": (832.8, 24),
    "Subway1905": (373.6, 12),
    "AirportT1948": (631.4, 22),
    "UncleJim1963": (728.8, 22),
}


def moments() -> dict[str, list[int]]:
    rng = np.random.default_rng(SEED)
    return {
        film: [int((i + u) * length / n) for i, u in enumerate(rng.uniform(size=n))]
        for film, (length, n) in FILMS.items()
    }


if __name__ == "__main__":
    for film, times in moments().items():
        print(film, *times)
