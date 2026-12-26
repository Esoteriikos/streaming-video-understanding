# Evaluation data

Two question sets: `questions.json` is for choosing settings, and
`questions_heldout.json` is for reporting. Nothing may be tuned on the second.

## Development set

`questions.json` holds 50 questions over three films from the Prelinger
Archives on archive.org. The films are not in this repository: they are
downloaded on first use and checked by SHA-256 (`src/svu/data.py`).

| film | year | length | questions | page |
|---|---|---|---|---|
| Frank and His Dog | 1952 | 338 s | 20 | https://archive.org/details/frank_and_his_dog |
| Arteries of New York City | 1941 | 568 s | 20 | https://archive.org/details/Arteries1941 |
| A Trip Down Market Street Before the Fire | 1906 | 833 s | 10 | https://archive.org/details/TripDown1905 |

The demo clip is a fourth film,
[Amateur film: Dog Cart](https://archive.org/details/DogCart1947), ca. 1947.

## Held-out set

`questions_heldout.json` holds 67 questions. Three of the four films are not in
the development set. The street film is in both, with different questions.

| film | year | length | questions | page |
|---|---|---|---|---|
| A Trip Down Market Street Before the Fire | 1906 | 833 s | 17 | https://archive.org/details/TripDown1905 |
| Interior N.Y. Subway, 14th St. to 42nd St. | 1905 | 374 s | 7 | https://archive.org/details/new-york-city-subway-ride |
| The Airport | 1948 | 631 s | 22 | https://archive.org/details/AirportT1948 |
| Uncle Jim's Dairy Farm | 1963 | 729 s | 21 | https://archive.org/details/UncleJim1963 |

The first two are essentially one continuous shot each, 24 questions together.

What to ask about was drawn at random, so the choice could not favour a policy.
`scripts/draw_moments.py` cuts each film into equal slices and draws one moment
in each, 80 in total, with a fixed seed. The question is about what is on screen
at that moment (`moment` in the file). Every eighth one asks what is visible at
that time, the others ask when it happens. The set was written and committed
before the policy it was made to test. Thirteen moments were dropped:

- 5 because the view cannot be told apart from others in the film
  (subway 39, 82, 151, 195; street 312);
- 5 because they fall inside a development question's window
  (street 230, 250, 364, 466, 806);
- 3 because they show the same view as another drawn moment
  (street 71, subway 311, dairy farm 115).

Moments drawn uniformly in time land more often on things that stay on screen
for long, so this set says little about events shorter than about two seconds.

## Licence

The archive.org pages mark all of these films as public domain. That is the
archive's statement. Four of them carry a copyright notice from the time of
release on a title card (Frank and His Dog, Arteries of New York City, The
Airport, Uncle Jim's Dairy Farm), so check their status yourself before
redistributing them.

## Question types

In the development set:

- `when` (36): the answer is a time.
- `exists` (9): the answer is yes or no. Four of them are no.
- `objects_at` (5): the answer is what is visible at a given time.

## Ground truth

Windows are in seconds and were written by hand. For the first two films they
come from contact sheets at one frame per second over the whole film. For the
third they come from one frame every six seconds over the whole film, and one
frame per second around each event asked about, so a brief second occurrence
of an event could be missing. The bicycle windows were also checked against
every bicycle the detector reported, which added two. Scoring allows one second either side of a
window because that is the precision of the sheets.

## Scoring

A question counts as correct only if the answer is right and is supported:

- `when`: the first cited time lies in a window.
- `exists`: the word is right, and for a yes, a cited frame lies in a window
  where the object can be seen.
- `objects_at`: every expected object is named, and a cited frame lies in the
  window around the asked time.

Each miss is attributed to the stage that lost it: `unseen` (never sampled),
`forgotten` (sampled, no longer in memory), `not_retrieved` (in memory, not
offered to the answering model) or `answer` (offered, still answered wrongly).
