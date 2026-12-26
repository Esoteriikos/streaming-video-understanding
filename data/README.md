# Evaluation data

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

**Licence.** The archive.org pages mark all four films as public domain. That
is the archive's statement. The first two carry a copyright notice from the
time of release on their title cards, so check their status yourself before
redistributing them.

## Question types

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
