# How much of a stream can be forgotten?

## The question

A camera never stops, but memory does. A system that watches for hours has to
throw most frames away before it knows what it will be asked. How much can go
while the answers stay correct, and which frames should go?

## The design

A reader thread samples the stream into a bounded queue. YOLOX-Nano finds
objects and CLIP ViT-B/32 embeds the frame, both through ONNX Runtime on CUDA,
and only where the memory policy needs them. A policy decides which frames
enter a memory with a fixed budget and which one leaves when it is full. A
question is embedded with CLIP's text tower and matched against memory,
together with label and time lookups. The frames found go to a language model
behind an OpenAI-compatible endpoint, which has to cite the timestamps it used.

Six policies fill the same memory:

| policy | keeps | evicts | CLIP runs on | detector runs on |
|---|---|---|---|---|
| `every_n` | every fifth frame | the oldest | kept frames | kept frames |
| `scene_change` | a frame unlike the last kept one | the oldest | every frame | kept frames |
| `new_class` | a frame with a class not seen for a while | the oldest | kept frames | every frame |
| `importance` | motion plus novelty above a threshold | the lowest score | every frame | kept frames |
| `uniform` | every k-th frame, k doubles when memory is full | frames off the new grid | kept frames | kept frames |
| `coverage` | a frame worth more than the cheapest in memory | the frame its neighbours can best replace | every frame | kept frames |

`coverage` is this project's own design. A remembered frame stands for the
stretch of stream between its two neighbours. Dropping it costs

    span * (floor + change)

where `span` is the length of that stretch in seconds and `change` is the
cosine distance to the more similar neighbour. `floor` (0.05) is the change
assumed even where nothing seems to move, so a long still stretch keeps some
frames. A full memory admits a frame only if it is worth more than the cheapest
one there. That bar rises as the stream gets longer.

`uniform` is the strongest baseline that never looks at the picture. It keeps
frames from the whole stream, while `every_n`, `scene_change` and `new_class`
keep the most recent ones.

## How it was measured

**Data.** Development: 50 questions on three films, 46 of them with a time
window. Held out: 67 questions on four films, about moments drawn at random
with a fixed seed. `data/README.md` has the sources and the rules. The settings
of `coverage`, the measure and the comparison were written down and committed
before the held-out questions were first run, and nothing was changed after.

**Measure.** A question scores when retrieval puts at least one frame from its
window in front of the answering model. That is an upper bound on the accuracy
any answering model can reach with that memory, and it needs no language model.
Films are sampled at one frame per second, about 640 frames per held-out film.
Each run is repeated from eight starting frames half a second apart, because
where the sampling starts changes which frames survive.

**Models.** YOLOX-Nano and CLIP ran once over each film on GitHub Actions
(ubuntu-latest, ONNX Runtime 1.32, CPU execution provider), and the policies
replay those recordings from `data/features/`. The recordings carry no timings.

    uv run python scripts/compare_policies.py heldout

## Results on the held-out questions

Share of 67 questions with evidence offered, in percent, by frames remembered
per film. Keeping every frame gives 73.1.

| policy | 25 | 50 | 100 | 200 | mean |
|---|---|---|---|---|---|
| `every_n` | 20.9 | 38.2 | 60.6 | 75.6 | 48.8 |
| `scene_change` | 21.3 | 34.9 | 56.5 | 68.5 | 45.3 |
| `new_class` | 26.9 | 43.3 | 57.5 | 57.5 | 46.3 |
| `importance` | 27.6 | 44.0 | 53.7 | 55.4 | 45.2 |
| `uniform` | 38.8 | 60.3 | 72.0 | 76.3 | 61.8 |
| `coverage` | 39.4 | 52.6 | 71.6 | 78.2 | 60.4 |

`coverage` minus each other policy, in points, averaged over the four budgets,
with a paired 95% bootstrap interval over questions:

| against | all films (67) | the two single-take films (24) |
|---|---|---|
| `every_n` | +11.6 (4.4, 18.9) | +9.0 (-0.3, 17.7) |
| `scene_change` | +15.2 (6.0, 24.3) | +15.1 (-3.4, 32.9) |
| `new_class` | +14.2 (4.8, 23.4) | +5.1 (-13.4, 23.7) |
| `importance` | +15.3 (7.2, 23.4) | +26.3 (10.0, 43.2) |
| `uniform` | -1.4 (-6.5, 3.6) | +0.4 (-4.8, 5.5) |

What each part of `coverage` adds, measured by taking it out:

| part | all films | single take | development, all films |
|---|---|---|---|
| time (`span`) | +7.3 (2.4, 12.2) | +12.0 (2.7, 21.7) | +8.7 (3.9, 13.7) |
| `floor` | +3.1 (0.3, 6.0) | +6.6 (2.0, 11.3) | +4.6 (2.0, 7.5) |
| picture (`change`) | 0.0 (-4.3, 4.5) | +5.1 (-1.3, 11.8) | +7.0 (3.3, 11.1) |
| admission bar | -1.7 (-5.5, 2.1) | +6.1 (2.3, 10.0) | +1.8 (-1.3, 4.8) |

The admission bar is there for cost: at 100 frames per film it cuts detector
calls from 2562 to 935. A bonus for frames with the first or last sighting of
an object class was tried on the development questions, did not help and is off.

## Reading the results

- **Spreading memory over time is what matters.** It is the largest part of
  `coverage`, and it is all of `uniform`. Both keep frames from the whole stream.
- **`uniform` is the default.** On the held-out questions it is level with
  `coverage`, and at a budget of 100 it runs CLIP on 916 of 2562 frames where
  `coverage` runs it on all of them.
- **A hundred frames do nearly the work of all of them.** `uniform` with 100
  frames per film offers evidence for 72.0% of the questions, keeping about 640
  frames per film for 73.1%.

## Behaviour on a live stream

Measured on GitHub Actions (ubuntu-latest, 4 cores, OpenCV 5.1) with a memory of 200
frames. A 32x16 pixel embedding takes the place of the detector and CLIP, because
the queue, the reconnects and the memory bounds are what is measured. Growth in
memory use compares the second quarter of a run with the end of it, after warm-up;
the 60-minute process went from 73.5 to 83.4 MB overall.
MediaMTX serves an
H.264 stream that ffmpeg publishes, OpenCV reads it over TCP, and the policy is
`coverage`. In the 24-hour scenario the frames are generated and both `coverage`
and `uniform` run. Raw data: `results/soak/`.

    uv run python -m tests.soak steady --minutes 60

| scenario | what happened | result | commit |
|---|---|---|---|
| steady, 60 minutes at 10 frames per second | 35,982 frames sampled | 0 dropped, 0 reconnects, memory use up 1.2 MB | 2941bc3 |
| overload, 10 frames per second into room for 2.5 | 1,189 sampled, 885 dropped and counted | delay at most 3.21 s with a queue of 8 | ed20911 |
| publisher gone 8 s, server gone 15 s, server hung 20 s | reconnected each time | frames back after 11.1, 19.1 and 23.1 s | ed20911 |
| server gone for good, `--reconnect 20` | run ended after 35 s, 15 s of it with a stream | the 66 remembered frames kept | ed20911 |
| 24 hours at 2 frames per second, replayed without waiting | 172,800 frames | 200 frames in memory, memory use up 0.1 MB | ed20911 |

**A full queue drops the new frame.** The delay is then at most the queue length
plus one, times the time per frame: 3.6 s in the overload run, where the longest
was 3.21 s. Every sampled frame is delivered, still queued or counted as dropped.

**A lost stream is reopened** after pauses that grow from 0.5 to 10 s, for as long as
`--reconnect` allows. Stream time keeps running, so an outage is a gap in the
timestamps and not a shift.

**A silent stream counts as lost after 5 s.** The outage run found that OpenCV
returns frames still held by the decoder when a read times out. They would have
been stamped with the time after the wait, so evidence would have pointed at the
wrong moment. `svu` discards them. A hang can interrupt the stream twice, because
the server first serves what is left of the old session. The times in the table run
from the first lost frame to final recovery.

**Nothing grows with the stream.** Items are bounded by the budget, the queue by its
length and the eviction log by 10,000 entries. `coverage` spends 0.078 ms per frame on
its decision with 200 items in memory.

## Rejected

- **YOLOv8**: its weights are AGPL-3.0.
- **The int8 CLIP export**: ONNX Runtime has no CUDA kernel for
  `DynamicQuantizeLinear`, so part of the graph would leave the GPU.
- **A learned keep policy**: with 46 development questions to learn from it would
  fit those questions, and `uniform` needs no training.
- **Public video question sets**: those with timestamps are built on web or
  television video that cannot be redistributed.
- **Blocking a camera when the queue is full**: a camera cannot be paused, so the
  delay would grow for as long as the overload lasts.
- **Dropping the oldest queued frame instead of the new one**: the delay is
  bounded by the queue length either way, and the reader stays the only thread that
  writes to the queue.
