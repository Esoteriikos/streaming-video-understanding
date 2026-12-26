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

`uniform` was added as the bar to clear. It never looks at the picture. The
first four policies are easy to beat on a long stream because three of them
remember only the recent past.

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

## Where it loses

- **`coverage` does not beat `uniform`.** On the development questions it led by
  7.3 points (2.2, 13.0). On the held-out questions the lead is gone. `uniform`
  runs CLIP on 916 of 2562 frames at a budget of 100 where `coverage` runs it on
  all of them, so `uniform` is the default.
- **Looking at the picture did not pay off.** What helps is spreading memory over
  time. The `change` term was worth 7 points on development and nothing on the
  held-out films.
- **The single-take result is clear only against `importance`.** For the other
  three the interval includes zero. Twenty-four questions are too few.
- **The held-out moments favour things that stay on screen.** They were drawn
  uniformly in time. An event of two seconds is rarely among them, and that is
  where a policy that looks at the picture should do best.
- **Retrieval is a bigger limit than memory at large budgets.** With everything
  kept, 27% of the held-out questions still get no frame from the window. On the
  single-take films it is 58%: CLIP cannot tell one minute of a street from the
  next. With 200 frames kept the score can pass keep-everything, because there
  are fewer lookalikes to pick from.
- **These are upper bounds, not answer accuracy.** Accuracy with a language
  model and GPU-seconds come from `svu eval`; see [gpu-runbook.md](gpu-runbook.md).

## Behaviour on a live stream

@@SOAK@@

## Rejected

- **YOLOv8**: its weights are AGPL-3.0.
- **The int8 CLIP export**: ONNX Runtime has no CUDA kernel for
  `DynamicQuantizeLinear`, so part of the graph would leave the GPU.
- **A learned keep policy**: `uniform` shows how little the picture added here.
  Learning from 46 development questions would fit those questions.
- **Public video question sets**: those with timestamps are built on web or
  television video that cannot be redistributed.
- **Blocking a camera when the queue is full**: a camera cannot be paused, so the
  delay would grow for as long as the overload lasts.
- **Dropping the oldest queued frame instead of the new one**: the delay is
  bounded by the queue length either way, and the reader stays the only thread that
  writes to the queue.

## Limits

- One stream, one process. Memory search is a matrix product, fine for
  thousands of items and not for millions.
- Whole-frame embeddings and 80 COCO classes. Counting, reading text and
  following an object across frames are out of scope.
- A frame that matters only in hindsight is lost once evicted. The eviction log
  says when, for the last 10,000 evictions.
- The questions are few, written by one person, on films from 1905 to 1963. None
  is footage from a fixed security camera.
