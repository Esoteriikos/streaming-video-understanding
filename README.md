# streaming-video-understanding

Watches a live video stream through a budgeted memory and answers questions
about it with frame timestamps as evidence. The question it answers: how much
of a stream can be forgotten while the answers stay correct?

![The svu page: a 1906 street film with a cyclist beside the question "When is a cyclist riding along the street?", nine remembered frames found for it, a timeline of what memory holds, and a table comparing six memory policies.](docs/ui.jpg)

```bash
uv run svu data TripDown1905 && uv run svu ui --recorded TripDown1905
```

*Each strip in the table is what one policy still remembers of the same 14 minutes:
`uniform` spans the whole ride, `every_n` holds the last four minutes. This is a
recorded run of "A Trip Down Market Street" (1906): the detector and CLIP outputs come
from `data/features/`, memory and search run live, and no answering model is connected,
so the page shows the frames it found and gives no answer.*

The page is optional and listens on 127.0.0.1 only. The recorded run works on any
machine. With a CUDA GPU, `uv run svu ui film.mp4`, `uv run svu ui 0` and `uv run svu ui
rtsp://camera/stream` run the models on a video, a webcam or a stream.

## Quickstart

Needs a CUDA GPU, Python 3.12+, [`uv`](https://docs.astral.sh/uv/) and an
OpenAI-compatible chat endpoint such as vLLM.

```bash
uv sync --extra cuda
```

The extra installs the CUDA and cuDNN libraries ONNX Runtime loads. Leave it
out if the machine already has them.

Start the answering model in another terminal. Any instruct model works; this
one is Apache-2.0. The memory limit leaves room for the detector and CLIP:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --gpu-memory-utilization 0.8
```

```bash
export SVU_OPENAI_MODEL=Qwen/Qwen2.5-7B-Instruct
```

Run the demo: it downloads the detector and CLIP (about 610 MB), a 24 second
public domain clip, ingests it at 2 frames per second into a memory of 12
items and asks three questions:

```bash
uv run svu demo
```

It prints the ingest counts (frames read, sampled, dropped, delivered), the
memory counts (offered, kept, evicted, rejected, bytes), the model time per
stage, the last eviction with its reason, and then each question with its
answer and one line per piece of evidence: timestamp, frame index, the labels
detected there, and why that frame was chosen.

A camera or stream works the same way. If it goes away, `svu` reconnects and
carries on. Ctrl-C ends the stream and then answers from what was remembered:

```bash
uv run svu run 0 --max-items 200 --max-frames 600 --ask "When did a person last appear?"
```

```bash
uv run svu run rtsp://camera/stream --policy coverage --max-bytes 5000000 --save memory.json --decisions
```

`--save` writes the memory items, the eviction log, every keep or drop
decision and the answers as JSON.

## Results

### Remembering the whole stream

`uniform` and `coverage` spread a fixed memory over everything seen so far. On
67 held-out questions about four films, both put the right moment in front of
the answering model more often than the other four policies at every budget.
Share of questions with evidence offered, in percent:

| policy | 25 frames per film | 50 | 100 | 200 | mean |
|---|---|---|---|---|---|
| `every_n` | 20.9 | 38.2 | 60.6 | 75.6 | 48.8 |
| `scene_change` | 21.3 | 34.9 | 56.5 | 68.5 | 45.3 |
| `new_class` | 26.9 | 43.3 | 57.5 | 57.5 | 46.3 |
| `importance` | 27.6 | 44.0 | 53.7 | 55.4 | 45.2 |
| **`uniform`** (default) | 38.8 | 60.3 | 72.0 | 76.3 | 61.8 |
| **`coverage`** | 39.4 | 52.6 | 71.6 | 78.2 | 60.4 |

- With 100 of about 640 frames per film, `uniform` offers evidence for 72.0% of
  the questions; keeping every frame offers it for 73.1%.
- `coverage` leads each of the four by 11.6 to 15.3 points on average, and every
  95% interval is above zero.
- `uniform` gets there with CLIP and the detector on kept frames only: 916 of
  2562 frames at a budget of 100.

```bash
uv run python scripts/compare_policies.py heldout
```

Measured on GitHub Actions (ubuntu-latest, 4 cores) from recorded YOLOX-Nano and
CLIP ViT-B/32 outputs at one frame per second, averaged over eight starting
frames, at commit 69d37ab. Data: [results/policies](results/policies). Method, intervals and
ablations: [docs/writeup.md](docs/writeup.md). `uv run svu eval` scores full answers
on a CUDA machine, step by step in [docs/gpu-runbook.md](docs/gpu-runbook.md).

### Live streams

A camera stream over RTSP, served by MediaMTX, with faults on purpose:

| scenario | what happened | result | commit |
|---|---|---|---|
| steady, 60 minutes at 10 frames per second | 35,982 frames sampled | 0 dropped, 0 reconnects, memory use up 1.2 MB | 2941bc3 |
| overload, 10 frames per second into room for 2.5 | 1,189 sampled, 885 dropped and counted | delay at most 3.21 s with a queue of 8 | ed20911 |
| publisher gone 8 s, server gone 15 s, server hung 20 s | reconnected each time | frames back after 11.1, 19.1 and 23.1 s | ed20911 |
| server gone for good, `--reconnect 20` | run ended after 35 s, 15 s of it with a stream | the 66 remembered frames kept | ed20911 |
| 24 hours at 2 frames per second, replayed without waiting | 172,800 frames | 200 frames in memory, memory use up 0.1 MB | ed20911 |

```bash
uv run python -m tests.soak steady --minutes 60
```

The other scenarios are `overload`, `outage`, `lost` and `endless`; the last one
generates its frames instead of reading a stream.

Measured on GitHub Actions (ubuntu-latest, 4 cores, OpenCV 5.1) with a memory of 200
frames. A 32x16 pixel embedding takes the place of the detector and CLIP, because
the queue, the reconnects and the memory bounds are what is measured. Growth in
memory use compares the second quarter of a run with the end of it, after warm-up;
the 60-minute process went from 73.5 to 83.4 MB overall. Data: [results/soak](results/soak).

## Design

The hard problem is deciding, as each frame arrives and under a fixed item
and byte budget, whether to remember it and what to evict, before the
questions are known.

- **Ingest.** OpenCV reads in its own thread and samples at a target rate
  into a bounded queue. A file waits when the queue is full; a camera or RTSP
  stream drops the frame and counts it, so answers stay close to the present.
  A stream that goes away is reopened with growing pauses while stream time
  keeps running, so later frames carry the right times.
- **Perception.** YOLOX-Nano (80 COCO classes) and CLIP ViT-B/32, both
  through ONNX Runtime on the CUDA execution provider. Perception is lazy: a
  policy pays only for the models it needs to decide, and the detector runs on
  kept frames unless the policy asks for it.
- **Memory.** `uniform` keeps every k-th frame and doubles k when memory is
  full. `coverage` evicts the frame whose neighbours can best stand in for it:
  the stretch of time it covers, times how different it looks. Items hold the
  embedding, the detections and a small JPEG, and the byte budget counts those
  bytes. Every eviction is logged with its reason, so an answer can be traced to
  the frames behind it.
- **Answering.** The question is embedded with the same CLIP text tower and
  retrieved against memory, joined with label and time lookups. The retrieved
  frames go to an OpenAI-compatible chat endpoint, which must cite the
  timestamps it relies on; a citation that is not a remembered frame is
  dropped, so the model cannot invent evidence.

Rejected: YOLOv8, for its AGPL-3.0 weights; the int8 CLIP export, because ONNX
Runtime has no CUDA kernel for `DynamicQuantizeLinear`; a learned keep policy,
because spreading memory over time does the work without training data.

## Licence

The code is MIT, see [LICENSE](LICENSE). YOLOX-Nano weights are Apache-2.0 and
CLIP weights are MIT. The films are downloaded from archive.org on first use and
are not redistributed here. The archive marks them as public domain; four carry
a copyright notice from the time of release, so check their status before
redistributing them. The picture above shows frames of the 1906 film, published in the
United States before 1931 and so out of copyright there. [data/README.md](data/README.md) lists each source.

## Resume names

Streaming Video Understanding, Selective Video Memory.
