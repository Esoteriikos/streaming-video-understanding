# streaming-video-understanding

Watches a live video stream through a budgeted memory and answers questions
about it with frame timestamps as evidence. The question it answers: how much
of a stream can be forgotten while the answers stay correct?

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
the answering model more often than the four policies that react to single
frames. Share of questions with evidence offered, in percent:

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
frames. Data: [results/policies](results/policies). Method, intervals and
ablations: [docs/writeup.md](docs/writeup.md).

### Live streams

@@LIVE@@

### Accuracy per GPU-second

Answers scored on the 50 questions in `data/questions.json`; a right answer
also needs a cited frame from the right moment. Each command writes its row to
`results/eval.csv`. `uv run svu eval` runs all of them, and
[docs/gpu-runbook.md](docs/gpu-runbook.md) gives the steps.

| policy | items per film | accuracy | GPU-seconds | accuracy per GPU-second | hardware | commit | command |
|---|---|---|---|---|---|---|---|
| keep_all (baseline) | unlimited | | | | | | `uv run svu eval --policies keep_all` |
| every_n | 25 | | | | | | `uv run svu eval --policies every_n --budgets 25` |
| scene_change | 25 | | | | | | `uv run svu eval --policies scene_change --budgets 25` |
| new_class | 25 | | | | | | `uv run svu eval --policies new_class --budgets 25` |
| importance | 25 | | | | | | `uv run svu eval --policies importance --budgets 25` |
| uniform | 25 | | | | | | `uv run svu eval --policies uniform --budgets 25` |
| coverage | 25 | | | | | | `uv run svu eval --policies coverage --budgets 25` |
| every_n | 100 | | | | | | `uv run svu eval --policies every_n --budgets 100` |
| scene_change | 100 | | | | | | `uv run svu eval --policies scene_change --budgets 100` |
| new_class | 100 | | | | | | `uv run svu eval --policies new_class --budgets 100` |
| importance | 100 | | | | | | `uv run svu eval --policies importance --budgets 100` |
| uniform | 100 | | | | | | `uv run svu eval --policies uniform --budgets 100` |
| coverage | 100 | | | | | | `uv run svu eval --policies coverage --budgets 100` |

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
redistributing them. [data/README.md](data/README.md) lists each source.

## Resume names

Streaming Video Understanding, Selective Video Memory.
