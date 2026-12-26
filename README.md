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

A camera or stream works the same way; a live source drops frames when the
queue is full instead of waiting, and the drops are counted. Ctrl-C ends the
stream and then answers from what was remembered:

```bash
uv run svu run 0 --policy importance --max-items 200 --max-frames 600 --ask "When did a person last appear?"
```

```bash
uv run svu run rtsp://camera/stream --policy scene_change --max-bytes 5000000 --save memory.json --decisions
```

`--save` writes the memory items, the eviction log, every keep or drop
decision and the answers as JSON.

## Results

Accuracy on the 50 questions in `data/questions.json` over three public
domain films (Prelinger Archives, archive.org), scored as described in
`data/README.md`. Keep-everything is the baseline. GPU-seconds are the model
time, including pre- and post-processing, charged for the policy's decisions
and for the frames it kept. Each command writes its row, with the commit and
the GPU name, to `results/eval.json` and `results/eval.csv`, and every answer
with its evidence to `results/answers/`.

| policy | budget (items per film) | accuracy | GPU-seconds | accuracy per GPU-second | hardware | commit | command |
|---|---|---|---|---|---|---|---|
| keep_all (baseline) | unlimited | | | | | | `uv run svu eval --policies keep_all` |
| every_n | 25 | | | | | | `uv run svu eval --policies every_n --budgets 25` |
| scene_change | 25 | | | | | | `uv run svu eval --policies scene_change --budgets 25` |
| new_class | 25 | | | | | | `uv run svu eval --policies new_class --budgets 25` |
| importance | 25 | | | | | | `uv run svu eval --policies importance --budgets 25` |
| every_n | 100 | | | | | | `uv run svu eval --policies every_n --budgets 100` |
| scene_change | 100 | | | | | | `uv run svu eval --policies scene_change --budgets 100` |
| new_class | 100 | | | | | | `uv run svu eval --policies new_class --budgets 100` |
| importance | 100 | | | | | | `uv run svu eval --policies importance --budgets 100` |

`uv run svu eval` with no arguments runs every policy at budgets of 25, 50,
100 and 200 items. The models run once per film and the sweep replays what
they produced; `--no-cache` runs them live instead, to check the replay.

Each wrong answer is attributed to the stage that lost it: the frame was never
sampled, it was forgotten, it was remembered but not retrieved, or it was
offered and the model still answered wrongly. Only the second is the price of
a memory policy.

## Design

The hard problem is deciding, as each frame arrives and under a fixed item
and byte budget, whether to remember it and what to evict, before the
questions are known.

- **Ingest.** OpenCV reads in its own thread and samples at a target rate
  into a bounded queue. A file waits when the queue is full; a camera or RTSP
  stream drops and counts, because a camera cannot be paused.
- **Perception.** YOLOX-Nano (80 COCO classes) and CLIP ViT-B/32, both
  through ONNX Runtime on the CUDA execution provider. Perception is lazy: a
  policy pays only for what it needs to decide. `every_n` runs no model on
  frames it skips; `scene_change` embeds every frame but detects only on kept
  ones; `new_class` is the reverse; `importance` embeds every frame.
- **Memory.** Items hold the embedding, the detections, a small JPEG
  thumbnail and the scores that kept them, and the byte budget counts those
  bytes. Every eviction is logged with the frame, the stream time and the
  reason, so a wrong answer can be traced to the frame that was forgotten.
- **Answering.** The question is embedded with the same CLIP text tower and
  retrieved against memory, joined with label and time lookups. The retrieved
  frames go to an OpenAI-compatible chat endpoint, which must cite the
  timestamps it relies on; a citation that is not a remembered frame is
  dropped. The model phrases the answer and cannot invent evidence.

Rejected: YOLOv8 (AGPL-3.0 weights); the int8 CLIP export (ONNX Runtime
has no CUDA kernel for `DynamicQuantizeLinear`, so part of the graph would
leave the GPU); a learned keep policy, until the score that needs no training
has been measured; downloading a public video QA set (the ones with timestamps are built on
web or television video that cannot be redistributed).

## Limits

- One stream at a time, one process. There is no index over memory beyond a
  matrix product, which is fine for thousands of items and not for millions.
- Questions are answered from detections and whole-frame embeddings: counting,
  reading text, and anything that needs tracking an object across frames is
  out of scope.
- The detector knows 80 COCO classes. A question about anything else is
  answered by CLIP similarity alone.
- The eviction policies see only the past. A frame that matters only in
  hindsight is lost once evicted; the eviction log says when.
- `every_n`, `scene_change` and `new_class` evict the oldest frame, so on a
  long stream under a tight budget they remember only the recent past.
- Sweeps over policies replay recorded features rather than re-running the
  models; the charged GPU-seconds are the recorded per-call latencies.
- The question set is small and hand-written, over three films from 1906 to
  1952. `data/README.md` says how the time windows were made and how precise
  they are.

## Resume names

Streaming Video Understanding, Selective Video Memory.
