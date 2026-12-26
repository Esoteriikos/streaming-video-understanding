# Plan: streaming-video-understanding

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** Live ingest, selective memory, questions with timestamps as evidence

## Status

Level 1 of 4: code complete, waiting for its first run on a GPU machine
(2026-12-25).

- Built and covered by unit tests: paced ingest with a bounded queue and drop
  accounting, YOLOX-Nano and CLIP ViT-B/32 on the CUDA execution provider, the
  budgeted memory with four policies and an eviction log, retrieval and an
  OpenAI-compatible answerer that cites timestamps, the 50-question set, the
  scorer, the CLI and CI.
- To close level 1: `uv run pytest -m gpu` and `uv run svu demo` on a CUDA
  machine.
- To close level 2: `uv run svu eval` on the same machine, then fill the
  README table from `results/eval.csv` and write up where selective memory
  loses. Consider a fifth policy first: uniform sampling that halves its rate
  whenever memory fills. It covers the whole stream, so it is a stronger
  simple baseline than `every_n`, which keeps only the most recent frames.

## The question

How much of a live video stream can be forgotten while still answering
questions about it correctly?

A stream never ends, but memory and compute do. A system that watches a
camera for hours has to throw most frames away before it knows which
questions will be asked. This project measures the trade: answer accuracy as
a function of how many frames are kept, how many bytes they occupy, and how
many GPU-seconds were spent choosing them.

## The baseline

Process every sampled frame and keep everything. Each kept item holds the
frame's CLIP embedding, its object detections and a small thumbnail. A
question retrieves over all items. This is the accuracy ceiling for the
perception stack used here, and its memory grows linearly with stream length.
Every selective policy is scored against it, at the same frame rate and with
the same models, so the only difference is what was forgotten.

## The hard problem

Deciding, as each frame arrives and under a fixed item and byte budget, whether
to remember it and what to evict, without knowing the future questions.
Policies compared:

- `every_n`: keep one frame in N, evict the oldest. The obvious choice, and
  the cheapest: the models run only on kept frames.
- `scene_change`: keep a frame when its embedding is far from the last kept
  one. Pays for CLIP on every frame, the detector on kept frames only.
- `new_class`: keep a frame when the detector reports a class not seen for a
  while. Pays for the detector on every frame.
- `importance`: keep by a learned-free score of motion (frame difference) plus
  novelty (distance from everything in memory); evict the lowest score.

Perception is lazy: a policy pays only for what it needs to decide, so the
policies differ in GPU-seconds and not only in what they keep. Every eviction
is logged with the reason, so a wrong answer can be traced back to the frame
that was forgotten.

## What done means

Level 1 (works): on a CUDA machine with a vLLM endpoint, `uv run svu demo`
downloads the two models and a public domain clip, ingests it at a fixed rate
through the bounded queue, runs the detector and CLIP on sampled frames,
fills a budgeted memory, answers three questions and prints each answer with
the frame timestamps it used. `svu run 0` or `svu run rtsp://...` does the
same on a camera. Tests pass in CI; model tests are marked `gpu`.

Level 2 (measured): accuracy per GPU-second for each policy and budget
against keep-everything on the 50-question set, in `results/` with the
command, and a section on where selective memory loses.

Level 3 (hard part): a policy that beats the four above at the same budget,
with ablations showing each component helps.

Level 4 (proven): webcam and RTSP soak test, queue overflow behaviour under
load, limits stated, write-up.

## Decisions

- **Detector: YOLOX-Nano ONNX** (Apache-2.0 weights from the Megvii release),
  through ONNX Runtime's CUDA execution provider. YOLOv8 weights are AGPL-3.0
  and were rejected on licence. YOLOX-Nano is 3.6 MB and detects the 80 COCO
  classes; YOLOX-Tiny takes the same input size and is the next step up when
  accuracy matters more than GPU-seconds.
- **Embeddings: OpenAI CLIP ViT-B/32**, fp32 ONNX export from the
  `Xenova/clip-vit-base-patch32` repository (MIT weights), same provider.
  The int8 export was rejected: ONNX Runtime has no CUDA kernel for
  `DynamicQuantizeLinear`, so part of the graph would leave the GPU. Tokenisation uses the `tokenizers` package and the repository's
  `tokenizer.json`.
- **CUDA only.** Sessions are created with the CUDA provider and the code
  checks that the model actually loaded there. There is no other backend.
- **No learned policy at level 1.** Importance is motion plus novelty, both
  computable from what is already in memory. Learning what to keep is level 3.
- **The answering model is any OpenAI-compatible endpoint**, vLLM by
  default. Retrieval chooses the evidence; the model phrases the answer and
  must cite the timestamps it used, and a citation that is not a remembered
  frame is dropped. So the model cannot invent evidence.
- **Evaluation set is constructed, not downloaded.** The public video QA sets
  with timestamps (ActivityNet-QA, NExT-QA, TVQA) are built on web or
  television video that cannot be redistributed; Perception Test is CC-BY but far too large for
  this repo. So `data/questions.json` holds 50 questions over three public
  domain films from the Prelinger Archives on archive.org, with ground-truth
  time windows written by hand from frame contact sheets. The clips are
  downloaded on first use and checked by SHA-256.
- **Memory bytes are real bytes**: embedding, detections and thumbnail as
  stored, so a byte budget means something.
- **Sweeps replay a feature cache.** One pass with the models records every
  frame's embedding, detections and per-call latency; policies and budgets
  are then swept over the cache, charging the recorded latency only where the
  policy would have run the model. `svu eval --no-cache` runs the models live
  and records that as a separate row, which is how the replay is checked.
- **A correct answer needs correct evidence.** A right word with a citation
  outside the ground-truth window scores zero. Each miss is attributed to
  sampling, forgetting, retrieval or the answering model.
- **The held-out run was fixed before it was made (2026-12-26).** `coverage`
  keeps `floor=0.05`, no label bonus, gate on: the first values tried, which the
  development questions gave no reason to change. The measure is the share of
  questions for which retrieval offers a frame from the window, averaged over
  budgets of 25, 50, 100 and 200 frames per film at one frame per second, as a
  paired difference with a 95% bootstrap interval over questions. It is
  reported against every other policy, `uniform` included, for all films and
  for the two single-take films. Whatever it shows is what gets reported.
