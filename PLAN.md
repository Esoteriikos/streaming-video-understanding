# Plan: streaming-video-understanding

From the roadmap in `Github_Updates/github-roadmap.md`. Standards in `Github_Updates/projects/STANDARDS.md`.

**Key features:** Live ingest, selective memory, questions with timestamps as evidence

## The question

How much of a live video stream can be forgotten while still answering
questions about it correctly?

A stream never ends, but memory and CPU do. A system that watches a camera
for hours has to throw most frames away before it knows which questions will
be asked. This project measures the trade: answer accuracy as a function of
how many frames are kept, how many bytes they occupy, and how many CPU-seconds
were spent choosing them.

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

- `every_n`: keep one frame in N, evict the oldest. The obvious choice.
- `scene_change`: keep a frame when its embedding is far from the last kept one.
- `new_class`: keep a frame when the detector reports a class not seen before,
  or not seen for a while.
- `importance`: keep by a learned-free score of motion (frame difference) plus
  novelty (distance from everything in memory); evict the lowest score.

Every eviction is logged with the reason, so a wrong answer can be traced back
to the frame that was forgotten.

## What done means

Level 1 (works): `uv run svu demo` downloads the two CPU models and a public
domain clip, ingests the clip at a fixed rate with a bounded queue, runs the
detector and CLIP on each sampled frame, fills a budgeted memory, answers the
bundled questions and prints each answer with the frame timestamps it used.
Tests pass locally and in CI; model tests are skipped in CI unless the models
are cached.

Level 2 (measured): accuracy per CPU-second for each policy and budget against
keep-everything on the 50-question set, in `results/` with the command, and a
section on where selective memory loses.

Level 3 (hard part): a policy that beats the four above at the same budget,
with ablations showing each component helps.

Level 4 (proven): webcam and RTSP soak test, queue overflow behaviour under
load, limits stated, write-up.

## Decisions

- **Detector: YOLOX-Nano ONNX** (Apache-2.0 weights from the Megvii release),
  run with ONNX Runtime on CPU. YOLOv8 weights are AGPL-3.0, so they were
  rejected on licence. YOLOX-Nano is 3.6 MB and detects the 80 COCO classes.
- **Embeddings: OpenAI CLIP ViT-B/32**, int8 ONNX export from the
  `Xenova/clip-vit-base-patch32` repository (MIT weights), run with ONNX
  Runtime. PyTorch CPU was rejected: several hundred megabytes of install for
  no speed gain on this machine. Tokenisation uses the `tokenizers` package
  and the repository's `tokenizer.json`.
- **No learned policy at level 1.** Importance is motion plus novelty, both
  computable from what is already in memory. Learning what to keep is level 3.
- **Language model is optional.** Answers come from a `scripted` answerer by
  default, which is deterministic and what the tests and results use. An
  OpenAI-compatible endpoint (`--answerer openai`) can replace it; the
  evidence timestamps are still chosen by retrieval, so the model can only
  phrase the answer, not invent evidence.
- **Evaluation set is constructed, not downloaded.** The public video QA sets
  with timestamps (ActivityNet-QA, NExT-QA, TVQA) are built on YouTube videos
  that cannot be redistributed; Perception Test is CC-BY but far too large for
  a CPU repo. So `data/questions.json` holds 50 questions over three public
  domain films from the Prelinger Archives on archive.org, with ground-truth
  time windows written by hand from frame contact sheets. The clips are
  downloaded on first use and checked by SHA-256.
- **Memory bytes are real bytes**: embedding, detections and thumbnail as
  stored, so a byte budget means something.
