# GPU runbook

The runs that need a CUDA GPU, in order. Each names what it needs, how long to
expect and which file it writes. The times are estimates.

## Machine

- NVIDIA GPU with 24 GB, for example an RTX 4090 or A10G. vLLM takes about 80%
  of it with the 7B model, the detector and CLIP need under 2 GB.
- Linux, a driver for CUDA 12 or newer, Python 3.12+, `uv`, 40 GB of free disk.
- For step 6 a webcam, or any camera with an RTSP address.

Work from a clean checkout of `main`: every result row records the commit.

## 1. Install (10 minutes)

```bash
uv sync --extra cuda
```

```bash
uv run svu models && uv run svu data
```

## 2. Model tests (1 minute)

```bash
uv run pytest -m gpu
```

Must report 1 passed. A skip means the driver was not found. Writes no file.

## 3. Answering model (10 minutes, then leave it running)

In a second terminal:

```bash
uvx vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --gpu-memory-utilization 0.8
```

In the first:

```bash
export SVU_OPENAI_MODEL=Qwen/Qwen2.5-7B-Instruct
```

## 4. Demo (2 minutes)

```bash
uv run svu demo --save results/demo.json
```

Three questions, each with an answer and evidence lines. Writes
`results/demo.json`.

## 5. Accuracy per GPU-second (about 1 hour)

```bash
uv run svu eval
```

Writes `results/eval.csv`, `results/eval.json` and `results/answers/`. The models run once per film, then 25 combinations of policy and
budget are asked 50 questions each.

Check the replay against live models (10 minutes). The row must agree with its
replayed twin on `items_kept`; `accuracy` may differ by a question or two:

```bash
uv run svu eval --policies uniform --budgets 100 --no-cache
```

The same on the held-out questions (about 1 hour):

```bash
uv run svu eval --questions data/questions_heldout.json --out results/heldout
```

Writes `results/heldout/eval.csv`, `eval.json` and `answers/`.

## 6. Webcam (1 hour)

```bash
uv run svu run 0 --max-frames 7200 --max-items 200 --progress 600 --save results/webcam.json --ask "When did a person last appear?"
```

Writes `results/webcam.json`; the counts are under `run.ingest` and `run.memory`.
For a camera on the network, unplug it for ten seconds once: the run goes on and
`reconnects` is 1.

`results/webcam.json` holds no pictures, but it does list what was seen and when.
Read it before committing it.

## 7. Picture of the page with real answers (10 minutes)

With the answering model from step 3 running, start the page on the street film and wait
until it says "finished":

```bash
uv run svu ui data/clips/TripDown1905.mp4 --max-items 100
```

In another terminal:

```bash
uv run --group browser playwright install chrome
```

```bash
uv run --group browser python scripts/ui_picture.py "When is a cyclist riding along the street?" --need-answer
```

Writes `docs/ui.jpg`, and fails if the model gave no answer. Then change the caption in
`README.md`: name the GPU and the answering model, and drop the sentence about the
recorded run.

## 8. Record

Commit `results/` on a branch, add the tables to `README.md` and `docs/writeup.md`,
and open a pull request.
