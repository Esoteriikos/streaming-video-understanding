# GPU runbook

The runs that need a CUDA GPU, in order. Each names what it needs, how long to
expect and which README row it fills. The times are estimates.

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

Must report 1 passed. A skip means the driver was not found. Fills no row.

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

Three questions, each with an answer and evidence lines. Fills no row; keep
`results/demo.json`.

## 5. Accuracy per GPU-second (about 1 hour)

```bash
uv run svu eval
```

Fills every row of the README table "Accuracy per GPU-second" from
`results/eval.csv`: `accuracy`, `gpu_s`, `accuracy_per_gpu_s`, `hardware`,
`commit`. The models run once per film, then 25 combinations of policy and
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

Add its table from `results/heldout/eval.csv` to `docs/writeup.md`. It fills no
README row.

## 6. Webcam (1 hour)

```bash
uv run svu run 0 --max-frames 7200 --max-items 200 --progress 600 --save results/webcam.json --ask "When did a person last appear?"
```

Fills the webcam row of the README table "Live streams" from `run.ingest` and
`run.memory` in `results/webcam.json`. Pull the cable for ten seconds once: the
run must go on, with `reconnects` at 1.

`results/webcam.json` holds no pictures, but it does list what was seen and when.
Read it before committing it.

## 7. Record

Commit `results/` and the filled README rows on a branch and open a pull request.
