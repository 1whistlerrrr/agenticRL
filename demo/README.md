# Single-GPU Demo

This folder now contains a small, real runnable demo for a single 32G GPU.

It keeps the project theme, but trims the workload to:

- a tiny local retrieval corpus
- a small instruction-tuned model
- LoRA fine-tuning, with optional QLoRA
- automatic before/after evaluation
- saved metrics for resume writing
- optional SwanLab online tracking
- medical-domain data selection and badcase flywheel support

## What you get

After one run, the script writes:

- `demo_runs/<timestamp>/metrics.json`
- `demo_runs/<timestamp>/resume_summary.md`
- `demo_runs/<timestamp>/checkpoints/...`

The report includes:

- exact match
- format accuracy
- average generation latency
- peak GPU memory
- optimization methods used

## Recommended setup

Default model:

- `Qwen/Qwen2.5-0.5B-Instruct`

Why this model:

- small enough for one 32G GPU
- still large enough to show the full pipeline
- works well with LoRA and short sequences

If you want to save even more memory, set `training.use_4bit: true` in the config.

For the medical version, use:

- `demo/config/config_medical_demo.yaml`

That version also:

- logs to SwanLab
- exports badcases
- mixes previous badcases into the next run

Example outcome from the tracked medical run:

- Exact match: `0.000 -> 0.750`
- Format accuracy: `0.000 -> 1.000`
- Reward: `0.000 -> 0.728`
- Avg latency: `1.433 s -> 1.063 s`
- Peak memory: `1.409 GB`
- SwanLab project: `https://swanlab.cn/@roseboat/agentic-rag-medical-demo`

## Run

```bash
cd /Users/liuchuyao/Library/Mobile\ Documents/com~apple~CloudDocs/Documents/Code/Agentic-RAG-R1
chmod +x demo/run_single_gpu_demo.sh
./demo/run_single_gpu_demo.sh
```

Or run directly:

```bash
PYTHONPATH=. python demo/src/train_mac_demo.py --config demo/config/config_single_gpu_demo.yaml
```

## Resume-friendly story

This demo is useful for a resume because it gives you real numbers from a complete loop:

- retrieval-augmented prompt construction
- LoRA fine-tuning on a compact dataset
- before/after evaluation
- memory and latency logging
- reward logging and badcase export

Typical bullets you can adapt after the run:

1. Built a single-GPU Agentic RAG demo with local retrieval, LoRA fine-tuning, and automatic metric logging.
2. Optimized the pipeline with gradient checkpointing, mixed precision, and small-batch accumulation to fit on one 32G GPU.
3. Collected exact match, format accuracy, reward, latency, and peak memory from an end-to-end run for deployment-oriented reporting.

## Notes

- The demo is intentionally small. It is meant to prove the pipeline, not to reproduce the full GRPO system.
- The full project still contains the original multi-GPU / GRPO code path.
- If the model download is slow, make sure you have network access or a cached Hugging Face model.
