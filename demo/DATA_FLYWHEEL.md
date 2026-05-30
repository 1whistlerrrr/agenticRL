# Medical Data Selection and Flywheel

## Why this dataset

For the resume demo, the medical domain is a better fit than generic QA because:

- the project already has a medical corpus under `medical_data/`
- the domain naturally supports retrieval alignment
- the output can be evaluated with answer correctness and format correctness
- the story is closer to production use in a healthcare assistant or medical knowledge assistant

## Data sources used

We keep the demo small and local:

- `medical_data/reward/train.json`
- `medical_data/reward/valid.json`
- `medical_data/reward/test.json`
- `medical_data/pretrain/medical_book_zh.json`
- `medical_data/pretrain/train_encyclopedia.json`

### Why `reward/*.json`

The reward files are ideal for a compact demo because they already provide:

- a user question
- a better answer (`response_chosen`)
- a weaker answer (`response_rejected`)

That gives us:

- a clean supervised target for SFT
- a source of badcases for error analysis
- a simple reward definition for logging

### Why `pretrain/*.json`

The pretrain files provide a medical knowledge corpus that can be used as a local retrieval source:

- `medical_book_zh.json` gives more textbook-style content
- `train_encyclopedia.json` gives encyclopedia-style content

This lets us simulate a small retrieval system without needing an external search service.

## Data selection strategy

The demo does not use the full corpus. Instead it samples a small subset:

- training set: a small number of reward samples
- evaluation set: held-out reward samples
- retrieval corpus: a compact subset of the pretrain files

The selection goal is not scale. The goal is to build a stable, reproducible demo that can run on one GPU and still show a retrieval-aligned workflow.

## Concrete sample design

For the medical demo, the practical selection rule is:

- prefer questions that have a short, clear gold answer
- prefer answers that can be grounded in a short evidence snippet
- keep the dataset small enough that the entire training loop can finish in a few dozen seconds
- keep the answer style stable so the model can learn both content and format

In the shipped demo configuration, this becomes:

- `24` training samples
- `8` evaluation samples
- a compact medical corpus capped at `400` snippets
- badcase replay from the previous run at a `0.25` mix ratio

This is deliberately small, because the point is to prove the workflow and the optimization story, not to chase benchmark scale.

## Data processing pipeline

1. Read the selected medical QA rows.
2. Retrieve a short local evidence passage from the medical corpus by keyword overlap.
3. Build a prompt with:
   - system instruction
   - question
   - `<observation>` evidence block
4. Build the target answer with the expected `<reasoning>` + `<answer>` format.
5. Train the model with LoRA.
6. Evaluate exact match, format accuracy, latency, and reward.
7. Export badcases to JSONL.
8. Use the badcases as hard examples in the next run.

## Badcase definition

A badcase is any prediction that fails one of the following:

- exact answer match
- output format compliance
- reward threshold

For each badcase, we store:

- question
- gold answer
- predicted answer
- raw prediction text
- retrieved evidence
- reward
- exact flag
- structured flag

The most useful badcases are usually:

- correct medical fact, wrong format
- correct format, wrong medical fact
- partially grounded answer that ignores the retrieved evidence

Those are the examples that usually improve the next run the most.

## Why badcases matter

Badcases are useful because they tell us what the model still cannot do well:

- answer the medical question correctly
- follow the structured output format
- stay grounded in the retrieved evidence

They become the highest-value samples for the next round of training.

## Data flywheel

The flywheel is:

1. Run the model on the medical eval set.
2. Save the badcases.
3. Mix a portion of badcases into the next training round.
4. Retrain the adapter.
5. Re-evaluate and compare metrics.

This creates a simple but realistic improvement loop:

- the model sees its own failures
- the next dataset is stronger than the previous one
- the run history becomes a traceable experiment chain

In this demo, the flywheel is intentionally lightweight:

- the corpus is local
- retrieval is keyword based
- badcases are stored as JSONL
- the next run can replay a fraction of failures as hard examples

That makes it easy to explain in an interview while still being honest about the scale of the system.

## How to explain it in an interview

You can say:

> I used a small medical QA corpus with local retrieval evidence. Each run exports badcases, and those failed samples are mixed into the next round as hard examples. This lets the dataset improve iteratively, which is a lightweight data flywheel for retrieval-aligned medical QA.

## SwanLab metrics to watch

For each run, track:

- `train/loss`
- `eval/exact_match`
- `eval/format_accuracy`
- `eval/reward`
- `eval/latency`
- `hardware/peak_memory_gb`

This is enough to support a clear experiment story in the resume and in the interview.

## Example run outcome

The final medical run that was tracked in SwanLab produced:

- `Exact Match`: `0.000 -> 0.750`
- `Format Accuracy`: `0.000 -> 1.000`
- `Reward`: `0.000 -> 0.728`
- `Avg Latency`: `1.433 s -> 1.063 s`
- `Peak Memory`: `1.409 GB`

This is a strong resume-friendly result because it shows both functional improvement and resource efficiency.
