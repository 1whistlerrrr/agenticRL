# Development Log

This log records the main iteration path for the single-GPU demo and the medical demo.

## 1. Initial constraint discovery

- Problem: the original repository was centered on a multi-GPU GRPO workflow, which was too heavy for a single 32G GPU demo.
- Change: trimmed the execution path down to a small retrieval-augmented SFT loop, using a tiny Qwen model and LoRA.
- Why: the goal was to make the project demonstrable on one GPU while preserving the core "retrieval + reasoning + answer" idea.
- Result: a runnable demo with small memory footprint and reproducible metrics.

## 2. Remote environment bring-up

- Problem: the AutoDL machine initially reported no GPU device.
- Change: checked the AutoDL instance, waited for the GPU to be attached, then verified `torch.cuda.is_available()`.
- Why: the model download and training could only be evaluated correctly after the GPU was actually available.
- Result: the instance came up as an `RTX 4080 SUPER`, and the demo could run on CUDA.

## 3. Dependency and import issues

- Problem: the remote environment did not have the minimal HF stack installed.
- Change: installed `transformers`, `peft`, `datasets`, `accelerate`, `rich`, `python-dotenv`, `pyyaml`, and `dotmap` in the working Python environment.
- Why: the demo needs tokenizer/model loading, LoRA, dataset handling, and reporting.
- Result: the script could import its dependencies and start loading the model.

- Problem: the `demo/src` package shadowed the repository `src` package, so `src.utils` could not be imported.
- Change: fixed the import path logic so the repository root stays on `sys.path` while the demo package does not shadow it.
- Why: the demo must be runnable directly from the repository root without manual sys.path hacks.
- Result: the training script imported cleanly.

## 4. First working run

- Problem: the first run produced valid outputs but the evaluation metrics were weak.
- Change: expanded the LoRA rank, lengthened the training schedule, and tightened the evaluation/reward extraction logic.
- Why: the model needed enough capacity and training exposure to learn the structure `<reasoning> + <answer>`.
- Result: the next run improved formatting reliability and reduced the output latency.

## 5. Chat template fix

- Problem: the model was being trained on plain concatenated text rather than the Qwen chat template, which hurt answer formatting.
- Change: switched the training and evaluation prompts to `tokenizer.apply_chat_template(...)` when available.
- Why: Qwen-style chat models are more stable when trained in their native message format.
- Result: the format accuracy improved sharply in the second run.

## 6. Parameter tuning rationale

- `learning_rate=5e-5`: small enough to avoid instability, large enough for a tiny dataset to converge quickly.
- `train_steps=72`: enough iterations to let the 0.5B model memorize the small medical demo and learn format.
- `gradient_accumulation_steps=1`: the dataset is tiny, so there was no need to over-complicate the optimization path.
- `max_seq_length=384`: reduced memory pressure while keeping enough room for evidence + answer format.
- `LoRA r=16, alpha=32, target_modules=[q_proj, v_proj, k_proj, o_proj]`: expanded from the earlier narrow adapter to capture more attention behavior and improve instruction following.

## 7. Second working run

- Problem: the demo needed a more resume-friendly metric story, not just "it runs".
- Change: tracked `exact_match`, `format_accuracy`, `reward`, latency, and peak memory, and exported them to a report file.
- Why: resume reviewers care about measurable outcomes and deployment-oriented reporting.
- Result: the run produced a full metrics file and a Markdown summary.

## 8. Medical data upgrade

- Problem: the initial demo dataset was generic and not ideal for telling a medical RAG story.
- Change: created a medical retrieval-aligned dataset from `medical_data/reward/*.json` and a local corpus from `medical_data/pretrain/*.json`.
- Why: the user wanted a medical demo that can support retrieval alignment, badcase analysis, and data flywheel discussion.
- Result: the new dataset keeps the demo small while making it much more credible for medical domain reasoning.

## 9. SwanLab and reward logging

- Problem: the run metrics were only saved to local files.
- Change: added optional SwanLab logging for step loss, evaluation metrics, reward, latency, and peak memory.
- Why: online experiment tracking makes each run traceable and provides a clean history for the interview story.
- Result: every run can now be mirrored to SwanLab and compared across iterations.

## 10. Badcase-driven data flywheel

- Problem: one-off training is not enough if we want an iterative improvement story.
- Change: exported badcases after each run and wired the next run to optionally replay them as hard examples.
- Why: this turns the project into a loop: run -> collect failures -> augment data -> rerun.
- Result: the demo now supports a realistic "data flywheel" narrative.

## 11. SwanLab online tracking and medical final run

- Problem: local JSON reports were useful, but they were not enough to show a complete experiment history.
- Change: added optional SwanLab logging for loss, exact match, format accuracy, reward, latency, and peak memory, then pushed the medical demo run online.
- Why: a cloud experiment tracker makes it easier to compare iterations, review curves, and prove the project has been actually run rather than only described.
- Result: the final medical run was tracked on SwanLab and achieved:
  - before: `Exact Match = 0.000`, `Format Accuracy = 0.000`, `Reward = 0.000`, `Avg Latency = 1.433 s`
  - after: `Exact Match = 0.750`, `Format Accuracy = 1.000`, `Reward = 0.728`, `Avg Latency = 1.063 s`
  - training: `72` steps, `24.24 s`, `mean loss = 0.2177`
  - hardware: `RTX 4080 SUPER`, `peak memory = 1.409 GB`
  - SwanLab project: `https://swanlab.cn/@roseboat/agentic-rag-medical-demo`
  - SwanLab run: `https://swanlab.cn/@roseboat/agentic-rag-medical-demo/runs/50scm2hvnkk8nq3bfycv3`
