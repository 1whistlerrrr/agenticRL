"""
Single-GPU Agentic RAG demo.

This script keeps the core idea of the project, but trims the setup down to a
small retrieval-augmented SFT run that can finish on one 32G GPU.
It records metrics and writes a resume-friendly report to disk.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from rich import print
from rich.logging import RichHandler
from rich.traceback import install
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import swanlab
except Exception:  # pragma: no cover - optional dependency
    swanlab = None

# Ensure the project root is importable when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path = [p for p in sys.path if p not in {"", str(Path.cwd()), str(Path(__file__).resolve().parent)}]

from demo.src.medical_demo_dataset import build_medical_dataset
from demo.src.mini_demo_dataset import get_mini_demo_dataset
from src.utils.utils import load_config, set_random_seed, setup_logging

load_dotenv()
install()


ANSWER_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S | re.I)
STOP_PATTERNS = (
    "</answer>",
    "\nHuman:",
    "\nUser:",
    "\nAssistant:",
    "\n<|im_end|>",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the single-GPU Agentic RAG demo.")
    parser.add_argument(
        "--config",
        type=str,
        default="demo/config/config_single_gpu_demo.yaml",
        help="Path to the demo config file.",
    )
    return parser.parse_args()


def resolve_dtype(device: torch.device, cfg) -> torch.dtype:
    if device.type == "mps":
        return torch.float16
    if device.type != "cuda":
        return torch.float32
    dtype_name = getattr(cfg.training, "torch_dtype", "bfloat16")
    if dtype_name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def setup_device() -> Tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"✅ Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        return device, dtype

    if torch.backends.mps.is_available():
        print("✅ Using Apple Silicon (MPS)")
        return torch.device("mps"), torch.float16

    print("⚠️  No GPU detected, falling back to CPU")
    return torch.device("cpu"), torch.float32


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]+", "", text)
    return text.strip()


def build_prompt(tokenizer, sample: Dict[str, object]) -> str:
    if "messages" in sample and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            sample["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
    return sample["prompt"]


def extract_answer(text: str) -> str:
    match = ANSWER_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    lower = text.lower()
    for marker in ("answer:", "final answer:", "答案：", "答案:"):
        idx = lower.find(marker)
        if idx != -1:
            text = text[idx + len(marker) :]
            break
    stop_positions = [len(text)]
    for pattern in STOP_PATTERNS:
        pos = text.find(pattern)
        if pos != -1:
            stop_positions.append(pos)
    cut = min(stop_positions)
    text = text[:cut]
    text = text.splitlines()[0] if text.strip() else text
    return text.strip()


def is_structured_output(text: str) -> bool:
    has_reasoning = re.search(r"<reasoning>.*?</reasoning>", text, re.S | re.I) is not None
    has_answer = re.search(r"<answer>.*?</answer>", text, re.S | re.I) is not None
    return has_reasoning and has_answer


def score_answer(pred_text: str, gold_answer: str) -> Tuple[bool, bool, str]:
    pred_answer = extract_answer(pred_text)
    exact = normalize_text(pred_answer) == normalize_text(gold_answer)
    return exact, is_structured_output(pred_text), pred_answer


def token_overlap_score(text_a: str, text_b: str) -> float:
    a_tokens = set(re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", text_a.lower()))
    b_tokens = set(re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", text_b.lower()))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / max(len(a_tokens), len(b_tokens))


def compute_reward(sample: Dict[str, object], pred_text: str, exact: bool, structured: bool) -> Dict[str, float]:
    evidence = str(sample.get("evidence", ""))
    pred_answer = extract_answer(pred_text)
    evidence_overlap = token_overlap_score(pred_answer, evidence)
    answer_reward = 1.0 if exact else 0.0
    format_reward = 1.0 if structured else 0.0
    retrieval_reward = evidence_overlap
    total_reward = 0.7 * answer_reward + 0.2 * format_reward + 0.1 * retrieval_reward
    return {
        "answer_reward": answer_reward,
        "format_reward": format_reward,
        "retrieval_reward": retrieval_reward,
        "total_reward": total_reward,
    }


def build_sft_example(tokenizer, prompt: str, target: str, max_seq_len: int) -> Dict[str, torch.Tensor]:
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    target_ids = tokenizer(target + tokenizer.eos_token, add_special_tokens=False).input_ids

    max_prompt_len = max_seq_len - len(target_ids)
    if max_prompt_len < 1:
        raise ValueError("Target text is too long for the configured max_seq_len.")
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def collate_single(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = batch[0].keys()
    return {key: torch.stack([item[key] for item in batch], dim=0) for key in keys}


def count_parameters(model) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_model_and_tokenizer(cfg, device: torch.device, dtype: torch.dtype):
    model_name = cfg.model.name
    use_4bit = bool(getattr(cfg.training, "use_4bit", False)) and device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_4bit:
        from transformers import BitsAndBytesConfig

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=getattr(cfg.qlora, "bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(getattr(cfg.qlora, "bnb_4bit_use_double_quant", False)),
            bnb_4bit_compute_dtype=dtype,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            quantization_config=quant_config,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        base_model = base_model.to(device)

    base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    if bool(getattr(cfg.training, "use_lora", True)):
        lora_cfg = LoraConfig(
            r=int(getattr(cfg.lora, "r", 8)),
            lora_alpha=int(getattr(cfg.lora, "lora_alpha", 16)),
            target_modules=list(getattr(cfg.lora, "target_modules", ["q_proj", "v_proj"])),
            lora_dropout=float(getattr(cfg.lora, "lora_dropout", 0.05)),
            bias=str(getattr(cfg.lora, "bias", "none")),
            task_type=str(getattr(cfg.lora, "task_type", "CAUSAL_LM")),
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()
    else:
        model = base_model

    total_params, trainable_params = count_parameters(model)
    print(f"📦 Parameters: total={total_params:,}, trainable={trainable_params:,}")

    return model, tokenizer


def evaluate(model, tokenizer, eval_samples, device, max_new_tokens: int) -> Dict[str, float]:
    model.eval()
    total = 0
    exact_match = 0
    format_ok = 0
    latency_sum = 0.0
    reward_sum = 0.0
    generations: List[Dict[str, str]] = []

    with torch.no_grad():
        for sample in eval_samples:
            prompt = build_prompt(tokenizer, sample)
            enc = tokenizer(
                prompt,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=512,
            ).to(device)

            start = time.perf_counter()
            generated = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            latency_sum += time.perf_counter() - start

            generated_text = tokenizer.decode(generated[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            gold_answer = sample["answer"]
            exact, structured, pred_answer = score_answer(generated_text, gold_answer)
            reward_parts = compute_reward(sample, generated_text, exact, structured)

            total += 1
            if exact:
                exact_match += 1
            if structured:
                format_ok += 1
            reward_sum += reward_parts["total_reward"]

            generations.append(
                {
                    "question": sample["question"],
                    "gold_answer": gold_answer,
                    "evidence": sample.get("evidence", ""),
                    "pred_text": generated_text,
                    "pred_answer": pred_answer,
                    "exact": exact,
                    "structured": structured,
                    "reward": reward_parts["total_reward"],
                    "answer_reward": reward_parts["answer_reward"],
                    "format_reward": reward_parts["format_reward"],
                    "retrieval_reward": reward_parts["retrieval_reward"],
                }
            )

    return {
        "exact_match": exact_match / total if total else 0.0,
        "format_accuracy": format_ok / total if total else 0.0,
        "reward": reward_sum / total if total else 0.0,
        "avg_latency_sec": latency_sum / total if total else 0.0,
        "predictions": generations,
    }


def train(
    model,
    tokenizer,
    train_samples,
    device: torch.device,
    cfg,
    output_dir: Path,
    swanlab_run=None,
) -> Dict[str, float]:
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.training.learning_rate),
        betas=(0.9, 0.999),
        weight_decay=float(getattr(cfg.training, "weight_decay", 0.0)),
    )

    grad_accum = int(getattr(cfg.training, "gradient_accumulation_steps", 1))
    max_seq_len = int(getattr(cfg.training, "max_seq_length", 512))
    max_train_steps = int(getattr(cfg.training, "train_steps", 20))
    save_interval = int(getattr(cfg.training, "save_interval", 5))
    max_grad_norm = float(getattr(cfg.training, "max_grad_norm", 1.0))

    use_cuda_amp = device.type == "cuda" and resolve_dtype(device, cfg) == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda_amp)

    losses: List[float] = []
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    start_time = time.perf_counter()

    train_cycle = list(train_samples)
    for step in range(max_train_steps):
        sample = train_cycle[step % len(train_cycle)]
        prompt = build_prompt(tokenizer, sample)
        batch = build_sft_example(tokenizer, prompt, sample["target"], max_seq_len)
        batch = {k: v.unsqueeze(0).to(device) for k, v in batch.items()}

        with torch.autocast(device_type=device.type, dtype=resolve_dtype(device, cfg), enabled=device.type != "cpu"):
            outputs = model(**batch)
            loss = outputs.loss / grad_accum

        if use_cuda_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        losses.append(loss.item() * grad_accum)

        if (step + 1) % grad_accum == 0 or (step + 1) == max_train_steps:
            if use_cuda_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=max_grad_norm,
            )
            if use_cuda_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % save_interval == 0 or global_step == 1:
                adapter_dir = output_dir / "checkpoints" / f"step-{global_step:04d}"
                adapter_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(adapter_dir)
                tokenizer.save_pretrained(adapter_dir)

        if swanlab_run is not None:
            swanlab_run.log(
                {
                    "train/loss": float(loss.item() * grad_accum),
                    "train/step_loss": float(loss.item() * grad_accum),
                    "train/learning_rate": float(cfg.training.learning_rate),
                },
                step=step + 1,
            )

        print(f"step={step + 1:03d}/{max_train_steps} loss={loss.item() * grad_accum:.4f}")

    elapsed = time.perf_counter() - start_time
    mean_loss = float(np.mean(losses)) if losses else math.nan

    return {
        "train_steps": max_train_steps,
        "train_time_sec": elapsed,
        "mean_train_loss": mean_loss,
        "optimizer_steps": global_step,
    }


def write_report(output_dir: Path, run_info: Dict[str, object]) -> None:
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    md_path = output_dir / "resume_summary.md"
    before = run_info["before"]
    after = run_info["after"]
    train = run_info["train"]
    hardware = run_info["hardware"]
    model = run_info["model"]

    md = f"""# Single-GPU Agentic RAG Demo Report

## Run Summary
- Model: `{model['name']}`
- Dataset: `{run_info['dataset']['name']}` ({run_info['dataset']['train_size']} train / {run_info['dataset']['eval_size']} eval)
- Hardware: `{hardware['device']}` | dtype: `{hardware['dtype']}`
- LoRA rank: `{run_info['lora']['r']}`
- Train steps: `{train['train_steps']}`
- Gradient accumulation: `{run_info['training']['gradient_accumulation_steps']}`

## Metrics
| Metric | Before | After |
|---|---:|---:|
| Exact match | {before['exact_match']:.3f} | {after['exact_match']:.3f} |
| Format accuracy | {before['format_accuracy']:.3f} | {after['format_accuracy']:.3f} |
| Reward | {before['reward']:.3f} | {after['reward']:.3f} |
| Avg latency (s) | {before['avg_latency_sec']:.3f} | {after['avg_latency_sec']:.3f} |

## Optimization Methods
- LoRA / optional QLoRA to reduce trainable parameters
- Gradient checkpointing to reduce activation memory
- Mixed precision on GPU
- Gradient accumulation to stabilize small-batch training
- Short max sequence length and tiny retrieval dataset to keep the demo runnable on one GPU

## Resume Bullets
- Built a single-GPU Agentic RAG demo with local retrieval, LoRA fine-tuning, and automatic metric logging.
- Ran a compact end-to-end training/evaluation loop that records exact match, format accuracy, latency, and peak GPU memory.
- Optimized the pipeline with gradient checkpointing, mixed precision, and small-batch accumulation for a 32G GPU budget.
- Added a badcase export step so failed predictions can be fed back into the next run as hard examples.
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)


def save_badcases(output_dir: Path, predictions: List[Dict[str, object]]) -> Path:
    """Persist badcases so the next run can replay them."""
    badcase_path = output_dir / "badcases.jsonl"
    badcases = []
    for item in predictions:
        if item.get("exact") and item.get("structured"):
            continue
        badcases.append(
            {
                "question": item["question"],
                "gold_answer": item["gold_answer"],
                "pred_answer": item["pred_answer"],
                "pred_text": item["pred_text"],
                "evidence": item.get("evidence", ""),
                "reward": item.get("reward", 0.0),
                "exact": item.get("exact", False),
                "structured": item.get("structured", False),
            }
        )

    with badcase_path.open("w", encoding="utf-8") as f:
        for row in badcases:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return badcase_path


def get_swanlab_settings(cfg) -> Dict[str, object]:
    raw = getattr(cfg, "swanlab", False)
    if isinstance(raw, bool):
        return {"enable": raw}
    if hasattr(raw, "toDict"):
        return raw.toDict()
    if isinstance(raw, dict):
        return raw
    return {}


def init_swanlab_if_needed(cfg, cfg_dict: Dict[str, object], output_dir: Path):
    settings = get_swanlab_settings(cfg)
    if not settings.get("enable", False):
        return None
    if swanlab is None:
        print("⚠️ SwanLab 未安装，跳过在线记录")
        return None

    project_name = settings.get("project") or cfg.project.name
    experiment_name = settings.get("experiment_name") or cfg.experiment.name
    mode = settings.get("mode", None)

    init_kwargs = {
        "project": project_name,
        "experiment_name": experiment_name,
        "config": cfg_dict,
        "mode": mode,
        "logdir": str(output_dir / "swanlab"),
    }
    init_kwargs = {k: v for k, v in init_kwargs.items() if v is not None}

    try:
        return swanlab.init(**init_kwargs)
    except TypeError:
        fallback_kwargs = {
            "project": project_name,
            "name": experiment_name,
            "config": cfg_dict,
            "mode": mode,
        }
        fallback_kwargs = {k: v for k, v in fallback_kwargs.items() if v is not None}
        return swanlab.init(**fallback_kwargs)


def load_dataset_bundle(cfg, output_dir: Path):
    dataset_name = getattr(cfg.dataset, "name", "mini-demo")
    if dataset_name in {"medical-demo", "medical-reward-demo", "medical"}:
        data_flywheel = getattr(cfg, "data_flywheel", None)
        badcase_dir = None
        if data_flywheel is not None:
            badcase_dir_value = getattr(data_flywheel, "badcase_dir", None)
            if badcase_dir_value:
                badcase_dir = Path(badcase_dir_value)
            elif bool(getattr(data_flywheel, "use_previous_badcases", False)):
                badcase_dir = output_dir.parent

        train_size = int(getattr(cfg.dataset, "train_size", 24))
        eval_size = int(getattr(cfg.dataset, "num_eval", 8))
        corpus_limit = int(getattr(cfg.dataset, "corpus_limit", 400))
        badcase_mix_ratio = float(getattr(data_flywheel, "badcase_mix_ratio", 0.3)) if data_flywheel else 0.0
        seed = int(cfg.experiment.random_seed)
        return build_medical_dataset(
            split="train",
            train_size=train_size,
            eval_size=eval_size,
            corpus_limit=corpus_limit,
            badcase_dir=badcase_dir,
            badcase_mix_ratio=badcase_mix_ratio,
            seed=seed,
        )

    if dataset_name == "mini-demo":
        return get_mini_demo_dataset(eval_size=int(cfg.dataset.num_eval))

    raise ValueError(f"Unknown dataset name: {dataset_name}")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg_dict = cfg.toDict() if hasattr(cfg, "toDict") else dict(cfg)

    now = dt.datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(getattr(cfg.project, "output_dir", "demo_runs")) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir, level=logging.INFO)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, ensure_ascii=False, indent=2)

    set_random_seed(int(cfg.experiment.random_seed))
    device, default_dtype = setup_device()
    dtype = resolve_dtype(device, cfg) if device.type != "cpu" else default_dtype

    swanlab_run = init_swanlab_if_needed(cfg, cfg_dict, output_dir)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        try:
            torch.mps.reset_peak_memory_stats()
        except Exception:
            pass

    train_dataset, eval_dataset = load_dataset_bundle(cfg, output_dir)
    train_samples = [train_dataset[i] for i in range(len(train_dataset))]
    eval_samples = [eval_dataset[i] for i in range(len(eval_dataset))]

    print(
        f"📚 Dataset ready: {len(train_samples)} train / {len(eval_samples)} eval "
        f"(retrieval-augmented mini QA)"
    )

    model, tokenizer = load_model_and_tokenizer(cfg, device, dtype)

    max_new_tokens = int(getattr(cfg.training.generation, "max_new_tokens", 64))
    before = evaluate(model, tokenizer, eval_samples, device, max_new_tokens=max_new_tokens)
    print(
        f"Before training: EM={before['exact_match']:.3f}, "
        f"Format={before['format_accuracy']:.3f}, "
        f"Reward={before['reward']:.3f}, "
        f"Latency={before['avg_latency_sec']:.3f}s"
    )
    if swanlab_run is not None:
        swanlab_run.log(
            {
                "eval/before_exact_match": before["exact_match"],
                "eval/before_format_accuracy": before["format_accuracy"],
                "eval/before_reward": before["reward"],
                "eval/before_latency_sec": before["avg_latency_sec"],
            },
            step=0,
        )

    train_stats = train(model, tokenizer, train_samples, device, cfg, output_dir, swanlab_run=swanlab_run)

    after = evaluate(model, tokenizer, eval_samples, device, max_new_tokens=max_new_tokens)
    print(
        f"After training: EM={after['exact_match']:.3f}, "
        f"Format={after['format_accuracy']:.3f}, "
        f"Reward={after['reward']:.3f}, "
        f"Latency={after['avg_latency_sec']:.3f}s"
    )
    badcase_path = save_badcases(output_dir, after["predictions"])
    if swanlab_run is not None:
        swanlab_run.log(
            {
                "eval/after_exact_match": after["exact_match"],
                "eval/after_format_accuracy": after["format_accuracy"],
                "eval/after_reward": after["reward"],
                "eval/after_latency_sec": after["avg_latency_sec"],
                "eval/badcase_count": len([p for p in after["predictions"] if not (p["exact"] and p["structured"]) ]),
            },
            step=int(train_stats.get("optimizer_steps", 0)),
        )

    peak_mem_gb = None
    if device.type == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated() / 1024**3
    elif device.type == "mps":
        try:
            peak_mem_gb = torch.mps.driver_allocated_memory() / 1024**3
        except Exception:
            peak_mem_gb = None

    run_info = {
        "timestamp": timestamp,
        "model": {"name": cfg.model.name},
        "dataset": {
            "name": getattr(cfg.dataset, "name", "mini-demo"),
            "train_size": len(train_samples),
            "eval_size": len(eval_samples),
        },
        "hardware": {
            "device": str(device),
            "dtype": str(dtype).replace("torch.", ""),
            "peak_memory_gb": peak_mem_gb,
        },
        "training": {
            "learning_rate": float(cfg.training.learning_rate),
            "gradient_accumulation_steps": int(getattr(cfg.training, "gradient_accumulation_steps", 1)),
            "max_seq_length": int(getattr(cfg.training, "max_seq_length", 512)),
            "use_4bit": bool(getattr(cfg.training, "use_4bit", False)),
        },
        "lora": {
            "r": int(getattr(cfg.lora, "r", 8)),
            "alpha": int(getattr(cfg.lora, "lora_alpha", 16)),
        },
        "before": before,
        "train": train_stats,
        "after": after,
        "artifacts": {
            "badcases": str(badcase_path),
        },
    }

    if peak_mem_gb is not None:
        run_info["hardware"]["peak_memory_gb"] = round(float(peak_mem_gb), 3)

    write_report(output_dir, run_info)

    if swanlab_run is not None:
        swanlab_run.log(
            {
                "final/exact_match": after["exact_match"],
                "final/format_accuracy": after["format_accuracy"],
                "final/reward": after["reward"],
                "final/latency_sec": after["avg_latency_sec"],
                "final/peak_memory_gb": run_info["hardware"]["peak_memory_gb"],
            },
            step=int(train_stats.get("optimizer_steps", 0)),
        )
        try:
            swanlab_run.finish()
        except Exception:
            pass

    print(f"✅ Metrics saved to: {output_dir / 'metrics.json'}")
    print(f"✅ Resume summary saved to: {output_dir / 'resume_summary.md'}")
    print(f"✅ Badcases saved to: {badcase_path}")
    print(f"✅ Checkpoints saved under: {output_dir / 'checkpoints'}")


if __name__ == "__main__":
    main()
