"""
Medical Agentic RAG demo dataset.

This module builds a small retrieval-aligned medical QA dataset from the local
medical corpus under ``medical_data/``. It also supports optional badcase
augmentation so that failed predictions from previous runs can be recycled into
the next training round.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from datasets import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SYSTEM_PROMPT_MEDICAL = """
你是一名医疗检索增强助手。用户会给出一个医学问题，同时系统会提供一段本地检索证据。
请你严格依据证据回答，输出格式必须为：
<reasoning>...</reasoning><answer>...</answer>
如果证据不足，也要基于证据谨慎回答，不要编造。
""".strip()


EMBEDDED_MEDICAL_QA = [
    {
        "question": "血热的临床表现是什么?",
        "response_chosen": "初发或复发病不久。皮疹发展迅速，常见丘疹、斑丘疹、斑片，潮红、鲜红或深红色，伴瘙痒、心烦口渴、大便秘结、小便短黄。",
        "response_rejected": "建议多喝水，休息几天观察。",
    },
    {
        "question": "帕金森叠加综合征的辅助治疗有些什么？",
        "response_chosen": "综合治疗；康复训练；生活护理指导；低频重复经颅磁刺激治疗",
        "response_rejected": "多吃补品就可以了。",
    },
    {
        "question": "卵巢癌肉瘤的影像学检查有些什么？",
        "response_chosen": "超声检查、MR检查、CT检查等影像学检查可用于辅助判断。",
        "response_rejected": "只需要简单测一下体温。",
    },
    {
        "question": "精子生成减少的病因是什么？",
        "response_chosen": "支持细胞错位",
        "response_rejected": "多喝热水即可恢复。",
    },
    {
        "question": "治疗阳痿吃什么药呢？",
        "response_chosen": "需要先区分早泄、阳痿等不同情况，主要考虑肾阳虚衰、心脾损伤等病机，建议先明确诊断再治疗。",
        "response_rejected": "可以随便吃抗生素。",
    },
    {
        "question": "两只脚明显大小不一样，腿也不一样粗，该怎么办？",
        "response_chosen": "人的器官没有完全对称，只要健康就好；若担心可做进一步检查。",
        "response_rejected": "这一定是严重外伤。",
    },
    {
        "question": "什么是低血糖?",
        "response_chosen": "低血糖通常指血糖低于正常范围，可能出现心慌、出汗、乏力、头晕等表现。",
        "response_rejected": "低血糖就是血压太低。",
    },
    {
        "question": "高血压常见表现有哪些？",
        "response_chosen": "头晕、头痛、心悸、乏力等，但很多患者早期没有明显症状。",
        "response_rejected": "一定会发烧。",
    },
    {
        "question": "心梗的医学名称是什么？",
        "response_chosen": "心肌梗死",
        "response_rejected": "心肌炎。",
    },
    {
        "question": "缺氧时人体最需要补充什么气体？",
        "response_chosen": "氧气",
        "response_rejected": "氮气。",
    },
    {
        "question": "血糖里的主要糖是什么？",
        "response_chosen": "葡萄糖",
        "response_rejected": "果糖。",
    },
    {
        "question": "心脏有几个腔室？",
        "response_chosen": "4",
        "response_rejected": "2",
    },
]


EMBEDDED_MEDICAL_CORPUS = [
    "血热多属阳盛则热之实性，常见皮疹、潮红、心烦口渴、大便秘结、小便短黄等症。",
    "帕金森叠加综合征可采用综合治疗、康复训练、生活护理指导及低频重复经颅磁刺激治疗。",
    "卵巢癌肉瘤的影像学检查包括超声、MR和CT等。",
    "精子生成减少可见于支持细胞错位等情况。",
    "人的器官并不完全对称，左右脚大小差异不一定代表疾病，但需要结合检查判断。",
    "低血糖常见心慌、出汗、乏力、头晕等症状。",
    "高血压常见头晕、头痛、心悸、乏力，部分患者早期症状不明显。",
    "心肌梗死是心梗的医学名称。",
    "人体缺氧时需要补充氧气以维持呼吸与代谢。",
    "葡萄糖是血液中的主要糖类物质。",
    "人类心脏共有四个腔室。",
]


def _read_jsonl(path: Path, limit: int | None = None) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", "", text)
    return text


def _tokenize(text: str) -> List[str]:
    text = _normalize(text)
    chunks = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text)
    tokens: List[str] = []
    for chunk in chunks:
        if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
            tokens.extend(list(chunk))
            tokens.extend([chunk[i : i + 2] for i in range(max(0, len(chunk) - 1))])
        else:
            tokens.append(chunk)
    return tokens


def _score_relevance(question: str, evidence: str) -> int:
    q_tokens = set(_tokenize(question))
    e_tokens = set(_tokenize(evidence))
    score = len(q_tokens & e_tokens)
    # Reward overlapping medical keywords a bit more strongly.
    for keyword in ("病", "药", "治疗", "检查", "症状", "诊断", "术后", "影像", "心", "肺", "肝", "肾", "血", "糖"):
        if keyword in question and keyword in evidence:
            score += 2
    return score


def load_medical_corpus(corpus_limit: int = 400) -> List[str]:
    """Load a compact local medical knowledge base for retrieval."""
    corpus_paths = [
        PROJECT_ROOT / "medical_data" / "pretrain" / "medical_book_zh.json",
        PROJECT_ROOT / "medical_data" / "pretrain" / "train_encyclopedia.json",
    ]
    snippets: List[str] = []
    per_file_limit = max(1, corpus_limit // len(corpus_paths))

    for path in corpus_paths:
        if not path.exists():
            continue
        rows = _read_jsonl(path, limit=per_file_limit)
        for row in rows:
            text = row.get("text", "").strip()
            if text:
                snippets.append(text)

    if not snippets:
        snippets.extend(EMBEDDED_MEDICAL_CORPUS)

    # Keep the corpus small and deterministic.
    return snippets[:corpus_limit]


def retrieve_evidence(question: str, corpus: Sequence[str]) -> str:
    if not corpus:
        return ""
    best_text = corpus[0]
    best_score = -1
    for text in corpus:
        score = _score_relevance(question, text)
        if score > best_score:
            best_score = score
            best_text = text
    # Shorten the evidence so prompts stay within budget.
    return best_text[:700]


def _build_prompt(question: str, evidence: str) -> str:
    user_prompt = f"""
问题：{question}

本地检索证据：
<observation>
{evidence}
</observation>

请基于证据回答问题，输出一个简洁的 <reasoning> 和一个 <answer>。
""".strip()
    return "\n".join(
        [
            SYSTEM_PROMPT_MEDICAL,
            user_prompt,
        ]
    ) + "</query>"


def _build_target(answer: str) -> str:
    return f"<reasoning>根据检索证据可以直接作答。</reasoning><answer>{answer}</answer>"


def _build_message(question: str, evidence: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT_MEDICAL},
        {
            "role": "user",
            "content": f"""
问题：{question}

本地检索证据：
<observation>
{evidence}
</observation>

请基于证据回答问题，输出一个简洁的 <reasoning> 和一个 <answer>。
""".strip(),
        },
    ]


def load_medical_qa_pool(
    split: str = "train",
    sample_size: int = 32,
    seed: int = 42,
) -> List[dict]:
    """Load a small Q&A pool from the reward dataset.

    The reward set is useful here because it already contains strong vs weak
    medical answers, which makes it handy for demo training and badcase mining.
    """
    reward_path = PROJECT_ROOT / "medical_data" / "reward" / f"{split}.json"
    if reward_path.exists():
        rows = _read_jsonl(reward_path)
    else:
        rows = list(EMBEDDED_MEDICAL_QA)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:sample_size]


def load_badcases(badcase_dir: Path | None, limit: int = 32) -> List[dict]:
    """Load previous failed predictions so the next run can replay them."""
    if badcase_dir is None or not badcase_dir.exists():
        return []
    files = sorted(badcase_dir.glob("**/badcases.jsonl"), reverse=True)
    if not files:
        return []
    return _read_jsonl(files[0], limit=limit)


def build_medical_dataset(
    split: str = "train",
    train_size: int = 24,
    eval_size: int = 8,
    corpus_limit: int = 400,
    badcase_dir: Path | None = None,
    badcase_mix_ratio: float = 0.3,
    seed: int = 42,
) -> Tuple[Dataset, Dataset]:
    corpus = load_medical_corpus(corpus_limit=corpus_limit)
    train_pool = load_medical_qa_pool("train", sample_size=max(train_size * 4, 64), seed=seed)
    eval_pool = load_medical_qa_pool("valid", sample_size=max(eval_size * 2, 16), seed=seed + 1)

    badcases = load_badcases(badcase_dir, limit=max(4, train_size))
    if badcases:
        mix_n = max(1, int(train_size * badcase_mix_ratio))
        for item in badcases[:mix_n]:
            train_pool.append(
                {
                    "question": item["question"],
                    "response_chosen": item.get("gold_answer", item.get("response_chosen", "")),
                    "response_rejected": item.get("pred_answer", item.get("response_rejected", "")),
                }
            )

    def _format(row: dict) -> dict:
        question = row["question"].strip()
        answer = row.get("response_chosen", "").strip()
        evidence = retrieve_evidence(question, corpus)
        return {
            "messages": _build_message(question, evidence),
            "prompt": _build_prompt(question, evidence),
            "target": _build_target(answer),
            "question": question,
            "answer": answer,
            "evidence": evidence,
            "rejected": row.get("response_rejected", ""),
        }

    train_rows = [_format(row) for row in train_pool[:train_size]]
    eval_rows = [_format(row) for row in eval_pool[:eval_size]]

    return Dataset.from_list(train_rows), Dataset.from_list(eval_rows)


if __name__ == "__main__":
    train_ds, eval_ds = build_medical_dataset()
    print(f"train={len(train_ds)} eval={len(eval_ds)}")
    print(train_ds[0]["question"])
    print(train_ds[0]["evidence"][:200])
