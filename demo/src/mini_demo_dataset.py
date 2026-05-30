"""
Tiny agentic RAG demo dataset for a single-GPU run.

This dataset is intentionally small and self-contained so the demo can run on
one GPU with LoRA/optional QLoRA, while still showing a retrieval-augmented
prompting flow and measurable before/after metrics.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import Dataset

# Ensure the repository root is importable when executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SYSTEM_PROMPT_DEMO = """
You are a compact Agentic RAG assistant.
The user may receive a local retrieval result inside <observation> ... </observation>.
Use the evidence to answer the question.
Respond in exactly this format:
<reasoning>...</reasoning><answer>...</answer>
""".strip()


def build_prompt(messages: List[Dict[str, str]]) -> str:
    """Minimal prompt builder that does not depend on the full project stack."""
    return "\n".join(msg["content"].strip() for msg in messages) + "</query>"


DEMO_KB: List[Dict[str, str]] = [
    {
        "question": "What is the normal body temperature in Celsius?",
        "answer": "37",
        "evidence": "Normal human body temperature is about 37 degrees Celsius.",
    },
    {
        "question": "Which organ pumps blood through the body?",
        "answer": "heart",
        "evidence": "The heart pumps blood throughout the body.",
    },
    {
        "question": "What is the medical term for high blood pressure?",
        "answer": "hypertension",
        "evidence": "High blood pressure is called hypertension.",
    },
    {
        "question": "Which vitamin is primarily obtained from sunlight?",
        "answer": "vitamin D",
        "evidence": "Sunlight helps the skin synthesize vitamin D.",
    },
    {
        "question": "What is the largest organ in the human body?",
        "answer": "skin",
        "evidence": "The skin is the largest organ in the human body.",
    },
    {
        "question": "What gas do humans breathe in to survive?",
        "answer": "oxygen",
        "evidence": "Humans need oxygen for respiration.",
    },
    {
        "question": "What is the sugar called that is found in blood?",
        "answer": "glucose",
        "evidence": "Glucose is the main sugar found in blood.",
    },
    {
        "question": "What is the medical term for difficulty breathing?",
        "answer": "dyspnea",
        "evidence": "Difficulty breathing is called dyspnea.",
    },
    {
        "question": "How many chambers are there in the human heart?",
        "answer": "4",
        "evidence": "The human heart has four chambers.",
    },
    {
        "question": "What is the medical term for a heart attack?",
        "answer": "myocardial infarction",
        "evidence": "A heart attack is medically called myocardial infarction.",
    },
    {
        "question": "Which blood component carries oxygen?",
        "answer": "red blood cells",
        "evidence": "Red blood cells carry oxygen in the blood.",
    },
    {
        "question": "What is the medical term for low blood sugar?",
        "answer": "hypoglycemia",
        "evidence": "Low blood sugar is called hypoglycemia.",
    },
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def retrieve_evidence(question: str, kb: List[Dict[str, str]] | None = None) -> str:
    """A tiny keyword retriever to mimic a local knowledge search."""
    kb = kb or DEMO_KB
    question_terms = set(re.findall(r"[a-zA-Z0-9]+", question.lower()))
    best_item = kb[0]
    best_score = -1

    for item in kb:
        evidence_terms = set(re.findall(r"[a-zA-Z0-9]+", item["evidence"].lower()))
        score = len(question_terms & evidence_terms)
        if score > best_score:
            best_score = score
            best_item = item

    return best_item["evidence"]


def build_demo_prompt(question: str, evidence: str) -> str:
    user_prompt = f"""
Question: {question}

Retrieved evidence:
<observation>
{evidence}
</observation>

Use the evidence to answer the question.
Return one concise <reasoning> block and one <answer> block.
""".strip()
    return build_prompt(
        [
            {"role": "system", "content": SYSTEM_PROMPT_DEMO},
            {"role": "user", "content": user_prompt},
        ]
    )


def build_demo_target(answer: str) -> str:
    return f"<reasoning>The retrieved evidence is sufficient.</reasoning><answer>{answer}</answer>"


def get_mini_demo_dataset(eval_size: int = 4) -> Tuple[Dataset, Dataset]:
    """Return train/eval splits as HuggingFace datasets."""
    formatted_data = []
    for item in DEMO_KB:
        evidence = retrieve_evidence(item["question"], DEMO_KB)
        formatted_data.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_DEMO},
                    {
                        "role": "user",
                        "content": f"""
Question: {item["question"]}

Retrieved evidence:
<observation>
{evidence}
</observation>

Use the evidence to answer the question.
Return one concise <reasoning> block and one <answer> block.
""".strip(),
                    },
                ],
                "prompt": build_demo_prompt(item["question"], evidence),
                "target": build_demo_target(item["answer"]),
                "question": item["question"],
                "answer": item["answer"],
                "evidence": evidence,
            }
        )

    eval_size = max(1, min(eval_size, len(formatted_data) - 1))
    train_data = formatted_data[:-eval_size]
    eval_data = formatted_data[-eval_size:]

    return Dataset.from_list(train_data), Dataset.from_list(eval_data)


if __name__ == "__main__":
    train, eval_data = get_mini_demo_dataset()
    print(f"Mini dataset loaded: {len(train)} train, {len(eval_data)} eval samples")
    print("\nFirst training sample:")
    print(train[0]["question"])
    print("Answer:", train[0]["answer"])
    print("Evidence:", train[0]["evidence"])
