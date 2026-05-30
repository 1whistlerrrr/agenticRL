# Agentic RAG-R1 数据集详细介绍

本文档详细介绍 Agentic RAG-R1 项目所使用的各类数据集。

---

## 📊 数据集总览

| 数据集名称 | 用途 | 数据量 | 格式 |
|-----------|------|--------|------|
| **NQ-HotpotQA Multi** | 主要训练集 | 多种版本（2/4/6/8跳） | parquet |
| **ASearcher** | 检索能力训练 | 含多领域测试集 | parquet |
| **MedQA** | 医学问答 | 4选项选择题 | json/hf dataset |
| **MedMCQA** | 医学多选题 | A/B/C/D选项 | hf dataset |
| **GSM8K** | 数学推理 | 数学问题 | hf dataset |

---

## 1️⃣ 主要训练数据集：NQ-HotpotQA Multi

这个数据集是项目的核心训练集，存在多个版本（按推理步数区分）。

### 位置
`data/nq_hotpotqa_train_multi_2/`, `data/nq_hotpotqa_train_multi_4/` 等

### 数据格式
```
data/nq_hotpotqa_train_multi_2/
├── train.parquet
└── test.parquet
```

### 数据字段（推测）
```python
{
    "question": "问题内容",
    "answer": "标准答案",
    "decompositions": ["子问题1", "子问题2"],  # 推理步骤分解
    "evidence": ["证据文档1", "证据文档2"]    # 相关检索证据
}
```

### 不同版本区别
- **nq_hotpotqa_train_multi_2**: 2跳推理
- **nq_hotpotqa_train_multi_4**: 4跳推理
- **nq_hotpotqa_train_multi_6**: 6跳推理
- **nq_hotpotqa_train_multi_8**: 8跳推理

数字越大，推理链越长，问题越复杂。

---

## 2️⃣ 检索能力数据集：ASearcher

这个数据集专门用于训练和测试模型的检索能力。

### 位置
`data/ASearcher/`

### 包含的测试集
| 测试集 | 说明 |
|-------|------|
| `test_nq_rand1000.parquet` | Natural Questions (1000条) |
| `test_hotpotqa_rand1000.parquet` | HotpotQA (1000条) |
| `test_triviaqa_rand1000.parquet` | TriviaQA (1000条) |
| `test_popqa_rand1000.parquet` | PopQA (1000条) |
| `test_musique_rand1000.parquet` | Musique (1000条) |
| `test_2wikimultihopqa_rand1000.parquet` | 2WikiMultiHopQA (1000条) |
| `test_bamboogle.parquet` | Bamboogle |
| `test_gaia.parquet` | GAIA 评测 |
| `test_frames.parquet` | Frames |
| `test_xbench_deepsearch.parquet` | XBench DeepSearch |

还有一个训练集：`train.parquet`

---

## 3️⃣ 医学问答数据集

这个项目特别支持医学领域的问答，有两个主要数据集。

### 数据位置
`medical_data/`

```
medical_data/
├── finetune/
│   ├── train_zh_0.json
│   └── train_en_1.json
├── pretrain/
│   └── train_encyclopedia.json
└── reward/
    └── train.json
```

### 中文医学数据（示例）

**文件位置**: `medical_data/finetune/train_zh_0.json`

**数据格式**:
```json
{
    "instruction": "血热的临床表现是什么?",
    "input": "",
    "output": "初发或复发病不久。皮疹发展迅速..."
}
```

**数据样例**:
| 问题 | 答案 |
|------|------|
| "血热的临床表现是什么?" | 详细描述皮疹、脉象等症状 |
| "帕金森叠加综合征的辅助治疗有些什么？" | 综合治疗、康复训练等 |
| "卵巢癌肉瘤的影像学检查有些什么？" | 超声、MR、CT等 |
| "弯曲菌感染的就诊科室是什么？" | 传染科 |
| "宫颈糜烂用什么手术治疗比较好呢？" | 药物治疗、物理治疗等选项 |

---

### MedMCQA（HuggingFace数据集）

**加载方式**: [`src/data/prepare_dataset.py:74`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L74)

**数据格式**（4选项选择题）:
```python
{
    "question": "医学问题描述",
    "opa": "选项A",
    "opb": "选项B",
    "opc": "选项C",
    "opd": "选项D",
    "cop": 2  # 正确答案索引 (0-3)
}
```

**转换后的训练格式**:
```python
{
    "prompt": "System Prompt + 问题 + 选项",
    "question": "完整问题+选项",
    "answer": "正确答案文本"
}
```

---

### MedQA（中文医学4选项）

**加载方式**: [`src/data/prepare_dataset.py:115`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L115)

**数据集来源**: `fzkuji/MedQA` on HuggingFace

**特点**:
- 中文医学问题
- 4个选项
- 大样本量

---

## 4️⃣ 数学推理数据集：GSM8K

**加载方式**: [`src/data/prepare_dataset.py:52`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L52)

**数据集来源**: `openai/gsm8k`

**用途**: 测试模型的数学推理能力

**数据格式**:
```python
{
    "question": "数学问题",
    "answer": "解题过程 + 最终答案"
}
```

---

## 🔧 数据预处理流程

### 统一处理管道 ([`src/data/prepare_dataset.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py))

无论哪个数据集，最后都会被统一处理为以下格式：

```python
{
    "prompt": "包含系统提示和用户问题的完整字符串",
    "question": "原始问题",
    "answer": "标准答案"
}
```

### Prompt 构建过程

1. **系统提示**: 包含工具使用说明、标签格式等
   - Source: [`src/data/prompt.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prompt.py)
   
2. **用户问题**: 原始问题

3. **组合**: 通过 `build_prompt()` 函数组合

### 标签体系

训练模型使用的标签：
- `<reasoning>...</reasoning>` 推理思考
- `<search>...</search>` 搜索查询
- `<observation>...</observation>` 观察/检索结果
- `<backtrack>...</backtrack>` 回溯修正
- `<summary>...</summary>` 总结
- `<answer>...</answer>` 最终答案

---

## 🎯 训练集 vs 评估集

| 用途 | 数据集 | 特点 |
|------|--------|------|
| **训练** | NQ-HotpotQA Multi | 多跳推理，训练 Agent 能力 |
| **评估** | 各数据集的 test 集 | 准确率、格式准确率等 |
| **医学专项** | MedQA / MedMCQA | 4选项医学题 |

### 评估指标
从 [`output_eval/`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/output_eval/) 可以看出：
- **准确率 (Accuracy)**: 65.6%
- **格式准确率**: 标签使用是否正确
- **检索质量**: RAG 相关度

---

## 📦 数据集特点总结

| 特性 | 说明 |
|------|------|
| **多领域** | 通用知识、医学、数学等 |
| **多跳推理** | 从2跳到8跳的推理链 |
| **双语支持** | 中文 + 英文 |
| **结构化输出** | 要求使用特定标签格式 |
| **检索增强** | 需要结合外部知识 |

---

## 🔍 使用示例

### 在配置中选择数据集
```yaml
# src/config/config.yaml
dataset:
    name: "nq_hotpotqa_train_multi_4"  # 或 "medqa", "asearcher" 等
    num_eval: 100
```

### 训练脚本中的使用
```python
# src/train.py
train_dataset, eval_dataset = prepare_dataset(
    "train", 
    config.dataset.name,
    config.dataset.num_eval
)
```

---

## 💡 关键提示

1. **NQ-HotpotQA Multi** 是核心训练集，数字越大越难
2. **医学数据** 有中英文两个版本
3. 所有数据都会被转换为统一的 prompt-answer 格式
4. 评估时会检查答案正确性和格式规范性
