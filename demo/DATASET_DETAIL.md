# 数据集详解：选型理由 + 清洗前后数据结构

> 本文档对应 JD 第1项（需求与问题定义）和第3项（数据飞轮与治理），详细说明每个数据集为什么选、清洗前的原始结构、清洗后的训练格式。

---

## 📊 数据集总览

本项目共使用 **5 类数据集**：

| # | 数据集 | 选型理由 | 数据量 |
|---|--------|---------|--------|
| 1 | **NQ-HotpotQA Multi**（核心训练集） | 天然多跳推理，匹配 Agent 多步思考需求 | 84,807 条 |
| 2 | **ASearcher**（检索能力训练） | 训练模型自主决定"何时检索"，覆盖多语种/多领域 | 35,583 条 |
| 3 | **MedMCQA**（医学多选题） | 4选项选择题，符合 JD 要求的"顶尖垂直行业专家"后训练目标 | HuggingFace 在线 |
| 4 | **MedQA 中文**（医学4选项） | 中文医学场景覆盖，满足业务多样性 | HuggingFace 在线 |
| 5 | **GSM8K**（数学推理） | 严格的逻辑链条，测试长链路推理天花板 | HuggingFace 在线 |

另有 `medical_data/` 目录下的**中文医学微调数据**，格式独立（instruction-output），约数千条，用于补充 SFT 阶段。

---

## 1️⃣ NQ-HotpotQA Multi（核心训练集）

### 为什么选？

| JD 要求 | 数据集如何满足 |
|---------|-------------|
| 长链路逻辑推理 | 数据集将问题拆解为 2/4/6/8 跳子问题，天然训练模型的多步推理能力 |
| 工具调用能力 | 每题需要多次检索，训练 Agent 在 reasoning/search 之间切换 |
| 验收口径 | reward_model 字段包含 ground_truth.target，提供了明确的验收标准 |

### 版本差异

| 版本 | 目录 | 推理步数 | 适用阶段 |
|------|------|---------|---------|
| Multi-2 | `data/nq_hotpotqa_train_multi_2/` | 2步 | 入门训练 |
| Multi-4 | `data/nq_hotpotqa_train_multi_4/` | 4步 | 常规训练 |
| Multi-6 | `data/nq_hotpotqa_train_multi_6/` | 6步 | 进阶训练 |
| Multi-8 | `data/nq_hotpotqa_train_multi_8/` | 8步 | 挑战训练 |

**curriculum learning 渐进策略：先 2/4 跳 → 后 6/8 跳 → 突破长链路推理天花板**

### 清洗前（原始结构）

`train.parquet` 包含 5 列，**84,807 条**数据：

```python
{
    "data_source": "nq",                  # str: 数据来源标识
    "prompt": [                           # list[dict]: 嵌套的消息列表（含完整推理指令）
        {
            "content": "You will answer multiple complex questions using iterative 
                        reasoning, summarization, and web search...\n\nAt each step, 
                        you will see the questions, a cumulative summary..."
            # ↑ 这是系统指令 + 多跳推理要求，长度约 2000+ chars
        }
    ],
    "ability": "fact-reasoning",          # str: 能力标签
    "reward_model": {                     # dict: 答案与评估信息（嵌套结构）
        "ground_truth": {
            "target": [                   # ndarray: 正确答案列表
                ["2,718"],               # 子问题1的答案
                ["seven"]                # 子问题2的答案
            ]
        },
        "style": "rule"                   # str: 评估方式
    },
    "extra_info": {                       # dict: 元信息
        "indices": [0, 1],
        "split": "train"
    }
}
```

**原始数据的特点：**
- prompt 是嵌套的 list[dict] 结构，不是纯字符串
- reward_model.ground_truth.target 是 **ndarray 嵌套 ndarray**，需要展开
- 答案分散在多个 target 中，是"多答案"结构

### 清洗后（训练格式）

经过 [`prepare_dataset_nq_hotpotqa`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L226) 处理后：

```python
{
    "prompt": "You will answer multiple complex questions using iterative reasoning, 
               summarization, and web search..."   
               # ↑ 展开为纯字符串
               # ↑ 系统自动注入工具说明（Wiki_RAG 等）
               # ↑ 末尾追加 </query>
               # ↓ 此时已包含完整系统提示 + 用户问题 + 工具描述 + 标签格式约束
    ,
    "answer": "2,718",  
              # ↑ 多个 target 用 "; " 拼接为单一字符串
              # ↑ 例：["2,718", "seven"] → "2,718; seven"
    ,
    "question": ""     
              # ↑ NQ-HotpotQA 中 question 信息已嵌入 prompt，此处留空
}
```

**清洗过程中的核心操作：**
1. `prompt` 从 `list[dict]` 展开为纯字符串（取 `prompt_msgs[0]['content']`）
2. `reward_model.ground_truth.target` 从 ndarray 提取，多个答案用 `"; "` 拼接
3. 如果有 test.parquet，拆分 train/eval；否则从 train 中划出 eval

---

## 2️⃣ ASearcher（检索能力训练）

### 为什么选？

| JD 要求 | 数据集如何满足 |
|---------|-------------|
| 检索增强生成 | 专为训练"何时该检索、检索什么"设计 |
| 多领域覆盖 | 包含 10 个测试集（NQ/HotpotQA/TriviaQA/PopQA/Musique 等），全面评估检索能力 |
| 数据飞轮 | 作为检索质量评估的基准数据集 |

### 清洗前（原始结构）

`train.parquet` 包含 2 列，**35,583 条**数据：

```python
{
    "question": "What nationality is the director of film Queensland (Film)?",
                # ↑ str: 原始问题，无需复杂推理链
    "answer": "Australian"
              # ↑ str: 简洁答案
}
```

**原始数据的特点：**
- 结构简单，只有 question 和 answer
- 没有推理链标签，需要我们自己构建（通过系统 prompt 注入）

### 清洗后（训练格式）

经过 [`prepare_dataset_asearcher`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L193) 处理后：

```python
{
    "prompt": "<system instruction>
               When the user asks a question, the assistant should actively solve it...
               Use the following structured tags...
               
               Tool availability:
               [Wiki_RAG]: 使用 Wiki_RAG 这个API交互...
               
               </query>"    
               # ↑ 注入完整的系统指令 + 工具描述
               # ↑ 包含标签体系约束（reasoning/search/backtrack/summary/answer）
               # ↑ 末尾追加 </query> 标记
    ,
    "answer": "Australian",
              # ↑ 保持不变
    "question": "What nationality is the director of film Queensland (Film)?"
              # ↑ 保留原始问题（用于 LLM 评审时的上下文）
}
```

**清洗过程中的核心操作：**
1. 通过 `build_prompt()` 拼接系统 prompt（含标签体系 + 工具描述）和用户问题
2. 通过 `build_system_tools()` 动态注入 Tools.py 中注册的工具描述
3. 用 `\n` 拼合所有消息，末尾追加 `</query>`

---

## 3️⃣ MedMCQA（医学多选题）

### 为什么选？

| JD 要求 | 数据集如何满足 |
|---------|-------------|
| 顶尖垂直行业专家 | 医学专业问答，4选1，要求精确的医学知识 |
| 复杂业务场景 | 需要模型理解复杂医学概念，排除干扰选项 |
| 评测体系 | 4选项结构天然适合 accuracy 评估 |

### 清洗前（原始结构）

从 HuggingFace `medmcqa` 加载：

```python
{
    "question": "Which of the following is the most common cause of...",
                # ↑ str: 医学问题描述
    "opa": "Option A text",     # str: 选项A
    "opb": "Option B text",     # str: 选项B
    "opc": "Option C text",     # str: 选项C
    "opd": "Option D text",     # str: 选项D
    "cop": 2                    
          # ↑ int: 正确答案索引（0=A, 1=B, 2=C, 3=D）
}
```

**原始数据的特点：**
- 答案是索引（cop），不是文本
- 选项是分开的字段（opa/opb/opc/opd），需要拼合

### 清洗后（训练格式）

经过 [`prepare_dataset_medmcqa`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L74) 处理后：

```python
{
    "prompt": "When the user asks a question, the assistant should actively solve it...
               Tags (semantic roles):
               1. <reasoning> ... </reasoning>
               2. <search> ... </search>
               ...
               </system instruction>
               
               Question: Which of the following is the most common cause of...
               Options:
               A. Option A text
               B. Option B text
               C. Option C text
               D. Option D text
               </query>"
               # ↑ 系统指令 + 标签体系 + 工具描述 + 问题 + 选项
    ,
    "question": "Question: Which of the following is the most common cause of...
                 Options:
                 A. Option A text
                 B. Option B text
                 C. Option C text
                 D. Option D text"
                 # ↑ 单独保存完整问题+选项
    ,
    "answer": "Option C text"
              # ↑ 从 cop 索引提取正确选项文本，不再是数字索引
}
```

**清洗过程中的核心操作：**
1. `cop`（索引 0-3）→ 通过 `options[cop]` 转为实际选项文本
2. 选项拼合为 `"A. xxx\nB. xxx\nC. xxx\nD. xxx"` 格式
3. 注入系统 prompt（含标签结构和工具说明）

---

## 4️⃣ MedQA 中文（中文医学4选项）

### 为什么选？

| JD 要求 | 数据集如何满足 |
|---------|-------------|
| 多语种业务场景 | 中文医学场景覆盖 |
| 数据治理 | 与 MedMCQA 形成"中英文双验证"的数据质量闭环 |

### 清洗前（原始结构）

从 HuggingFace `fzkuji/MedQA` 加载（BigBio QA 格式）：

```python
{
    "question": "患者出现胸痛、呼吸困难...",     # str: 中文医学问题
    "choices": ["选项A文本", "选项B文本", "选项C文本", "选项D文本"],  
               # list[str]: 4个选项
    "answer": ["B"]                             # list[str]: 正确答案字母
}
```

### 清洗后（训练格式）

经过 [`prepare_dataset_medqa`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L115) 处理后：

```python
{
    "id": 1,                                  # int: 问题编号
    "prompt": "When the user asks a question...
               </system instruction>
               
               Question: 患者出现胸痛、呼吸困难...
               Options:
               A. 选项A文本
               B. 选项B文本
               C. 选项C文本
               D. 选项D文本
               </query>"
               # ↑ 结构同英文版本
    ,
    "question": "患者出现胸痛、呼吸困难...\n
                 A. 选项A文本\nB. 选项B文本\nC. 选项C文本\nD. 选项D文本",
                 # ↑ 问题 + 选项合并
    "answer": "B"  
              # ↑ 保留字母形式的答案
}
```

**清洗过程中的核心操作：**
1. `choices` list → 通过 `chr(65+j)` 生成 "A. xxx" 格式
2. 如果有 HuggingFace 连接问题，**自动 fallback 到 MedMCQA**（数据治理的容错机制）
3. `eval_size` 条从头部切分作为评估集，剩余为训练集

---

## 5️⃣ GSM8K（数学推理）

### 为什么选？

| JD 要求 | 数据集如何满足 |
|---------|-------------|
| 长链路逻辑推理天花板 | 数学题需要严格的推理链，是测试复杂逻辑的理想基准 |
| 极致可控性 | 有明确的标准答案，不存在主观歧义 |

### 清洗前（原始结构）

```python
{
    "question": "Janet's ducks lay 16 eggs per day...",
                # ↑ str: 数学问题
    "answer": "Janet sells 16 x 3 = 48 duck eggs a day. 
               She eats 18/3 = 6. So each day she has 
               48 - 6 = 42 eggs. #### 42"
              # ↑ str: 完整解题过程 + "#### 最终答案"
}
```

**原始数据的特点：**
- 答案包含完整推理过程（自然语言 CoT），需要用 `####` 分割提取最终答案
- 正确答案隐藏在推理过程末尾

### 清洗后（训练格式）

经过 [`prepare_dataset_gsm8k`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L52) 处理后：

```python
{
    "prompt": "When the user asks a question...\n
               Tags and usage:\n
               1. <reasoning> ... </reasoning>\n
               ...
               </query>"
               # ↑ 注入系统 prompt + 标签体系 + 工具描述
    ,
    "answer": "42"
              # ↑ 通过 extract_answer_from_dataset() 
              # ↑ 提取 "####" 之后的最终答案
}
```

**清洗过程中的核心操作：**
1. `extract_answer_from_dataset()` 从 `"#### 42"` 中提取 `"42"`
2. 推理过程被抛弃（因为本项目用 Agent 自己的推理链替代）

---

## 6️⃣ 补充：中文医学微调数据

位于 `medical_data/finetune/train_zh_0.json`，约数千条中文医学 QA。

### 清洗前（原始结构）

```json
{
    "instruction": "血热的临床表现是什么?",
    "input": "",
    "output": "初发或复发病不久。皮疹发展迅速，呈点滴状、钱币状...（详细答案）"
}
```

标准 instruction-output 格式，用于补充 SFT。

---

## 🔄 数据统一清洗管道流程图

```
                  ┌─────────────┐
                  │  原始数据    │
                  │ (parquet/   │
                  │  json/hf)   │
                  └──────┬──────┘
                         │
         ┌───────────────┼───────────────┐
         │               │               │
    ┌────▼────┐    ┌─────▼──────┐   ┌───▼──────┐
    │ 提取    │    │  构建 prompt│   │ 提取     │
    │ question│    │  = 系统指令 │   │ answer   │
    │         │    │  + 工具描述 │   │          │
    │ NQ:解析 │    │  + 标签约束 │   │ 索引→文本│
    │ 嵌套dict│    │  + 用户问题 │   │ ####→答案│
    │ Med:拼合│    │  + 选项拼接 │   │ ndarray→ │
    │ 选项    │    │  + </query> │   │ str      │
    └────┬────┘    └─────┬──────┘   └───┬──────┘
         │               │               │
         └───────────────┼───────────────┘
                         │
                  ┌──────▼──────┐
                  │  统一格式    │
                  │ {            │
                  │  "prompt":   │
                  │    "系统指令  │
                  │    + 工具描述 │
                  │    + 标签约束 │
                  │    + 用户问题 │
                  │    </query>", │
                  │  "question": │
                  │    "原始问题",│
                  │  "answer":   │
                  │    "标准答案" │
                  │ }            │
                  └──────┬──────┘
                         │
                  ┌──────▼──────┐
                  │  Dataset    │
                  │  .from_list │
                  │  → train +  │
                  │    eval     │
                  └─────────────┘
```

---

## 📐 统一训练格式详解

无论来源是什么，所有数据清洗后都转为 **同一格式**：

```python
{
    "prompt":   str,   # 完整输入：系统提示 + 工具描述 + 标签体系 + 用户问题 + </query>
    "question": str,   # 原始问题（用于 LLM 评审时的上下文）
    "answer":   str    # 标准答案（用于奖励函数计算正确性）
}
```

### prompt 的构成

prompt 是一个完整的字符串，包含以下部分：

```
<system instruction>
  [标签体系说明：reasoning/search/backtrack/summary/answer 的语义和使用规则]
  [严格的格式约束：大小写、标签顺序、标签数量]
  
Tool availability:
  [Wiki_RAG]: 使用 Wiki_RAG 这个API交互. 那么这个 Wiki_RAG API 怎么使用呢? 
  查询维基百科上的信息，支持中英文查询. 参数: {"query": "搜索关键词"} 格式需要是JSON对象.

Behavioral guidance:
  - Be concise, truthful, and helpful.
  - When you backtrack, explicitly state what you changed and why.
  ...
</system instruction>

<query>
[用户问题]
[A. 选项A
 B. 选项B
 C. 选项C
 D. 选项D]    ← 医学数据集才有选项
</query>
```

---

## 🎯 与服务JD的映射关系

| JD 要求 | 本项目的对应实践 | 对应数据集 |
|---------|----------------|-----------|
| **需求转化** | 把"回答准确率"需求转化为推理链任务定义 | 所有数据集统一为 prompt-answer 格式 |
| **方案选型** | 选择 Agent + 标签体系而非纯 RAG | NQ-HotpotQA 支持多跳推理 |
| **数据飞轮** | 清洗管道可复现，多版本数据集管理 | `nq_hotpotqa_train_multi_2/4/6/8` 版本化目录 |
| **垂直行业** | 医学场景专项优化 | MedMCQA + MedQA + medical_data |
| **长链路推理** | 从 2 跳到 8 跳渐进训练 | NQ-HotpotQA Multi 系列 |
| **评测体系** | 多维度 reward（正确性+格式+RAG质量） | 所有 test.parquet + eval 集 |
| **数据治理** | 容错 fallback、parquet 格式、版本追踪 | MedQA → MedMCQA fallback 机制 |

---

## 📊 数据量对比

| 数据集 | 训练集 | 评估集 | 格式 |
|--------|--------|--------|------|
| NQ-HotpotQA Multi-2 | 84,807 | test.parquet | parquet |
| ASearcher | 35,583 | 10个test文件 | parquet |
| MedMCQA | HuggingFace 全量 | 切片 | HF dataset |
| MedQA 中文 | HuggingFace 全量 | 切片 | HF dataset |
| GSM8K | HuggingFace 全量 | 切片 | HF dataset |
| 中文医学微调 | ~数千条 | - | json |

---

## 💡 面试回答范例

**面试官问："你们用了什么数据？为什么选这些？"**

> 我们选了5类数据集。核心是 **NQ-HotpotQA Multi**，因为它是天然的多跳推理数据，有2到8跳的不同版本，我们通过 curriculum learning（先简单后复杂）逐步提升模型的推理能力。这对 JD 要求的"突破长链路逻辑推理天花板"是直接匹配的。
>
> 检索能力训练用的是 **ASearcher**，包含10个领域的测试集，覆盖多语种多场景。医学场景用了 **MedMCQA 和 MedQA**，满足"顶尖垂直行业专家"的要求。
>
> 关键是我们把所有异构数据（嵌套 dict、ndarray、选项索引、数学推理过程）都通过统一的清洗管道转为同一个格式——`{"prompt": ..., "answer": ...}`。这样无论数据来源是什么，训练和奖励计算都是统一的。

**面试官追问："数据清洗具体做了什么？"**

> 以 NQ-HotpotQA 为例，原始数据中 prompt 是嵌套的 list[dict]，答案藏在 reward_model.ground_truth.target 的 ndarray 里。我们做了三步：第一，从嵌套 dict 提取纯文本 prompt；第二，从 ndarray 中展开多个答案并拼接；第三，注入我们自定义的标签体系（reasoning/search/backtrack 等）和工具描述。医学数据还要从索引转为实际选项文本。最终全部转为统一的 Dataset 对象。