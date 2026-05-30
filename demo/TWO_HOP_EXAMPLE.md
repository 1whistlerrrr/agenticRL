# 真实两跳数据清洗全流程讲解

## 📝 真实数据举例

### 样本数据概览

**文件名**：`data/nq_hotpotqa_train_multi_2/train.parquet`

**第0条真实样本**：
```
【问题】：
1. total number of death row inmates in the us?
2. big little lies season 2 how many episodes?

【答案】：
1. 2,718
2. seven
```

---

## 🔍 原始数据的结构（清洗前）

### 完整字段

从 parquet 读取出来的原始 Python 对象：
```python
{
    # 1. 数据来源标识
    "data_source": "nq",
    
    # 2. 核心输入（嵌套结构！）
    "prompt": array([
        {
            "role": "user",
            "content": """You will answer multiple complex questions using iterative reasoning, ...
                         Answer the following questions: 
                         total number of death row inmates in the us?; 
                         big little lies season 2 how many episodes?"""
        }
    ], dtype=object),
    
    # 3. 能力标签
    "ability": "fact-reasoning",
    
    # 4. 答案信息（又一个嵌套 ndarray！）
    "reward_model": {
        "ground_truth": {
            "target": array([
                array(['2,718'], dtype=object),    # 问题1答案
                array(['seven'], dtype=object)     # 问题2答案
            ], dtype=object)
        },
        "style": "rule"
    },
    
    # 5. 额外信息
    "extra_info": {
        "indices": array([0, 1]),
        "split": "train"
    }
}
```

---

## 🔄 两跳数据怎么保证合理？

### 问题本身就是"两跳"的！

看这两个问题是**独立但并存**的，本质是让模型按顺序回答：

| 跳数 | 问题 | 说明 |
|------|------|------|
| 第1跳 | `total number of death row inmates in the us?` | 需要查美国死刑犯人数 |
| 第2跳 | `big little lies season 2 how many episodes?` | 需要查《大小谎言》第二季集数 |

**关键点**：
- 这个数据集的 `multi_2`/`multi_4`/`multi_6`/`multi_8` 版本，**跳数指的是需要回答的独立问题数量**
- 不是 A→B→C 的链式推理，而是「并行/顺序处理多个问题」的多跳推理
- `extra_info["indices"]` 字段记录着问题编号 `[0, 1]`，显式标着这是两跳

---

## 🧹 详细清洗步骤（每一步都说明）

### 第一步：读取原始数据

代码位置：[`src/data/prepare_dataset.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py#L226)

```python
# 用 HuggingFace 的 datasets 加载 parquet
dataset = load_dataset("parquet", data_files={
    "train": "data/nq_hotpotqa_train_multi_2/train.parquet"
})
```

### 第二步：处理 `prompt` 字段（最关键！）

**问题**：原始 `prompt` 是 **`numpy.ndarray` 嵌套 `dict`**，直接喂给模型不行。

**代码**：
```python
def format_example(example):
    prompt_msgs = example["prompt"]
    
    # 1. 处理 ndarray → list/dict
    if isinstance(prompt_msgs, np.ndarray):
        prompt_msgs = prompt_msgs.tolist()
    
    # 2. 取 dict 列表的第0项的 content（真正的文本）
    if isinstance(prompt_msgs, list) and len(prompt_msgs) > 0:
        prompt_content = prompt_msgs[0]['content']
    else:
        prompt_content = str(prompt_msgs)
```

**结果**：
原来的 numpy 嵌套对象，变成了**纯文本**：
```
"You will answer multiple complex questions using iterative reasoning...
Answer the following questions: 
total number of death row inmates in the us?; 
big little lies season 2 how many episodes?"
```

### 第三步：处理 `reward_model.ground_truth.target`

**问题**：答案在 **`ndarray` 嵌套 `ndarray`** 里！结构是：
```
array([
    array(['2,718'], dtype=object), 
    array(['seven'], dtype=object)
], dtype=object)
```

**代码**：
```python
# 1. 获取 target 数组
targets = example["reward_model"]["ground_truth"]["target"]

# 2. 处理外层 ndarray → list
if isinstance(targets, np.ndarray):
    targets = targets.tolist()

# 3. 遍历每个答案，处理内层 ndarray
final_answers = []
for target_list in targets:
    if isinstance(target_list, np.ndarray):
        target_list = target_list.tolist()
    
    if len(target_list) > 0:
        final_answers.append(str(target_list[0]))
    else:
        final_answers.append("")

# 4. 用分号拼接为一个字符串
answer_str = "; ".join(final_answers)   # "2,718; seven"
```

**结果**：答案从嵌套数组变成了单个字符串 `2,718; seven`

### 第四步：组装成统一格式

```python
return {
    "prompt": prompt_content,        # 纯文本输入
    "answer": answer_str,            # 纯文本答案
    "question": ""                   # 这个样本问题已经在 prompt 里了，所以空着
}
```

---

## 📊 清洗前后对比

### 清洗前（原始）
```python
{
    "data_source": "nq",
    "prompt": array([{"content": "You will answer...", "role": "user"}]),
    "ability": "fact-reasoning",
    "reward_model": {
        "ground_truth": {
            "target": array([
                array(['2,718'], dtype=object),
                array(['seven'], dtype=object)
            ])
        }
    },
    "extra_info": {"indices": array([0, 1]), "split": "train"}
}
```

### 清洗后（最终）
```python
{
    "prompt": "You will answer multiple complex questions using iterative reasoning...
               Answer the following questions: 
               total number of death row inmates in the us?; 
               big little lies season 2 how many episodes?",
    "answer": "2,718; seven",
    "question": ""
}
```

---

## 🔐 怎么保证两跳是"合理"的？

### 1. 数据来源保证

- NQ 和 HotpotQA 都是**公认的多跳问答基准数据集**
- `multi_2` 是数据集官方制作的两跳版本，不是我们随便分的

### 2. 数据结构保证

原始数据的三个标记：
- `"indices": array([0, 1])` → 显式说明是两个问题（两跳）
- `target` 是两个独立答案的数组 → 和问题一一对应
- `ability": "fact-reasoning"` → 明确这是事实推理任务

### 3. 问题设计保证

这两个问题：
```
total number of death row inmates in the us?
big little lies season 2 how many episodes?
```
- 都是**需要检索事实知识**的问题，不是常识
- 需要**分两次思考、两次可能的搜索**，符合 Agent 推理流程
- 没有歧义，答案明确（2,718、seven）

### 4. 我们怎么用这个两跳？

在训练时，模型会学到：
1. 先处理问题1 → 思考/搜索 → 记录答案到 summary
2. 再处理问题2 → 思考/搜索 → 记录答案到 summary  
3. 最后把两个答案用分号连起来输出 `<answer>2,718; seven</answer>`

所以**两跳"合理"是数据本身就保证的**，我们只负责把数据清洗为统一格式，让训练能跑通。

---

## 🎯 和我们 Agent 架构的关系

这个两跳问题，正好对应我们的 Agent 推理流程：

```
用户输入
   ↓
<reasoning> 有两个问题，我先回答第一个... </reasoning>
   ↓
<search> death row inmates us count </search>
   ↓ (工具调用)
<observation> According to ..., there are 2,718 inmates...</observation>
   ↓
<reasoning> 第一个答案是2,718。现在回答第二个... </reasoning>
   ↓
<search> big little lies season 2 episodes </search>
   ↓ (工具调用)
<observation> Season 2 has seven episodes...</observation>
   ↓
<answer>2,718; seven</answer>
```

所以这个数据天然适合训练我们的 Agent！

---

## 💡 面试回答范例

**面试官问："你用的两跳数据是怎么保证合理的？清洗流程具体做了什么？"**

> 好的，我用一条真实数据来说明。我们用的是 NQ-HotpotQA Multi-2 数据集，这是一个公开基准，数据里的两跳本身就是官方标注好的。
>
> 拿第0条数据举例，原始问题是两个：
> 1. 美国死刑犯人数
> 2. 《大小谎言》第二季集数
>
> 原始数据里 `extra_info.indices` 标着 `[0, 1]`，说明这是两跳；`reward_model.ground_truth.target` 是嵌套数组，分别存着两个答案。
>
> 我们清洗时做了三件关键的事：
> 第一，把嵌套的 numpy 数组 prompt 展开为纯文本；
> 第二，把嵌套的答案数组提取出来并用分号拼接成一个字符串；
> 第三，统一转为 `{"prompt": "...", "answer": "..."}` 格式，方便训练。
>
> 两跳的合理性，一是数据来源本身就是权威多跳数据集，二是数据结构显式标记了跳数，三是问题设计本身需要两次独立的检索/推理。
