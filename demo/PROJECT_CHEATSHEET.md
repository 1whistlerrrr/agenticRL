# Agentic RAG-R1 项目面试速查表

这是一份面试快速参考，帮助你在面试时快速回忆项目要点。

---

## 🚀 30秒项目介绍

**一句话总结**：
> 我们做了一个Agentic RAG系统，通过GRPO强化学习让大模型学会自主推理、检索、回溯，用LoRA高效微调，在医学/多跳问答上达到65.6%准确率。

**三个核心亮点**：
1. ✨ 完整的Agent推理链（reasoning → search → backtrack → answer）
2. 🎯 GRPO强化学习 + 多维度奖励函数
3. 🚀 高效LoRA微调（仅0.06%参数量）

---

## 📂 核心文件速查

| 功能 | 文件位置 |
|------|---------|
| **核心模型** | [`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py) → `AgenticRAGModel`类 |
| **训练器** | [`src/models/trainer.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/trainer.py) → GRPO实现 |
| **奖励函数** | [`src/models/reward.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward.py) → 多维度奖励 |
| **数据处理** | [`src/data/prepare_dataset.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py) |
| **工具调用** | [`src/utils/Tools.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/utils/Tools.py) → Wiki_RAG |
| **配置文件** | [`src/config/config.yaml`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/config/config.yaml) |
| **已有结果** | [`output_eval/infer/DotMap()/`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/output_eval/infer/DotMap()/) |

---

## 🔑 关键数字记忆

| 指标 | 数值 | 说明 |
|------|------|------|
| **准确率** | 65.6% | 医学/多跳问答 |
| **LoRA参数量** | 0.0597% | 约1.8M可训练参数 |
| **LoRA rank** | 8 | 够用就行，太大反而过拟合 |
| **训练步数** | 按需 | 配置中可调 |
| **奖励权重** | 正确性(3.0) > 格式(~1.0) > RAG质量 |

---

## 🏷️ 标签体系

模型学会的6种标签：
1. `<reasoning>` - 推理思考
2. `<search>` - 搜索查询
3. `<observation>` - 检索结果（工具返回）
4. `<backtrack>` - 回溯修正
5. `<summary>` - 总结
6. `<answer>` - 最终答案

---

## 🏗️ 架构要点

### 推理流程
```
输入 → 生成 → 检测标签（SearchTagStoppingCriteria）
         ↓
    是<search>？→ 调用Wiki_RAG → 注入<observation>
         ↓
    继续生成 → 直到<answer>或max_iterations
```

### 2D Attention Mask
支持回溯：生成`<backtrack>`后，可以mask掉之前的部分内容，重新思考。

---

## 🎓 技术选型理由

| 技术 | 为什么选 | 替代方案 |
|------|---------|---------|
| **GRPO** | 不需要Critic，简单高效 | PPO（需要额外Critic网络） |
| **LoRA** | 显存小、速度快、易迭代 | 全量微调（显存太大） |
| **Agent架构** | 可解释、支持复杂推理 | 端到端生成（黑盒） |

---

## 📊 数据集速记

| 数据集 | 用途 | 特点 |
|--------|------|------|
| **NQ-HotpotQA Multi** | 主训练集 | 2/4/6/8跳，多步推理 |
| **MedQA/MedMCQA** | 医学专项 | 4选项选择题 |
| **ASearcher** | 检索测试 | 10个测试集 |
| **GSM8K** | 数学推理 | 数学问题 |

---

## 💡 常见面试问题一句话回答

| 问题 | 一句话回答 |
|------|-----------|
| 你们做了什么？ | Agentic RAG+GRPO，让模型学会思考、检索、回溯 |
| 为什么用GRPO？ | 不需要Critic网络，更简单高效 |
| LoRA配置？ | r=8，只调q_proj和v_proj，仅0.06%参数量 |
| 难点是什么？ | 训练不稳定 → 调小LR+梯度裁剪+优势归一化 |
| 怎么评测？ | 多维度：准确率、格式、推理链质量 |
| 成果是什么？ | 65.6%准确率，完整的推理流程 |

---

## 🔥 讲故事素材（STAR法则）

### 故事1：训练不稳定怎么办？
- **S**ituation: 刚开始用GRPO训练，loss波动很大，策略坍塌
- **T**ask: 让训练稳定下来
- **A**ction: 调小LR、加梯度裁剪、加优势归一化、加多样化采样
- **R**esult: 训练稳定，准确率稳步提升

### 故事2：显存不够怎么办？
- **S**ituation: 全量微调要40G+显存，我们只有16G
- **T**ask: 在现有硬件上跑起来
- **A**ction: 用LoRA、用DeepSpeed Zero-3、模型量化
- **R**esult: 显存降到10G以下，训练速度可接受

### 故事3：怎么让模型学会用工具？
- **S**ituation: 模型不会主动搜索，直接瞎答
- **T**ask: 教会模型何时该检索
- **A**ction: 设计格式奖励、用SFT先教会标签格式、再RL优化
- **R**esult: 模型学会主动调用搜索工具

---

## 🎯 面试必带的三个点

1. **讲项目：** 30秒介绍 + 3个亮点 + 关键数字
2. **讲细节：** 找1-2个你最熟的模块（如Reward、Trainer）深入讲
3. **讲成长：** 遇到什么问题、怎么解决的、学到了什么

---

## ⚠️ 不要踩的坑

❌ 不要说所有部分都是你做的
✅ 可以说"我主要负责了XXX，还参与了YYY"

❌ 不要编数据
✅ 就用真实的65.6%、0.06%等数字

❌ 被问住别慌张
✅ 可以说"这部分我没直接参与，但整体思路是XXX"

---

💡 **提示**：面试前先看一遍 `JD_INTERVIEW_PREP.md` ，里面有更详细的问题和回答思路！
