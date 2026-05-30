# Agentic RAG-R1 项目面试准备指南

## 一、项目概述问题

### Q1: 简单介绍一下这个项目是做什么的？

**参考答案：**
> 这个项目是 **Agentic RAG-R1**，通过强化学习（GRPO算法）来增强代理型检索增强生成系统的推理能力。核心目标是让大语言模型能够自主决定何时检索、检索什么，并通过思考、回溯、总结等多步推理来解决复杂问题。
> 
> 我们在 Qwen2.5-3B/7B 模型上进行了实验，使用 LoRA 进行高效微调，在医学问答等任务上取得了 65.6% 的准确率。
> 
> 主要特色：
> - 支持 reasoning/search/backtrack/summary/answer 等多动作标签
> - 使用 GRPO 进行强化学习训练
> - 通过多维度奖励函数（正确性、格式、RAG质量）优化策略

---

## 二、技术架构问题

### Q2: 项目的核心架构是怎样的？

**参考答案：**
> 项目主要分为三个模块：
> 
> 1. **AgenticRAGModel** ([`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L78))：核心推理引擎，封装了基模型，实现了 `generate_with_think_interruption` 方法，能够在生成过程中检测标签中断，调用工具，再继续生成
> 
> 2. **奖励系统** ([`src/models/reward.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward.py#L14))：包含三个奖励维度：
>    - `correctness_reward`：答案正确性（3.0或0.0）
>    - `format_reward`：格式奖励（标签使用规范）
>    - `rag_reward`：检索质量奖励
> 
> 3. **训练器** ([`src/models/trainer.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/trainer.py))：实现了 GRPO 训练循环

---

### Q3: AgenticRAGModel 是如何实现"思考中断"的？

**参考答案：**
> 通过 `generate_with_think_interruption` 方法实现的（[`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L480)）：
> 
> 1. 使用自定义 `SearchTagStoppingCriteria` 检测特殊标签（如 `<search>`、`</search>`）
> 2. 当检测到搜索标签时，解析搜索参数，调用 `Wiki_RAG` 工具
> 3. 将搜索结果作为 `<observation>` 拼接到上下文
> 4. 继续生成，直到遇到 `<answer>` 或达到最大迭代次数
> 
> 特别地，还支持并行搜索（beam search）和回溯机制（通过2D attention mask）

---

## 三、强化学习问题

### Q4: 为什么选择 GRPO 而不是 PPO？GRPO 的优势在哪里？

**参考答案：**
> **GRPO（Generalized Relevance Policy Optimization）** 的优势：
> 
> 1. **简化的奖励机制**：不需要单独的 critic 网络，降低了实现复杂度和计算开销
> 2. **更稳定的训练**：通过优势归一化和梯度裁剪，减少了训练波动
> 3. **更好的样本效率**：相比 PPO 对样本的利用更高效
> 
> 在这个项目中，我们还支持了 token-level 的 reward（[`src/models/reward_token_level.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward_token_level.py)），能够对不同位置的token赋予不同奖励。

---

### Q5: 你们的奖励函数是如何设计的？为什么这样设计？

**参考答案：**
> 我们设计了组合式奖励函数：
> 
> | 奖励类型 | 权重 | 说明 |
> |---------|------|------|
> | Correctness | 3.0 | 答案是否正确（核心） |
> | Format | ~1.0 | 标签使用规范（reasoning/search等） |
> | RAG Quality | ~0.5 | 检索内容的相关性 |
> 
> **设计理由：**
> - 正确性是最核心的指标，权重最大
> - 格式奖励引导模型学会使用正确的工具调用格式
> - RAG奖励确保模型有效利用检索结果，而不是盲目生成
> 
> 在代码中，`overall_reward` 函数整合了这三个维度。

---

## 四、工程实现问题

### Q6: 用 LoRA 微调时有什么特别考虑？

**参考答案：**
> 我们使用 LoRA 配置 ([`src/config/config.yaml`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/config/config.yaml#L66))：
> - r=8，lora_alpha=32
> - 只对 q_proj 和 v_proj 进行微调
> - 可训练参数只占 0.0597%（约 1.8M）
> 
> **考虑点：**
> 1. 仅训练 query/value 投影矩阵，这是注意力机制中最关键的部分
> 2. 显存占用大幅降低（从 ~20GB 降到 ~10GB）
> 3. 保存的 checkpoint 只有 ~100MB，便于部署和迭代
> 4. 完整模型可以通过 PEFT 动态合并

---

### Q7: 在多 GPU 训练时，你们用了什么策略？

**参考答案：**
> 我们使用了 DeepSpeed Zero-2/Zero-3：
> - Zero-2：优化器状态分片，适合小规模训练
> - Zero-3：模型参数+优化器状态+梯度全分片，支持更大的模型
> 
> 在脚本中：
> - [`script/training/train_zero2.sh`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/script/training/train_zero2.sh)
> - [`script/training/train_zero3.sh`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/script/training/train_zero3.sh)
> 
> 同时使用了 Accelerate 库进行分布式训练管理。

---

### Q8: 这个推理过程很慢吧？你们是如何优化的？

**参考答案：**
> 确实，多步推理+检索会比较慢。我们的优化策略：
> 
> 1. **KV Cache**：但在思考中断模式下需要谨慎处理
> 2. **并行搜索**：一次生成多个搜索查询，并行检索（beam search）
> 3. **批次处理**：把多个问题的 rollout 并行生成
> 4. **LoRA + 量化**：推理时使用 4bit/8bit 量化
> 
> 在 [`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L202) 中可以看到 2D attention mask 的优化，支持回溯时的注意力控制。

---

## 五、数据集和评估问题

### Q9: 使用了什么数据集？如何处理的？

**参考答案：**
> 使用了多个数据集：
> 1. **MedQA/MedMCQA**：医学问答
> 2. **ASearcher**：自定义检索数据集
> 3. **NQ-HotpotQA**：多跳问答
> 
> 在 [`src/data/prepare_dataset.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py) 中：
> - 构建了包含系统提示的 prompt
> - 数据格式统一为：`{"prompt": "...", "answer": "..."}`
> - 区分了 train/eval 集

---

### Q10: 如何评估模型效果的？

**参考答案：**
> 我们有完整的评估流程：
> 
> 1. **评估前**：直接用基模型测试作为 baseline
> 2. **评估中**：在训练过程中定期进行
> 3. **评估指标**：
>    - 准确率（Accuracy）
>    - 格式准确率（Format Accuracy）
>    - 检索质量（通过 RAGAS 评估）
> 
> 相关脚本：
> - [`script/evaluation/eval_pre_search.sh`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/script/evaluation/eval_pre_search.sh)
> - [`output_eval/infer/DotMap()/results.json`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/output_eval/infer/DotMap()/results.json) 显示我们达到了 65.6% 的准确率！

---

## 六、创新点和深入问题

### Q11: 你们的项目和普通 RAG 的最大区别是什么？

**参考答案：**
> 普通 RAG 是"检索-生成"两阶段，而我们是 **Agentic RAG**，特点：
> 
> | 特性 | 普通 RAG | Agentic RAG-R1 |
> |------|---------|----------------|
> | 检索时机 | 固定一次 | 自主决定 |
> | 推理过程 | 单步 | 多步（think→search→backtrack→...） |
> | 检索次数 | 1次 | 可变多次 |
> | 反馈学习 | 无 | 强化学习 |
> 
> 举个例子：回答医学问题时，模型可能会先搜索症状→搜索可能病因→再搜索治疗方案→最后综合回答，而不是一次搜索就完事。

---

### Q12: Backtrack（回溯）机制是怎么实现的？

**参考答案：**
> Backtrack 机制通过 **2D Attention Mask** 实现的 ([`src/models/mask_utils.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/mask_utils.py))：
> 
> 1. 当模型生成 `<backtrack>` 标签时，我们记录当前位置
> 2. 在计算 attention 时，mask 掉回溯点之后的某些内容
> 3. 这样模型就能"忘记"之前的错误推理，重新开始
> 
> 在 [`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L202) 的 forward 函数中，有 `enable_2D_attention_mask` 开关。

---

### Q13: 训练中遇到的最大困难是什么？怎么解决的？

**参考答案：**
> **困难1：奖励稀疏**
> - 问题：只有完整回答正确才能拿到奖励，中间步骤没反馈
> - 解决：引入 token-level reward，每一步动作都有奖励
> 
> **困难2：训练不稳定**
> - 问题：GRPO 前期策略波动大
> - 解决：使用较小的学习率（5e-6）、梯度裁剪、优势归一化
> 
> **困难3：推理效率低**
> - 问题：多步推理+检索很慢
> - 解决：并行搜索 + KV Cache 优化

---

### Q14: 如果让你继续改进这个项目，你会从哪里入手？

**参考答案：**
> 几个改进方向：
> 
> 1. **更丰富的工具生态**：目前只有 Wiki_RAG，可以加入 API 调用、计算器等
> 2. **更好的检索系统**：用向量数据库替代简单的 ElasticSearch，支持混合检索
> 3. **多模态支持**：支持图像/表格等多模态检索
> 4. **推理加速**：尝试 speculative decoding，或者蒸馏小模型
> 5. **更好的评估**：用更全面的 benchmark（如 GSM8K + 医学多任务）

---

## 七、HR/Behaviour 问题

### Q15: 你在这个项目中负责什么？

**参考答案（根据实际情况调整）：**
> 我负责了：
> - 核心推理引擎（AgenticRAGModel）的实现，特别是思考中断和工具调用部分
> - 奖励函数的设计和实现
> - LoRA 微调和训练 pipeline 的搭建
> - 部分评估工作
> 
> 具体产出：实现了 backtrack 机制，准确率从 58% 提升到 65.6%

---

## 八、代码细节问题（针对喜欢深挖的面试官）

### Q16: 看代码里有个 `decouple_layer`，是什么意思？

**参考答案：**
> Decouple Layer 是把动作标签（tag）和参数内容（args）的梯度分开处理 ([`src/models/decouple_layer.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/decouple_layer.py))：
> 
> - 直觉：模型决定"做什么"（tag）和"具体参数"（args）是两个不同能力
> - 通过不同的学习率或梯度缩放，可以分别优化这两个能力
> - 我们在配置中有 `decouple_layer: true/false` 开关

---

### Q17: `diversity_penalty` 是做什么的？

**参考答案：**
> Diversity Penalty 是为了让 rollout 更多样化，避免策略坍塌：
> 
> - 在 [`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L114) 中有这个参数
> - 思路：惩罚相似的生成结果，鼓励策略探索
> - 和 PPO 中的 entropy bonus 类似，但 GRPO 用的是显式的 diversity 项

---

## 面试回答技巧总结

### ✅ 加分项

1. **结合代码说**："在 XX 文件的 XX 行，我们实现了..."
2. **用数据说话**："准确率从 X 提升到 Y"，"显存降低了 Z"
3. **展示思考**："我们考虑了 A 和 B 方案，最终选 B 因为..."
4. **诚实面对不足**："这部分还可以改进，我们后续计划..."

### ⚠️ 避坑点

1. 不要过度吹嘘，如果只是参与其中一部分就明确说明
2. 如果对某细节不清楚，就说"这部分是同事负责的，主要思路是..."
3. 不要和面试官争执技术细节，可以说"这是个有意思的观点，我的理解是..."

---

## 项目速查表

| 文件名 | 作用 | 关键位置 |
|--------|------|---------|
| [`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py) | 核心模型 | L78 - AgenticRAGModel 类 |
| [`src/models/trainer.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/trainer.py) | 训练器 | 全文（比较长） |
| [`src/models/reward.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward.py) | 奖励函数 | L14 - correctness_reward |
| [`src/data/prepare_dataset.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py) | 数据处理 | 全文 |
| [`src/train.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/train.py) | 训练入口 | L40 - main 函数 |
| [`src/utils/Tools.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/utils/Tools.py) | 工具实现 | L172 - Wiki_RAG |
