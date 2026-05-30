# Agentic RAG-R1 - 大模型算法工程师面试准备

基于给定JD，结合Agentic RAG-R1项目的面试问题及回答思路整理。

---

## 📋 JD 模块拆解与对应面试问题

---

## 1️⃣ 需求与问题定义

### Q1.1: 如何将业务诉求转化为可执行的AI任务？

**回答思路**:
> 在Agentic RAG-R1项目中，我们首先明确了**目标**是提升医学/多跳问答的准确率，**边界**是限定在有结构化推理流程的问题，**优先级**是先解决准确率，再优化推理效率。
>
> **具体做法**：
> 1. 先做**问题分类**：把问题分为单步可答、需要多跳推理、需要检索知识等类别
> 2. **验收口径**定义为准确率（65.6%目标）、格式准确率、推理链完整性
> 3. 和业务方（如医学专家）共创，明确哪些问题是高价值的，哪些是需要快速迭代的
>
> 从我们的数据处理流程可以看到（[`src/data/prepare_dataset.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py)），我们把不同来源的数据统一处理为prompt-answer格式，这就是需求转化的工程落地。

---

### Q1.2: 如何明确AI项目的边界？什么该做什么不该做？

**回答思路**:
> 我们在Agentic RAG-R1中设定的**边界**：
> - ✅ **该做**：需要结构化推理、多跳检索、可以拆解为子问题的
> - ❌ **不该做**：纯常识问题（不需要检索）、纯创造性生成（不需要推理链）
>
> **判断标准**：
> 1. 看**准确率基线**：如果简单prompt准确率已经80%+，可能不需要Agentic RAG
> 2. 看**问题可分解性**：能否拆解为reasoning-search-backtrack的步骤
> 3. 看**数据可获得性**：有没有足够的推理链样例
>
> 从我们的数据选择可以看到，我们优先选了NQ-HotpotQA（多跳）和MedQA（医学专业），这就是需求边界的体现。

---

### Q1.3: 如何设定验收口径和优先级？

**回答思路**:
> **验收口径**设定了三个层次：
> 1. **核心指标**：准确率 → 65.6%（从我们的output_eval可以看到）
> 2. **过程指标**：格式准确率（标签是否正确使用）、检索召回率
> 3. **体验指标**：推理步骤数、回答长度、用户满意度
>
> **优先级**：
> - P0：准确率（必须达标）
> - P1：格式规范（保证可维护性）
> - P2：效率优化（推理速度）
>
> 从我们的奖励函数设计（[`src/models/reward.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward.py)）可以看到，我们把正确性权重设得最高（3.0），格式次之（~1.0），这就是优先级的工程体现。

---

## 2️⃣ 方案与应用架构

### Q2.1: Prompt、RAG、微调、Agent如何选型权衡？

**回答思路**:
> 在Agentic RAG-R1项目中，我们做的**选型决策**：
>
> | 方案 | 适用场景 | 我们的选择 |
> |------|---------|-----------|
> | **纯Prompt** | 简单问题、快速验证 | ❌ 基线用，不作为主力 |
> | **纯RAG** | 知识依赖、不需要复杂推理 | ❌ 不适合多跳问题 |
> | **微调** | 需要稳定风格、有足够监督数据 | ✅ 用LoRA做SFT |
> | **Agent** | 多步推理、工具调用 | ✅ 核心方案 |
>
> **为什么选Agent+LoRA微调**：
> 1. 我们的问题（医学/多跳）**需要自主判断何时检索、何时推理**
> 2. LoRA高效（可训练参数量仅0.0597%），适合快速迭代
> 3. Agent架构提供可解释性（能看到思考过程）
>
> 从我们的配置（[`demo/config/config_mac_demo.yaml`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/demo/config/config_mac_demo.yaml)）可以看到我们选择了use_lora: true。

---

### Q2.2: 如何设计端到端应用架构？（上下文、工具调用、记忆）

**回答思路**:
> Agentic RAG-R1的架构设计：
>
> 1. **上下文管理**：
>    - 使用`<reasoning>`, `<search>`, `<observation>`等标签结构
>    - 通过2D attention mask支持回溯（[`src/models/model.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L202)）
>
> 2. **工具调用**：
>    - Wiki_RAG作为检索工具（[`src/utils/Tools.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/utils/Tools.py)）
>    - 通过`<search>`标签触发，自动注入`<observation>`
>
> 3. **记忆/状态管理**：
>    - 用标签体系隐式维护状态
>    - 通过`<backtrack>`支持状态回滚
>
> （可以画一个简单的流程图：输入 → 生成 → 检测标签 → 调用工具 → 注入结果 → 继续生成 → 输出）

---

### Q2.3: RAG、Memory、Tool Use如何工程化落地？

**回答思路**:
> **RAG落地**：
> - 用ElasticSearch/Wiki_RAG作为检索后端
> - 检索质量有单独的RAG奖励信号
>
> **Tool Use落地**：
> - 定义了统一的标签格式（<search>query</search>）
> - SearchTagStoppingCriteria检测标签中断
> - [`AgenticRAGModel`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/model.py#L78)类封装了完整的工具调用流程
>
> **工程化要点**：
> - 模块化：Model、Trainer、Reward分离
> - 可配置：通过yaml配置不同组件
> - 容错：工具调用失败有兜底

---

### Q2.4: 安全与权限如何考虑？

**回答思路**:
> 在Agentic RAG-R1中考虑的安全点：
> 1. **工具权限**：Wiki_RAG是只读的，无写入操作
> 2. **输出审核**：奖励函数可以加入内容安全检测
> 3. **推理链可追溯**：所有思考步骤都有标签，便于审计
>
> 如果是生产环境，还需要加：
> - 输入过滤（PII检测）
> - 工具调用鉴权
> - 人工审核管道

---

## 3️⃣ 数据飞轮与治理

### Q3.1: 如何搭建高效的数据流水线？

**回答思路**:
> Agentic RAG-R1的数据流水线：
>
> 1. **数据采集**：
>    - 公开数据集（NQ、HotpotQA、MedQA）
>    - 自定义医学数据（medical_data目录）
>
> 2. **清洗与预处理**：
>    - [`prepare_dataset`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/data/prepare_dataset.py)统一处理
>    - 构建标准化prompt
>
> 3. **标注**：
>    - 利用现有的标准答案
>    - 推理链可以用模型自举（合成数据思路）
>
> **效率优化**：
> - 用parquet格式存储（IO快）
> - 预处理结果缓存

---

### Q3.2: 合成数据与模型自标注策略探索？

**回答思路**:
> 在Agentic RAG-R1中探索的思路：
>
> 1. **推理链自举**：
>    - 用训练好的模型生成更多样例的推理链
>    - 保留高奖励的样例，筛选后加入训练
>
> 2. **多样化生成**：
>    - use_diverse_sampling配置（[`demo/config/config_mac_demo.yaml`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/demo/config/config_mac_demo.yaml)）
>    - temperature=0.7等采样策略
>
> 3. **自标注流程**：
>    - 模型生成推理链 → 奖励模型打分 → 筛选高奖励数据 → 训练下一版本
>    - 这和RLHF的思路一致，但我们用的是GRPO

---

### Q3.3: 数据版本与质量评估体系？

**回答思路**:
> **版本追踪**：
> - 按目录区分数据集版本（nq_hotpotqa_train_multi_2/4/6/8）
> - 配置文件记录使用的数据集版本
>
> **质量评估**：
> 1. 离线评估：准确率、格式准确率
> 2. 检索质量评估：RAG奖励
> 3. 人工抽检：复杂样例的推理链质量
>
> 我们的output_eval目录（[`output_eval/infer/DotMap()/`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/output_eval/infer/DotMap()/)）就是评估结果的版本化记录。

---

## 4️⃣ 模型适配与后训练

### Q4.1: 如何做SFT？有什么心得？

**回答思路**:
> Agentic RAG-R1的SFT实践：
>
> 1. **数据准备**：
>    - 格式化的推理链数据
>    - 包含完整的reasoning-search-answer步骤
>
> 2. **LoRA配置**（[`demo/config/config_mac_demo.yaml`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/demo/config/config_mac_demo.yaml)）：
>    ```yaml
>    lora:
>        r: 8
>        lora_alpha: 16
>        target_modules: ["q_proj", "v_proj"]  # 只微调注意力的关键部分
>    ```
>
> 3. **心得**：
>    - LoRA rank不用太大，8-32足够
>    - 学习率很重要（我们用的1e-5左右）
>    - 先监督微调（SFT）让模型学会格式，再RL

---

### Q4.2: PPO vs GRPO怎么选？GRPO有什么优势？

**回答思路**:
> **为什么选GRPO**：
> 1. **不需要单独的Critic网络**：简化了实现，显存占用更低
> 2. **广义优势估计**：对奖励的利用更高效
> 3. **更稳定**：在我们的实验中训练波动比PPO小
>
> **对比**：
> | 算法 | Critic | 优势 | 实现复杂度 |
> |------|--------|------|-----------|
> | PPO | 需要 | 成熟 | 较高 |
> | GRPO | 不需要 | 简单高效 | 较低 |
>
> 我们的Trainer实现（[`src/models/trainer.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/trainer.py)）用的就是GRPO。

---

### Q4.3: 如何突破长链路逻辑推理？

**回答思路**:
> Agentic RAG-R1的策略：
>
> 1. **结构化推理链**：
>    - 强制使用`<reasoning>` → `<search>` → `<summary>` → `<answer>`流程
>    - 每一步都有明确的输出，便于模型学习
>
> 2. **回溯机制**：
>    - 支持`<backtrack>`标签，发现思路错了可以重来
>    - 通过2D attention mask实现（[`src/models/mask_utils.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/mask_utils.py)）
>
> 3. **分步奖励**：
>    - Token-level reward（[`src/models/reward_token_level.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward_token_level.py)）
>    - 每一步推理都有反馈，不需要等最终答案
>
> **效果**：把长问题拆解为多步小问题，逐个解决。

---

### Q4.4: 极致可控性如何实现？

**回答思路**:
> 通过多层约束实现可控性：
> 1. **格式约束**：必须使用指定标签，奖励函数会检查
> 2. **动作约束**：只能用预定的工具（Wiki_RAG），不能乱调用
> 3. **生成约束**：max_generate_iterations限制步数，防止无限循环
>
> 配置示例（[`demo/config/config_mac_demo.yaml`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/demo/config/config_mac_demo.yaml)）：
> ```yaml
> generation:
>     max_generate_iterations: 3  # 最多推理3步
>     max_new_tokens: 128
> ```

---

## 5️⃣ 评测体系与实验

### Q5.1: 如何设计评测指标与Rubric？

**回答思路**:
> 我们的**多维度评测体系**：
>
> | 维度 | 指标 | 测量方式 |
> |------|------|---------|
> | **正确性** | 准确率 | 和标准答案比对/LLM评审 |
> | **格式** | 格式准确率 | 检查标签使用是否规范 |
> | **推理** | 推理链完整性 | 检查reasoning/search步骤是否齐全 |
> | **效率** | 平均步数/时间 | 统计推理迭代次数 |
>
> **Rubric（LLM评审用）**：
> ```
> 答案正确吗？(是/否)
> 推理过程合理吗？(1-5分)
> 检索结果相关吗？(1-5分)
> 格式规范吗？(是/否)
> ```
>
> 我们的reward.py（[`src/models/reward.py`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/src/models/reward.py)）就是这个rubric的代码化。

---

### Q5.2: 如何搭建自动化评测框架？

**回答思路**:
> 1. **离线评测**：
>    - 定期在test.parquet上跑评测
>    - 输出结果到output_eval目录
>    - 包含错误案例分析
>
> 2. **混合评测**：
>    - 自动：简单的字符串匹配、格式检查
>    - 人工/LLM：复杂的正确性判断
>
> 3. **自动化脚本**：
>    - 可以参考我们的训练脚本结构
>    - 封装为：`evaluate.py --checkpoint xxx --dataset xxx`

---

### Q5.3: 如何做A/B实验和线上实验？

**回答思路**:
> **离线A/B**：
> 1. 用同一个测试集
> 2. 控制变量（如：GRPO vs PPO、LoRA rank=8 vs 16）
> 3. 看准确率、奖励等指标的差异
>
> **线上实验设计**：
> 1. 流量划分（如5%流量给新版本）
> 2. 核心指标：用户满意度、回答采纳率
> 3. 辅助指标：推理步骤数、延迟
> 4. 监控：策略投机（reward hacking）检测
>
> **策略投机防范**：
> - 不只用最终奖励，看推理过程是否合理
> - 多目标优化（准确率 + 效率 + 格式）

---

## 6️⃣ 生产交付与运营

### Q6.1: 系统集成与上线要考虑什么？

**回答思路**:
> Agentic RAG-R1部署考虑点：
>
> 1. **模型服务**：
>    - LoRA权重动态加载（不需要重启服务）
>    - vLLM/TGI加速推理
>
> 2. **检索服务**：
>    - ElasticSearch集群高可用
>    - 缓存热点查询
>
> 3. **稳定性**：
>    - 超时控制（max_generate_iterations）
>    - 降级方案（Agent不work时fallback到普通RAG）
>    - 异常捕获（工具调用失败有兜底）

---

### Q6.2: 如何保障线上质量与稳定性？

**回答思路**:
> **监控体系**：
> 1. **指标监控**：
>    - 准确率趋势（定期抽样评估）
>    - 平均推理步数
>    - 工具调用成功率
>
> 2. **告警**：
>    - 准确率突降 > 5%
>    - 异常长推理链
>    - 工具调用失败率 > 1%
>
> 3. **兜底机制**：
>    - 简单prompt基线作为兜底
>    - 人工审核管道
>    - 快速回滚（LoRA权重秒级切换）

---

### Q6.3: 成本优化怎么做？

**回答思路**:
> Agentic RAG-R1的成本优化：
>
> 1. **训练成本**：
>    - LoRA替代全量微调（显存从40G降到10G）
>    - DeepSpeed Zero-3节省显存（[`script/training/train_zero3.sh`](file:///Users/liuchuyao/Documents/Code/Agentic-RAG-R1/script/training/train_zero3.sh)）
>
> 2. **推理成本**：
>    - 模型量化（4bit/8bit）
>    - 投机解码（Speculative Decoding）
>    - KV Cache复用
>
> 3. **业务优化**：
>    - 路由层：简单问题走小模型/纯RAG，复杂问题走Agentic RAG
>    - Cache回答过的问题

---

## 🚀 项目亮点总结（面试必说）

| 模块 | 我们做了什么 | 成果 |
|------|-------------|------|
| **需求定义** | 把医学/多跳问答拆解为Agent任务 | 明确的目标和验收标准 |
| **架构设计** | Reasoning-Search-Backtrack标签体系 | 65.6%准确率 |
| **数据** | 多源数据统一处理 + 合成数据探索 | 数据版本化管理 |
| **训练** | LoRA SFT + GRPO RL | 高效训练（0.06%参数量） |
| **评测** | 多维度奖励 + 自动化评估 | 完整的评测体系 |
| **工程化** | 模块化设计 + 配置驱动 | 可复现、可扩展 |

---

## 💡 面试技巧

1. **每个问题都尽量结合Agentic RAG-R1项目**
2. **先讲方案选择，再讲权衡，最后讲结果**
3. **不知道的别瞎编，可以说"这部分我没直接参与，但我了解整体思路是..."**
4. **准备1-2个你主导的难点突破故事（比如：训练不稳定怎么解决的）**
5. **展示思考过程，而不只是结果**
