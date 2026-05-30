# 🤖 Agentic RAG-R1 - Mac 演示版

本文件夹包含了可以在 Mac 上快速运行的简化版本，让您无需强大 GPU 也能体验整个训练流程！

## 📋 概览

这个简化版本包含：
- ✅ **微型模型**: Qwen2.5-0.5B-Instruct (只有 5 亿参数，在 Mac 上也跑得动！)
- ✅ **迷你数据集**: 10 个简单的问答对，无需外部搜索
- ✅ **简化训练**: 只有 3 步训练，5-10 分钟内完成
- ✅ **Mac 优化**: 支持 Apple Silicon (MPS) 加速

## 🚀 快速开始

### 方法一：使用自动启动脚本 (推荐)

```bash
# 1. 进入项目目录
cd /Users/liuchuyao/Library/Mobile\ Documents/com~apple~CloudDocs/Documents/Code/Agentic-RAG-R1

# 2. 运行启动脚本
chmod +x demo/run_single_gpu_demo.sh
./demo/run_single_gpu_demo.sh
```

### 方法二：手动设置

```bash
# 1. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 2. 安装依赖
pip install torch torchvision torchaudio
pip install transformers==4.51.1 datasets==3.4.1 peft==0.15.0
pip install rich python-dotenv pyyaml dotmap

# 3. 运行演示
PYTHONPATH=. python demo/src/train_mac_demo.py --config demo/config/config_single_gpu_demo.yaml
```

## 📁 新增/修改的文件

为了让您在 Mac 上跑起来，我为您创建/修改了以下文件：

| 文件 | 说明 |
|------|------|
| [`demo/config/config_single_gpu_demo.yaml`](/Users/liuchuyao/Library/Mobile%20Documents/com~apple~CloudDocs/Documents/Code/Agentic-RAG-R1/demo/config/config_single_gpu_demo.yaml) | 单卡演示配置（小模型、小批次、少步数） |
| [`demo/src/mini_demo_dataset.py`](/Users/liuchuyao/Library/Mobile%20Documents/com~apple~CloudDocs/Documents/Code/Agentic-RAG-R1/demo/src/mini_demo_dataset.py) | 带本地检索证据的迷你演示数据集 |
| [`demo/src/train_mac_demo.py`](/Users/liuchuyao/Library/Mobile%20Documents/com~apple~CloudDocs/Documents/Code/Agentic-RAG-R1/demo/src/train_mac_demo.py) | 单 GPU 训练与评估脚本 |
| [`demo/run_single_gpu_demo.sh`](/Users/liuchuyao/Library/Mobile%20Documents/com~apple~CloudDocs/Documents/Code/Agentic-RAG-R1/demo/run_single_gpu_demo.sh) | 一键启动脚本 |

## 📊 演示流程

运行后您会看到：

```
=======================================
🤖 Agentic RAG-R1 Mac Demo
=======================================

📝 Config saved to ...
✅ Using CUDA GPU
📚 Loading mini dataset...
✅ Dataset loaded: 8 train, 2 eval

🤖 Loading model: Qwen/Qwen2.5-0.5B-Instruct
trainable params: xxx

==================================================
📊 Evaluation BEFORE training
...
==================================================

step=001/024 loss=x.xxxx
step=002/024 loss=x.xxxx
...
step=024/024 loss=x.xxxx

✅ Training demo completed!

==================================================
📊 Evaluation AFTER training
...
==================================================

🎉 Demo complete!
```

## 🎓 核心概念解释

让我用小例子给您解释 Agentic RAG-R1 的核心概念：

### 1. 什么是 Agentic RAG？

简单说，就是让模型学会：
1. **思考** - `<reasoning>让我想想，这个问题需要搜索一下...</reasoning>`
2. **搜索** - `<search>我需要查一下巴黎是哪个国家的首都</search>`
3. **观察证据** - `<observation>Paris is the capital of France.</observation>`
4. **回答** - `<answer>巴黎是法国的首都</answer>`

### 2. 为什么需要强化学习 (GRPO)？

普通的 fine-tuning 只是让模型模仿答案，而 GRPO 是：
- 让模型尝试多种解题思路
- 根据结果给奖励（答案对不对、格式好不好等）
- 强化好的策略

### 3. 什么是 LoRA？

**L**ow-**R**ank **A**daptation - 简单说就是：
- 不修改整个大模型（5亿参数）
- 只训练很小一部分（0.05% 的参数）
- 大幅节省显存和时间！

## 📂 真实项目与演示版的对比

| 特性 | 真实项目 | 演示版 |
|------|----------|--------|
| 模型大小 | Qwen2.5-3B/7B | Qwen2.5-0.5B |
| 数据集 | 医学问答等真实数据 | 12个本地检索QA |
| 训练步数 | 几百步 | 24步 |
| 训练方法 | 完整 GRPO | LoRA / optional QLoRA |
| 搜索工具 | Elasticsearch Wiki | 本地关键词检索 |
| 硬件 | 多GPU服务器 | 单卡 32G GPU |

## 🤔 常见问题

### Q: 训练后效果真的会变好吗？

A: 对于这个演示版，只有 3 步训练，效果提升可能不会太明显，但您可以看到：
- Loss 在下降
- 完整的训练流程

### Q: 我想尝试真实数据怎么办？

A: 您可以修改 `src/config/config_mac_demo.yaml` 中的 `dataset.name` 为其他值，但需要注意：
- 其他数据集可能需要 Elasticsearch
- 模型可能需要更大显存

### Q: 怎么查看训练结果？

A: 检查点会保存在 `checkpoints/mac-mini-demo/` 文件夹中，您可以加载这些模型进行推理！

## 📚 延伸学习

如果您对这个项目感兴趣，可以：
1. 查看 [`src/models/model.py`](src/models/model.py) - 看 `AgenticRAGModel` 如何处理思维链
2. 查看 [`src/models/reward.py`](src/models/reward.py) - 了解奖励函数设计
3. 查看 [`output_eval/`](output_eval/) - 您已经有的真实实验结果！

祝您玩得开心！🎉
