# FlagOS 长上下文 ICL 自动标注 — 第一名方案

[English](README.md) | 中文版

> **[FlagOS 开放计算全球挑战赛](https://flagos.io/RaceDetail?id=296fmsd8&lang=cn) — 赛道三：长上下文场景中大模型自动数据标注**
>
> 🏆 **第一名** · 排行榜得分：**87.24** · 奖金：¥30,000

本仓库包含 FlagOS 开放计算全球挑战赛（赛道三）的完整冠军方案，在所有参赛队伍中取得排行榜最高分。

## 比赛概览

| | |
|---|---|
| **比赛** | [FlagOS 开放计算全球挑战赛 — 赛道三](https://flagos.io/RaceDetail?id=296fmsd8&lang=cn) |
| **任务** | 基于上下文学习（ICL）的长上下文大模型自动数据标注 |
| **主办方** | 众智 FlagOS 社区 & 北京智源人工智能研究院 |
| **赛期** | 2026 年 3 月 – 5 月 |
| **奖金池** | ¥140,000（一等奖 ¥30,000） |
| **成绩** | 🥇 第一名 · 得分 87.24 |
| **模型** | Qwen3-4B（通过 FlagScale / vLLM 部署） |

比赛要求构建自动化数据标注流水线，利用**超长上下文 ICL（30K+ tokens）**对 8 个多样化任务进行标注——从符号推理到 CUDA kernel 生成——仅使用一个 4B 参数模型。核心难点在于：当可用的上下文示例池远超模型上下文窗口时，如何最大化标注准确率。

## 方案架构

![整体方案流程图](docs/整体方案流程图.png)

系统采用**统一流水线 + 任务级定制化**架构：

1. **示例选择** — 每个任务使用定制选择器（BM25 检索、列表长度分桶、Category 语义匹配等），从大规模示例池中挑选最相关的演示样本，精确填充至 30K+ tokens（赛题硬约束）。
2. **思维链（CoT）注入** — 将程序化生成的 CoT 推理过程注入 ICL 示例，强制模型逐步推理。
3. **思考模式** — 启用 Qwen3 原生思考模式（`enable_thinking=True`），用于需要深度推理的任务，并从 `reasoning_content` 中兜底提取答案。
4. **多轮投票** — 针对分类任务，在正交的 prompt/示例池/排列配置下进行自一致性投票（3–5 轮）。
5. **验证与修复** — 基于 LLM 的验证器、ReAct 式多轮修复、以及 AST 级静态校验，用于代码生成任务。

## 各任务策略

| 任务 | 领域 | 最小上下文 | 关键技术 |
|------|------|-----------|---------|
| **1** closest_integers | 符号推理 | 30K | 列表长度分桶 + 逐对差值 CoT + 思考模式 |
| **2** count_nouns_verbs | 语言学分析 | 30K | 类型分桶（名词/动词）BM25 选择器 + 助动词黑名单 |
| **3** collatz_conjecture | 数学推理 | 30K | 逐元素奇偶 CoT + 等长匹配示例 + 思考模式 |
| **4** conala_concat_strings | 代码生成 | 30K | 容空格 CoT + 后处理去空格 + 长度分桶 |
| **5** tweet_sadness_detection | 情感分类 | 30K | 5 轮正交多视角投票（示例池 / 标签比例 / 排列 / prompt 风格） |
| **6** mnli_same_genre | 自然语言推理 | 30K | 6 轴正交选择器 + 3 轮投票 + genre 白名单 + CoT 注入 |
| **7** jeopardy_answer_generation | 开放式生成 | 30K | 3 策略集成（Category 匹配 + BM25 + 随机）+ 验证器 + ClueTrap 过滤 + 重调用 |
| **8** kernel_generation | CUDA kernel 代码 | 16K | 6 阶段流水线：Draft → 静态校验 → ReAct 修复 → 验证 → Safe-Exit → AST 兜底 |

## 核心创新

### 1. 任务自适应示例选择
不采用一刀切的选择器，每个任务使用领域专属的检索策略：
- **长度分桶**（任务 1、3、4）：按输入列表长度分组，优先匹配等长示例，采用 recency bias 排列
- **BM25 检索**（任务 2、5、6、7、8）：纯 Python 实现的 BM25，无需外部 embedding 模型即可计算语义相似度
- **Category 语义匹配**（任务 7）：三级 Category 匹配（精确 > 关键词重叠 > 其他），跨 Category BM25 兜底

### 2. 程序化 CoT 生成
对于算法类任务（1、3、4），CoT 推理链是**确定性生成**的（非 LLM 生成），确保 ICL 示例中的推理过程 100% 正确，消除演示推理中的幻觉问题。

### 3. 正交多视角投票
针对分类任务（5、6），多轮投票沿**正交轴**配置：
- **示例池构成**：top-k vs. 中/底部混合
- **标签平衡**：自然分布 vs. 强制 50/50 vs. 反向
- **排列顺序**：recency-up vs. recency-down vs. 交错
- **Prompt 风格**：中性 vs. 默认偏向 vs. CoT 增强

每轮探索 prompt 空间的不同区域，最终通过硬多数投票聚合预测结果。

### 4. 多阶段代码生成流水线（任务 8）
用于 CUDA kernel 生成的鲁棒 6 阶段流水线：
1. **Draft** — 使用 BM25 选择的 ICL 示例生成初始 kernel
2. **静态校验** — AST 解析 + 函数名 + 参数签名 + placeholder + exec 预检（无 LLM 调用）
3. **ReAct 修复** — 基于静态错误信息的多轮 LLM 修复
4. **验证** — 基于 LLM 的 JSON 验证，带置信度级别
5. **Safe-Exit** — 纯约束 prompt（无 few-shot）作为兜底
6. **AST 兜底** — 自动添加 try/except 异常隔离 + 最简 kernel 骨架兜底

## 技术栈

- **模型**：Qwen3-4B（4B 参数，原生长上下文 + YaRN 扩展至 128K）
- **部署**：FlagScale + vLLM（OpenAI 兼容 API，localhost:2026）
- **框架**：纯 Python 实现，推理逻辑不依赖外部 ML 框架
- **分词**：HuggingFace Transformers tokenizer，精确控制 30K+ token 预算
- **检索**：纯 Python BM25 实现（无外部依赖）

## 仓库结构

```
flagos-long-context-icl-annotation/
├── src/
│   ├── common/              # 共享工具
│   │   ├── paths.py         # 集中路径配置
│   │   └── llm_client.py    # 统一 vLLM/OpenAI 客户端 + 答案提取
│   ├── task1/ ~ task8/      # 各任务自包含模块
│   │   ├── main.py          # 预测入口
│   │   ├── method.py        # 任务专属逻辑（选择器、prompt、后处理）
│   │   ├── generate_cot.py  # 离线 CoT 数据生成（任务 1-4、6）
│   │   └── cot_data/        # 预生成的 CoT 增强 ICL 示例
│   └── task8/
│       └── normalize_dataset.py  # 任务 8 原始数据规整
├── data/                    # 官方比赛数据集（8 个任务）
├── outputs/                 # 最终预测文件（openseek-{1..8}-v1.jsonl）
├── scripts/                 # run_all.sh + verify_outputs.sh
├── env/                     # FlagScale 服务配置 + API 测试
├── docs/                    # 技术报告（PDF）+ 流程图
├── models/                  # 模型权重占位（附下载说明）
├── requirements.txt
├── REPRODUCTION.md          # 复现指南（英文）
└── REPRODUCTION_zh.md       # 复现指南（中文）
```

## 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/blueproj/flagos-long-context-icl-annotation.git
cd flagos-long-context-icl-annotation

# 2. 配置环境
conda create -n flagscale python=3.11.11 -y && conda activate flagscale
pip install -r requirements.txt

# 3. 下载 Qwen3-4B 权重
modelscope download --model Qwen/Qwen3-4B --cache_dir ./models

# 4. 配置路径 — 编辑 src/common/paths.py
#    COM_ROOT = '/your/path/to/flagos-long-context-icl-annotation'

# 5. 启动模型服务（需要 FlagScale）
git clone https://github.com/FlagOpen/FlagScale.git
cd FlagScale && python run.py --config-path ../env --config-name llm_config action=run & cd ..

# 6. 运行全部 8 个任务
bash scripts/run_all.sh

# 7. 校验输出
bash scripts/verify_outputs.sh
```

完整步骤请参考 [REPRODUCTION_zh.md](REPRODUCTION_zh.md)。

## 运行时间参考（单卡 4090D）

| 任务 | 耗时 | 均速 | 策略 |
|------|------|------|------|
| 1–4 | 各约 2h | 11–16 s/样本 | 单轮 CoT + 思考模式 |
| 5 | ~3h 19min | 23.8 s/样本 | 5 轮投票 |
| 6 | ~4h 31min | 32.5 s/样本 | 3 轮投票 |
| 7 | ~6h 59min | 50.3 s/样本 | 3 策略 + 验证器 + 重调用 |
| 8 | ~4h 26min | 96.0 s/样本 | 6 阶段流水线 |

## 文档

- 📄 [技术报告（PDF）](docs/技术报告-COM.pdf) — 完整方法论、实验与分析
- 📋 [复现指南（中文）](REPRODUCTION_zh.md) — 逐步复现说明
- 📋 [Reproduction Guide (EN)](REPRODUCTION.md) — English reproduction steps

## 得分演进

| 提交 | 得分 | 关键改进 |
|------|------|---------|
| 初始 | 38.84 | 基线单轮推理 |
| + CoT + 思考模式（任务 1,3,4,5） | 59.49 | 程序化 CoT 注入 + Qwen3 思考模式 |
| + 投票（任务 6） | 64.44 | 多轮自一致性投票 |
| + 任务级优化（2,7,8） | 65.48 | BM25 选择器 + 验证器 + 6 阶段流水线 |
| + 任务 4 精细化 | 68.11 | 容空格 CoT + 后处理 |
| 最终 COM 提交 | **87.24** | 统一架构 + 正交投票 + AST 安全加固 |

## 许可

本项目为 FlagOS 开放计算全球挑战赛参赛作品。`data/` 目录中的比赛数据集由主办方提供，受其各自许可约束。
