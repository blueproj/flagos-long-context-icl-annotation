# FlagOS Long-Context ICL Annotation — 1st Place Solution

[中文版](README_zh.md) | English

> **[FlagOS Open Computing Global Challenge](https://flagos.io/RaceDetail?id=296fmsd8&lang=cn) — Track 3: Long-Context LLM Automatic Data Annotation**
>
> 🏆 **1st Place** · Leaderboard Score: **87.24** · Prize: ¥30,000

This repository contains the complete winning solution for the FlagOS Open Computing Global Challenge (Track 3), achieving the highest score on the leaderboard among all participating teams.

## Competition Overview

| | |
|---|---|
| **Competition** | [FlagOS 开放计算全球挑战赛 — 赛道三](https://flagos.io/RaceDetail?id=296fmsd8&lang=cn) |
| **Task** | Long-context LLM automatic data annotation via In-context Learning (ICL) |
| **Organizer** | FlagOS Community & BAAI (北京智源人工智能研究院) |
| **Period** | Mar – May 2026 |
| **Prize Pool** | ¥140,000 (1st: ¥30,000) |
| **Result** | 🥇 1st Place · Score 87.24 |
| **Model** | Qwen3-4B (served via FlagScale / vLLM) |

The challenge requires building an automated data annotation pipeline that leverages **ultra-long context ICL (30K+ tokens)** to annotate 8 diverse tasks — from symbolic reasoning to CUDA kernel generation — using a single 4B-parameter model. The core difficulty lies in maximizing annotation accuracy when the in-context example pool far exceeds the model's context window.

## Solution Architecture

![Pipeline Overview](docs/整体方案流程图.png)

The system employs a **unified pipeline** with **task-specific specialization**:

1. **Example Selection** — Each task uses a custom selector (BM25 retrieval, list-length bucketing, category semantic matching, etc.) to pick the most relevant demonstrations from a large pool, packed to exactly 30K+ tokens (competition hard constraint).
2. **Chain-of-Thought (CoT) Injection** — Programmatically generated CoT scratchpads are injected into ICL examples, forcing the model to reason step-by-step.
3. **Thinking Mode** — Qwen3's native thinking mode (`enable_thinking=True`) is activated for tasks requiring deep reasoning, with fallback extraction from `reasoning_content`.
4. **Multi-Round Voting** — Self-consistency voting across orthogonal prompt/pool/order configurations (3–5 rounds) for classification tasks.
5. **Verification & Repair** — LLM-based verifiers, ReAct-style multi-turn repair, and AST-level static validation for code generation tasks.

## Task-Specific Strategies

| Task | Domain | Min Context | Key Techniques |
|------|--------|------------|----------------|
| **1** closest_integers | Symbolic reasoning | 30K | List-length bucketing + step-by-step diff CoT + thinking mode |
| **2** count_nouns_verbs | Linguistic analysis | 30K | Type-bucketed (noun/verb) BM25 selector + auxiliary verb blacklist |
| **3** collatz_conjecture | Math reasoning | 30K | Per-element even/odd CoT + length-matched examples + thinking mode |
| **4** conala_concat_strings | Code generation | 30K | Space-tolerant CoT + post-processing de-spacing + length bucketing |
| **5** tweet_sadness_detection | Sentiment classification | 30K | 5-round orthogonal multi-view voting (pool / label-balance / order / prompt-style) |
| **6** mnli_same_genre | NLI classification | 30K | 6-axis orthogonal selector + 3-round voting + genre whitelist + CoT injection |
| **7** jeopardy_answer_generation | Open-ended generation | 30K | 3-strategy ensemble (category-match + BM25 + random) + verifier + ClueTrap filter + retry |
| **8** kernel_generation | CUDA kernel code | 16K | 6-stage pipeline: Draft → Static Validate → ReAct Repair → Verify → Safe-Exit → AST Guard |

## Key Innovations

### 1. Task-Adaptive Example Selection
Rather than a one-size-fits-all selector, each task employs a domain-specific retrieval strategy:
- **Length-based bucketing** (Tasks 1, 3, 4): Groups examples by input list length, prioritizing same-length matches with recency-bias ordering
- **BM25 retrieval** (Tasks 2, 5, 6, 7, 8): Pure-Python BM25 implementation for semantic similarity without external embedding models
- **Category semantic matching** (Task 7): Three-tier category matching (exact → keyword overlap → other) with cross-category BM25 fallback

### 2. Programmatic CoT Generation
CoT scratchpads are **deterministically generated** (not LLM-generated) for algorithmic tasks (1, 3, 4), ensuring 100% correct reasoning chains in ICL examples. This eliminates hallucination in demonstration reasoning.

### 3. Orthogonal Multi-View Voting
For classification tasks (5, 6), multiple voting rounds are configured along **orthogonal axes**:
- **Pool composition**: top-k vs. mid/bottom mix
- **Label balance**: natural vs. forced 50/50 vs. reverse
- **Order**: recency-up vs. recency-down vs. interleaved
- **Prompt style**: neutral vs. default-biased vs. CoT-enhanced

Each round explores a different region of the prompt space, and hard majority voting aggregates predictions.

### 4. Multi-Stage Code Generation Pipeline (Task 8)
A robust 6-stage pipeline for CUDA kernel generation:
1. **Draft** — Generate initial kernel with BM25-selected ICL examples
2. **Static Validate** — AST parse + function name + signature + placeholder + exec pre-check (no LLM)
3. **ReAct Repair** — Multi-turn LLM repair using static error observations
4. **Verify** — LLM-based JSON verification with confidence levels
5. **Safe-Exit** — Constraint-only prompt (no few-shot) as fallback
6. **AST Guard** — Automatic try/except wrapping + minimal skeleton fallback

## Tech Stack

- **Model**: Qwen3-4B (4B params, native long-context with YaRN scaling to 128K)
- **Serving**: FlagScale + vLLM (OpenAI-compatible API on localhost:2026)
- **Framework**: Pure Python, no external ML frameworks for inference logic
- **Tokenization**: HuggingFace Transformers tokenizer for precise 30K+ token budgeting
- **Retrieval**: Custom pure-Python BM25 (no external dependencies)

## Repository Structure

```
flagos-long-context-icl-annotation/
├── src/
│   ├── common/              # Shared utilities
│   │   ├── paths.py         # Centralized path configuration
│   │   └── llm_client.py    # Unified vLLM/OpenAI client + answer extraction
│   ├── task1/ ~ task8/      # Per-task self-contained modules
│   │   ├── main.py          # Prediction entry point
│   │   ├── method.py        # Task-specific logic (selector, prompt, postprocess)
│   │   ├── generate_cot.py  # Offline CoT data generation (tasks 1-4, 6)
│   │   └── cot_data/        # Pre-generated CoT-enhanced ICL examples
│   └── task8/
│       └── normalize_dataset.py  # Task 8 raw data normalization
├── data/                    # Official competition datasets (8 tasks)
├── outputs/                 # Final prediction files (openseek-{1..8}-v1.jsonl)
├── scripts/                 # run_all.sh + verify_outputs.sh
├── env/                     # FlagScale serving config + API test
├── docs/                    # Technical report (PDF) + pipeline diagram
├── models/                  # Model weights placeholder (download instructions)
├── requirements.txt
├── REPRODUCTION.md          # Step-by-step reproduction guide (EN)
└── REPRODUCTION_zh.md       # 复现指南 (中文)
```

## Quick Start

```bash
# 1. Clone
git clone https://github.com/blueproj/flagos-long-context-icl-annotation.git
cd flagos-long-context-icl-annotation

# 2. Setup environment
conda create -n flagscale python=3.11.11 -y && conda activate flagscale
pip install -r requirements.txt

# 3. Download Qwen3-4B weights
modelscope download --model Qwen/Qwen3-4B --cache_dir ./models

# 4. Configure path — edit src/common/paths.py
#    COM_ROOT = '/your/path/to/flagos-long-context-icl-annotation'

# 5. Start model service (requires FlagScale)
git clone https://github.com/FlagOpen/FlagScale.git
cd FlagScale && python run.py --config-path ../env --config-name llm_config action=run & cd ..

# 6. Run all 8 tasks
bash scripts/run_all.sh

# 7. Verify outputs
bash scripts/verify_outputs.sh
```

See [REPRODUCTION.md](REPRODUCTION.md) for the full step-by-step guide.

## Runtime Reference (Single 4090D GPU)

| Task | Time | Speed | Strategy |
|------|------|-------|----------|
| 1–4 | ~2h each | 11–16 s/sample | Single-round CoT + thinking |
| 5 | ~3h 19min | 23.8 s/sample | 5-round voting |
| 6 | ~4h 31min | 32.5 s/sample | 3-round voting |
| 7 | ~6h 59min | 50.3 s/sample | 3-strategy + verifier + retry |
| 8 | ~4h 26min | 96.0 s/sample | 6-stage pipeline |

## Documentation

- 📄 [Technical Report (PDF)](docs/技术报告-COM.pdf) — Full methodology, experiments, and analysis
- 📋 [Reproduction Guide](REPRODUCTION.md) — Step-by-step reproduction instructions
- 📋 [复现指南 (中文)](REPRODUCTION_zh.md) — 中文复现步骤

## Score Progression

| Submission | Score | Key Improvement |
|-----------|-------|-----------------|
| Initial | 38.84 | Baseline single-round inference |
| + CoT + thinking (tasks 1,3,4,5) | 59.49 | Programmatic CoT injection + Qwen3 thinking mode |
| + voting (task 6) | 64.44 | Multi-round self-consistency voting |
| + task-specific optimization (2,7,8) | 65.48 | BM25 selectors + verifier + 6-stage pipeline |
| + task 4 refinement | 68.11 | Space-tolerant CoT + post-processing |
| Final COM submission | **87.24** | Unified architecture + orthogonal voting + AST safety |

## License

This project is submitted as part of the FlagOS Open Computing Global Challenge. The competition datasets in `data/` are provided by the organizers and subject to their respective licenses.
