# CL-bench Experiment Data — 4 Methods × 5 Models × 4 Domains

**Last Update**: 2026-05-24 (FINAL — all 20 inference + grade complete)
**Test set**: CL-bench full 1899 tasks across 4 domains
**Status**: ✅ Complete. All 20 (4 methods × 5 models × 1899 tasks) inference + GPT-5.1 grading done.

---

## 4 Domains

| Domain | 简称 | N | Sub-categories |
|---|---|---|---|
| Domain Knowledge Reasoning | **DKR** | 663 | Healthcare, Humanities, Finance, Lifestyle, Science, Legal Advisory, Management |
| Rule System Application | **RSA** | 566 | Game Mechanics, Technical Standards, Mathematical Formalism, Legal & Regulatory, Programming Syntax |
| Procedural Task Execution | **PTE** | 471 | Operational Procedures, Workflow Orchestration, Instructional Procedures |
| Empirical Discovery & Simulation | **EDS** | 199 | Observational Data, Experimental Data, Simulation Environment |
| **TOTAL** | | **1899** | |

---

## 4 Methods Compared

| # | Method | Family | Source |
|---|---|---|---|
| 1 | **Vanilla** | direct prompting | baseline |
| 2 | **ReadAgent-P** | episode pagination + gisting + look-up | Lee et al. 2024 (ICML, arxiv 2402.09727) — port from official Colab prompts |
| 3 | **Ctx2Skill** | multi-agent self-play skill evolution | Si et al. 2026 (arxiv 2604.27660) — port their code to Bedrock |
| 4 | **CCA-v10 (ours)** | structured IR + multi-stage with R-2 correction | Our method |

### ReadAgent-P — design summary

Following the official Colab implementation (no published code repo, only prompts + notebook):
- **Algorithm** (4 steps, Lee et al. 2024):
  1. **Pagination**: LLM picks natural break points to split context into pages (target ~600 words/page, 280 word start threshold)
  2. **Gisting**: each page → LLM-compressed short gist
  3. **Look-Up (parallel)**: given query + all gists, LLM picks 1-5 pages to re-read (cap=5)
  4. **Answer**: LLM gets gists + re-read full pages + query → final reply
- **Prompts**: verbatim from official QuALITY config (most generic); only answer prompt adapted to CL-bench free-form reply (removed multi-choice scaffolding)
- **Context-level caching**: pagination + gisting are per-context (amortized across tasks sharing the same context)
- **Paper framing**: "We port ReadAgent-P (Lee et al., 2024) following the official prompt templates released in the project's Colab notebook. We adapt only the answer prompt for free-form generation; pagination, gisting, and look-up prompts are verbatim."

---

## Main Result Matrix — Pass Rate × Token Usage

Each cell format: `pass/N (% ) | avg_tok`
- `pass/N (% )` = pass-rate (raw count + percentage)
- `avg_tok` = avg per-task token consumption across all pipeline stages

### Method: Vanilla

| Model | DKR (663) | RSA (566) | PTE (471) | EDS (199) | Overall (1899) | Avg tok/task | Total Token |
|---|---|---|---|---|---|---|---|
| Kimi K2.5 | 111/663 (16.7%) | 76/566 (13.4%) | 81/471 (17.2%) | 24/199 (12.1%) | **292/1899 (15.4%)** | 11,946 | 22,685,933 |
| GLM5 | 119/663 (17.9%) | 86/566 (15.2%) | 81/471 (17.2%) | 20/199 (10.1%) | **306/1899 (16.1%)** | 11,999 | 22,785,626 |
| Deepseek-v3.2 | 110/663 (16.6%) | 76/566 (13.4%) | 76/471 (16.1%) | 23/199 (11.6%) | **285/1899 (15.0%)** | 11,699 | 22,217,132 |
| Qwen3-Next-80b | 94/663 (14.2%) | 62/566 (11.0%) | 49/471 (10.4%) | 21/199 (10.6%) | **226/1899 (11.9%)** | 12,857 | 24,414,993 |
| GPT-OSS-120b | 115/663 (17.3%) | 68/566 (12.0%) | 73/471 (15.5%) | 23/199 (11.6%) | **279/1899 (14.7%)** | 12,640 | 24,003,445 |

### Method: ReadAgent-P

| Model | DKR (663) | RSA (566) | PTE (471) | EDS (199) | Overall (1899) | Avg tok/task | Total Token |
|---|---|---|---|---|---|---|---|
| Kimi K2.5 | 95/663 (14.3%) | 87/566 (15.4%) | 84/471 (17.8%) | 13/199 (6.5%) | **279/1899 (14.7%)** | 14,007 | 26,598,942 |
| GLM5 | 88/663 (13.3%) | 85/566 (15.0%) | 63/471 (13.4%) | 11/199 (5.5%) | **247/1899 (13.0%)** | 13,146 | 24,963,429 |
| Deepseek-v3.2 | 92/663 (13.9%) | 66/566 (11.7%) | 78/471 (16.6%) | 13/199 (6.5%) | **249/1899 (13.1%)** | 13,165 | 25,000,158 |
| Qwen3-Next-80b | 85/663 (12.8%) | 63/566 (11.1%) | 60/471 (12.7%) | 5/199 (2.5%) | **213/1899 (11.2%)** | 15,219 | 28,901,785 |
| GPT-OSS-120b | 92/663 (13.9%) | 71/566 (12.5%) | 70/471 (14.9%) | 16/199 (8.0%) | **249/1899 (13.1%)** | 16,391 | 31,127,279 |

### Method: Ctx2Skill

| Model | DKR (663) | RSA (566) | PTE (471) | EDS (199) | Overall (1899) | Avg tok/task | Total Token |
|---|---|---|---|---|---|---|---|
| Kimi K2.5 | 128/663 (19.3%) | 75/566 (13.3%) | 71/471 (15.1%) | 20/199 (10.1%) | **294/1899 (15.5%)** | 15,163 | 28,794,560 |
| GLM5 | 117/663 (17.6%) | 75/566 (13.3%) | 69/471 (14.6%) | 28/199 (14.1%) | **289/1899 (15.2%)** | 14,346 | 27,243,350 |
| Deepseek-v3.2 | 107/663 (16.1%) | 76/566 (13.4%) | 79/471 (16.8%) | 23/199 (11.6%) | **285/1899 (15.0%)** | 15,126 | 28,724,990 |
| Qwen3-Next-80b | 93/663 (14.0%) | 56/566 (9.9%) | 56/471 (11.9%) | 21/199 (10.6%) | **226/1899 (11.9%)** | 12,854 | 24,409,348 |
| GPT-OSS-120b | 94/663 (14.2%) | 56/566 (9.9%) | 55/471 (11.7%) | 28/199 (14.1%) | **233/1899 (12.3%)** | 15,550 | 29,529,571 |

### Method: CCA-v10 (ours)

| Model | DKR (663) | RSA (566) | PTE (471) | EDS (199) | Overall (1899) | Avg tok/task | Total Token |
|---|---|---|---|---|---|---|---|
| Kimi K2.5 | 140/663 (21.1%) | 120/566 (21.2%) | 123/471 (26.1%) | 23/199 (11.6%) | **406/1899 (21.4%)** | 34,027 | 64,617,913 |
| GLM5 | 156/663 (23.5%) | 112/566 (19.8%) | 118/471 (25.1%) | 16/199 (8.0%) | **402/1899 (21.2%)** | 30,551 | 58,017,090 |
| Deepseek-v3.2 | 118/663 (17.8%) | 95/566 (16.8%) | 106/471 (22.5%) | 18/199 (9.0%) | **337/1899 (17.7%)** | 29,343 | 55,723,032 |
| Qwen3-Next-80b | 102/663 (15.4%) | 55/566 (9.7%) | 69/471 (14.6%) | 9/199 (4.5%) | **235/1899 (12.4%)** | 34,143 | 64,838,262 |
| GPT-OSS-120b | 81/663 (12.2%) | 77/566 (13.6%) | 75/471 (15.9%) | 15/199 (7.5%) | **248/1899 (13.1%)** | 25,903 | 49,189,920 |

## Δ vs Vanilla (lift)

| Model | DKR | RSA | PTE | EDS | **Overall** |
|---|---|---|---|---|---|
| **ReadAgent-P** | | | | | |
| Kimi K2.5 | -2.41 | +1.94 | +0.64 | -5.53 | **-0.68pp** |
| GLM5 | -4.68 | -0.18 | -3.82 | -4.52 | **-3.11pp** |
| Deepseek-v3.2 | -2.71 | -1.77 | +0.42 | -5.03 | **-1.90pp** |
| Qwen3-Next-80b | -1.36 | +0.18 | +2.34 | -8.04 | **-0.68pp** |
| GPT-OSS-120b | -3.47 | +0.53 | -0.64 | -3.52 | **-1.58pp** |
| **Ctx2Skill** | | | | | |
| Kimi K2.5 | +2.56 | -0.18 | -2.12 | -2.01 | **+0.11pp** |
| GLM5 | -0.30 | -1.94 | -2.55 | +4.02 | **-0.90pp** |
| Deepseek-v3.2 | -0.45 | +0.00 | +0.64 | +0.00 | **+0.00pp** |
| Qwen3-Next-80b | -0.15 | -1.06 | +1.49 | +0.00 | **+0.00pp** |
| GPT-OSS-120b | -3.17 | -2.12 | -3.82 | +2.51 | **-2.42pp** |
| **CCA-v10 (ours)** | | | | | |
| Kimi K2.5 | +4.37 | +7.77 | +8.92 | -0.50 | **+6.00pp** |
| GLM5 | +5.58 | +4.59 | +7.86 | -2.01 | **+5.06pp** |
| Deepseek-v3.2 | +1.21 | +3.36 | +6.37 | -2.51 | **+2.74pp** |
| Qwen3-Next-80b | +1.21 | -1.24 | +4.25 | -6.03 | **+0.47pp** |
| GPT-OSS-120b | -5.13 | +1.59 | +0.42 | -4.02 | **-1.63pp** |

---

## Per-Stage Token Breakdown (avg per task)

### CCA-v10 stages (avg tokens per task)

| Stage | Kimi K2.5 | GLM5 | Deepseek-v3.2 | Qwen3-Next-80b | GPT-OSS-120b |
|---|---|---|---|---|---|
| Compiler (amortized) | 4,035 | 4,067 | 4,050 | 4,443 | 3,672 |
| CodeGen (3 modules, amortized) | 2,332 | 1,902 | 1,448 | 1,787 | 717 |
| Reasoner-1 | 16,468 | 16,186 | 15,433 | 16,437 | 15,874 |
| Reasoner-2 (correction) | 11,192 | 8,396 | 8,412 | 11,477 | 5,640 |
| **Total per task** | **34,027** | **30,551** | **29,343** | **34,143** | **25,903** |

### Ctx2Skill stages (avg tokens per task — self-play amortized over 1899 inference tasks)

| Stage | Kimi K2.5 | GLM5 | Deepseek-v3.2 | Qwen3-Next-80b | GPT-OSS-120b |
|---|---|---|---|---|---|
| Challenger (self-play) | 20,687 | 21,254 | 21,189 | 22,343 | 21,995 |
| Reasoner (self-play) | 97,028 | 95,449 | 95,692 | 101,102 | 98,237 |
| Judge (self-play) | 17,632 | 12,502 | 11,213 | 13,645 | 16,827 |
| Proposer-Reasoner | 33,805 | 24,784 | 27,715 | 30,229 | 26,389 |
| Generator-Reasoner | 2,099 | 1,749 | 2,042 | 1,780 | 2,680 |
| Proposer-Challenger | 6,802 | 19,575 | 9,050 | 10,544 | 4,310 |
| Generator-Challenger | 703 | 1,769 | 963 | 832 | 658 |
| **Skill gen total** (amortized) | 178,756 | 177,082 | 167,863 | 180,473 | 171,096 |
| Inference (per task) | 15,163 | 14,346 | 15,126 | 12,854 | 15,550 |
| **Total per task** | **193,919** | **191,428** | **182,989** | **193,327** | **186,646** |

### ReadAgent-P stages

Per-task token cost (amortizing per-context paginate + gist over the tasks sharing the same context). Values in tokens.

| Stage | Kimi K2.5 | GLM5 | Deepseek-v3.2 | Qwen3-Next-80b | GPT-OSS-120b |
|---|---|---|---|---|---|
| Pagination (per ctx, total) | 1,774,199 | 1,701,445 | 1,706,094 | 2,031,103 | 1,607,703 |
| Gisting (per ctx, total) | 1,034,585 | 945,740 | 991,908 | 947,277 | 1,206,279 |
| Look-Up (per task, total) | 9,527,584 | 9,320,073 | 9,488,137 | 9,835,581 | 10,234,288 |
| Answer (per task, total) | 12,133,830 | 11,350,966 | 11,698,233 | 12,928,422 | 13,387,788 |
| **Grand total (1899 tasks)** | **24,470,198** | **23,318,224** | **23,884,372** | **25,742,383** | **26,436,058** |
| **Avg per task** | **12,886** | **12,279** | **12,577** | **13,556** | **13,921** |

### Vanilla stages

| Stage | Kimi K2.5 | GLM5 | Deepseek-v3.2 | Qwen3-Next-80b | GPT-OSS-120b |
|---|---|---|---|---|---|
| Inference (per task, total) | 22,685,933 | 22,785,626 | 22,217,132 | 24,414,993 | 24,003,445 |
| **Avg per task** | **11,946** | **11,999** | **11,699** | **12,857** | **12,640** |

---

## Sub-category Pass Rate Breakdown

### DKR — Vanilla vs CCA-v10 (ours), per model

Each cell: Vanilla → CCA-v10 (Δpp)

| Sub-cat | N | Kimi | GLM5 | Deepseek | Qwen3 | GPT-OSS | Best Method × Model |
|---|---|---|---|---|---|---|---|
| **Management** | 112 | 15.2→40.2 (+25.0)↑ | 17.0→37.5 (+20.5)↑ | 17.0→27.7 (+10.7)↑ | 13.4→30.4 (+17.0)↑ | 13.4→15.2 (+1.8) | CCA-v10 × Kimi (45/112 = 40.2%) |
| **Humanities** | 124 | 17.7→21.8 (+4.0) | 15.3→28.2 (+12.9)↑ | 21.0→20.2 (-0.8) | 12.9→8.1 (-4.8) | 19.4→14.5 (-4.8) | CCA-v10 × GLM5 (35/124 = 28.2%) |
| **Healthcare** | 105 | 10.5→16.2 (+5.7)↑ | 15.2→14.3 (-1.0) | 10.5→18.1 (+7.6)↑ | 4.8→12.4 (+7.6)↑ | 14.3→15.2 (+1.0) | ReadAgent-P × Kimi (21/105 = 20.0%) |
| **Finance** | 101 | 29.7→17.8 (-11.9)↓ | 33.7→24.8 (-8.9)↓ | 25.7→16.8 (-8.9)↓ | 27.7→13.9 (-13.9)↓ | 28.7→10.9 (-17.8)↓ | Vanilla × GLM5 (34/101 = 33.7%) |
| **Science** | 88 | 18.2→11.4 (-6.8)↓ | 15.9→14.8 (-1.1) | 13.6→15.9 (+2.3) | 20.5→11.4 (-9.1)↓ | 14.8→11.4 (-3.4) | Vanilla × Qwen3 (18/88 = 20.5%) |
| **Legal Advisory** | 76 | 7.9→19.7 (+11.8)↑ | 7.9→17.1 (+9.2)↑ | 3.9→9.2 (+5.3)↑ | 5.3→22.4 (+17.1)↑ | 11.8→7.9 (-3.9) | CCA-v10 × Qwen3 (17/76 = 22.4%) |
| **Lifestyle** | 57 | 15.8→14.0 (-1.8) | 19.3→22.8 (+3.5) | 22.8→8.8 (-14.0)↓ | 14.0→7.0 (-7.0)↓ | 17.5→5.3 (-12.3)↓ | Ctx2Skill × Deepseek (14/57 = 24.6%) |

### RSA — Vanilla vs CCA-v10 (ours), per model

Each cell: Vanilla → CCA-v10 (Δpp)

| Sub-cat | N | Kimi | GLM5 | Deepseek | Qwen3 | GPT-OSS | Best Method × Model |
|---|---|---|---|---|---|---|---|
| **Game Mechanics** | 137 | 19.7→12.4 (-7.3)↓ | 21.9→13.1 (-8.8)↓ | 21.9→9.5 (-12.4)↓ | 16.1→2.2 (-13.9)↓ | 16.8→10.2 (-6.6)↓ | Vanilla × GLM5 (30/137 = 21.9%) |
| **Technical Standards** | 201 | 12.9→22.4 (+9.5)↑ | 15.9→19.4 (+3.5) | 13.9→14.4 (+0.5) | 12.9→9.0 (-4.0) | 13.4→10.9 (-2.5) | CCA-v10 × Kimi (45/201 = 22.4%) |
| **Mathematical Formalism** | 69 | 2.9→10.1 (+7.2)↑ | 5.8→13.0 (+7.2)↑ | 8.7→10.1 (+1.4) | 5.8→8.7 (+2.9) | 5.8→8.7 (+2.9) | ReadAgent-P × Kimi (9/69 = 13.0%) |
| **Legal & Regulatory** | 92 | 16.3→38.0 (+21.7)↑ | 15.2→35.9 (+20.7)↑ | 7.6→34.8 (+27.2)↑ | 5.4→26.1 (+20.7)↑ | 6.5→28.3 (+21.7)↑ | CCA-v10 × Kimi (35/92 = 38.0%) |
| **Programming Syntax** | 67 | 9.0→23.9 (+14.9)↑ | 9.0→19.4 (+10.4)↑ | 7.5→20.9 (+13.4)↑ | 7.5→6.0 (-1.5) | 11.9→13.4 (+1.5) | CCA-v10 × Kimi (16/67 = 23.9%) |

### PTE — Vanilla vs CCA-v10 (ours), per model

Each cell: Vanilla → CCA-v10 (Δpp)

| Sub-cat | N | Kimi | GLM5 | Deepseek | Qwen3 | GPT-OSS | Best Method × Model |
|---|---|---|---|---|---|---|---|
| **Operational Procedures** | 185 | 10.8→23.2 (+12.4)↑ | 8.6→18.4 (+9.7)↑ | 9.2→20.5 (+11.4)↑ | 7.6→10.8 (+3.2) | 9.7→13.0 (+3.2) | CCA-v10 × Kimi (43/185 = 23.2%) |
| **Workflow Orchestration** | 229 | 24.5→33.2 (+8.7)↑ | 25.3→35.8 (+10.5)↑ | 21.8→28.4 (+6.6)↑ | 13.1→19.7 (+6.6)↑ | 22.3→21.8 (-0.4) | CCA-v10 × GLM5 (82/229 = 35.8%) |
| **Instructional Procedures** | 57 | 8.8→7.0 (-1.8) | 12.3→3.5 (-8.8)↓ | 15.8→5.3 (-10.5)↓ | 8.8→7.0 (-1.8) | 7.0→1.8 (-5.3)↓ | Vanilla × Deepseek (9/57 = 15.8%) |

### EDS — Vanilla vs CCA-v10 (ours), per model

Each cell: Vanilla → CCA-v10 (Δpp)

| Sub-cat | N | Kimi | GLM5 | Deepseek | Qwen3 | GPT-OSS | Best Method × Model |
|---|---|---|---|---|---|---|---|
| **Observational Data** | 95 | 12.6→9.5 (-3.2) | 13.7→5.3 (-8.4)↓ | 17.9→7.4 (-10.5)↓ | 12.6→5.3 (-7.4)↓ | 10.5→6.3 (-4.2) | Vanilla × Deepseek (17/95 = 17.9%) |
| **Experimental Data** | 45 | 8.9→20.0 (+11.1)↑ | 6.7→13.3 (+6.7)↑ | 6.7→15.6 (+8.9)↑ | 6.7→2.2 (-4.4) | 13.3→17.8 (+4.4) | ReadAgent-P × Deepseek (9/45 = 20.0%) |
| **Simulation Environment** | 59 | 13.6→8.5 (-5.1)↓ | 6.8→8.5 (+1.7) | 5.1→6.8 (+1.7) | 10.2→5.1 (-5.1)↓ | 11.9→1.7 (-10.2)↓ | Vanilla × Kimi (8/59 = 13.6%) |

---

## Token Tracking Specs

### All methods must record per-stage tokens

Every LLM call's `usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens` must be captured and saved.

### Max-tokens validation (truncation audit)

To guarantee no output truncation invalidates pass-rate measurements, we performed a two-pass audit:

1. **Initial pass**: each method ran with its default `max_tokens` (Vanilla / Ctx2Skill / CCA-v10: 8192 for kimi/glm5/qwen3/gpt-oss, 16384 for deepseek; ReadAgent answer stage: 4096).
2. **Truncation scan**: for each (method × model × task), output length (in tokens, approximated as chars/3.5) was compared to the cap. Tasks with `output_tokens ≥ 0.98 × cap` were flagged as truncation suspects.
3. **Re-run all suspects at 32,768 token cap** — well above the maximum observed output of any task in the benchmark.
4. **Merge re-run results** back into per-method inference files.
5. **Re-audit**: post-merge, the maximum output across all rerun tasks was 14,594 tokens (5611 tokens avg) — well under the 32K ceiling. No re-run output approached the new cap.

**Result**: 199 originally-suspect tasks across 14 method×model pairs were re-generated. Post-audit, no task in any of the released inference files has output near its `max_tokens` cap, so reported pass rates are not biased by output truncation.

Suspect counts per (method × model):
- Vanilla: kimi=18, glm5=20, qwen3=4, gpt-oss=6, deepseek=0 (16K cap was sufficient)
- ReadAgent: kimi=69, qwen3=22, gpt-oss=16, deepseek=16, glm5=9 (4096 cap was too low — re-run at 32K)
- Ctx2Skill: kimi=14, qwen3=4, gpt-oss=1, glm5=0, deepseek=0

### Output JSON format per run

Each task's `cca_meta` block must include:
```json
{
  "method": "vanilla | autoskill_doc | ctx2skill | cca_v10",
  "model": "kimi-k2.5 | glm-5 | ...",
  "n_tasks_in_context_group": int,
  "tokens_by_stage": {
    "stage_name_1": {"input": int, "output": int, "total": int, "n_calls": int},
    ...
  },
  "tokens_total_per_task": int (amortized across context group),
  "score": 0 | 1
}
```

Stage names per method:
- **Vanilla**: `inference`
- **ReadAgent-P**: `paginate` (per-ctx), `gist` (per-ctx, parallel), `lookup` (per-task), `answer` (per-task)
- **Ctx2Skill**: `challenger`, `reasoner_selfplay`, `judge_selfplay`, `proposer_reasoner`, `generator_reasoner`, `proposer_challenger`, `generator_challenger`, `inference`
- **CCA-v10**: `compiler`, `codegen_per_module`, `reasoner_1`, `reasoner_2`

---

## Execution Plan

### Phase 1: Implementation — DONE
- [x] Port Ctx2Skill to Bedrock (`bedrock_compat.py` + `api_client.py` + 5 prompts intact)
- [x] Add token tracking via context-manager `with track_stage()`
- [x] Implement ReadAgent-P (Bedrock port from official Colab prompts, ~250 lines)
- [x] CCA-v10 wrapper tracks all stages
- [x] Per-method `run_v10*_full1899.py` / `readagent_bedrock.py` runners

### Phase 2: Smoke — DONE
- [x] Smoke ReadAgent on 1 task, CCA-v10 variants on dual 100+100 subset

### Phase 3: Self-play / skill generation
- [x] Ctx2Skill: 4/5 backbones complete (gpt-oss, qwen3, kimi-k2.5, deepseek-v3.2); glm-5 still in self-play

### Phase 4: Full inference
- [x] Vanilla × 5 backbones × 1899 — DONE
- [x] ReadAgent-P × 5 backbones × 1899 — DONE
- [x] Ctx2Skill × 4 backbones × 1899 — DONE (glm-5 pending)
- [ ] CCA-v10 base × 5 backbones × 1899 — pending re-run (old Kimi 21.12% / GLM5 25.71% lacked token tracking)

### Phase 5: Grade + Aggregate
- [ ] GPT-5.1 grade × ~20 runs × 1899 tasks (awaiting user authorization to launch)
- [ ] Fill all 4 method pass-rate columns + Δ table + sub-cat breakdowns

---

## Notes / Risk Tracker

### Implementation risks
- **Bedrock provider for Ctx2Skill**: need to write wrapper compatible with their `client.chat.completions.create()` interface
- **Ctx2Skill self-play wall time**: ~12.5K calls per backbone for skill gen, might be slow even with parallelism
- **Token budget for skill files**: large skills may exceed model context limits during inference

### Paper defense pre-emptive answers
- **"Why ReadAgent-P?"** → Published baseline (Lee et al., 2024 ICML) for long-context document handling via gist memory; we use official prompts verbatim (only answer prompt adapted for free-form replies)
- **"Why no PEEK?"** → PEEK is designed for RLM agents with REPL trajectories; CL-bench uses single-shot inference, making PEEK's distiller signal weak (acknowledged in Related Work)
- **"Why not include other methods like ReAct/Reflexion?"** → They target tool-use/multi-iteration agent settings, orthogonal to context-learning paradigm tested here
- **"Why not include AutoSkill-Doc or other ICL retrieval methods?"** → ICL retrieval methods (UDR/MDR/IDS/CASE) require a demo pool which CL-bench does not provide; AutoSkill (Yang et al.) was designed for skill extraction from action trajectories, not the document-style contexts in CL-bench
