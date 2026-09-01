# CCA: Context Compilation Architecture

Official code repository for the EMNLP 2026 Findings paper:

**Compile, Don't Memorize: A Context Compilation Architecture (CCA) for In-Context Learning**
Jinhu Qi, Minda Hu, Wentao Zhang, Weiqiang Jin, Yanyu Chen, Junli Wang, Irwin King
The Chinese University of Hong Kong · Macao Polytechnic University · Xi'an Jiaotong University · University of Science and Technology of China

📄 [Paper (arXiv)](https://arxiv.org/abs/TBD) · 📊 [OpenReview](https://openreview.net/forum?id=fkHzqnhdIY)

---

## What is CCA?

Standard in-context learning (ICL) pushes long, rule-dense prose through an LLM in a single forward pass, and one overlooked rule fails the whole response. On CL-bench, even strong open-weights models pass only 12–16% of tasks under this "read-and-reason" paradigm.

**CCA compiles context instead of memorising it.** The paper's central novelty is a *typed intermediate representation (IR) with fixed slots*:

```
rules.{must_do, must_not, conditional}
output_spec
available_tools
data_profile
```

Any prose context is compiled once into this typed IR. Executable Python verifiers and a violation-gated correction loop follow as downstream consequences.

**Result on CL-bench (1,899 tasks, 4 open base models):** Kimi K2.5 lifts from **15.4% → 21.4%** (+6.0pp, p<0.0001 vs Self-Refine), with gains concentrated on rule-dense sub-categories.

---

## Repository status

**🚧 Public release in progress.** We are in the process of cleaning up experimental code, cached completions, and evaluation scripts from a research-messy state into a reproducible public release. Expected release timeline:

| Component | Status | ETA |
|---|---|---|
| Paper (arXiv v1) | ✅ Available | Sep 2026 |
| CCA pipeline (`cca_core.py`) | 🔨 Cleaning | Mid-Sep 2026 |
| CL-bench evaluation scripts | 🔨 Cleaning | Mid-Sep 2026 |
| Cached completions (4 methods × 4 models × 1,899 tasks) | 📦 Packaging | Late Sep 2026 |
| CCA-Adaptive gate (~30 lines) | 🔨 Cleaning | Late Sep 2026 |
| LongBench-v2 adapter (503 tasks) | 🔨 Cleaning | Late Sep 2026 |
| Baseline adapters (Self-Refine, Ctx2Skill, ReadAgent-P) | 🔨 Cleaning | Late Sep 2026 |
| Per-item Dou 2026 Table 3 failure-mode labels | 📦 Packaging | Late Sep 2026 |
| Multi-judge grades (Grok / Gemma / Mistral) with κ | 📦 Packaging | Late Sep 2026 |
| 100-task human audit | 🗓 Planned | Oct 2026 |

**Watch or star this repo** to be notified when releases land. Feel free to open an issue if you need a specific artefact urgently — we can prioritise.

---

## Planned repository layout

```
cca-emnlp2026/
├── cca_core.py              # canonical CCA pipeline (Compiler → CodeGen → Reasoner-1 → Verifier → Reasoner-2)
├── cca_adaptive.py          # one-line runtime gate on cca_meta.ir_ok
├── prompts/                 # Compiler / CodeGen / Reasoner-1 / Reasoner-2 prompts (paper §3)
├── runners/
│   ├── run_clbench.py       # main CL-bench 1,899-task evaluation
│   ├── run_longbench_v2.py  # LongBench-v2 503-task cross-benchmark probe
│   └── run_ablation.py      # per-feature ablation (F1–F7)
├── baselines/
│   ├── self_refine.py       # Madaan 2023 same-weights baseline
│   ├── ctx2skill.py         # Si et al. 2026 (ported)
│   └── readagent_p.py       # Lee 2024 (ported)
├── grading/                 # GPT-5.1 rubric grading + multi-judge audit
├── data/
│   ├── failure_modes.jsonl  # per-item Dou 2026 Table 3 labels
│   └── judge_kappa.json     # inter-judge agreement stats
└── docs/
    ├── REPRODUCE.md         # step-by-step reproduction guide
    └── EXPERIMENT_LOG.md    # notes on our experimental setup
```

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{qi2026cca,
  title     = {Compile, Don't Memorize: A Context Compilation Architecture (CCA) for In-Context Learning},
  author    = {Qi, Jinhu and Hu, Minda and Zhang, Wentao and Jin, Weiqiang and Chen, Yanyu and Wang, Junli and King, Irwin},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  url       = {https://openreview.net/forum?id=fkHzqnhdIY}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

---

## Contact

- **Jinhu Qi** (PhD student, first author) — `jhqi25@cse.cuhk.edu.hk`
- **Prof. Irwin King** (supervisor) — `king@cse.cuhk.edu.hk`
- Department of Computer Science and Engineering, The Chinese University of Hong Kong

Issues and questions are welcome via GitHub Issues.

---

## Acknowledgements

The research presented in this paper was partially supported by the Research Grants Council of the Hong Kong Special Administrative Region, China (CUHK 2300246, RGC C1043-24G), (CUHK 14203425, RGC GRF 2151317), and CUHK 7010886.
