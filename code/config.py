"""
Central config for CCA inference + evaluation.

Fill in your API keys below once, and run_cca.py / eval.py will pick them up
automatically — no need to pass --api-key on every command. A command-line
--api-key always overrides what is set here.

⚠️  SECURITY: this repository is PUBLIC. Never commit real API keys — fill them
    in on your local copy only. If you commit a key by accident, rotate it
    immediately (deleting the commit is not enough; assume it's compromised).
    Alternatively, leave this file blank and pass keys via env vars
    (OPENAI_API_KEY, ANTHROPIC_API_KEY) or the CLI (--api-key).

The inference defaults below are locked to the paper's experimental setup so
reproduction runs on GPT-5.x / Claude / Bedrock are directly comparable to the
numbers reported in the paper.
"""

# ------------------------------------------------------------------
# API keys (fill these in)
# ------------------------------------------------------------------
OPENAI_API_KEY    = ""   # "sk-..."        used by --provider openai  and the eval.py judge
ANTHROPIC_API_KEY = ""   # "sk-ant-..."    used by --provider anthropic

# ------------------------------------------------------------------
# Paper-matching inference settings  (do NOT change for faithful reproduction)
# Paper §4.2/§4.4: temperature 0.0 (greedy, reproducible); per-call output cap 8192.
# ------------------------------------------------------------------
TEMPERATURE       = 0.0
MAX_OUTPUT_TOKENS = 8192     # answer / reasoner output cap (the graded output)

# The Compiler emits a long JSON IR; verbose models (e.g. Claude) overflow an 8192
# cap and the IR gets truncated -> empty/garbage IR -> CCA silently degrades. Give
# the Compiler stage its own larger cap. This is internal scaffolding, not the
# graded answer, so it does not affect the paper's 8192 answer setting.
MAX_COMPILER_TOKENS = 16384

# ------------------------------------------------------------------
# Grading: the paper uses GPT-5.1 as the LLM judge for ALL models under test,
# so pass rates stay comparable regardless of which model produced the answer.
# ------------------------------------------------------------------
JUDGE_MODEL = "gpt-5.1"
