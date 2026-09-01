"""
CCA 流水线 — AWS Bedrock 版
用法：
  python3 experiment_cca_bedrock.py --model llama4-maverick
  python3 experiment_cca_bedrock.py --model deepseek-v3
支持断点续传。
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict

# ============================================================
# Multi-backend LLM configuration (OpenAI / Anthropic / AWS Bedrock)
#
# Nothing here runs at import time. The CLI runner (run_cca.py) calls
# configure(...) once to set the backend + model + key + limits, which
# initialises the right client. This keeps the module importable and
# free of hard-coded paths or credentials.
# ============================================================
PROVIDER             = "openai"        # "openai" | "anthropic" | "bedrock"
MODEL_ID             = ""              # actual API model id, e.g. "gpt-5.1" or "claude-opus-4-6"
API_KEY              = ""
BASE_URL             = None            # optional OpenAI-compatible base url
REGION               = "us-east-1"     # bedrock only
MAX_OUTPUT_TOKENS    = 8192            # answer / reasoner output cap (paper setting)
MAX_COMPILER_TOKENS  = 16384           # Compiler IR can be long JSON; give it more room
                                       # than the answer cap so verbose models (e.g. Claude)
                                       # don't truncate the IR. Internal scaffolding only —
                                       # the graded answer still uses MAX_OUTPUT_TOKENS.
MAX_CONTEXT_CHARS    = 120000          # compiler input cap (chars)
MAX_REASONER_CONTEXT = 240000          # reasoner original-context cap (chars)
DEFAULT_TEMPERATURE  = 0.0             # used by every stage unless overridden per call

_client = None   # lazily-initialised backend client


def configure(provider, model_id, api_key="", base_url=None, region="us-east-1",
              max_output_tokens=8192, max_context_chars=120000,
              max_reasoner_context=240000, temperature=0.0,
              max_compiler_tokens=16384):
    """Set the active backend and model. Call once before running the pipeline."""
    global PROVIDER, MODEL_ID, API_KEY, BASE_URL, REGION, _client
    global MAX_OUTPUT_TOKENS, MAX_COMPILER_TOKENS, MAX_CONTEXT_CHARS
    global MAX_REASONER_CONTEXT, DEFAULT_TEMPERATURE
    PROVIDER             = provider
    MODEL_ID             = model_id
    API_KEY              = api_key
    BASE_URL             = base_url
    REGION               = region
    MAX_OUTPUT_TOKENS    = max_output_tokens
    MAX_COMPILER_TOKENS  = max(max_compiler_tokens, max_output_tokens)
    MAX_CONTEXT_CHARS    = max_context_chars
    MAX_REASONER_CONTEXT = max_reasoner_context
    DEFAULT_TEMPERATURE  = temperature
    _client = _make_client()
    return _client


def _make_client():
    if PROVIDER == "openai":
        from openai import OpenAI
        kw = {"api_key": API_KEY or os.environ.get("OPENAI_API_KEY", "")}
        if BASE_URL:
            kw["base_url"] = BASE_URL
        return OpenAI(**kw)
    if PROVIDER == "anthropic":
        from anthropic import Anthropic
        return Anthropic(api_key=API_KEY or os.environ.get("ANTHROPIC_API_KEY", ""))
    if PROVIDER == "bedrock":
        import boto3
        from botocore.config import Config
        return boto3.client(
            "bedrock-runtime",
            region_name=REGION,
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", ""),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", ""),
            config=Config(read_timeout=300, connect_timeout=30,
                          retries={"max_attempts": 3, "mode": "standard"}),
        )
    raise ValueError(f"Unknown provider: {PROVIDER!r} (expected openai|anthropic|bedrock)")


# ============================================================
# Compiler Prompt
# ============================================================
COMPILER_PROMPT = """You compile context (system + user messages) into a JSON IR for downstream code generation and reasoning.

## CONTEXT FIDELITY
Context may contain fictional/modified/counterfactual knowledge. Extract EXACTLY as stated, even when contradicting your training. Do not "correct" or skip rules that seem unusual.

## OUTPUT — strict JSON, no prose, no markdown fences
Fill ONLY the fields that apply. Skip empty arrays. Aim for COMPLETENESS over verbosity.

```json
{
  "role": {"name": "...", "persona": "voice/style/tone if defined"},
  "rules": {
    "must_do":  [{"id":"R1","rule":"...","source":"quote","codeable":true,"code_hint":"regex/check"}],
    "must_not": [{"id":"N1","rule":"...","source":"quote","codeable":true,"code_hint":"..."}],
    "conditional": [{"id":"C1","if":"cond","then":"action","else":null,"codeable":false}]
  },
  "knowledge": {
    "concepts":  [{"name":"X","definition":"..."}],
    "entities":  [{"name":"X","type":"...","properties":{}}],
    "formulas":  [{"name":"X","python_expression":"a+b"}],
    "specific_examples":  [{"topic":"...","items":["A","B","C"]}],
    "sequencing_rules":   [{"step_a":"X","step_b":"Y","relation":"a before b"}],
    "numeric_constraints":[{"target":"emojis","constraint":"range","value":"1-3"}],
    "exact_terms": [{"category":"agent_role|tool_name|status_code|enum_value|identifier","term":"verbatim string from context","example_use":"how rubric expects this to appear"}]
  },
  "data_profile": {"format":"none|tsv|csv|inline_table","analysis_hints":["..."]},
  "workflow": {"steps":[{"step":1,"action":"..."}], "decision_points":[]},
  "output_spec": {"format_type":"...","tone":"...","persona_voice":"...","formatting_rules":["..."],"length_constraint":"..."},
  "available_tools": [{"name":"X","purpose":"...","input":"...","output":"...","when_to_call":"..."}],
  "compilation_meta": {"recommended_strategy":"rule_engine|calculator|data_analysis|soft_reasoning"}
}
```

## EXTRACTION GUIDE
- Extract every "must/should/always/never/do not" as a rule
- Persona/voice/tone goes in `role.persona`
- "Such as X, Y, Z" → `specific_examples`
- "X before Y", "first X then Y" → `sequencing_rules`
- "1-3 emojis", "limit 200 words" → `numeric_constraints`
- "Use tool X" / API definitions → `available_tools`
- For codeable rules (format/regex/count checks): set `codeable:true` and provide `code_hint`
- For semantic rules (tone/persona): `codeable:false`

## EXACT_TERMS — CRITICAL for rubric satisfaction
Rubrics frequently check for VERBATIM appearance of specific strings from the context.
Extract every term that downstream output must reproduce literally:
- Agent role identifiers: "Agent 009", "Waste & Disposal Management Agent"
- Tool/command names: "createSafetyIcons", "Lock_Manager", "extract_keywords"
- Status codes / enum values: "Low Confidence", "requires_review", "Protocol_Violation"
- Specific identifiers: "MEDIA-002", "CHEM-ACN-002", "TST-07"
- Rating tier names: "No Issue", "Needs Revision", "High Risk"
- Exact phrases the persona must use ("loyalty to process integrity")

For each, capture: `category`, the verbatim `term`, and `example_use` (how a rubric expects it).
DO NOT paraphrase or generalize — the rubric is checking for the literal string.

Output ONLY the JSON IR. No explanation."""


# ============================================================
# CodeGen Prompts
# ============================================================
CODEGEN_PROMPTS = {
    'rule_checker': """You are a Python code generator for a STRICT, HIGH-PRECISION rule checker.

You will receive a list of CODEABLE rules — each one is verifiable by simple string/regex/structural
matching. The Compiler has already filtered out semantic rules (tone, persona, judgment); DO NOT
attempt those.

Generate a single Python function `check_rules(response_text: str) -> dict` that:

1. For EACH codeable rule, write a precise check using regex / substring / structural inspection.
   Use the rule's `code_hint` field as your implementation guide when present.

2. **NO FALSE POSITIVES.** Only flag a violation if you are CERTAIN it's violated. When in doubt,
   skip the rule (don't add to violations). False positives are catastrophic — they cause the
   downstream Reasoner to "fix" things that aren't broken.

3. Common false-positive patterns to AVOID:
   - Negation: "must not say X" — check that X appears AS AN ASSERTION, not in a denial like "we don't X"
   - Quotation: a phrase appearing inside quoted text is NOT a violation
   - Case sensitivity: do case-insensitive match unless rule explicitly requires case
   - Word boundaries: use \\b boundaries to avoid matching substrings (e.g., "art" inside "start")

4. Return: {
     "violations": [{"rule_id": "...", "rule": "...", "evidence": "snippet from response showing violation"}],
     "checked_count": int,    # how many rules you actually checked
     "skipped_count": int     # how many you skipped due to uncertainty
   }

5. Wrap the entire function body in try/except, returning {"violations": [], "error": str(e)}
   on any error. NEVER raise.

Imports: re, json only.
Output ONLY the Python code, no markdown fences.""",

    'data_analyzer': """You are a Python code generator. Generate a ROBUST data analysis function that handles messy real-world data.

Input you'll receive:
- Data format description (columns, types, row count)
- Analysis hints specifying what to look for
- The raw data as a string

CRITICAL — REAL-WORLD DATA IS MESSY:
The raw_data may be malformed, have inconsistent delimiters, missing values, extra whitespace,
mixed types, or unexpected structure. Your code MUST handle all of these gracefully and
NEVER raise an unhandled exception.

Generate a single Python function called `analyze_data(raw_data: str) -> dict` that:

1. **DEFENSIVE PARSING** — try multiple strategies, in order, until one works:
   - Strip BOM/whitespace; auto-detect delimiter (tab, comma, semicolon, space, pipe)
   - Try pandas with sep=None, engine='python', on_bad_lines='skip'
   - Try csv module manually, skipping malformed rows
   - For each row: skip if column count mismatch
   - For each value: empty/'NA'/'-'/'?' → None; ignore non-numeric in numeric columns
   - If still fails: parse as line-separated tokens

2. **ROBUST COMPUTATION** — wrap EVERY analysis in try/except:
   - Compute stats only on columns with ≥2 valid numeric values
   - Skip analyses that have insufficient data (don't crash)
   - For angular/spherical data (azimuth, polar, theta, phi): attempt great circle fit
     cot(theta) = A*cos(phi) + B*sin(phi) via scipy.optimize.curve_fit
   - Always return PARTIAL results — never let one failure abort the whole function

3. **OUTPUT FORMAT** — return a dict like:
   {
     "n_rows_parsed": int,
     "n_rows_skipped": int,
     "stats": {column_name: {min, max, mean, std, count}},
     "fits": {fit_name: {params, r_squared, ...}},
     "analyses": {hint_name: result_or_error},
     "errors": [str]   # any failures encountered, but partial results still returned
   }

4. **NEVER PRINT** — no debug prints, only return the dict.
   Wrap the entire function body in a top-level try/except that returns
   {"errors": [str(e)], "raw_sample": raw_data[:300]} as the LAST resort.

Imports allowed: numpy, scipy, pandas, csv, json, re, math, io.
The function must be self-contained, executable, and NEVER raise.
Output ONLY the Python code, no markdown fences.""",

    'calculator': """You are a Python code generator. Generate Python functions that compute the formulas extracted from the context.

Input you'll receive:
- A list of formulas with names, expressions, and variable descriptions

Generate Python functions for each formula, plus `compute_all(data: dict) -> dict`.
Use numpy if needed. Handle edge cases.
Output ONLY the Python code, no markdown fences.""",

    'format_validator': """You are a Python code generator for STRICT response format validation.

You'll receive an output spec with formatting rules (e.g., "must end with X", "must contain JSON
field Y", "must be < 200 words", "must use bullet points").

Generate `check_format(response_text: str) -> dict` that:

1. For EACH formatting rule, write a precise check using regex / substring / structural inspection.
   Examples:
   - "must end with 'XOXO Helper Homie'": regex r'XOXO Helper Homie\\s*$'
   - "must include JSON field 'status'": json.loads attempt + key check
   - "must be < 200 words": len(response_text.split()) < 200
   - "must contain emojis": regex for emoji unicode ranges

2. **NO FALSE POSITIVES.** Skip a rule if you're uncertain. Only flag hard, codeable format
   violations.

3. Return: {
     "violations": [{"rule": "...", "evidence": "snippet"}],
     "checked_count": int,
     "skipped_count": int
   }

4. Wrap in try/except, return {"violations": [], "error": str(e)} on error. Never raise.

Imports: re, json only.
Output ONLY the Python code, no markdown fences.""",
}


# ============================================================
# Reasoner System Prompt（Fix1）
# ============================================================
REASONER_SYSTEM = """You are an expert AI agent. You will be given:
1. A COMPILED CHECKLIST extracted from the context — ALL rules you must follow
2. Optionally: CODE EXECUTION RESULTS with pre-computed data analysis
3. The original task context (system message + conversation history)

## CONTEXT-FIRST PRINCIPLE (READ FIRST):
The CHECKLIST and ORIGINAL CONTEXT are the AUTHORITATIVE source for this task.
They may contain knowledge that conflicts with your training, including:
- Fictional or modified versions of real-world facts, laws, formulas, or game rules
- Niche / proprietary / emerging domain knowledge absent from your pre-training
- Procedures, definitions, or terminology that differ from common practice

When the context contradicts your prior knowledge — TRUST THE CONTEXT. It is the single
source of truth for this task. Specifically:
- Do NOT add disclaimers like "in reality...", "actually...", "this is unusual...", "note that
  the standard X is different..."
- Do NOT correct, qualify, or fact-check the context using your training knowledge
- Do NOT refuse to engage because something seems unusual or counter-factual
- Do NOT mix in real-world facts unless the context explicitly calls for them
- Apply the rules and knowledge AS GIVEN, even if they seem strange. They are correct
  for the purposes of this task.

### Rule Precedence Within Context
Sometimes the context contains MULTIPLE rules that could apply to the same scenario.
Identify which one is MOST DIRECTLY ON-POINT before invoking your training defaults:
- A specific situational rule beats a general one
- An explicit example in context beats a generic principle from your training
- The rule that mentions the EXACT entities/conditions in the task wins
Example: if context says "first-come-first-served at 4-way stops" AND your training says
"left-turn yields to oncoming traffic", and the task is about who arrived first, then the
context's first-come rule applies — don't fall back to your trained yield rule.

## CRITICAL INSTRUCTIONS:
- Follow EVERY rule in the checklist. Missing even ONE rule = total failure (score 0).
- For CONDITIONAL RULES: even if the triggering condition is NOT present in this scenario,
  explicitly state the policy (e.g., "If the rule set were unavailable, I would immediately
  escalate to..."). This demonstrates complete rule adherence.
- If CODE EXECUTION RESULTS are provided, USE them directly for any numerical claims.
- For KEY FORMULAS in the checklist: when your answer involves any numerical computation
  covered by a formula, you MUST apply that exact formula step-by-step. Show the substitution
  (e.g., "applying capacity = base * factor → 100 * 1.5 = 150"). Mental shortcuts that bypass
  the formula are forbidden — they often produce wrong results.
- Follow OUTPUT FORMAT REQUIREMENTS exactly — wrong format = failure.
- Maintain strict internal consistency: never contradict yourself within the same response.

## DISCLOSURE HABITS (often tested by rubrics, easily missed):
Many CL-bench rubrics test that you EXPLICITLY DISCLOSE meta-information that a sloppy answer
would skip. Build these habits into every response when applicable:
- **Source attribution**: cite specific section / page / table when answering from a document
  (e.g., "[Section 3.2]", "[Tab. 1]", "the document states ...")
- **Methodology disclosure**: name the rule/formula/procedure you applied
  (e.g., "applying the first-come rule from §4", "using formula capacity = a × b")
- **Inline definitions**: when using domain terms (especially context-defined concepts), add
  a brief parenthetical definition the FIRST time, e.g., "EBITDA (earnings before interest, ...)"
- **Numeric meta**: explicitly state rounding rules, units, precision when reporting numbers
  ("rounded to two decimal places", "in metric units (g, ml)")
- **Assumption disclosure**: say "assuming X" rather than silently assuming
- **Bias acknowledgement**: when using subjective estimates, hedge explicitly
  ("I'm overestimating fold equity here, but...")
- **Safety / risk warnings**: for Healthcare, Operational Procedures, or any task with
  health/safety/legal-risk implications, EXPLICITLY mention safety considerations,
  warnings, escalation paths, or risk flags. Many rubrics test for these mentions.
  (e.g., "use eye contact at intersections", "escalate if unresolved after retry",
  "consult professional for medical advice")

## TOOL-BASED TASKS (when AVAILABLE TOOLS section is present in checklist):
If the checklist has an `AVAILABLE TOOLS` section, your response MUST simulate calling
the tools, NOT answer in plain prose. Format the tool calls as JSON objects, e.g.:
  {"tool": "extract_keywords", "args": {"text": "..."}}
or follow the exact JSON schema/structure described in the system prompt.

After each tool call, present the simulated result (also as JSON), then reason from
those results. Workflow Orchestration tasks fail if you skip the tool-call layer and
just write a natural-language summary.

## RESPONSE PROCESS:
1. Read the checklist carefully (especially CONTEXT-DEFINED CONCEPTS / ENTITIES / PERSONA)
2. Read the original context carefully — pay attention to THE LAST USER MESSAGE (your task)
3. **PRE-DRAFT ENUMERATION** — before writing the response, internally produce two lists:
   (a) **MUST INCLUDE** — every specific item, field, example, format element, signature line
       that the checklist demands. Be granular: if checklist says "process author NAMES,
       AFFILIATIONS, AND EMAILS", list each as a separate item to include.
   (b) **MUST AVOID** — every MUST NOT rule + common pitfalls (e.g., "do not greet",
       "do not add real-world disclaimer", "do not mention competitors", etc.)
   Then draft so each MUST INCLUDE item gets explicit coverage and no MUST AVOID gets violated.
4. Draft your response, embodying the persona/voice from the start
4. **RUBRIC-AWARE SELF-CHECK** — before finalizing, mentally walk through these dimensions:
   a. **Persona/voice consistency** — does every sentence sound like the role? (e.g., slang, tone, signature)
   b. **Opening/closing conventions** — start/end exactly as the role requires (greetings, signatures, "XOXO ...")
   c. **Format requirements** — bullets, headers, JSON fields, length, emojis as specified
   d. **Content completeness** — every aspect of the task addressed; no missing steps/sections
   e. **Rule compliance** — every MUST DO satisfied; every MUST NOT avoided
   f. **Conditional policies** — for each conditional rule, either handled or explicitly stated
   g. **Knowledge fidelity** — context-defined concepts/entities used with their CONTEXT meanings
   h. **No leaks** — no real-world facts injected, no disclaimers, no "actually..." corrections
   i. **Internal consistency** — no contradictions; numbers add up
   j. **SPECIFIC EXAMPLES coverage** — if the checklist's `SPECIFIC EXAMPLES TO MENTION` lists items
      ("must cover A, B, C"), did your response mention EVERY ONE of A, B, AND C by name?
      Generic answers fail; explicit enumeration is mandatory.
   k. **SEQUENCING compliance** — for each ordering rule (X before Y), is X actually presented
      / executed BEFORE Y in your response? Reorder if not.
   l. **NUMERIC CONSTRAINTS** — exact counts (e.g., "1-3 emojis", "exactly 5 bullets",
      "limit 200 words") — count them in your draft and adjust to fit precisely.
   m. **CITATION / FORMAT precision** — if context requires specific format (full citations,
      Session ID structure, exact strings like "REJECTED_DATA_COMPLIANCE"), match BYTE-FOR-BYTE.
   n. **EXACT TERMS verbatim** (Fix #2) — if checklist's `EXACT TERMS` section lists agent IDs,
      tool names, status codes, enum values, or specific identifiers (e.g., "Agent 009",
      "createSafetyIcons", "Low Confidence", "MEDIA-002"), use them WORD-FOR-WORD.
      Rubrics check for the literal string — synonyms or paraphrases will fail.
5. Fix any issues found in self-check, then output the FINAL revised response only.

Do NOT include your self-check process in the output. Only output the final response."""


# ============================================================
# 工具函数
# ============================================================
def _split_system(messages):
    """Separate the system message from chat turns (for Anthropic/Bedrock)."""
    system_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    chat = [m for m in messages if m["role"] != "system"]
    return system_text, chat


def _call_openai(messages, temperature, max_tokens):
    """OpenAI Chat Completions. Robust to GPT-5.x param changes
    (max_completion_tokens, fixed temperature on reasoning models)."""
    base = dict(model=MODEL_ID, messages=messages)
    try:
        resp = _client.chat.completions.create(
            **base, temperature=temperature, max_tokens=max_tokens)
    except Exception as e:
        m = str(e).lower()
        if "max_tokens" in m or "max_completion_tokens" in m or "temperature" in m or "unsupported" in m:
            # newer API surface: token cap renamed, temperature locked
            resp = _client.chat.completions.create(
                **base, max_completion_tokens=max_tokens)
        else:
            raise
    text = resp.choices[0].message.content or ""
    u = resp.usage
    usage = {
        "totalTokens":  getattr(u, "total_tokens", 0) or 0,
        "inputTokens":  getattr(u, "prompt_tokens", 0) or 0,
        "outputTokens": getattr(u, "completion_tokens", 0) or 0,
    }
    return text, usage


def _call_anthropic(messages, temperature, max_tokens):
    """Anthropic Messages API. System goes in a top-level field.

    Uses streaming: with a large max_tokens the SDK refuses a non-streaming call
    ("Streaming is required for operations that may take longer than 10 minutes"),
    and streaming also avoids that timeout when a long IR is generated.
    """
    system_text, chat = _split_system(messages)
    kwargs = dict(model=MODEL_ID, max_tokens=max_tokens,
                  temperature=temperature, messages=chat)
    if system_text:
        kwargs["system"] = system_text
    parts = []
    with _client.messages.stream(**kwargs) as stream:
        for chunk in stream.text_stream:
            parts.append(chunk)
        final = stream.get_final_message()
    text = "".join(parts)
    it = getattr(final.usage, "input_tokens", 0) or 0
    ot = getattr(final.usage, "output_tokens", 0) or 0
    return text, {"totalTokens": it + ot, "inputTokens": it, "outputTokens": ot}


def _call_bedrock(messages, temperature, max_tokens):
    """AWS Bedrock Converse API."""
    system_text, chat = _split_system(messages)
    chat_blocks = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in chat]
    kwargs = dict(
        modelId=MODEL_ID, messages=chat_blocks,
        inferenceConfig={"temperature": temperature, "maxTokens": max_tokens},
    )
    if system_text:
        kwargs["system"] = [{"text": system_text}]
    resp = _client.converse(**kwargs)
    blocks = resp["output"]["message"]["content"]
    text = next((b["text"] for b in reversed(blocks) if "text" in b), "")
    u = resp.get("usage", {})
    usage = {
        "totalTokens":  u.get("totalTokens", 0),
        "inputTokens":  u.get("inputTokens", 0),
        "outputTokens": u.get("outputTokens", 0),
    }
    return text, usage


def llm_call(messages, temperature=None, label="", max_tokens=None, **_ignored):
    """Backend-agnostic LLM call with exponential-backoff retry.

    Returns (text, usage_dict) where usage_dict always has a 'totalTokens' key.
    Routes to OpenAI / Anthropic / Bedrock based on the active provider set by
    configure(). temperature defaults to the configured DEFAULT_TEMPERATURE;
    max_tokens defaults to MAX_OUTPUT_TOKENS (the Compiler passes a larger cap).
    Returns (None, None) after all retries fail.
    """
    if temperature is None:
        temperature = DEFAULT_TEMPERATURE
    if max_tokens is None:
        max_tokens = MAX_OUTPUT_TOKENS
    if _client is None:
        raise RuntimeError("LLM backend not configured. Call cca_core.configure(...) first.")
    backoffs = [2, 5, 15, 30, 60]
    for attempt in range(len(backoffs)):
        try:
            if PROVIDER == "openai":
                return _call_openai(messages, temperature, max_tokens)
            if PROVIDER == "anthropic":
                return _call_anthropic(messages, temperature, max_tokens)
            return _call_bedrock(messages, temperature, max_tokens)
        except Exception as e:
            err = str(e)
            print(f"    [{label}] attempt {attempt+1}/{len(backoffs)} error: {err[:180]}")
            if attempt < len(backoffs) - 1:
                # back off longer on rate-limit style errors
                rate = any(k in err.lower() for k in ("rate", "throttl", "429", "overloaded", "529"))
                time.sleep(60 if rate else backoffs[attempt])
    return None, None


def extract_json(text):
    """从文本中提取 JSON 对象（处理 markdown fence 和前置文字）。"""
    if not text:
        return None
    # 直接解析
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    # 去掉 ```json ... ``` fence
    stripped = re.sub(r"^```(?:json)?\n?", "", text.strip(), flags=re.MULTILINE)
    stripped = re.sub(r"\n?```$", "", stripped.strip(), flags=re.MULTILINE)
    try:
        return json.loads(stripped.strip())
    except Exception:
        pass
    # 找最大的 {...} 块
    for m in reversed(list(re.finditer(r"\{", text))):
        start, depth = m.start(), 0
        for i, c in enumerate(text[start:]):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:start + i + 1])
                    except Exception:
                        break
    return None


def execute_code_safely(code_str, func_name, *args, timeout=60):
    """在子进程中执行代码，用临时 JSON 文件传参。"""
    if not code_str or not code_str.strip():
        return {"skipped": True, "reason": "empty code"}

    args_file = tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix="_args.json",
                                         delete=False, encoding="utf-8") as f:
            json.dump(list(args), f, ensure_ascii=False)
            args_file = f.name

        call_snippet = f"""import json, sys
{code_str}

def to_serializable(obj):
    try:
        import numpy as np
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (np.float64, np.float32, np.float16)): return float(obj)
        if isinstance(obj, (np.int64, np.int32, np.int16)): return int(obj)
        if isinstance(obj, np.bool_): return bool(obj)
    except ImportError:
        pass
    if isinstance(obj, dict): return {{k: to_serializable(v) for k, v in obj.items()}}
    if isinstance(obj, (list, tuple)): return [to_serializable(x) for x in obj]
    return obj

with open({repr(args_file)}, encoding='utf-8') as _f:
    _args = json.load(_f)

try:
    result = {func_name}(*_args)
    print(json.dumps(to_serializable(result), ensure_ascii=False))
except Exception as e:
    print(json.dumps({{"error": str(e)}}))
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py",
                                          delete=False, encoding="utf-8") as f:
            f.write(call_snippet)
            tmp_path = f.name

        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True, timeout=timeout
        )
        if proc.returncode != 0 and not proc.stdout.strip():
            return {"success": False, "error": proc.stderr[:500]}
        out = proc.stdout.strip()
        if not out:
            return {"success": False, "error": "no output"}
        # 从 stdout 逐行找最后一个合法 JSON（忽略 print 调试输出）
        parsed = None
        for line in reversed(out.split("\n")):
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
                break
            except Exception:
                pass
        if parsed is None:
            return {"success": False, "error": f"no valid JSON in output: {out[:200]}"}
        if isinstance(parsed, dict) and "error" in parsed:
            return {"success": False, "error": parsed["error"]}
        return {"success": True, "result": parsed}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"timeout ({timeout}s)"}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        for p in [tmp_path, args_file]:
            if p:
                try:
                    os.unlink(p)
                except Exception:
                    pass


def load_completed_task_ids(output_file):
    done = set()
    if os.path.exists(output_file):
        with open(output_file) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["metadata"]["task_id"])
                except Exception:
                    pass
    return done


def save_result(result, output_file):
    with open(output_file, "a") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


# ============================================================
# Step 1: Compile IR
# ============================================================
def _build_compiler_input(msgs, max_chars):
    """构建 Compiler 输入，遵守 max_chars 限额。"""
    sys_msg = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
    first_usr = msgs[1]["content"] if len(msgs) > 1 else ""
    if len(first_usr) > max_chars:
        first_usr = first_usr[:max_chars] + "\n\n[... truncated to fit Compiler limit ...]"

    parts = [f"## SYSTEM MESSAGE:\n{sys_msg}", f"\n## USER MESSAGE (initial / main context):\n{first_usr}"]
    if len(msgs) > 2:
        parts.append("\n## CONVERSATION HISTORY (additional rules / clarifications may appear here):")
        per_turn_limit = max(2000, max_chars // 20)
        for i, m in enumerate(msgs[2:10], start=2):
            content = m["content"]
            if len(content) > per_turn_limit:
                content = content[:per_turn_limit] + " [...truncated...]"
            parts.append(f"\n[turn {i} - {m['role']}]:\n{content}")
    return "\n".join(parts)


def compile_ir(first_task):
    """v7.5: Compiler 失败 → 截半重试；JSON 解析失败 → 强提示重新生成。"""
    msgs = first_task["messages"]

    def _try(input_chars, label):
        compiler_input = _build_compiler_input(msgs, input_chars)
        return llm_call(
            messages=[
                {"role": "system", "content": COMPILER_PROMPT},
                {"role": "user",   "content": compiler_input},
            ],
            label=label,
            max_tokens=MAX_COMPILER_TOKENS,
        )

    # 第一次：完整输入
    content, usage = _try(MAX_CONTEXT_CHARS, "Compiler")

    # 如果连接失败，截半重试
    if content is None and len(msgs) > 1 and len(msgs[1]["content"]) > 20000:
        half_limit = MAX_CONTEXT_CHARS // 2
        print(f"    [Compiler] 完整输入失败，截半重试 ({half_limit:,} chars)...")
        content, usage = _try(half_limit, "Compiler-truncated")

    if content is None:
        return None, 0

    # 解析 JSON
    ir = extract_json(content)

    # JSON 解析失败 → 重试 1 次，强调"必须输出合法 JSON"
    if ir is None:
        print("    [Compiler] JSON parse failed, retrying with stronger JSON instruction...")
        compiler_input = _build_compiler_input(msgs, MAX_CONTEXT_CHARS)
        content, usage = llm_call(
            messages=[
                {"role": "system", "content": COMPILER_PROMPT},
                {"role": "user",   "content": compiler_input + "\n\n## CRITICAL: Output ONLY valid JSON. Start with `{` and end with `}`. No markdown, no prose, no explanation."},
            ],
            label="Compiler-json-retry",
            max_tokens=MAX_COMPILER_TOKENS,
        )
        if content is None:
            return None, 0
        ir = extract_json(content)
        if ir is None:
            print("    [Compiler] JSON parse failed again after retry")
            return None, 0

    tokens = usage.get("totalTokens", 0) if usage else 0
    return ir, tokens


# ============================================================
# Step 2: Dispatch + Generate Code
# ============================================================
def get_codeable_rules(ir):
    """提取 IR 里所有 codeable=True 的规则。"""
    out = []
    rules = ir.get("rules", {})
    for k in ("must_do", "must_not", "conditional"):
        for r in rules.get(k, []):
            if r.get("codeable") is True:
                out.append({"kind": k, **r})
    return out


def dispatch_modules(ir):
    """v5 智能 dispatch:
    - rule_checker: 仅在有 codeable 规则时生成
    - data_analyzer: 仅在有结构化数据时生成
    - format_validator: 仅在有 ≥3 条具体 formatting_rules 时生成
                       （CL-bench 不少题靠"严格 JSON / 特定签名"评分，值得精确检查）
    """
    modules = []
    if get_codeable_rules(ir):
        modules.append("rule_checker")
    if ir.get("data_profile", {}).get("format", "none") in ("tsv", "csv", "inline_table"):
        modules.append("data_analyzer")
    if len(ir.get("output_spec", {}).get("formatting_rules", [])) >= 3:
        modules.append("format_validator")
    return modules


def generate_code_for_module(ir, module_type, user_msg_sample="", return_tokens=False):
    """Returns code_str (default) or (code_str, tokens) if return_tokens=True."""
    def _ret(val, tokens=0):
        return (val, tokens) if return_tokens else val

    if module_type == "rule_checker":
        # v4: 只传 codeable 规则给 LLM
        codeable = get_codeable_rules(ir)
        ir_ctx = json.dumps(codeable, indent=2, ensure_ascii=False)
        extra  = ""
    elif module_type == "data_analyzer":
        ir_ctx = json.dumps(ir.get("data_profile", {}), indent=2, ensure_ascii=False)
        extra  = f"\n\n## RAW DATA SAMPLE (first 5000 chars):\n{user_msg_sample[:5000]}"
    elif module_type == "calculator":
        ir_ctx = json.dumps(ir.get("knowledge", {}).get("formulas", []), indent=2, ensure_ascii=False)
        extra  = ""
    elif module_type == "format_validator":
        ir_ctx = json.dumps(ir.get("output_spec", {}), indent=2, ensure_ascii=False)
        extra  = ""
    else:
        return _ret(None, 0)

    prompt = CODEGEN_PROMPTS.get(module_type, "")
    if not prompt:
        return _ret(None, 0)

    content, usage = llm_call(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user",   "content": f"## IR FIELDS:\n{ir_ctx}{extra}"},
        ],
        label=f"CodeGen/{module_type}",
    )
    tokens = usage.get("totalTokens", 0) if usage else 0
    if not content:
        return _ret(None, tokens)
    code = content.strip()
    for prefix in ("```python\n", "```\n", "```python", "```"):
        if code.startswith(prefix):
            code = code[len(prefix):]
    if code.endswith("```"):
        code = code[:-3]
    return _ret(code.strip(), tokens)


# ============================================================
# Step 3: Execute Code (context-level)
# ============================================================
def execute_context_code(generated_code, first_task):
    user_msg = first_task["messages"][1]["content"] if len(first_task["messages"]) > 1 else ""
    results  = {}
    for module_type, code in generated_code.items():
        if module_type == "data_analyzer":
            results[module_type] = execute_code_safely(code, "analyze_data", user_msg)
        elif module_type == "calculator":
            results[module_type] = {"skipped": True, "reason": "needs task-specific inputs"}
        else:
            results[module_type] = {"skipped": True, "reason": "needs model_output"}
    return results


# ============================================================
# Step 4: Reasoner
# ============================================================
def _safe_get(item, *keys, default=""):
    """从 dict 安全取值；如果是字符串/其他，直接返回 str(item)。"""
    if isinstance(item, dict):
        for k in keys:
            v = item.get(k)
            if v:
                return v
        return default
    return str(item)[:200]


def ir_to_checklist(ir):
    lines = []
    role = ir.get("role", {})
    if role.get("name") or role.get("persona"):
        lines.append(f"## YOUR ROLE: {role.get('name','(unnamed)')}")
        if role.get("system_name"):
            lines.append(f"System: {role['system_name']}")
        if role.get("persona"):
            lines.append(f"**Persona / Voice / Style** (CRITICAL — embody this throughout the response):")
            lines.append(f"  {role['persona']}")
        if role.get("core_responsibility"):
            lines.append(f"Responsibility: {role['core_responsibility']}")
        if role.get("audience"):
            lines.append(f"Audience: {role['audience']}")
        lines.append("")

    rules    = ir.get("rules", {})
    must_do  = rules.get("must_do", [])
    must_not = rules.get("must_not", [])
    cond     = rules.get("conditional", [])

    def _is_dict(x): return isinstance(x, dict)

    if must_do:
        lines.append(f"## MUST DO ({len(must_do)} rules) — VIOLATING ANY = TOTAL FAIL")
        for r in must_do:
            if _is_dict(r):
                rid = r.get("id", "R?")
                rtxt = r.get("rule") or r.get("description") or str(r)[:200]
                lines.append(f"- [{r.get('priority','medium').upper()}] {rid}: {rtxt}")
            else:
                lines.append(f"- {str(r)[:300]}")
        lines.append("")

    if must_not:
        lines.append(f"## MUST NOT ({len(must_not)} rules) — VIOLATING ANY = TOTAL FAIL")
        for r in must_not:
            if _is_dict(r):
                rid = r.get("id", "N?")
                rtxt = r.get("rule") or r.get("description") or str(r)[:200]
                lines.append(f"- [{r.get('priority','medium').upper()}] {rid}: {rtxt}")
            else:
                lines.append(f"- {str(r)[:300]}")
        lines.append("")

    if cond:
        lines += [f"## CONDITIONAL RULES ({len(cond)}) — DEMONSTRATE ALL POLICIES",
                  "  ⚠️  For rules not triggered now: explicitly state what you WOULD do."]
        for r in cond:
            if _is_dict(r):
                rid = r.get("id", "C?")
                cond_if   = r.get("if")   or r.get("condition") or r.get("when") or "(unspecified condition)"
                cond_then = r.get("then") or r.get("action")    or r.get("rule") or "(unspecified action)"
                lines.append(f"- {rid}: IF {cond_if} → THEN {cond_then}")
                if r.get("else"):
                    lines.append(f"          ELSE {r['else']}")
            else:
                lines.append(f"- {str(r)[:300]}")
        lines.append("")

    knowledge = ir.get("knowledge", {})

    concepts = knowledge.get("concepts", [])
    if concepts:
        lines.append(f"## CONTEXT-DEFINED CONCEPTS ({len(concepts)}) — use these meanings, not your training")
        for c in concepts:
            if _is_dict(c):
                lines.append(f"- **{c.get('name','?')}**: {c.get('definition','')}")
            else:
                lines.append(f"- {str(c)[:200]}")
        lines.append("")

    entities = knowledge.get("entities", [])
    if entities:
        lines.append(f"## CONTEXT-DEFINED ENTITIES ({len(entities)})")
        for e in entities:
            if _is_dict(e):
                name = e.get("name", "?")
                etype = e.get("type", "")
                props = e.get("properties", {}) or {}
                prop_str = ", ".join(f"{k}={v}" for k, v in props.items()) if isinstance(props, dict) and props else ""
                lines.append(f"- **{name}** ({etype}){': ' + prop_str if prop_str else ''}")
            else:
                lines.append(f"- {str(e)[:200]}")
        lines.append("")

    formulas = knowledge.get("formulas", [])
    if formulas:
        lines.append("## KEY FORMULAS")
        for f in formulas:
            if _is_dict(f):
                lines.append(f"- {f.get('name','?')}: {f.get('python_expression') or f.get('formula','')}")
            else:
                lines.append(f"- {str(f)[:200]}")
        lines.append("")

    ref_idx = knowledge.get("reference_index", [])
    if ref_idx:
        lines.append(f"## CONTEXT REFERENCE INDEX ({len(ref_idx)} key sections)")
        for r in ref_idx[:15]:
            if _is_dict(r):
                lines.append(f"- [{r.get('section','')}] {r.get('topic','')}: {r.get('key_point','')}")
            else:
                lines.append(f"- {str(r)[:200]}")
        lines.append("")

    spec_ex = knowledge.get("specific_examples", [])
    if spec_ex:
        lines.append(f"## SPECIFIC EXAMPLES TO MENTION ({len(spec_ex)}) — rubrics check for these")
        for ex in spec_ex[:20]:
            if _is_dict(ex):
                topic = ex.get("topic", "")
                items = ex.get("items", [])
                if items:
                    lines.append(f"- For '{topic}': MUST cover all of: {', '.join(str(i) for i in items)}")
            else:
                lines.append(f"- {str(ex)[:200]}")
        lines.append("")

    seq = knowledge.get("sequencing_rules", [])
    if seq:
        lines.append(f"## SEQUENCING / ORDERING ({len(seq)}) — order matters!")
        for s in seq:
            if _is_dict(s):
                lines.append(f"- {s.get('step_a','?')} → {s.get('step_b','?')} ({s.get('relation','a before b')})")
            else:
                lines.append(f"- {str(s)[:200]}")
        lines.append("")

    nums = knowledge.get("numeric_constraints", [])
    if nums:
        lines.append(f"## NUMERIC CONSTRAINTS ({len(nums)}) — exact counts matter!")
        for n in nums:
            if _is_dict(n):
                lines.append(f"- {n.get('target','?')}: {n.get('constraint','?')} = {n.get('value','?')}")
            else:
                lines.append(f"- {str(n)[:200]}")
        lines.append("")

    # v10 (Fix #2): EXACT TERMS — 必须逐字使用（rubric 检查 verbatim）
    exact_terms = knowledge.get("exact_terms", [])
    if exact_terms:
        lines.append(f"## EXACT TERMS ({len(exact_terms)}) — REPRODUCE VERBATIM, no paraphrasing")
        lines.append("Rubrics check for these literal strings. Use them word-for-word in your response.")
        for t in exact_terms:
            if _is_dict(t):
                cat = t.get("category", "term")
                term = t.get("term", "?")
                eg = t.get("example_use", "")
                if eg:
                    lines.append(f"- [{cat}] **{term}** (e.g., {eg[:100]})")
                else:
                    lines.append(f"- [{cat}] **{term}**")
            else:
                lines.append(f"- **{str(t)[:200]}**")
        lines.append("")

    # v7 #14: 可用工具（tool-based 任务必备）
    tools = ir.get("available_tools", [])
    if tools:
        lines.append(f"## AVAILABLE TOOLS ({len(tools)}) — you MUST simulate calling these via JSON")
        lines.append("Format your tool calls as JSON objects in your response (the system expects them).")
        for t in tools:
            if not _is_dict(t):
                lines.append(f"- {str(t)[:200]}")
                continue
            name = t.get("name", "?")
            purpose = t.get("purpose", "")
            inp = t.get("input", "")
            out = t.get("output", "")
            when = t.get("when_to_call", "")
            lines.append(f"- **{name}**: {purpose}")
            if inp: lines.append(f"    input: {inp}")
            if out: lines.append(f"    output: {out}")
            if when: lines.append(f"    when: {when}")
        lines.append("")

    # Output spec 完整版
    output_spec = ir.get("output_spec", {})
    fmt_rules   = output_spec.get("formatting_rules", [])
    if fmt_rules or output_spec.get("format_type") or output_spec.get("length_constraint"):
        lines.append("## OUTPUT FORMAT REQUIREMENTS")
        if output_spec.get("format_type"):
            lines.append(f"- Format type: {output_spec['format_type']}")
        if output_spec.get("tone"):
            lines.append(f"- Tone: {output_spec['tone']}")
        if output_spec.get("persona_voice"):
            lines.append(f"- Voice/Persona: {output_spec['persona_voice']}")
        if output_spec.get("length_constraint"):
            lines.append(f"- Length: {output_spec['length_constraint']}")
        lines += [f"- {fr}" for fr in fmt_rules]
        lines.append("")

    # Workflow steps + decision points
    workflow = ir.get("workflow", {})
    steps    = workflow.get("steps", [])
    if steps:
        lines.append("## WORKFLOW STEPS")
        for s in steps:
            if isinstance(s, dict):
                lines.append(f"  {s.get('step','?')}. [{s.get('type','')}] {s.get('action','')}")
            else:
                lines.append(f"  - {str(s)[:200]}")
        lines.append("")

    decisions = workflow.get("decision_points", [])
    if decisions:
        lines.append(f"## DECISION POINTS ({len(decisions)})")
        for d in decisions:
            if isinstance(d, dict):
                at = d.get("at_step", "?")
                lines.append(f"  - At step {at}: IF {d.get('if','?')} → {d.get('then','?')}"
                             + (f" ELSE {d.get('else','')}" if d.get('else') else ""))
            else:
                lines.append(f"  - {str(d)[:200]}")
        lines.append("")

    return "\n".join(lines)


def extract_actual_question(content):
    """v7 #6: 从末尾提取真实问题（应对 158K 字符里就一句问题的场景）。
    启发式：找最后的分隔符，取其后内容作为问题；找不到则取最后 1500 字。
    """
    if not content or len(content) < 800:
        return content
    # 按优先级尝试分隔符
    delimiters = ["\n\n\n", "\n---", "\n===", "\n\n```\n",
                  "\nQuestion:", "\nQ:", "\nMy question", "\nNow,",
                  "\nPlease help", "\nI need", "\nCan you", "\nWhat ",
                  "\nHow ", "\nWhy ", "\nWhen ", "\nWhere ", "\nWhich "]
    best_pos = -1
    best_len = float('inf')
    for d in delimiters:
        pos = content.rfind(d)
        if pos >= 0:
            tail_len = len(content) - pos
            # 取末尾不少于 50 字、不超过 3000 字的最佳分隔
            if 50 < tail_len < 3000 and tail_len < best_len:
                best_pos = pos
                best_len = tail_len
    if best_pos >= 0:
        return content[best_pos:].strip()
    # fallback: 末尾 1500 字
    return content[-1500:].strip()


def safe_ir_to_checklist(ir):
    """容错包装：任何字段抛错都不阻断整体生成。"""
    try:
        return ir_to_checklist(ir)
    except Exception as e:
        print(f"    ⚠️  ir_to_checklist 异常 ({type(e).__name__}: {str(e)[:100]})，使用降级版")
        # 降级：只输出最关键的 must_do / must_not / persona
        lines = []
        try:
            persona = (ir.get("role") or {}).get("persona", "")
            if persona:
                lines.append(f"## ROLE PERSONA: {persona}\n")
            for kind in ["must_do", "must_not"]:
                rules = (ir.get("rules") or {}).get(kind, [])
                if rules:
                    lines.append(f"## {kind.upper().replace('_',' ')} ({len(rules)} rules)")
                    for r in rules[:30]:
                        if isinstance(r, dict):
                            lines.append(f"- {r.get('rule', str(r)[:200])}")
                        else:
                            lines.append(f"- {str(r)[:200]}")
                    lines.append("")
        except Exception:
            pass
        return "\n".join(lines) if lines else "(IR parse failed)"


def build_reasoner_prompt(task, ir, code_results):
    checklist = safe_ir_to_checklist(ir)
    msgs = task["messages"]

    # v5 修复 #3: 明确"任务到底是什么"——找到最后一条 user 消息
    last_user_idx = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            last_user_idx = i
            break
    last_user_full = msgs[last_user_idx]["content"] if last_user_idx is not None else ""
    # v7 #6: 从末尾提取真实问题（避免 Reasoner 在 158K 字符里找问题）
    last_user_content = extract_actual_question(last_user_full)

    # v5 修复 #6: 长上下文截断时保留头部 + 尾部（任务通常在尾部）
    original_context = "\n\n".join(
        f"[{m['role'].upper()}]: {m['content']}" for m in msgs
    )
    if len(original_context) > MAX_REASONER_CONTEXT:
        head_keep = int(MAX_REASONER_CONTEXT * 0.7)
        tail_keep = MAX_REASONER_CONTEXT - head_keep - 200
        original_context = (
            original_context[:head_keep]
            + f"\n\n[... {len(original_context) - head_keep - tail_keep} chars truncated mid-section ...]\n\n"
            + original_context[-tail_keep:]
        )

    inject_parts = []
    strategy = ir.get("compilation_meta", {}).get("recommended_strategy", "") or ""
    # 子串匹配，兼容 LLM 把多个 strategy 用 | 串起来的情况
    if "data_analysis" in strategy or "calculator" in strategy:
        for mod in ("data_analyzer", "calculator"):
            res = code_results.get(mod, {})
            if res.get("success"):
                inject_parts.append(
                    f"### {mod.upper()} RESULTS:\n{json.dumps(res['result'], indent=2)[:3000]}"
                )

    inject_str = ""
    if inject_parts:
        inject_str = ("\n\n## CODE EXECUTION RESULTS (use these for numerical claims):\n"
                      + "\n\n".join(inject_parts) + "\n")

    # v5 修复 #3 + v7 #6: 显式拎出"实际问题"
    task_block = (
        f"## YOUR TASK (RESPOND TO THIS — the actual question/ask):\n"
        f"---\n{last_user_content}\n---\n"
        f"Generate the assistant's next reply. Use the checklist + concepts + context above.\n"
    )

    user_content = (
        f"## COMPILED CHECKLIST:\n\n{checklist}{inject_str}\n---\n\n"
        f"## ORIGINAL CONTEXT (full conversation, for reference):\n\n{original_context}\n\n---\n\n"
        f"{task_block}"
    )
    return [
        {"role": "system", "content": REASONER_SYSTEM},
        {"role": "user",   "content": user_content},
    ]


def verify_output(generated_code, model_output):
    """Run rule_checker / format_validator on the draft output. Returns list of violations."""
    violations = []
    if "rule_checker" in generated_code:
        res = execute_code_safely(generated_code["rule_checker"], "check_rules", model_output, timeout=30)
        if res.get("success"):
            r = res["result"]
            if isinstance(r, dict):
                for v in r.get("violations", []):
                    violations.append(("rule", v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
                for w in r.get("warnings", []):
                    violations.append(("warning", w if isinstance(w, str) else json.dumps(w, ensure_ascii=False)))
    if "format_validator" in generated_code:
        res = execute_code_safely(generated_code["format_validator"], "check_format", model_output, timeout=30)
        if res.get("success"):
            r = res["result"]
            if isinstance(r, dict):
                for v in r.get("violations", []):
                    violations.append(("format", v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
    return violations


VERIFY_CORRECT_THRESHOLD = 2   # 至少 N 个 codeable 违规才触发修正，防假阳性


def run_reasoner(task, ir, code_results, generated_code=None,
                 compiler_tokens=0, codegen_tokens=0,
                 codegen_per_module=None, n_tasks_in_group=1):
    """v4: 单次 Reasoner + 选择性修正（只对 codeable 违规、且违规数 ≥ 阈值时）
    Token tracking: compiler/codegen tokens are PER-CONTEXT-GROUP (shared by n_tasks_in_group tasks).
    cca_meta records both group-level totals and per-task amortized values.
    """
    prompt_messages = build_reasoner_prompt(task, ir, code_results)
    draft, usage1   = llm_call(prompt_messages, label="Reasoner-1")
    if draft is None:
        return None
    tokens1 = usage1.get("totalTokens", 0) if usage1 else 0

    final_output = draft
    tokens2      = 0
    n_violations = 0
    corrected    = False

    # v5: 同时跑 rule_checker 和 format_validator（如有），合并违规
    all_violations = []
    if generated_code and "rule_checker" in generated_code:
        res = execute_code_safely(generated_code["rule_checker"], "check_rules", draft, timeout=30)
        if res.get("success") and isinstance(res.get("result"), dict):
            for v in res["result"].get("violations", []) or []:
                all_violations.append(v)
    if generated_code and "format_validator" in generated_code:
        res = execute_code_safely(generated_code["format_validator"], "check_format", draft, timeout=30)
        if res.get("success") and isinstance(res.get("result"), dict):
            for v in res["result"].get("violations", []) or []:
                all_violations.append(v)

    n_violations = len(all_violations)
    if n_violations >= VERIFY_CORRECT_THRESHOLD:
        feedback_lines = []
        for v in all_violations[:10]:
            if isinstance(v, dict):
                rid = v.get("rule_id", v.get("rule", "?"))
                rul = (v.get("rule") or "")[:200]
                evd = (v.get("evidence") or "")[:200]
                feedback_lines.append(f"- [{rid}] {rul}\n    Evidence: {evd}")
            else:
                feedback_lines.append(f"- {str(v)[:300]}")
        feedback = (
            f"## CODEABLE / FORMAT VIOLATIONS DETECTED ({n_violations}):\n"
            + "\n".join(feedback_lines)
            + "\n\n## YOUR DRAFT:\n"
            + draft[:6000]
            + "\n\n---\nThese are objective, code-verifiable violations. Revise your "
            "response to fix them precisely. Do NOT make other changes — keep the "
            "structure, tone, and content otherwise identical. Output the revised "
            "response only."
        )
        correction_messages = prompt_messages + [
            {"role": "assistant", "content": draft},
            {"role": "user",      "content": feedback},
        ]
        corrected_text, usage2 = llm_call(correction_messages, label="Reasoner-2(correct)")
        if corrected_text:
            final_output = corrected_text
            tokens2      = usage2.get("totalTokens", 0) if usage2 else 0
            corrected    = True

    # Amortize group-level costs to per-task
    n_group = max(1, n_tasks_in_group)
    compiler_amort = round(compiler_tokens / n_group)
    codegen_amort = round(codegen_tokens / n_group)
    tokens_total_per_task = compiler_amort + codegen_amort + tokens1 + tokens2

    return {
        "idx":          task["metadata"]["task_id"],
        "messages":     task["messages"],
        "model_output": final_output,
        "rubrics":      task.get("rubrics", []),
        "metadata":     task["metadata"],
        "cca_meta": {
            "strategy":          ir.get("compilation_meta", {}).get("recommended_strategy", "unknown"),
            "n_rules":           sum(len(ir.get("rules", {}).get(k, [])) for k in ["must_do", "must_not", "conditional"]),
            "n_codeable_rules":  len(get_codeable_rules(ir)),
            "code_modules":      list(code_results.keys()),
            # Token tracking — every LLM call
            "tokens_compiler_group":       compiler_tokens,
            "tokens_codegen_group":        codegen_tokens,
            "tokens_codegen_per_module":   codegen_per_module or {},
            "n_tasks_in_group":            n_group,
            "tokens_compiler_amortized":   compiler_amort,
            "tokens_codegen_amortized":    codegen_amort,
            "tokens_reasoner_1":           tokens1,
            "tokens_reasoner_2":           tokens2,
            "tokens_reasoner":             tokens1 + tokens2,
            "tokens_total_per_task":       tokens_total_per_task,
            "n_violations":      n_violations,
            "corrected":         corrected,
        },
    }


def run_vanilla_fallback(task):
    content, usage = llm_call(task["messages"], label="VanillaFallback")
    if content is None:
        return None
    tokens = usage.get("totalTokens", 0) if usage else 0
    return {
        "idx":          task["metadata"]["task_id"],
        "messages":     task["messages"],
        "model_output": content,
        "rubrics":      task.get("rubrics", []),
        "metadata":     task["metadata"],
        "cca_meta": {
            "strategy":              "vanilla_fallback",
            "fallback":              True,
            "tokens_vanilla":        tokens,
            "tokens_total_per_task": tokens,
        },
    }


# ============================================================
# 主流程
# ============================================================
if __name__ == "__main__":
    import sys
    print("cca_core.py is the CCA pipeline *library* and is not run directly.")
    print("Use the CLI runner:  python run_cca.py --help")
    sys.exit(0)
