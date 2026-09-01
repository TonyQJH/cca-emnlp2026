#!/usr/bin/env python3
"""
CCA inference runner — CL-bench.

Runs the four-stage Context Compilation Architecture (Compiler -> CodeGen ->
Reasoner-1 -> Reasoner-2 correction) over a CL-bench JSONL file, on any of three
backends (OpenAI / Anthropic / AWS Bedrock). Everything is set from the command
line; no file editing required. Supports resume (re-run the same command to
continue an interrupted run).

Examples
--------
# OpenAI (GPT-5.x)
python run_cca.py --provider openai --model gpt-5.1 --api-key sk-... \
    --input ../data/CL-bench.jsonl --output ../outputs/cca_gpt51.jsonl

# Anthropic (Claude)
python run_cca.py --provider anthropic --model claude-opus-4-6 --api-key sk-ant-... \
    --input ../data/CL-bench.jsonl --output ../outputs/cca_claude.jsonl

The output JSONL is directly gradeable by eval.py (each line carries
model_output / rubrics / metadata).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# import the pipeline library that lives next to this file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cca_core as cca
try:
    import config  # optional: holds keys + paper-matching defaults
except Exception:
    config = None


def _cfg(name, default):
    return getattr(config, name, default) if config else default


def _key_for(provider, cli_key):
    """Resolve API key: --api-key  >  config.py  >  environment variable."""
    if cli_key:
        return cli_key
    if provider == "openai":
        return _cfg("OPENAI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
    if provider == "anthropic":
        return _cfg("ANTHROPIC_API_KEY", "") or os.environ.get("ANTHROPIC_API_KEY", "")
    return ""  # bedrock uses AWS_* env vars handled inside cca_core


# ---- per-provider sensible default context limits (chars) ----
# OpenAI/Anthropic frontier models comfortably hold long contexts; Bedrock
# small-activation models need tighter caps. These are only defaults; override
# with --max-context-chars / --max-reasoner-context.
DEFAULT_LIMITS = {
    "openai":    (120000, 240000),
    "anthropic": (150000, 350000),
    "bedrock":   (100000, 200000),
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Run CCA inference over a CL-bench JSONL file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--provider", required=True, choices=["openai", "anthropic", "bedrock"],
                   help="LLM backend.")
    p.add_argument("--model", required=True,
                   help="API model id, e.g. gpt-5.1 | gpt-5.2 | claude-opus-4-6 | deepseek.v3.2")
    p.add_argument("--api-key", default="",
                   help="API key. If omitted, falls back to config.py then the "
                        "OPENAI_API_KEY / ANTHROPIC_API_KEY env var "
                        "(Bedrock uses AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY).")
    p.add_argument("--base-url", default=None,
                   help="Optional OpenAI-compatible base URL (e.g. a proxy or Azure endpoint).")
    p.add_argument("--region", default="us-east-1", help="AWS region (bedrock only).")
    p.add_argument("--input", required=True, help="Input CL-bench JSONL path.")
    p.add_argument("--output", required=True, help="Output JSONL path (created/appended).")
    p.add_argument("--workers", type=int, default=8,
                   help="Parallel context groups processed at once.")
    p.add_argument("--temperature", type=float, default=_cfg("TEMPERATURE", 0.0),
                   help="Sampling temperature (0.0 = reproducible; matches the paper's main results).")
    p.add_argument("--max-output-tokens", type=int, default=_cfg("MAX_OUTPUT_TOKENS", 8192),
                   help="Answer / reasoner output cap (paper default 8192).")
    p.add_argument("--max-compiler-tokens", type=int, default=_cfg("MAX_COMPILER_TOKENS", 16384),
                   help="Compiler IR output cap. Larger than --max-output-tokens so verbose "
                        "models (e.g. Claude) don't truncate the IR. Internal only.")
    p.add_argument("--max-context-chars", type=int, default=0,
                   help="Compiler input cap in chars (0 = provider default).")
    p.add_argument("--max-reasoner-context", type=int, default=0,
                   help="Reasoner original-context cap in chars (0 = provider default).")
    return p.parse_args()


def load_tasks(path):
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def load_done_ids(output_path):
    done = set()
    if os.path.exists(output_path):
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["idx"])
                except Exception:
                    pass
    return done


def process_context(ctx_id, ctx_tasks, done_ids, temperature):
    """Compile + codegen once per context, then reason per pending task."""
    pending = [t for t in ctx_tasks if t["metadata"]["task_id"] not in done_ids]
    if not pending:
        return ctx_id, []

    first_task = ctx_tasks[0]
    sub_cat = first_task["metadata"].get("sub_category", "?")
    results = []
    try:
        # Stage 1: Compile IR (per-context)
        ir, compiler_tokens = cca.compile_ir(first_task)
        if ir is None:
            # graceful fallback to direct prompting so the task still gets an answer
            for t in pending:
                r = cca.run_vanilla_fallback(t)
                if r:
                    r["cca_meta"]["sub_category"] = sub_cat
                    results.append(r)
            return ctx_id, results

        # Stage 2: CodeGen (per-context)
        modules = cca.dispatch_modules(ir)
        user_msg_sample = first_task["messages"][1]["content"] if len(first_task["messages"]) > 1 else ""
        if isinstance(user_msg_sample, list):
            user_msg_sample = "\n".join(x.get("text", "") for x in user_msg_sample if isinstance(x, dict))

        generated_code, codegen_per_module, total_codegen = {}, {}, 0

        def _gen(mt):
            code, tok = cca.generate_code_for_module(ir, mt, user_msg_sample, return_tokens=True)
            return mt, code, tok

        if modules:
            with ThreadPoolExecutor(max_workers=min(3, len(modules))) as cg:
                for fut in as_completed([cg.submit(_gen, mt) for mt in modules]):
                    mt, code, tok = fut.result()
                    codegen_per_module[mt] = tok
                    total_codegen += tok
                    if code:
                        generated_code[mt] = code

        code_results = cca.execute_context_code(generated_code, first_task)

        # Stages 3-4: Reasoner-1 + Reasoner-2 correction (per-task)
        def _run_task(task):
            try:
                r = cca.run_reasoner(
                    task, ir, code_results, generated_code=generated_code,
                    compiler_tokens=compiler_tokens, codegen_tokens=total_codegen,
                    codegen_per_module=codegen_per_module, n_tasks_in_group=len(ctx_tasks),
                )
                if r:
                    r["cca_meta"]["sub_category"] = sub_cat
                return r
            except Exception as e:
                return {"err": str(e), "idx": task["metadata"]["task_id"]}

        with ThreadPoolExecutor(max_workers=min(5, len(pending))) as rp:
            for fut in as_completed([rp.submit(_run_task, t) for t in pending]):
                r = fut.result()
                if r is not None:
                    results.append(r)
        return ctx_id, results
    except Exception as e:
        return ctx_id, [{"err": str(e), "ctx": ctx_id}]


def main():
    args = parse_args()

    api_key = _key_for(args.provider, args.api_key)
    if args.provider in ("openai", "anthropic") and not api_key:
        env = "OPENAI_API_KEY" if args.provider == "openai" else "ANTHROPIC_API_KEY"
        sys.exit(f"No API key for --provider {args.provider}. "
                 f"Set it in config.py, export {env}, or pass --api-key.")

    dc, dr = DEFAULT_LIMITS[args.provider]
    max_ctx = args.max_context_chars or dc
    max_rea = args.max_reasoner_context or dr

    cca.configure(
        provider=args.provider, model_id=args.model, api_key=api_key,
        base_url=args.base_url, region=args.region,
        max_output_tokens=args.max_output_tokens,
        max_compiler_tokens=args.max_compiler_tokens,
        max_context_chars=max_ctx, max_reasoner_context=max_rea,
        temperature=args.temperature,
    )

    tasks = load_tasks(args.input)
    ctx_groups = defaultdict(list)
    for t in tasks:
        ctx_groups[t["metadata"]["context_id"]].append(t)

    done_ids = load_done_ids(args.output)
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    contexts = [(cid, ctxs) for cid, ctxs in ctx_groups.items()
                if any(t["metadata"]["task_id"] not in done_ids for t in ctxs)]
    contexts.sort(key=lambda x: x[0])

    print("=" * 64, flush=True)
    print(f"CCA inference | provider={args.provider} model={args.model}", flush=True)
    print(f"input={args.input}", flush=True)
    print(f"output={args.output}", flush=True)
    print(f"tasks={len(tasks)} contexts={len(ctx_groups)} | already done={len(done_ids)}", flush=True)
    print(f"contexts to run this session={len(contexts)} | workers={args.workers} temp={args.temperature}", flush=True)
    print("=" * 64, flush=True)
    if not contexts:
        print("Nothing to do — all tasks already in output. Done.", flush=True)
        return

    t0 = time.time()
    n_saved, n_ctx = 0, 0
    total = len(contexts)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_context, cid, ctxs, done_ids, args.temperature): cid
                for cid, ctxs in contexts}
        for fut in as_completed(futs):
            cid, results = fut.result()
            n_ctx += 1
            with open(args.output, "a", encoding="utf-8") as f:
                for r in results:
                    if "err" in r:
                        print(f"  WARN ctx {str(cid)[:8]}: {str(r['err'])[:120]}", flush=True)
                    else:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n_saved += 1
            if n_ctx % 10 == 0 or n_ctx == total:
                el = time.time() - t0
                rate = n_ctx / el if el else 0
                eta = (total - n_ctx) / rate if rate else 0
                print(f"  [{n_ctx}/{total}] saved={n_saved} | elapsed={el:.0f}s | eta={eta:.0f}s", flush=True)

    print("=" * 64, flush=True)
    print(f"Finished: {n_saved} responses written to {args.output} | wall={time.time()-t0:.0f}s", flush=True)
    print(f"Next: grade with\n  python eval.py --input {args.output} "
          f"--judge-model gpt-5.1 --api-key $OPENAI_API_KEY --workers 8", flush=True)


if __name__ == "__main__":
    main()
