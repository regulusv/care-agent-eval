#!/usr/bin/env python3
"""Score pairwise judge prompts with an open-weight LLM on a Colab GPU.

Reads prompts.jsonl (from scripts/export_judge_prompts.py) and appends one line per prompt to the
output file: {"id", "p_a", "logprob_a", "logprob_b", "top_token"}. p_a is the judge's probability
that agent A is better, renormalized over the two answer letters. The script resumes: ids already
in the output file are skipped, so a Colab disconnect loses at most one chunk.

Examples (Colab):
  python run_judge.py --model Qwen/Qwen3.8-27B-FP8 --prompts prompts.jsonl --out scores_qwen38_27b.jsonl
  python run_judge.py --model Qwen/Qwen3.5-9B      --prompts prompts.jsonl --out scores_qwen35_9b.jsonl
  python run_judge.py --model ... --backend hf      # slow fallback if vLLM cannot load the model
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

LETTERS = ("A", "B")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def done_ids(path):
    if not os.path.exists(path):
        return set()
    return {r["id"] for r in load_jsonl(path)}


def to_prompt(tok, messages, merge_system):
    msgs = messages
    if merge_system:
        sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [dict(m) for m in messages if m["role"] != "system"]
        rest[0]["content"] = sys_txt + "\n\n" + rest[0]["content"]
        msgs = rest
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        return tok.apply_chat_template(msgs, **kwargs)


def build_prompts(tok, rows, merge_system):
    try:
        return [to_prompt(tok, r["messages"], merge_system) for r in rows], merge_system
    except Exception as e:  # some templates reject the system role
        if merge_system:
            raise
        print(f"chat template rejected system role ({e}); merging system into user turn")
        return [to_prompt(tok, r["messages"], True) for r in rows], True


def letter_logprobs(candidates):
    """candidates: iterable of (decoded_token, logprob). Best logprob per answer letter."""
    best = {k: -math.inf for k in LETTERS}
    for text, lp in candidates:
        t = (text or "").strip()
        if t in best and lp > best[t]:
            best[t] = lp
    return best


def finish(row_id, best, top_token):
    la, lb = best["A"], best["B"]
    if la == -math.inf and lb == -math.inf:
        p = None
    else:
        m = max(la, lb)
        ea, eb = math.exp(la - m), math.exp(lb - m)
        p = ea / (ea + eb)
    return {"id": row_id, "p_a": p,
            "logprob_a": None if la == -math.inf else la,
            "logprob_b": None if lb == -math.inf else lb,
            "top_token": top_token}


def run_vllm(args, rows, out_f):
    from vllm import LLM, SamplingParams

    llm_kwargs = dict(model=args.model, max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_mem, trust_remote_code=True,
                      enable_prefix_caching=True, seed=0, dtype=args.dtype)
    try:
        llm = LLM(limit_mm_per_prompt={"image": 0, "video": 0}, **llm_kwargs)
    except Exception as e:
        print(f"retrying without limit_mm_per_prompt ({type(e).__name__}: {e})")
        llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=args.top_logprobs)
    merge = args.merge_system
    for start in range(0, len(rows), args.chunk):
        chunk = rows[start:start + args.chunk]
        prompts, merge = build_prompts(tok, chunk, merge)
        t0 = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for r, o in zip(chunk, outs):
            comp = o.outputs[0]
            lps = comp.logprobs[0] if comp.logprobs else {}
            cands = [(v.decoded_token, v.logprob) for v in lps.values()]
            out_f.write(json.dumps(finish(r["id"], letter_logprobs(cands), comp.text)) + "\n")
        out_f.flush()
        print(f"{start + len(chunk)}/{len(rows)} done, chunk {time.time() - t0:.1f}s", flush=True)


def run_hf(args, rows, out_f):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dtype = {"auto": "auto", "half": torch.float16, "float16": torch.float16,
             "bfloat16": torch.bfloat16}.get(args.dtype, "auto")
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto",
                                                     trust_remote_code=True)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype, device_map="auto",
                                                            trust_remote_code=True)
    model.eval()
    ids = {k: {tok.encode(v, add_special_tokens=False)[0] for v in (k, " " + k)} for k in LETTERS}
    merge = args.merge_system
    for i, r in enumerate(rows):
        prompts, merge = build_prompts(tok, [r], merge)
        enc = tok(prompts[0], return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1)
        best = {k: max(logp[j].item() for j in ids[k]) for k in LETTERS}
        top = tok.decode([int(logits.argmax())])
        out_f.write(json.dumps(finish(r["id"], best, top)) + "\n")
        if (i + 1) % 50 == 0:
            out_f.flush()
            print(f"{i + 1}/{len(rows)} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto",
                    help="auto tries vLLM first and falls back to transformers")
    ap.add_argument("--dtype", default="auto", help="use 'half' on T4 (no bfloat16 support)")
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--top_logprobs", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--merge_system", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N prompts (smoke test)")
    args = ap.parse_args()

    rows = load_jsonl(args.prompts)
    if args.limit:
        rows = rows[:args.limit]
    skip = done_ids(args.out)
    rows = [r for r in rows if r["id"] not in skip]
    print(f"{len(rows)} prompts to score ({len(skip)} already done) with {args.model} via {args.backend}")
    if not rows:
        return
    with open(args.out, "a", encoding="utf-8") as out_f:
        if args.backend in ("auto", "vllm"):
            try:
                run_vllm(args, rows, out_f)
            except Exception as e:  # noqa: BLE001 - any vLLM load/runtime failure
                if args.backend == "vllm":
                    raise
                print(f"vLLM failed ({type(e).__name__}: {e}); falling back to transformers", flush=True)
                skip = done_ids(args.out)
                run_hf(args, [r for r in rows if r["id"] not in skip], out_f)
        else:
            run_hf(args, rows, out_f)
    scored = load_jsonl(args.out)
    missing = sum(1 for s in scored if s["p_a"] is None)
    print(f"finished: {len(scored)} rows in {args.out}, {missing} without an A/B logprob")


if __name__ == "__main__":
    main()
