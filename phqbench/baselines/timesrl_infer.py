"""TimeSRL two-stage inference with vLLM.

Stage 1 per (window, task) -> summary; Stage 2 from the summary alone -> subscore. One summary and one prediction per
window (Sec. 3.5). Decoding is not given by the paper: Qwen3's thinking-mode defaults (T 0.6, top-p 0.95, top-k 20).

    python -m phqbench.baselines.timesrl_infer --data results/prompts/timesrl/globem --splits test --out runs/grpo_globem_anxiety/test_step165 --lora runs/grpo_globem_anxiety/step165 --task anxiety
    (2 GPUs: one process per GPU with --shard 0/2 and --shard 1/2, then --merge 2 joins the shards and reports)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from phqbench.baselines import timesrl as T


def chat_ids(tok, messages: list[dict]) -> list[int]:
    return tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=True, tokenize=True)


def two_stage(llm, tok, rows: list[dict], sp1, sp2, lora=None) -> list[dict]:
    t0 = time.time()
    o1 = llm.generate([{"prompt_token_ids": chat_ids(tok, r["messages"])} for r in rows], sp1, lora_request=lora)
    t1 = time.time()
    out = []
    for r, o in zip(rows, o1):
        g = o.outputs[0]
        out.append({k: r[k] for k in ("window_id", "split", "task", "y", "a")} |
                   {"s1_prompt_len": len(o.prompt_token_ids), "s1_len": len(g.token_ids), "s1_cut": g.finish_reason == "length",
                    "summary": T.parse_summary(g.text), "s1_text": g.text})
    o2 = llm.generate([{"prompt_token_ids": chat_ids(tok, T.stage2_messages(r["task"], r["summary"]))} for r in out],
                      sp2, lora_request=lora)
    for r, o in zip(out, o2):
        g = o.outputs[0]
        r |= {"s2_len": len(g.token_ids), "s2_cut": g.finish_reason == "length", "score": T.parse_score(g.text, r["task"]), "s2_text": g.text}
    n1, n2 = sum(r["s1_len"] for r in out), sum(r["s2_len"] for r in out)
    print(f"[gen] {len(rows)} rows: stage1 {n1} tok in {t1 - t0:.0f}s ({n1 / (t1 - t0):.0f} tok/s), "
          f"stage2 {n2} tok in {time.time() - t1:.0f}s ({n2 / (time.time() - t1):.0f} tok/s)", flush=True)
    return out


def merged_lora(model_path: str, adapter: str, dtype: str = "float16") -> list:
    """(vLLM name, W + delta) of the base with the adapter merged as in training (timesrl_grpo.lora_weights, delta cast to
    the fp16 base); vLLM's own LoRA path is not used: its Triton kernels do not compile for sm_70 (V100)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from phqbench.baselines.timesrl_grpo import lora_weights
    m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, dtype)), adapter)
    with torch.no_grad():
        return list(lora_weights(m))


def report(out: list[dict], name: str) -> None:
    pct = lambda k: np.percentile([r[k] for r in out], [50, 90, 95, 99]).astype(int).tolist()
    print(f"\n== {name}: n={len(out)}  stage1 len p50/90/95/99 {pct('s1_len')} (prompt {pct('s1_prompt_len')}), cut "
          f"{np.mean([r['s1_cut'] for r in out]):.1%}, summary parsed {np.mean([bool(r['summary']) for r in out]):.1%}, "
          f"mentions earlier reports {np.mean([any(w in r['summary'].lower() for w in ('previous', 'self-report', 'prior', 'past score', 'reported', 'phq', 'score')) for r in out]):.1%}")
    print(f"   stage2 len p50/90/95/99 {pct('s2_len')}, cut {np.mean([r['s2_cut'] for r in out]):.1%}, "
          f"score parsed {np.mean([r['score'] is not None for r in out]):.1%}")
    for task in [t for t in T.TASKS if any(r["task"] == t for r in out)]:
        rs = [r for r in out if r["task"] == task]
        y = np.array([r["y"] for r in rs])
        p = np.array([r["a"] if r["score"] is None else r["score"] for r in rs])
        a = np.array([r["a"] for r in rs])
        print(f"   {task}: MAE {np.abs(p - y).mean():.3f} (persistence {np.abs(a - y).mean():.3f}), "
              f"mean reward {np.mean([T.reward(r['score'], r['y'], task=task) for r in rs]):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="Hugging Face id or local path")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--max1", type=int, default=3072)
    ap.add_argument("--max2", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--task", default=None, help="only the rows of this subscale (a per-subscale LoRA)")
    ap.add_argument("--shard", default=None, help="i/n: every n-th row from i, written to pred_<split>.shard<i>.jsonl")
    ap.add_argument("--merge", type=int, default=0, help="n: join the n shards into pred_<split>.jsonl and report")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"], help="bfloat16 on A100")
    args = ap.parse_args()
    if args.merge:
        for s in args.splits.split(","):
            parts = [args.out / f"pred_{s}.shard{i}.jsonl" for i in range(args.merge)]
            out = [json.loads(l) for p in parts for l in open(p)]
            with open(args.out / f"pred_{s}.jsonl", "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in out)
            report(out, s)
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.model)
    weights = merged_lora(args.model, args.lora, args.dtype) if args.lora else None
    llm = LLM(args.model, dtype=args.dtype, max_model_len=6144, gpu_memory_utilization=0.9, seed=args.seed)
    if weights:
        llm.llm_engine.model_executor.driver_worker.model_runner.model.load_weights(weights)
        print(f"[lora] merged {len(weights)} layers of {args.lora}", flush=True)
        del weights
    lora = None
    kw = dict(temperature=0.6, top_p=0.95, top_k=20, seed=args.seed)
    sp1, sp2 = SamplingParams(max_tokens=args.max1, **kw), SamplingParams(max_tokens=args.max2, **kw)
    args.out.mkdir(parents=True, exist_ok=True)
    for s in args.splits.split(","):
        rows = [r for r in map(json.loads, open(args.data / f"prompts_{s}.jsonl")) if args.task in (None, r["task"])]
        rows = rows[:args.limit] if args.limit else rows
        i, n = map(int, args.shard.split("/")) if args.shard else (0, 1)
        out = two_stage(llm, tok, rows[i::n], sp1, sp2, lora)
        with open(args.out / (f"pred_{s}.shard{i}.jsonl" if args.shard else f"pred_{s}.jsonl"), "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in out)
        if not args.shard:
            report(out, s)


if __name__ == "__main__":
    main()
