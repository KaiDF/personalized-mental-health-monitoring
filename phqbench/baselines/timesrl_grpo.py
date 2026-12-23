"""TimeSRL two-stage GRPO (Algorithm 1): vLLM rollouts + a peft LoRA policy, one worker process per GPU.

Per step: B prompts x K Stage-1 samples -> summaries -> one Stage-2 sample each -> reward (Eq. 4); group-normalised
advantages are applied to the tokens of BOTH completions (one shared model); loss = GRPO with a KL penalty to the base
model (Eq. 3; the reference is the policy with the adapter disabled). One gradient step per generation batch, so the
importance ratio is 1 (as trl with num_iterations = 1).

Paper (Sec. 4.6): LoRA r 16 / alpha 32, K 8, batch 32, lr 5e-5 cosine, 3 epochs, sigma 1.2, ms-swift + trl.
Not given, ms-swift GRPO defaults: beta 0.04, LoRA on all linear layers, weight decay 0.1, loss = per-sequence token
mean ("grpo"), group std scaling. Rollouts: T 1.0, no top-k / top-p (the loss uses the same distribution).
Checkpoints: every --eval-every steps on the val prompts (replaces the paper's reward-std rule); each holds the full
training state, so a run continues past the walltime with --resume <checkpoint dir>.

Data parallel: each GPU's worker holds its own vLLM engine and policy replica and rolls out / backpropagates its shard
of the batch (whole groups). The parent process sums the LoRA gradients and hands the sum back, so every replica takes
the same clipped AdamW step, i.e. DDP without torch.distributed (which vLLM's V0 engine claims in each process).
V100: no prefix caching (its Triton prefill kernel does not compile for sm_70); fp16 base + fp32 adapter with a
grad scaler; vLLM sleeps during the update to free its memory; the vLLM weights are rebuilt as W + delta(LoRA) out of
place (no fp16 merge / unmerge drift).
A100: --dtype bfloat16 (no grad scaling) on vLLM's V1 engine with prefix caching; VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps
the engine core in the worker process, so the weight sync reaches the model the same way as on V0.

    python -m phqbench.baselines.timesrl_grpo --data results/prompts/timesrl/globem --task anxiety --out runs/grpo_globem_anxiety [--gpus 4]
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from phqbench.baselines import timesrl as T
from phqbench.baselines.timesrl_infer import chat_ids, report, two_stage


def lora_weights(model):
    """(vLLM name, W + delta) for every LoRA layer, computed out of place."""
    for name, mod in model.named_modules():
        if hasattr(mod, "get_delta_weight") and "default" in getattr(mod, "lora_A", {}):
            w = mod.base_layer.weight
            yield name.removeprefix("base_model.model.") + ".weight", (w + mod.get_delta_weight("default").to(w.dtype)).detach()


def seq_logps(model, prompt: list[int], comp: list[int], temp: float) -> torch.Tensor:
    ids = torch.tensor([prompt + comp], device="cuda")
    logits = model(input_ids=ids, logits_to_keep=len(comp) + 1, use_cache=False).logits[0, :-1].float() / temp
    return torch.gather(logits.log_softmax(-1), 1, ids[0, -len(comp):, None])[:, 0]


def wake(llm) -> float:
    """Hand the update's cached blocks back to the driver before vLLM re-maps its pool."""
    gc.collect()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0] / 2**30
    llm.wake_up()
    return free


class Comm:
    """Worker side of the collectives served by the parent; every worker calls them in the same order."""
    def __init__(self, conn):
        self.conn = conn

    def gather(self, x):                                   # -> [x of rank 0, ..., x of rank n-1]
        self.conn.send(("gather", x))
        return self.conn.recv()

    def sum(self, x: np.ndarray) -> np.ndarray:
        self.conn.send(("sum", x))
        return self.conn.recv()


def serve(conns) -> None:
    """Parent: answer the workers' collectives until all report done (EOFError if one dies)."""
    while True:
        msgs = [c.recv() for c in conns]
        kind = msgs[0][0]
        assert all(m[0] == kind for m in msgs), [m[0] for m in msgs]
        if kind == "done":
            return
        out = [m[1] for m in msgs] if kind == "gather" else sum(m[1] for m in msgs)
        for c in conns:
            c.send(out)


def flat_params(params) -> np.ndarray:
    return torch.cat([p.detach().float().flatten() for p in params]).cpu().numpy()


def set_flat(params, flat: np.ndarray, grad: bool = False) -> None:
    flat, i = torch.from_numpy(flat).to(params[0].device), 0
    for p in params:
        v = flat[i:i + p.numel()].view_as(p).to(p.dtype)
        if grad:
            p.grad = v.clone()
        else:
            p.data.copy_(v)
        i += p.numel()


def worker(rank: int, gpus: list[str], args, conn) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank]        # before anything touches CUDA
    if rank:
        os.environ["VLLM_LOGGING_LEVEL"] = "WARNING"
    n, comm, lead = len(gpus), Comm(conn), rank == 0
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from vllm import LLM, SamplingParams

    rows = {s: [r for r in map(json.loads, open(args.data / f"prompts_{s}.jsonl")) if r["task"] == args.task]
            for s in ("train", "val")}
    rows["val"] = rows["val"][:args.val_limit or None]
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(args.model, dtype=args.dtype, max_model_len=6144, gpu_memory_utilization=args.vllm_mem,
              seed=args.seed + rank, enable_sleep_mode=True)
    vmodel = llm.llm_engine.model_executor.driver_worker.model_runner.model
    roll2 = SamplingParams(temperature=1.0, max_tokens=args.max2, logprobs=0)
    ev = dict(temperature=0.6, top_p=0.95, top_k=20, seed=args.seed)
    ev1, ev2 = SamplingParams(max_tokens=args.max1, **ev), SamplingParams(max_tokens=args.eval_max2, **ev)

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype), device_map="cuda", attn_implementation="sdpa")
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    set_flat(params, comm.gather(flat_params(params) if lead else None)[0])      # identical replicas
    if lead:
        print(f"{n} GPU(s); trainable {sum(p.numel() for p in params) / 1e6:.1f}M params ({params[0].dtype})", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.1)
    steps_per_epoch = math.ceil(len(rows["train"]) / args.batch)
    total = args.max_steps or int(args.epochs * steps_per_epoch)
    sched = get_cosine_schedule_with_warmup(opt, 0, int(args.epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "float16")
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train_log.jsonl", "a") if lead else None
    order, dirty, start = [], False, 1
    if args.resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(args.resume / "adapter_model.safetensors", device="cuda"))
        ck = torch.load(args.resume / "state.pt", weights_only=False)
        opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"]), scaler.load_state_dict(ck["scaler"])
        random.setstate(ck["py_rng"]), np.random.set_state(ck["np_rng"]), torch.set_rng_state(ck["torch_rng"])
        order, dirty, start = ck["order"], True, ck["step"] + 1
        if lead:
            print(f"resumed from {args.resume} at step {ck['step']}", flush=True)

    for step in range(start, total + 1):
        t0 = time.time()
        free_gb = wake(llm)
        if dirty:                                          # push the current policy into vLLM
            with torch.no_grad():
                vmodel.load_weights(lora_weights(model))
            llm.reset_prefix_cache()
        if len(order) < args.batch:                        # same RNG on every rank -> same order
            order += random.sample(range(len(rows["train"])), len(rows["train"]))
        batch, order = [rows["train"][i] for i in order[:args.batch]][rank::n], order[args.batch:]

        # rollouts on this rank's groups: K summaries per prompt, one prediction per summary
        roll1 = SamplingParams(n=args.k, temperature=1.0, max_tokens=args.max1, logprobs=0, seed=args.seed + step * n + rank)
        o1 = llm.generate([{"prompt_token_ids": chat_ids(tok, r["messages"])} for r in batch], roll1, use_tqdm=False)
        trajs = [{"r": r, "p1": list(o.prompt_token_ids), "c1": list(g.token_ids), "cut1": g.finish_reason == "length",
                  "lp1": [next(iter(d.values())).logprob for d in g.logprobs], "summary": T.parse_summary(g.text)}
                 for r, o in zip(batch, o1) for g in o.outputs]
        o2 = llm.generate([{"prompt_token_ids": chat_ids(tok, T.stage2_messages(args.task, t["summary"]))} for t in trajs],
                          roll2, use_tqdm=False)
        for t, o in zip(trajs, o2):
            g = o.outputs[0]
            t |= {"p2": list(o.prompt_token_ids), "c2": list(g.token_ids), "cut2": g.finish_reason == "length",
                  "lp2": [next(iter(d.values())).logprob for d in g.logprobs], "score": T.parse_score(g.text, args.task)}
            t["reward"] = T.reward(t["score"], t["r"]["y"], task=args.task)
        rew = np.array([t["reward"] for t in trajs]).reshape(len(batch), args.k)
        adv = ((rew - rew.mean(1, keepdims=True)) / (rew.std(1, keepdims=True) + 1e-4)).ravel()
        t_gen = time.time() - t0
        llm.sleep(level=1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # update: both stages of a trajectory carry its advantage; mean over ALL ranks' sequences of the per-token mean
        seqs = [(t[f"p{j}"], t[f"c{j}"], a, t[f"lp{j}"]) for t, a in zip(trajs, adv) for j in (1, 2) if t[f"c{j}"]]
        n_all = sum(comm.gather(len(seqs)))
        model.train()
        kl_sum, gap, n_gap = 0.0, 0.0, 0
        for p, c, a, lp_vllm in seqs:
            if args.beta:
                with torch.no_grad(), model.disable_adapter():
                    ref = seq_logps(model, p, c, 1.0)
            lp = seq_logps(model, p, c, 1.0)
            if n_gap < 8:                                  # rollout vs policy logprobs on the same tokens (sync check)
                gap += (lp.detach() - torch.tensor(lp_vllm, device="cuda")).abs().mean().item()
                n_gap += 1
            loss = -a * torch.exp(lp - lp.detach())
            if args.beta:
                d = ref - lp
                kl = torch.exp(d) - d - 1
                loss = loss + args.beta * kl
                kl_sum += kl.mean().item()
            scaler.scale(loss.mean() / n_all).backward()
        lp = loss = ref = d = kl = None                    # free the last graph before vLLM wakes up
        g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).float().flatten() for p in params])
        set_flat(params, comm.sum(g.cpu().numpy()), grad=True)                     # all-reduce
        g = None
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
        dirty = True
        stats = comm.gather({
            "rew": rew.ravel().tolist(), "rstd": rew.std(1).tolist(), "parsed": [t["score"] is not None for t in trajs],
            "cut1": [t["cut1"] for t in trajs], "len1": [len(t["c1"]) for t in trajs], "len2": [len(t["c2"]) for t in trajs],
            "kl": kl_sum, "gap": gap / max(n_gap, 1), "t_gen": t_gen, "t_train": time.time() - t0 - t_gen,
            "gen_tokens": sum(len(t["c1"]) + len(t["c2"]) for t in trajs), "train_tokens": sum(len(p) + len(c) for p, c, _, _ in seqs),
            "peak": torch.cuda.max_memory_allocated() / 2**30, "free": free_gb})
        if lead:
            cat = lambda k: [v for s in stats for v in s[k]]
            rec = {"step": step, "epoch": step / steps_per_epoch, "reward": float(np.mean(cat("rew"))),
                   "reward_std_in_group": float(np.mean(cat("rstd"))), "parsed": float(np.mean(cat("parsed"))),
                   "cut1": float(np.mean(cat("cut1"))), "len1": float(np.mean(cat("len1"))), "len2": float(np.mean(cat("len2"))),
                   "kl": sum(s["kl"] for s in stats) / n_all, "grad_norm": gnorm, "lr": sched.get_last_lr()[0],
                   "sync_gap": float(np.mean([s["gap"] for s in stats])), "t_gen": max(s["t_gen"] for s in stats),
                   "t_train": max(s["t_train"] for s in stats), "gen_tokens": sum(s["gen_tokens"] for s in stats),
                   "train_tokens": sum(s["train_tokens"] for s in stats), "train_peak_gb": max(s["peak"] for s in stats),
                   "free_gb_at_wake": min(s["free"] for s in stats)}
            print(json.dumps({k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n"), log.flush()

        if step % args.eval_every == 0 or step == total:
            ck = args.out / f"step{step}"
            if lead:
                model.save_pretrained(ck)
                torch.save({"step": step, "order": order, "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "scaler": scaler.state_dict(), "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                            "torch_rng": torch.get_rng_state()}, ck / "state.pt")
            wake(llm)
            with torch.no_grad():
                vmodel.load_weights(lora_weights(model))
            llm.reset_prefix_cache()
            dirty = False
            out = two_stage(llm, tok, rows["val"][rank::n], ev1, ev2)
            outs, sums = zip(*comm.gather((out, float(flat_params(params).astype(np.float64).sum()))))
            if lead:
                out = [r for o in outs for r in o]
                with open(ck / "pred_val.jsonl", "w") as fh:
                    fh.writelines(json.dumps(r) + "\n" for r in out)
                report(out, f"val step {step}")
                print(f"   replica param-sum spread {max(sums) - min(sums):.3g}", flush=True)
            llm.sleep(level=1)
            torch.cuda.empty_cache()
    conn.send(("done", None))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--task", choices=T.TASKS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="Hugging Face id or local path")
    ap.add_argument("--gpus", type=int, default=0, help="number of GPUs to use (0 = all visible)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--max1", type=int, default=3072)
    ap.add_argument("--max2", type=int, default=1536)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--eval-max2", type=int, default=3072, help="Stage-2 cap at eval (fewer cut predictions)")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None, help="checkpoint dir written by a previous run")
    ap.add_argument("--vllm-mem", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"], help="bfloat16 on A100")
    args = ap.parse_args()
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[:args.gpus or None]
    assert args.batch % len(gpus) == 0, "batch must split evenly over the GPUs"
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for rank in range(len(gpus)):
        here, there = ctx.Pipe()
        procs.append(ctx.Process(target=worker, args=(rank, gpus, args, there)))
        procs[-1].start()
        there.close()                                      # a dead worker then shows up as EOFError in serve()
        conns.append(here)
    try:
        serve(conns)
    except EOFError:
        print("a worker died; stopping the others", flush=True)
        for p in procs:
            p.terminate()
        sys.exit(1)
    for p in procs:
        p.join()
    sys.exit(max(p.exitcode or 0 for p in procs))


if __name__ == "__main__":
    main()
