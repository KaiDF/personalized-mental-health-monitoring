"""Liu et al. 2023 (Large Language Models are Few-Shot Health Learners, arXiv 2305.15525) with prompt tuning, setting B.

Paper (Sec. 4.2, Table 1): numerical data embedded in a context-inclusive textual template, e.g. for PHQ-8 "Steps: [Steps],
resting heart rate: [RHR] beats/min, sleep duration: [SleepMinutes] minutes, ... feeling last month: [Mood] out of 5.
What will my PHQ score be?", answered by a frozen LLM (PaLM 24B) with a learnable soft prompt of 4096 x 1 (one virtual
token of the model width) trained on (question, label) pairs for 5000 steps at learning rate 3.0. No public code.

Ours: frozen Qwen3-4B (the TimeSRL backbone; chat template, thinking off), one virtual token (2560) prepended to the
input embeddings, initialised from a random vocabulary embedding (Lester et al. 2021, the prompt tuning the paper cites);
Adafactor (Lester's optimiser; no parameter scaling) for 5000 steps, batch 32, on the full train set (the paper trains on
3 / 10 / 25 shots). Learning rate: the paper's 3.0 is in units of PaLM's input embeddings (N(0, 1), element RMS 1); Qwen3-4B's
have element RMS 0.022, and lr 3.0 diverged (|soft| 1 -> 494, loss 11 in 50 steps), so lr in {0.066 = 3.0 x 0.022, 0.02,
0.005}, one run each, selected with the step on val MAE; loss = cross-entropy of the answer tokens. Question: all features as 7-day means
with their names and units + the most recent PHQ-4 total with its age in the slot of the paper's self-report item
(setting B). Prediction: argmax of the likelihood of the 13 answers "0".."12" (+ end of turn), so every window gets a
score and a distribution. Val MAE every 500 steps selects the soft prompt.

    python -m phqbench.baselines.liu_pt prepare --dataset globem          # -> results/prompts/liu2023/<ds>/prompts_<split>.jsonl
    python -m phqbench.baselines.liu_pt train --data results/prompts/liu2023/globem --out runs/liu_globem_lr0.005 --lr 0.005
    torchrun --nproc-per-node 2 -m phqbench.baselines.liu_pt train --dtype float16 ...   # e.g. 2 x V100, data parallel
    python -m phqbench.baselines.liu_pt collect --dataset globem --run runs/liu_globem_lr*   # the best run by val MAE
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

MODEL_NAME = "liu2023"
SCALE = {"corona_health": ("PHQ-9", 27)}        # (questionnaire, max total); CES / GLOBEM: PHQ-4 0-12
scale = lambda ds: SCALE.get(ds, ("PHQ-4", 12))


# --- prompts -------------------------------------------------------------------------------------------------------------
def question(st, s: str, i: int) -> str:
    import warnings
    from phqbench.baselines.llm import NAMES, fmt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(st.raw_days[s][i, -7:], 0)
    names = NAMES[st.ds]
    feats = ", ".join(f"{names[c]}: {fmt(v)}" for c, v in zip(st.feature_cols, m))
    q, mx = scale(st.ds)
    last = f"My most recent {q} score was {int(st.a[s][i])} out of {mx}, {int(st.gap[s][i])} days ago. "
    return f"Daily averages over the last 7 days: {feats}. {last}What will my {q} score (0-{mx}) be?"


def prepare(ds: str) -> None:
    from phqbench.config import RESULTS
    from phqbench.inputs import Inputs
    st = Inputs(ds)
    out = RESULTS / "prompts" / "liu2023" / ds
    out.mkdir(parents=True, exist_ok=True)
    for s, p in st.parts.items():
        with open(out / f"prompts_{s}.jsonl", "w") as fh:
            for i, wid in enumerate(p.window_id):
                fh.write(json.dumps({"window_id": str(wid), "split": s, "y": int(st.y[s][i]), "a": int(st.a[s][i]),
                                     "n_answers": scale(ds)[1] + 1, "question": question(st, s, i)}) + "\n")
        print(f"{s}: {len(p.window_id)} windows -> {out / f'prompts_{s}.jsonl'}")


def collect(ds: str, runs: list[Path]) -> None:
    from phqbench.baselines import common as C
    from phqbench.inputs import Inputs
    st = Inputs(ds)
    sel = {r: json.loads((r / "selected.json").read_text()) for r in runs}
    run = min(runs, key=lambda r: sel[r]["val_mae"])
    mdir = C.run_dir(st, MODEL_NAME, 42, overwrite=True)
    pred, proba = {}, {}
    for s in ("val", "test"):
        rows = {r["window_id"]: r for r in map(json.loads, open(run / f"pred_{s}.jsonl"))}
        rs = [rows[str(w)] for w in st.parts[s].window_id]
        pred[s], proba[s] = [r["pred"] for r in rs], [r["probs"] for r in rs]
    evals = [(sel[r]["lr"], x) for r in runs for x in map(json.loads, open(r / "train_log.jsonl")) if "val_mae" in x]
    tuning = [{"trial_id": k, "val_mae": x["val_mae"], "params": json.dumps({"lr": lr, "step": x["step"]})}
              for k, (lr, x) in enumerate(evals)]
    C.write(st, mdir, model=MODEL_NAME, seed=42, pred=pred, proba=proba, tuning=tuning, t0=time.time(), params=sel[run],
            notes="Liu 2023 prompt tuning: frozen Qwen3-4B, 1 virtual token, Adafactor, 5000 steps, batch 32, full train set "
                  "(paper: 3/10/25 shots, PaLM 24B); context-inclusive template with 7-day means + the most recent "
                  f"{scale(ds)[0]} total (setting B); prediction = argmax likelihood of the {scale(ds)[1] + 1} answers; "
                  "lr and step selected on val MAE", llm_model="Qwen3-4B")
    print(f"-> {mdir}")


# --- training / prediction (GPU) -------------------------------------------------------------------------------------
def train(args) -> None:
    """One GPU, or data parallel under torchrun (each rank: its share of every batch, gradients all-reduced; eval windows
    sharded). --dtype float16 (V100, no bf16) keeps the soft prompt in fp32 and scales the loss (GradScaler)."""
    import os
    import random

    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.optimization import Adafactor

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    lead = rank == 0
    if world > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed), random.seed(args.seed)                   # same seed -> same batches on every rank
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map={"": torch.cuda.current_device()},
                                                 attn_implementation="sdpa")
    model.requires_grad_(False)
    emb = model.get_input_embeddings()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    rows = {s: [json.loads(l) for l in open(args.data / f"prompts_{s}.jsonl")] for s in ("train", "val", "test")}
    ids = lambda q: tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                           enable_thinking=False, tokenize=True)
    for rs in rows.values():
        for r in rs:
            r["ids"] = ids(r["question"])
    n_ans = rows["train"][0].get("n_answers", 13)          # 13 (PHQ-4 0-12) unless the prompts say otherwise (Corona: 28)
    assert all(r.get("n_answers", 13) == n_ans and 0 <= r["y"] < n_ans for rs in rows.values() for r in rs)
    answer = [tok(str(k), add_special_tokens=False)["input_ids"] + [end] for k in range(n_ans)]
    soft = torch.nn.Parameter(emb.weight[torch.randint(5000, (args.tokens,))].detach().float().clone())   # Lester: top-5000 vocab
    if world > 1:
        dist.broadcast(soft.data, 0)
    opt = Adafactor([soft], lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    def logp(seqs: list[tuple[list[int], list[int]]]) -> torch.Tensor:
        """Sum of the answer-token log-probabilities of each (prompt, answer), the soft prompt prepended."""
        L = max(len(p) + len(a) for p, a in seqs)
        x = torch.full((len(seqs), L), tok.pad_token_id, device="cuda")
        mask, lab = torch.zeros_like(x), torch.full_like(x, -100)
        for k, (p, a) in enumerate(seqs):
            n = len(p) + len(a)
            x[k, :n] = torch.tensor(p + a)
            mask[k, :n] = 1
            lab[k, len(p):n] = torch.tensor(a)
        e = torch.cat([soft.to(dtype)[None].expand(len(seqs), -1, -1), emb(x)], 1)
        m = torch.cat([torch.ones(len(seqs), args.tokens, dtype=mask.dtype, device="cuda"), mask], 1)
        h = model.model(inputs_embeds=e, attention_mask=m).last_hidden_state[:, args.tokens - 1:-1]
        sel = lab != -100                                  # the vocabulary head only at the answer positions
        lp = torch.gather(model.lm_head(h[sel]).float().log_softmax(-1), 1, lab[sel][:, None])[:, 0]
        return torch.zeros(len(seqs), device="cuda").index_add(0, sel.nonzero()[:, 0], lp)

    @torch.no_grad()
    def predict(s: str) -> list[dict]:
        mine, out = list(range(len(rows[s])))[rank::world], []
        for b in range(0, len(mine), args.eval_batch):
            rs = [rows[s][k] for k in mine[b:b + args.eval_batch]]
            lp = logp([(r["ids"], a) for r in rs for a in answer]).view(len(rs), n_ans)
            pr = lp.softmax(1).cpu().numpy()
            out += [(k, {"window_id": r["window_id"], "y": r["y"], "a": r["a"], "pred": int(p.argmax()),
                         "probs": [round(float(v), 6) for v in p]}) for k, r, p in zip(mine[b:], rs, pr)]
        if world > 1:
            parts = [None] * world
            dist.all_gather_object(parts, out)
            out = [x for part in parts for x in part]
        return [r for _, r in sorted(out, key=lambda x: x[0])]

    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train_log.jsonl", "w") if lead else None
    mae = lambda out: float(np.mean([abs(r["pred"] - r["y"]) for r in out]))

    def evaluate(step: int) -> float:
        t = time.time()
        out = predict("val")
        m = mae(out)
        if lead:
            torch.save(soft.detach().cpu(), args.out / f"soft_step{step}.pt")
            rec = {"step": step, "val_mae": m, "val_persistence": mae([{**r, "pred": r["a"]} for r in out]),
                   "val_pred_change": float(np.mean([r["pred"] != r["a"] for r in out])), "t_eval": round(time.time() - t, 1)}
            log.write(json.dumps(rec) + "\n"), log.flush()
            print(f"== val step {step}: MAE {m:.3f} (persistence {rec['val_persistence']:.3f}), pred != a "
                  f"{rec['val_pred_change']:.1%}", flush=True)
        return m

    if lead:
        print(f"{world} GPU(s), {args.dtype}, train / val / test {[len(v) for v in rows.values()]}", flush=True)
    best = (evaluate(0), 0)
    order, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        if len(order) < args.batch:
            order += random.sample(range(len(rows["train"])), len(rows["train"]))
        batch, order = [rows["train"][k] for k in order[:args.batch]][rank::world], order[args.batch:]
        opt.zero_grad()
        tot = torch.zeros((), device="cuda")
        for b in range(0, len(batch), args.micro):
            mb = batch[b:b + args.micro]
            seqs = [(r["ids"], answer[r["y"]]) for r in mb]
            loss = -logp(seqs).sum() / sum(len(a) for _, a in seqs) * len(mb) / args.batch
            scaler.scale(loss).backward()
            tot += loss.detach()
        if world > 1:
            dist.all_reduce(soft.grad), dist.all_reduce(tot)
        scaler.step(opt), scaler.update()
        if lead and (step % 50 == 0 or step in (1, 10)):
            rec = {"step": step, "loss": tot.item(), "soft_norm": float(soft.norm()),
                   "sec_per_step": round((time.time() - t0) / step, 2), "loss_scale": scaler.get_scale()}
            log.write(json.dumps(rec) + "\n"), log.flush()
            print(f"step {step}: loss {tot.item():.4f} |soft| {soft.norm():.2f} {(time.time() - t0) / step:.2f}s/step "
                  f"scale {scaler.get_scale():g}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            best = min(best, (evaluate(step), step))
    m, step = best
    if world > 1:
        dist.barrier()
    soft.data = torch.load(args.out / f"soft_step{step}.pt").to(soft.device)
    if lead:
        (args.out / "selected.json").write_text(json.dumps({"step": step, "val_mae": m, "tokens": args.tokens, "lr": args.lr,
                                                            "steps": args.steps, "batch": args.batch, "dtype": args.dtype,
                                                            "gpus": world}))
    for s in ("val", "test"):
        out = predict(s)
        if lead:
            with open(args.out / f"pred_{s}.jsonl", "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in out)
            print(f"== {s} (step {step}): MAE {mae(out):.3f} (persistence {mae([{**r, 'pred': r['a']} for r in out]):.3f})", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "train", "collect"])
    ap.add_argument("--dataset", default="globem")
    ap.add_argument("--run", type=Path, nargs="+")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="Hugging Face id or local path")
    ap.add_argument("--tokens", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"], help="float16 on V100")
    a = ap.parse_args()
    prepare(a.dataset) if a.cmd == "prepare" else collect(a.dataset, a.run) if a.cmd == "collect" else train(a)
