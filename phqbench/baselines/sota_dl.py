"""SOTA DL baselines: GLOBEM 1D-CNN ERM / Reorder and CHASE'26 PatchTST.

GLOBEM (github.com/UW-EXP/GLOBEM): algorithm/dl_erm.py + config/dl_erm_1dCNN.yaml, algorithm/dl_reorder.py +
config/dl_reorder.yaml, utils/network.py, data_loader/data_loader_dl.py.
  input   the 28 days: window-median impute then 0; raw features scaled per window by (x - median) / (p95 - p5),
          clipped to [-2, 2]; plus person-normalised copies (x - user median) / (user p95 - p5) clipped to [-2, 2]
          (GLOBEM's `_norm` features) from the user's train days; plus the history vector repeated on every day,
          clipped to [-2, 2]
  backbone network.build_1dCNN(conv_shapes=[8, 8, 8], embedding_size=16): Conv1D(8, 3, same, relu, he_uniform,
          l2 2e-4) -> BatchNorm -> MaxPool(2) on the first two -> Dropout(.25); Flatten -> Dense(16, relu)
  erm     Dense(C) on the embedding
  reorder label head Dense(16, relu) -> Dense(C); reorder head Dense(32, relu) -> Dense(201); 28 days in 10 segments
          (9 x 3 days + day 27), permutations_hamming_max_200.npy; 70% of every batch reordered (label kept), loss
          CE + 0.2 CE_reorder
  training Adam with CosineDecayRestarts(1e-3, first_decay_steps = 100 (erm) / 20 (reorder), t_mul 2, m_mul .95,
          alpha .01); batch 512; an epoch = 100 steps.
CHASE'26 PatchTST (all-experiments-new_transformer_metrics.ipynb): context = weeks W3, W2, W1 (oldest first), one row
  per week [the week's mean of the daily channels standardised per user on their train days, the week's PHQ score
  (missing = unobserved)], target = the W0 row [W0's mean channels, y]; channels: CES the 5 I-HOPE scores (ihope.py),
  otherwise the daily sensors. PatchTSTConfig(patch 2, stride 1, 4 layers, 4 heads, dropout 0), RMSprop(5e-5, alpha
  .99, centered), batch 1.
    chase2026_patchtst       the original forecasting head and SmoothL1 loss; the PHQ channel rounded (offset on val)
    chase2026_patchtst_dist  PatchTST backbone + a normal head per channel, NLL on the target row; P(score = k) = the
                             PHQ channel's mass on (k-0.5, k+0.5] (open ends), so the argmax / risk10 readouts apply
Adaptations to the shared setting: one classifier over all scores with balanced class-weighted CE (the code: binary,
unweighted); max 40 epochs, patience 6, epoch selected on val macro-F1; PatchTST trained on the train windows in
shuffled passes instead of online per user.
"""
from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from phqbench.baselines import common as C
from phqbench.inputs import Inputs, train_user_days
from phqbench.metrics import item_metrics

SPLITS = ("train", "val", "test")
MODELS = ("globem_erm", "globem_reorder", "chase2026_patchtst", "chase2026_patchtst_dist")
PERMS = np.load(Path(__file__).with_name("assets") / "permutations_hamming_max_200.npy", allow_pickle=False)
MAX_EPOCHS, PATIENCE = 40, 6


def day_order(days: int) -> np.ndarray:
    """dl_reorder.py:179-188 for `days` days: segments 0-8 have days // 9 days, segment 9 the rest (28 -> 9 x 3 + day 27)."""
    k = days // 9
    seg = [np.arange(k * i, k * (i + 1)) for i in range(9)] + [np.arange(9 * k, days)]
    return np.array([np.concatenate([seg[i] for i in p]) for p in PERMS])


def user_stats(st: Inputs, daily: dict[str, np.ndarray], fn) -> dict[str, np.ndarray]:
    """{split: (n, 2, F) [centre, scale] of the window's user over its train days} via fn(rows (m, F)) -> (2, F). The
    pooled train days replace a missing user, a non-finite centre and a non-positive scale (e.g. a feature that is
    always 0 for this user); a non-positive pooled scale becomes 1."""
    users, rows = train_user_days(st, daily)
    pooled = fn(rows)
    pooled[1] = np.where(np.isfinite(pooled[1]) & (pooled[1] > 0), pooled[1], 1.0)
    pooled[0] = np.nan_to_num(pooled[0])

    def fix(c):
        return np.stack([np.where(np.isfinite(c[0]), c[0], pooled[0]), np.where(np.isfinite(c[1]) & (c[1] > 0), c[1], pooled[1])])
    per = {u: fix(fn(rows[users == u])) for u in np.unique(users)}
    return {s: np.stack([per.get(u, pooled) for u in st.parts[s].uid]) for s in SPLITS}


def nan_stats(rows: np.ndarray, kind: str) -> np.ndarray:
    """(2, F): median and 5-95 range (GLOBEM `_norm`) or mean and std."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if kind == "robust":
            q = np.nanpercentile(rows, [50, 5, 95], axis=0)
            return np.stack([q[0], q[2] - q[1]])
        return np.stack([np.nanmean(rows, 0), np.nanstd(rows, 0)])


def cnn_inputs(st: Inputs, days: int = 28) -> dict[str, np.ndarray]:
    """(n, days, 2F) = [window-scaled raw | person-normalised] (module docstring)."""
    q = user_stats(st, st.raw_days, lambda r: nan_stats(r, "robust"))
    out = {}
    for s in SPLITS:
        x = st.raw_days[s][:, -days:].astype(np.float64)
        x = np.concatenate([x, np.clip((x - q[s][:, :1]) / q[s][:, 1:], -2, 2)], -1)          # clip as normalize_along_axis
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            wmed = np.nan_to_num(np.nanmedian(x, 1, keepdims=True))
        x = np.where(np.isfinite(x), x, wmed)
        F = x.shape[2] // 2
        m, a, b = np.median(x[..., :F], 1, keepdims=True), *np.percentile(x[..., :F], [5, 95], axis=1, keepdims=True)
        x[..., :F] = np.clip((x[..., :F] - m) / (b - a + 1e-9), -2, 2)
        out[s] = x.astype(np.float32)
    return out


def _dense(i, o):
    layer = nn.Linear(i, o)                                                  # Keras Dense: glorot_uniform, zero bias
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class CNN(nn.Module):
    """network.build_1dCNN(conv_shapes=[8, 8, 8], embedding_size=16) + heads (erm / reorder)."""

    def __init__(self, f: int, reorder: bool, days: int, nc: int):
        super().__init__()
        layers, c = [], f
        for i in range(3):
            conv = nn.Conv1d(c, 8, 3, padding="same")
            nn.init.kaiming_uniform_(conv.weight, nonlinearity="relu")      # he_uniform
            nn.init.zeros_(conv.bias)
            layers += [conv, nn.ReLU(), nn.BatchNorm1d(8, eps=1e-3, momentum=0.01)]   # Keras BN defaults
            layers += [nn.MaxPool1d(2)] if i < 2 else []
            layers += [nn.Dropout(0.25)]
            c = 8
        self.conv = nn.Sequential(*layers)
        self.emb = nn.Sequential(nn.Flatten(), _dense(8 * (days // 4), 16), nn.ReLU())        # two MaxPool(2)
        self.reorder = reorder
        self.label = nn.Sequential(_dense(16, 16), nn.ReLU(), _dense(16, nc)) if reorder else _dense(16, nc)
        self.perm = nn.Sequential(_dense(16, 32), nn.ReLU(), _dense(32, len(PERMS) + 1)) if reorder else None

    def forward(self, x):
        e = self.emb(self.conv(x.transpose(1, 2)))
        return self.label(e), (self.perm(e) if self.reorder else None)

    def l2(self):
        return sum((m.weight ** 2).sum() for m in self.conv if isinstance(m, nn.Conv1d))


def cosine_restarts(step: int, first: int, t_mul: float = 2.0, m_mul: float = 0.95, alpha: float = 0.01) -> float:
    """tf.keras.optimizers.schedules.CosineDecayRestarts multiplier (network.prep_model_optimizer)."""
    f = step / first
    i = math.floor(math.log(1 - f * (1 - t_mul)) / math.log(t_mul))
    f = (f - (1 - t_mul ** i) / (1 - t_mul)) / t_mul ** i
    return (1 - alpha) * 0.5 * m_mul ** i * (1 + math.cos(math.pi * f)) + alpha


def class_weights(y: np.ndarray, nc: int, device) -> torch.Tensor:
    c = np.bincount(y, minlength=nc).astype(np.float32)
    return torch.tensor(np.where(c > 0, len(y) / (nc * np.maximum(c, 1)), 0), device=device)


def train_epochs(st: Inputs, step_fn, predict_fn, to_pred) -> tuple[dict, list[dict]]:
    """Shared epoch loop: step_fn() trains one epoch, predict_fn(split) -> outputs, to_pred(outputs) -> list of
    candidate dicts (params, val, test, ...). Keeps the best val candidate; stops after PATIENCE epochs without gain."""
    best, best_key, stale, rows = None, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        loss = step_fn()
        out = {s: predict_fn(s) for s in ("val", "test")}
        for c in to_pred(out):
            m = item_metrics(st.y["val"], c["val"], st.nc)
            key = (m["macro_f1"], m["balanced_accuracy"], m["accuracy"])
            c["params"] = {**c["params"], "epoch": epoch}
            rows.append({"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in m.items()}, "params": str(c["params"])})
            if best_key is None or key > best_key:
                best, best_key, stale = c, key, -1
        stale += 1
        print(f"[EPOCH] {epoch} loss={loss:.4f} best val F1={best_key[0]:.4f} stale={stale}", flush=True)
        if stale >= PATIENCE:
            break
    return best, rows


def write(st, mdir, model, seed, best, tuning, t0, notes, **info):
    C.write(st, mdir, model=model, seed=seed, pred={s: best[s] for s in ("val", "test")},
            proba={s: best[f"proba_{s}"] for s in ("val", "test")} if "proba_val" in best else None,
            tuning=tuning, t0=t0, params=best["params"], notes=notes, **info)


# --- GLOBEM ERM / Reorder ---------------------------------------------------------------------------------------------
def run_cnn(st: Inputs, model: str, seed: int, device: str | None, overwrite: bool) -> None:
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    days = st.raw_days["train"].shape[1]
    t0, reorder = time.time(), model == "globem_reorder"
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    x = cnn_inputs(st, days)
    x = {s: np.concatenate([v, np.repeat(np.clip(st.hist[s], -2, 2)[:, None], days, 1)], -1) for s, v in x.items()}
    x = {s: torch.from_numpy(v).to(dev) for s, v in x.items()}
    y = torch.from_numpy(st.y["train"]).to(dev)
    net = CNN(x["train"].shape[2], reorder, days, st.nc).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    first = 20 if reorder else 100                                           # cos_annealing_step of the yaml files
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: cosine_restarts(k, first))
    ce, ce_perm = nn.CrossEntropyLoss(weight=class_weights(st.y["train"], st.nc, dev)), nn.CrossEntropyLoss()
    order = torch.from_numpy(day_order(days)).to(dev)
    buf = np.empty(0, int)

    def step_fn():                                     # an endless stream of shuffled passes, 100 batches of 512
        nonlocal buf
        net.train()
        total = 0.0
        for _ in range(100):
            while len(buf) < 512:
                buf = np.concatenate([buf, rng.permutation(len(y))])
            idx, buf = torch.from_numpy(buf[:512]).to(dev), buf[512:]
            xb = x["train"][idx]
            if reorder:                                                      # dl_reorder.py :201-214
                k = int(len(idx) * 0.7)
                lab = torch.cat([torch.zeros(len(idx) - k, dtype=torch.long, device=dev),
                                 torch.from_numpy(rng.randint(1, len(PERMS) + 1, size=k)).to(dev)])
                d = torch.cat([torch.arange(days, device=dev).expand(len(idx) - k, days), order[lab[len(idx) - k:] - 1]])
                xb = torch.gather(xb, 1, d[..., None].expand_as(xb))
            logits, perm = net(xb)
            loss = ce(logits, y[idx]) + 2e-4 * net.l2() + (0.2 * ce_perm(perm, lab) if reorder else 0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss)
        return total / 100

    @torch.no_grad()
    def predict_fn(s):
        net.eval()
        return torch.softmax(net(x[s])[0], 1).cpu().numpy()

    def to_pred(out):
        return [{"params": {}, **{s: out[s].argmax(1) for s in out}, **{f"proba_{s}": out[s] for s in out}}]

    best, tuning = train_epochs(st, step_fn, predict_fn, to_pred)
    write(st, mdir, model, seed, best, tuning, t0,
          notes=("GLOBEM dl_reorder (mixup off, single dataset)" if reorder else "GLOBEM dl_erm 1D-CNN") + "; 28 days; "
                "person-normalised copies of the daily features (GLOBEM `_norm`) next to the window-scaled raw ones; the "
                "history vector repeated per day as input features; class-weighted CE; epoch by val",
          device=str(dev), input_shape=list(x["train"].shape[1:]))


# --- CHASE'26 PatchTST ------------------------------------------------------------------------------------------------
def chase_channels(st: Inputs, n_jobs: int) -> dict[str, np.ndarray]:
    """CES: the five I-HOPE daily scores (the CHASE'26 inputs, cached); other datasets: the daily sensors."""
    if st.ds != "ces":
        return st.raw_days
    from phqbench.baselines.ihope import daily_scores
    cache = C.RESULTS / "cache" / "ihope_ces.npz"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **daily_scores(st, n_jobs))
    with np.load(cache) as z:
        return {s: z[s] for s in SPLITS}


def patch_inputs(st: Inputs, n_jobs: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{split: (past (n, 3, C+1) = rows W3, W2, W1, observed mask, next (n, C+1) = row W0)} (module docstring)."""
    daily = chase_channels(st, n_jobs)
    mu_sd = user_stats(st, daily, lambda r: nan_stats(r, "standard"))
    out = {}
    for s in SPLITS:
        v = (daily[s] - mu_sd[s][:, :1]) / mu_sd[s][:, 1:]
        Dn = v.shape[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            wk = np.stack([np.nanmean(v[:, Dn - 7 * (j + 1):Dn - 7 * j], 1) for j in range(4)], 1)   # (n, 4, C): W0..W3
        sc = st.parts[s].weeks[:, :3].astype(float)                                                  # W1..W3
        past = np.concatenate([wk[:, 1:], sc[..., None]], -1)[:, ::-1]                              # W3, W2, W1
        nxt = np.concatenate([wk[:, 0], st.y[s][:, None].astype(float)], 1)
        out[s] = (np.nan_to_num(past).astype(np.float32), np.isfinite(past), np.nan_to_num(nxt).astype(np.float32))
    return out


def run_patchtst(st: Inputs, seed: int, device: str | None, n_jobs: int, overwrite: bool) -> None:
    from transformers import PatchTSTConfig, PatchTSTForPrediction
    model, n_rows = "chase2026_patchtst", 3
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    t0 = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    data = {s: tuple(torch.from_numpy(a).to(dev) for a in v) for s, v in patch_inputs(st, n_jobs).items()}
    Cn = data["train"][0].shape[2]
    cfg = PatchTSTConfig(num_input_channels=Cn, prediction_length=1, context_length=n_rows, output_size=Cn, patch_length=2,
                         stride=1, use_cls_token=False, dropout=0.0, attention_dropout=0.0, loss="mse",
                         num_hidden_layers=4, num_attention_heads=4)
    net = PatchTSTForPrediction(cfg).to(dev)
    opt = torch.optim.RMSprop(net.parameters(), lr=5e-5, alpha=0.99, centered=True)
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    past, mask, nxt = data["train"]

    def step_fn():
        net.train()
        total = 0.0
        for i in rng.permutation(len(nxt)):                                  # batch 1, as the notebook
            pred = net(past_values=past[i:i + 1], past_observed_mask=mask[i:i + 1]).prediction_outputs
            loss = loss_fn(pred, nxt[i:i + 1, None])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        return total / len(nxt)

    @torch.no_grad()
    def predict_fn(s):
        net.eval()
        p, m, _ = data[s]
        return torch.cat([net(past_values=p[i:i + 1024], past_observed_mask=m[i:i + 1024]).prediction_outputs[:, 0, -1]
                          for i in range(0, len(p), 1024)]).cpu().numpy()

    def to_pred(out):
        return [{"params": {"round_offset": o}, **{s: C.to_score(out[s], st.nc, o) for s in out}} for o in (-0.5, -0.25, 0.0, 0.25, 0.5)]

    best, tuning = train_epochs(st, step_fn, predict_fn, to_pred)
    write(st, mdir, model, seed, best, tuning, t0,
          notes="CHASE'26 PatchTST config and optimiser; context = weeks W3..W1, target = the W0 row; PHQ channel rounded "
                "(offset by val); batch training over the train windows", device=str(dev), channels=int(Cn))


def run_patchtst_dist(st: Inputs, seed: int, device: str | None, n_jobs: int, overwrite: bool) -> None:
    from transformers import PatchTSTConfig, PatchTSTModel
    model, n_rows = "chase2026_patchtst_dist", 3
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    t0 = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    nc = st.nc
    data = {s: tuple(torch.from_numpy(a).to(dev) for a in v) for s, v in patch_inputs(st, n_jobs).items()}
    Cn = data["train"][0].shape[2]
    cfg = PatchTSTConfig(num_input_channels=Cn, context_length=n_rows, patch_length=2, stride=1, use_cls_token=False,
                         dropout=0.0, attention_dropout=0.0, num_hidden_layers=4, num_attention_heads=4)

    class DistNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = PatchTSTModel(cfg)
            n_patch = (n_rows - cfg.patch_length) // cfg.patch_stride + 1
            self.head = nn.Linear(n_patch * cfg.d_model, 2)          # shared over channels, as the library's head

        def forward(self, past_values, past_observed_mask):
            o = self.backbone(past_values=past_values, past_observed_mask=past_observed_mask)
            z = self.head(o.last_hidden_state.flatten(2))                 # (b, C, 2)
            loc, scale = o.loc[:, 0], o.scale[:, 0]                       # (b, C)
            return loc + scale * z[..., 0], scale * nn.functional.softplus(z[..., 1]) + 1e-3

    net = DistNet().to(dev)
    opt = torch.optim.RMSprop(net.parameters(), lr=5e-5, alpha=0.99, centered=True)
    past, mask, nxt = data["train"]
    edges = torch.tensor([k + 0.5 for k in range(nc - 1)], device=dev)

    def step_fn():
        net.train()
        total = 0.0
        for i in rng.permutation(len(nxt)):                                  # batch 1, as the notebook
            mu, sd = net(past[i:i + 1], mask[i:i + 1])
            loss = -torch.distributions.Normal(mu, sd).log_prob(nxt[i:i + 1]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        return total / len(nxt)

    @torch.no_grad()
    def predict_fn(s):
        net.eval()
        p, m, _ = data[s]
        out = []
        for i in range(0, len(p), 1024):
            mu, sd = net(p[i:i + 1024], m[i:i + 1024])
            mu, sd = mu[:, -1], sd[:, -1]                                     # the PHQ channel
            cdf = torch.distributions.Normal(mu[:, None], sd[:, None]).cdf(edges[None])          # (b, nc - 1)
            cdf = torch.cat([torch.zeros_like(mu)[:, None], cdf, torch.ones_like(mu)[:, None]], 1)
            out.append((cdf[:, 1:] - cdf[:, :-1]).clamp_min(0))
        P = torch.cat(out).cpu().numpy().astype(np.float64)
        return P / P.sum(1, keepdims=True)

    def to_pred(out):
        return [{"params": {"head": "dist"}, **{s: out[s].argmax(1) for s in out}, **{f"proba_{s}": out[s] for s in out}}]

    best, tuning = train_epochs(st, step_fn, predict_fn, to_pred)
    write(st, mdir, model, seed, best, tuning, t0,
          notes="PatchTST backbone + normal head per channel, NLL on the W0 row; score probabilities = PHQ-channel mass on "
                "(k-0.5, k+0.5]; CHASE'26 backbone and optimiser otherwise; epoch by val macro-F1",
          device=str(dev), channels=int(Cn))


def run(st: Inputs, models: list[str], seeds: list[int], device: str | None, n_jobs: int, overwrite: bool) -> None:
    for m in models:
        for seed in seeds:
            if m in ("globem_erm", "globem_reorder"):
                run_cnn(st, m, seed, device, overwrite)
            elif m == "chase2026_patchtst":
                run_patchtst(st, seed, device, n_jobs, overwrite)
            else:
                run_patchtst_dist(st, seed, device, n_jobs, overwrite)
