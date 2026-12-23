"""The four standard DL baselines (MLP, TCN, LSTM-Attention, Transformer) and their training loop.

Every forward takes (inputs, mask, lengths, user_ids, side): inputs = the daily sensor sequence, side = the history
vector. Every grid candidate is trained on train only (AdamW, balanced class-weighted cross-entropy, early stopping on
val macro-F1); the best val epoch of the best val candidate predicts test (no refit).
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

MODEL_KEYS = ("mlp", "tcn", "lstm_attention", "transformer")
ARRAY_KEYS = ("inputs", "mask", "lengths", "user_ids", "side", "labels")

PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "mlp": [
        {"hidden_dims": [128, 64], "dropout": 0.2, "learning_rate": 1e-4, "batch_size": 64},
        {"hidden_dims": [128, 64], "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"hidden_dims": [128, 64], "dropout": 0.2, "learning_rate": 1e-2, "batch_size": 64},
        {"hidden_dims": [128, 64], "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 128},
    ],
    "tcn": [
        {"channels": [32, 64, 32], "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"channels": [64, 128, 64], "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"channels": [64, 128, 64], "kernel_size": 5, "dropout": 0.2, "learning_rate": 1e-3, "batch_size": 64},
        {"channels": [128, 256, 128], "kernel_size": 5, "dropout": 0.2, "learning_rate": 1e-4, "batch_size": 128},
    ],
    "lstm_attention": [
        {"hidden_size": 64, "num_layers": 1, "attn_dim": 64, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 64},
        {"hidden_size": 128, "num_layers": 1, "attn_dim": 128, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 64},
        {"hidden_size": 256, "num_layers": 1, "attn_dim": 64, "dropout": 0.1, "learning_rate": 1e-4, "batch_size": 32},
        {"hidden_size": 128, "num_layers": 2, "attn_dim": 128, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 64},
    ],
    "transformer": [
        {"d_model": 64, "nhead": 2, "num_layers": 1, "dim_feedforward": 128, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 64},
        {"d_model": 128, "nhead": 4, "num_layers": 2, "dim_feedforward": 256, "dropout": 0.1, "learning_rate": 1e-3, "batch_size": 64},
        {"d_model": 256, "nhead": 4, "num_layers": 1, "dim_feedforward": 512, "dropout": 0.1, "learning_rate": 1e-2, "batch_size": 128},
        {"d_model": 128, "nhead": 8, "num_layers": 4, "dim_feedforward": 256, "dropout": 0.1, "learning_rate": 1e-4, "batch_size": 64},
    ],
}


def _masked_mean(inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = inputs * mask.unsqueeze(-1)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return masked.sum(dim=1) / denom


def _repeat_side(side: torch.Tensor, steps: int) -> torch.Tensor:
    return side.unsqueeze(1).expand(-1, steps, -1)


class MultiHeadMLP(nn.Module):
    """masked-mean over days -> [pooled | user_emb? | side] -> MLP -> heads."""

    def __init__(self, input_dim: int, num_users: int, num_heads: int, num_classes: int,
                 hidden_dims: Sequence[int], dropout: float, user_emb_dim: int, side_dim: int) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, user_emb_dim) if user_emb_dim > 0 else None
        layers: list[nn.Module] = []
        in_dim = input_dim + user_emb_dim + side_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(in_dim, num_classes) for _ in range(num_heads)])

    def forward(self, inputs, mask, lengths, user_ids, side):
        del lengths
        parts = [_masked_mean(inputs, mask)]
        if self.user_embedding is not None:
            parts.append(self.user_embedding(user_ids))
        parts.append(side)
        encoded = self.backbone(torch.cat(parts, dim=1))
        return [head(encoded) for head in self.heads]




class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs if self.chomp_size == 0 else inputs[..., :-self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.network = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs if self.downsample is None else self.downsample(inputs)
        return self.activation(self.network(inputs) + residual)


class MultiHeadTCN(nn.Module):
    """side repeated per timestep into the conv channels; user embedding concatenated after pooling (V1)."""

    def __init__(self, input_dim: int, num_users: int, num_heads: int, num_classes: int,
                 channels: Sequence[int], kernel_size: int, dropout: float, user_emb_dim: int, side_dim: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        previous = input_dim + side_dim
        for index, channel in enumerate(channels):
            blocks.append(TemporalBlock(previous, channel, kernel_size, 2 ** index, dropout))
            previous = channel
        self.tcn = nn.Sequential(*blocks)
        self.user_embedding = nn.Embedding(num_users, user_emb_dim) if user_emb_dim > 0 else None
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(previous + user_emb_dim, num_classes) for _ in range(num_heads)])

    def forward(self, inputs, mask, lengths, user_ids, side):
        del lengths
        model_inputs = torch.cat([inputs, _repeat_side(side, inputs.size(1))], dim=-1)
        features = self.tcn(model_inputs.transpose(1, 2))
        expanded_mask = mask.unsqueeze(1)
        pooled = (features * expanded_mask).sum(dim=2) / expanded_mask.sum(dim=2).clamp_min(1.0)
        encoded = self.dropout(pooled)
        if self.user_embedding is not None:
            encoded = torch.cat([encoded, self.user_embedding(user_ids)], dim=1)
        return [head(encoded) for head in self.heads]


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_size: int, user_emb_dim: int, attn_dim: int, dropout: float) -> None:
        super().__init__()
        self.proj_hidden = nn.Linear(hidden_size, attn_dim, bias=False)
        self.proj_user = nn.Linear(user_emb_dim, attn_dim) if user_emb_dim > 0 else None
        self.score = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, outputs: torch.Tensor, user_embedding: torch.Tensor | None, mask: torch.Tensor) -> torch.Tensor:
        energy = self.proj_hidden(outputs)
        if self.proj_user is not None:
            assert user_embedding is not None
            energy = energy + self.proj_user(user_embedding).unsqueeze(1)
        energy = torch.tanh(energy)
        scores = self.score(energy).squeeze(-1).masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        return self.dropout(torch.bmm(weights.unsqueeze(1), outputs).squeeze(1))


class MultiHeadLSTMAttention(nn.Module):
    def __init__(self, input_dim: int, num_users: int, num_heads: int, num_classes: int, hidden_size: int, num_layers: int,
                 attn_dim: int, dropout: float, user_emb_dim: int, side_dim: int) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, user_emb_dim) if user_emb_dim > 0 else None
        self.lstm = nn.LSTM(input_size=input_dim + user_emb_dim + side_dim, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.attention = AdditiveAttention(hidden_size, user_emb_dim, attn_dim, dropout)
        self.projection = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout))
        self.heads = nn.ModuleList([nn.Linear(hidden_size, num_classes) for _ in range(num_heads)])

    def forward(self, inputs, mask, lengths, user_ids, side):
        user_embedding = None
        parts = [inputs]
        if self.user_embedding is not None:
            user_embedding = self.user_embedding(user_ids)
            parts.append(_repeat_side(user_embedding, inputs.size(1)))
        parts.append(_repeat_side(side, inputs.size(1)))
        model_inputs = torch.cat(parts, dim=-1)
        packed = pack_padded_sequence(model_inputs, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        packed_outputs, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=inputs.size(1))
        encoded = self.projection(self.attention(outputs, user_embedding, mask))
        return [head(encoded) for head in self.heads]


class MultiHeadTransformer(nn.Module):
    def __init__(self, input_dim: int, num_users: int, num_heads: int, num_classes: int, d_model: int, nhead: int,
                 num_layers: int, dim_feedforward: int, dropout: float, user_emb_dim: int, side_dim: int,
                 max_sequence_length: int, use_positional_embedding: bool) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, user_emb_dim) if user_emb_dim > 0 else None
        self.input_projection = nn.Linear(input_dim + user_emb_dim + side_dim, d_model)
        self.position_embedding = nn.Embedding(max_sequence_length, d_model) if use_positional_embedding else None
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(d_model, num_classes) for _ in range(num_heads)])

    def forward(self, inputs, mask, lengths, user_ids, side):
        del lengths
        parts = [inputs]
        if self.user_embedding is not None:
            parts.append(_repeat_side(self.user_embedding(user_ids), inputs.size(1)))
        parts.append(_repeat_side(side, inputs.size(1)))
        tokens = self.input_projection(torch.cat(parts, dim=-1))
        if self.position_embedding is not None:
            positions = torch.arange(inputs.size(1), device=inputs.device)
            tokens = tokens + self.position_embedding(positions).unsqueeze(0)
        encoded = self.encoder(tokens, src_key_padding_mask=(mask == 0))
        pooled = _masked_mean(encoded, mask)
        return [head(self.dropout(pooled)) for head in self.heads]




def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_key: str, params: dict[str, Any], *, input_dim: int, num_heads: int, num_classes: int,
                sequence_length: int, side_dim: int) -> nn.Module:
    common = dict(input_dim=input_dim, num_users=1, num_heads=num_heads, num_classes=num_classes, user_emb_dim=0, side_dim=side_dim)
    if model_key == "mlp":
        return MultiHeadMLP(**common, hidden_dims=params["hidden_dims"], dropout=float(params["dropout"]))
    if model_key == "tcn":
        return MultiHeadTCN(**common, channels=params["channels"], kernel_size=int(params["kernel_size"]), dropout=float(params["dropout"]))
    if model_key == "lstm_attention":
        return MultiHeadLSTMAttention(**common, hidden_size=int(params["hidden_size"]), num_layers=int(params["num_layers"]),
                                      attn_dim=int(params["attn_dim"]), dropout=float(params["dropout"]))
    if model_key == "transformer":
        return MultiHeadTransformer(**common, d_model=int(params["d_model"]), nhead=int(params["nhead"]), num_layers=int(params["num_layers"]),
                                    dim_feedforward=int(params["dim_feedforward"]), dropout=float(params["dropout"]),
                                    max_sequence_length=sequence_length, use_positional_embedding=True)
    raise ValueError(f"Unknown model: {model_key}")


def balanced_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = labels.shape[0] / (num_classes * counts[present])
    return weights


def validation_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    labels = list(range(num_classes))
    f1 = [f1_score(y_true[:, h], y_pred[:, h], average="macro", labels=labels, zero_division=0) for h in range(y_true.shape[1])]
    acc = [accuracy_score(y_true[:, h], y_pred[:, h]) for h in range(y_true.shape[1])]
    return {"mean_macro_f1": float(np.mean(f1)), "mean_accuracy": float(np.mean(acc)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true.sum(1), y_pred.sum(1))),
            "mae": float(np.mean(np.abs(y_true.sum(1) - y_pred.sum(1))))}


@dataclass
class ModelRunResult:
    selected_trial_id: int
    selected_epoch: int
    selected_params: dict[str, Any]
    pred_val: np.ndarray
    pred_test: np.ndarray
    proba_val: np.ndarray
    proba_test: np.ndarray
    tuning_rows: list[dict[str, Any]]
    history_rows: list[dict[str, Any]]


def _to_tensors(arrays: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    if set(arrays) != set(ARRAY_KEYS):
        raise ValueError(f"arrays must have keys {ARRAY_KEYS}, got {sorted(arrays)}")
    return {"inputs": torch.as_tensor(arrays["inputs"], dtype=torch.float32, device=device),
            "mask": torch.as_tensor(arrays["mask"], dtype=torch.float32, device=device),
            "lengths": torch.as_tensor(arrays["lengths"], dtype=torch.long, device=device),
            "user_ids": torch.as_tensor(arrays["user_ids"], dtype=torch.long, device=device),
            "side": torch.as_tensor(arrays["side"], dtype=torch.float32, device=device),
            "labels": torch.as_tensor(arrays["labels"], dtype=torch.long, device=device)}


def _batches(t: dict[str, torch.Tensor], batch_size: int, shuffle: bool, generator: torch.Generator | None):
    n = t["labels"].size(0)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    order = order.to(t["labels"].device)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        yield tuple(t[k][idx] for k in ARRAY_KEYS)


def _predict(model: nn.Module, t: dict[str, torch.Tensor], batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """(argmax per head (n, heads), softmax of the first head (n, C))."""
    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for inputs, mask, lengths, user_ids, side, _labels in _batches(t, batch_size, False, None):
            logits = model(inputs, mask, lengths, user_ids, side)
            preds.append(torch.stack([item.argmax(dim=1) for item in logits], dim=1).cpu().numpy())
            probs.append(torch.softmax(logits[0].float(), dim=1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def tune_model(*, model_key: str, train_arrays: dict[str, np.ndarray], val_arrays: dict[str, np.ndarray],
               test_arrays: dict[str, np.ndarray], num_classes: int, sequence_length: int, device: torch.device,
               random_seed: int, max_epochs: int = 40, patience: int = 6, min_delta: float = 1e-4, grad_clip: float = 1.0,
               weight_decay: float = 1e-4, log_prefix: str = "") -> ModelRunResult:
    """Every candidate is trained on train only; the best-val epoch of the best-val candidate predicts test (no refit)."""
    candidates = [dict(item) for item in PARAM_GRIDS[model_key]]
    tr, va, te = (_to_tensors(a, device) for a in (train_arrays, val_arrays, test_arrays))
    y_train, y_val = train_arrays["labels"], val_arrays["labels"]
    num_heads = y_train.shape[1]
    criteria = [nn.CrossEntropyLoss(weight=torch.tensor(balanced_class_weights(y_train[:, h], num_classes), dtype=torch.float32,
                                                        device=device)) for h in range(num_heads)]
    tuning_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    best_run: dict[str, Any] | None = None
    build = lambda params: build_model(model_key, params, input_dim=int(train_arrays["inputs"].shape[2]),  # noqa: E731
                                       num_heads=num_heads, num_classes=num_classes, sequence_length=sequence_length,
                                       side_dim=int(train_arrays["side"].shape[1]))

    for trial_id, params in enumerate(candidates):
        set_seed(random_seed)
        batch_size = int(params["batch_size"])
        generator = torch.Generator().manual_seed(random_seed)
        model = build(params).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]), weight_decay=weight_decay)
        best_trial: dict[str, Any] | None = None
        stale_epochs = 0
        epoch = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            total_loss, total_rows = 0.0, 0
            for inputs, mask, lengths, user_ids, side, labels in _batches(tr, batch_size, True, generator):
                logits = model(inputs, mask, lengths, user_ids, side)
                loss = sum(criteria[index](logits[index], labels[:, index]) for index in range(num_heads))
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * inputs.size(0)
                total_rows += inputs.size(0)
            pred_val = _predict(model, va, 1024)[0]
            metrics = validation_metrics(y_val, pred_val, num_classes)
            history_rows.append({"trial_id": trial_id, "epoch": epoch, "train_loss": total_loss / max(total_rows, 1),
                                 **{f"val_{k}": v for k, v in metrics.items()}})
            better = best_trial is None
            if best_trial is not None:
                delta = metrics["mean_macro_f1"] - best_trial["metrics"]["mean_macro_f1"]
                better = delta > min_delta or (abs(delta) <= min_delta and metrics["mean_accuracy"] > best_trial["metrics"]["mean_accuracy"])
            if better:
                best_trial = {"epoch": epoch, "metrics": metrics,
                              "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                              "pred_val": pred_val.copy()}
                stale_epochs = 0
            else:
                stale_epochs += 1
            print(f"[TRAIN]{log_prefix} model={model_key} trial={trial_id + 1}/{len(candidates)} epoch={epoch}/{max_epochs} "
                  f"loss={total_loss / max(total_rows, 1):.4f} val_macro_f1={metrics['mean_macro_f1']:.4f} "
                  f"val_mae={metrics['mae']:.3f} stale={stale_epochs}", flush=True)
            if patience > 0 and stale_epochs >= patience:
                break
        assert best_trial is not None
        tuning_rows.append({"trial_id": trial_id, "selected_epoch": best_trial["epoch"], "trained_epochs": epoch,
                            **{f"val_{k}": v for k, v in best_trial["metrics"].items()}, "params": json.dumps(params, sort_keys=True)})
        key = (best_trial["metrics"]["mean_macro_f1"], best_trial["metrics"]["mean_accuracy"])
        if best_run is None or key > best_run["key"]:
            best_run = {"key": key, "trial_id": trial_id, "params": dict(params), **copy.deepcopy(best_trial)}
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert best_run is not None
    model = build(best_run["params"]).to(device)
    model.load_state_dict({key: value.to(device) for key, value in best_run["state_dict"].items()})
    pred_val, proba_val = _predict(model, va, 1024)
    pred_test, proba_test = _predict(model, te, 1024)
    if not np.array_equal(pred_val, best_run["pred_val"]):
        raise RuntimeError("reloaded checkpoint does not reproduce the selected validation predictions")
    return ModelRunResult(selected_trial_id=int(best_run["trial_id"]), selected_epoch=int(best_run["epoch"]),
                          selected_params=dict(best_run["params"]), pred_val=pred_val, pred_test=pred_test,
                          proba_val=proba_val, proba_test=proba_test, tuning_rows=tuning_rows, history_rows=history_rows)
