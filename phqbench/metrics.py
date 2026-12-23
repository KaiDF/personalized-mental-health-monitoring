"""Metrics and readouts.

Selection metric (val): item_metrics on the integer score (macro-F1 over all score classes, balanced accuracy, accuracy).
Readouts of a model with a distribution P over the scores:
  argmax   the score with the highest probability;
  risk10   10% validation false-alarm budget: on P(y >= T), the onset threshold (windows with a < T) and the recovery
           threshold (a >= T) are each set so that at most 10% of the val negatives raise an alarm; the test score is
           then the one with the smallest expected absolute error inside the decided side of T.
Paper metrics of one run (scores): MAE, exact accuracy, Macro-F1 over all scores, Change-F1 (macro-F1 of the direction
sign(y - a) in {down, same, up}), deterioration recall and F1 (deterioration: a < T <= y; alarm: a < T <= prediction).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

COLS = ["mae", "acc", "f1_all", "change_f1", "deter_recall", "deter_f1"]


def item_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    labels = list(range(num_classes))
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "mae": float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))}


# --- risk10 readout ---------------------------------------------------------------------------------------------------
def upper_threshold(negative_scores, budget):
    """Smallest conservative score cutoff with empirical FPR <= budget; ties stay together."""
    x = np.asarray(negative_scores, float)
    if not len(x):
        return 1.0000001
    allowed = int(np.floor(budget * len(x) + 1e-10))
    if allowed >= len(x):
        return 0.
    return float(np.nextafter(np.sort(x)[::-1][allowed], np.inf))


def select_thresholds(p_val, y_val, a_val, budget, thr):
    score = np.asarray(p_val, float)[:, thr:].sum(1)
    onset_neg = (a_val < thr) & (y_val < thr)
    recovery_neg = (a_val >= thr) & (y_val >= thr)
    return dict(onset=upper_threshold(score[onset_neg], budget), recovery=upper_threshold((1 - score)[recovery_neg], budget))


def risk_decode(p, a, cfg, thr):
    """Decide the side of the threshold, then minimise the expected absolute error inside it."""
    p = np.asarray(p, float)
    score = p[:, thr:].sum(1)
    positive = np.where(a < thr, score >= cfg["onset"], ~((1 - score) >= cfg["recovery"]))
    v = np.arange(p.shape[1])
    cost = p @ np.abs(v[:, None] - v[None, :])
    allowed = (v[None, :] >= thr) == positive[:, None]
    return np.where(allowed, cost, np.inf).argmin(1).astype(np.int8)


def risk10(p_val, y_val, a_val, p_test, a_test, thr, budget=0.10):
    return risk_decode(p_test, a_test, select_thresholds(p_val, y_val, a_val, budget, thr), thr).astype(int)


# --- paper metrics ----------------------------------------------------------------------------------------------------
def parts(y, a, h, T, K):
    """Per-window additive parts; every column is a function of their sums."""
    det, alarm = (a < T) & (y >= T), (a < T) & (h >= T)
    e = np.abs(h - y)
    yt, yp = np.eye(K)[y], np.eye(K)[h]
    ct, cp = np.eye(3)[np.sign(y - a) + 1], np.eye(3)[np.sign(h - a) + 1]
    base = np.stack([np.ones_like(e), e, e == 0, det, det & alarm, alarm], 1)
    return np.concatenate([base, yt * yp, yp, yt, ct * cp, cp, ct], 1).astype(float)


def seed_cols(S, K):
    n, e, e0, det, tp, alarm = (S[..., i] for i in range(6))
    o = 6
    tpk, pk, tk = S[..., o:o + K], S[..., o + K:o + 2 * K], S[..., o + 2 * K:o + 3 * K]
    o += 3 * K
    tp3, p3, t3 = S[..., o:o + 3], S[..., o + 3:o + 6], S[..., o + 6:o + 9]
    with np.errstate(invalid="ignore", divide="ignore"):
        f1k = np.where(pk + tk > 0, 2 * tpk / (pk + tk), 0.)                          # class absent in both: 0
        f13 = np.where(tp3 > 0, 2 * tp3 / (p3 + t3), 0.)                                # P + R == 0: 0
        return {"mae": e / n, "acc": e0 / n, "f1_all": f1k.mean(-1), "change_f1": f13.mean(-1),
                "deter_recall": tp / det, "precision": np.where(alarm > 0, tp / alarm, np.nan)}


def scores(y, a, h, T, K) -> dict[str, float]:
    """The six columns of one run (y, a, h integer arrays; T threshold; K number of score classes)."""
    c = seed_cols(parts(y, a, h, T, K).sum(0), K)
    R, P = c["deter_recall"], c.pop("precision")
    c["deter_f1"] = 2 * R * P / (R + P) if np.isfinite(P) and P > 0 and R > 0 else 0.
    return {m: float(c[m]) for m in COLS}


def false_alarm_rate(y, a, h, T) -> float:
    """Share of the windows with a < T and y < T that are predicted >= T."""
    neg = (a < T) & (y < T)
    return float((h[neg] >= T).mean())
