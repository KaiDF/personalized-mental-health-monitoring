"""Run directories, val selection and the output files shared by all baselines.

results/<ds>/<model>/seed<seed>/
  pred_val.csv, pred_test.csv   window_id, uid, eval_day, y_true, y_pred (integer score), a (anchor score)
  proba_val.npy, proba_test.npy (n, max + 1) score distribution, for models that have one
  tuning.csv                    the val score of every candidate / epoch
  summary.json                  selected configuration, val / test metrics, notes
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from phqbench.config import RESULTS
from phqbench.inputs import Inputs
from phqbench.metrics import item_metrics


def versions() -> dict[str, str | None]:
    out = {}
    for name in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "torch", "transformers"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def run_dir(st: Inputs, model: str, seed: int, overwrite: bool = False, root: Path | None = None) -> Path | None:
    d = (root or RESULTS) / st.ds / model / f"seed{seed}"
    if (d / "summary.json").exists() and not overwrite:
        print(f"[SKIP] {d}: exists", flush=True)
        return None
    d.mkdir(parents=True, exist_ok=True)
    return d


def to_score(z: np.ndarray, nc: int, offset: float = 0.0) -> np.ndarray:
    """Continuous output -> integer score: round(z + offset) clipped to 0..nc-1 (offset selected on val)."""
    return np.clip(np.rint(np.asarray(z, float) + offset), 0, nc - 1).astype(np.int64)


def select(cands: list[dict], y_val: np.ndarray, nc: int) -> tuple[dict, list[dict]]:
    """cands: dicts with params, val, test (int predictions) and optionally proba_val / proba_test. Returns the best by
    val (macro-F1, balanced accuracy, accuracy) and the tuning rows."""
    rows, best = [], None
    for i, c in enumerate(cands):
        m = item_metrics(y_val, c["val"], nc)
        rows.append({"trial_id": i, **{f"val_{k}": v for k, v in m.items()}, "params": json.dumps(c["params"], sort_keys=True, default=str)})
        key = (m["macro_f1"], m["balanced_accuracy"], m["accuracy"])
        if best is None or key > best[0]:
            best = (key, c)
    return best[1], rows


def write(st: Inputs, mdir: Path, *, model: str, seed: int, pred: dict, tuning: list[dict], t0: float, params, notes: str = "",
          proba: dict | None = None, **info) -> None:
    """pred / proba: {"val": ..., "test": ...}."""
    metrics = {}
    for s in ("val", "test"):
        h = np.asarray(pred[s], np.int64).ravel()
        if len(h) != len(st.y[s]) or h.min() < 0 or h.max() >= st.nc:
            raise SystemExit(f"{model}: {s} predictions outside 0..{st.nc - 1} or of the wrong length")
        p = st.parts[s]
        pd.DataFrame({"window_id": p.window_id, "uid": p.uid, "eval_day": p.eval_day, "y_true": st.y[s], "y_pred": h,
                      "a": st.a[s]}).to_csv(mdir / f"pred_{s}.csv", index=False)
        metrics[s] = item_metrics(st.y[s], h, st.nc)
        if proba is not None:
            q = np.asarray(proba[s], np.float64)
            assert q.shape == (len(h), st.nc) and np.allclose(q.sum(1), 1, atol=1e-4), (model, s, q.shape)
            np.save(mdir / f"proba_{s}.npy", q.astype(np.float32))
    pd.DataFrame(tuning).to_csv(mdir / "tuning.csv", index=False)
    summary = {"dataset": st.ds, "model": model, "seed": seed, "selected": params, "val": metrics["val"], "test": metrics["test"],
               "n": st.counts(), "notes": notes, "versions": versions(), "fit_seconds": round(time.time() - t0, 1), **info}
    (mdir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    v, t = metrics["val"], metrics["test"]
    print(f"[DONE] {st.ds} {model} seed{seed} val F1={v['macro_f1']:.4f} MAE={v['mae']:.3f} | test F1={t['macro_f1']:.4f} "
          f"MAE={t['mae']:.3f} | {summary['fit_seconds']}s -> {mdir}", flush=True)
