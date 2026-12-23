"""Test-set table of every finished run of a dataset: the six paper metrics under three readouts.

    python -m phqbench.evaluate --dataset globem          # -> results/tables/<ds>.csv

readout (phqbench.metrics):
  risk10  models with a score distribution: 10% validation false-alarm budget; otherwise their own prediction
  argmax  models with a score distribution: the most probable score; otherwise their own prediction
LLMs and the PatchTST regressor are always read out by their own (native) prediction. A row is the mean over the
seeds found (column `seeds`); `fpr` is the test false-alarm rate (a < T and y < T, predicted >= T). The persistence
row predicts the anchor score.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from phqbench.config import DATASETS, RESULTS, num_classes, threshold
from phqbench.metrics import COLS, false_alarm_rate, risk10, scores

NATIVE = ("chase2026_patchtst", "healthllm", "englhardt2024", "dycon2026", "liu2023", "timesrl")


def readout(d, how: str, T: int) -> np.ndarray:
    val, test = (pd.read_csv(d / f"pred_{s}.csv", dtype={"window_id": str}) for s in ("val", "test"))
    model = d.parent.name.split("-")[0]
    if model in NATIVE or not (d / "proba_test.npy").exists() or how == "native":
        return test.y_pred.to_numpy()
    P = {s: np.load(d / f"proba_{s}.npy").astype(float) for s in ("val", "test")}
    P = {s: v / v.sum(1, keepdims=True) for s, v in P.items()}
    if how == "argmax":
        return P["test"].argmax(1)
    return risk10(P["val"], val.y_true.to_numpy(), val.a.to_numpy(), P["test"], test.a.to_numpy(), T)


def table(ds: str) -> pd.DataFrame:
    T, K, rows = threshold(ds), num_classes(ds), []
    for mdir in sorted(p for p in (RESULTS / ds).iterdir() if p.is_dir()):
        runs = sorted(r for r in mdir.glob("seed*") if (r / "pred_test.csv").exists())
        if not runs:
            continue
        for how in ("risk10", "argmax"):
            sc, fpr = [], []
            for r in runs:
                test = pd.read_csv(r / "pred_test.csv")
                y, a, h = test.y_true.to_numpy(), test.a.to_numpy(), readout(r, how, T).astype(int)
                sc.append(scores(y, a, h, T, K))
                fpr.append(false_alarm_rate(y, a, h, T))
            rows.append({"readout": how, "model": mdir.name, **pd.DataFrame(sc).mean().to_dict(), "fpr": float(np.mean(fpr)),
                         "seeds": len(runs)})
    if rows:
        test = pd.read_csv(runs[-1] / "pred_test.csv")
        y, a = test.y_true.to_numpy(), test.a.to_numpy()
        for how in ("risk10", "argmax"):
            rows.append({"readout": how, "model": "persistence", **scores(y, a, a, T, K), "fpr": false_alarm_rate(y, a, a, T), "seeds": 1})
    out = pd.DataFrame(rows, columns=["readout", "model", *COLS, "fpr", "seeds"])
    for c in ("acc", "deter_recall", "fpr"):
        out[c] *= 100                                                    # percent
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    a = ap.parse_args(argv)
    t = table(a.dataset)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    t.to_csv(RESULTS / "tables" / f"{a.dataset}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
