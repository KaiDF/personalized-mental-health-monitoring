"""The ten standard baselines: LR, DT, RF, SVM, XGBoost, LightGBM (input: weekly sensor means + history) and MLP, TCN,
LSTM-Attention, Transformer (input: daily sensors + history as a side vector). One classifier over all scores, balanced
class weights, train-only fit, val selection (phqbench.models). The score distribution of the selected model is saved
(SVM: Platt scaling refit of the selected parameters; its argmax prediction stays the plain SVM's).
"""
from __future__ import annotations

import time

import numpy as np

from phqbench.baselines import common as C
from phqbench.inputs import Inputs
from phqbench.models import ml as ML

ML_MODELS = {"lr": "logistic_regression", "dt": "decision_tree", "rf": "random_forest", "svm": "svm", "xgb": "xgboost", "lgbm": "lightgbm"}
DL_MODELS = ("mlp", "tcn", "lstm_attention", "transformer")
MODELS = list(ML_MODELS.values()) + list(DL_MODELS)


def run_ml(st: Inputs, model: str, seed: int, x: dict, n_jobs: int, overwrite: bool) -> None:
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    t0 = time.time()
    est, params, trials = ML.tune_target(model, x["train"], st.y["train"], x["val"], st.y["val"], num_classes=st.nc,
                                         random_seed=seed, class_weight=True, n_jobs=n_jobs)
    pred = {s: np.asarray(est.predict(x[s]), np.int64) for s in ("val", "test")}
    pest = ML.refit_with_proba(model, est, params, x["train"], st.y["train"], num_classes=st.nc, random_seed=seed,
                               class_weight=True, n_jobs=n_jobs)
    proba = {s: ML.proba_matrix(pest, x[s], st.nc) for s in ("val", "test")}
    if model != "svm":
        assert all(np.array_equal(proba[s].argmax(1), pred[s]) for s in pred), "argmax of the distribution != prediction"
    C.write(st, mdir, model=model, seed=seed, pred=pred, proba=proba, tuning=trials, t0=t0, params=params,
            notes="train-only fit; val selects (macro-F1, balanced accuracy, accuracy); the selected estimator predicts test",
            feature_width=int(x["train"].shape[1]))


def run_dl(st: Inputs, model: str, seed: int, arrays: dict, device: str | None, overwrite: bool) -> None:
    import torch
    from phqbench.models import dl as DL
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    t0 = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    DL.set_seed(seed)
    r = DL.tune_model(model_key=model, train_arrays=arrays["train"], val_arrays=arrays["val"], test_arrays=arrays["test"],
                      num_classes=st.nc, sequence_length=int(arrays["train"]["inputs"].shape[1]), device=dev, random_seed=seed,
                      log_prefix=f" {st.ds}")
    import pandas as pd
    pd.DataFrame(r.history_rows).to_csv(mdir / "train_history.csv", index=False)
    C.write(st, mdir, model=model, seed=seed, pred={"val": r.pred_val[:, 0], "test": r.pred_test[:, 0]},
            proba={"val": r.proba_val, "test": r.proba_test}, tuning=r.tuning_rows, t0=t0,
            params={**r.selected_params, "trial_id": r.selected_trial_id, "epoch": r.selected_epoch},
            notes="train-only fit; val selects the candidate and its epoch (macro-F1); that checkpoint predicts test",
            device=str(dev))


def run(st: Inputs, models: list[str], seeds: list[int], n_jobs: int, device: str | None, overwrite: bool) -> None:
    x = arrays = None
    for seed in seeds:
        for m in models:
            if m in DL_MODELS:
                arrays = arrays if arrays is not None else st.dl_arrays()
                run_dl(st, m, seed, arrays, device, overwrite)
            else:
                x = x if x is not None else st.ml_x()
                run_ml(st, m, seed, x, n_jobs, overwrite)
