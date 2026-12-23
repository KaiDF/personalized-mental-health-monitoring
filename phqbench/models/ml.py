"""The six standard ML baselines (LR, DT, RF, SVM, XGBoost, LightGBM): models, grids and the val-based selection.

Every grid candidate is fitted on train with balanced class weights; the best val candidate by (macro-F1, balanced
accuracy, accuracy) is kept; no train+val refit. XGBoost uses multi:softprob so that predict_proba works.
"""
from __future__ import annotations

import inspect
import json
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from phqbench.metrics import item_metrics

MODEL_KEYS = {"lr": "logistic_regression", "dt": "decision_tree", "rf": "random_forest",
              "svm": "svm", "xgb": "xgboost", "lgbm": "lightgbm"}

PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "logistic_regression": [{"C": c, "max_iter": 2000} for c in (0.1, 1.0, 3.0, 10.0)],
    "decision_tree": [
        {"max_depth": 3, "min_samples_split": 5, "min_samples_leaf": 5, "max_features": "sqrt", "criterion": "gini"},
        {"max_depth": 5, "min_samples_split": 10, "min_samples_leaf": 10, "max_features": "sqrt", "criterion": "gini"},
        {"max_depth": 7, "min_samples_split": 15, "min_samples_leaf": 15, "max_features": "sqrt", "criterion": "gini"},
        {"max_depth": 9, "min_samples_split": 20, "min_samples_leaf": 20, "max_features": "sqrt", "criterion": "entropy"},
    ],
    "random_forest": [
        {"n_estimators": 200, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 300, "max_depth": 15, "min_samples_split": 10, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"n_estimators": 400, "max_depth": 20, "min_samples_split": 15, "min_samples_leaf": 10, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 25, "min_samples_split": 20, "min_samples_leaf": 15, "max_features": "sqrt"},
    ],
    "svm": [*[{"kernel": "linear", "C": c} for c in (0.1, 1.0)],
            *[{"kernel": "rbf", "C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.1)]],
    "xgboost": [
        {"learning_rate": 0.01, "max_depth": 4, "n_estimators": 100, "reg_alpha": 0.0, "reg_lambda": 1.0,
         "min_child_weight": 1, "gamma": 1.0, "subsample": 0.8, "colsample_bytree": 0.8},
        {"learning_rate": 0.05, "max_depth": 8, "n_estimators": 200, "reg_alpha": 1.5, "reg_lambda": 1.0,
         "min_child_weight": 5, "gamma": 0.7, "subsample": 0.7, "colsample_bytree": 0.7},
        {"learning_rate": 0.1, "max_depth": 6, "n_estimators": 300, "reg_alpha": 1.5, "reg_lambda": 1.5,
         "min_child_weight": 9, "gamma": 5.0, "subsample": 1.0, "colsample_bytree": 1.0},
    ],
    "lightgbm": [
        {"learning_rate": 0.01, "max_depth": 6, "n_estimators": 150, "reg_alpha": 0.0, "reg_lambda": 0.1, "num_leaves": 23,
         "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8},
        {"learning_rate": 0.05, "max_depth": 10, "n_estimators": 250, "reg_alpha": 0.1, "reg_lambda": 0.5, "num_leaves": 45,
         "min_child_weight": 5, "subsample": 0.7, "colsample_bytree": 0.7},
        {"learning_rate": 0.1, "max_depth": 15, "n_estimators": 350, "reg_alpha": 1.0, "reg_lambda": 1.0, "num_leaves": 87,
         "min_child_weight": 10, "subsample": 1.0, "colsample_bytree": 1.0},
    ],
}


def build_model(model_name: str, params: dict[str, Any], *, num_classes: int, random_seed: int, class_weight: bool,
                n_jobs: int, probability: bool = False) -> Any:
    weight = "balanced" if class_weight else None
    if model_name == "logistic_regression":
        reg = {"l1_ratio": 0.0} if inspect.signature(LogisticRegression).parameters["penalty"].default == "deprecated" else {"penalty": "l2"}
        return LogisticRegression(solver="lbfgs", class_weight=weight, random_state=random_seed, **reg, **params)
    if model_name == "decision_tree":
        return DecisionTreeClassifier(class_weight=weight, random_state=random_seed, **params)
    if model_name == "random_forest":
        return RandomForestClassifier(class_weight=weight, random_state=random_seed, n_jobs=n_jobs, **params)
    if model_name == "svm":
        return SVC(class_weight=weight, decision_function_shape="ovr", probability=probability, random_state=random_seed,
                   cache_size=4096, **params)
    if model_name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", num_class=num_classes, eval_metric="mlogloss", random_state=random_seed,
                             n_jobs=n_jobs, verbosity=0, **params)
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="multiclass", num_class=num_classes, class_weight=weight, random_state=random_seed,
                              n_jobs=n_jobs, metric="multi_logloss", verbosity=-1, **params)
    raise ValueError(model_name)


def fit_kwargs(model_name: str, labels: np.ndarray, class_weight: bool) -> dict[str, Any]:
    if model_name == "xgboost" and class_weight:
        return {"sample_weight": np.asarray(compute_sample_weight(class_weight="balanced", y=labels), dtype=np.float32)}
    return {}


def tune_target(model_name: str, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, *,
                num_classes: int, random_seed: int, class_weight: bool, n_jobs: int, max_candidates: int | None = None,
                trial_info: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    candidates = PARAM_GRIDS[model_name][:max_candidates] if max_candidates else PARAM_GRIDS[model_name]
    best, trials = None, []
    for trial_id, params in enumerate(candidates):
        est = build_model(model_name, params, num_classes=num_classes, random_seed=random_seed, class_weight=class_weight, n_jobs=n_jobs)
        est.fit(x_train, y_train, **fit_kwargs(model_name, y_train, class_weight))
        scores = item_metrics(y_val, np.asarray(est.predict(x_val), dtype=np.int64), num_classes)
        trials.append({**(trial_info or {}), "trial_id": trial_id,
                       **{f"val_{k}": v for k, v in scores.items()}, "params": json.dumps(params, sort_keys=True)})
        key = (scores["macro_f1"], scores["balanced_accuracy"], scores["accuracy"])
        if best is None or key > best[0]:
            best = (key, est, dict(params))
    return best[1], best[2], trials


def refit_with_proba(model_name: str, est: Any, params: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray, *,
                     num_classes: int, random_seed: int, class_weight: bool, n_jobs: int) -> Any:
    """SVM is selected without Platt scaling; the probability rule refits the selected params once with it."""
    if model_name != "svm":
        return est
    est = build_model(model_name, params, num_classes=num_classes, random_seed=random_seed, class_weight=class_weight,
                      n_jobs=n_jobs, probability=True)
    return est.fit(x_train, y_train)


def proba_matrix(est: Any, x: np.ndarray, num_classes: int) -> np.ndarray:
    p = np.asarray(est.predict_proba(x), dtype=np.float64)
    out = np.zeros((len(x), num_classes), dtype=np.float64)
    out[:, np.asarray(getattr(est, "classes_", np.arange(num_classes)), dtype=int)] = p
    return out / out.sum(axis=1, keepdims=True)
