"""Train / run baselines on one dataset. Results: results/<ds>/<model>/seed<seed>/ (phqbench.baselines.common).

    python -m phqbench.run --dataset globem --models ml,dl --seeds 42,43,44 --device cuda
    python -m phqbench.run --dataset ces --models chikersal2021 --n-jobs 16
    python -m phqbench.run --dataset ces --models llm --llm-model deepseek-v4.1-flash-1017      # needs .env

--models: comma list of model names or groups
  ml   logistic_regression, decision_tree, random_forest, svm, xgboost, lightgbm, wang2018, saeb2015, chikersal2021
  dl   mlp, tcn, lstm_attention, transformer, globem_erm, globem_reorder, chase2026_patchtst, chase2026_patchtst_dist
  llm  healthllm, englhardt2024, dycon2026 (API; seed 42)
Liu 2023 and TimeSRL train an LLM on a GPU: see phqbench/baselines/liu_pt.py and timesrl.py.
"""
from __future__ import annotations

import argparse

from phqbench.config import DATASETS


def main(argv=None) -> int:
    from phqbench.baselines import standard, sota_dl, sota_ml
    groups = {"ml": list(standard.ML_MODELS.values()) + list(sota_ml.MODELS),
              "dl": list(standard.DL_MODELS) + list(sota_dl.MODELS), "llm": ["healthllm", "englhardt2024", "dycon2026"]}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--seeds", default=None, help="default 42,43,44 (LLMs: 42)")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--llm-model", default="deepseek-v4.1-flash-1017")
    ap.add_argument("--workers", type=int, default=16, help="parallel API requests")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    models = list(dict.fromkeys(m for tok in a.models.split(",") for m in groups.get(tok.strip(), [tok.strip()])))
    known = {m for g in groups.values() for m in g}
    if unknown := [m for m in models if m not in known]:
        raise SystemExit(f"unknown models {unknown}; expected {sorted(known)} or {list(groups)}")
    from phqbench.inputs import Inputs
    st = Inputs(a.dataset)
    print(f"[PLAN] {a.dataset} windows={st.counts()} classes={st.nc} models={models}", flush=True)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    std = [m for m in models if m in standard.MODELS]
    if std:
        standard.run(st, std, seeds or [42, 43, 44], a.n_jobs, a.device, a.overwrite)
    if ml := [m for m in models if m in sota_ml.MODELS]:
        sota_ml.run(st, ml, seeds or [42, 43, 44], a.n_jobs, a.overwrite)
    if dl := [m for m in models if m in sota_dl.MODELS]:
        sota_dl.run(st, dl, seeds or [42, 43, 44], a.device, a.n_jobs, a.overwrite)
    if llm_models := [m for m in models if m in groups["llm"]]:
        from phqbench.baselines import llm
        llm.MODEL = a.llm_model
        llm.run(st, llm_models, seeds or [42], a.workers, a.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
