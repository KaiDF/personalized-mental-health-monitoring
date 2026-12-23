"""SOTA ML baselines: Wang 2018, Saeb 2015, Chikersal 2021, re-implemented after the GLOBEM platform
(github.com/UW-EXP/GLOBEM, algorithm/ml_{wang,saeb,chikersal}.py + config/ml_*.yaml).

  wang2018       per feature: mean, std, slope over the 28 days -> L1 logistic regression (saga), C in 2^-15..2^15
  saeb2015       per feature: mean over the 28 days -> elastic-net logistic regression (saga), l1_ratio x C grid
  chikersal2021  weekday / weekend weekly means over the 28 days: mean (all, half 1, half 2) and slope (all, half 1,
                 half 2, before / after the breakpoint) per feature; per sensor type two-stage randomized-logistic-
                 regression feature selection, a per-type LR / GB model, AdaBoost(GB(50)) stacked on their in-sample
                 probabilities
  GLOBEM preprocessing (ml_basic.prep_data_repo), fit on train: drop features with NaN share >= th, drop train rows
  with >= 50% NaN, RobustScaler(5, 95, unit_variance), train-mean impute, then 0.
Adaptations to the shared setting: one classifier over all scores with balanced class weights (the code is binary);
candidates fit on train, selected on val macro-F1 (the code: 5-fold group CV on train); the history vector is appended
to the model input (Chikersal: as its own feature group). The GLOBEM yaml feature lists are mapped to each dataset's
daily variables (None = not available there); a method whose filter keeps no sensor column runs on the history alone.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_sample_weight

from phqbench.baselines import common as C
from phqbench.inputs import Inputs

SPLITS = ("train", "val", "test")
MODELS = ("wang2018", "saeb2015", "chikersal2021")

WANG = {   # config/ml_wang.yaml
    "globem": {"sumdurationinbedmain": "f_slp:fitbit_sleep_summary_rapids_avgdurationasleepmain:allday",
               "firstbedtimemain": "f_slp:fitbit_sleep_summary_rapids_firstbedtimemain:allday",
               "firstwaketimemain": "f_slp:fitbit_sleep_summary_rapids_lastwaketimemain:allday",
               "sumdurationsedentarybout": None,
               "sumdurationunlock": "f_screen:phone_screen_rapids_sumdurationunlock:allday",
               "sumdurationunlock_locmap_study": None,
               "sumdurationunlock_locmap_living": "f_screen:phone_screen_rapids_sumdurationunlock_locmap_home:allday",
               "numberofsignificantplaces": None,
               "barnett_hometime": "f_loc:phone_locations_doryab_timeathome:allday",
               "locmap_duration_in_locmap_study": "f_loc:phone_locations_locmap_percent_in_locmap_study:allday"},
    "ces": {"sumdurationinbedmain": "sleep_duration", "firstbedtimemain": "sleep_start", "firstwaketimemain": "sleep_end",
            "sumdurationsedentarybout": "act_still_ep_0", "sumdurationunlock": None,
            "sumdurationunlock_locmap_study": None, "sumdurationunlock_locmap_living": None,
            "numberofsignificantplaces": None, "barnett_hometime": "loc_self_dorm_dur",
            "locmap_duration_in_locmap_study": "loc_study_dur"},
}
SAEB = {   # config/ml_saeb.yaml
    "globem": {"loglocationvariance": None, "numberofsignificantplaces": None, "locationentropy": None,
               "normalizedlocationentropy": "f_loc:phone_locations_doryab_normalizedlocationentropy:allday",
               "barnett_hometime": "f_loc:phone_locations_doryab_timeathome:allday", "barnett_circdnrtn": None,
               "movingtostaticratio": "f_loc:phone_locations_doryab_movingtostaticratio:allday",
               "barnett_disttravelled": "f_loc:phone_locations_doryab_totaldistance:allday",
               "sumdurationunlock": "f_screen:phone_screen_rapids_sumdurationunlock:allday",
               "countepisodeunlock": "f_screen:phone_screen_rapids_countepisodeunlock:allday"},
    "ces": {"loglocationvariance": None, "numberofsignificantplaces": None, "locationentropy": None,
            "normalizedlocationentropy": None, "barnett_hometime": "loc_self_dorm_dur", "barnett_circdnrtn": None,
            "movingtostaticratio": None, "barnett_disttravelled": None,
            "sumdurationunlock": None, "countepisodeunlock": None},
}
WANG["corona_health"] = {   # Android app usage only: last / first app use as bed / wake time, longest inactivity as time in bed
    "sumdurationinbedmain": "sleep_h", "firstbedtimemain": "last_use_h", "firstwaketimemain": "first_use_h",
    "sumdurationsedentarybout": None, "sumdurationunlock": "use_h", "sumdurationunlock_locmap_study": None,
    "sumdurationunlock_locmap_living": None, "numberofsignificantplaces": None, "barnett_hometime": None,
    "locmap_duration_in_locmap_study": None}
SAEB["corona_health"] = {"loglocationvariance": None, "numberofsignificantplaces": None, "locationentropy": None,
                         "normalizedlocationentropy": None, "barnett_hometime": None, "barnett_circdnrtn": None,
                         "movingtostaticratio": None, "barnett_disttravelled": None, "sumdurationunlock": "use_h",
                         "countepisodeunlock": None}
CORONA_GROUPS = {"unlock": ["act_h", "use_h", "apps_h", "n_apps", "first_use_h", "last_use_h"], "sleep": ["sleep_h"]}
FILTER_TH = {"wang2018": 0.7, "saeb2015": 0.9, "chikersal2021": 0.5}      # empty_feature_filtering_th of the yaml files


def sensor_type(ds: str, col: str) -> str:
    """Chikersal's per-sensor groups: GLOBEM f_loc / f_screen / f_slp / f_steps; CES the phone sensor families;
    Corona Health phone use / sleep proxy."""
    if ds == "globem":
        return col.split(":")[0]
    if ds == "corona_health":
        return next(g for g, cols in CORONA_GROUPS.items() if col in cols)
    for t, keys in (("unlock", ("unlock",)), ("convo", ("audio", "convo", "call")), ("sleep", ("sleep",)),
                    ("activity", ("act_",)), ("location", ("_dur",))):
        if any(k in col for k in keys):
            return t
    raise ValueError(col)



def ols_slope(x: np.ndarray, y: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Closed-form OLS slope along the last axis on the finite points (ml_wang.get_slope, eps 1e-7 there;
    ml_chikersal.calc_beta, NaN when the denominator is 0). NaN when no point."""
    m = np.isfinite(y) & np.isfinite(x)
    n = m.sum(-1)
    xs, ys = np.where(m, x, 0.0), np.where(m, y, 0.0)
    den = n * (xs * xs).sum(-1) - xs.sum(-1) ** 2 + eps
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (n * (xs * ys).sum(-1) - xs.sum(-1) * ys.sum(-1)) / den
    return np.where((n > 0) & (den != 0), b, np.nan)


def globem_prep(feats: dict[str, np.ndarray], th: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """ml_basic.prep_data_repo, fitted on train: column filter (NaN share < th), RobustScaler(5, 95, unit_variance),
    train-mean impute then 0. Returns the features and the train-row mask (rows with < 50% NaN, train only).
    No column passes the filter (Corona Health: sensors on few windows): no features, every train row kept."""
    tr = feats["train"]
    keep = np.isnan(tr).sum(0) < tr.shape[0] * th
    if not keep.any():
        return {s: np.zeros((len(v), 0)) for s, v in feats.items()}, np.ones(len(tr), bool)
    rows = np.isnan(tr[:, keep]).sum(1) < keep.sum() / 2
    sc = RobustScaler(quantile_range=(5, 95), unit_variance=True).fit(tr[rows][:, keep])
    z = {s: sc.transform(v[:, keep]) for s, v in feats.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nan_to_num(np.nanmean(z["train"][rows], 0))
    return {s: np.where(np.isnan(v), mu, v) for s, v in z.items()}, rows


def proba(est, x: np.ndarray, nc: int) -> np.ndarray:
    p = np.zeros((len(x), nc))
    p[:, est.classes_] = est.predict_proba(x)
    return p


def fit_predict(est, x: dict, y: np.ndarray, rows: np.ndarray, nc: int, weighted_fit: bool = False) -> dict:
    """Fit on the train rows; integer predictions and the probabilities over all scores."""
    kw = {"sample_weight": compute_sample_weight("balanced", y[rows])} if weighted_fit else {}
    est.fit(x["train"][rows], y[rows], **kw)
    out = {}
    for s in ("val", "test"):
        p = proba(est, x[s], nc)
        out[s], out[f"proba_{s}"] = est.classes_[p[:, est.classes_].argmax(1)], p
    return out


def window_feats(st: Inputs, mapping: dict, stats: tuple[str, ...]) -> tuple[dict, list[str]]:
    cols = [c for c in mapping.values() if c]
    idx = [st.feature_cols.index(c) for c in cols]
    out = {}
    for s in SPLITS:
        x = st.raw_days[s][:, :, idx].transpose(0, 2, 1)                              # (n, F, days)
        days = x.shape[-1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            parts = {"mean": np.nanmean(x, -1), "std": np.nanstd(x, -1, ddof=1),
                     "slope": ols_slope(np.broadcast_to(np.arange(days, dtype=float), x.shape), x, eps=1e-7)}
        out[s] = np.hstack([parts[k] for k in stats])
    return out, [k for k, v in mapping.items() if v is None]


def write(st, mdir, model, seed, best, tuning, t0, notes, **info):
    C.write(st, mdir, model=model, seed=seed, pred={s: best[s] for s in ("val", "test")},
            proba={s: best[f"proba_{s}"] for s in ("val", "test")}, tuning=tuning, t0=t0, params=best["params"], notes=notes, **info)


def run_linear(st: Inputs, model: str, seed: int, n_jobs: int, overwrite: bool) -> None:
    """wang2018 / saeb2015: GLOBEM features -> GLOBEM prep -> [features | history] -> the yaml's LR grid."""
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    t0, ds = time.time(), st.ds
    if model == "wang2018":     # ml_wang.prep_X: mean / std / slope; prep_model: L1, C = 2^-15..2^15
        feats, missing = window_feats(st, WANG[ds], ("mean", "std", "slope"))
        grid = [{"penalty": "l1", "C": 2.0 ** i} for i in range(-15, 16)]
        lr = dict(solver="saga", max_iter=50000)
    else:                       # ml_saeb: mean; elasticnet, l1_ratio [0, .5, 1] x C [.1, 1, 10]
        feats, missing = window_feats(st, SAEB[ds], ("mean",))
        grid = [{"penalty": "elasticnet", "l1_ratio": r, "C": c} for r in (0, 0.5, 1) for c in (0.1, 1, 10)]
        lr = dict(solver="saga", max_iter=10000)
    z, rows = globem_prep(feats, FILTER_TH[model])
    x = {s: np.hstack([z[s], st.hist[s]]) for s in SPLITS}
    y = st.y["train"]

    def fit(p):
        est = LogisticRegression(**lr, **p, class_weight="balanced", random_state=seed)
        return {"params": p, **fit_predict(est, x, y, rows, st.nc), "n_iter": int(est.n_iter_.max())}

    cands = Parallel(n_jobs=n_jobs)(delayed(fit)(p) for p in grid)
    best, tuning = C.select(cands, st.y["val"], st.nc)
    write(st, mdir, model, seed, best, tuning, t0, notes=f"GLOBEM re-implementation (ml_{model[:-4]}.py) over the 28 days; "
          f"yaml features unavailable here: {missing}", feature_width=int(x["train"].shape[1]), train_rows_kept=int(rows.sum()))


# ---------------------------------------------------------------------------------------------------------------------
def _beta(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """ml_chikersal.calc_beta on the points in m (NaN when no point or a zero denominator)."""
    return ols_slope(np.where(m, x, np.nan), np.where(m, y, np.nan))


def _bpt_slopes(lm_x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ml_chikersal.calc_bpt for P problems at once. lm_x (W,), y (P, W) weekly means with NaN. Every lm_x is a candidate
    breakpoint; OLS y ~ 1 + lm_x + max(lm_x - bpt, 0) on the finite points (statsmodels ols = pinv); rss is the
    un-squared L2 norm and n counts all W weeks (calc_bpt:127,147-151); the first minimum BIC below 999999 wins."""
    P, W = y.shape
    ok = np.isfinite(y)
    best_bic, best = np.full(P, 999999.0), np.full(P, np.nan)
    for bpt in lm_x:
        X = np.stack([np.ones(W), lm_x, np.where(lm_x < bpt, 0.0, lm_x - bpt)], 1)
        Xm = np.where(ok[..., None], X, 0.0)
        beta = np.einsum("pkw,pw->pk", np.linalg.pinv(Xm), np.where(ok, y, 0.0))
        rss = np.linalg.norm(np.where(ok, y - beta @ X.T, 0.0), axis=1)
        with np.errstate(divide="ignore"):
            bic = np.where(rss / W != 0, W * np.log(rss / W) + 3 * np.log(W), 999999.0)
        better = ok.any(1) & (bic < best_bic)
        best_bic, best = np.where(better, bic, best_bic), np.where(better, bpt, best)
    xx = np.broadcast_to(lm_x, y.shape)
    return _beta(xx, y, ok & (xx <= best[:, None])), _beta(xx, y, ok & (xx >= best[:, None]))


def chikersal_feats(x: np.ndarray, t: np.ndarray, chrono: bool = False) -> np.ndarray:
    """ml_chikersal.get_mean_and_slope for every window: x (n, D, F) last D days, t (n,) evaluation days ->
    (n, 2 * 8 * F) = per day type [mean, mean half1, mean half2, slope, slope half1, slope half2, slope bpt1, bpt2] x F.
    Weekly means over pandas dt.week (ISO week) groups, sorted by week number as groupby does; lm_x = week - first + 1;
    half1 = first ceil(W/2) weeks on weekdays, first floor(W/2) on weekends (:194 vs :215).
    chrono (full-window variant): weeks numbered chronologically (Monday-based, as ISO weeks) instead of by ISO week
    number, which wraps at New Year and would misorder the weeks of the many 203-day windows that cross it; identical
    to the ISO numbering within a year."""
    x = np.asarray(x, float)
    n, D, F = x.shape
    out = np.full((n, 2, 8, F), np.nan)
    for day in np.unique(t):
        rows = np.flatnonzero(t == day)
        dates = np.datetime64(day, "D") - np.arange(D - 1, -1, -1)
        dow = (dates.view("int64") - 4) % 7                                    # 1970-01-01 was a Thursday; 0 = Monday
        iso = ((dates.view("int64") - dow) // 7 if chrono
               else np.array([d.astype(object).isocalendar()[1] for d in dates]))
        for k, sel in enumerate((dow < 5, dow >= 5)):
            weeks = np.unique(iso[sel])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                wm = np.stack([np.nanmean(x[rows][:, sel & (iso == w)], 1) for w in weeks], 1)      # (r, W, F)
            lm = (weeks - weeks[0] + 1).astype(float)
            h = int(np.ceil(len(weeks) / 2)) if k == 0 else len(weeks) // 2
            y = wm.transpose(0, 2, 1).reshape(-1, len(weeks))                                    # (r*F, W)
            xx = np.broadcast_to(lm, y.shape)
            ok = np.isfinite(y)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                means = [np.nanmean(y, 1), np.nanmean(y[:, :h], 1) if h else np.full(len(y), np.nan),
                         np.nanmean(y[:, h:], 1)]
            first = np.zeros(len(weeks), bool)
            first[:h] = True
            slopes = [_beta(xx, y, ok), _beta(xx, y, ok & first), _beta(xx, y, ok & ~first), *_bpt_slopes(lm, y)]
            out[rows, k] = np.stack(means + slopes, 1).reshape(len(rows), F, 8).transpose(0, 2, 1)
    return out.reshape(n, -1)


def rlr_scores(X: np.ndarray, y: np.ndarray, n_jobs: int, seed: int = 42) -> np.ndarray:
    """RandomizedLogisticRegression(random_state=42) with the defaults of GLOBEM's port of sklearn 0.15
    (ml_chikersal.py:420-720): X centred and divided by its column L2 norm; ONE subsample (fraction .75, redrawn until
    two classes) reused by all 200 resamplings, each rescaling the features by 1 or 0.5; liblinear L1 LR (C=1, tol=1e-3);
    score = share of resamplings with |coef| > 10 eps (any class)."""
    rs = np.random.RandomState(seed)
    X = X - X.mean(0)
    nrm = np.sqrt((X ** 2).sum(0))
    X = X / np.where(nrm == 0, 1, nrm)
    mask = rs.rand(len(X)) < 0.75
    while len(set(y[mask])) < 2:
        mask = rs.rand(len(X)) < 0.75
    weights = [0.5 * rs.randint(0, 2, size=X.shape[1]) for _ in range(200)]

    def one(w):
        c = LogisticRegression(C=1.0, tol=1e-3, penalty="l1", solver="liblinear").fit(X[mask] * (1 - w), y[mask]).coef_
        return np.any(np.abs(c) > 10 * np.finfo(float).eps, 0)
    return np.mean(Parallel(n_jobs=n_jobs)(delayed(one)(w) for w in weights), 0)


def run_chikersal(st: Inputs, seed: int, n_jobs: int, overwrite: bool) -> None:
    model = "chikersal2021"
    mdir = C.run_dir(st, model, seed, overwrite)
    if mdir is None:
        return
    t0, ds, cols, nc = time.time(), st.ds, st.feature_cols, st.nc
    # weeks numbered chronologically (Monday-based); ISO week numbers would wrap at New Year
    feats = {s: chikersal_feats(st.raw_days[s], st.parts[s].eval_day, chrono=True) for s in SPLITS}
    names = [(dt, c) for dt in ("wkdy", "wkend") for _ in range(8) for c in cols]
    z, rows = globem_prep(feats, FILTER_TH[model])
    keep = np.isnan(feats["train"]).sum(0) < len(feats["train"]) * FILTER_TH[model]
    names = [n for n, k in zip(names, keep) if k]
    y, y_val = st.y["train"], st.y["val"]
    # selection (prep_model :287-318): per sensor type, stage 1 per slice (day type), keep scores > median; stage 2 on
    # the union, keep > median. The history vector is one more group.
    groups = {}
    for typ in sorted({sensor_type(ds, c) for _, c in names}):
        sel = []
        for dt in ("wkdy", "wkend"):
            idx = np.array([i for i, (d, c) in enumerate(names) if d == dt and sensor_type(ds, c) == typ])
            if len(idx):
                sc = rlr_scores(z["train"][rows][:, idx], y[rows], n_jobs, seed)
                sel += list(idx[sc > np.quantile(sc, 0.5)])
        if sel:
            sel = np.array(sel)
            sc = rlr_scores(z["train"][rows][:, sel], y[rows], n_jobs, seed)
            if (sc > np.quantile(sc, 0.5)).any():           # an empty group is skipped, as after stage 1 (:303)
                groups[typ] = (z, sel[sc > np.quantile(sc, 0.5)])
    groups["history"] = (st.hist, np.arange(st.hist["train"].shape[1]))
    # per-group model (:320-345): L1 LR (saga) C = 10^-4..10^4 or GB n_estimators = 4..40, best by val macro-F1
    grid = [("lr", {"C": 10.0 ** i}) for i in range(-4, 5)] + [("gb", {"n_estimators": 4 * i}) for i in range(1, 11)]
    best_single, tuning = {}, []
    for g, (src, idx) in groups.items():
        xg = {s: src[s][:, idx] for s in SPLITS}
        r = rows if src is z else np.ones(len(y), bool)

        def fit(kind, p):
            est = (LogisticRegression(penalty="l1", solver="saga", max_iter=50000, random_state=seed, class_weight="balanced", **p)
                   if kind == "lr" else GradientBoostingClassifier(random_state=seed, **p))
            return {"params": {"model": kind, **p}, "est": est, **fit_predict(est, xg, y, r, nc, weighted_fit=kind == "gb")}
        b, tun = C.select(Parallel(n_jobs=n_jobs)(delayed(fit)(k, p) for k, p in grid), y_val, nc)
        best_single[g] = (b, xg)
        tuning += [{"stage": f"single:{g}", **t} for t in tun]
    # stacking (:347-382, fit :38-54): in-sample train probabilities of the per-group models (no out-of-fold, as in
    # the code) -> AdaBoost(GradientBoosting(n_estimators=50)), n_estimators = 10..100 by val (staged predictions)
    meta = {s: np.hstack([proba(b["est"], xg[s], nc) for b, xg in best_single.values()]) for s in SPLITS}
    ada = AdaBoostClassifier(estimator=GradientBoostingClassifier(n_estimators=50, random_state=seed), n_estimators=100,
                             random_state=seed).fit(meta["train"][rows], y[rows], sample_weight=compute_sample_weight("balanced", y[rows]))
    stages = {s: list(ada.staged_predict_proba(meta[s])) for s in ("val", "test")}
    cands = []
    for n_est in range(10, 101, 10):
        # AdaBoost stops early when a stage fits the train meta-features perfectly; with fewer than 10 stages,
        # AdaBoost(n_estimators=10) is the early-stopped ensemble, so its last stage is the one candidate
        if n_est > len(stages["val"]) and cands:
            break
        c = {"params": {"single": {g: b["params"] for g, (b, _) in best_single.items()}, "ensemble_n_estimators": n_est}}
        for s in ("val", "test"):
            p = np.zeros((len(meta[s]), nc))
            p[:, ada.classes_] = stages[s][min(n_est, len(stages[s])) - 1]
            c[s], c[f"proba_{s}"] = p.argmax(1), p
        cands.append(c)
    best, tun = C.select(cands, y_val, nc)
    tuning += [{"stage": "ensemble", **t} for t in tun]
    write(st, mdir, model, seed, best, tuning, t0,
          notes="GLOBEM re-implementation (ml_chikersal.py) over the 28 days on all daily features grouped by sensor type; "
                "allday epoch only; the RLR selects a feature if any class coefficient is non-zero; in-sample stacking as "
                "in the code; AdaBoost SAMME (current scikit-learn) instead of SAMME.R",
          groups={g: int(len(i)) for g, (_, i) in groups.items()}, train_rows_kept=int(rows.sum()))


def run(st: Inputs, models: list[str], seeds: list[int], n_jobs: int, overwrite: bool) -> None:
    for m in models:
        for seed in seeds:
            run_chikersal(st, seed, n_jobs, overwrite) if m == "chikersal2021" else run_linear(st, m, seed, n_jobs, overwrite)
