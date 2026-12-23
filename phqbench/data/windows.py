"""Forecasting windows, history and the within-user chronological split (shared by the three datasets).

One questionnaire report = one window with evaluation day t. A window is kept only if its user has a report in
W1 = [t-13, t-7]; the most recent one there is the anchor (hist, hist_gap_days). Per user, windows sorted by t:
k < int(0.7 n) -> train, k < int(0.8 n) -> val, else test. Week j = [t-7j-6, t-7j]; its score is the most recent
report inside it (W1 = the anchor).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from phqbench.config import SENSOR_DAYS, WEEKS, prepared_dir
from phqbench.data.store import SPLITS, Part, frame_order, save_part

HIST_LO, HIST_HI = 13, 7
TRAIN_FRAC, VAL_FRAC = 0.7, 0.8


def s2_history(frame: pd.DataFrame, timeline: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """Per window: latest timeline record with date in [eval_day-13, eval_day-7]; hist_date NaT when none."""
    hist_cols = [f"hist_{t}" for t in targets]
    left = pd.DataFrame({"window_id": frame["window_id"].to_numpy(), "uid_bare": frame["uid_bare"].astype(str).to_numpy(),
                         "eval_day": frame["eval_day"].to_numpy().astype("datetime64[ns]")})
    left["anchor"] = left["eval_day"] - pd.Timedelta(days=HIST_HI)
    left["_i"] = np.arange(len(left))
    right = timeline.rename(columns={"date": "hist_date"}).sort_values("hist_date")
    m = pd.merge_asof(left.sort_values("anchor"), right, left_on="anchor", right_on="hist_date", by="uid_bare",
                      direction="backward", tolerance=pd.Timedelta(days=HIST_LO - HIST_HI), allow_exact_matches=True)
    m = m.sort_values("_i").reset_index(drop=True)
    m["hist_gap_days"] = (m["eval_day"] - m["hist_date"]).dt.days
    out = m[["window_id", "hist_date", "hist_gap_days", *hist_cols]].copy()
    out.index = frame.index
    return out


def s2_order(frame: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    """Kept windows sorted by (uid, eval_day)."""
    order = np.lexsort((frame["eval_day"].to_numpy(), frame["uid_bare"].to_numpy()))
    return order[keep[order]]


def chronological_split(frame: pd.DataFrame) -> np.ndarray:
    order = frame[["uid_bare", "eval_day"]].copy()
    order["_i"] = np.arange(len(order))
    order = order.sort_values(["uid_bare", "eval_day", "_i"], kind="mergesort")
    g = order.groupby("uid_bare", sort=False)
    k = g.cumcount().to_numpy()
    n = g["eval_day"].transform("size").to_numpy()
    lab = np.where(k < (TRAIN_FRAC * n).astype(int), "train", np.where(k < (VAL_FRAC * n).astype(int), "val", "test"))
    out = np.empty(len(order), dtype=object)
    out[order["_i"].to_numpy()] = lab
    return out.astype(str)


def week_labels(timeline: pd.DataFrame, frame: pd.DataFrame, targets: list[str], kmax: int = WEEKS) -> np.ndarray:
    """(N, kmax) float32 total scores of weeks W1..Wkmax (NaN when a week has no report)."""
    score = timeline[[f"hist_{t}" for t in targets]].sum(axis=1).to_numpy(float)
    groups = {u: (timeline["date"].to_numpy("datetime64[D]")[ix], score[ix])
              for u, ix in timeline.groupby("uid_bare", sort=False).indices.items()}
    steps = 7 * np.arange(1, kmax + 1).astype("timedelta64[D]")
    out = np.full((len(frame), kmax), np.nan, np.float32)
    for i, (u, t) in enumerate(zip(frame["uid_bare"].to_numpy(), frame["eval_day"].to_numpy("datetime64[D]"))):
        dates, sc = groups[u]
        hi = t - steps
        pos = np.searchsorted(dates, hi, side="right") - 1
        good = pos >= 0
        good[good] &= dates[pos[good]] >= hi[good] - np.timedelta64(6, "D")
        out[i, good] = sc[pos[good]]
    return out


def write_dataset(ds: str, frame: pd.DataFrame, y: np.ndarray, timeline: pd.DataFrame, targets: list[str],
                  feature_cols: list[str], sensor_fn, **meta) -> dict:
    """frame: window_id, uid_bare, eval_day (datetime64), eval_day_str, one row per candidate window; y (N, T) targets;
    timeline: every dated report usable as history (uid_bare, date, hist_<target>...); sensor_fn(frame sorted by
    (uid, eval_day)) -> (N, SENSOR_DAYS, F) float32. Writes data/prepared/<ds>/."""
    hist = s2_history(frame, timeline, targets)
    keep = hist["hist_date"].notna().to_numpy()
    order = s2_order(frame, keep)
    frame, hist, y = frame.iloc[order].reset_index(drop=True), hist.iloc[order].reset_index(drop=True), y[order]
    split = chronological_split(frame)
    hvals = hist[[f"hist_{t}" for t in targets]].to_numpy(np.int64)
    weeks = week_labels(timeline, frame, targets)
    if not np.array_equal(weeks[:, 0], hvals.sum(axis=1).astype(np.float32)):
        raise SystemExit(f"{ds}: week W1 differs from the anchor score")
    if frame.duplicated(["uid_bare", "eval_day_str"]).any():
        raise SystemExit(f"{ds}: (uid, eval_day) is not unique")
    out = prepared_dir(ds)
    parts = {}
    for s in SPLITS:
        ix = np.flatnonzero(split == s)
        fr = frame.iloc[ix]
        parts[s] = Part(window_id=fr["window_id"].to_numpy(), uid=fr["uid_bare"].to_numpy(), eval_day=fr["eval_day_str"].to_numpy(),
                        y=y[ix].astype(np.int64), hist=hvals[ix], hist_gap_days=hist["hist_gap_days"].astype(int).to_numpy()[ix],
                        weeks=weeks[ix])
        save_part(out / f"{s}.npz", parts[s])
    if not np.array_equal(frame_order(parts), np.argsort(np.concatenate([np.flatnonzero(split == s) for s in SPLITS]), kind="stable")):
        raise SystemExit(f"{ds}: split concatenation does not sort back to the (uid, eval_day) order")
    sensors = sensor_fn(frame)
    assert sensors.shape == (len(frame), SENSOR_DAYS, len(feature_cols)), sensors.shape
    np.save(out / "sensors.npy", sensors.astype(np.float32))
    counts = {s: int((split == s).sum()) for s in SPLITS} | {"dropped_no_anchor": int((~keep).sum())}
    meta = {"dataset": ds, "feature_cols": list(feature_cols), "targets": list(targets), "counts": counts,
            "n_users": int(frame["uid_bare"].nunique()), **meta}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[{ds}] windows {counts}, users {meta['n_users']}, sensors {sensors.shape} -> {out}", flush=True)
    return meta
