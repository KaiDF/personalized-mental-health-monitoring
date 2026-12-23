"""CES and GLOBEM: the 14-day daily window tables (data/README.md) -> forecasting windows.

A window is a PHQ-4 report with 14 complete daily rows in the window table (CES: valid PHQ-4 total and item labels;
GLOBEM: both subscales present and constant over the window). Targets: CES the four PHQ-4 items (0-3), GLOBEM the
anxiety / depression subscales (0-6); the task target is their sum, the PHQ-4 total (0-12). History reports: CES every
report of general_ema.csv; GLOBEM every report of the 14-day and 7-day tables. Sensors: the union of the daily rows
of all windows (GLOBEM: both tables), NaN where no record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from phqbench.config import RAW, SENSOR_DAYS

SEQ_LEN = 14
FILES = {"ces": {"csv": RAW / "ces" / "phq4_14d_daily_ces.csv", "ema": RAW / "ces" / "general_ema.csv"},
         "globem": {"csv": RAW / "globem" / "phq4_14d_daily_globem.csv", "hist_7d": RAW / "globem" / "phq4_7d_daily_globem.csv"}}
CES_ITEM_COLS = ["phq4-1", "phq4-2", "phq4-3", "phq4-4"]
CES_TARGETS = ["item1_anx", "item2_anx", "item3_dep", "item4_dep"]
CES_META = {"uid", "eval_day", "eval_score", "day", "window_len", "split", "label"}
GLOBEM_TARGETS = ["anxiety", "depression"]
GLOBEM_TARGET_COLUMNS = {"anxiety": "phq4_anxiety_2item_score", "depression": "phq4_depression_2item_score"}
GLOBEM_WINDOW_KEYS = ["dataset", "pid", "uid", "phq_date", "split", "window_index_within_pid"]
GLOBEM_META = {"dataset", "pid", "uid", "phq_date", "date", "day_index_within_window", "phq4", "phq4_anxiety_2item_score",
               "phq4_depression_2item_score", "phq4_4class", "dep", "split", "window_index_within_pid", "user_window_count"}


def ces_item_scores() -> pd.DataFrame:
    """Every CES report: uid, eval_day, the four item columns (int)."""
    ema = pd.read_csv(FILES["ces"]["ema"], usecols=["uid", "day"] + CES_ITEM_COLS)
    ema = ema.dropna(subset=CES_ITEM_COLS).copy()
    ema["uid"] = ema["uid"].astype(str)
    ema["eval_day"] = pd.to_datetime(ema["day"].astype(int).astype(str), format="%Y%m%d")
    for col in CES_ITEM_COLS:
        ema[col] = ema[col].round().astype(int)
    if (ema[CES_ITEM_COLS].to_numpy() < 0).any() or (ema[CES_ITEM_COLS].to_numpy() > 3).any():
        raise ValueError("PHQ-4 item scores outside [0, 3]")
    return ema[["uid", "eval_day"] + CES_ITEM_COLS].drop_duplicates(["uid", "eval_day"])


def _ces_windows():
    df = pd.read_csv(FILES["ces"]["csv"])
    df["uid"] = df["uid"].astype(str)
    df["eval_day"] = pd.to_datetime(df["eval_day"])
    df["day"] = pd.to_datetime(df["day"])
    s = pd.to_numeric(df["eval_score"], errors="coerce")                      # a PHQ-4 total in one of the four bands
    df = df[s.between(0, 2) | s.between(3, 5) | s.between(6, 8) | s.between(9, 12)].copy()
    feature_cols = [c for c in df.columns if c not in CES_META]
    counts = df.groupby(["uid", "eval_day"])["day"].transform("nunique")
    windows = df[counts == SEQ_LEN][["uid", "eval_day"]].drop_duplicates().sort_values(["uid", "eval_day"]).reset_index(drop=True)
    windows = windows.merge(ces_item_scores(), on=["uid", "eval_day"], how="left", validate="one_to_one")
    if windows[CES_ITEM_COLS].isna().any().any():
        raise ValueError("CES windows without PHQ-4 item labels")
    return windows["uid"], windows["eval_day"], windows[CES_ITEM_COLS].to_numpy(np.int64), feature_cols, CES_TARGETS


def _globem_windows():
    df = pd.read_csv(FILES["globem"]["csv"])
    for c in ("dataset", "pid", "split", "window_index_within_pid"):
        df[c] = df[c].astype(str)
    df["uid"] = df["dataset"] + "::" + df["pid"]
    df["phq_date"] = pd.to_datetime(df["phq_date"]).dt.normalize()
    df["day_index_within_window"] = pd.to_numeric(df["day_index_within_window"], errors="coerce")
    for col in GLOBEM_TARGET_COLUMNS.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    feature_cols = [c for c in df.columns if c.startswith("f_") and c not in GLOBEM_META]
    anx, dep = GLOBEM_TARGET_COLUMNS["anxiety"], GLOBEM_TARGET_COLUMNS["depression"]
    q = df.groupby(GLOBEM_WINDOW_KEYS, dropna=False).agg(
        n_days=("day_index_within_window", "nunique"),
        anx_missing=(anx, lambda s: int(s.isna().sum())), dep_missing=(dep, lambda s: int(s.isna().sum())),
        anx_nunique=(anx, lambda s: int(s.dropna().nunique())), dep_nunique=(dep, lambda s: int(s.dropna().nunique())),
        anxiety=(anx, "first"), depression=(dep, "first")).reset_index()
    w = q[(q["n_days"] == SEQ_LEN) & (q["anx_missing"] == 0) & (q["dep_missing"] == 0)
          & (q["anx_nunique"] == 1) & (q["dep_nunique"] == 1)].sort_values(GLOBEM_WINDOW_KEYS).reset_index(drop=True)
    y = w[GLOBEM_TARGETS].round().astype(int).to_numpy(np.int64)
    return w["pid"], w["phq_date"], y, feature_cols, GLOBEM_TARGETS


def label_timeline(ds: str, targets: list[str]) -> pd.DataFrame:
    """Every dated report usable as history: uid_bare, date, hist_<target>... (sorted)."""
    hist_cols = [f"hist_{t}" for t in targets]
    if ds == "ces":
        t = ces_item_scores().rename(columns={"eval_day": "date", **dict(zip(CES_ITEM_COLS, hist_cols))})
        t["uid_bare"] = t["uid"].astype(str)
    else:
        cols = ["dataset", "pid", "phq_date", *GLOBEM_TARGET_COLUMNS.values()]
        parts = [pd.read_csv(p, usecols=cols) for p in (FILES["globem"]["csv"], FILES["globem"]["hist_7d"])]
        t = pd.concat(parts, ignore_index=True).drop_duplicates(["dataset", "pid", "phq_date"])
        t = t.dropna(subset=list(GLOBEM_TARGET_COLUMNS.values()))
        t["uid_bare"] = t["pid"].astype(str)
        t["date"] = pd.to_datetime(t["phq_date"])
        for name, col in GLOBEM_TARGET_COLUMNS.items():
            t[f"hist_{name}"] = t[col].round().astype(int)
        dup = t.duplicated(["uid_bare", "date"], keep=False)
        if dup.any() and (t[dup].groupby(["uid_bare", "date"])[hist_cols].nunique() > 1).any().any():
            raise SystemExit("GLOBEM: conflicting labels for the same (pid, phq_date) across the 14d / 7d files")
        t = t.drop_duplicates(["uid_bare", "date"])
    t = t[["uid_bare", "date", *hist_cols]].copy()
    t["date"] = pd.to_datetime(t["date"]).astype("datetime64[ns]")
    for c in hist_cols:
        t[c] = t[c].astype(int)
    return t.sort_values(["uid_bare", "date"]).reset_index(drop=True)


def daily_sensors(ds: str, feature_cols: list[str]) -> pd.DataFrame:
    """One row per (uid_bare, day) with the raw sensor values (NaN kept)."""
    uc, dc = ("uid", "day") if ds == "ces" else ("pid", "date")
    sources = [FILES[ds]["csv"]] + ([FILES["globem"]["hist_7d"]] if ds == "globem" else [])
    pieces = []
    for src in sources:
        p = pd.read_csv(src, usecols=[uc, dc] + feature_cols, dtype={uc: str}).rename(columns={uc: "uid_bare", dc: "day"})
        p["day"] = pd.to_datetime(p["day"])
        p[feature_cols] = p[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        pieces.append(p)
    q = pd.concat(pieces, ignore_index=True).drop_duplicates(["uid_bare", "day"] + feature_cols)
    if q.duplicated(["uid_bare", "day"]).any():
        raise SystemExit(f"{ds}: conflicting sensor records for the same user and day")
    return q.sort_values(["uid_bare", "day"]).reset_index(drop=True)


def sensor_window(ds: str, feature_cols: list[str]):
    """frame -> (N, SENSOR_DAYS, F): the daily sensors of the SENSOR_DAYS days ending on eval_day (last row = t)."""
    def fn(frame: pd.DataFrame) -> np.ndarray:
        table = daily_sensors(ds, feature_cols)
        groups = {u: (g["day"].to_numpy("datetime64[D]"), g[feature_cols].to_numpy(np.float32))
                  for u, g in table.groupby("uid_bare", sort=False)}
        out = np.full((len(frame), SENSOR_DAYS, len(feature_cols)), np.nan, np.float32)
        back = np.arange(SENSOR_DAYS - 1, -1, -1).astype("timedelta64[D]")
        for i, (u, t) in enumerate(zip(frame["uid_bare"], frame["eval_day"].to_numpy("datetime64[D]"))):
            dd, vv = groups[u]
            want = t - back
            pos = np.minimum(np.searchsorted(dd, want), len(dd) - 1)
            hit = dd[pos] == want
            out[i, hit] = vv[pos[hit]]
        return out
    return fn


def load(ds: str) -> dict:
    uid, day, y, feature_cols, targets = _ces_windows() if ds == "ces" else _globem_windows()
    frame = pd.DataFrame({"uid_bare": uid.astype(str).to_numpy(), "eval_day": pd.to_datetime(day).astype("datetime64[ns]").to_numpy()})
    frame["eval_day_str"] = frame["eval_day"].dt.strftime("%Y-%m-%d")
    frame["window_id"] = frame["uid_bare"] + "_" + frame["eval_day_str"]
    if frame["window_id"].duplicated().any():
        raise SystemExit(f"{ds}: more than one window per (user, day)")
    return dict(frame=frame, y=y, timeline=label_timeline(ds, targets), targets=targets, feature_cols=feature_cols,
                sensor_fn=sensor_window(ds, feature_cols))
