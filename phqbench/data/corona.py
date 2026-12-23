"""Corona Health: the raw study export (data/README.md) -> forecasting windows.

Reports: Baseline.csv (the baseline questionnaire, report 0) and EMA.csv, PHQ-9 total 0-27 (all nine items present);
`collected_at` is UTC; a report less than 24 h after the user's previous kept report is dropped (re-submission); per
user and local (Europe/Berlin) day the last report is kept; that day is the evaluation day t.
Sensors (Android only): every app window (APP_Baseline.csv, APP_EMA.csv: the 7 days before a report) gives per local
calendar day the screen active / use time, the summed app use time, the number of apps used, the first / last app use
(local hour) and the longest phone-inactivity block ending that day (sleep proxy); the partial first and last day of a
window are dropped. The sensor rows of a report at time r use only app windows with end <= r and only days before r's
local date (last row = the day before the report). NaN = no app data that day (iOS users have none).
The raw CSVs are not valid CSV (unquoted Python lists / dicts), so rows are split on top-level commas only.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from phqbench.config import RAW, SENSOR_DAYS

DIR = RAW / "corona_health"
PHQ9 = [f"phq9_{c}" for c in "abcdefghi"]
DEDUP_H, TZ, TARGET = 24, "Europe/Berlin", "phq9"
MODALITIES = dict(screen=["act_h", "use_h"], apps=["apps_h", "n_apps"], timing=["first_use_h", "last_use_h"], sleep=["sleep_h"])
FEATURES = [c for cols in MODALITIES.values() for c in cols]


def split_top(line: str) -> list[str]:
    out, cur, depth, quote = [], [], 0, None
    for ch in line:
        if quote:
            cur.append(ch)
            quote = None if ch == quote else quote
            continue
        if ch in "\"'" and depth:
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def read_raw(name: str) -> pd.DataFrame:
    lines = (DIR / name).read_text(encoding="utf-8").splitlines()
    cols = lines[0].split(",")
    rows = [split_top(x) for x in lines[1:]]
    assert all(len(r) == len(cols) for r in rows), name
    return pd.DataFrame(rows, columns=cols)


def _lit(s):
    return ast.literal_eval(s) if isinstance(s, str) and s else []


def local_day(sec):
    return pd.to_datetime(np.asarray(sec, float), unit="s", utc=True).tz_convert(TZ).tz_localize(None).floor("D")


# --- reports ----------------------------------------------------------------------------------------------------------
def _reports(name: str, source: str) -> pd.DataFrame:
    e = read_raw(name)
    for c in PHQ9:
        e[c] = pd.to_numeric(e[c], errors="coerce")
    e["t"] = pd.to_datetime(e.collected_at, format="%d.%m.%Y %H:%M")
    e["phq9"] = e[PHQ9].sum(1, min_count=9)
    e["source"] = source
    return e[["user_id", "t", "phq9", "source"]].dropna(subset=["phq9"])


def reports() -> pd.DataFrame:
    e = pd.concat([_reports("Baseline.csv", "baseline"), _reports("EMA.csv", "ema")], ignore_index=True)
    e = e.sort_values(["user_id", "t", "source"], kind="stable")
    keep, last = [], {}
    for u, t in zip(e.user_id, e.t):
        ok = u not in last or (t - last[u]).total_seconds() >= DEDUP_H * 3600
        keep.append(ok)
        if ok:
            last[u] = t
    e = e[np.array(keep)].reset_index(drop=True)
    e["user_id"] = e.user_id.astype(int)
    e["ts"] = e.t.astype("int64") // 10 ** 9
    e["day"] = local_day(e.ts)
    e["y"] = e.phq9.astype(int)
    return e.sort_values(["user_id", "ts"]).groupby(["user_id", "day"], as_index=False).last()


# --- app windows -> days ----------------------------------------------------------------------------------------------
def _window_days(r) -> list[tuple]:
    """(end, local day, features) for the full days of one app window; [] if the daily lists do not match the dates."""
    act, use = _lit(r.appdata_screenTime_activeTimes), _lit(r.appdata_screenTime_useTimes)
    b, e = int(r.appdata_beginTime), int(r.appdata_endTime)
    days = pd.date_range(local_day([b])[0], local_day([e])[0], freq="D")
    if len(act) != len(days) or len(use) != len(days):
        return []
    apps = _lit(r.appdata_apps)
    dv = [a.get("dailyValues", []) for a in apps]
    if any(len(v) != len(days) for v in dv):
        return []
    sleep = pd.DataFrame([(s["beginTime"], s["endTime"]) for s in _lit(r.appdata_sleepTimes)], columns=["b", "e"])
    longest = {}
    if len(sleep):
        sleep["d"], sleep["h"] = local_day(sleep.e), (sleep.e - sleep.b) / 3600
        longest = sleep.groupby("d").h.max().to_dict()
    out = []
    for k in range(1, len(days) - 1):                                        # full days only
        used = [v[k] for v in dv if v[k].get("useTime", 0) > 0]
        first = [d["firstUseTime"] for d in used if d.get("firstUseTime", -1) > 0]
        last = [d["lastUseTime"] for d in used if d.get("lastUseTime", -1) > 0]
        hour = lambda s: ((pd.to_datetime(s, unit="s", utc=True).tz_convert(TZ) - pd.Timestamp(days[k]).tz_localize(TZ))
                          .total_seconds() / 3600)
        f = dict(act_h=act[k] / 3.6e6, use_h=use[k] / 3.6e6, apps_h=sum(d["useTime"] for d in used) / 3.6e6, n_apps=len(used),
                 first_use_h=hour(min(first)) if first else np.nan, last_use_h=hour(max(last)) if last else np.nan,
                 sleep_h=longest.get(days[k], 0.))
        out.append((e, days[k], [f[c] for c in FEATURES]))
    return out


def app_days() -> dict:
    """{user: (ends (m,), days (m,), values (m, F))} over every full day of every app window."""
    rows = []
    for name in ("APP_Baseline.csv", "APP_EMA.csv"):
        a = read_raw(name)
        a = a[a.appdata_collected_at.str.len() > 0]
        bad = 0
        for r in a.itertuples():
            d = _window_days(r)
            bad += not d
            rows += [(int(r.user_id), *x) for x in d]
        print(f"[corona_health] {name}: {len(a)} app windows, {bad} without matching daily lists", flush=True)
    df = pd.DataFrame(rows, columns=["u", "end", "day", "v"])
    return {u: (g.end.to_numpy(np.int64), g.day.to_numpy("datetime64[D]"), np.array(g.v.tolist(), np.float32)) for u, g in df.groupby("u")}


def bins(src, r: int, day) -> np.ndarray:
    """(SENSOR_DAYS, F): the last row = the day before the report's local day; per day the latest window with end <= r."""
    X = np.full((SENSOR_DAYS, len(FEATURES)), np.nan, np.float32)
    if src is None:
        return X
    end, d, v = src
    ok = end <= r + 60
    first = np.datetime64(day, "D") - SENSOR_DAYS
    for j in np.flatnonzero(ok)[np.argsort(end[ok], kind="stable")]:        # later windows overwrite earlier ones
        k = int((d[j] - first).astype(int))
        if 0 <= k < SENSOR_DAYS:
            X[k] = v[j]
    return X


def load() -> dict:
    e = reports()
    timeline = pd.DataFrame({"uid_bare": e.user_id.astype(str), "date": e.day.astype("datetime64[ns]"), f"hist_{TARGET}": e.y.astype(int)})
    timeline = timeline.sort_values(["uid_bare", "date"]).reset_index(drop=True)
    frame = pd.DataFrame({"uid_bare": e.user_id.astype(str), "eval_day": e.day.astype("datetime64[ns]"), "ts": e.ts.astype(np.int64),
                          "user_id": e.user_id.astype(int)})
    frame["eval_day_str"] = frame.eval_day.dt.strftime("%Y-%m-%d")
    frame["window_id"] = frame.uid_bare + "_" + frame.eval_day_str

    def sensor_fn(fr: pd.DataFrame) -> np.ndarray:
        src = app_days()
        return np.stack([bins(src.get(u), r, d) for u, r, d in zip(fr.user_id, fr.ts, fr.eval_day.to_numpy("datetime64[D]"))])

    return dict(frame=frame, y=e[["y"]].to_numpy(np.int64), timeline=timeline, targets=[TARGET], feature_cols=FEATURES,
                sensor_fn=sensor_fn, modalities=MODALITIES)
