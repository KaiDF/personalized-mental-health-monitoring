"""The shared input setting of every baseline (fixed window, following the GLOBEM paper's 28 days).

  sensors  the 28 days W0..W3 that end on the evaluation day t (raw_days: (n, 28, F), NaN = no record)
           ML: per week and variable the mean over the valid days, median impute + standardise (fit on train)
           DL: the 28 x F daily values, z-score over the finite train values, NaN -> 0; mask = days with any value
  history  the scores of W1..W3 only (the most recent report of each week) divided by the scale maximum, an empty week
           = 0, plus a 0/1 mask for each week that is empty in some train window (W1 never is) -> 5 values
  target   the total score y (PHQ-4 0-12 / PHQ-9 0-27) as one class out of max + 1
  a        the anchor score (W1), the persistence prediction; gap = its distance to t in days
"""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phqbench.config import SENSOR_DAYS, WEEKS, max_score, num_classes
from phqbench.data.store import SPLITS, frame_order, load_sensors, load_split


class Inputs:
    def __init__(self, ds: str):
        data = load_split(ds)
        self.ds, self.k, self.nc = ds, WEEKS, num_classes(ds)
        self.feature_cols, self.item_targets = data.feature_cols, data.targets
        self.items = {s: (p.y, p.hist) for s, p in data.parts.items()}        # per-item target and anchor scores (n, T)
        self.parts = {s: replace(p, y=p.y.sum(1, keepdims=True)) for s, p in data.parts.items()}
        self.y = {s: p.y[:, 0].astype(np.int64) for s, p in self.parts.items()}
        self.a = {s: p.weeks[:, 0].astype(np.int64) for s, p in self.parts.items()}
        self.gap = {s: p.hist_gap_days.astype(np.int64) for s, p in self.parts.items()}
        self.hist = self._week_history()
        sensors = load_sensors(ds)
        order = frame_order(self.parts)
        if sensors.shape[:2] != (len(order), SENSOR_DAYS):
            raise SystemExit(f"{ds}: sensors.npy does not match the windows; rerun phqbench.data.prepare")
        x = np.empty(sensors.shape, np.float32)
        x[order] = sensors
        bounds = np.cumsum([0] + [len(self.parts[s]) for s in SPLITS])
        self.raw_days = {s: x[bounds[i]:bounds[i + 1]] for i, s in enumerate(SPLITS)}
        self._wk = self._days = None

    def _week_history(self) -> dict[str, np.ndarray]:
        raw = {s: self.parts[s].weeks[:, :WEEKS].astype(float) for s in SPLITS}
        has_miss = (~np.isfinite(raw["train"])).any(0)
        top = float(max_score(self.ds))
        return {s: np.hstack([np.where(np.isfinite(v), v / top, 0.0), np.isfinite(v)[:, has_miss].astype(float)]).astype(np.float32)
                for s, v in raw.items()}

    @property
    def wk(self) -> dict[str, np.ndarray]:
        if self._wk is None:
            f = len(self.feature_cols)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                raw = {s: np.nanmean(v.reshape(len(v), WEEKS + 1, 7, f), axis=2).reshape(len(v), -1) for s, v in self.raw_days.items()}
            pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit(raw["train"])
            self._wk = {s: pipe.transform(v).astype(np.float32) for s, v in raw.items()}
        return self._wk

    @property
    def days(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if self._days is None:
            flat = self.raw_days["train"].reshape(-1, len(self.feature_cols))
            mu, sd = np.nanmean(flat, 0), np.nanstd(flat, 0)
            sd = np.where(sd > 1e-6, sd, 1.0)
            self._days = {}
            for s, v in self.raw_days.items():
                mask = np.isfinite(v).any(2).astype(np.float32)
                mask[mask.sum(1) == 0] = 1.0
                self._days[s] = (np.nan_to_num((v - mu) / sd).astype(np.float32), mask)
        return self._days

    def ml_x(self) -> dict[str, np.ndarray]:
        """[weekly sensor means | history] per window."""
        return {s: np.hstack([self.wk[s], self.hist[s]]).astype(np.float32) for s in SPLITS}

    def dl_arrays(self) -> dict[str, dict[str, np.ndarray]]:
        """Daily sensor sequence + the history vector as the side input."""
        out = {}
        for s in SPLITS:
            inputs, mask = self.days[s]
            n = len(inputs)
            out[s] = {"inputs": inputs, "mask": mask, "lengths": np.full(n, SENSOR_DAYS, np.int64), "user_ids": np.zeros(n, np.int64),
                      "side": self.hist[s], "labels": self.y[s][:, None]}
        return out

    def counts(self) -> dict[str, int]:
        return {s: len(self.parts[s]) for s in SPLITS}


def train_user_days(st: Inputs, daily: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(users, rows): every (user, date) covered by a train window with any finite value, deduplicated; daily (n, D, F)
    aligned with st.raw_days (last day = t). Used for per-user statistics fitted on train only."""
    tr, v = st.parts["train"], daily["train"]
    D = v.shape[1]
    date = tr.eval_day.astype("datetime64[D]")[:, None] - np.arange(D - 1, -1, -1)
    uid = np.repeat(tr.uid, D)
    flat = v.reshape(-1, v.shape[2])
    ok = np.isfinite(st.raw_days["train"][:, -D:]).any(-1).ravel()
    _, first = np.unique(np.char.add(uid[ok].astype(str), date.ravel()[ok].astype(str)), return_index=True)
    return uid[ok][first], flat[ok][first]
