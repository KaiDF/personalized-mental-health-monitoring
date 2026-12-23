"""Prepared data on disk (written by phqbench.data.prepare).

    data/prepared/<ds>/meta.json
    data/prepared/<ds>/{train,val,test}.npz   one row per window, sorted by (uid, eval_day) within a split
    data/prepared/<ds>/sensors.npy            (N, 28, F) float32 daily sensors of the 28 days up to t, NaN = no record;
                                              rows sorted by (uid, eval_day) over all splits (frame_order)

Every npz holds window_id, uid, eval_day, y (n, T) per-item / per-subscale target scores, hist (n, T) the scores of the
anchor report (the most recent report in [t-13, t-7]), hist_gap_days (n,) its distance to t in days, and
weeks (n, 3) the total scores of weeks W1..W3 (NaN = no report that week; W1 = the anchor report).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields

import numpy as np

from phqbench.config import prepared_dir

SPLITS = ("train", "val", "test")
STR_FIELDS = ("window_id", "uid", "eval_day")


@dataclass
class Part:
    window_id: np.ndarray
    uid: np.ndarray
    eval_day: np.ndarray
    y: np.ndarray
    hist: np.ndarray
    hist_gap_days: np.ndarray
    weeks: np.ndarray

    def __len__(self) -> int:
        return len(self.window_id)


@dataclass
class SplitData:
    ds: str
    parts: dict[str, Part]
    feature_cols: list[str]
    targets: list[str]


def frame_order(parts: dict[str, Part]) -> np.ndarray:
    """Row order of the splits concatenated (train, val, test) and sorted by (uid, eval_day): the order of sensors.npy."""
    uid = np.concatenate([parts[s].uid for s in SPLITS])
    day = np.concatenate([parts[s].eval_day for s in SPLITS])
    return np.lexsort((day, uid))


def save_part(path, part: Part) -> None:
    arrays = {f.name: (np.asarray(getattr(part, f.name)).astype(str) if f.name in STR_FIELDS else np.asarray(getattr(part, f.name)))
              for f in fields(Part)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_part(path) -> Part:
    with np.load(path, allow_pickle=False) as z:
        return Part(**{f.name: z[f.name] for f in fields(Part)})


def load_split(ds: str) -> SplitData:
    d = prepared_dir(ds)
    if not (d / "meta.json").exists():
        raise SystemExit(f"{d / 'meta.json'} missing; run: python -m phqbench.data.prepare --dataset {ds}")
    meta = json.loads((d / "meta.json").read_text())
    return SplitData(ds, {s: load_part(d / f"{s}.npz") for s in SPLITS}, meta["feature_cols"], meta["targets"])


def load_sensors(ds: str) -> np.ndarray:
    return np.load(prepared_dir(ds) / "sensors.npy", mmap_mode="r")
