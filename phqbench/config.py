"""Paths and per-dataset constants.

Data and results default to <repo>/data and <repo>/results; override with PHQ_DATA_DIR / PHQ_RESULTS_DIR.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PHQ_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("PHQ_RESULTS_DIR", ROOT / "results"))
RAW = DATA / "raw"
PREPARED = DATA / "prepared"

DATASETS = ("ces", "globem", "corona_health")
MAX_SCORE = {"ces": 12, "globem": 12, "corona_health": 27}       # PHQ-4 total 0-12, PHQ-9 total 0-27
THRESHOLD = {"ces": 6, "globem": 6, "corona_health": 10}         # deterioration: y >= T
SCALE_NAME = {"ces": "PHQ-4", "globem": "PHQ-4", "corona_health": "PHQ-9"}

# Fixed input window of every baseline (the GLOBEM paper's 28 days):
#   sensors  = weeks W0..W3, the 28 days that end on the evaluation day t
#   history  = the scores of weeks W1..W3 (week j = [t-7j-6, t-7j], the most recent report of that week)
WEEKS = 3
SENSOR_DAYS = 7 * (WEEKS + 1)
SEEDS = (42, 43, 44)


def max_score(ds: str) -> int:
    return MAX_SCORE[ds]


def threshold(ds: str) -> int:
    return THRESHOLD[ds]


def num_classes(ds: str) -> int:
    return MAX_SCORE[ds] + 1


def prepared_dir(ds: str) -> Path:
    return PREPARED / ds
