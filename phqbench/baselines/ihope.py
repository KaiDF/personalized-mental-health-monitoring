"""I-HOPE stage 1 on CES (Chowdhury et al., CHASE'25; github.com/roycmeghna/I-HOPE, DataPrep/Ihope_dataprep.ipynb).

Five interaction-label scores per day, as in the official notebook:
  cell 5   missing feature values -> 0
  cells 18-31, per label and per user: StandardScaler on the user's days; initial score = number of label features > 0;
           RandomForestRegressor(random_state=42) features -> initial score; feature_importances_
  cells 19-32  label weight of a feature = its importance averaged over users
  cell 34  MinMaxScaler over the union of label features; label score = sum(weight * scaled value)
Deviations (information boundary / our data): everything is fitted on the user-days covered by train windows only
(the notebook fits on all data); `sleep_heathkit_dur` does not exist in CES and is dropped; `sleep_end - sleep_start`
is computed from the two CES columns; a day without any sensor record gets NaN scores (the notebook has no such rows).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from phqbench.inputs import train_user_days

CALL = "(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)"
SLEEP_SPAN = "sleep_end - sleep_start"
LABELS = {   # verbatim from the notebook cells 18, 21, 24, 28, 31 (sleep_heathkit_dur dropped)
    "leisure": ["act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_walking_ep_0", "audio_convo_duration_ep_0", CALL,
                "loc_social_audio_voice", "loc_other_dorm_audio_voice", "loc_other_dorm_convo_duration", "loc_social_convo_duration",
                "loc_leisure_dur", "loc_workout_dur", "loc_home_unlock_num/loc_home_unlock_duration",
                "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration"],
    "me": ["act_on_bike_ep_0", "act_on_foot_ep_0", "act_running_ep_0", "act_still_ep_0", "act_walking_ep_0", "loc_home_audio_voice",
           "loc_self_dorm_audio_voice", "loc_study_audio_voice", "loc_home_convo_duration", "loc_study_convo_duration",
           "loc_self_dorm_convo_duration", "loc_self_dorm_dur", "loc_study_dur", "loc_workout_dur",
           "loc_home_unlock_num/loc_home_unlock_duration", "loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration",
           "loc_study_unlock_num/loc_study_unlock_duration"],
    "phone": ["audio_convo_duration_ep_0", CALL, "loc_home_audio_voice", "loc_social_audio_voice", "loc_self_dorm_audio_voice",
              "loc_home_convo_duration", "loc_self_dorm_convo_duration", "loc_home_unlock_num/loc_home_unlock_duration",
              "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration", "loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration",
              "loc_social_unlock_num/ loc_social_unlock_duration", "loc_study_unlock_num/loc_study_unlock_duration",
              "unlock_num_ep_0/ unlock_duration_ep_0"],
    "sleep": ["loc_self_dorm_dur", "sleep_duration", SLEEP_SPAN],
    "social": ["act_on_foot_ep_0", "act_walking_ep_0", "audio_convo_duration_ep_0", "loc_food_audio_voice", "loc_social_audio_voice",
               "loc_other_dorm_audio_voice", "loc_study_audio_voice", "loc_food_convo_duration", "loc_other_dorm_convo_duration",
               "loc_social_convo_duration", "loc_study_convo_duration", "loc_leisure_dur", "loc_other_dorm_dur", "loc_social_dur",
               "loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration", "loc_social_unlock_num/ loc_social_unlock_duration"],
}


def _features(x: np.ndarray, cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """(..., F) CES daily values -> (..., F+1) with the sleep span appended (after the notebook's fillna(0), cells 5 and 7)."""
    span = np.nan_to_num(x[..., cols.index("sleep_end")]) - np.nan_to_num(x[..., cols.index("sleep_start")])
    return np.concatenate([x, span[..., None]], -1), [*cols, SLEEP_SPAN]


def daily_scores(st, n_jobs: int = 16) -> dict[str, np.ndarray]:
    """{split: (n, D, 5)} label scores (order of LABELS) for every day of every window; NaN for days without a record."""
    if st.ds != "ces":
        raise SystemExit("I-HOPE interaction labels are defined on the CES features only")
    days, cols = {}, None
    for s, v in st.raw_days.items():
        days[s], cols = _features(v, st.feature_cols)
    users, rows = train_user_days(st, days)                                 # train-covered user-days with a record
    rows = np.nan_to_num(rows)

    union = sorted({c for fs in LABELS.values() for c in fs}, key=cols.index)
    weights = {}
    for label, fs in LABELS.items():
        idx = [cols.index(c) for c in fs]
        imps = []
        for u in np.unique(users):
            xu = StandardScaler().fit_transform(rows[users == u][:, idx])
            rf = RandomForestRegressor(random_state=42, n_jobs=n_jobs).fit(xu, (xu > 0).sum(1))
            imps.append(rf.feature_importances_)
        weights[label] = dict(zip(fs, np.mean(imps, 0)))
    mm = MinMaxScaler().fit(rows[:, [cols.index(c) for c in union]])
    W = np.array([[weights[l].get(c, 0.0) for c in union] for l in LABELS])          # (5, |union|)

    out = {}
    for s, v in days.items():
        x = v[..., [cols.index(c) for c in union]]
        missing = ~np.isfinite(v[..., :-1]).any(-1)
        z = mm.transform(np.nan_to_num(x).reshape(-1, len(union))).reshape(x.shape)
        sc = z @ W.T
        sc[missing] = np.nan
        out[s] = sc.astype(np.float32)
    return out
