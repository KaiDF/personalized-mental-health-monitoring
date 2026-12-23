# Data

No data is distributed with this repository. Obtain the datasets from their providers (each has its own data use
terms), place the files below under `data/raw/`, then run

```
python -m phqbench.data.prepare --dataset all        # -> data/prepared/<dataset>/
```

## Sources

| Dataset | Scale | Source |
|---|---|---|
| CES: College Experience Study (Nepal et al., IMWUT 2024) | PHQ-4, 0-12 | [Dartmouth StudentLife](https://studentlife.cs.dartmouth.edu/), [Kaggle mirror](https://www.kaggle.com/datasets/subigyanepal/college-experience-dataset) |
| GLOBEM (Xu et al., NeurIPS 2022 Datasets and Benchmarks) | PHQ-4, 0-12 | [PhysioNet, credentialed access](https://physionet.org/content/globem/1.1/) |
| Corona Health, Mental Health for Adults module (University of Würzburg) | PHQ-9, 0-27 | [B2SHARE record cgf63-kme28](https://b2share.eudat.eu/records/cgf63-kme28) |

## Expected files

```
data/raw/
  ces/
    general_ema.csv                  CES release: EMA responses (uid, day, phq4-1 ... phq4-4, ...)
    phq4_14d_daily_ces.csv           14-day daily window table (below)
    sensing.csv                      CES release: daily sensing; TimeSRL only
  globem/
    phq4_14d_daily_globem.csv        14-day daily window table (below)
    phq4_7d_daily_globem.csv         7-day daily window table (below), used for history reports and sensors
    INS-W_1 ... INS-W_4/FeatureData/rapids.csv   GLOBEM release; TimeSRL only
  corona_health/
    Baseline.csv  EMA.csv  APP_Baseline.csv  APP_EMA.csv    B2SHARE release, unchanged
```

### Daily window tables (CES / GLOBEM)

The two PHQ-4 datasets are read from daily window tables built from the official releases: one row per
(questionnaire, day) for the days before each PHQ-4 report. The script that produced them from the releases is not
part of this repository; the expected layout is:

**`phq4_14d_daily_ces.csv`**: one row per (`uid`, `eval_day`, `day`), `day` in [`eval_day` - 13, `eval_day`].

| column | content |
|---|---|
| `uid` | CES participant id (as in `general_ema.csv`) |
| `eval_day` | date of the PHQ-4 report (YYYY-MM-DD) |
| `eval_score` | PHQ-4 total of that report |
| `day` | date of this row |
| 35 sensor columns | the daily CES sensing features (e.g. `act_still_ep_0`, `audio_convo_duration_ep_0`, `loc_home_dur`, `sleep_duration`, `sleep_start`, `sleep_end`, `unlock_num_ep_0/ unlock_duration_ep_0`, ...); every column other than `uid, eval_day, eval_score, day, window_len, split, label` is used as a sensor |
| `window_len`, `split` | ignored |

**`phq4_14d_daily_globem.csv`** / **`phq4_7d_daily_globem.csv`**: one row per (report, day), the 14 (7) days up to
and including `phq_date`.

| column | content |
|---|---|
| `dataset` | GLOBEM wave (`INS-W_1` ... `INS-W_4`) |
| `pid` | participant id |
| `phq_date` | date of the PHQ-4 report |
| `date` | date of this row |
| `day_index_within_window` | 1 ... 14 |
| `phq4_anxiety_2item_score`, `phq4_depression_2item_score` | the two PHQ-4 subscales (0-6) |
| `window_index_within_pid` | window number within the participant |
| 26 columns `f_<sensor>:<RAPIDS feature>:allday` | daily RAPIDS features (location, screen, sleep, steps) |
| `phq4`, `phq4_4class`, `dep`, `split`, `user_window_count` | ignored |

A window is used when its table holds 14 complete days (CES: with a valid PHQ-4 total and item labels; GLOBEM: both
subscales present and constant over the window).

## Prepared layout

`data/prepared/<dataset>/{train,val,test}.npz`, `sensors.npy` (28 days x features per window) and `meta.json`;
see `phqbench/data/store.py`.
