"""TimeSRL (Fan et al. 2026, arXiv 2605.21295; no public code) on S2: prompts, data and parsing.

Two stages with one model. Stage 1 turns the behavioral table into a JSON "summary"; Stage 2 predicts a PHQ-4 subscore
(0-6) from that summary alone (the semantic bottleneck). The templates are verbatim from Fig. 3; the parts marked
OURS are not given by the paper:
  - the depression task context of Stage 2 (Fig. 3 shows only the anxiety one);
  - the end of the truncated Final Output Requirement 3 of Stage 1;
  - the previous-score section of Stage 1: setting B gives every LLM only the most recent available report (s, >= 7
    days before t) with its age; Stage 2 stays summary-only, so it reaches the prediction only through the summary.
Setting B: 7-day window [t-6, t]; one model per subscore, the prediction of the total is
anxiety + depression.

GLOBEM features: the paper's twelve (Appendix A, Table 5), read from the GLOBEM release's RAPIDS files
(data/raw/globem/INS-W_<1-4>/FeatureData/rapids.csv) by (pid, date). Units are Table 5's, except sleep in hours as in
Fig. 3; RAPIDS stores call durations in seconds, converted to Table 5's minutes.
CES features: the paper's fifteen (Table 6), read by (uid, day) from the CES release's daily sensing.csv
(data/raw/ces/sensing.csv), in its units (= Table 6's; sleep times in 7.5-per-hour bins from 8 PM).
Corona Health: one model on the PHQ-9 total (0-27) over the 7 daily app-usage variables; reward width 1.2 x 27 / 6.

    python -m phqbench.baselines.timesrl --dataset globem      # -> results/prompts/timesrl/<ds>/prompts_<split>.jsonl
    python -m phqbench.baselines.timesrl --dataset ces --subsample train=3456,val=384   # -> results/prompts/timesrl/ces_sub/
    python -m phqbench.baselines.timesrl --dataset globem --collect <anxiety run> 165 <depression run> 120
    python -m phqbench.baselines.timesrl --dataset corona_health --collect-one <phq9 run> 135
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from phqbench.config import RAW

RAPIDS = RAW / "globem"                         # INS-W_<1-4>/FeatureData/rapids.csv of the GLOBEM release
CES_SENSING = RAW / "ces" / "sensing.csv"       # the CES release's daily sensing file
NUM_DAYS = 7
TASKS = ("anxiety", "depression", "phq9")          # phq9: Corona Health, one model on the PHQ-9 total (as DyCon there)
DS_TASKS = {"ces": ("anxiety", "depression"), "globem": ("anxiety", "depression"), "corona_health": ("phq9",)}
SUBSCALES = {"ces": {"anxiety": [0, 1], "depression": [2, 3]}, "globem": {"anxiety": [0], "depression": [1]},
             "corona_health": {"phq9": [0]}}       # item columns (= llm.SUBSCALES)
TASK_MAX = {"anxiety": 6, "depression": 6, "phq9": 27}
# reward width: the paper's 1.2 on the 0-6 subscales, scaled with the range for the 0-27 PHQ-9 total (5.4), as DyCon's
# "accurate" band is scaled on Corona Health (phqbench.baselines.llm)
SIGMA = {t: 1.2 * m / 6 for t, m in TASK_MAX.items()}
# rapids column -> (label shown to the LLM, unit transform)
GLOBEM12 = {
    "f_slp:fitbit_sleep_intraday_rapids_sumdurationasleepunifiedmain:allday": ("Sleep Duration (hours)", lambda v: v / 60),
    "f_slp:fitbit_sleep_intraday_rapids_ratiodurationasleepunifiedwithinmain:allday": ("Sleep Efficiency (ratio 0-1)", None),
    "f_loc:phone_locations_doryab_timeathome:allday": ("Time at Home (minutes)", None),
    "f_loc:phone_locations_doryab_numberofsignificantplaces:allday": ("Significant Places Visited (count)", None),
    "f_loc:phone_locations_locmap_duration_in_locmap_greens:allday": ("Time in Green Spaces (minutes)", None),
    "f_loc:phone_locations_barnett_circdnrtn:allday": ("Daily Routine Deviation (index 0-1)", None),
    "f_steps:fitbit_steps_intraday_rapids_sumsteps:allday": ("Total Steps During the Day (count)", None),
    "f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:allday": ("Average Active Bout Duration (minutes)", None),
    "f_screen:phone_screen_rapids_countepisodeunlock:allday": ("Phone Unlocks (count)", None),
    "f_screen:phone_screen_rapids_firstuseafter00unlock:allday": ("First Phone Unlock After Midnight (minutes)", None),
    "f_call:phone_calls_rapids_outgoing_sumduration:allday": ("Outgoing Call Duration (minutes)", lambda v: v / 60),
    "f_blue:phone_bluetooth_doryab_uniquedevicesothers:allday": ("Unique Nearby Bluetooth Devices (count)", None),
}
# CES sensing.csv column -> label (Table 6 feature, unit as in the CES data dictionary)
CES15 = {
    "sleep_duration": ("Sleep Duration (hours)", None),
    "sleep_start": ("Sleep Start Time (8-minute bins after 8:00 PM)", None),
    "sleep_end": ("Sleep End Time (8-minute bins after 8:00 PM)", None),
    "loc_home_dur": ("Time at Home (hours)", None),
    "loc_visit_num_ep_0": ("Distinct Locations Visited (count)", None),
    "loc_dist_ep_0": ("Total Distance Traveled (meters)", None),
    "loc_social_dur": ("Time at Social Locations (hours)", None),
    "loc_study_dur": ("Time at Study Locations (hours)", None),
    "loc_leisure_dur": ("Time at Leisure Locations (hours)", None),
    "loc_food_dur": ("Time at Food Locations (hours)", None),
    "loc_workout_dur": ("Time at Workout Locations (hours)", None),
    "act_still_ep_0": ("Stationary Duration (seconds)", None),
    "act_walking_ep_0": ("Walking Duration (seconds)", None),
    "unlock_num_ep_0": ("Phone Unlocks (count)", None),
    "unlock_duration_ep_0": ("Phone Unlocked Duration (seconds)", None),
}
# Corona Health: the 7 daily Android app-usage variables (phqbench.data.corona), raw units
CORONA7 = {
    "act_h": ("Screen Active Time (hours)", None),
    "use_h": ("Phone Use Time (hours)", None),
    "apps_h": ("App Use Time (hours)", None),
    "n_apps": ("Apps Used (count)", None),
    "first_use_h": ("First App Use (hour of day)", None),
    "last_use_h": ("Last App Use (hour of day)", None),
    "sleep_h": ("Longest Phone Inactivity (hours)", None),
}
FEATURES = {"globem": GLOBEM12, "ces": CES15, "corona_health": CORONA7}

S1_SYSTEM = ('You are a clinical mental health expert. When solving a task, first reason inside <think> </think> tags. '
             'Then provide the final output as valid JSON with a key named "summary".')
S1_USER = ("Your task is to review {num_days} days of college behavioral logs and provide a natural language summary and "
           "insights that reflect a person's behavioral patterns relevant to {task_name}.\n"
           "Analysis Requirements:\n"
           "1. Trend Identification: Look for increases or decreases in mobility, sleep, phone use, and physical activity over time.\n"
           "2. Cross-Feature Correlation: Analyze how changes in one metric (e.g., Sleep) correlate with others (e.g., Social "
           "Exposure or Phone Use) within the same timeframe.\n"
           "### Behavioral Data (Last {num_days} Days)\n"
           "{feature_lines}\n"
           "{history}"
           "Final Output Requirements:\n"
           "1. After your reasoning, output valid JSON.\n"
           '2. The JSON must include a top-level key named "summary".\n'
           '3. The value of "summary" should be a concise natural-language summary.')            # OURS: "summary." ends the cut line
S1_HISTORY = ("### Most Recent Self-Report\n"                                                  # OURS
              "The person's most recent PHQ-4 {task_name} subscale score (0-6): {scores}\n")
S1_HISTORY_PHQ9 = ("### Most Recent Self-Report\n"                                             # OURS (Corona)
                   "The person's most recent PHQ-9 total score (0-27): {scores}\n")
S2_SYSTEM = ('You are a clinical mental health expert. When solving a task, first reason inside <think> </think> tags. '
             'Then provide the final output as valid JSON with a key named "score".')
S2_USER = ("Your task is to review {num_days} of behavioral data summary to predict a user's {task_name} score (0-6) on the "
           "PHQ-4 scale {task_name} subscale.\n\n{context}\n\n"
           'Return only valid JSON with this format: {{"score": x}} where x is an integer from 0 to 6.\n'
           "Summary: {summary}")
S2_USER_PHQ9 = ("Your task is to review {num_days} of behavioral data summary to predict a user's depression score (0-27) "   # OURS (Corona)
                "on the PHQ-9 scale.\n\n{context}\n\n"
                'Return only valid JSON with this format: {{"score": x}} where x is an integer from 0 to 27.\n'
                "Summary: {summary}")
S2_CONTEXT = {
    "anxiety": ("The anxiety part of the PHQ-4 consists of two items:\n"
                "(1) Feeling nervous, anxious, or on edge and (2) Not being able to stop or control worrying, each scored "
                "from 0 to 3, with a total score range of 0 to 6.\n"
                "Scoring Logic:\n"
                "- 0-2: Normal to Mild (Stable physiological patterns, calm behavior, or effective stress management)\n"
                "- 3-6: Moderate to Severe (Signs of restlessness, hyperarousal, persistent worry, or avoidance behaviors)"),
    "depression": ("The depression part of the PHQ-4 consists of two items:\n"                              # OURS
                   "(1) Little interest or pleasure in doing things and (2) Feeling down, depressed, or hopeless, each "
                   "scored from 0 to 3, with a total score range of 0 to 6.\n"
                   "Scoring Logic:\n"
                   "- 0-2: Normal to Mild (Stable mood, sustained engagement in daily activities, or regular routines)\n"
                   "- 3-6: Moderate to Severe (Signs of anhedonia, persistent low mood, social withdrawal, or reduced activity)"),
    "phq9": ("The PHQ-9 consists of nine items:\n"                                                       # OURS (Corona)
             "(1) Little interest or pleasure in doing things, (2) Feeling down, depressed, or hopeless, (3) Trouble "
             "falling or staying asleep, or sleeping too much, (4) Feeling tired or having little energy, (5) Poor appetite "
             "or overeating, (6) Feeling bad about yourself, (7) Trouble concentrating, (8) Moving or speaking slowly, or "
             "being fidgety or restless, and (9) Thoughts of being better off dead or of hurting yourself, each scored from "
             "0 to 3, with a total score range of 0 to 27.\n"
             "Scoring Logic:\n"
             "- 0-9: Minimal to Mild (Stable mood, sustained engagement in daily activities, or regular routines)\n"
             "- 10-27: Moderate to Severe (Signs of anhedonia, persistent low mood, social withdrawal, or reduced activity)"),
}


# --- parsing (Sec. 3.3 / 4.3: drop everything up to </think>; a missing tag or no parse = empty / no prediction) ------
def after_think(text: str) -> str | None:
    return text.split("</think>", 1)[1] if "</think>" in text else None


def _json_value(text: str, key: str):
    for m in re.finditer(r"\{.*?\}", text, re.S):
        try:
            v = json.loads(m.group())
        except ValueError:
            continue
        if isinstance(v, dict) and key in v:
            return v[key]
    m = re.search(rf'"{key}"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+)', text, re.S)
    try:                        # strict=False: raw newlines / tabs inside the string
        return json.loads(m.group(1), strict=False) if m else None
    except ValueError:
        return None


def parse_summary(text: str) -> str:
    out = after_think(text)
    v = _json_value(out, "summary") if out is not None else None
    return v.strip() if isinstance(v, str) else ""


def parse_score(text: str, task: str = "anxiety") -> int | None:
    out = after_think(text)
    v = _json_value(out, "score") if out is not None else None
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if 0 <= v <= TASK_MAX[task] else None


def stage2_messages(task: str, summary: str) -> list[dict]:
    return [{"role": "system", "content": S2_SYSTEM},
            {"role": "user", "content": (S2_USER_PHQ9 if task == "phq9" else S2_USER).format(num_days=f"{NUM_DAYS} days", task_name=task,
                                                       context=S2_CONTEXT[task], summary=summary)}]


def reward(pred: int | None, y: int, sigma: float | None = None, task: str = "anxiety") -> float:
    """Eq. 4; unparseable = 0; sigma = SIGMA[task] (1.2 on the 0-6 subscales) unless given."""
    sigma = SIGMA[task] if sigma is None else sigma
    return 0.0 if pred is None else float(np.exp(-(pred - y) ** 2 / (2 * sigma ** 2)))


# --- prompts (needs the prepared data and the raw feature files) -------------------------------------------------------
def fmt(v: float) -> str:
    """N/A if missing; whole numbers and |v| >= 100 as integers, else 3 significant figures (2 decimals below 1)."""
    if not np.isfinite(v):
        return "N/A"
    if v == round(v) or abs(v) >= 100:
        return str(int(round(v)))
    return f"{v:.3g}" if abs(v) >= 1 else f"{v:.2f}"


def globem_days(st) -> dict[str, np.ndarray]:
    """{split: (n, 7, 12)} the paper's features over [t-6, t] in Table-5 units (NaN = no record), with join checks."""
    import pandas as pd
    cols = list(GLOBEM12)
    r = pd.concat([pd.read_csv(RAPIDS / f"INS-W_{w}" / "FeatureData" / "rapids.csv", usecols=["pid", "date", *cols])
                   for w in (1, 2, 3, 4)])
    if r.duplicated(["pid", "date"]).any():
        raise SystemExit("duplicate (pid, date) rows across the RAPIDS waves")
    r = r.set_index(["pid", pd.to_datetime(r.date).values.astype("datetime64[D]")])[cols]
    for c, (_, f) in GLOBEM12.items():
        if f is not None:
            r[c] = f(r[c])
    out, found = {}, []
    for s, p in st.parts.items():
        t = p.eval_day.astype("datetime64[D]")
        keys = [(u, d) for u, tt in zip(p.uid, t) for d in tt - np.arange(NUM_DAYS - 1, -1, -1)]
        idx = r.index.get_indexer(keys)
        found.append(idx >= 0)
        x = np.full((len(keys), len(cols)), np.nan)
        x[idx >= 0] = r.to_numpy(float)[idx[idx >= 0]]
        out[s] = x.reshape(len(p.uid), NUM_DAYS, len(cols))
    print(f"RAPIDS rows found for {np.concatenate(found).mean():.1%} of the window-days")
    # the features shared with our S2 frame must agree on the same days (frame = the same RAPIDS export)
    for c in ("f_loc:phone_locations_doryab_timeathome:allday", "f_steps:fitbit_steps_intraday_rapids_sumsteps:allday",
              "f_screen:phone_screen_rapids_countepisodeunlock:allday", "f_screen:phone_screen_rapids_firstuseafter00unlock:allday"):
        a = np.concatenate([st.raw_days[s][:, -NUM_DAYS:, list(st.feature_cols).index(c)] for s in st.parts])
        b = np.concatenate([out[s][..., cols.index(c)] for s in st.parts])
        both = np.isfinite(a) & np.isfinite(b)
        print(f"  {c.split('_')[-1]}: both {both.mean():.1%}, only frame {(np.isfinite(a) & ~np.isfinite(b)).mean():.1%}, "
              f"only rapids {(~np.isfinite(a) & np.isfinite(b)).mean():.1%}, max |diff| {np.abs(a - b)[both].max():.3g}")
    return out


def ces_days(st) -> dict[str, np.ndarray]:
    """{split: (n, 7, 15)} the paper's CES features over [t-6, t] (NaN = no record), with join checks against the frame."""
    import pandas as pd
    cols = list(CES15)
    r = pd.read_csv(CES_SENSING, usecols=["uid", "day", *cols])
    if r.duplicated(["uid", "day"]).any():
        raise SystemExit("duplicate (uid, day) rows in sensing.csv")
    r = r.set_index(["uid", pd.to_datetime(r.day.astype(str), format="%Y%m%d").values.astype("datetime64[D]")])[cols]
    out, found = {}, []
    for s, p in st.parts.items():
        t = p.eval_day.astype("datetime64[D]")
        keys = [(u, d) for u, tt in zip(p.uid, t) for d in tt - np.arange(NUM_DAYS - 1, -1, -1)]
        idx = r.index.get_indexer(keys)
        found.append(idx >= 0)
        x = np.full((len(keys), len(cols)), np.nan)
        x[idx >= 0] = r.to_numpy(float)[idx[idx >= 0]]
        out[s] = x.reshape(len(p.uid), NUM_DAYS, len(cols))
    print(f"sensing rows found for {np.concatenate(found).mean():.1%} of the window-days")
    for c in ("sleep_duration", "sleep_start", "loc_home_dur", "loc_study_dur", "act_still_ep_0", "act_walking_ep_0"):
        a = np.concatenate([st.raw_days[s][:, -NUM_DAYS:, list(st.feature_cols).index(c)] for s in st.parts])
        b = np.concatenate([out[s][..., cols.index(c)] for s in st.parts])
        both = np.isfinite(a) & np.isfinite(b)
        print(f"  {c}: both {both.mean():.1%}, only frame {(np.isfinite(a) & ~np.isfinite(b)).mean():.1%}, "
              f"only sensing {(~np.isfinite(a) & np.isfinite(b)).mean():.1%}, max |diff| {np.abs(a - b)[both].max():.3g}")
    return out


def corona_days(st) -> dict[str, np.ndarray]:
    """{split: (n, 7, 7)} the 7 app-usage variables over the last 7 day bins of the frame (bin -1 = the day before the
    report; NaN = no app data)."""
    idx = [list(st.feature_cols).index(c) for c in CORONA7]
    out = {s: st.raw_days[s][:, -NUM_DAYS:, idx] for s in st.parts}
    print(f"days with app data: {np.mean(np.concatenate([np.isfinite(v).any(-1).ravel() for v in out.values()])):.1%}")
    return out


def stage1_messages(x: np.ndarray, task: str, hist: list[tuple[int, int]], feats: dict = GLOBEM12) -> list[dict]:
    lines = [f"{label}: {{" + ", ".join(f"D{d + 1}: {fmt(x[d, k])}" for d in range(NUM_DAYS)) + "}"
             for k, (label, _) in enumerate(feats.values())]
    scores = ", ".join(f"{v} ({d} days ago)" for v, d in hist) + "." if hist else "none."
    if task == "phq9":          # Corona Health (general population, not students): task "depression", PHQ-9 history line
        user = S1_USER.replace("college behavioral logs", "behavioral logs").format(
            num_days=NUM_DAYS, task_name="depression", feature_lines="\n".join(lines), history=S1_HISTORY_PHQ9.format(scores=scores))
    else:
        user = S1_USER.format(num_days=NUM_DAYS, task_name=task, feature_lines="\n".join(lines),
                              history=S1_HISTORY.format(task_name=task, scores=scores))
    return [{"role": "system", "content": S1_SYSTEM}, {"role": "user", "content": user}]


def prepare(ds: str) -> None:
    from phqbench.config import RESULTS
    from phqbench.inputs import Inputs
    st = Inputs(ds)
    days = {"globem": globem_days, "ces": ces_days, "corona_health": corona_days}[ds](st)
    out = RESULTS / "prompts" / "timesrl" / ds
    out.mkdir(parents=True, exist_ok=True)
    tasks = DS_TASKS[ds]
    for s, p in st.parts.items():
        y, last = st.items[s]
        for v, tot in ((y, st.y[s]), (last, st.a[s])):     # the subscales must add up to the total (PHQ-4 / PHQ-9)
            if not np.array_equal(sum(v[:, SUBSCALES[ds][t]].sum(1) for t in tasks), tot):
                raise SystemExit(f"{s}: subscales do not add up to the total")
        if max(int(y[:, SUBSCALES[ds][t]].sum(1).max()) for t in tasks) > max(TASK_MAX[t] for t in tasks):
            raise SystemExit(f"{s}: a label exceeds the task range")
        with open(out / f"prompts_{s}.jsonl", "w") as fh:
            for i, wid in enumerate(p.window_id):
                for task in tasks:
                    k = SUBSCALES[ds][task]                # subscale = sum of its items (CES: 4 item columns)
                    hist = [(int(last[i, k].sum()), int(st.gap[s][i]))]                      # the most recent report
                    msgs = stage1_messages(days[s][i], task, hist, FEATURES[ds])
                    if task == "phq9" and re.search(r"PHQ-4|\b0-6\b|subscale", json.dumps(msgs)):
                        raise SystemExit("a PHQ-9 prompt still carries PHQ-4 wording")
                    fh.write(json.dumps({"window_id": str(wid), "split": s, "task": task, "y": int(y[i, k].sum()),
                                         "a": int(last[i, k].sum()), "messages": msgs}) + "\n")
        print(f"{s}: {len(p.window_id)} windows x {len(tasks)} tasks -> {out / f'prompts_{s}.jsonl'}")


MODEL_NAME = "timesrl"


def collect(ds: str, runs: dict[str, Path], steps: dict[str, int]) -> None:
    """results/<ds>/timesrl/seed42: the total = the sum of the task predictions (CES / GLOBEM: anxiety + depression),
    each task model at its val-selected checkpoint (runs[task]/step<n>/pred_val.jsonl from training,
    runs[task]/test_step<n>/pred_test.jsonl from timesrl_infer); an unparsed score falls back to the anchor subscore.
    A subsampled val (CES) covers part of the split: the other val windows get the anchor total (val metrics there are
    over the covered windows). Tuning rows: val MAE of every checkpoint per task."""
    import time
    from phqbench.baselines import common as C
    from phqbench.inputs import Inputs
    st = Inputs(ds)
    files = {"val": "step{n}/pred_val.jsonl", "test": "test_step{n}/pred_test.jsonl"}
    sub = lambda r: r["a"] if r["score"] is None else r["score"]
    tasks = DS_TASKS[ds]
    params, pred = {t: {"step": n} for t, n in steps.items()}, {}
    for s, f in files.items():
        per = {t: {r["window_id"]: r for r in map(json.loads, open(runs[t] / f.format(n=steps[t])))} for t in tasks}
        wids_all = [str(w) for w in st.parts[s].window_id]
        have = [i for i, w in enumerate(wids_all) if all(w in per[t] for t in tasks)]
        if len(have) < len(wids_all) and s == "test":
            raise SystemExit(f"test: {len(wids_all) - len(have)} windows missing")
        wids = [wids_all[i] for i in have]
        y = np.array([sum(per[t][w]["y"] for t in tasks) for w in wids])
        if not np.array_equal(y, st.y[s][have]):
            raise SystemExit(f"{s}: the task labels do not add up to the total")
        full = np.asarray(st.a[s], np.int64).copy()
        full[have] = [sum(sub(per[t][w]) for t in tasks) for w in wids]
        pred[s] = full
        parsed = np.mean([per[t][w]["score"] is not None for t in tasks for w in wids])
        print(f"{s}: total MAE {np.abs(full[have] - y).mean():.3f} (persistence {np.abs(st.a[s][have] - y).mean():.3f}) over "
              f"{len(have)}/{len(wids_all)} windows, scores parsed {parsed:.1%}")
        params[f"parsed_{s}"] = round(float(parsed), 4)
        params[f"covered_{s}"] = f"{len(have)}/{len(wids_all)}"
    tuning = []
    for t in tasks:
        for d in sorted(runs[t].glob("step*/pred_val.jsonl"), key=lambda q: int(q.parent.name[4:])):
            rs = [json.loads(l) for l in open(d)]
            tuning.append({"trial_id": len(tuning), "val_mae": float(np.mean([abs(sub(r) - r["y"]) for r in rs])),
                           "params": json.dumps({"task": t, "step": int(d.parent.name[4:])})})
    mdir = C.run_dir(st, MODEL_NAME, 42, overwrite=True)
    C.write(st, mdir, model=MODEL_NAME, seed=42, pred=pred, tuning=tuning, t0=time.time(), params=params, llm_model="Qwen3-4B",
            notes="TimeSRL two-stage GRPO on Qwen3-4B (LoRA r16/a32, K 8, batch 32, lr 5e-5 cosine), one model per task "
                  "(CES / GLOBEM: the PHQ-4 anxiety and depression subscales, summed; Corona Health: the PHQ-9 total); the "
                  "paper's features over the last 7 days + the most recent task score (setting B); checkpoint per task "
                  "selected on val MAE; unparsed score -> anchor task score")
    print(f"-> {mdir}")


def subsample(ds: str, sizes: dict[str, int], seed: int = 42) -> None:
    """results/prompts/timesrl/<ds>_sub/: n windows of a split (both subscores of each), allotted to the users in proportion
    to their windows (largest remainder), evenly spaced in time within a user from a random offset; splits not in
    `sizes` are copied whole."""
    from phqbench.config import RESULTS
    from phqbench.inputs import Inputs
    src, dst = RESULTS / "prompts" / "timesrl" / ds, RESULTS / "prompts" / "timesrl" / f"{ds}_sub"
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    import pandas as pd
    parts = Inputs(ds).parts
    for s in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(src / f"prompts_{s}.jsonl")]
        if s in sizes:
            p = parts[s]
            w = pd.DataFrame({"wid": p.window_id.astype(str), "uid": p.uid, "t": p.eval_day.astype("datetime64[D]")})
            cnt = w.uid.value_counts().sort_index()
            quota = cnt * sizes[s] / len(w)
            k = np.floor(quota).astype(int)
            k[(quota - k).sort_values(ascending=False).index[:sizes[s] - k.sum()]] += 1
            keep = set()
            for u, g in w.sort_values("t").groupby("uid"):
                pos = (rng.random() + np.arange(k[u])) * len(g) / k[u]
                keep |= set(g.wid.iloc[np.floor(pos).astype(int)])
            rows = [r for r in rows if r["window_id"] in keep]
            print(f"{s}: {len(keep)} of {len(w)} windows, {int((k > 0).sum())} of {len(cnt)} users, "
                  f"persistence MAE {np.mean([abs(r['y'] - r['a']) for r in rows]):.3f} (all {np.mean([abs(r['y'] - r['a']) for r in map(json.loads, open(src / f'prompts_{s}.jsonl'))]):.3f})")
        with open(dst / f"prompts_{s}.jsonl", "w") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="globem")
    ap.add_argument("--subsample", default=None, help="e.g. train=1920,val=384: write <ds>_sub/ from the full prompts")
    ap.add_argument("--collect", nargs=4, metavar=("ANX_RUN", "ANX_STEP", "DEP_RUN", "DEP_STEP"),
                    help="CES / GLOBEM: the result from the two subscale runs at their selected steps")
    ap.add_argument("--collect-one", nargs=2, metavar=("PHQ9_RUN", "STEP"), help="Corona Health: the PHQ-9 run at its selected step")
    a = ap.parse_args()
    if a.collect_one:
        collect(a.dataset, {"phq9": Path(a.collect_one[0])}, {"phq9": int(a.collect_one[1])})
    elif a.collect:
        collect(a.dataset, {"anxiety": Path(a.collect[0]), "depression": Path(a.collect[2])},
                {"anxiety": int(a.collect[1]), "depression": int(a.collect[3])})
    elif a.subsample:
        subsample(a.dataset, {k: int(v) for k, v in (x.split("=") for x in a.subsample.split(","))})
    else:
        prepare(a.dataset)
