"""Training-free LLM baselines in setting B: Health-LLM, Englhardt et al. 2024, DyCon.

Setting B (aligned with DyCon): the prompt sees the daily sensors of the last 7 days and only the most recent report
(the anchor, with its age in days). Any OpenAI-compatible chat endpoint (LLM_API_KEY, LLM_BASE_URL in .env; the
results were produced with DeepSeek V4.1 flash / V4 Pro through DashScope, thinking off). Every response is cached in
results/llm_cache/<method>_<ds>.jsonl keyed by (model, prompt, temperature, max_tokens, sample), so reruns never call
the API twice. Englhardt's two prompt versions are selected on val (CES: a fixed per-user stratified 600-window
subset); the selected one then predicts full val and test. Parse: the last "Answer: <int>" (else the last integer in
range); unparsable -> the anchor score.

    python -m phqbench.run --dataset globem --models healthllm,englhardt2024,dycon2026 --llm-model deepseek-v4.1-flash-1017
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from phqbench.baselines import common as C
from phqbench.baselines import dycon_prompt as P
from phqbench.config import ROOT
from phqbench.inputs import Inputs

MODELS = ("healthllm", "englhardt2024", "dycon2026")
MODEL = "deepseek-v4.1-flash-1017"                     # set by phqbench.run --llm-model


# --- client -----------------------------------------------------------------------------------------------------------
class Client:
    def __init__(self, name: str):
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        self.api = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ.get("LLM_BASE_URL"), timeout=180)
        self.path = C.RESULTS / "llm_cache" / f"{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache, self.lock, self.usage = {}, threading.Lock(), {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r["text"]

    def __call__(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048, sample: int = 0) -> str:
        key = hashlib.sha256(json.dumps([MODEL, prompt, temperature, max_tokens, sample]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        for attempt in range(8):
            try:
                r = self.api.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                                     temperature=temperature, max_tokens=max_tokens,
                                                     extra_body={"enable_thinking": False})
                text = r.choices[0].message.content or ""
                break
            except Exception as e:  # noqa: BLE001  (rate limits, timeouts)
                if attempt == 7:
                    raise
                print(f"[RETRY] {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        with self.lock:
            self.cache[key] = text
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += r.usage.prompt_tokens
            self.usage["completion_tokens"] += r.usage.completion_tokens
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "text": text, "usage": [r.usage.prompt_tokens, r.usage.completion_tokens]}) + "\n")
        return text

    def map(self, fn, items, workers: int = 16) -> list:
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(fn, items))


PARSE = {"answer": 0, "fallback": 0, "none": 0}         # how the responses of a run were parsed (summary.json)


def parse_score(text: str, top: int) -> int | None:
    for how, pat in (("answer", r"Answer\s*:\s*\**\s*(\d{1,2})"), ("fallback", r"\b(\d{1,2})\b")):
        vals = [int(v) for v in re.findall(pat, text) if 0 <= int(v) <= top]
        if vals:
            PARSE[how] += 1
            return vals[-1]
    PARSE["none"] += 1
    return None


# --- serialisation ----------------------------------------------------------------------------------------------------
# FEATURES[ds][column] = (name shown to the LLM, one-sentence description for Englhardt's [Description of Variables]).
# GLOBEM units follow the RAPIDS definitions; CES units are not documented in our data, so none are stated.
_CES_PLACES = {"food": "food places", "home": "home", "social": "social places", "other_dorm": "other people's dorms",
               "self_dorm": "the person's own dorm", "study": "study places", "leisure": "leisure places", "workout": "workout places"}
FEATURES = {
    "ces": {
        **{f"act_{k}_ep_0": (f"time {v}", f"Time the phone's activity recognition detected the person {v} during the day.")
           for k, v in (("on_bike", "on a bike"), ("on_foot", "on foot"), ("running", "running"), ("still", "still"), ("walking", "walking"))},
        "audio_convo_duration_ep_0": ("conversation time", "Time conversations were detected around the phone during the day."),
        "(call_in_num_ep_0+call_out_num_ep_0) /(call_in_duration_ep_0+call_out_duration_ep_0)":
            ("calls per unit of call time", "Number of phone calls divided by the total duration of phone calls."),
        **{f"loc_{k}_audio_voice": (f"voice share at {_CES_PLACES[k]}", f"Share of the time at {_CES_PLACES[k]} in which voice was detected.")
           for k in ("food", "home", "social", "other_dorm", "self_dorm", "study")},
        **{f"loc_{k}_convo_duration": (f"conversation time at {_CES_PLACES[k]}", f"Time spent in conversations at {_CES_PLACES[k]}.")
           for k in ("food", "home", "other_dorm", "social", "study", "self_dorm")},
        **{f"loc_{k}_dur": (f"time at {_CES_PLACES[k]}", f"Time the person spent at {_CES_PLACES[k]} as determined by the phone's location.")
           for k in ("home", "leisure", "other_dorm", "self_dorm", "social", "study", "workout")},
        **{c: (f"unlocks per unit of use time at {_CES_PLACES[k]}", f"Number of phone unlocks at {_CES_PLACES[k]} divided by the phone use time there.")
           for c, k in (("loc_home_unlock_num/loc_home_unlock_duration", "home"), ("loc_other_dorm_unlock_num/ loc_other_dorm_unlock_duration", "other_dorm"),
                        ("loc_self_dorm_unlock_num/ loc_self_dorm_unlock_duration", "self_dorm"),
                        ("loc_social_unlock_num/ loc_social_unlock_duration", "social"), ("loc_study_unlock_num/loc_study_unlock_duration", "study"))},
        "unlock_num_ep_0/ unlock_duration_ep_0": ("unlocks per unit of use time", "Number of phone unlocks divided by the total phone use time."),
        "sleep_duration": ("sleep duration", "Estimated duration of sleep."),
        "sleep_end": ("sleep end time", "Estimated time the person woke up (dataset time index)."),
        "sleep_start": ("sleep start time", "Estimated time the person fell asleep (dataset time index)."),
    },
    "globem": {
        "f_loc:phone_locations_doryab_totaldistance:allday": ("total distance traveled (meters)", "Total distance traveled as measured by the GPS in the smartphone, including walking, driving and any other mode of transportation."),
        "f_loc:phone_locations_barnett_maxhomedist:allday": ("maximum distance from home (meters)", "Largest distance from home reached during the day."),
        "f_loc:phone_locations_doryab_normalizedlocationentropy:allday": ("normalized location entropy", "Variety and frequency of the locations visited, normalized by the number of places."),
        "f_loc:phone_locations_doryab_timeathome:allday": ("time at home (minutes)", "Total time the participant was at home as determined by the smartphone GPS."),
        "f_loc:phone_locations_barnett_wkenddayrtn:allday": ("routine index", "Similarity of the day's mobility to the same type of day (weekday or weekend) in the past."),
        "f_loc:phone_locations_doryab_movingtostaticratio:allday": ("moving to static ratio", "Ratio of the time spent moving to the time spent stationary."),
        "f_loc:phone_locations_locmap_percent_in_locmap_exercise:allday": ("time at exercise places (%)", "Share of the day spent at exercise places."),
        "f_loc:phone_locations_locmap_percent_in_locmap_greens:allday": ("time at green spaces (%)", "Share of the day spent in green spaces."),
        "f_loc:phone_locations_locmap_percent_in_locmap_study:allday": ("time at study places (%)", "Share of the day spent at study places."),
        "f_screen:phone_screen_rapids_sumdurationunlock:allday": ("phone screen time (minutes)", "Total time the smartphone was on and unlocked."),
        "f_screen:phone_screen_rapids_countepisodeunlock:allday": ("number of phone unlocks", "Number of times the phone was unlocked."),
        "f_screen:phone_screen_rapids_stddurationunlock:allday": ("std of phone use per unlock (minutes)", "Standard deviation of the duration of phone use after each unlock."),
        "f_screen:phone_screen_rapids_firstuseafter00unlock:allday": ("first phone use after midnight (minutes)", "Minutes after midnight of the first phone unlock of the day."),
        "f_screen:phone_screen_rapids_sumdurationunlock_locmap_home:allday": ("phone screen time at home (minutes)", "Total time the smartphone was unlocked while at home."),
        "f_screen:phone_screen_rapids_countepisodeunlock_locmap_home:allday": ("number of phone unlocks at home", "Number of times the phone was unlocked while at home."),
        "f_slp:fitbit_sleep_summary_rapids_avgdurationasleepmain:allday": ("time asleep (minutes)", "Time the user spent asleep in the main sleep as measured by the fitness tracker."),
        "f_slp:fitbit_sleep_intraday_rapids_ratiodurationawakeunifiedwithinmain:allday": ("share of main sleep awake", "Share of the main sleep period the user spent awake in bed."),
        "f_slp:fitbit_sleep_summary_rapids_avgdurationtofallasleepmain:allday": ("time to fall asleep (minutes)", "Time the user needed to fall asleep."),
        "f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:allday": ("sleep efficiency (%)", "Share of the time in bed spent asleep."),
        "f_slp:fitbit_sleep_summary_rapids_firstbedtimemain:allday": ("bed time (minutes after the previous midnight)", "Time the user went to bed, in minutes after midnight of the previous day."),
        "f_slp:fitbit_sleep_summary_rapids_lastwaketimemain:allday": ("wake time (minutes after midnight)", "Time the user woke up, in minutes after midnight."),
        "f_slp:fitbit_sleep_intraday_rapids_stddurationasleepunifiedmain:allday": ("std of asleep episodes (minutes)", "Standard deviation of the durations of the asleep episodes in the main sleep."),
        "f_steps:fitbit_steps_intraday_rapids_sumsteps:allday": ("step count", "Total number of steps taken as recorded by the fitness tracker."),
        "f_steps:fitbit_steps_intraday_rapids_maxsteps:allday": ("maximum steps per minute", "Largest number of steps in one minute."),
        "f_steps:fitbit_steps_intraday_rapids_maxdurationactivebout:allday": ("longest active bout (minutes)", "Longest period the user was moving around as measured by the fitness tracker."),
        "f_steps:fitbit_steps_intraday_rapids_countepisodeactivebout:allday": ("number of active bouts", "Number of times the user was moving around as measured by the fitness tracker."),
    },
}
FEATURES["corona_health"] = {   # Android app usage per day
    "act_h": ("screen active time (hours)", "Time the phone's screen was active during the day."),
    "use_h": ("phone use time (hours)", "Time the phone was in use during the day."),
    "apps_h": ("app use time (hours)", "Summed foreground use time of all apps during the day."),
    "n_apps": ("number of apps used", "Number of different apps used during the day."),
    "first_use_h": ("first app use (hour of day)", "Local clock time of the first app use of the day, in hours after midnight."),
    "last_use_h": ("last app use (hour of day)", "Local clock time of the last app use of the day, in hours after midnight."),
    "sleep_h": ("longest phone inactivity (hours)", "Longest block without phone use that ended on that day (a sleep proxy)."),
}
NAMES = {ds: {c: v[0] for c, v in f.items()} for ds, f in FEATURES.items()}
# target wording per scale; DyCon predicts the PHQ-4 subscales (0-6, summed) or the PHQ-9 total as "depression" (0-27)
PHQ4 = dict(last="The user's most recent PHQ-4 total score (0-12) was {}.", question="What would be the PHQ-4 total score (0-12) today?",
            en_prev="The individual's previous PHQ-4 assessments", en_instr="current PHQ-4 total score (an integer from 0 to 12)",
            dycon_scale="level (0-6 scale)", dycon_float="(float 0-6)", dycon_max=6)
WORDING = {"ces": dict(PHQ4, subscales={"anxiety": [0, 1], "depression": [2, 3]}),
           "globem": dict(PHQ4, subscales={"anxiety": [0], "depression": [1]}),
           "corona_health": dict(last="The user's most recent PHQ-9 total score (0-27) was {}.",
                                 question="What would be the PHQ-9 total score (0-27) today?",
                                 en_prev="The individual's previous PHQ-9 assessments",
                                 en_instr="current PHQ-9 total score (an integer from 0 to 27)",
                                 dycon_scale="level (0-27 scale; the PHQ-9 total score)", dycon_float="(float 0-27)",
                                 dycon_max=27, subscales={"depression": [0]})}


def history_text(st: Inputs, s: str, i: int) -> str:
    """Setting B: the most recent report (the anchor) with its age."""
    return WORDING[st.ds]["last"].format(f"{int(st.a[s][i])} ({int(st.gap[s][i])} days ago)")


def run_dir(st: Inputs, method: str, seed: int, overwrite: bool):
    return C.run_dir(st, f"{method}-{MODEL}", seed, overwrite)


def fmt(v: float) -> str:
    """|v| >= 100 as an integer (the repo's rounding of large features), else 3 significant figures; `nan` if missing."""
    if not np.isfinite(v):
        return "nan"
    return str(int(round(v))) if abs(v) >= 100 else f"{v:.3g}"



def val_subset(st: Inputs, n: int = 600, seed: int = 42) -> np.ndarray:
    """All val windows (GLOBEM) or a per-user proportional subsample (CES), fixed by seed."""
    m = len(st.y["val"])
    if m <= n:
        return np.arange(m)
    rng, uid = np.random.RandomState(seed), st.parts["val"].uid
    pick = [rng.choice(np.flatnonzero(uid == u), max(1, round(n * (uid == u).sum() / m)), replace=False) for u in np.unique(uid)]
    return np.sort(np.concatenate(pick))




# --- Health-LLM (Kim et al. 2024; github.com/mitmedialab/Health-LLM inference.py, gen_dataset.py) ----------------------
HL_ZS = "You are a health assistant. Your mission is to read the following input health query and return your prediction.\n"


def hl_question(st: Inputs, s: str, i: int) -> str:
    """gen_dataset.py GLOBEM question ("The recent N-days sensor readings show: [..] is .. in average; What would be the
    PHQ-4 .. score?") over all features' 7-day means, plus the most recent report."""
    x = st.raw_days[s][i, -7:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(x, 0)
    names = NAMES[st.ds]
    readings = ", ".join(f"[{names[c]}] is {fmt(v)}" for c, v in zip(st.feature_cols, m))
    return f"The recent 7-days sensor readings show: {readings} in average. {history_text(st, s, i)} {WORDING[st.ds]['question']}"


def run_healthllm(st: Inputs, seed: int, overwrite: bool, workers: int) -> None:
    """Zero-shot (inference.py:146-148) with the format hint "Answer: <k>", k drawn from the score range by seed."""
    mdir = run_dir(st, "healthllm", seed, overwrite)
    if mdir is None:
        return
    t0, llm = time.time(), Client(f"healthllm_{st.ds}")

    def prompt(s, i):
        r = random.Random(f"{seed}:{s}:{i}")
        hint = "For example, the answer should be in the following format:\nAnswer: {}".format(r.choice(range(st.nc)))
        return HL_ZS + hl_question(st, s, i) + hint

    run_variants(st, mdir, "healthllm", seed, t0, llm, ("zero_shot",), lambda v, s, i: parse_score(llm(prompt(s, i)), st.nc - 1),
                 workers, notes="Health-LLM inference.py zero-shot instruction / format hint; question adapted from "
                                "gen_dataset.py GLOBEM (7-day means of all features) + the most recent report; temperature 0")


# --- Englhardt et al. 2024 (github.com/ubicomplab/classification-to-clinical, prompts/template_prompt.json) ------------
EN = {
    "start": "You are a data analyst helping a psychiatrist understand human activity data.",
    "task": "Task: \nYou will be shown data gathered from a smartphone and smart watch worn by an individual. Your goal is to analyze this data.",
    "outline_a": ("You are presented with the following:\n1. A table consisting of twenty-eight days of collected activity tracking "
                  "data [Collected Data] \n2. The individual's previous PHQ-4 assessments [Previous Assessments] \n3. "
                  "Instructions on how to analyze the data [Instructions]"),
    "outline_b": ("You are presented with the following:\n1. A table consisting of twenty-eight days of collected activity tracking "
                  "data [Collected Data] \n2. Explanation of the different types of data. [Description of Variables] \n3. "
                  "The individual's previous PHQ-4 assessments [Previous Assessments] \n4. Instructions on how to analyze the data [Instructions]"),
    "variables": ("Description of variables \nFor the duration of the data collection period, data was logged from the "
                  "individual’s smartphone and a fitness tracking smartwatch. An explanation of the different types of data "
                  "logged is included below: \nDate: the data in this row was recorded on that date. \n"),
    "instructions": ("Instructions \n 1. Based on the collected data, hypothesize about the overall mental health of the "
                     "individual with detail explainations. \n 2. Make your best guess of this person's current PHQ-4 total "
                     "score (an integer from 0 to 12). Please end your answer with \"Answer: <score>\""),
}


def en_table(st: Inputs, s: str, i: int, days: int = 28) -> str:
    """generate_sliced_data.py + generate_prompt.markdown_refine: 28 rows `date|v1|...|` (no separator line, no leading
    pipe, trailing pipe kept), large values as integers (fmt), `nan` for missing; after the static
    `data_col` header line, the table's own header follows (both appear in the repo's prompts)."""
    cols, names = st.feature_cols, NAMES[st.ds]
    head = "date|" + "|".join(names[c] for c in cols) + "|"
    t = np.datetime64(str(st.parts[s].eval_day[i]), "D")
    rows = [f"{t - (days - 1 - k)}|" + "|".join(fmt(v) for v in st.raw_days[s][i, -days + k]) + "|" for k in range(days)]
    return f"Collected Data \n{head} \n" + "\n".join([head] + rows)


def run_englhardt(st: Inputs, seed: int, overwrite: bool, workers: int) -> None:
    """Versions a (CoT) / b (CoT + variable explanations) selected on val; a 7-row table and the most recent report."""
    mdir = run_dir(st, "englhardt2024", seed, overwrite)
    if mdir is None:
        return
    t0, llm, w = time.time(), Client(f"englhardt2024_{st.ds}"), WORDING[st.ds]
    desc = EN["variables"] + "".join(f"{name}: {text} \n" for name, text in (FEATURES[st.ds][c] for c in st.feature_cols))
    instr = EN["instructions"].replace("current PHQ-4 total score (an integer from 0 to 12)", w["en_instr"])

    def prompt(variant, s, i):                                                   # generate_prompt.py:46-51, joined " \n"
        outline = EN[f"outline_{variant}"].replace("twenty-eight", "seven").replace("The individual's previous PHQ-4 assessments", w["en_prev"])
        parts = [EN["start"], EN["task"], outline, en_table(st, s, i, 7)] + ([desc] if variant == "b" else [])
        return " \n".join(parts + ["Previous Assessments \n" + history_text(st, s, i), instr])

    run_variants(st, mdir, "englhardt2024", seed, t0, llm, ("a", "b"),
                 lambda v, s, i: parse_score(llm(prompt(v, s, i)), st.nc - 1), workers,
                 notes="classification-to-clinical template_prompt.json versions a / b (c, DSM-5, dropped: worse in the paper); "
                       "7-day table of the daily features; Yes/No instruction replaced by the total score; the most recent "
                       "report added as a block; temperature 0")


# --- shared variant selection / output --------------------------------------------------------------------------------
def run_variants(st, mdir, model, seed, t0, llm, variants, predict, workers, notes) -> None:
    """Several variants: selected on the val subset, then full val / test. One variant: no selection.
    Unparsable -> the anchor score."""
    fb = {s: st.a[s] for s in ("val", "test")}
    PARSE.update(answer=0, fallback=0, none=0)
    sub = val_subset(st) if len(variants) > 1 else np.arange(0)
    cands = []
    for v in variants if len(variants) > 1 else ():
        p = llm.map(lambda i: predict(v, "val", int(i)), sub, workers)
        cands.append({"params": {"variant": v}, "val": fill(p, fb["val"][sub]), "test": None, "fail": sum(x is None for x in p)})
        print(f"[VARIANT] {model} {v}: val-subset fails={cands[-1]['fail']} usage={llm.usage}", flush=True)
    best, tuning = C.select(cands, st.y["val"][sub], st.nc) if cands else ({"params": {"variant": variants[0]}}, None)
    raw = {s: llm.map(lambda i: predict(best["params"]["variant"], s, int(i)), range(len(st.y[s])), workers) for s in ("val", "test")}
    pred = {s: fill(raw[s], fb[s]) for s in raw}
    tuning = tuning or C.select([{"params": best["params"], **pred}], st.y["val"], st.nc)[1]
    C.write(st, mdir, model=f"{model}-{MODEL}", seed=seed, pred=pred, tuning=tuning, t0=t0, params=best["params"], notes=notes,
            llm_model=MODEL, val_subset=int(len(sub)), usage=dict(llm.usage), parsed=dict(PARSE),
            parse_fail={s: int(sum(x is None for x in raw[s])) for s in raw})


def fill(pred: list, a: np.ndarray) -> np.ndarray:
    return np.array([a[k] if p is None else p for k, p in enumerate(pred)], np.int64)


# --- DyCon (Jin et al. 2026; github.com/seun9wanjin/DyCon run_experiment.py, src/*.py, prompts/prompt.py) --------------
DYCON_REFINES, DYCON_REPLAY = 10, 5                   # config max_refines 10; the last 5 train sessions
HIST_LINE = '"sensor_data_over_past_{days}_days": {data},'


def dycon_inputs(st: Inputs, s: str, i: int) -> tuple[dict, str]:
    """{data}: feature -> daily values over the last 7 days (the paper's 7-day session window), as the repo's CSV list
    strings; {correlation}: the repo does not ship how it is computed / written, so (ours) Pearson r between features
    over those days (>= 3 joint days), the 25 strongest pairs with |r| >= 0.5, one line each."""
    x, names = st.raw_days[s][i, -7:], [NAMES[st.ds][c] for c in st.feature_cols]
    data = {n: "[" + ", ".join("NaN" if not np.isfinite(v) else fmt(v) for v in x[:, k]) + "]" for k, n in enumerate(names)}
    pairs = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ok = np.isfinite(x[:, a]) & np.isfinite(x[:, b])
            if ok.sum() >= 3 and x[ok, a].std() > 0 and x[ok, b].std() > 0:
                r = float(np.corrcoef(x[ok, a], x[ok, b])[0, 1])
                if abs(r) >= 0.5:
                    pairs.append((abs(r), f"{names[a]} vs {names[b]}: r = {r:+.2f}"))
    corr = "\n".join(p for _, p in sorted(pairs, reverse=True)[:25]) or "No feature pair has |r| >= 0.5 in this window."
    return data, corr



def run_dycon(st: Inputs, seed: int, overwrite: bool, workers: int) -> None:
    """Paper's Past/Future setting, implemented by us (the repo runs every session online with its own label): per user
    and target, the last DYCON_REPLAY train sessions (labels known at t - 7 of every val / test window) run the repo
    loop (G, A, refine <= 10 while |pred - gt| > thr, session-0 rule / update U); the longitudinal context is then
    frozen and every val / test window gets R0 = G + A only. The predict prompts gain one input line with the window's
    most recent score of the target (setting B). PHQ-4: the two 0-6 subscales are predicted and summed; PHQ-9: one
    0-27 target, with the refine threshold 0.5 (on 0-6) scaled to the range."""
    mdir = run_dir(st, "dycon2026", seed, overwrite)
    if mdir is None:
        return
    t0, llm, w = time.time(), Client(f"dycon2026_{st.ds}"), WORDING[st.ds]
    top, thr = float(w["dycon_max"]), 0.5 * w["dycon_max"] / 6
    add = HIST_LINE + '\n    "previous_self_reported_{target}_levels": {history},'
    tpl = {k: getattr(P, k).replace(HIST_LINE, add).replace("level (0-6 scale)", w["dycon_scale"]).replace("(float 0-6)", w["dycon_float"])
           for k in ("predict_prompt_session_1", "predict_prompt_after_session_1")}
    assert all(v.count("{history}") == 1 for v in tpl.values())
    stats = {"refines": 0, "updates": 0, "sessions": 0}

    def ask(prompt, *fields):                          # src/llm.ask_llm: JSON, T = 0, max_tokens 1000; retried on bad JSON
        for attempt in range(3):
            txt = llm(prompt, max_tokens=1000, sample=attempt)
            try:
                d = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
                out = [d[f] for f in fields]
                return out if len(out) > 1 else out[0]
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
        return [None] * len(fields) if len(fields) > 1 else None

    def history(s, i, idx):
        return json.dumps([{"days_before": int(st.gap[s][i]), "level": int(st.items[s][1][i, idx].sum())}])

    def predict(target, mom, s, i, idx, longit):       # src/prediction.predict_score
        data, _ = dycon_inputs(st, s, i)
        t = tpl["predict_prompt_session_1" if longit is None else "predict_prompt_after_session_1"]
        prompt = t.format(target=target, days=7, data=data, momentary_context=mom, longitudinal_context=longit,
                          history=history(s, i, idx))
        an, val = ask(prompt, "prediction_analysis", target)
        try:
            return an or "", float(val)
        except (TypeError, ValueError):
            return an or "", None

    def user_target(job):
        uid, target = job
        idx = w["subscales"][target]
        longit = None
        tr_rows = np.flatnonzero((st.parts["train"].uid == uid) & (tr_day <= cutoff[uid] - 7))[-DYCON_REPLAY:]
        for i in tr_rows:                              # run_experiment.py:194-318 on the replayed train sessions
            gt = float(st.items["train"][0][i, idx].sum())
            corr = dycon_inputs(st, "train", i)[1]
            mom = ask(P.context_gen_prompt.format(correlation=corr, target=target), "personal_context") or ""
            an, pred = predict(target, mom, "train", i, idx, longit)
            for _ in range(DYCON_REFINES):
                if pred is not None and abs(pred - gt) <= thr:
                    break
                stats["refines"] += 1
                mom = ask(P.context_refine_prompt.format(momentary_context=mom, prediction=pred, gt_value=gt, prediction_analysis=an,
                                                         target=target, correlation=corr), "refined_personal_context") or mom
                an, pred = predict(target, mom, "train", i, idx, longit)
            ok = pred is not None and abs(pred - gt) <= thr
            if longit is None:                         # session 0: no U call
                longit = mom if ok else ""
            elif ok:
                stats["updates"] += 1
                longit = ask(P.context_update_prompt.format(target=target, prediction=pred, gt_value=gt, prediction_analysis=an,
                                                            momentary_context=mom, longitudinal_context=longit, threshold=thr),
                             "updated_personal_context") or longit
            stats["sessions"] += 1
        out = {}
        for s in ("val", "test"):                      # frozen context: R0 only
            for i in np.flatnonzero(st.parts[s].uid == uid):
                corr = dycon_inputs(st, s, i)[1]
                mom = ask(P.context_gen_prompt.format(correlation=corr, target=target), "personal_context") or ""
                out[(s, int(i))] = predict(target, mom, s, i, idx, longit)[1]
        return out

    tr_day, cutoff = st.parts["train"].eval_day.astype("datetime64[D]"), {}
    for s in ("val", "test"):                          # replayed labels must be known at t - 7 of the user's first val / test window
        for u, d in zip(st.parts[s].uid, st.parts[s].eval_day.astype("datetime64[D]")):
            cutoff[u] = min(cutoff.get(u, d), d)
    users = sorted(cutoff)
    jobs = [(u, t) for u in users for t in w["subscales"]]
    res = {}
    for job, r in zip(jobs, llm.map(user_target, jobs, workers)):
        res.update({(job[1], *k): v for k, v in r.items()})
    print(f"[DYCON] users={len(users)} train sessions={stats['sessions']} refines={stats['refines']} updates={stats['updates']} "
          f"usage={llm.usage}", flush=True)
    z, fails = {}, {}
    for s in ("val", "test"):
        tot, fails[s] = np.zeros(len(st.y[s])), 0
        for t, idx in w["subscales"].items():
            a_sub = st.items[s][1][:, idx].sum(1).astype(float)          # fallback: the target's anchor score
            for i in range(len(tot)):
                v = res.get((t, s, i))
                fails[s] += v is None
                tot[i] += a_sub[i] if v is None else min(max(v, 0.0), top)
        z[s] = tot
    cands = [{"params": {"round_offset": o}, "val": C.to_score(z["val"], st.nc, o), "test": C.to_score(z["test"], st.nc, o)}
             for o in (-0.5, -0.25, 0.0, 0.25, 0.5)]
    best, tuning = C.select(cands, st.y["val"], st.nc)
    C.write(st, mdir, model=f"dycon2026-{MODEL}", seed=seed, pred={s: best[s] for s in ("val", "test")}, tuning=tuning, t0=t0,
            params=best["params"], llm_model=MODEL, usage=dict(llm.usage), parse_fail=fails, replay=stats,
            notes="DyCon prompts verbatim + one input line with the window's most recent target score; Past/Future setting "
                  f"implemented by us: the last {DYCON_REPLAY} train sessions per user whose target day is <= (first val / test "
                  f"t) - 7 run the repo loop (refine <= {DYCON_REFINES}, update), then the context is frozen and val / test "
                  "get R0 only; correlation text and 7-day data strings are ours (not in the repo); outputs clipped to the "
                  "target range, total rounded with a val-selected offset")


def run(st: Inputs, models: list[str], seeds: list[int], workers: int, overwrite: bool) -> None:
    for m in models:
        for seed in seeds:
            {"healthllm": run_healthllm, "englhardt2024": run_englhardt, "dycon2026": run_dycon}[m](st, seed, overwrite, workers)
