# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Case Study III · Sprint 3 — Anomalies and optimisation
#
# Sprint 2 built a segment pipeline that forecasts the daily balance of every account for the next 30 days. In this
# sprint we ask two questions. Which accounts behave in an unusual way, and what happened to them? And what can still
# be improved in the forecasts, now that we know where the error comes from?
#
# The notebook runs from the CSV of balances alone (`DATA_PATH` in the first code cell). It does not import local
# files or read results of the previous notebooks: every function it needs is defined here. Results are saved as CSV in
# `data/sprint3/`, listed in `00_index.csv`, and figures in `reports/figures/sprint3/`.

# %% [markdown]
# ## 0. Setup

# %%
from pathlib import Path
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import lightgbm as lgb
import ruptures as rpt
from joblib import Parallel, delayed
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, Naive
from IPython.display import display

try:
    import stumpy as _stumpy
except ImportError:
    _stumpy = None

try:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters, settings as tsf_settings
    from tsfresh.feature_selection.relevance import calculate_relevance_table
    HAS_TSFRESH = True
except ImportError:
    HAS_TSFRESH = False

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (12, 4)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small-dataset.csv while developing
HORIZON = 30                # forecast horizon (days)
NEAR_ZERO = 100.0           # |balance| below this (EUR) counts as near zero
MAPE_OFFSET = 1.0           # EUR added to |actual| in the official MAPE denominator
EPS = 1.0                   # floor (EUR) for scaling weights
FIT_DAYS = 365              # history used to fit the ARIMA of each stable account
N_JOBS = -1                 # parallel workers (-1 = all cores)
N_BOOT = 1000               # account-level bootstrap replicates
RANDOM_STATE = 42
READ_RESERVED = True        # read the reserved final fold once, in section 8.3, after all tuning decisions are locked
RUN_MARGIN_SENSITIVITY = False  # section 4.1: repeat the penalty calibration with breakpoints on every day (20-60 min)
RUN_T23_TSFRESH = True      # section 7.3.4: re-test automatic time-series features under the €1 offset

PROJECT_ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists())
RESULTS_DIR = PROJECT_ROOT / "data" / "sprint3"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "sprint3"
saved_files = []
t_start = time.time()


def resolve_path(p):
    """Accept the path relative to the notebook folder or to the project root."""
    p = Path(p)
    for cand in (p, Path.cwd().parent / p, PROJECT_ROOT / "data" / "raw" / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Data file not found: {p}")


def save_result(obj, name, description, index=True):
    """Write a Series/DataFrame to RESULTS_DIR/<name>.csv and register it in the index."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = obj.to_frame() if isinstance(obj, pd.Series) else obj
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=index)
    saved_files.append({"file": f"{name}.csv", "description": description, "rows": df.shape[0], "columns": df.shape[1]})


def save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=110)

# %% [markdown]
# ## 1. The data and the validation folds
#
# Until 6 August 2022 each column holds the closing balance of the previous day, and the column of 5 August holds the
# sum of two closing balances. We move the early columns back one day, repair the corrupted day and fill the one
# weekend gap that the shift leaves, as in Sprint 1.
#
# The folds are the five 30-day windows of Sprint 2: January 2022 and the last four windows of 2022. Every choice of
# this sprint (thresholds, features, models) is made on the first four, the tuning folds. The last one, which starts on
# 2 December 2022, is the reserved final fold: it is read once, in section 8, with the final pipeline, and its result is
# reported as it comes out. The decisions inherited from Sprint 2 were tuned on all five folds, so the reserved fold is
# only untouched for the decisions of this sprint.

# %%
raw = pd.read_csv(resolve_path(DATA_PATH)).set_index("ACCOUNT_ID")
raw.columns = pd.to_datetime(raw.columns)
raw = raw.astype("float64")

SWITCH_FIRST_NEW_LABEL = pd.Timestamp("2022-08-07")
CORRUPTED_LABEL = pd.Timestamp("2022-08-05")
NEXT_LABEL = pd.Timestamp("2022-08-06")


def realign_calendar(wide):
    """Return a frame where every column is the closing balance of that same date."""
    old = wide.loc[:, wide.columns < SWITCH_FIRST_NEW_LABEL].copy()
    new = wide.loc[:, wide.columns >= SWITCH_FIRST_NEW_LABEL]
    if CORRUPTED_LABEL in old.columns and NEXT_LABEL in old.columns:
        old[CORRUPTED_LABEL] = old[CORRUPTED_LABEL] - old[NEXT_LABEL]
    old.columns = old.columns - pd.Timedelta(days=1)
    out = pd.concat([old, new], axis=1)
    full = pd.date_range(out.columns.min(), out.columns.max(), freq="D")
    out = out.reindex(columns=full)
    for g in full.difference(pd.concat([old, new], axis=1).columns):
        out[g] = out[g + pd.Timedelta(days=1)]
    return out


bal = realign_calendar(raw)
B = bal.to_numpy()
N_ACC = B.shape[0]
dom = bal.columns.day.to_numpy()
print(f"{N_ACC} accounts, {bal.shape[1]} days, {bal.columns.min().date()} to {bal.columns.max().date()}")

last_day = bal.columns.max()
origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
TUNING = origins[:4]                       # the four folds where we choose and score
RESERVED = origins[-1]                     # the final fold, left untouched (rule 17)
col_index = {d: i for i, d in enumerate(bal.columns)}
cut = {o: col_index[o] + 1 for o in origins}       # number of training days at each cut


def fold_name(o):
    return str((o + pd.Timedelta(days=1)).date())


print("Tuning cuts (last day of training):", [str(o.date()) for o in TUNING], "| reserved:", RESERVED.date())


# %% [markdown]
# ## 2. How we keep score
#
# The official measure is the MAPE with €1 added to the absolute balance in the denominator, so that a zero balance is
# defined. On its own it is decided by balances close to zero and by single accounts, so every comparison also reports
# the median MAPE across accounts (the typical account), the MAPE on balances of at least €100, the WAPE, the mean and
# median absolute error in euros, the sMAPE, and the MASE, here the mean absolute error divided by that of the last
# balance on the same days (below 1 means better than repeating the last balance). Every comparison is also given
# without the account that contributes most to the error of each fold.
#
# A change is accepted when, on the four tuning folds, it lowers the official MAPE without raising the median
# per-account MAPE or the MAPE on balances of at least €100, and wins in at least three of the four folds (rule 12 of
# the plan). The paired bootstrap of accounts gives a 95% interval for each difference; we report it, and we show the
# verdict with and without the condition that the interval lies below zero.

# %%
def ape(actual, forecast, offset=MAPE_OFFSET):
    """Absolute percentage error of every point, with the offset (EUR) in the denominator."""
    return np.abs(actual - forecast) / (np.abs(actual) + offset)


def mape_per_account(actual, forecast):
    a = np.asarray(actual, float)
    f = np.asarray(np.broadcast_to(forecast, a.shape), float)
    ok = np.isfinite(a) & np.isfinite(f)
    return 100 * np.nanmean(np.where(ok, ape(a, np.where(ok, f, 0.0)), np.nan), axis=1)


M100 = f"MAPE |actual|>={NEAR_ZERO:.0f}"
METRICS = ["MAPE (official)", "median per-account MAPE", M100, "WAPE", "MAE (EUR)", "median AE (EUR)", "sMAPE",
           "MASE vs last balance"]


def evaluate(actual, forecast, naive=None, offset=MAPE_OFFSET):
    """All measures for one fold. `naive` is the last-balance forecast of the same accounts (for the MASE)."""
    a = np.asarray(actual, float)
    f = np.broadcast_to(np.asarray(forecast, float), a.shape)
    fin = np.isfinite(a) & np.isfinite(f)
    big = fin & (np.abs(a) >= NEAR_ZERO)
    err = np.abs(a[fin] - f[fin])
    denom = np.abs(a[fin]) + np.abs(f[fin])
    out = {"MAPE (official)": 100 * np.mean(ape(a[fin], f[fin], offset)),
           "median per-account MAPE": float(np.nanmedian(mape_per_account(a, f))),
           M100: 100 * np.mean(ape(a[big], f[big], offset)) if big.any() else np.nan,
           "WAPE": 100 * err.sum() / max(np.abs(a[fin]).sum(), EPS),
           "MAE (EUR)": float(err.mean()), "median AE (EUR)": float(np.median(err)),
           "sMAPE": 100 * np.mean(np.where(denom > 0, 2 * err / np.where(denom > 0, denom, 1.0), 0.0))}
    if naive is not None:
        nv = np.broadcast_to(np.asarray(naive, float), a.shape)
        out["MASE vs last balance"] = float(err.sum() / max(np.abs(a[fin] - nv[fin]).sum(), EPS))
    else:
        out["MASE vs last balance"] = np.nan
    return out


def metrics_without_top(actual, forecast, naive=None):
    """Scores after removing the account with the largest total percentage error."""
    f = np.broadcast_to(np.asarray(forecast, float), actual.shape)
    keep = np.arange(len(actual)) != np.nanargmax(np.nansum(ape(actual, f), 1))
    nv = None if naive is None else np.broadcast_to(naive, actual.shape)[keep]
    return evaluate(actual[keep], f[keep], nv)


def account_sums(A, F):
    """Per-account sums over the horizon, from which every measure can be rebuilt for any set of accounts."""
    fin = np.isfinite(A) & np.isfinite(F)
    e = np.where(fin, ape(np.where(fin, A, 0.0), np.where(fin, F, 0.0)), 0.0)
    big = fin & (np.abs(np.where(fin, A, 0.0)) >= NEAR_ZERO)
    return {"ape": e.sum(1), "n": fin.sum(1), "ape100": np.where(big, e, 0.0).sum(1), "n100": big.sum(1),
            "eur": np.abs(np.where(fin, A - F, 0.0)).sum(1)}


BOOT_METRICS = ["MAPE (official)", "MAPE (official), without top account", "median per-account MAPE", M100,
                "MAE (EUR)"]


def fold_stats(s, idx):
    """The bootstrap measures of one fold for the accounts idx (repetitions allowed)."""
    if len(idx) == 0:
        return np.full(len(BOOT_METRICS), np.nan)
    a, n = s["ape"][idx], s["n"][idx]
    keep = idx != idx[np.argmax(a)]
    per = a[n > 0] / n[n > 0]
    return np.array([100 * a.sum() / max(n.sum(), 1),
                     100 * a[keep].sum() / max(n[keep].sum(), 1) if keep.any() else np.nan,
                     100 * np.median(per) if len(per) else np.nan,
                     100 * s["ape100"][idx].sum() / max(s["n100"][idx].sum(), 1),
                     s["eur"][idx].sum() / max(n.sum(), 1)])


def compare(cand, ref, masks=None, n_boot=N_BOOT, seed=RANDOM_STATE):
    """Paired comparison of two systems over the tuning folds. cand and ref map each fold to its account_sums;
    masks (optional) map each fold to the accounts in scope. Returns the difference (candidate minus reference, mean
    over folds) with its 95% bootstrap interval, the number of folds won on the official MAPE and the number of folds."""
    folds = list(cand)
    masks = masks or {f: np.ones(N_ACC, bool) for f in folds}
    ids = {f: np.where(masks[f])[0] for f in folds}
    obs = np.nanmean([fold_stats(cand[f], ids[f]) - fold_stats(ref[f], ids[f]) for f in folds], 0)
    per_fold = [fold_stats(cand[f], ids[f])[0] - fold_stats(ref[f], ids[f])[0] for f in folds]
    rng = np.random.default_rng(seed)
    diffs = np.empty((n_boot, len(BOOT_METRICS)))
    for b in range(n_boot):
        draw = rng.integers(0, N_ACC, N_ACC)
        diffs[b] = np.nanmean([fold_stats(cand[f], draw[masks[f][draw]]) - fold_stats(ref[f], draw[masks[f][draw]])
                               for f in folds], 0)
    out = pd.DataFrame({"difference": obs, "ci95 low": np.nanpercentile(diffs, 2.5, 0),
                        "ci95 high": np.nanpercentile(diffs, 97.5, 0)}, index=BOOT_METRICS)
    return out, int(np.sum(np.array(per_fold) < 0)), len(folds)


def rule12(comp, wins, n_folds, use_interval=False):
    """Rule 12: better official MAPE, no worse typical account and large balances, a win in at least 3 of 4 folds,
    and optionally a 95% interval of the official MAPE difference below zero."""
    d = comp["difference"]
    ok = (d["MAPE (official)"] < 0 and d["median per-account MAPE"] <= 0 and d[M100] <= 0
          and wins >= n_folds - 1)
    if use_interval:
        ok = ok and comp.loc["MAPE (official)", "ci95 high"] < 0
    return bool(ok)


def decide(name, cand_sums, ref_sums, masks=None):
    """One line of the comparison table: differences, interval of the official MAPE, folds won, both verdicts."""
    comp, wins, nf = compare(cand_sums, ref_sums, masks)
    return {"candidate": name, "folds won": f"{wins} of {nf}",
            **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS},
            "official MAPE: ci95 low": comp.loc["MAPE (official)", "ci95 low"],
            "official MAPE: ci95 high": comp.loc["MAPE (official)", "ci95 high"],
            "accepted (rule 12)": rule12(comp, wins, nf),
            "accepted (rule 12 with the interval)": rule12(comp, wins, nf, use_interval=True)}


decisions = []                  # the decision table of section 9, one row per question


def record_decision(section, task, question, alternatives, judged_by, result, decision):
    decisions.append({"section": section, "task": task, "question": question, "alternatives": alternatives,
                      "judged by": judged_by, "result": result, "decision": decision})

# %% [markdown]
# ## 3. The pipelines we start from
#
# Two pipelines are the reference for everything that follows. The **Sprint 2 pipeline** is rebuilt from the pieces of
# notebook 02 (section 12): each account gets a segment by the rule of Sprint 1, plus the 20% flag that sends a stable
# account to the near-zero group when its lowest balance of the last year was below 20% of its median. Near-zero
# accounts get the calendar profile gated by sign agreement, with its gate tuned on the two windows before the cut,
# and two guards. Stable accounts get the ARIMA without season, volatile accounts the global LightGBM with small
# forecasts set to zero, dormant accounts the last balance. Notebook 02 also measured a per-account choice for the
# near-zero accounts (the guarded profile, zero or the last balance, whichever did best on the two windows before the
# cut) and did not accept it; neither the Sprint 2 pipeline nor the pipelines of this notebook use it. Section 7.2
# measures it again against the final version of the pipeline.
#
# The **adopted pipeline** is the one section 4 hands on: the same pieces without the 20% flag, without the level-shift
# guard, and with the last balance for the accounts that drained and stopped. Until section 4 is in place, no account
# is flagged as drained and stopped, which moves the official MAPE by about 0.02 points.

# %%
def segments(T):
    """Rule-based segment of each account from the last 365 days of the training matrix T (Sprint 1, section 15)."""
    R = T[:, -365:]
    dR = np.diff(R, axis=1)
    valid = ~np.isnan(dR)
    activity = np.sum((dR != 0) & valid, 1) / np.maximum(valid.sum(1), 1)
    near = np.nanmean(np.where(np.isnan(R), np.nan, np.abs(R) < NEAR_ZERO), 1)
    neg = np.nanmean(np.where(np.isnan(R), np.nan, R < 0), 1)
    cv = np.nanstd(R, 1) / np.abs(np.nanmean(R, 1))
    return np.select([activity < 0.05, (near > 0.25) | (neg > 0.25), cv < 0.5],
                     ["dormant", "near-zero / overdraft", "stable positive"], default="volatile positive").astype(object)




FLAG_RATIO = 0.2


def segments_v2(T):
    """Sprint 2: the Sprint 1 rule plus the 20% flag."""
    seg = segments(T)
    R = T[:, -365:]
    ratio = np.nanmin(R, 1) / np.nanmedian(R, 1)
    seg[(seg == "stable positive") & (ratio < FLAG_RATIO)] = "near-zero / overdraft"
    return seg


# %%
_profile_cache = {}


def profile_parts(end, M=365, tol=2, start=None):
    """For the HORIZON days after column `end`: calendar-profile level and the share of past same-day balances that have
    the same sign as it. Uses columns before `end` only (notebook 02, section 8). When `start` is given, each account
    only uses its balances from column start[i] on, kept between MIN_REGIME_DAYS and M days before `end` (section 4.4)."""
    key = (end, M, tol, None if start is None else hash(start.tobytes()))
    if key not in _profile_cache:
        hist = np.arange(max(0, end - M), end)
        hd = dom[hist]
        T = B[:, :end]
        if start is not None:
            first = np.clip(start, end - M, end - MIN_REGIME_DAYS)
            T = np.where(np.arange(end)[None, :] >= first[:, None], T, np.nan)
        P = np.full((N_ACC, HORIZON), np.nan)
        C = np.full_like(P, np.nan)
        for h in range(HORIZON):
            diff = np.abs(hd - dom[end + h])
            diff = np.minimum(diff, 31 - diff)
            X = T[:, hist[diff <= tol]]
            med = weighted_median_inv(X)
            P[:, h] = med
            C[:, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        _profile_cache[key] = (np.where(np.isfinite(P), P, T[:, -1:]), C)
    return _profile_cache[key]


def weighted_median_inv(A):
    """Per row: the constant c minimising sum |a - c| / (|a| + €1) (weighted median), ignoring NaN."""
    valid = np.isfinite(A)
    w = np.where(valid, 1.0 / (np.abs(np.where(valid, A, 0.0)) + MAPE_OFFSET), 0.0)
    order = np.argsort(np.where(valid, A, np.inf), axis=1)
    As = np.take_along_axis(A, order, 1)
    cw = np.cumsum(np.take_along_axis(w, order, 1), 1)
    tot = cw[:, -1]
    idx = (cw >= tot[:, None] / 2).argmax(1)
    return np.where(tot > 0, As[np.arange(len(A)), idx], np.nan)


def fill(x, fallback):
    return np.where(np.isfinite(x), x, fallback)


def gated(P, C, q, s):
    """Profile (times s) on days with sign agreement >= q, zero otherwise."""
    return np.where(C >= q, P * s, 0.0)


def recent_range_guard(G, T, days=30):
    """Keep non-zero forecasts inside the range of the last `days` balances."""
    lo, hi = np.nanmin(T[:, -days:], 1)[:, None], np.nanmax(T[:, -days:], 1)[:, None]
    return np.where(G != 0, np.clip(G, lo, hi), 0.0)


def level_shift_guard(G, T, low=0.2, high=5.0):
    """Forecast zero for accounts whose balance of the last 7 days is far from the median of the last year."""
    ratio = np.abs(np.nanmedian(T[:, -7:], 1)) / np.maximum(np.abs(np.nanmedian(T[:, -365:], 1)), EPS)
    return np.where(((ratio < low) | (ratio > high))[:, None], 0.0, G)


Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]
NEAR_OPTIONS = ["guarded profile", "zero", "last value"]
GUARDS_ON = (True, True)                    # (recent-range guard, level-shift guard)
PER_ACCOUNT_CHOICE = False                  # notebook 02 did not accept the per-account choice (section 7.2)


def tune_gate(e, m, profile=None):
    """Gate threshold and profile factor for the cut e, tuned on the two windows before it using accounts in m.
    `profile` is the function that builds the calendar profile (default: by calendar day, `profile_parts`)."""
    profile = profile or profile_parts
    inner = [(e - 60, profile(e - 60)), (e - 30, profile(e - 30))]
    scores = {(q, sh): sum(100 * np.mean(ape(B[m, ie:ie + HORIZON], gated(P, C, q, sh)[m])) for ie, (P, C) in inner)
              for q in Q_GRID for sh in S_GRID}
    return min(scores, key=scores.get)


def near_options(e, q, sh, guard=GUARDS_ON, profile=None):
    """The three near-zero forecasts for the HORIZON days after column e, stacked as (accounts, HORIZON, 3)."""
    T = B[:, :e]
    P, C = (profile or profile_parts)(e)
    G = gated(P, C, q, sh)
    if guard[0]:
        G = recent_range_guard(G, T)
    if guard[1]:
        G = level_shift_guard(G, T)
    return np.stack([G, np.zeros_like(G), np.repeat(T[:, -1:], HORIZON, 1)], axis=2)


def near_choice(e, q, sh, guard=GUARDS_ON, profile=None):
    """Per account: index of the near-zero option with the lowest MAPE summed over the two windows before e."""
    score = np.zeros((N_ACC, len(NEAR_OPTIONS)))
    for ie in (e - 60, e - 30):
        opts = near_options(ie, q, sh, guard, profile)
        Ain = B[:, ie:ie + HORIZON]
        for k in range(len(NEAR_OPTIONS)):
            score[:, k] += np.nan_to_num(mape_per_account(Ain, opts[:, :, k]), nan=0.0)
    return score.argmin(1)


def near_forecast(e, tune_mask, guard=GUARDS_ON, profile=None, return_pick=False, choice=None):
    """Near-zero forecast of every account (only used for the accounts of the near-zero group). Without the per-account
    choice (the default, PER_ACCOUNT_CHOICE) every account gets the guarded profile; with it, each account gets the
    option with the lowest MAPE on the two windows before e. With return_pick, also the option of each account
    (0 guarded profile, 1 zero, 2 last value)."""
    choice = PER_ACCOUNT_CHOICE if choice is None else choice
    q, sh = tune_gate(e, tune_mask, profile)
    opts = near_options(e, q, sh, guard, profile)
    pick = near_choice(e, q, sh, guard, profile) if choice else np.zeros(N_ACC, int)
    F = np.take_along_axis(opts, pick[:, None, None].repeat(HORIZON, 1), axis=2)[:, :, 0]
    return (F, pick) if return_pick else F

# %%
WEIGHT_CAP = 10.0
GBM_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)
ZERO_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


def gbm_features(e, ids_mask, M=365, tol=2):
    """Rows (one per account in mask and horizon day) for cut-off `e` (notebook 02, section 10)."""
    T = B[:, :e]
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])
    P, C = profile_parts(e, M, tol)
    feats = {
        "last": (T[:, -1] - ref) / typical, "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typical,
        "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typical, "min30": (np.nanmin(T[:, -30:], 1) - ref) / typical,
        "max30": (np.nanmax(T[:, -30:], 1) - ref) / typical, "std30": np.nanstd(T[:, -30:], 1) / typical,
        "pos90": np.nanmean(T[:, -90:] > 0, 1), "ref": ref / typical,
    }
    ids = np.where(ids_mask)[0]
    rows = []
    for h in range(HORIZON):
        d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
        d["horizon"] = h + 1
        d["dom"] = dom[e + h]
        d["dow"] = bal.columns[e + h].dayofweek
        d["profile"] = (P[ids, h] - ref[ids]) / typical[ids]
        d["agree"] = C[ids, h]
        d["acct"] = ids
        rows.append(d)
    return pd.concat(rows, ignore_index=True), ref, typical


def gbm_forecast(e, train_mask, predict_mask, step=15):
    """Fit on past cut-offs of the accounts in train_mask, predict the HORIZON days after column e for predict_mask."""
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        X, ref, typical = gbm_features(j, train_mask)
        A = B[X["acct"].to_numpy(), j + X["horizon"].to_numpy() - 1]
        ok = np.isfinite(A) & np.isfinite(X["last"])
        y = (A - ref[X["acct"]]) / typical[X["acct"]]
        w = np.minimum(typical[X["acct"]] / (np.abs(A) + MAPE_OFFSET), WEIGHT_CAP)
        Xs.append(X[ok]); ys.append(y[ok]); ws.append(w[ok])
    X = pd.concat(Xs); y = np.concatenate(ys); w = np.concatenate(ws)
    feats = [c for c in X.columns if c != "acct"]
    model = lgb.LGBMRegressor(**GBM_PARAMS)
    model.fit(X[feats], y, sample_weight=w)
    Xp, ref, typical = gbm_features(e, predict_mask)
    pred = model.predict(Xp[feats]) * typical[Xp["acct"]] + ref[Xp["acct"]]
    out = np.full((N_ACC, HORIZON), np.nan)
    out[Xp["acct"].to_numpy(), Xp["horizon"].to_numpy() - 1] = pred
    return out


def zero_small(F, T, c):
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    return np.where(np.abs(F) < c * typical[:, None], 0.0, F)


def volatile_forecast(e, m):
    """Global LightGBM for the accounts in m, with the zeroing threshold tuned on the 30 days before the cut."""
    F_in = gbm_forecast(e - HORIZON, m, m)
    A_in = B[:, e - HORIZON:e]
    scored = {c: evaluate(A_in[m], zero_small(F_in, B[:, :e - HORIZON], c)[m]) for c in ZERO_GRID}
    allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
    c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
    return zero_small(gbm_forecast(e, m, m), B[:, :e], c_best)


def arima_forecast(e, mask, start=None):
    """AutoARIMA without season, fitted per account (accounts in mask) on the FIT_DAYS days before column e, or, when
    `start` is given, from column start[i] of each account onwards (section 4.4)."""
    out = np.full((N_ACC, HORIZON), np.nan)
    ids = np.where(mask)[0]
    if len(ids) > 0:
        W = pd.DataFrame(B[ids, e - FIT_DAYS:e]).ffill(axis=1).to_numpy()
        if start is not None:
            cols = np.arange(e - FIT_DAYS, e)
            W = np.where(cols[None, :] >= start[ids][:, None], W, np.nan)
        long = pd.DataFrame({"unique_id": np.repeat(ids, FIT_DAYS), "ds": np.tile(bal.columns[e - FIT_DAYS:e], len(ids)),
                             "y": W.ravel()}).dropna()
        sf = StatsForecast(models=[AutoARIMA(season_length=1, alias="arima_ns")], freq="D", n_jobs=N_JOBS,
                           fallback_model=Naive())
        fc = sf.forecast(h=HORIZON, df=long)
        fc = fc.reset_index() if "unique_id" not in fc.columns else fc
        M = fc.pivot(index="unique_id", columns="ds", values="arima_ns")
        out[M.index.to_numpy().astype(int)] = M.to_numpy()
    return np.where(np.isfinite(out), out, B[:, e - 1][:, None])


ADOPTED_GUARDS = (True, False)              # recent-range guard on, level-shift guard off
seg_s1 = {o: segments(B[:, :cut[o]]) for o in TUNING}
seg_s2 = {o: segments_v2(B[:, :cut[o]]) for o in TUNING}
drained_by_fold = {o: np.zeros(N_ACC, bool) for o in TUNING}     # filled in by section 4

vol_fc, arima_fc = {}, {}
for o in TUNING:
    e = cut[o]
    vol_fc[o] = volatile_forecast(e, seg_s1[o] == "volatile positive")    # the same group with or without the flag
    arima_fc[o] = arima_forecast(e, seg_s1[o] == "stable positive")       # covers the stable group of both rules
    print(f"{fold_name(o)}: LightGBM and ARIMA done ({time.time() - t_start:.0f}s)")


def pipeline(o, seg, guard, drained=None, near=None, arima=None, volatile=None):
    """Segment pipeline at cut o. Any piece can be replaced by a full (accounts x HORIZON) forecast matrix."""
    e = cut[o]
    T = B[:, :e]
    F = np.repeat(T[:, -1:], HORIZON, 1).astype(float)              # dormant: last balance
    nz = seg == "near-zero / overdraft"
    F[nz] = (near_forecast(e, nz, guard) if near is None else near)[nz]
    st, vo = seg == "stable positive", seg == "volatile positive"
    F[st] = (arima_fc[o] if arima is None else arima)[st]
    F[vo] = (vol_fc[o] if volatile is None else volatile)[vo]
    if drained is not None:
        F[drained] = T[drained, -1:]
    return F


def sprint2_pipeline(o):
    return pipeline(o, seg_s2[o], GUARDS_ON)


def adopted_pipeline(o, **pieces):
    return pipeline(o, seg_s1[o], ADOPTED_GUARDS, drained=drained_by_fold[o], **pieces)


actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
naive = {o: np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1) for o in TUNING}
REFERENCES = {"naive (last value)": naive, "Sprint 2 pipeline": {o: sprint2_pipeline(o) for o in TUNING},
              "adopted pipeline": {o: adopted_pipeline(o) for o in TUNING}}
ref_rows = []
for name, F in REFERENCES.items():
    for o in TUNING:
        ref_rows.append({"fold": fold_name(o), "system": name, "version": "all accounts",
                         **evaluate(actual[o], F[o], naive[o])})
        ref_rows.append({"fold": fold_name(o), "system": name, "version": "without the largest contributor",
                         **metrics_without_top(actual[o], F[o], naive[o])})
reference = pd.DataFrame(ref_rows)
for v in ("all accounts", "without the largest contributor"):
    print(f"=== {v} (mean over the four tuning folds) ===")
    display(reference[reference.version == v].groupby("system", sort=False)[METRICS].mean().round(2))
print("Official MAPE by fold:")
display(reference[reference.version == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)")
        .round(1))
save_result(reference, "03_s3_reference_pipelines", "Last value, Sprint 2 pipeline and adopted pipeline on the four "
            "tuning folds: all measures, with and without the largest contributor", index=False)
ref_sums = {name: {o: account_sums(actual[o], F[o]) for o in TUNING} for name, F in REFERENCES.items()}

# %% [markdown]
# The rebuilt Sprint 2 pipeline must give the official MAPE that notebook 02 reported on these folds (82.9%, 75.9%,
# 83.3% and 2,001.0%), so that every comparison of this sprint starts from the same place.
#
# The official MAPE depends on the €1 offset in its denominator. We check how much the ranking of the three references
# moves with an offset of €0.50 and €5.

# %%
off_rows = []
for offset in (0.5, 1.0, 5.0):
    for name, F in REFERENCES.items():
        vals = [evaluate(actual[o], F[o], naive[o], offset=offset) for o in TUNING]
        off_rows.append({"offset (EUR)": offset, "system": name,
                         "MAPE (official)": np.mean([v["MAPE (official)"] for v in vals]),
                         M100: np.mean([v[M100] for v in vals])})
offset_table = pd.DataFrame(off_rows).pivot(index="system", columns="offset (EUR)", values="MAPE (official)")
display(offset_table.round(1))
save_result(offset_table, "03_s3_offset_sensitivity", "Official MAPE of the references with an offset of 0.5, 1 and "
            "5 EUR in the denominator, mean over the four tuning folds")

# %% [markdown]
# ## 4. Level changes and drains
#
# *When did each account change level, what kind of change was it, and should the forecast treat those accounts
# differently?*
#
# Half the accounts changed level in the last two months of the data (Sprint 1), and Sprint 2 handled this with
# hand-made rules: a 20% flag that sends a stable account to the near-zero group, and two guards on the near-zero
# forecast. In this section we find when each account changed level with a recognised method (4.1), describe what kind
# of change it was (4.2), group the accounts by what happened to them and ask whether that grouping forecasts better
# than the rules of Sprint 2 (4.3), and ask whether the models should learn only from the current level (4.4). The work
# comes from the drafts `03_change_points.py`, `03_drain_types.py`, `03_anomaly_segments.py` and `03_regime_levels.py`.

# %% [markdown]
# ### 4.1 When did each account change level? (T1)
#
# We start from the detector of Sprint 1 and replace it with a change-point method whose one setting, the penalty,
# is chosen with shifts of known size added to real accounts before the first cut.

# %% [markdown]
# #### Missing values
#
# The missing values are not gaps: they belong to accounts that open after 1 January 2020 (4 of 50 in the small
# dataset, 25 of 500 in the medium one), and no account has a missing day after its first balance. We therefore work
# with each account from its first balance onwards and do not fill anything. This matters because `ruptures` does not
# accept missing values.

# %%
first_day = bal.apply(lambda s: s.first_valid_index(), axis=1)
inner_gaps = sum(int(bal.loc[a, first_day[a]:].isna().sum()) for a in bal.index)
print(f"Accounts opening after {bal.columns[0].date()}: {(first_day > bal.columns[0]).sum()}")
print(f"Missing days after an account's first balance: {inner_gaps}")

# %% [markdown]
# #### The detector we already have
#
# Sprint 1 (D7) flags a level change on a day when the median of the 30 days after it differs from the median of the
# 30 days before by more than half the account's typical balance and by more than €100, keeping the strongest changes
# at least 30 days apart. Comparing a window before and a window after each day is also how Maddanu, Proietti and
# Crupi (2025) tell a level shift from a one-day spike in bank balances, so the idea is sound. What has no basis is the
# threshold, chosen by hand, and the detector looks at one day at a time instead of splitting the whole series into
# regimes. We keep it, unchanged, as the reference that the new method has to match or beat.

# %%
CP_WINDOW = 30


def level_change_points(s, w=CP_WINDOW):
    """Sprint 1 detector (notebook 01, D7), unchanged: dates where the level changes."""
    x = s.dropna()
    v = x.to_numpy()
    n = len(v)
    if n < 3 * w:
        return []
    before = pd.Series(v).rolling(w).median().to_numpy()                 # median of v[t-w+1 .. t]
    after = pd.Series(v[::-1]).rolling(w).median().to_numpy()[::-1]      # median of v[t .. t+w-1]
    shift = np.full(n, np.nan)
    shift[w - 1:n - w] = after[w:n - w + 1] - before[w - 1:n - w]
    threshold = max(0.5 * np.median(np.abs(v)), 100.0)
    candidates = np.flatnonzero(np.abs(np.nan_to_num(shift)) > threshold)
    points = []
    for t in candidates[np.argsort(-np.abs(shift[candidates]))]:            # strongest first, at least w apart
        if all(abs(t - p) >= w for p in points):
            points.append(t)
    return sorted(x.index[p + 1] for p in points)


d7 = {a: level_change_points(bal.loc[a]) for a in bal.index}
d7_counts = pd.Series({a: len(v) for a, v in d7.items()}, name="change_points")
print("Change points per account over the full history (D7):")
print(d7_counts.describe().round(1).to_string())

# %% [markdown]
# We look at a fixed sample of accounts throughout this part, so that every figure shows the same series: the
# account with most D7 change points, the one with none and the largest balance, and three accounts drawn at random.

# %%
rng = np.random.default_rng(RANDOM_STATE)
typical = bal.abs().median(axis=1)
sample_ids = [d7_counts.idxmax(), typical[d7_counts == 0].idxmax() if (d7_counts == 0).any() else typical.idxmax()]
rest = [a for a in bal.index if a not in sample_ids]
sample_ids = [int(a) for a in sample_ids + list(rng.choice(rest, size=3, replace=False))]
print("Sample accounts:", sample_ids)


def plot_change_points(ids, points, title):
    fig, axes = plt.subplots(len(ids), 1, figsize=(13, 2.4 * len(ids)), sharex=True)
    for ax, a in zip(np.atleast_1d(axes), ids):
        ax.plot(bal.columns, bal.loc[a], lw=0.8)
        for p in points[a]:
            ax.axvline(p, color="red", lw=0.9, ls="--")
        ax.set_title(f"Account {a} · {len(points[a])} change points", fontsize=10, loc="left")
    fig.suptitle(title, y=1.0)
    plt.tight_layout()
    plt.show()


plot_change_points(sample_ids, d7, "Sprint 1 detector (D7): change points over the full history")

# %% [markdown]
# The figure shows that D7 fails in both directions. In accounts that live near zero (29, 34 and 39 in the small
# sample) it flags a change almost every month: the balance rises on payday and drains to zero before the next one,
# and because the typical balance is near zero the threshold falls to its €100 floor, which any salary exceeds. These
# are the monthly cycle, not changes of level. In large accounts it misses clear shifts: account 5 jumps by about
# €5 000 in June 2020 and by about €4 000 in July 2021, but its threshold, half its typical balance, is about €5 000,
# so D7 finds nothing. It does catch the obvious jump of account 34 at the end of 2022, together with a one-month peak a
# year earlier that returns to the old level and is not a change of regime.
#
# Two things follow. The monthly cycle has to be taken out before looking for changes, and the size of a change has to
# be judged against how much the account normally moves, not against its typical balance.

# %% [markdown]
# #### Taking the calendar cycle out
#
# We follow the two-step approach of Maddanu, Proietti and Crupi (2025) for daily bank balances: first remove the
# regular part of each series with a robust fit, then look for anomalies in what is left. They fit a quadratic trend
# with one weekly and one monthly harmonic by least trimmed squares. We change two things, both for reasons found in
# our own data:
#
# - Monthly harmonics follow the calendar month, not a fixed 30-day period. In Sprint 1 (§9) a fixed period drifted
#   against real months and made STL unusable; here the phase is the position of the day inside its own month, so
#   payday falls at the same phase every month. We use three monthly harmonics, because the payday cycle is a
#   saw-tooth (a sharp rise and a slow fall), and one weekly harmonic.
# - The level is a rolling median, not a quadratic trend. Our accounts jump between levels, and a smooth trend would
#   bend through the jumps. A centred 91-day median follows each regime and ignores single paydays; we fit the cycle to
#   the balance minus this level, with Huber weights so that large one-off movements do not shape the cycle.
#
# The series we search for changes is the balance minus the fitted cycle. The level stays in it; only the calendar
# pattern is removed.
#
# To judge whether a change is large we also need to know how much each account normally moves. We measure it as the
# spread of the balance around a centred one-year median. A first version used the 91-day median here too, and on the
# medium dataset it failed on savings accounts: they barely move from day to day and grow a little every month, so
# their spread around a three-month median is almost zero and every monthly deposit looked like a large change (one
# account was cut 32 times in three years). We now take the larger of two measures: the spread of the balance around
# a centred one-year median, and the typical change of the monthly median from one month to the next. With either,
# slow steady growth counts as normal movement, while a jump that changes the level for months still stands out.
#
# One limitation remains by construction: the method looks for steps between flat stretches, so an account that grows
# steadily for a long time is still split into a few pieces. Those changes are small and all in the same direction,
# and the next tasks should read them as a trend rather than as separate events.

# %%
K_MONTH = 3                 # harmonics of the calendar month (the payday saw-tooth)
K_WEEK = 1                  # harmonics of the week
LEVEL_WINDOW = 91           # days of the centred rolling median that stands for the level when fitting the cycle
NOISE_WINDOW = 365          # days of the centred rolling median against which normal movement is measured
HUBER_C = 1.345             # Huber tuning constant (95% efficiency under normal errors)


def calendar_design(dates):
    """Harmonics of the day inside its own calendar month and of the day of the week."""
    month_phase = 2 * np.pi * (dates.day.to_numpy() - 1) / dates.days_in_month.to_numpy()
    week_phase = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    cols = [np.ones(len(dates))]
    for k in range(1, K_MONTH + 1):
        cols += [np.cos(k * month_phase), np.sin(k * month_phase)]
    for k in range(1, K_WEEK + 1):
        cols += [np.cos(k * week_phase), np.sin(k * week_phase)]
    return np.column_stack(cols)


def robust_scale(r):
    """Normal-consistent median absolute deviation, with a floor so that a flat account does not give zero."""
    return max(1.4826 * np.median(np.abs(r - np.median(r))), 1.0)


def huber_fit(X, y, c=HUBER_C, iters=50):
    """Linear fit with Huber weights by iteratively reweighted least squares."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        s = robust_scale(r)
        w = np.minimum(1.0, c * s / np.maximum(np.abs(r), 1e-12))
        sw = np.sqrt(w)
        new = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(new, beta, rtol=1e-6, atol=1e-6):
            break
        beta = new
    return beta


def rolling_level(x, window):
    return x.rolling(window, center=True, min_periods=min(window, len(x)) // 3).median()


def remove_cycle(x):
    """Balance minus its fitted calendar cycle."""
    X = calendar_design(x.index)
    beta = huber_fit(X, (x - rolling_level(x, LEVEL_WINDOW)).to_numpy())
    cycle = X[:, 1:] @ beta[1:]                      # the calendar pattern only, without the intercept
    return x - cycle, cycle


def prepared_signal(x, remove=True):
    """The series searched for changes (with or without the cycle) and the size of the account's normal movement."""
    signal = remove_cycle(x)[0] if remove else x
    daily = robust_scale((signal - rolling_level(signal, NOISE_WINDOW)).to_numpy())
    monthly = 1.4826 * np.median(np.abs(signal.resample("MS").median().diff().dropna()))
    return signal, max(daily, monthly)


x = bal.loc[sample_ids[0]].dropna()
adjusted, cycle = remove_cycle(x)
fig, ax = plt.subplots(figsize=(13, 3.2))
ax.plot(x.index, x, lw=0.7, label="balance")
ax.plot(x.index, adjusted, lw=0.9, label="balance without the calendar cycle")
ax.set_title(f"Account {sample_ids[0]}: the calendar cycle removed", loc="left", fontsize=10)
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

# %% [markdown]
# #### Change points with `ruptures`
#
# `ruptures` (Truong, Oudre and Vayatis, 2020) splits a series into segments by minimising the total cost of the
# segments plus a penalty for each new segment. We use:
#
# - PELT, which finds the exact best split for a given penalty and is fast enough for thousands of accounts.
# - The `l1` cost, the sum of absolute deviations from each segment's median. A single large payment moves a median
#   much less than a mean, so one-day spikes do not create segments by themselves.
# - A minimum segment of 30 days, the same window as D7: a regime shorter than our forecast horizon does not matter
#   for the forecast, and it keeps paydays from opening segments.
# - Breakpoints on a 5-day grid (`jump = 5`), which makes the search about 25 times faster for a loss of a few days
#   of precision on the date, small against the 30-day minimum segment.
# - A penalty proportional to log(n), as in the BIC, on the series divided by the account's normal movement, so
#   that one value works for accounts of any size. The factor below is provisional; the calibration that follows chooses it from the data.
#
# We run it on the raw balance and on the balance without the calendar cycle, to see what removing the cycle changes.

# %%
MIN_SIZE = 30               # shortest regime (days)
JUMP = 5                    # breakpoints are searched on a 5-day grid
PEN_FACTOR = 3.0            # provisional; chosen by the calibration below


def change_points_grid(x, remove, pens, jump=JUMP):
    """Change points of one series for every penalty factor in `pens` (the fit is shared)."""
    x = x.dropna()
    if len(x) < 3 * MIN_SIZE:
        return {p: [] for p in pens}
    signal, noise = prepared_signal(x, remove)
    z = (signal.to_numpy() / noise).reshape(-1, 1)
    algo = rpt.Pelt(model="l1", min_size=MIN_SIZE, jump=jump).fit(z)
    return {p: [x.index[b] for b in algo.predict(pen=p * np.log(len(z)))[:-1]] for p in pens}


def ruptures_change_points(x, remove=True, pen_factor=PEN_FACTOR):
    """Dates where a new regime starts (the last breakpoint returned by ruptures is the end of the series)."""
    return change_points_grid(x, remove, [pen_factor])[pen_factor]


cp_raw = {a: ruptures_change_points(bal.loc[a], remove=False) for a in sample_ids}
cp_adj = {a: ruptures_change_points(bal.loc[a], remove=True) for a in sample_ids}
comparison = pd.DataFrame({
    "D7": {a: len(d7[a]) for a in sample_ids},
    "ruptures, raw balance": {a: len(v) for a, v in cp_raw.items()},
    "ruptures, without the cycle": {a: len(v) for a, v in cp_adj.items()},
})
comparison.index.name = "account"
print(comparison.to_string())

# %%
plot_change_points(sample_ids, cp_raw, "ruptures (PELT, l1) on the raw balance, provisional penalty")
plot_change_points(sample_ids, cp_adj, "ruptures (PELT, l1) on the balance without the calendar cycle, provisional penalty")

# %% [markdown]
# #### Choosing the penalty with artificial shifts
#
# The penalty decides how large a change must be before it counts, and we do not want to set it by eye. We have no
# list of true change points, so we create some: we add a permanent shift of known size and date to real accounts and
# check how many of them the method finds. Desai, Kosse and Sharples (2024) test their payment-monitoring models in
# the same way, with transactions they altered on purpose, and Maddanu, Proietti and Crupi (2025) measure their
# level-shift detection on simulated shifts of one to one and a half times the noise of each series.
#
# - Only data up to the first cut (31 December 2021), so that the choice cannot be influenced by the windows we
#   use to judge the forecasts.
# - One shift per account and size, at a random date at least 60 days from either end, up or down at random. Its
#   size is 1, 2 or 3 times the account's normal movement, so that the test means the same thing for small and large
#   accounts.
# - A shift counts as found if the method places a change point within 15 days of it (three steps of the 5-day
#   grid).
# - The price of a low penalty is a method that sees changes everywhere. We measure it as the number of change
#   points per year that the method finds in the same accounts without any artificial shift.
#
# Accounts with less than 180 days of history before the cut, or that barely move (normal movement at its €1 floor),
# are left out: there is nothing to detect in them.

# %%
PEN_GRID = [1, 2, 3, 5, 8, 12, 18]     # penalty factors tried (times log n)
SHIFT_SIZES = [1, 2, 3]                # artificial shifts, in units of the account's normal movement
HIT_TOL = 15                           # days between the artificial shift and a change point for it to count
MIN_HISTORY = 180                      # days of history needed before the cut
CALIB_ACCOUNTS = 200                   # accounts used for the calibration (all of them if there are fewer)


def calibrate_account(acc, seed):
    x = bal.loc[acc, :origins[0]].dropna()
    if len(x) < MIN_HISTORY or prepared_signal(x, True)[1] <= 1.0:
        return []
    r = np.random.default_rng(seed)
    years = len(x) / 365.25
    rows = []
    for remove in (False, True):
        base = change_points_grid(x, remove, PEN_GRID)
        for p in PEN_GRID:
            rows.append({"account": acc, "cycle removed": remove, "pen_factor": p, "shift": 0,
                         "found": np.nan, "change points per year": len(base[p]) / years})
    for size in SHIFT_SIZES:
        tau = int(r.integers(60, len(x) - 60))
        sign = r.choice([-1, 1])
        for remove in (False, True):
            shifted = x.copy()
            shifted.iloc[tau:] += sign * size * prepared_signal(x, remove)[1]
            found = change_points_grid(shifted, remove, PEN_GRID)
            for p in PEN_GRID:
                hit = any(abs((d - x.index[tau]).days) <= HIT_TOL for d in found[p])
                rows.append({"account": acc, "cycle removed": remove, "pen_factor": p, "shift": size,
                             "found": float(hit), "change points per year": np.nan})
    return rows


calib_ids = list(bal.index)
if len(calib_ids) > CALIB_ACCOUNTS:
    calib_ids = list(np.random.default_rng(RANDOM_STATE).choice(calib_ids, size=CALIB_ACCOUNTS, replace=False))
seeds = np.random.default_rng(RANDOM_STATE + 1).integers(0, 2**31, size=len(calib_ids))
results = Parallel(n_jobs=N_JOBS)(delayed(calibrate_account)(a, s) for a, s in zip(calib_ids, seeds))
calib = pd.DataFrame([row for rows in results for row in rows])
print(f"Accounts used in the calibration: {calib.account.nunique()} of {len(calib_ids)}")

recall = (calib[calib["shift"] > 0]
          .pivot_table(index="pen_factor", columns=["cycle removed", "shift"], values="found", aggfunc="mean"))
busy = (calib[calib["shift"] == 0]
        .pivot_table(index="pen_factor", columns="cycle removed", values="change points per year", aggfunc="mean"))
version = {False: "raw", True: "no cycle"}
calib_table = pd.concat(
    [recall.set_axis([f"found {s}x ({version[r]})" for r, s in recall.columns], axis=1),
     busy.set_axis([f"per year ({version[r]})" for r in busy.columns], axis=1)], axis=1).round(2)
print(calib_table.to_string())
save_result(calib_table, "03_s4_change_point_penalty_calibration",
            "Share of artificial shifts found and change points per year, by penalty factor and version")

# %% [markdown]
# Two choices are left, and we make both with this table only.
#
# - Version. We compare the two versions at the same number of change points per year (interpolating between the
#   penalties tried) and keep the one that finds more of the 3-unit shifts on average. Comparing at the same penalty
#   would favour the busier version.
# - Penalty. Lowering the penalty always finds more shifts and always flags more changes. We start from the
#   highest penalty and keep lowering it while each extra change point per year still buys at least half of the best
#   gain seen along the way; the penalty where the gain first falls below that half is the elbow of the curve, and we
#   stop there. Below it, every extra change found comes with many more changes that are not there.
#
# We use the 3-unit shifts because they are the ones large enough to matter for a 30-day level: a shift of one unit is
# within the account's normal movement.

# %%
def mean_recall_at_same_busyness(remove, grid=np.linspace(1.5, 4.0, 11)):
    b, r = busy[remove].to_numpy(), recall[(remove, 3)].to_numpy()
    order = np.argsort(b)
    return float(np.mean(np.interp(grid, b[order], r[order])))


def elbow_penalty(found, per_year):
    """Lower the penalty while each extra change point per year buys at least half of the best gain so far."""
    pens_desc = sorted(found.index, reverse=True)
    gains, chosen, best_gain = [], pens_desc[0], 0.0
    for hi, lo in zip(pens_desc[:-1], pens_desc[1:]):
        d_busy = per_year[lo] - per_year[hi]
        gains.append((hi, lo, (found[lo] - found[hi]) / d_busy if d_busy > 0 else 0.0))
    for hi, lo, g in gains:
        best_gain = max(best_gain, g)
        if g < 0.5 * best_gain:
            break
        chosen = lo
    return chosen, gains


CYCLE_REMOVED = max((False, True), key=mean_recall_at_same_busyness)
PEN_CHOSEN, gains = elbow_penalty(recall[(CYCLE_REMOVED, 3)], busy[CYCLE_REMOVED])
gain_table = pd.DataFrame(gains, columns=["from penalty", "to penalty", "shifts found per extra change per year"])
print(gain_table.round(3).to_string(index=False))
print(f"Version: {version[CYCLE_REMOVED]} · penalty factor {PEN_CHOSEN} · "
      f"{recall.loc[PEN_CHOSEN, (CYCLE_REMOVED, 3)]:.0%} of 3-unit shifts found · "
      f"{busy.loc[PEN_CHOSEN, CYCLE_REMOVED]:.1f} change points per year")
save_result(gain_table.round(4), "03_s4_change_point_penalty_elbow",
            "Gain in shifts found per extra change point per year, between successive penalties")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
ax = axes[0]
for remove, name in ((False, "raw balance"), (True, "without the calendar cycle")):
    ax.plot(busy[remove], recall[(remove, 3)], marker="o", label=name)
    for p in PEN_GRID:
        ax.annotate(str(p), (busy.loc[p, remove], recall.loc[p, (remove, 3)]), fontsize=8,
                    textcoords="offset points", xytext=(4, 4))
ax.scatter([busy.loc[PEN_CHOSEN, CYCLE_REMOVED]], [recall.loc[PEN_CHOSEN, (CYCLE_REMOVED, 3)]], s=180,
           facecolors="none", edgecolors="red", label="chosen")
ax.set(xlabel="change points per year without artificial shifts", ylabel="share of 3-unit shifts found",
       title="Penalty trade-off (labels: penalty factor)")
ax.legend()

# The elbow rule, step by step: the gain of each step down in the penalty against half of the best gain so far
ax = axes[1]
step_gain = np.array([gn for _, _, gn in gains])
half_best = 0.5 * np.maximum.accumulate(step_gain)
kept = [lo >= PEN_CHOSEN for _, lo, _ in gains]
ax.bar([f"{hi} to {lo}" for hi, lo, _ in gains], step_gain, color=["tab:blue" if k else "lightgray" for k in kept])
ax.step(np.arange(len(step_gain)), half_best, where="mid", color="red", ls="--", label="half of the best gain so far")
ax.set(xlabel="lowering the penalty factor", ylabel="3-unit shifts found per extra change point per year",
       title=f"Gain of each step (elbow rule: stop at {PEN_CHOSEN})")
ax.legend()
plt.tight_layout()
save_figure(fig, "03_s4_change_point_penalty_elbow")
plt.show()

# %% [markdown]
# #### How much does the 15-day margin matter?
#
# Counting a shift as found when a change point falls within 15 days of it is generous, and the margin is our choice.
# It cannot be a single day, for two reasons: on the 5-day grid the method can only place a change on every fifth day,
# so with a one-day margin the result would depend on where the shift happens to fall on the grid; and in real
# balances a salary or a large payment next to the shift moves the best split by a few days. To see how much the
# margin drives the result, we repeat the test with breakpoints searched on every day (`jump = 1`), on the same
# accounts and the same artificial shifts, record how far the nearest change point is from each shift, and count
# shifts as found with margins of 2, 5, 10 and 15 days. For each margin we apply the same elbow rule. This uses the
# version chosen above only, because searching every day is several times slower.

# %%
SENS_JUMP = 1
SENS_MARGINS = [2, 5, 10, 15]


def sensitivity_account(acc, seed):
    """Same accounts and shifts as the calibration, breakpoints on every day, distance to the nearest change point."""
    x = bal.loc[acc, :origins[0]].dropna()
    if len(x) < MIN_HISTORY or prepared_signal(x, True)[1] <= 1.0:
        return []
    r = np.random.default_rng(seed)
    years = len(x) / 365.25
    base = change_points_grid(x, CYCLE_REMOVED, PEN_GRID, jump=SENS_JUMP)
    rows = [{"account": acc, "pen_factor": p, "shift": 0, "distance": np.nan,
             "change points per year": len(base[p]) / years} for p in PEN_GRID]
    for size in SHIFT_SIZES:
        tau = int(r.integers(60, len(x) - 60))
        sign = r.choice([-1, 1])
        shifted = x.copy()
        shifted.iloc[tau:] += sign * size * prepared_signal(x, CYCLE_REMOVED)[1]
        found = change_points_grid(shifted, CYCLE_REMOVED, PEN_GRID, jump=SENS_JUMP)
        for p in PEN_GRID:
            dist = min([abs((d - x.index[tau]).days) for d in found[p]], default=np.inf)
            rows.append({"account": acc, "pen_factor": p, "shift": size, "distance": dist,
                         "change points per year": np.nan})
    return rows


if RUN_MARGIN_SENSITIVITY:
    sens_rows = Parallel(n_jobs=N_JOBS)(delayed(sensitivity_account)(a, s) for a, s in zip(calib_ids, seeds))
    sens = pd.DataFrame([r for rows in sens_rows for r in rows])
    sens_busy = sens[sens["shift"] == 0].groupby("pen_factor")["change points per year"].mean()
    shifts3 = sens[sens["shift"] == 3]

    margin_rows = []
    for m in SENS_MARGINS:
        found_m = shifts3.assign(found=shifts3.distance <= m).groupby("pen_factor").found.mean()
        pen_m, _ = elbow_penalty(found_m, sens_busy)
        margin_rows.append({"margin (days)": m, "chosen penalty factor": pen_m,
                            "3-unit shifts found at the chosen penalty": round(found_m[pen_m], 2),
                            "change points per year at the chosen penalty": round(sens_busy[pen_m], 2),
                            f"3-unit shifts found at factor {PEN_CHOSEN}": round(found_m[PEN_CHOSEN], 2)})
    margin_table = pd.DataFrame(margin_rows)
    print(f"Breakpoints on every day, version: {version[CYCLE_REMOVED]}")
    print(margin_table.to_string(index=False))
    save_result(margin_table, "03_s4_change_point_margin_sensitivity", "Breakpoints on every day: chosen penalty and share "
                "of 3-unit shifts found for margins of 2, 5, 10 and 15 days", index=False)

    hit = shifts3[(shifts3.pen_factor == PEN_CHOSEN) & np.isfinite(shifts3.distance) & (shifts3.distance <= 30)]
    print(f"At factor {PEN_CHOSEN}, distance between the true date and the change point found (within 30 days): "
          f"median {hit.distance.median():.0f} days, 75th percentile {hit.distance.quantile(0.75):.0f}, "
          f"90th percentile {hit.distance.quantile(0.9):.0f}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(hit.distance, bins=np.arange(0, 32, 1))
    ax.set(xlabel="days between the artificial shift and the change point found", ylabel="shifts",
           title=f"How precisely the date is found (3-unit shifts, factor {PEN_CHOSEN}, breakpoints on every day)")
    plt.tight_layout()
    plt.show()
else:
    print("Skipped (RUN_MARGIN_SENSITIVITY = False).")

# %% [markdown]
# This check is slow, so it runs only when `RUN_MARGIN_SENSITIVITY` is set to True; the numbers below come from the
# run on the medium dataset. On the medium dataset the margin does not drive the choice: with breakpoints on every day, the elbow rule picks the
# same penalty factor (5) for margins of 2, 5, 10 and 15 days, with 1.8 change points per year. What the margin changes
# is only how many shifts count as found: 74% within 2 days, 79% within 5, 84% within 10 and 88% within 15. The date is
# usually exact: for the shifts found within 30 days, half are placed on the very day and three quarters within one
# day; the remaining tenth are 12 days or more away, mostly where a payday or a large payment sits next to the shift.
# We keep the 5-day grid for the change points at every cut, because searching every day is several times slower and
# would not scale to the large dataset; the next tasks should read each date as accurate to within a few days.

# %%
cp_chosen = {a: ruptures_change_points(bal.loc[a], remove=CYCLE_REMOVED, pen_factor=PEN_CHOSEN) for a in sample_ids}
comparison["ruptures, chosen"] = pd.Series({a: len(v) for a, v in cp_chosen.items()})
print(comparison.to_string())
plot_change_points(sample_ids, cp_chosen, f"ruptures with the chosen setting ({version[CYCLE_REMOVED]}, "
                                          f"penalty factor {PEN_CHOSEN})")

# %% [markdown]
# #### Do change points help to forecast the level?
#
# A natural use of change points is to forecast with the median of the balance since the last change. Before the next
# tasks build on them, we check whether this beats simpler windows. At two inner cuts before 31 December 2021 (60 and
# 30 days before it) we forecast the next 30 days of the calibration accounts with the median since the last change
# point (at most one year back) and with the median of the last 30, 90 and 365 days, scored with the official MAPE and
# the median per-account MAPE.
#
# A first version of this analysis used this comparison to choose the penalty. On the medium dataset it chose the
# lowest penalty tried and cut savings accounts almost every month: the forecast rewards a short window, and the
# lowest penalty is simply the way to get one. That is why the calibration chooses the penalty from the artificial shifts
# alone, and why this comparison only answers the question in its title.

# %%
INNER_CUTS = [origins[0] - pd.Timedelta(days=60), origins[0] - pd.Timedelta(days=30)]
LOOKBACK = 365                         # the level never uses more than one year of history


def regime_level(x, points):
    """Median of the balance since the last change point, at most LOOKBACK days back."""
    start = max([x.index[0], x.index[-1] - pd.Timedelta(days=LOOKBACK - 1)] + [p for p in points if p <= x.index[-1]])
    return float(x.loc[start:].median())


def level_forecast_account(acc):
    rows = []
    for cut_day in INNER_CUTS:
        x = bal.loc[acc, :cut_day].dropna()
        future = bal.loc[acc, cut_day + pd.Timedelta(days=1):cut_day + pd.Timedelta(days=HORIZON)].to_numpy()
        if len(x) < MIN_HISTORY or np.isnan(future).any():
            continue
        found = ruptures_change_points(x, remove=CYCLE_REMOVED, pen_factor=PEN_CHOSEN)
        forecasts = {"median since the last change point": regime_level(x, found)}
        for w in (30, 90, 365):
            forecasts[f"median of the last {w} days"] = float(x.tail(w).median())
        for name, f in forecasts.items():
            rows.append({"account": acc, "cut": cut_day, "forecast type": name, "actual": future, "forecast": f})
    return rows


level_rows = Parallel(n_jobs=N_JOBS)(delayed(level_forecast_account)(a) for a in calib_ids)
level_rows = pd.DataFrame([r for rows in level_rows for r in rows])


def official_mape(group):
    a = np.concatenate(group.actual.to_list())
    f = np.repeat(group.forecast.to_numpy(), HORIZON)
    return 100 * np.mean(np.abs(a - f) / (np.abs(a) + 1.0))


def median_account_mape(group):
    per = [100 * np.mean(np.abs(r.actual - r.forecast) / (np.abs(r.actual) + 1.0)) for r in group.itertuples()]
    return float(np.median(per))


level_scores = pd.DataFrame({
    "MAPE (official)": level_rows.groupby("forecast type").apply(official_mape),
    "median per-account MAPE": level_rows.groupby("forecast type").apply(median_account_mape),
}).sort_values("MAPE (official)")
print(level_scores.round(1).to_string())
save_result(level_scores.round(2), "03_s4_level_forecast_since_change_point",
            "Official and median per-account MAPE at two inner cuts: median since the last change point vs fixed windows")

# %% [markdown]
# On the medium dataset the median since the last change point (official MAPE 217.6%, median per-account MAPE 82.3%)
# beats the medians of the last 90 days (242.1%, 85.6%) and of the last year (272.9%, 93.4%), but not the median of the
# last 30 days (197.9%, 78.0%). As a forecast of the level, change points add nothing to a short window: the most recent
# month already carries the current level. Their use is elsewhere: they say when an account moved to a new level, by
# how much and in which direction, which is what the drain analysis, the anomaly segmentation and the regime levels
# need. The median of the last 30 days is also a simple reference worth keeping for the final pipeline.

# %% [markdown]
# #### Change points at every cut
#
# This is the result the rest of the notebook uses. For every account and every cut we search the history before the
# cut only, and record each change point with the median balance of the 30 days before and after it, the size of the
# change in euros, its direction, and its size in units of the account's normal movement, which decides below whether
# a change is large. A change found close to the cut has fewer than 30 days after it inside the history; its "after"
# median uses the days available. The reserved cut is included: it only uses the history before it.

# %%
def change_point_rows(acc):
    """Every change point of one account at every cut, found with the history before the cut only."""
    rows = []
    for cut_day in origins:
        x = bal.loc[acc, :cut_day].dropna()
        if len(x) < 3 * MIN_SIZE:
            continue
        noise = prepared_signal(x, CYCLE_REMOVED)[1]
        for d in ruptures_change_points(x, remove=CYCLE_REMOVED, pen_factor=PEN_CHOSEN):
            before = float(x.loc[:d - pd.Timedelta(days=1)].tail(MIN_SIZE).median())
            after = float(x.loc[d:].head(MIN_SIZE).median())
            rows.append({"account": acc, "cut": cut_day, "change_point": d, "median_before": before,
                         "median_after": after, "change_eur": after - before,
                         "direction": "up" if after > before else "down", "normal_movement": noise})
    return rows


cp_rows = Parallel(n_jobs=N_JOBS)(delayed(change_point_rows)(a) for a in bal.index)
cps = pd.DataFrame([r for rows in cp_rows for r in rows])
cps["units"] = cps.change_eur.abs() / cps.normal_movement
save_result(cps.round(2), "03_s4_change_points_per_account", "Per account and cut: every change point found with the "
            "history before the cut, with the median before and after, the change in euros and in units of normal "
            "movement, and its direction", index=False)

last_cps = cps[cps.cut == origins[-1]]
per_account = last_cps.groupby("account").size().reindex(bal.index).fillna(0)
cp_summary = pd.Series({
    "accounts with at least one change": int((per_account > 0).sum()),
    "median change points per account": float(per_account.median()),
    "share of changes that go down": round(float((last_cps.direction == "down").mean()), 2),
    "median size of a change (EUR)": round(float(last_cps.change_eur.abs().median()), 0),
}, name=f"last cut ({origins[-1].date()})")
display(cp_summary)
save_result(cp_summary, "03_s4_change_points_summary", "At the last cut: how many accounts change, how often, in "
            "which direction and by how much")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(per_account, bins=np.arange(per_account.max() + 2) - 0.5)
ax.set(xlabel="change points per account (history up to the last cut)", ylabel="accounts",
       title="How many times each account changed level")
plt.tight_layout()
plt.show()

# %% [markdown]
# The detector of Sprint 1 failed in both directions: it flagged the monthly payday cycle as changes in accounts near
# zero (up to 27 in three years) and missed clear jumps in large accounts, because its threshold was tied to the typical
# balance instead of to how much the account normally moves. `ruptures` (PELT, `l1` cost, regimes of at least 30 days),
# run on the balance divided by its normal movement, fixes both. On the medium dataset the setting chosen with
# artificial shifts (raw balance, penalty factor 5) finds 87% of the shifts of three units and flags 1.8 change points
# per year on accounts without artificial shifts; removing the calendar cycle first did not find more shifts at the
# same number of changes, so we keep the raw balance, and the choice does not depend on the 15-day margin. At the last
# cut, 487 of the 500 accounts changed level at least once, five times in the median account, by a median of about
# €1,100, and 43% of the changes go down. Steady growth is still cut into a few pieces, because the method looks for
# steps between flat stretches, and the next part reads those pieces as a trend. As a forecast of the level, the median
# since the last change does not beat the median of the last 30 days: change points describe what happened to an
# account, which is what the rest of this section needs, rather than forecasting it on their own.


# %% [markdown]
# ### 4.2 What kind of change was it? (T2)
#
# A change point says that the level moved, not what happened. In this part we turn the change points into events
# (level changes, peaks that come back, trends, and changes in the last 30 days that the detector cannot see yet),
# measure each event, give it a type, and end with one state per account and cut. The size of each change is read in
# units of the account's normal movement, measured as in 4.1.

# %%
def normal_movement(x):
    """The account's normal movement, as measured for the change points of 4.1."""
    return prepared_signal(x, CYCLE_REMOVED)[1]

# %% [markdown]
# We follow a fixed set of accounts through this part. In the medium dataset these are an account that empties a
# few days before the last cut (328), one that empties on 5 August 2022, the day repaired in Sprint 1 when the calendar
# changed (152), one with several clear steps up and down (45), and one that grows steadily (323), plus two accounts
# drawn at random. In other datasets the named accounts are replaced by random ones.

# %%
rng = np.random.default_rng(RANDOM_STATE)
named = [a for a in (328, 152, 45, 323) if a in bal.index]
others = [a for a in cps.account.unique() if a not in named]
sample_ids = [int(a) for a in named + list(rng.choice(others, size=6 - len(named), replace=False))]
print("Sample accounts:", sample_ids)


def plot_changes(ids, title):
    fig, axes = plt.subplots(len(ids), 1, figsize=(13, 2.4 * len(ids)), sharex=True)
    for ax, a in zip(np.atleast_1d(axes), ids):
        ax.plot(bal.columns, bal.loc[a], lw=0.8)
        pts = last_cps[last_cps.account == a]
        for d, direction in zip(pts.change_point, pts.direction):
            ax.axvline(d, color="tab:green" if direction == "up" else "tab:red", lw=1.4)
        ax.axvline(origins[-1], color="grey", lw=0.8)
        ax.set_title(f"Account {a} · {len(pts)} change points (green up, red down; grey line: last cut)",
                     fontsize=10, loc="left")
    fig.suptitle(title, y=1.0)
    plt.tight_layout()
    plt.show()


plot_changes(sample_ids, "Change points at the last cut")

# %% [markdown]
# #### From change points to events
#
# The change points are the raw material, but some of them only make sense together, and the most recent days before a
# cut have none. Before classifying anything we turn the list of each account, at each cut, into a list of events.
#
# - Large and small changes. We measure each change in units of the account's normal movement, as in the
#   change-point part (4.1). A change of 3 units or more is large: it is the size of the artificial shifts the detector
#   was tuned to find (87% of them found). On the medium dataset half of the changes are below 2.1 units and a quarter
#   above 4.1.
# - Peaks. A large change followed, within 90 days, by a change in the opposite direction that brings the balance
#   back to within a quarter of the first change is one event: money that came in and went out (or the reverse). The
#   detector only sees peaks that last at least 30 days; shorter ones belong to the cleaning of isolated spikes.
# - Trends. Three or more small changes in a row in the same direction, at most 120 days apart, are one event: an
#   account that grows or shrinks steadily and that the detector, which looks for steps between flat stretches, cuts
#   into pieces. A large change breaks a trend.
# - Level changes. The large changes that are not part of a peak.
# - Minor changes. The small changes that are not part of a trend; we keep them but do not classify them.
# - Recent changes. A regime must last 30 days before the detector can see it, so a change in the last 30 days
#   before a cut is invisible to it. We compare the median of the last 7 days with the median since the last change
#   point (at most 90 days back, and stopping 30 days before the cut) and flag a recent change when the difference is
#   of 3 units or more. These are provisional: the account may still come back.
#
# Every threshold above is ours; the table after the next figure shows how the counts move when each of them changes.

# %%
LARGE_UNITS = 3.0           # a change of at least this many units of normal movement is large
PEAK_MAX_DAYS = 90          # most days between the two changes of a peak
PEAK_RETURN = 0.25          # the balance must come back to within this share of the first change
TREND_MIN_STEPS = 3         # least number of small changes in a row that form a trend
TREND_MAX_GAP = 120         # most days between two steps of a trend
RECENT_DAYS = 7             # days at the end of the history that stand for the current balance
RECENT_BLIND = MIN_SIZE     # days before a cut where the detector cannot see a change
RECENT_REF_DAYS = 90        # most days of history used as the reference level


def account_events(g, x, large=LARGE_UNITS, peak_days=PEAK_MAX_DAYS, peak_return=PEAK_RETURN,
                   trend_steps=TREND_MIN_STEPS, trend_gap=TREND_MAX_GAP):
    """Events of one account at one cut, from its change points `g` (sorted by date) and its history `x`."""
    g = g.sort_values("change_point").reset_index(drop=True)
    used = np.zeros(len(g), dtype=bool)
    events = []

    def event(kind, i, j, size):
        first, end = g.loc[i], g.loc[j]
        events.append({"type": kind, "start": first.change_point, "end": end.change_point,
                       "direction": "up" if size > 0 else "down", "size_eur": size,
                       "units": abs(size) / first.normal_movement, "level_before": first.median_before,
                       "level_after": end.median_after})

    for i in range(len(g) - 1):                                         # peaks
        a, b = g.loc[i], g.loc[i + 1]
        if used[i] or a.units < large or a.direction == b.direction:
            continue
        if (b.change_point - a.change_point).days > peak_days:
            continue
        if abs(b.median_after - a.median_before) <= peak_return * abs(a.change_eur):
            used[i] = used[i + 1] = True
            event("peak", i, i + 1, a.change_eur)

    i = 0                                                               # trends
    while i < len(g):
        if used[i] or g.loc[i, "units"] >= large:
            i += 1
            continue
        j = i
        while (j + 1 < len(g) and not used[j + 1] and g.loc[j + 1, "units"] < large
               and g.loc[j + 1, "direction"] == g.loc[i, "direction"]
               and (g.loc[j + 1, "change_point"] - g.loc[j, "change_point"]).days <= trend_gap):
            j += 1
        if j - i + 1 >= trend_steps:
            used[i:j + 1] = True
            event("trend", i, j, g.loc[i:j, "change_eur"].sum())
            i = j + 1
        else:
            i += 1

    for i in range(len(g)):                                             # level changes and minor changes
        if not used[i]:
            event("level change" if g.loc[i, "units"] >= large else "minor change", i, i, g.loc[i, "change_eur"])

    cut_day = x.index[-1]                                               # recent change
    last_cp = g.change_point.max() if len(g) else x.index[0]
    ref_start = max(last_cp, cut_day - pd.Timedelta(days=RECENT_REF_DAYS), x.index[0])
    ref = x.loc[ref_start:cut_day - pd.Timedelta(days=RECENT_BLIND)]
    if len(ref) >= 14:
        noise = normal_movement(x)
        recent = float(x.tail(RECENT_DAYS).median())
        size = recent - float(ref.median())
        if abs(size) / noise >= large:
            events.append({"type": "recent change", "start": x.index[-RECENT_BLIND], "end": cut_day,
                           "direction": "up" if size > 0 else "down", "size_eur": size,
                           "units": abs(size) / noise, "level_before": float(ref.median()),
                           "level_after": recent})
    return events


def events_for(acc, **rules):
    rows = []
    for cut_day in origins:
        x = bal.loc[acc, :cut_day].dropna()
        if len(x) < 3 * MIN_SIZE:
            continue
        g = cps[(cps.account == acc) & (cps.cut == cut_day)]
        for e in account_events(g, x, **rules):
            rows.append({"account": acc, "cut": cut_day, **e})
    return rows


ev_rows = Parallel(n_jobs=N_JOBS)(delayed(events_for)(a) for a in bal.index)
events = pd.DataFrame([r for rows in ev_rows for r in rows])
ev_last = events[events.cut == origins[-1]]
counts = pd.DataFrame({
    "events": ev_last.groupby("type").size(),
    "accounts": ev_last.groupby("type").account.nunique(),
    "share going down": ev_last.groupby("type").direction.apply(lambda d: (d == "down").mean()).round(2),
    "median size (EUR)": ev_last.groupby("type").size_eur.apply(lambda v: v.abs().median()).round(0),
})
print(f"Events at the last cut ({origins[-1].date()}), from {len(last_cps)} change points:")
print(counts.to_string())
save_result(events.assign(cut=events.cut.dt.date, start=events.start.dt.date, end=events.end.dt.date).round(2),
            "03_s4_events_per_account", "Per account and cut: level changes, peaks, trends, minor and recent changes "
            "built from the change points, with direction, size in euros and in units of normal movement",
            index=False)

# %%
colours = {"level change": "tab:purple", "peak": "tab:orange", "trend": "tab:olive", "recent change": "tab:red"}


def plot_events(ids, title):
    fig, axes = plt.subplots(len(ids), 1, figsize=(13, 2.5 * len(ids)), sharex=True)
    for ax, a in zip(np.atleast_1d(axes), ids):
        ax.plot(bal.columns, bal.loc[a], lw=0.8, color="tab:blue")
        e = ev_last[ev_last.account == a]
        for r in e.itertuples():
            if r.type in ("trend", "peak", "recent change"):
                ax.axvspan(r.start, r.end, color=colours[r.type], alpha=0.25)
            elif r.type == "level change":
                ax.axvline(r.start, color=colours[r.type], lw=1.6)
        ax.axvline(origins[-1], color="grey", lw=0.8)
        label = ", ".join(f"{n} {t}" for t, n in e.type.value_counts().items()) or "no events"
        ax.set_title(f"Account {a} · {label}", fontsize=10, loc="left")
    handles = [plt.Line2D([], [], color=c, lw=6, alpha=0.5) for c in colours.values()]
    plt.tight_layout()
    fig.suptitle(title, y=1.03)
    fig.legend(handles, list(colours), loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=4, fontsize=9)
    plt.show()


plot_events(sample_ids, "Events at the last cut (purple lines: level changes; shaded: peaks, trends, recent changes)")

# %% [markdown]
# #### How much the counts depend on our thresholds
#
# We change one threshold at a time, keeping the others at their values above, and count the events of each type at
# the last cut. A rule whose counts swing with small changes of its threshold would need a better reason than the one
# we gave.

# %%
GRID = {
    "large (units)": ("large", [2.0, 3.0, 4.0]),
    "peak: most days": ("peak_days", [60, 90, 120]),
    "peak: return within": ("peak_return", [0.15, 0.25, 0.5]),
    "trend: least steps": ("trend_steps", [2, 3, 4]),
    "trend: most days between steps": ("trend_gap", [90, 120, 180]),
}


def count_at_last_cut(acc, **rules):
    x = bal.loc[acc, :origins[-1]].dropna()
    if len(x) < 3 * MIN_SIZE:
        return []
    g = cps[(cps.account == acc) & (cps.cut == origins[-1])]
    return [e["type"] for e in account_events(g, x, **rules)]


sens_rows = []
for name, (arg, values) in GRID.items():
    for v in values:
        types = Parallel(n_jobs=N_JOBS)(delayed(count_at_last_cut)(a, **{arg: v}) for a in bal.index)
        c = pd.Series([t for ts in types for t in ts]).value_counts()
        sens_rows.append({"threshold": name, "value": v, **{t: int(c.get(t, 0)) for t in
                          ["level change", "peak", "trend", "minor change", "recent change"]}})
threshold_table = pd.DataFrame(sens_rows)
print(threshold_table.to_string(index=False))
save_result(threshold_table, "03_s4_event_threshold_sensitivity", "Events of each type at the last cut when one "
            "threshold changes at a time", index=False)

# %% [markdown]
# #### What each event looks like
#
# To tell the types apart we measure five things for every level change, peak, trend and recent change, always with
# the history up to the cut only.
#
# - Size, in euros, in units of normal movement, and as a share of the level before: a drop of €5 000 means
#   something different in an account of €6 000 and in one of €600 000.
# - Speed: how many days the balance took to cover the middle 80% of the move (from 10% to 90% of the way from the
#   old level to the new one), searched in the 30 days on either side of the change. A drain in one or two days reads
#   differently from one spread over a month.
# - Level after: the median of the 30 days after the change (fewer when the cut comes first), and what is left of
#   the old level, as a share.
# - Activity after: the share of days on which the balance moved after the change, until the cut and at most one
#   year, next to the same share in the 90 days before it; for a recent change, in its last 7 days. An account that
#   keeps moving is still in use; one that stops moving is not. A first version looked only at the 90 days after the
#   change, and an account that was quiet for three months and then moved again for a year was taken as stopped.
# - Return: whether the balance came back to within a quarter of the change from the old level, in the 180 days
#   after the move was complete (30 days after the change) and before the cut, and after how many days.
#
# We also keep how many days of history the account has after the change, because every measure after the change is
# less reliable when the cut comes soon after it.

# %%
SPEED_WINDOW = 30           # days on either side of a change where its speed is measured
ACTIVITY_DAYS = 90          # days before a change used for its activity
ACTIVITY_AFTER_DAYS = 365   # days after a change used for activity (fewer when the cut comes first)
RETURN_SHARE = 0.25         # back to within this share of the change from the old level counts as a return
RETURN_DAYS = 180           # a return counts only within this many days after the move is complete


def moved(x):
    """True on the days when the balance changed by more than one cent."""
    return x.diff().abs() > 0.01


def describe_event(e, x):
    start, end, cut_day = pd.Timestamp(e["start"]), pd.Timestamp(e["end"]), x.index[-1]
    before, after, size = e["level_before"], e["level_after"], e["size_eur"]
    out = {"share_of_level": size / max(abs(before), 1.0),
           "share_left": after / before if before >= 1.0 else np.nan,
           "days_after": (cut_day - end).days}
    w = x.loc[start - pd.Timedelta(days=SPEED_WINDOW):end + pd.Timedelta(days=SPEED_WINDOW)]
    progress = (w - before) / size if size != 0 else w * np.nan
    reached_10 = progress[progress >= 0.1]
    if len(reached_10):
        reached_90 = progress.loc[reached_10.index[0]:][lambda p: p >= 0.9]
        out["speed_days"] = (reached_90.index[0] - reached_10.index[0]).days if len(reached_90) else np.nan
    else:
        out["speed_days"] = np.nan
    if e["type"] == "trend":
        out["speed_days"] = (end - start).days
    m = moved(x)
    out["active_before"] = float(m.loc[start - pd.Timedelta(days=ACTIVITY_DAYS):start - pd.Timedelta(days=1)].mean())
    if e["type"] == "recent change":                       # nothing after a recent change: use its last days
        after_days = m.tail(RECENT_DAYS)
    else:
        after_days = m.loc[end + pd.Timedelta(days=1):end + pd.Timedelta(days=ACTIVITY_AFTER_DAYS)]
    out["active_after"] = float(after_days.mean()) if len(after_days) else np.nan
    if e["type"] == "peak":
        out["returned"], out["days_to_return"] = True, (end - start).days
        return out
    done = end + pd.Timedelta(days=SPEED_WINDOW)           # search for a return once the move is complete
    later = x.loc[done:done + pd.Timedelta(days=RETURN_DAYS)]
    back = later[(later - before).abs() <= RETURN_SHARE * abs(size)]
    out["returned"] = bool(len(back))
    out["days_to_return"] = (back.index[0] - end).days if len(back) else np.nan
    return out


def describe_account(acc):
    rows = []
    for cut_day, g in events[(events.account == acc) & (events.type != "minor change")].groupby("cut"):
        x = bal.loc[acc, :cut_day].dropna()
        for e in g.to_dict("records"):
            rows.append({**e, **describe_event(e, x)})
    return rows


desc_rows = Parallel(n_jobs=N_JOBS)(delayed(describe_account)(a) for a in bal.index)
described = pd.DataFrame([r for rows in desc_rows for r in rows])
save_result(described.assign(cut=described.cut.dt.date, start=pd.to_datetime(described.start).dt.date,
                             end=pd.to_datetime(described.end).dt.date).round(3),
            "03_s4_event_measures", "Per event (level changes, peaks, trends, recent changes) and cut: size, speed, "
            "level after, activity before and after, and whether the balance came back", index=False)

d_last = described[described.cut == origins[-1]]
summary_cols = ["share_of_level", "share_left", "speed_days", "active_before", "active_after", "days_after"]
print("Medians at the last cut, by type and direction:")
print(d_last.groupby(["type", "direction"])[summary_cols].median().round(2).to_string())
print("\nShare that came back before the cut:")
print(d_last[d_last.type != "peak"].groupby(["type", "direction"]).returned.mean().round(2).to_string())

# %% [markdown]
# The drops are where the types we are after should separate. Each point below is a level change or a recent change
# that goes down, at the last cut: how much of the old level is left against how active the account stayed. Drains
# that stop should sit in the bottom-left corner (little left, no movement); drains of an account that stays in use in
# the bottom-right; partial drops higher up.

# %%
drops = d_last[(d_last.direction == "down") & d_last.type.isin(["level change", "recent change"])]
fig, ax = plt.subplots(figsize=(8, 5))
for kind, marker in (("level change", "o"), ("recent change", "^")):
    s = drops[drops.type == kind]
    ax.scatter(s.active_after, s.share_left.clip(-0.5, 1.2), marker=marker, alpha=0.6, label=kind)
for a in [a for a in sample_ids if a in set(drops.account)]:
    r = drops[drops.account == a].iloc[-1]
    ax.annotate(str(a), (r.active_after, min(max(r.share_left, -0.5), 1.2)), fontsize=9,
                textcoords="offset points", xytext=(5, 3))
ax.axhline(0, color="grey", lw=0.8)
ax.set(xlabel="share of days with movement after the drop", ylabel="share of the old level left (clipped)",
       title=f"Drops at the last cut ({len(drops)})")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# #### The types
#
# With these measures each event gets one type. The rules read the picture above.
#
# - Came back: a peak, or a level change after which the balance returned to within a quarter of the change from
#   the old level within 180 days. The money passed through.
# - Parked and left: a drop that takes the account back to within a quarter of its last rise from where it was
#   before that rise (a level change up, or a peak), however long the money stayed; the rise gets the same type. Checking the cases by eye (below) showed accounts that
#   are usually near zero, receive a large amount, keep it for months and then return to near zero; with the 180-day
#   limit alone their drop looked like an emptied account. Possible readings: savings parked for a while, the proceeds
#   of a sale waiting to be used.
# - Drained and stopped: a drop that leaves at most 10% of the old level (or ends below zero), from an old level
#   that was itself large for the account (at least 3 units of its normal movement), and after which the account moves
#   on less than half as many days as before. Possible readings: the account was closed or its holder died. The
#   condition on the old level was added after checking the cases by eye: an account that lives near zero and slips
#   from €600 to a small overdraft has lost almost all its balance in relative terms, but it held little to begin
#   with.
# - Drained, still active: the same drop, but the account keeps moving at least half as often as before. Possible
#   readings: a large purchase or a transfer to another account.
# - Partial drop: a drop that leaves more than 10% of the old level. A large expense, not an emptied account.
# - Moved up: a rise that stays. Possible readings: an inheritance, the sale of an asset, a new salary.
# - Trend up and trend down: steady growth or decline, kept apart from single events.
#
# Activity is compared with the account's own activity before the drop, because no account moves every day (the most
# active move on about 70% of days). A drop found in the last 30 days before the cut is provisional: we keep its type
# but mark it, since the account may still come back. The readings in brackets are hypotheses: the balances show that
# an account emptied and stopped, not why.

# %%
LEFT_MAX = 0.10             # a drop that leaves at most this share of the old level empties the account
STOP_RATIO = 0.5            # activity after below this share of the activity before means the account stopped


def parked_money(d, back_share=RETURN_SHARE):
    """True for a drop that takes the account back to where it was before its last rise, and for that rise."""
    parked = pd.Series(False, index=d.index)
    singles = d[d.type.isin(["level change", "recent change", "peak"])].sort_values("start")
    for _, g in singles.groupby(["account", "cut"]):
        rise = None
        for i, r in g.iterrows():
            if r.direction == "up":
                rise = (i, r)                                 # a peak that rose also sets where the account was
            elif rise is not None and r.type != "peak":
                j, up = rise
                if abs(r.level_after - up.level_before) <= back_share * abs(up.size_eur):
                    parked[i] = True
                    if up.type != "peak":
                        parked[j] = True
    return parked


def classify(d, left_max=LEFT_MAX, stop_ratio=STOP_RATIO):
    """Type of every event in the table of measures `d`."""
    normal = d.size_eur.abs() / d.units                      # the account's normal movement at that cut
    held_money = d.level_before >= LARGE_UNITS * normal      # the old level was itself large for the account
    drained = (d.direction == "down") & ((d.share_left <= left_max) | (d.level_after < 0)) & held_money
    stopped = d.active_after < stop_ratio * d.active_before
    kind = pd.Series("moved up", index=d.index)
    kind[d.direction == "down"] = "partial drop"
    kind[drained & ~stopped] = "drained, still active"
    kind[drained & stopped] = "drained and stopped"
    kind[d.type == "trend"] = np.where(d.direction[d.type == "trend"] == "up", "trend up", "trend down")
    kind[(d.type == "peak") | ((d.type != "trend") & d.returned)] = "came back"
    kind[parked_money(d)] = "parked and left"
    return kind


described["kind"] = classify(described)
described["provisional"] = described.type == "recent change"
d_last = described[described.cut == origins[-1]]
kinds = pd.DataFrame({
    "events": d_last.groupby("kind").size(),
    "accounts": d_last.groupby("kind").account.nunique(),
    "of which recent (provisional)": d_last.groupby("kind").provisional.sum(),
    "median change (EUR)": d_last.groupby("kind").size_eur.median().round(0),
}).fillna(0)
print(f"Types at the last cut ({origins[-1].date()}):")
print(kinds.to_string())

per_cut = described.groupby(["cut", "kind"]).account.nunique().unstack(0).fillna(0).astype(int)
per_cut.columns = [str(c.date()) for c in per_cut.columns]
print("\nAccounts with at least one event of each type, by cut:")
print(per_cut.to_string())
save_result(described.assign(cut=described.cut.dt.date, start=pd.to_datetime(described.start).dt.date,
                             end=pd.to_datetime(described.end).dt.date).round(3),
            "03_s4_event_types", "Per event and cut: the measures of each event and the type given by the rules "
            "above", index=False)

# %% [markdown]
# We check how much the number of drained-and-stopped accounts, the group that matters most for the next steps,
# depends on the two thresholds above and on the size from which a change counts as large, at
# the last cut.

# %%
def drained_stopped_accounts(left_max=LEFT_MAX, stop_ratio=STOP_RATIO, d=None):
    d = d_last if d is None else d
    k = classify(d, left_max, stop_ratio)
    return int(d.loc[k == "drained and stopped", "account"].nunique()), int(d.loc[k == "drained, still active",
                                                                                "account"].nunique())


def last_cut_measures(large):
    """Events and their measures at the last cut with a different size for a large change."""
    rows = []
    for acc in bal.index:
        x = bal.loc[acc, :origins[-1]].dropna()
        if len(x) < 3 * MIN_SIZE:
            continue
        g = cps[(cps.account == acc) & (cps.cut == origins[-1])]
        for e in account_events(g, x, large=large):
            if e["type"] != "minor change":
                rows.append({"account": acc, "cut": origins[-1], **e, **describe_event(e, x)})
    return pd.DataFrame(rows)


rows = []
for v in [0.05, 0.10, 0.20]:
    rows.append({"threshold": "level left at most", "value": v, **dict(zip(
        ["drained and stopped", "drained, still active"], drained_stopped_accounts(left_max=v)))})
for v in [0.33, 0.50, 0.67]:
    rows.append({"threshold": "activity after below (share of before)", "value": v, **dict(zip(
        ["drained and stopped", "drained, still active"], drained_stopped_accounts(stop_ratio=v)))})
for v in [2.0, 3.0, 4.0]:
    rows.append({"threshold": "large change (units)", "value": v, **dict(zip(
        ["drained and stopped", "drained, still active"], drained_stopped_accounts(d=last_cut_measures(v))))})
kind_sensitivity = pd.DataFrame(rows)
print("Accounts at the last cut when one threshold changes:")
print(kind_sensitivity.to_string(index=False))
save_result(kind_sensitivity, "03_s4_type_threshold_sensitivity", "Drained-and-stopped and drained-still-active "
            "accounts at the last cut when one threshold changes at a time", index=False)

# %%
stopped_list = (d_last[d_last.kind == "drained and stopped"]
                .sort_values("size_eur")[["account", "type", "start", "level_before", "level_after", "share_left",
                                          "speed_days", "active_before", "active_after", "provisional"]])
print("Drained-and-stopped accounts at the last cut:")
print(stopped_list.round(2).to_string(index=False))

# %% [markdown]
# #### Checking the cases by eye
#
# Rules this simple need to be read against the series they classify. We plot the four drained-and-stopped accounts
# and the six drained-but-active accounts with the largest drops, with the old and the new level, and look closely at
# account 152, whose drop falls on 5 August 2022, the day repaired in Sprint 1 when the calendar changed.

# %%
def plot_cases(rows, title):
    if len(rows) == 0:
        print(f"{title}: no accounts at the last cut.")
        return
    fig, axes = plt.subplots(len(rows), 1, figsize=(13, 2.5 * len(rows)))
    for ax, r in zip(np.atleast_1d(axes), rows.itertuples()):
        s = bal.loc[r.account].dropna()
        ax.plot(s.index, s, lw=0.8, color="tab:blue")
        ax.axvline(pd.Timestamp(r.start), color="tab:red", lw=1.2)
        ax.axhline(r.level_before, color="grey", lw=0.8, ls="--")
        ax.axhline(r.level_after, color="tab:red", lw=0.8, ls="--")
        ax.axvline(origins[-1], color="grey", lw=0.8)
        ax.set_title(f"Account {r.account} · {r.kind} · €{r.level_before:,.0f} → €{r.level_after:,.0f} · activity "
                     f"{r.active_before:.0%} → {r.active_after:.0%}" + (" · provisional" if r.provisional else ""),
                     fontsize=10, loc="left")
    fig.suptitle(title, y=1.0)
    plt.tight_layout()
    plt.show()


plot_cases(d_last[d_last.kind == "drained and stopped"].sort_values("size_eur"),
           "Drained and stopped (red line: start of the drop; dashed: level before and after)")
plot_cases(d_last[d_last.kind == "drained, still active"].sort_values("size_eur").head(6),
           "Drained, still active: the six largest drops")

# %%
if 152 in bal.index:
    raw152 = pd.read_csv(resolve_path(DATA_PATH)).set_index("ACCOUNT_ID").loc[152]
    raw152.index = pd.to_datetime(raw152.index)
    check = pd.DataFrame({"file as given": raw152.loc["2022-07-31":"2022-08-10"],
                          "after the calendar repair": bal.loc[152, "2022-07-31":"2022-08-10"]}).round(0)
    print("Account 152 around the change of calendar (until 6 August each column holds the previous day's close):")
    print(check.to_string())

# %% [markdown]
# #### The state of each account at each cut
#
# The anomaly segmentation needs one label per account and cut, not a list of events. We give each account the state
# that describes where it stands on the last day of its history:
#
# - Drained and stopped: it has a drained-and-stopped event.
# - New level: its last event that moved the level (moved up, partial drop, drained but active, parked and left)
#   happened in the 180 days before the cut, so that a fixed window of a year would mix the old level with the new.
# - Steady trend: it is in a trend that ended less than 90 days before the cut.
# - No recent change: none of the above. These accounts follow the segmentation of Sprint 1.
#
# Changes found in the last 30 days are provisional and are marked as such. We also keep the date of the last change,
# the median balance since then and the dates of the last trend, which the anomaly groups of 4.3 use.

# %%
NEW_LEVEL_DAYS = 180        # a change of level in this many days before the cut makes the level new
TREND_RECENT_DAYS = 90      # a trend that ended this many days before the cut is still going
LEVEL_KINDS = ["moved up", "partial drop", "drained, still active", "parked and left"]


def account_state(acc, new_days=NEW_LEVEL_DAYS):
    rows = []
    for cut_day in origins:
        x = bal.loc[acc, :cut_day].dropna()
        if len(x) < 3 * MIN_SIZE:
            continue
        g = described[(described.account == acc) & (described.cut == cut_day)]
        moves = g[g.kind.isin(LEVEL_KINDS + ["drained and stopped"])].sort_values("start")
        last_move = moves.iloc[-1] if len(moves) else None
        trends = g[g.kind.isin(["trend up", "trend down"])]
        if (g.kind == "drained and stopped").any():
            state = "drained and stopped"
        elif last_move is not None and (cut_day - pd.Timestamp(last_move.start)).days <= new_days:
            state = "new level"
        elif len(trends) and (cut_day - pd.Timestamp(trends.end.max())).days <= TREND_RECENT_DAYS:
            state = "steady trend"
        else:
            state = "no recent change"
        since = pd.Timestamp(last_move.start) if last_move is not None else x.index[0]
        last_trend = trends.loc[pd.to_datetime(trends.end).idxmax()] if len(trends) else None
        rows.append({"account": acc, "cut": cut_day, "state": state,
                     "last_change": since if last_move is not None else pd.NaT,
                     "last_change_kind": last_move.kind if last_move is not None else None,
                     "provisional": bool(last_move.provisional) if last_move is not None else False,
                     "median_since_last_change": float(x.loc[since:].median()),
                     "trend_start": pd.Timestamp(last_trend.start) if last_trend is not None else pd.NaT,
                     "trend_end": pd.Timestamp(last_trend.end) if last_trend is not None else pd.NaT,
                     "trend_direction": last_trend.direction if last_trend is not None else None})
    return rows


state_rows = Parallel(n_jobs=N_JOBS)(delayed(account_state)(a) for a in bal.index)
states = pd.DataFrame([r for rows in state_rows for r in rows])
state_counts = states.pivot_table(index="state", columns="cut", values="account", aggfunc="count").fillna(0).astype(int)
state_counts.columns = [str(c.date()) for c in state_counts.columns]
print("Accounts in each state, by cut:")
print(state_counts.to_string())
print(f"\nOf the new levels at the last cut, provisional (found in the last 30 days): "
      f"{int(states[(states.cut == origins[-1]) & (states.state == 'new level')].provisional.sum())}")
save_result(states.round(2), "03_s4_account_state_per_cut",
            "Per account and cut: state (drained and stopped, new level, steady trend, no recent change), date and "
            "type of the last change of level and the median balance since then", index=False)

rows = []
for d in (90, 180, 365):
    s = pd.Series([r["state"] for r in sum(Parallel(n_jobs=N_JOBS)(delayed(account_state)(a, d) for a in bal.index),
                                              []) if r["cut"] == origins[-1]]).value_counts()
    rows.append({"days for a new level": d, **s.to_dict()})
print("\nStates at the last cut for other windows of a new level:")
print(pd.DataFrame(rows).fillna(0).to_string(index=False))

# %% [markdown]
# Turning change points into events gives a readable picture of the accounts. Large changes (at least 3 units of the
# account's normal movement) are level changes or, when the balance comes back within 90 days, peaks; runs of small
# changes in one direction are trends; and a separate check finds changes in the last 30 days before a cut, which the
# detector cannot see. Each event gets a type from five measures: size, speed, level after, activity after and return.
# On the medium dataset most changes pass through: at the last cut 248 accounts have money that came back within six
# months and 50 have money that stayed for months and then left.
#
# Drained and stopped is rare: two accounts at the last cut, 328 (from about €132,000 to zero in November 2022,
# provisional) and 152 (from about €21,000 to an overdraft of €7,200 on 5 August 2022, almost no movement since), and
# the count stays at one or two for every threshold we tried. The drop of account 152 falls on the day repaired when
# the calendar changed, but the overdraft is already in the columns that were not repaired, so the drop is real; the
# repair only decides whether it happened on the 5th or the 6th. Drained but still active is a group of about 17
# accounts, large drops after which the account keeps being used, but its size depends on how little must be left for
# a drop to count as a drain (8 to 28 accounts for 5% to 20%).
#
# Checking the cases by eye changed three rules: money that is parked for months and then leaves is its own type,
# activity after a drop is measured over up to a year, and a drain must start from a level that was large for the
# account. Without them, four accounts were called drained and stopped, and two of them were not. The readings remain
# hypotheses: the balances show that an account emptied and stopped, not that it was closed or that its holder died,
# and the same holds for purchases, inheritances or parked savings.

# %% [markdown]
# ### 4.3 Do the anomaly groups forecast better? (T3)
#
# Sprint 2 added a 20% flag to the segment rule and two guards to the near-zero forecast, all chosen by hand on the
# folds where they were scored. In this part we replace them with groups built from the states of 4.2, give the
# anomaly groups forecasts of their own, and compare the result with the Sprint 2 pipeline of section 3.

# %% [markdown]
# #### The new segmentation
#
# Each account now gets one group at each cut. The anomaly groups come first and are kept apart:
#
# - drained and stopped;
# - new level, 30 days or more: the last change of level happened between 30 and 180 days before the cut, so the
#   detector has dated it;
# - new level, last 30 days: the change is in the blind spot of the detector, flagged by the median of the last 7
#   days, and provisional; we do not know its exact day yet;
# - steady trend.
#
# The accounts with no recent change go through the segment rule of Sprint 1 (dormant, near-zero or overdraft, stable
# positive, volatile positive) without the 20% condition that Sprint 2 added. That condition moved a stable account to
# the near-zero group when its lowest balance of the last year had been below 20% of its median. It was a hand-made
# detector of change, chosen on the same folds where it was scored; the states of the previous section now do that
# job with a method we can describe and test.

# %%
SPECIAL = ["drained and stopped", "new level, 30 days or more", "new level, last 30 days", "steady trend"]


def state_table(o):
    """The state columns of every account at cut o, in the order of the balance matrix."""
    s = states[states.cut == o].set_index("account").reindex(bal.index)
    s["state"] = s["state"].fillna("no recent change")
    s["provisional"] = s["provisional"].fillna(False).astype(bool)
    return s


def new_groups(o):
    """Group of every account at cut o: anomaly group first, Sprint 1 rule (without the 20% flag) for the rest."""
    s = state_table(o)
    base = segments(B[:, :cut[o]])
    st, prov = s["state"].to_numpy(), s["provisional"].to_numpy()
    grp = base.copy()
    grp[st == "drained and stopped"] = "drained and stopped"
    grp[(st == "new level") & ~prov] = "new level, 30 days or more"
    grp[(st == "new level") & prov] = "new level, last 30 days"
    grp[st == "steady trend"] = "steady trend"
    return grp, base


groups = {o: new_groups(o) for o in origins}
seg_s2 = {o: segments_v2(B[:, :cut[o]]) for o in origins}
GROUP_ORDER = SPECIAL + ["dormant", "near-zero / overdraft", "stable positive", "volatile positive"]
sizes = pd.DataFrame({str(o.date()): pd.Series(groups[o][0]).value_counts() for o in origins}).reindex(GROUP_ORDER)
sizes = sizes.fillna(0).astype(int)
sizes_s2 = pd.DataFrame({str(o.date()): pd.Series(seg_s2[o]).value_counts() for o in origins}).fillna(0).astype(int)
print("Accounts in each new group, by cut (the last column is the reserved fold, counted but never scored):")
display(sizes)
print("Sprint 2 segments, by cut:")
display(sizes_s2)
save_result(sizes, "03_s4_anomaly_group_sizes", "Accounts in each group of the new segmentation (anomaly groups, then "
            "the Sprint 1 rule without the 20% flag), by cut")

# %% [markdown]
# How many accounts change group compared with Sprint 2? The table crosses the Sprint 2 segment (rows) with the new
# group (columns), summed over the four tuning folds, and the line below it gives the share of accounts that moved in
# each fold. We also count how many of the accounts that the 20% flag sent to the near-zero group are now in an anomaly
# group, which tells us whether the flag and the states were catching the same accounts.

# %%
cross = sum(pd.crosstab(pd.Series(seg_s2[o], name="Sprint 2 segment"), pd.Series(groups[o][0], name="new group"))
            .reindex(index=GROUP_ORDER[4:], columns=GROUP_ORDER).fillna(0) for o in TUNING).astype(int)
cross = cross.loc[cross.sum(1) > 0, cross.sum(0) > 0]
display(cross)

moves_rows = []
for o in origins:
    grp, base = groups[o]
    flagged = (seg_s2[o] == "near-zero / overdraft") & (base == "stable positive")
    moves_rows.append({"cut": str(o.date()), "accounts that change group": int((grp != seg_s2[o]).sum()),
                       "share (%)": 100 * (grp != seg_s2[o]).mean(),
                       "flagged by the 20% rule": int(flagged.sum()),
                       "of which now in an anomaly group": int((flagged & np.isin(grp, SPECIAL)).sum()),
                       "of which now stable positive": int((flagged & (grp == "stable positive")).sum())})
moves = pd.DataFrame(moves_rows).set_index("cut")
display(moves.round(1))
save_result(cross, "03_s4_anomaly_group_vs_sprint2", "Sprint 2 segment against the new group, accounts summed over "
            "the four tuning folds")
save_result(moves, "03_s4_anomaly_group_changes", "Per cut: accounts that change group against Sprint 2, and what "
            "happened to the accounts flagged by the 20% rule")

# %% [markdown]
# Most of the accounts that the 20% flag sent to the near-zero group are back in the stable group, so we look at them.
# For the last tuning cut we plot the four that spent the fewest days below 20% of their median during the last year
# and the four that spent the most, with the 30 days that followed the cut.

# %%
o_fl = TUNING[-1]
e_fl = cut[o_fl]
R_fl = B[:, e_fl - 365:e_fl]
med_fl = np.nanmedian(R_fl, 1)
flag_rows = []
for o in TUNING:
    grp, base = groups[o]
    m = (seg_s2[o] == "near-zero / overdraft") & (base == "stable positive") & (grp == "stable positive")
    R = B[:, cut[o] - 365:cut[o]]
    below = np.sum(R < 0.2 * np.nanmedian(R, 1)[:, None], 1)
    flag_rows += [{"cut": str(o.date()), "account": bal.index[i], "days below 20% of the median": int(below[i])}
                  for i in np.where(m)[0]]
flagged_back = pd.DataFrame(flag_rows)
print(f"{len(flagged_back)} cases over the four tuning cuts, {flagged_back.account.nunique()} distinct accounts; "
      f"days below 20% of the median: median {flagged_back['days below 20% of the median'].median():.0f}, "
      f"{100 * (flagged_back['days below 20% of the median'] <= 3).mean():.0f}% with 3 days or fewer")
save_result(flagged_back, "03_s4_rule20_flagged_now_stable", "Accounts flagged by the 20% rule that are stable under "
            "the new segmentation, with the days spent below 20% of their median in the last year", index=False)

last = flagged_back[flagged_back.cut == str(o_fl.date())].sort_values("days below 20% of the median")
pick = pd.concat([last.head(4), last.tail(4)]).drop_duplicates("account")
fig, axes = plt.subplots(len(pick), 1, figsize=(12, 2.3 * len(pick)), squeeze=False)
for ax, r in zip(axes[:, 0], pick.itertuples()):
    i = bal.index.get_loc(r.account)
    ax.plot(bal.columns[e_fl - 365:e_fl], R_fl[i], lw=0.8, color="tab:blue", label="last year (history)")
    ax.plot(bal.columns[e_fl:e_fl + HORIZON], B[i, e_fl:e_fl + HORIZON], lw=1.0, color="black",
            label="30 days to forecast")
    ax.axhline(med_fl[i], color="tab:green", lw=0.8, ls="--", label="median of the year")
    ax.axhline(0.2 * med_fl[i], color="tab:red", lw=0.8, ls=":", label="20% of the median")
    ax.axvline(bal.columns[e_fl], color="grey", lw=0.6)
    ax.set_title(f"Account {r.account}: {r[3]} days below the red line in the last year", fontsize=9, loc="left")
axes[0, 0].legend(fontsize=7, ncol=4, loc="upper left")
plt.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "03_s4_rule20_flagged_accounts.png", dpi=110)
plt.show()

# %% [markdown]
# None of these accounts looks anomalous. They are salary accounts: the balance jumps when the salary arrives and
# falls until the next one. In one month the balance fell lower than usual, or the low days belong to a level that
# ended almost a year before the cut, and that was enough for the flag to treat the account as near zero for a whole
# year. The one account that is drifting towards zero (349) is still cyclical; it is hard to forecast, not anomalous.
#
# The comparison of the whole pipeline below measures what dropping the flag does on its own (the pipeline "Sprint 1
# rule, no 20% flag" against Sprint 2). Over the four tuning folds it changes the official MAPE by +1.7 points (95%
# interval −0.5 to +4.8), the median per-account MAPE by −0.7 points (−2.4 to +0.4) and the mean absolute error by
# −€31 (−€57 to −€9). On the MAPE measures none of the differences can be told apart from luck; only the small gain in
# euros lies outside it. The flag was chosen while looking at the folds where it was scored, and the accounts it
# catches are mostly ordinary salary accounts that touched the threshold once. We drop the 20% flag and keep the
# simpler rule. Strictly, rule 12 accepts a change only when it wins; here we apply it to a rule that should not have
# entered without passing it, and between two versions that do equally well on the MAPE we keep the one that was not
# tuned on the test folds.


# %% [markdown]
# #### Forecasts for the anomaly groups
#
# Each anomaly group needs its own forecast. We fixed the default of each group before looking at any result, from
# what the previous sections taught us, and we score the alternatives next to it.
#
# - Drained and stopped: the last balance, which is exact for an account that no longer moves. Alternative: zero.
# - New level, 30 days or more: the median since the change, which uses only the new level and as many days of it
#   as there are. Alternatives: the median of the last 30 days (which the change-point section found slightly better,
#   on two folds and without a bootstrap) and the normal segment of the account, as if the change had not happened.
# - New level, last 30 days: here the median of the last 30 days mixes the old level with the new one, and the date
#   of the change is not known. We estimate it: inside the last 30 days we take the day that best splits the last 60
#   days into a before and an after (the split with the smallest sum of absolute deviations from the median of each
#   part, with at least 3 days after it), and forecast the median since that day. Alternatives: the median of the last
#   7 days (the measure that flagged the change), the median of the last 30 days, and the normal segment.
#
# A plain median ignores what Sprint 2 learned about the MAPE: over-forecasting a small balance costs far more than
# under-forecasting it. Many accounts on a new level live near zero, so for both new-level groups we add two
# alternatives that take this into account: the MAPE-weighted median since the change (section 4 of notebook 02), and
# the default median for every account except those that the Sprint 1 rule puts in the near-zero group, which keep the
# near-zero strategy.
# - Steady trend: a forecast that continues the trend. The level is the median of the last 30 days, which is less
#   exposed to the salary cycle than a single day, and the slope is measured in euros per day on the weekly medians
#   since the trend began, as the median of the slopes between every pair of weeks (the Theil–Sen estimator, which a
#   single peak cannot pull). The forecast is the level plus the slope times the days ahead, counted from the middle of
#   the 30 days. Alternatives: a damped trend, whose daily increments shrink by a factor of 0.98 each day, the last
#   balance, the median of the last 30 days, and the mean daily rate of change since the trend began applied to the
#   last balance and compounded day by day, which is how the trend would be read as a percentage.

# %%
def median_since(T, start_col, weighted=False):
    """Per account: median of the balances from column start_col (inclusive) to the end of T; with weighted=True the
    MAPE-weighted median of Sprint 2 (small balances count more)."""
    cols = np.arange(T.shape[1])
    keep = cols[None, :] >= start_col[:, None]
    X = np.where(keep, T, np.nan)
    return weighted_median_inv(X) if weighted else np.nanmedian(X, 1)


def estimate_recent_start(T, ids, window=60, blind=RECENT_BLIND, min_after=3):
    """For each account in ids: column where a change inside the last `blind` days most likely started."""
    out = np.full(N_ACC, T.shape[1] - blind)
    for i in ids:
        W = T[i, -window:]
        best, best_s = np.inf, window - blind
        for s in range(window - blind, window - min_after + 1):
            a, b = W[:s], W[s:]
            if np.isfinite(a).sum() < 3 or np.isfinite(b).sum() < 1:
                continue
            cost = np.nansum(np.abs(a - np.nanmedian(a))) + np.nansum(np.abs(b - np.nanmedian(b)))
            if cost < best:
                best, best_s = cost, s
        out[i] = T.shape[1] - window + best_s
    return out


def theil_sen_slope(x, block=7):
    """Slope (per day) of the median of the pairwise slopes between weekly medians of x."""
    n = len(x) // block
    if n < 2:
        return 0.0
    W = x[len(x) - n * block:].reshape(n, block)
    med = np.nanmedian(W, 1)
    t = np.arange(n) * block
    ok = np.isfinite(med)
    t, med = t[ok], med[ok]
    i, j = np.triu_indices(len(t), 1)
    return float(np.median((med[j] - med[i]) / (t[j] - t[i]))) if len(i) else 0.0


def mean_daily_rate(x):
    """Mean of the daily rates of change (x_t - x_{t-1}) / x_{t-1} over the days with a positive previous balance."""
    prev, diff = x[:-1], np.diff(x)
    ok = np.isfinite(prev) & np.isfinite(diff) & (prev > 1.0)
    return float(np.mean(diff[ok] / prev[ok])) if ok.any() else 0.0


DAMPING = 0.98
LAG = 14.5                  # days from the middle of the last 30 days to the cut


def anomaly_options(o, grp):
    """Every candidate forecast for the accounts of the anomaly groups at cut o, as (accounts, HORIZON) matrices."""
    e = cut[o]
    T = B[:, :e]
    s = state_table(o)
    last = T[:, -1]
    rep = lambda v: np.repeat(fill(v, last)[:, None], HORIZON, 1)
    h = np.arange(1, HORIZON + 1)

    since_col = np.array([col_index.get(d, 0) if pd.notna(d) else 0 for d in s["last_change"]])
    recent_ids = np.where(grp == "new level, last 30 days")[0]
    recent_col = estimate_recent_start(T, recent_ids)

    trend_lin = np.repeat(last[:, None], HORIZON, 1).astype(float)
    trend_damp, trend_rate = trend_lin.copy(), trend_lin.copy()
    lvl30 = fill(np.nanmedian(T[:, -30:], 1), last)
    slopes = np.full(N_ACC, np.nan)
    for i in np.where(grp == "steady trend")[0]:
        start = col_index.get(s["trend_start"].iloc[i], e - 90) if pd.notna(s["trend_start"].iloc[i]) else e - 90
        x = T[i, start:]
        b = theil_sen_slope(x)
        slopes[i] = b
        k = h + LAG
        trend_lin[i] = lvl30[i] + b * k
        trend_damp[i] = lvl30[i] + b * DAMPING * (1 - DAMPING ** k) / (1 - DAMPING)
        trend_rate[i] = last[i] * (1 + mean_daily_rate(x)) ** h

    opts = {
        "last balance": rep(last), "zero": np.zeros((N_ACC, HORIZON)),
        "median of last 7 days": rep(np.nanmedian(T[:, -7:], 1)),
        "median of last 30 days": rep(lvl30),
        "median since the change": rep(median_since(T, since_col)),
        "median since the estimated day": rep(median_since(T, recent_col)),
        "weighted median since the change": rep(median_since(T, since_col, weighted=True)),
        "weighted median since the estimated day": rep(median_since(T, recent_col, weighted=True)),
        "linear trend": trend_lin, "damped trend": trend_damp, "compounded daily rate": trend_rate,
    }
    return opts, {"recent_col": recent_col, "slope": slopes}


KEEP_NEAR = ", near-zero accounts keep their segment"
GROUP_OPTIONS = {
    "drained and stopped": ["last balance", "zero"],
    "new level, 30 days or more": ["median since the change", "median of last 30 days",
                                   "weighted median since the change", "median since the change" + KEEP_NEAR],
    "new level, last 30 days": ["median since the estimated day", "median of last 7 days", "median of last 30 days",
                                "weighted median since the estimated day",
                                "median since the estimated day" + KEEP_NEAR],
    "steady trend": ["linear trend", "damped trend", "last balance", "median of last 30 days",
                     "compounded daily rate"],
}
DEFAULT = {g: opts[0] for g, opts in GROUP_OPTIONS.items()}      # chosen before looking at the results


# %% [markdown]
# #### The pipelines we compare
#
# We score these versions of the whole pipeline on every account of the four tuning folds, with the last balance and
# the median of the last 30 days as references:
#
# - Sprint 2: the rebuilt pipeline of section 3, with the 20% flag;
# - Sprint 1 rule, no 20% flag: the same strategies, segments by the Sprint 1 rule; it shows what dropping the flag
#   does on its own;
# - no 20% flag, drained accounts on last balance: the previous version with the one anomaly forecast we adopt (below),
#   and its versions without one or both guards, which review the two guards of Sprint 2;
# - T3 (anomaly groups): the anomaly groups with their default forecasts, and the Sprint 1 rule without the flag for
#   the rest; the gate of the near-zero profile is tuned on the near-zero accounts with no recent change; and its
#   versions without one or both guards.
#
# For the anomaly groups we also keep every alternative forecast, and "normal segment" stands for the forecast the
# account would get from the Sprint 1 rule without the flag, as if nothing had happened to it.

# %%
PIPE_S2 = "Sprint 2"
PIPE_S1 = "Sprint 1 rule, no 20% flag"
PIPE_T3 = "T3 (anomaly groups)"
PIPE_ADOPTED = "no 20% flag, drained accounts on last balance"
GUARD_VARIANTS = {"T3 without guards": (False, False), "T3, range guard only": (True, False),
                  "T3, level-shift guard only": (False, True)}
ADOPTED_GUARD_VARIANTS = {"adopted, without guards": (False, False), "adopted, range guard only": (True, False),
                          "adopted, level-shift guard only": (False, True)}

fc, opt_fc, extras = {}, {}, {}
for o in TUNING:
    e = cut[o]
    grp, base = groups[o]
    no_change = ~np.isin(grp, SPECIAL)
    nz = base == "near-zero / overdraft"
    drained = grp == "drained and stopped"
    F_s1 = pipeline(o, base, GUARDS_ON)
    opts, extras[o] = anomaly_options(o, grp)
    opts["normal segment"] = F_s1
    for name in ("median since the change", "median since the estimated day"):
        opts[name + KEEP_NEAR] = np.where(nz[:, None], F_s1, opts[name])
    opt_fc[o] = opts

    def t3(guard):
        F = pipeline(o, base, guard, near=near_forecast(e, nz & no_change, guard))
        for g_name, name in DEFAULT.items():
            m = grp == g_name
            F[m] = opts[name][m]
        return F

    fc[o] = {"naive (last value)": naive[o], "median of last 30 days": opts["median of last 30 days"],
             PIPE_S2: REFERENCES["Sprint 2 pipeline"][o], PIPE_S1: F_s1,
             PIPE_ADOPTED: pipeline(o, base, GUARDS_ON, drained=drained),
             **{name: pipeline(o, base, gd, drained=drained) for name, gd in ADOPTED_GUARD_VARIANTS.items()},
             PIPE_T3: t3(GUARDS_ON), **{name: t3(gd) for name, gd in GUARD_VARIANTS.items()}}
    print(f"{fold_name(o)}: pipelines assembled ({time.time() - t_start:.0f}s)")

SYSTEMS = list(fc[TUNING[0]])
sums = {name: {o: account_sums(actual[o], fc[o][name]) for o in TUNING} for name in SYSTEMS}

# %% [markdown]
# #### Which forecast for each anomaly group?
#
# Before looking at the whole pipeline we score each anomaly group on its own: every candidate forecast against what
# Sprint 2 gave the same accounts. The groups are small, so these numbers move a lot from fold to fold and the
# intervals are wide; we read them as a direction, not as a verdict. The table gives the mean over the four tuning
# folds and the mean number of accounts per fold.

# %%
grp_rows, grp_cmp_rows = [], []
for g, names in GROUP_OPTIONS.items():
    masks = {o: groups[o][0] == g for o in TUNING}
    n_acc = np.mean([masks[o].sum() for o in TUNING])
    if n_acc == 0:
        continue
    cands = names + ["normal segment"]
    for name in cands + [PIPE_S2]:
        for o in TUNING:
            m = masks[o]
            if not m.any():
                continue
            F = fc[o][PIPE_S2] if name == PIPE_S2 else opt_fc[o][name]
            grp_rows.append({"group": g, "forecast": name, "fold": fold_name(o), "accounts": int(m.sum()),
                             **evaluate(actual[o][m], F[m], naive[o][m])})
    s2_sums = {o: sums[PIPE_S2][o] for o in TUNING}
    for name in cands:
        c_sums = {o: account_sums(actual[o], opt_fc[o][name]) for o in TUNING}
        comp, wins, nf = compare(c_sums, s2_sums, masks)
        grp_cmp_rows.append({"group": g, "forecast": name, "default": name == DEFAULT[g],
                             "accounts per fold": n_acc, "folds won (of 4)": wins,
                             "official MAPE difference (p.p.)": comp.loc["MAPE (official)", "difference"],
                             "ci95 low": comp.loc["MAPE (official)", "ci95 low"],
                             "ci95 high": comp.loc["MAPE (official)", "ci95 high"],
                             "median per-account difference (p.p.)": comp.loc["median per-account MAPE", "difference"],
                             "MAE difference (EUR)": comp.loc["MAE (EUR)", "difference"],
                             "MAE ci95 low": comp.loc["MAE (EUR)", "ci95 low"],
                             "MAE ci95 high": comp.loc["MAE (EUR)", "ci95 high"]})
grp_res = pd.DataFrame(grp_rows)
grp_summary = grp_res.groupby(["group", "forecast"], sort=False)[["accounts"] + METRICS].mean()
grp_cmp = pd.DataFrame(grp_cmp_rows).set_index(["group", "forecast"])
display(grp_summary.round(1))
print("Against the Sprint 2 forecast of the same accounts (candidate minus Sprint 2; negative is better):")
display(grp_cmp.round(2))
save_result(grp_res, "03_s4_anomaly_group_forecasts_by_fold", "Per anomaly group, forecast and tuning fold: all "
            "measures on the accounts of the group", index=False)
save_result(grp_summary, "03_s4_anomaly_group_forecasts", "Per anomaly group and forecast: mean over the four tuning "
            "folds, with the Sprint 2 forecast of the same accounts")
save_result(grp_cmp, "03_s4_anomaly_group_forecasts_bootstrap", "Per anomaly group and forecast: paired difference "
            "against Sprint 2 on the same accounts, 95% bootstrap interval and folds won")

# %% [markdown]
# For the accounts whose change happened in the last 30 days, we also check how far the estimated day of the change
# is from the cut, and we plot a few of them at the last tuning cut with the forecasts of their group; the trend
# accounts are plotted the same way.

# %%
o_plot = TUNING[-1]
e_plot = cut[o_plot]
grp_plot = groups[o_plot][0]
rec_ids = np.where(grp_plot == "new level, last 30 days")[0]
if len(rec_ids):
    days_back = e_plot - extras[o_plot]["recent_col"][rec_ids]
    print(f"Estimated start of the recent change, days before the cut ({fold_name(o_plot)}): "
          f"median {np.median(days_back):.0f}, quartiles {np.percentile(days_back, 25):.0f}–"
          f"{np.percentile(days_back, 75):.0f}")


def plot_group(g, names, max_plots=6):
    ids = np.where(grp_plot == g)[0][:max_plots]
    if not len(ids):
        return
    fig, axes = plt.subplots(len(ids), 1, figsize=(13, 2.6 * len(ids)))
    dates_hist = bal.columns[e_plot - 120:e_plot]
    dates_fut = bal.columns[e_plot:e_plot + HORIZON]
    for ax, i in zip(np.atleast_1d(axes), ids):
        ax.plot(dates_hist, B[i, e_plot - 120:e_plot], color="tab:blue", lw=0.9, label="history")
        ax.plot(dates_fut, actual[o_plot][i], color="black", lw=0.9, label="actual")
        for name in names:
            ax.plot(dates_fut, opt_fc[o_plot][name][i], lw=1.4, label=name)
        ax.plot(dates_fut, fc[o_plot][PIPE_S2][i], lw=1.0, ls="--", color="grey", label=PIPE_S2)
        if g == "new level, last 30 days":
            ax.axvline(bal.columns[extras[o_plot]["recent_col"][i]], color="tab:red", lw=0.8)
        ax.set_title(f"Account {bal.index[i]} · {g}", fontsize=10, loc="left")
    np.atleast_1d(axes)[0].legend(fontsize=8, ncol=4, loc="upper left")
    plt.tight_layout()
    plt.show()


plot_group("steady trend", GROUP_OPTIONS["steady trend"])
plot_group("new level, last 30 days", GROUP_OPTIONS["new level, last 30 days"])

# %% [markdown]
# #### What we take from the anomaly groups
#
# On the official MAPE, no new forecast beats what Sprint 2 already gave the same accounts, with one exception. The
# reason is the asymmetry of the measure: on a balance of €10, forecasting €0 costs 91% and forecasting €1,000 costs
# 9,000%. Many accounts on a new level live near zero, and a median of their recent balances lands above the actual
# balance on enough days to dominate the score. The models of Sprint 2 (ARIMA for the stable accounts, LightGBM for the
# volatile ones) already follow the most recent balances, so they adapt to a change of level on their own; a median
# since the change adds little that they do not already see.
#
# We take two decisions from this comparison.
#
# - Drained and stopped accounts get the last balance. Their official MAPE falls from 41% (Sprint 2) to 1.8%, and
#   the mean error from about €3,100 to €140. The group has only three cases over the four tuning folds, so no
#   bootstrap can support the choice; we adopt it because it is the natural forecast for an account that no longer
#   moves, and we say that the evidence is thin.
# - The forecasts based on medians are kept as the alternative for an evaluation in euros. In both new-level groups
#   most of them lower the mean absolute error against Sprint 2, by about €1,500 to €5,000 per account and day, with
#   wide intervals. The clearest
#   case is the median since the estimated day of the change for the accounts whose change happened in the last
#   30 days, with the near-zero accounts left on their own strategy: −€2,076, with a 95% interval below zero. It costs
#   21 points of official MAPE, so it does not enter the pipeline while the official measure is the MAPE. If the final
#   evaluation turns out to be in euros (the open question of the €224 reference), it is the first candidate to test.
#
# The trend forecasts all lose to the ARIMA of Sprint 2, including the damped trend (16.1% against 12.1%). The
# compounded daily rate, which reads the trend as a percentage, explodes on accounts with small balances (19,295%) and
# is rejected.


# %% [markdown]
# #### The whole pipeline: does the new segmentation forecast better?
#
# We now score every version on all accounts, fold by fold, with and without the account that contributes most to the
# error of each fold, and apply rule 12 against Sprint 2.

# %%
all_rows = []
for o in TUNING:
    for name in SYSTEMS:
        all_rows.append({"fold": fold_name(o), "system": name, "version": "all accounts",
                         **evaluate(actual[o], fc[o][name], naive[o])})
        all_rows.append({"fold": fold_name(o), "system": name, "version": "without the largest contributor",
                         **metrics_without_top(actual[o], fc[o][name], naive[o])})
overall = pd.DataFrame(all_rows)
for v in ("all accounts", "without the largest contributor"):
    print(f"\n=== {v} (mean over the four tuning folds) ===")
    display(overall[overall.version == v].groupby("system", sort=False)[METRICS].mean().round(1))
print("\n=== official MAPE by fold, all accounts ===")
display(overall[overall.version == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)")
        [SYSTEMS].round(1))
save_result(overall, "03_s4_anomaly_pipeline_by_fold", "Whole pipeline (Sprint 2, Sprint 1 rule without the flag, T3 "
            "and its guard variants, baselines) on all accounts, by tuning fold, with and without the largest "
            "contributor", index=False)

# %%
verdict_rows, boot_rows = [], []
for name in [PIPE_S1, PIPE_ADOPTED, "adopted, range guard only", PIPE_T3, *GUARD_VARIANTS]:
    comp, wins, nf = compare(sums[name], sums[PIPE_S2])
    verdict_rows.append({"system": name, "folds won (of 4)": wins, "accepted by rule 12": rule12(comp, wins, nf),
                         "accepted (with the interval)": rule12(comp, wins, nf, use_interval=True),
                         **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS}})
    boot_rows.append(comp.assign(system=name).reset_index(names="measure"))
verdict = pd.DataFrame(verdict_rows).set_index("system")
boot = pd.concat(boot_rows, ignore_index=True)[["system", "measure", "difference", "ci95 low", "ci95 high"]]
print("Against Sprint 2 (candidate minus Sprint 2, mean over the four tuning folds; negative is better):")
display(verdict.round(2))
display(boot.round(2))
save_result(verdict, "03_s4_anomaly_pipeline_decision", "Rule 12 against the Sprint 2 pipeline: differences, folds "
            "won and verdict for each new version")
save_result(boot, "03_s4_anomaly_pipeline_bootstrap", "Paired bootstrap of each new version against Sprint 2: "
            "difference and 95% interval by measure", index=False)

# %% [markdown]
# #### The two guards of Sprint 2
#
# Sprint 2 protects the profile forecast of the near-zero accounts with two hand-made rules. The recent-range guard
# keeps every forecast inside the lowest and highest balance of the last 30 days. The level-shift guard forecasts zero
# for an account whose median of the last 7 days is below one fifth or above five times its median of the last year.
# Both were chosen on the same folds where they were scored, like the 20% flag.
#
# Inside the T3 pipeline, switching the guards off, or keeping only one of them, moved the official MAPE by less than
# half a point and the median per-account MAPE by less than one point. That pipeline is not the one we keep, so we repeat the test on the
# version we adopt (no 20% flag, drained accounts on the last balance). Here the change under test is removing a guard,
# so each version without one or both guards is the candidate and the adopted version with both guards is the
# reference: a negative difference means the pipeline does better without them.

# %%
guard_rows, guard_boot_rows = [], []
for name in ADOPTED_GUARD_VARIANTS:
    comp, wins, nf = compare(sums[name], sums[PIPE_ADOPTED])
    guard_rows.append({"system": name, "folds won (of 4)": wins, "accepted by rule 12": rule12(comp, wins, nf),
                         "accepted (with the interval)": rule12(comp, wins, nf, use_interval=True),
                       **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS}})
    guard_boot_rows.append(comp.assign(system=name).reset_index(names="measure"))
guard_verdict = pd.DataFrame(guard_rows).set_index("system")
guard_boot = pd.concat(guard_boot_rows, ignore_index=True)[["system", "measure", "difference", "ci95 low", "ci95 high"]]
print("Removing guards from the adopted version (candidate minus adopted with both guards; negative is better):")
display(guard_verdict.round(2))
display(guard_boot.round(2))
save_result(guard_verdict, "03_s4_guards_decision", "Rule 12 for removing the Sprint 2 guards from the adopted "
            "pipeline: differences against the version with both guards, folds won and verdict")
save_result(guard_boot, "03_s4_guards_bootstrap", "Paired bootstrap of the adopted pipeline without one or both guards "
            "against the version with both guards: difference and 95% interval by measure", index=False)

# %% [markdown]
# Every difference is below half a point of MAPE: the guards change few forecasts. They do not do the same job,
# though.
#
# The recent-range guard does a small but real job. Without it (level-shift guard only) the pipeline is worse on every
# measure and does not win in any fold, and on the typical account (+0.91 points, 95% interval +0.09 to +1.95), on
# balances of at least €100 (+0.24 points, +0.14 to +0.35) and in euros (+€1.21, +€0.62 to +€1.97) the loss is outside
# what luck would give. We keep it.
#
# The level-shift guard does not help. Without it (range guard only) the pipeline is better on every measure and in
# all four folds: −0.33 points of official MAPE (−0.60 to −0.11), −0.88 points on the median account (−1.76 to −0.03),
# −0.24 points on balances of at least €100 (−0.36 to −0.12) and −€1.63 of mean error (−€3.14 to −€0.62). It passes
# rule 12, also in the stricter version that asks for the 95% interval of the official MAPE to lie below zero. It is a
# hand-made rule, chosen on the folds where it was scored, and the pipeline does better without it, so we drop the
# level-shift guard and keep the simpler pipeline.
#
# The version this part hands on to the final pipeline is therefore the Sprint 1 rule without the 20% flag, the
# last balance for the drained and stopped accounts, and the recent-range guard alone ("adopted, range guard only").


# %% [markdown]
# #### Where does the difference come from?
#
# A better score can come from forecasting the same accounts better, or from moving accounts to a group where they are
# easier to score. We split the difference in the official MAPE between T3 and Sprint 2 into the part due to the
# accounts that changed group and the part due to those that did not, and within the first, by new group. The two
# parts add up to the total difference of the fold.

# %%
dec_rows = []
for o in TUNING:
    grp = groups[o][0]
    changed = grp != seg_s2[o]
    a_t3, a_s2, n = sums[PIPE_T3][o]["ape"], sums[PIPE_S2][o]["ape"], sums[PIPE_S2][o]["n"].sum()
    contrib = 100 * (a_t3 - a_s2) / n
    row = {"fold": fold_name(o), "total difference (p.p.)": contrib.sum(),
           "accounts that kept their group": contrib[~changed].sum(),
           "accounts that changed group": contrib[changed].sum()}
    for g in GROUP_ORDER:
        m = changed & (grp == g)
        if m.any():
            row[f"changed, now {g}"] = contrib[m].sum()
    dec_rows.append(row)
decomp = pd.DataFrame(dec_rows).set_index("fold").fillna(0)
decomp.loc["mean"] = decomp.mean()
display(decomp.round(2))
save_result(decomp, "03_s4_anomaly_pipeline_decomposition", "Official MAPE difference T3 minus Sprint 2 (p.p.), split "
            "into accounts that kept and changed group, by fold")

# %% [markdown]
# Dropping the 20% flag costs most in the first fold, so we look at which accounts carry that cost. For each account
# that the flag sent to the near-zero group and that is now stable, we compute its share of the difference in official
# MAPE between the version we hand on and Sprint 2, and plot the account that weighs most in the first fold.

# %%
FINAL = "adopted, range guard only"
blame_rows = []
for o in TUNING:
    grp, base = groups[o]
    m = (seg_s2[o] == "near-zero / overdraft") & (grp == "stable positive")
    n = sums[PIPE_S2][o]["n"].sum()
    contrib = 100 * (sums[FINAL][o]["ape"] - sums[PIPE_S2][o]["ape"]) / n
    for i in np.where(m)[0]:
        blame_rows.append({"fold": fold_name(o), "account": bal.index[i], "contribution (p.p.)": contrib[i],
                           "mean actual (EUR)": np.nanmean(actual[o][i]),
                           "mean forecast, Sprint 2 (EUR)": np.nanmean(fc[o][PIPE_S2][i]),
                           "mean forecast, adopted (EUR)": np.nanmean(fc[o][FINAL][i]),
                           "lowest actual (EUR)": np.nanmin(actual[o][i])})
blame = pd.DataFrame(blame_rows).sort_values("contribution (p.p.)", ascending=False)
print("Total contribution of these accounts by fold (p.p.):")
display(blame.groupby("fold")["contribution (p.p.)"].sum().round(2))
print("Accounts that weigh most:")
display(blame.head(8).round(2))
save_result(blame, "03_s4_rule20_flagged_contribution", "Accounts flagged by the 20% rule and now stable: share of the "
            "official MAPE difference between the adopted pipeline and Sprint 2, by fold", index=False)

o_b = TUNING[0]
top = blame[blame.fold == fold_name(o_b)].iloc[0]
i, e = bal.index.get_loc(top.account), cut[o_b]
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.plot(bal.columns[e - 365:e], B[i, e - 365:e], lw=0.8, color="tab:blue", label="last year (history)")
ax.plot(bal.columns[e:e + HORIZON], actual[o_b][i], lw=1.0, color="black", label="actual")
ax.plot(bal.columns[e:e + HORIZON], fc[o_b][PIPE_S2][i], lw=1.2, ls="--", color="tab:orange",
        label="Sprint 2 (near-zero strategy)")
ax.plot(bal.columns[e:e + HORIZON], fc[o_b][FINAL][i], lw=1.2, color="tab:green", label="adopted (ARIMA, stable)")
ax.axvline(bal.columns[e], color="grey", lw=0.6)
ax.set_title(f"Account {top.account}, fold {fold_name(o_b)}: {top['contribution (p.p.)']:.1f} p.p. of official MAPE",
             fontsize=9, loc="left")
ax.legend(fontsize=7, ncol=4, loc="upper left")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "03_s4_rule20_costliest_account.png", dpi=110)
plt.show()


# %% [markdown]
# #### What we take from 4.3
#
#
# We asked whether the 20% rule of Sprint 2 could be replaced by groups built on what happened to each account. About
# one account in four changes group against Sprint 2, and only one in four of the accounts that the 20% rule flagged
# shows up as an anomaly in the account states: the rest are ordinary salary accounts that touched the threshold once.
#
# Giving the anomaly groups forecasts of their own does not lower the official MAPE. With the defaults we fixed before
# looking at the results, the whole pipeline is 271 points worse than Sprint 2 (95% interval +60 to +627) and loses in
# all four tuning folds. Almost all of the loss comes from the accounts whose level changed in the last 30 days: a median
# of their recent balances lands above the actual balance of accounts that have just fallen close to zero, and the
# official MAPE punishes that heavily. The models of Sprint 2 already follow the latest balances, so they adapt to a
# change of level on their own. In euros the medians do better, and we keep them as the first alternative if the final
# evaluation turns out to be in euros.
#
# We hand on to the final pipeline the Sprint 1 rule without the 20% flag, the last balance for the drained and
# stopped accounts (three cases only, chosen on logic rather than on evidence) and the recent-range guard alone,
# without the level-shift guard. Against Sprint 2 it changes the official MAPE by +1.3 points (−0.9 to +4.5), the
# median per-account MAPE by −1.6 points (−3.1 to −0.1) and the mean absolute error by −€35 (−€62 to −€12), and it
# wins in three of the four tuning folds. Strictly it does not pass rule 12, because its mean official MAPE is
# slightly higher. We keep it because the two versions cannot be told apart on the official MAPE, it does better for
# the typical account and in euros, it is simpler, and it no longer carries two rules that were tuned on the folds
# where they were scored.
#
# The cost is known and concentrated. Accounts that drain slowly towards zero over many months, such as accounts 204
# and 349, lose the protection that the 20% rule gave them by accident; account 204 alone explains 4.3 of the 4.8
# points lost in the first fold. The change-point detector looks for steps, not ramps, so it does not catch them either.
# A detector of slow drains is left for later work.
#
# Two notes for the other tasks. The anomaly groups are the list of unusual accounts for the final evaluation by group
# (T19). And levels computed since the last change (T4) should be expected to struggle on the official MAPE for the
# same reason as the medians here.

# %% [markdown]
# The decisions of this part change the adopted pipeline of section 3. The drained and stopped accounts get their last
# balance from here on, so we mark them and score the adopted pipeline again; the comparisons of the next sections use
# this version. We also write the four decisions into the decision table.

# %%
for o in TUNING:
    drained_by_fold[o] = groups[o][0] == "drained and stopped"
REFERENCES["adopted pipeline"] = {o: adopted_pipeline(o) for o in TUNING}
ref_sums["adopted pipeline"] = {o: account_sums(actual[o], REFERENCES["adopted pipeline"][o]) for o in TUNING}
adopted_now = np.mean([evaluate(actual[o], REFERENCES["adopted pipeline"][o])["MAPE (official)"] for o in TUNING])
print(f"Adopted pipeline with the drained and stopped accounts on their last balance: official MAPE {adopted_now:.2f}%")

v = verdict.loc[PIPE_S1]
record_decision("4.3", "T3", "Should the 20% flag of Sprint 2 stay?",
                "Sprint 2 pipeline with the flag vs the same pipeline with the Sprint 1 rule alone",
                "rule 12 against Sprint 2, plus the accounts the flag catches, checked by eye",
                f"official MAPE {v['MAPE (official): difference']:+.2f} p.p., median per-account "
                f"{v['median per-account MAPE: difference']:+.2f} p.p., MAE {v['MAE (EUR): difference']:+.1f} EUR; "
                "the flagged accounts are mostly ordinary salary accounts",
                "dropped: the two versions cannot be told apart and the flag was tuned on the scored folds")
record_decision("4.3", "T3", "Should the anomaly groups get forecasts of their own?",
                "medians since the change, weighted medians, linear and damped trend, compounded daily rate, "
                "last balance, normal segment",
                "rule 12 against Sprint 2, by group and for the whole pipeline",
                f"whole pipeline {verdict.loc[PIPE_T3, 'MAPE (official): difference']:+.1f} p.p. of official MAPE; "
                "medians over-forecast accounts that just fell near zero; lower error in euros",
                "rejected on the MAPE; medians kept as the alternative for an evaluation in euros")
record_decision("4.3", "T3", "How should drained and stopped accounts be forecast?",
                "last balance, zero, normal segment, Sprint 2", "official MAPE and error in euros on the group",
                "last balance 1.8% against 41.0% for Sprint 2, on three cases over the four folds",
                "last balance, chosen on logic; too few cases for statistics")
gv = guard_verdict.loc["adopted, range guard only"]
record_decision("4.3", "T3", "Which guards of Sprint 2 should stay?",
                "both guards, none, recent-range guard only, level-shift guard only",
                "rule 12 for removing each guard from the adopted pipeline",
                f"without the level-shift guard: official MAPE {gv['MAPE (official): difference']:+.2f} p.p., "
                f"folds won {gv['folds won (of 4)']} of 4; without the range guard the pipeline gets worse",
                "keep the recent-range guard, drop the level-shift guard")

# %% [markdown]
# ### 4.4 Should the models learn only from the current level? (T4)
#
# Several pieces of the pipeline look at a fixed window of the past, almost always the last year. When an account
# changed level two months ago, that year mixes ten months of the old level with two of the new one. Here we cut the
# history of each account at its last large change of level and let the same models learn from what came after it,
# one piece at a time, against the adopted pipeline of 4.3.

# %% [markdown]
# #### Where does the current regime of each account begin?
#
# A change of level is large when the level after it differs from the level before it by at least three times the
# account's normal movement. The level before and after are the medians of the 30 days on either side of the change.
# The normal movement is how much the balance of that account usually moves: the larger of its usual distance from
# its median of the year (the up and down of the salary cycle) and the usual change of its monthly median from one
# month to the next. So "large" is relative to each account: a fall of €1,000 is large for an account that usually
# moves €200 and nothing for one that moves €5,000, and the ordinary salary cycle never counts as a large change. This
# is the same definition as in the section on drains and level changes. Smaller change points are left aside: on
# series without any jump the detector still marks about 1.8 changes a year, and cutting the history at a false alarm
# only takes data away from the model.
#
# The current regime begins at the last large change before the cut. The history used by a model starts there, but
# never with fewer than 90 days (enough for the ARIMA and for three salary cycles) and never with more than the 365
# days used so far. A large change in the last 30 days has no date yet (the detector cannot see it), so those accounts
# get the minimum of 90 days. Accounts without a large change in the last year keep their 365 days, so nothing changes
# for them.

# %%
MIN_REGIME_DAYS = 90


def regime_start(o):
    """Per account: first column of the current regime at cut o (between e - FIT_DAYS and e - MIN_REGIME_DAYS)."""
    e = cut[o]
    big = cps[(cps.cut == o) & (cps.units >= LARGE_UNITS)].groupby("account").change_point.max().reindex(bal.index)
    col = np.array([col_index[d] if pd.notna(d) else 0 for d in big])
    s = states[states.cut == o].set_index("account").reindex(bal.index)
    recent = (s["state"] == "new level").to_numpy() & s["provisional"].fillna(False).astype(bool).to_numpy()
    col = np.where(recent, e, col)                    # change in the blind spot: take the minimum history
    return np.clip(col, e - FIT_DAYS, e - MIN_REGIME_DAYS)


starts = {o: regime_start(o) for o in TUNING}
hist_rows = []
for o in TUNING:
    days = cut[o] - starts[o]
    for sname in ("near-zero / overdraft", "stable positive", "volatile positive"):
        m = seg_s1[o] == sname
        d = days[m]
        hist_rows.append({"fold": fold_name(o), "segment": sname, "accounts": int(m.sum()),
                          "history shortened": int((d < FIT_DAYS).sum()),
                          "at the 90-day minimum": int((d == MIN_REGIME_DAYS).sum()),
                          "median days of history (shortened only)": float(np.median(d[d < FIT_DAYS])) if (d < FIT_DAYS).any() else np.nan})
history = pd.DataFrame(hist_rows)
display(history)
save_result(history, "03_s4_regime_history_length", "Per tuning fold and segment: accounts whose history is shortened "
            "to the current regime (last large change, 90 to 365 days)", index=False)

# %% [markdown]
# #### First piece: the ARIMA of the stable accounts
#
# The ARIMA learns from the last 365 days the level, the short-term dynamics and, through its differencing, the
# average drift of each account. When the account changed level during that year, the drift mixes the two regimes:
# account 204, for instance, went into January 2022 with the slope of a whole year of slow decline. We fit the same
# ARIMA on the current regime only and change nothing else in the pipeline.

# %%
arima_regime = {}
for o in TUNING:
    m = seg_s1[o] == "stable positive"
    arima_regime[o] = arima_forecast(cut[o], m, start=starts[o])
    print(f"{fold_name(o)}: ARIMA on the current regime done ({time.time() - t_start:.0f}s)")

REF = "adopted pipeline (365 days of history)"
CAND = "ARIMA on the current regime"
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
fc4 = {o: {REF: REFERENCES["adopted pipeline"][o], CAND: adopted_pipeline(o, arima=arima_regime[o]),
          "naive (last value)": np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1)} for o in TUNING}
SYSTEMS4 = list(fc4[TUNING[0]])
sums4 = {name: {o: account_sums(actual[o], fc4[o][name]) for o in TUNING} for name in SYSTEMS4}

rows = []
for o in TUNING:
    st = seg_s1[o] == "stable positive"
    short = st & (cut[o] - starts[o] < FIT_DAYS)
    for name in SYSTEMS4:
        for scope, m in (("all accounts", np.ones(N_ACC, bool)), ("stable accounts", st),
                         ("stable, history shortened", short), ("stable, history unchanged", st & ~short)):
            rows.append({"fold": fold_name(o), "system": name, "scope": scope, "accounts": int(m.sum()),
                         **evaluate(actual[o][m], fc4[o][name][m], naive[o][m])})
        rows.append({"fold": fold_name(o), "system": name, "scope": "all accounts, without the largest contributor",
                     "accounts": N_ACC - 1, **metrics_without_top(actual[o], fc4[o][name], naive[o])})
res = pd.DataFrame(rows)
summary = res.groupby(["scope", "system"], sort=False)[["accounts"] + METRICS].mean()
display(summary.round(1))
print("Official MAPE by fold, all accounts:")
display(res[res.scope == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)").round(1))
save_result(res, "03_s4_regime_arima_by_fold", "ARIMA on the current regime against the adopted pipeline: all measures "
            "by tuning fold, on all accounts and on the stable accounts with and without a shortened history",
            index=False)

# %% [markdown]
# Rule 12 compares the candidate with the reference on all accounts. We report the bootstrap interval of every
# difference, but the verdict below does not depend on it: a change is accepted when it lowers the official MAPE,
# does not raise the median per-account MAPE or the MAPE on balances of at least €100, and wins in at least three of
# the four tuning folds. The verdict with the interval condition is shown next to it.

# %%
comp, wins, nf = compare(sums4[CAND], sums4[REF])
stable_masks = {o: seg_s1[o] == "stable positive" for o in TUNING}
comp_st, wins_st, _ = compare(sums4[CAND], sums4[REF], stable_masks)
verdict = pd.DataFrame([{"scope": "all accounts", "folds won (of 4)": wins,
                         "accepted (rule 12 without the interval)": rule12(comp, wins, nf),
                         "accepted (rule 12 with the interval)": rule12(comp, wins, nf, use_interval=True)},
                        {"scope": "stable accounts only", "folds won (of 4)": wins_st,
                         "accepted (rule 12 without the interval)": rule12(comp_st, wins_st, nf),
                         "accepted (rule 12 with the interval)": rule12(comp_st, wins_st, nf, use_interval=True)}]).set_index("scope")
print("Candidate minus reference (negative is better), mean over the four tuning folds:")
display(comp.round(2))
print("Stable accounts only:")
display(comp_st.round(2))
display(verdict)
save_result(pd.concat([comp.assign(scope="all accounts"), comp_st.assign(scope="stable accounts")])
            .reset_index(names="measure"), "03_s4_regime_arima_bootstrap",
            "ARIMA on the current regime minus the adopted pipeline: difference and 95% bootstrap interval by measure",
            index=False)
save_result(verdict, "03_s4_regime_arima_decision", "Rule 12 for the ARIMA on the current regime, with and without the "
            "bootstrap interval condition")

# %% [markdown]
# To see what the shorter history does in practice we plot, for the stable accounts whose history was shortened, the
# three that gain most and the three that lose most from it, pooling the four tuning folds.

# %%
gain_rows = []
for o in TUNING:
    st = seg_s1[o] == "stable positive"
    short = st & (cut[o] - starts[o] < FIT_DAYS)
    n = sums4[REF][o]["n"].sum()
    contrib = 100 * (sums4[CAND][o]["ape"] - sums4[REF][o]["ape"]) / n
    for i in np.where(short)[0]:
        gain_rows.append({"fold": fold_name(o), "o": o, "i": i, "account": bal.index[i],
                          "days of history": int(cut[o] - starts[o][i]), "contribution (p.p.)": contrib[i]})
gains = pd.DataFrame(gain_rows).sort_values("contribution (p.p.)")
display(gains.drop(columns=["o", "i"]).head(5).round(2))
display(gains.drop(columns=["o", "i"]).tail(5).round(2))
save_result(gains.drop(columns=["o", "i"]), "03_s4_regime_arima_per_account", "Stable accounts with a shortened "
            "history: share of the official MAPE difference (candidate minus reference) by fold", index=False)

pick = pd.concat([gains.head(3), gains.tail(3)])
if len(pick):
    fig, axes = plt.subplots(len(pick), 1, figsize=(12, 2.5 * len(pick)), squeeze=False)
    for ax, r in zip(axes[:, 0], pick.itertuples()):
        e = cut[r.o]
        ax.plot(bal.columns[e - 365:e], B[r.i, e - 365:e], lw=0.8, color="tab:blue", label="last year (history)")
        ax.axvspan(bal.columns[starts[r.o][r.i]], bal.columns[e - 1], color="tab:green", alpha=0.08,
                   label="current regime")
        ax.plot(bal.columns[e:e + HORIZON], actual[r.o][r.i], lw=1.0, color="black", label="actual")
        ax.plot(bal.columns[e:e + HORIZON], fc4[r.o][REF][r.i], lw=1.2, ls="--", color="tab:orange",
                label="ARIMA on 365 days")
        ax.plot(bal.columns[e:e + HORIZON], fc4[r.o][CAND][r.i], lw=1.2, color="tab:green",
                label="ARIMA on the current regime")
        ax.set_title(f"Account {r.account}, fold {r.fold}: {r[6]:+.2f} p.p. of official MAPE "
                     f"({r[5]} days of history)", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "03_s4_regime_arima_examples.png", dpi=110)
    plt.show()

# %% [markdown]
# The ARIMA on the current regime does not help. Over the four tuning folds it changes the official MAPE by +0.06
# points (95% interval −0.16 to +0.28), the median per-account MAPE by +0.35 points and the mean absolute error by
# +€108 (−€2 to +€314), and it wins in one fold out of four, so rule 12 rejects it with or without the interval
# condition. About 39 of the 137 stable accounts of each fold get a shorter history; of their 158 cases over the four
# folds, 49 improve, 51 get worse and 58 do not change at all. The plots show why. With a year of history the ARIMA
# learns that the balance returns towards its usual level after a salary peak; with 90 to 170 days it more often
# treats the series as a random walk and repeats the last balance. That loses when the last day is a peak (account
# 248) and wins when the account has just fallen and comes back (account 137), and the two cancel. Account 204, whose
# slow drain hurt the pipeline in January 2022, is not affected: it had no large change in the year before the cut.
# With no gain to confirm, we did not run the sensitivity to the size of a large change (2 or 4 units instead of 3)
# or to the minimum history (60 or 120 days instead of 90).

# %% [markdown]
# #### Second piece: the calendar profile of the near-zero accounts
#
# The near-zero accounts are forecast with a calendar profile: for each day ahead, the MAPE-weighted median of the
# balances on the same days of the month (within two days) over the last 365 days, kept only when the sign of past
# balances agrees often enough. This is where most of the official MAPE comes from, and where the most accounts get a
# shorter history. We now build the profile only from the current regime of each account, with the same limits of 90
# and 365 days, and change nothing else. The gate is tuned as before, on the two windows before the cut, with the
# profile built the same way.

# %%
CAND_P = "profile on the current regime"
for o in TUNING:
    nz = seg_s1[o] == "near-zero / overdraft"
    regime_profile = lambda end, st=starts[o]: profile_parts(end, start=st)
    fc4[o][CAND_P] = adopted_pipeline(o, near=near_forecast(cut[o], nz, ADOPTED_GUARDS, profile=regime_profile))
    print(f"{fold_name(o)}: profile on the current regime done ({time.time() - t_start:.0f}s)")
SYSTEMS4 = list(fc4[TUNING[0]])
sums4[CAND_P] = {o: account_sums(actual[o], fc4[o][CAND_P]) for o in TUNING}

rows_p = []
for o in TUNING:
    nz = seg_s1[o] == "near-zero / overdraft"
    short = nz & (cut[o] - starts[o] < FIT_DAYS)
    for name in (REF, CAND_P):
        for scope, m in (("all accounts", np.ones(N_ACC, bool)), ("near-zero accounts", nz),
                         ("near-zero, history shortened", short), ("near-zero, history unchanged", nz & ~short)):
            rows_p.append({"fold": fold_name(o), "system": name, "scope": scope, "accounts": int(m.sum()),
                           **evaluate(actual[o][m], fc4[o][name][m], naive[o][m])})
        rows_p.append({"fold": fold_name(o), "system": name, "scope": "all accounts, without the largest contributor",
                       "accounts": N_ACC - 1, **metrics_without_top(actual[o], fc4[o][name], naive[o])})
res_p = pd.DataFrame(rows_p)
display(res_p.groupby(["scope", "system"], sort=False)[["accounts"] + METRICS].mean().round(1))
print("Official MAPE by fold, all accounts:")
display(res_p[res_p.scope == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)").round(1))
save_result(res_p, "03_s4_regime_profile_by_fold", "Calendar profile on the current regime against the adopted pipeline: "
            "all measures by tuning fold, on all accounts and on the near-zero accounts with and without a shortened "
            "history", index=False)

comp_p, wins_p, nf = compare(sums4[CAND_P], sums4[REF])
nz_masks = {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}
comp_pn, wins_pn, _ = compare(sums4[CAND_P], sums4[REF], nz_masks)
verdict_p = pd.DataFrame([{"scope": "all accounts", "folds won (of 4)": wins_p,
                           "accepted (rule 12 without the interval)": rule12(comp_p, wins_p, nf),
                           "accepted (rule 12 with the interval)": rule12(comp_p, wins_p, nf, use_interval=True)},
                          {"scope": "near-zero accounts only", "folds won (of 4)": wins_pn,
                           "accepted (rule 12 without the interval)": rule12(comp_pn, wins_pn, nf),
                           "accepted (rule 12 with the interval)": rule12(comp_pn, wins_pn, nf, use_interval=True)}]).set_index("scope")
print("Candidate minus reference (negative is better), mean over the four tuning folds:")
display(comp_p.round(2))
print("Near-zero accounts only:")
display(comp_pn.round(2))
display(verdict_p)
save_result(pd.concat([comp_p.assign(scope="all accounts"), comp_pn.assign(scope="near-zero accounts")])
            .reset_index(names="measure"), "03_s4_regime_profile_bootstrap",
            "Calendar profile on the current regime minus the adopted pipeline: difference and 95% bootstrap interval "
            "by measure", index=False)
save_result(verdict_p, "03_s4_regime_profile_decision", "Rule 12 for the calendar profile on the current regime, with "
            "and without the bootstrap interval condition")

# %%
gain_rows_p = []
for o in TUNING:
    nz = seg_s1[o] == "near-zero / overdraft"
    short = nz & (cut[o] - starts[o] < FIT_DAYS)
    n = sums4[REF][o]["n"].sum()
    contrib = 100 * (sums4[CAND_P][o]["ape"] - sums4[REF][o]["ape"]) / n
    for i in np.where(short)[0]:
        gain_rows_p.append({"fold": fold_name(o), "o": o, "i": i, "account": bal.index[i],
                            "days of history": int(cut[o] - starts[o][i]), "contribution (p.p.)": contrib[i]})
gains_p = pd.DataFrame(gain_rows_p).sort_values("contribution (p.p.)")
c = gains_p["contribution (p.p.)"]
print(f"{len(gains_p)} near-zero cases with a shortened history: {(c < 0).sum()} improve, {(c > 0).sum()} get worse, "
      f"{(c == 0).sum()} unchanged")
display(gains_p.drop(columns=["o", "i"]).head(5).round(2))
display(gains_p.drop(columns=["o", "i"]).tail(5).round(2))
save_result(gains_p.drop(columns=["o", "i"]), "03_s4_regime_profile_per_account", "Near-zero accounts with a shortened "
            "history: share of the official MAPE difference (candidate minus reference) by fold", index=False)

pick = pd.concat([gains_p.head(3), gains_p.tail(3)])
if len(pick):
    fig, axes = plt.subplots(len(pick), 1, figsize=(12, 2.5 * len(pick)), squeeze=False)
    for ax, r in zip(axes[:, 0], pick.itertuples()):
        e = cut[r.o]
        ax.plot(bal.columns[e - 365:e], B[r.i, e - 365:e], lw=0.8, color="tab:blue", label="last year (history)")
        ax.axvspan(bal.columns[starts[r.o][r.i]], bal.columns[e - 1], color="tab:green", alpha=0.08,
                   label="current regime")
        ax.plot(bal.columns[e:e + HORIZON], actual[r.o][r.i], lw=1.0, color="black", label="actual")
        ax.plot(bal.columns[e:e + HORIZON], fc4[r.o][REF][r.i], lw=1.2, ls="--", color="tab:orange",
                label="profile on 365 days")
        ax.plot(bal.columns[e:e + HORIZON], fc4[r.o][CAND_P][r.i], lw=1.2, color="tab:green",
                label="profile on the current regime")
        ax.set_title(f"Account {r.account}, fold {r.fold}: {r[6]:+.2f} p.p. of official MAPE "
                     f"({r[5]} days of history)", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_s4_regime_profile_examples.png", dpi=110)
    plt.show()

# %% [markdown]
# The profile on the current regime is worse on the official MAPE: over the four tuning folds it changes the official
# MAPE by +1.92 points (95% interval +0.52 to +3.69) and loses in all four folds, so rule 12 rejects it. It does
# better on the other measures: the median per-account MAPE by −1.72 points (−2.86 to +0.04), the MAPE on balances of
# at least €100 by −0.35 points (−0.78 to +0.12) and the mean absolute error by −€85 (−€239 to −€2). On the near-zero
# accounts whose history was shortened (about 78 of 202 in each fold) the official MAPE rises from 94.9% to 105.9%,
# while their mean error falls from about €1,520 to €970 per account and day.
#
# The plots show the same mechanism as the medians of 4.3. The largest gains come from accounts that moved to a new,
# higher level (accounts 221, 207 and 420): the profile over 365 days is dominated by the old level near zero and its
# gate forecasts zero, while the profile on the current regime follows the new level. The largest losses come from
# accounts whose recent months were high and which fell back towards zero in the next month (accounts 305, 414 and
# 394): a short history repeats the recent level, and close to zero an over-forecast costs far more than an
# under-forecast. Of the 311 near-zero cases with a shortened history, 141 improve and 65 get worse, but the losses
# are larger. And the near-zero accounts whose history did not change get slightly worse (90.4% to 91.2%), because the
# gate of the profile is tuned on all near-zero accounts together, so changing the profile of some moves the gate for
# all.
#
# An earlier run of this notebook, with the per-account choice of section 7.2 still in the base, gave this profile a
# small average gain (−0.51 points in two folds of four). That gain came from the choice: with the shorter history,
# two accounts moved from their last balance to zero just before they emptied. Without the choice the gain is gone.
#
# We do not adopt it. We keep it as a candidate to test again if the final evaluation is in euros, where its gain is
# outside what luck would give. We did not try further variants (for instance, keeping the gate tuned on the full-year
# profile), because each new attempt on the same four folds raises the chance of finding a gain by luck.

# %% [markdown]
# #### What we take from 4.4
#
# We asked whether the models should learn only from the current regime of each account, cut at its last large change
# of level, with between 90 and 365 days of history. About a third of the accounts in each fold had a large change in
# the year before the cut and got a shorter history.
#
# For the ARIMA of the stable accounts the answer is no: the official MAPE does not move (+0.06 points), the error in
# euros gets worse (+€108) and the gains and losses of individual accounts cancel. A year of history teaches the ARIMA
# that the balance returns towards its usual level after a salary peak, and a shorter history loses that. For the
# calendar profile of the near-zero accounts the answer is also no on the official MAPE: it is worse in all four folds
# (+1.92 points), because a short history repeats levels that these accounts soon leave, and an over-forecast near
# zero is expensive. It does better for the typical account and in euros (−€85, with an interval below zero). Neither
# change enters the pipeline; the profile on the current regime is kept as a candidate for an evaluation in euros.
#
# Together with 4.3, this tells us that the models of Sprint 2 already adapt to changes of
# level on their own. The remaining error of the near-zero accounts comes from the timing of money coming in and going
# out, which is what the payday and calendar work (T10, T11, T24) addresses, rather than from the level the models
# learn.


# %%
record_decision("4.4", "T4", "Should the ARIMA of the stable accounts learn only from the current regime?",
                "365 days of history vs history since the last large change (90 to 365 days)",
                "rule 12 against the adopted pipeline",
                f"official MAPE {comp.loc['MAPE (official)', 'difference']:+.2f} p.p., MAE "
                f"{comp.loc['MAE (EUR)', 'difference']:+.0f} EUR, folds won {wins} of 4",
                "rejected: a year of history teaches the ARIMA how the balance returns after a salary peak")
record_decision("4.4", "T4", "Should the calendar profile of the near-zero accounts use only the current regime?",
                "365 days of history vs history since the last large change (90 to 365 days)",
                "rule 12 against the adopted pipeline",
                f"official MAPE {comp_p.loc['MAPE (official)', 'difference']:+.2f} p.p., MAE "
                f"{comp_p.loc['MAE (EUR)', 'difference']:+.0f} EUR, folds won {wins_p} of 4",
                "rejected on the official MAPE (worse in every fold); candidate for an evaluation in euros")

# %% [markdown]
# ### What we take from section 4
#
# The change points of 4.1 and the events and states of 4.2 give a reproducible description of what happened to each
# account, with every threshold tested and every rule checked against the series by eye. As inputs to the forecast
# they change less than we expected. Giving the anomaly groups forecasts of their own makes the official MAPE much
# worse, because medians over-forecast accounts that have just fallen near zero, and learning only from the current
# level does not help the ARIMA and makes the profile worse on the official MAPE. The models of Sprint 2
# already follow the most recent balances, so they adapt to a change of level on their own. What this section changes
# in the pipeline is that it makes it simpler: the 20% flag and the level-shift guard go, and the drained and stopped
# accounts get their last balance. The remaining error of the near-zero accounts comes from when money comes in and
# goes out, which is the subject of section 6.

# %% [markdown]
# ## 5. Unusual days and unusual accounts
#
# *Which days and which accounts behave in an unusual way, and does cleaning isolated jumps help the forecast?* (T5, T6,
# and part of T8.)
#
# Rather than tuning rules on the scored windows, this section measures two things strictly before each cut: isolated
# daily jumps that revert within a few days (5.1), and a cross-sectional anomaly score combining twelve causal features
# per account with the 30-day matrix profile on a sample (5.2). We also audit which of the fourteen financial-crime
# typologies listed in the brief can be seen from daily closing balances alone (5.3); the actual typology scan runs in
# section 6.6, right after T10 identifies each account's payday and T12 identifies recurring monthly debits.

# %% [markdown]
# ### 5.1 Isolated reverting spikes: Hampel + reversion filter (T5)
#
# In Sprint 1, robust STL flagged roughly 15% of observed days because varying month lengths and genuine level shifts
# spill into the remainder. Real isolated spikes behave differently: a single large daily change (`|dT| > k * scale`,
# where `scale` uses the rolling median of nonzero daily moves floored by 5% of the account's typical balance and €25)
# returns near the pre-jump balance (`|B[t+s] - B[t-1]| <= rev_tol * |dT[t]|`) within one to three days. We test a
# grid of window half-widths, thresholds and reversion horizons up to `2022-11-01` and verify whether known single-day
# pass-through events such as account 328 on `2022-11-15` are captured.

# %%
def detect_reverting_spikes(T, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35):
    """Vectorised Hampel detector on daily changes requiring reversion near B[t-1] within `max_rev_days`.
    Operates strictly inside `T` (accounts x T_len) so future windows never leak into history."""
    n_acc, n_t = T.shape
    dT = np.diff(T, axis=1, prepend=np.nan)
    abs_dT = np.abs(dT)
    df_abs = pd.DataFrame(np.where(dT == 0, np.nan, abs_dT))
    win = 2 * half_win + 1
    loc_med = df_abs.T.rolling(win, center=True, min_periods=5).median().T.to_numpy()
    acc_scale = np.nanmedian(np.where(dT == 0, np.nan, abs_dT), axis=1, keepdims=True)
    typ = np.maximum(np.nanmedian(np.abs(T), axis=1, keepdims=True), 1.0)
    scale = np.maximum(np.maximum(np.where(np.isfinite(loc_med), loc_med, acc_scale), 0.05 * typ), 25.0)
    jump_large = np.isfinite(dT) & (abs_dT > k_thr * scale)

    flagged = np.zeros_like(jump_large, dtype=bool)
    B_prev = np.roll(T, 1, axis=1)
    B_prev[:, 0] = np.nan
    for s in range(1, max_rev_days + 1):
        B_fut = np.roll(T, -s, axis=1)
        B_fut[:, -s:] = np.nan
        reverted = np.isfinite(B_fut) & np.isfinite(B_prev) & (np.abs(B_fut - B_prev) <= rev_tol * abs_dT)
        hit = jump_large & reverted & ~flagged
        rows, cols = np.nonzero(hit)
        for off in range(s):
            c_off = cols + off
            ok = c_off < n_t
            flagged[rows[ok], c_off[ok]] = True
    return flagged


def clean_training_matrix(T, flagged):
    """Replace flagged spike days inside `T` by linear interpolation across surrounding unflagged days."""
    Tc = np.where(flagged, np.nan, T)
    out = pd.DataFrame(Tc).interpolate(axis=1, limit_area="inside").to_numpy()
    return np.where(np.isfinite(T), np.where(np.isfinite(out), out, T), np.nan)


T_nov_s5 = B[:, :cut[TUNING[-1]]]
obs_days_nov_s5 = int(np.isfinite(T_nov_s5).sum())
t5_grid_rows = []
for hw in (15, 30):
    for k in (5.0, 6.0, 8.0, 10.0):
        for r in (1, 2, 3):
            t0_s5 = time.perf_counter()
            flg = detect_reverting_spikes(T_nov_s5, half_win=hw, k_thr=k, max_rev_days=r, rev_tol=0.35)
            t5_grid_rows.append({
                "half_win": hw, "k_thr": k, "max_rev_days": r,
                "flagged_days": int(flg.sum()),
                "pct_of_observed_days": round(100 * flg.sum() / obs_days_nov_s5, 3),
                "accounts_with_spikes": int(flg.any(1).sum()),
                "runtime_s": round(time.perf_counter() - t0_s5, 3),
            })
t5_grid_df = pd.DataFrame(t5_grid_rows)
print("T5 Hampel + reversion grid up to 2022-11-01 (vs ~15% flagged by Sprint 1 STL):")
display(t5_grid_df)
save_result(t5_grid_df, "03_s5_t5_hampel_grid",
            "T5 Hampel + reversion parameter grid up to 2022-11-01: flagged days, share of observed days, accounts",
            index=False)

flg_dec_s5 = detect_reverting_spikes(B[:, :cut[RESERVED]], half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35)
if 328 in bal.index:
    i328 = bal.index.get_loc(328)
    print("Account 328 flagged days up to 2022-12-01:",
          [(str(bal.columns[c].date()), round(float(B[i328, c]), 2)) for c in np.flatnonzero(flg_dec_s5[i328])])

record_decision("5.1", "T5", "Does cleaning reverting spikes from LightGBM training history improve volatile forecasts?",
                "raw volatile LightGBM vs cleaning features only vs cleaning features and targets (hw=15, k=6, R=2)",
                "rule 12 on volatile LightGBM (draft notebooks/drafts/03_unusual_days_accounts.py)",
                "clean features only: +0.72 p.p. official MAPE (1/4 folds); clean features + targets: +3.05 p.p. (0/4 folds)",
                "rejected for volatile LightGBM; near-zero profile cleaning is tested inside the full pipeline in section 8.1")

# %% [markdown]
# Requiring the balance to return near its pre-jump level within one to three days lowers the share of flagged days
# from roughly 15% in Sprint 1 STL to between 0.086% and 0.905%, running in about 0.25 seconds per configuration on 500
# accounts. At `half_win = 15`, `k_thr = 6.0`, `max_rev_days = 2` (`rev_tol = 0.35`), only 0.323% of observed days are
# flagged (`1,654` days across `298` accounts on the medium dataset), and account 328's pass-through spike of
# `2022-11-15` (`€235,118.78` between `€133,357` and `€102,821`) is caught without altering true level shifts.
#
# In the T5 draft (`notebooks/drafts/03_unusual_days_accounts.py`), cleaning isolated spikes in the training history of
# volatile LightGBM hurt the official MAPE both when cleaning features alone (`+0.72 p.p.`, 1 of 4 folds) and when
# cleaning features and targets (`+3.05 p.p.`, 0 of 4 folds). By contrast, cleaning the training history of the
# near-zero calendar profile won all four tuning folds (`-0.26 p.p.` inside the segment); once section 6 defines the
# payday-aligned profile, section 8.1 tests this cleaner inside the complete pipeline.

# %% [markdown]
# ### 5.2 Causal anomaly score per account (T6)
#
# To rank accounts by how unusual their full-history behaviour is without reading any future fold, we recompute twelve
# causal features strictly before each cut (`activity`, `share_near_zero`, `share_negative`, `log_cv`, `zero_crossings_yr`,
# `median_crossings`, `stability`, `lumpiness`, `max_rel_jump`, `kurtosis_changes`, `spike_rate_yr`, `longest_flat`),
# convert each feature to rank-based normal scores, and score all accounts with `IsolationForest` and `LocalOutlierFactor`.
# On a fixed sample of at most 100 accounts (so runtime stays bounded on 10,000 accounts), we also compute the 30-day
# matrix profile discord to compare cross-sectional outliers with within-account pattern breaks.

# %%
MP_SAMPLE = 100
MP_WINDOW = 30


def sample_accounts_s5(index, k=MP_SAMPLE):
    """Fixed reproducible sample of at most k account IDs."""
    if len(index) <= k:
        return index
    rng_s = np.random.default_rng(RANDOM_STATE)
    return pd.Index(np.sort(rng_s.choice(index.to_numpy(), size=k, replace=False)))


def compute_account_features_causal(T):
    """Twelve causal per-account features computed strictly from `T` (N_ACC x T_len)."""
    n_acc, n_t = T.shape
    dT = np.diff(T, axis=1)
    valid_d = np.isfinite(dT)
    valid_b = np.isfinite(T)
    typ = np.maximum(np.nanmedian(np.abs(T), 1), 1.0)
    mean_b = np.nanmean(T, 1)
    std_b = np.nanstd(T, 1)

    activity = np.sum((dT != 0) & valid_d, 1) / np.maximum(valid_d.sum(1), 1)
    share_near = np.nanmean(np.where(valid_b, np.abs(T) < NEAR_ZERO, np.nan), 1)
    share_neg = np.nanmean(np.where(valid_b, T < 0, np.nan), 1)
    log_cv = np.log10(np.clip(std_b / np.maximum(np.abs(mean_b), 1e-3), 1e-3, 1e3))

    s_pos = np.where(valid_b, T >= 0, np.nan)
    zc = np.nansum((s_pos[:, 1:] != s_pos[:, :-1]) & valid_b[:, 1:] & valid_b[:, :-1], 1) / np.maximum(valid_b.sum(1) / 365.0, 0.25)
    med = np.nanmedian(T, 1, keepdims=True)
    above = T > med
    mc = np.sum((above[:, 1:] != above[:, :-1]) & valid_b[:, 1:] & valid_b[:, :-1], 1) / np.maximum(valid_d.sum(1), 1)

    k_blk = n_t // 30
    Z = (T - mean_b[:, None]) / np.where(std_b[:, None] > 0, std_b[:, None], 1.0)
    blocks = Z[:, -k_blk * 30:].reshape(n_acc, k_blk, 30)
    stability = np.nanvar(np.nanmean(blocks, 2), 1)
    lumpiness = np.nanvar(np.nanvar(blocks, 2), 1)

    max_rel_jump = np.log1p(np.clip(np.nanmax(np.abs(dT) / typ[:, None], 1), 0, 1e6))
    kurt_d = np.log1p(np.clip(stats.kurtosis(dT, axis=1, nan_policy="omit"), 0, 1e6))
    flg_s = detect_reverting_spikes(T, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35)
    spike_rate = flg_s.sum(1) / np.maximum(valid_b.sum(1) / 365.0, 0.25)

    longest_flat = np.zeros(n_acc, dtype=int)
    for ii in range(n_acc):
        v = dT[ii][valid_d[ii]]
        unch = np.r_[0, (v == 0).astype(int), 0]
        ed = np.flatnonzero(np.diff(unch))
        if len(ed):
            longest_flat[ii] = int((ed[1::2] - ed[::2]).max())

    return pd.DataFrame({
        "activity": activity, "share_near_zero": share_near, "share_negative": share_neg,
        "log_cv": log_cv, "zero_crossings_yr": zc, "median_crossings": mc,
        "stability": stability, "lumpiness": lumpiness, "max_rel_jump": max_rel_jump,
        "kurtosis_changes": kurt_d, "spike_rate_yr": spike_rate, "longest_flat": longest_flat,
    }, index=bal.index)


def score_accounts_t6(T):
    feat = compute_account_features_causal(T)
    filled = feat.fillna(feat.median())
    norm_scores = filled.rank(pct=True).sub(0.5 / len(filled)).apply(stats.norm.ppf)
    iso = IsolationForest(n_estimators=300, random_state=RANDOM_STATE).fit(norm_scores)
    lof = LocalOutlierFactor(n_neighbors=20).fit(norm_scores)
    out = feat.copy()
    out["iso_score"] = -iso.decision_function(norm_scores)
    out["lof_score"] = -lof.negative_outlier_factor_
    out["iso_rank"] = out["iso_score"].rank(ascending=False, method="min").astype(int)
    return out


def matrix_profile_discord(x, m=MP_WINDOW):
    """30-day matrix profile motif and discord distances (uses stumpy when installed)."""
    if _stumpy is not None:
        prof = _stumpy.stump(x, m=m)[:, 0].astype(float)
    else:
        n_w = len(x) - m + 1
        wins = np.lib.stride_tricks.sliding_window_view(x, m)
        mu, sd = wins.mean(1, keepdims=True), wins.std(1, keepdims=True)
        zn = np.where(sd > 1e-9, (wins - mu) / sd, 0.0)
        sim = (zn @ zn.T) / m
        dist = np.sqrt(np.maximum(2.0 * m * (1.0 - np.clip(sim, -1.0, 1.0)), 0.0))
        idx = np.arange(n_w)
        dist[np.abs(idx[:, None] - idx[None, :]) <= max(1, m // 4)] = np.inf
        prof = dist.min(1)
    prof[~np.isfinite(prof)] = np.nan
    return int(np.nanargmin(prof)), float(np.nanmin(prof)), int(np.nanargmax(prof)), float(np.nanmax(prof))


t0_t6 = time.perf_counter()
t6_nov = score_accounts_t6(B[:, :cut[TUNING[-1]]])
t6_dec = score_accounts_t6(B[:, :cut[RESERVED]])
print(f"T6 causal anomaly scores computed in {time.perf_counter() - t0_t6:.2f}s")
top10_nov = t6_nov.sort_values("iso_score", ascending=False).head(10)
display(top10_nov[["iso_rank", "iso_score", "lof_score", "activity", "share_negative", "log_cv", "max_rel_jump", "spike_rate_yr"]].round(3))
for acc in (152, 328):
    if acc in t6_nov.index:
        print(f"Account {acc} IsolationForest rank: {int(t6_nov.loc[acc, 'iso_rank'])} at 2022-11-01 -> {int(t6_dec.loc[acc, 'iso_rank'])} at 2022-12-01")

mp_ids = sample_accounts_s5(bal.index, MP_SAMPLE)
mp_rows = []
for acc in mp_ids:
    s = bal.loc[acc, :TUNING[-1]].dropna()
    if len(s) < 4 * MP_WINDOW or s.diff().std() == 0:
        continue
    mi, md, di, dd = matrix_profile_discord(s.to_numpy(float), m=MP_WINDOW)
    mp_rows.append({"ACCOUNT_ID": acc, "motif_start": s.index[mi].date(), "motif_dist": round(md, 2),
                    "discord_start": s.index[di].date(), "discord_dist": round(dd, 2),
                    "iso_score": round(float(t6_nov.loc[acc, "iso_score"]), 4)})
mp_df = pd.DataFrame(mp_rows).set_index("ACCOUNT_ID")
print(f"Matrix profile on {len(mp_df)} sampled accounts: corr(iso_score, discord_dist) = {mp_df[['iso_score', 'discord_dist']].corr().iloc[0, 1]:.3f}")
save_result(t6_nov, "03_s5_t6_anomaly_scores", "T6 causal features, Isolation Forest and LOF scores at 2022-11-01")
save_result(top10_nov, "03_s5_t6_top10_inspection", "T6 top 10 anomalous accounts at 2022-11-01 for inspection")
save_result(mp_df, "03_s5_t6_matrix_profile_sample", "T6 30-day matrix profile motifs and discords on fixed sample of <= 100 accounts")

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(t6_nov["iso_score"], bins=40, color="tab:blue", alpha=0.8)
if 152 in t6_nov.index:
    axes[0].axvline(t6_nov.loc[152, "iso_score"], color="red", ls="--", label=f"Account 152 (rank {int(t6_nov.loc[152, 'iso_rank'])})")
    axes[0].legend()
axes[0].set(title="Isolation Forest anomaly score (2022-11-01 cut)", xlabel="anomaly score (higher = more unusual)", ylabel="accounts")
axes[1].scatter(t6_nov["iso_score"], t6_nov["lof_score"], s=14, alpha=0.6, color="tab:orange")
for acc in top10_nov.index[:5]:
    axes[1].annotate(str(acc), (t6_nov.loc[acc, "iso_score"], t6_nov.loc[acc, "lof_score"]), fontsize=8)
axes[1].set(title="Isolation Forest vs LOF score", xlabel="Isolation Forest score", ylabel="LOF score")
plt.tight_layout()
save_figure(fig, "03_s5_t6_anomaly_scores")
plt.show()

record_decision("5.2", "T6", "How should causal account-level anomaly scores be used?",
                "descriptive diagnostic (IsolationForest + LOF + sampled matrix profile) vs feeding directly into pipeline",
                "project scope and rule 11 (causal up to cut-off)",
                "top ranks capture erratic and drained accounts (311, 152, 221, 307); complements T5 single-day spikes (acct 328 at rank 161)",
                "kept as a descriptive diagnostic for business anomaly reporting")

# %% [markdown]
# At the `2022-11-01` cut, `IsolationForest` and `LOF` agree on the extreme cluster (`311`, `152`, `221`, `307`).
# Account `328` sits near the middle (`rank 161` at `2022-11-01`, `215` at `2022-12-01`) because a single isolated
# pass-through spike leaves 3-year cross-sectional summary statistics largely unchanged, showing why day-level spike
# detection (T5) and account-level anomaly scoring (T6) complement one another. On the 100-account sample, 30-day
# matrix profile discord correlates modestly with `IsolationForest` (`r = 0.244`).
#
# ### 5.3 Which suspicious-activity typologies can daily balances see? (T8, audit)
#
# Before counting suspicious patterns, we audit all fourteen typologies listed in the brief against what daily net
# closing balances actually contain. Six signatures can be scanned directly, two admit partial proxies, and six cannot
# be observed without individual transaction lines, counterparties, channels, or customer metadata. Because clean scans
# of off-payday pass-throughs, discretionary purchases (T7), and unexplained inflows depend on knowing each account's
# payday (T10) and recurring monthly debits (T12), we run those scans in section 6.6 right after the calendar work.

# %%
typology_observability = pd.DataFrame([
    ("account draining", "Directly scannable", "Sharp multi-day drop leaving <=10% of trailing balance (or <0) followed by sustained inactivity or reduced activity (crosses with 4.2)"),
    ("pass-through / money mules", "Directly scannable", "Off-payday large inflow followed within 1-2 days by an equivalent outflow returning near pre-inflow balance or draining the account"),
    ("reactivated dormant accounts", "Directly scannable", "Long flat stretch (>=90 zero-change days) followed by renewed multi-day activity or a material balance jump"),
    ("unexplained inflows", "Directly scannable (proxy)", "Large inflows outside detected T10 payday anchors and July/December bonus months (lawful origin cannot be verified without metadata)"),
    ("weekend movements", "Directly scannable", "Non-zero balance changes on Saturdays/Sundays after the Sprint 1 calendar realignment"),
    ("change of pattern", "Directly scannable", "Persistent level or variance regime break (PELT change points of section 4.1)"),
    ("bust-out", "Partial proxy only", "Sustained deep overdraft without recovery; balances show deep negative streaks, not credit-limit abuse or external defaults"),
    ("structuring", "Partial proxy only", "Repeated off-payday inflows just under €10k (€9,000-€9,999) or round €100 multiples; multiple same-day deposits merge in net daily balances"),
    ("fabricated amounts", "Not observable cleanly", "Benford/cent forensics in Sprint 1 found natural digits; per-account fabrication requires individual transaction records"),
    ("transfers and cycles between accounts", "Not observable cleanly", "Sprint 1 permutation tests showed exact daily opposite-sign matches match chance level; transfers mix inside net daily closes"),
    ("salami slicing", "Not observable", "Tiny fractional skimming is drowned inside ordinary daily card and ATM net noise"),
    ("funnel accounts", "Not observable", "Many small inflows followed by one wire require gross credit/debit counts and counterparty diversity, not net daily balances"),
    ("kiting", "Not observable", "Intra-day cheque float timing across institutions leaves zero trace in settled closing balances"),
    ("pension / payroll fraud", "Not observable", "Beneficiary age, employer, and identity are absent from anonymous balance series"),
], columns=["typology", "observability", "balance_signature_and_limits"])

display(typology_observability[["typology", "observability"]])
save_result(typology_observability, "03_s5_t8_typology_observability",
            "T8 observability audit of all 14 project typologies against daily closing balances", index=False)

# %% [markdown]
# ## 6. The calendar and each account's payday
#
# *When does money come in for each account, and does a profile aligned with that day forecast better?*
#
# The payday is the strongest calendar signal in the data: pensions on the 8th (or the next business day), salaries on
# the last business days of the month. In this section we build one calendar table for the whole project (T9), find
# the payday of each account using only the history before each cut (T10), and test whether a calendar profile counted
# from that payday forecasts better than one counted by calendar day (T11), and whether the debits that repeat every
# month help the forecast (T12). The work comes from the calendar draft (`notebooks/drafts/03_calendar_payday.py`).

# %% [markdown]
# ### 6.1 A single calendar table (T9)
#
#
# Several tasks need the same date conventions: business days, Portuguese public holidays, business days counting back
# from month end, the rule of the 8th, and the extra-payment months of July and December. Until now each section
# computed only the piece it needed, which risks subtle mismatches between features, profiles, and classical
# regressors. Here we ask what a single shared calendar table from 2020 through January 2023 should contain, and check
# whether its flags line up with the actual activity in the balances.

# %%
try:
    import holidays as _holidays
except ImportError:
    _holidays = None

MIN_INFLOW_EUR = 5.0        # ignore sub-5 EUR rounding/dust when picking the monthly top inflow
PAYDAY_MIN_SHARE = 0.60     # minimum share of observed months matched within +/-1 day
EXTRA_RATIO_MIN = 1.50      # July/December ratio vs ordinary months of the same year to flag extra payments
dates = bal.columns
dB = np.diff(B, axis=1, prepend=np.nan)


def _easter_sunday(year):
    """Gregorian Easter Sunday (Butcher's algorithm), used if the `holidays` package is absent."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return pd.Timestamp(year=year, month=month, day=day + 1)


def portugal_holidays(years):
    """Set of Portuguese national public holiday dates for `years`."""
    if _holidays is not None:
        return set(pd.Timestamp(d) for d in _holidays.Portugal(years=years))
    fixed = [(1, 1), (4, 25), (5, 1), (6, 10), (8, 15), (10, 5), (11, 1), (12, 1), (12, 8), (12, 25)]
    out = set()
    for y in years:
        for mo, da in fixed:
            out.add(pd.Timestamp(year=y, month=mo, day=da))
        easter = _easter_sunday(y)
        out.add(easter - pd.Timedelta(days=2))     # Sexta-feira Santa
        out.add(easter)                             # Domingo de Pascoa
        out.add(easter + pd.Timedelta(days=60))    # Corpo de Deus
    return out


def build_calendar_table(start_date="2020-01-01", end_date="2023-01-31"):
    """Daily calendar table from start_date through end_date inclusive (covers all history plus Jan 2023)."""
    idx = pd.date_range(start_date, end_date, freq="D", name="date")
    years = range(idx.min().year, idx.max().year + 1)
    pt_hol = portugal_holidays(years)

    df = pd.DataFrame(index=idx)
    df["year"] = idx.year
    df["month"] = idx.month
    df["dom"] = idx.day
    df["dow"] = idx.dayofweek
    df["days_in_month"] = idx.days_in_month
    df["days_to_month_end"] = df["dom"] - df["days_in_month"]       # 0 on last calendar day
    df["is_weekend"] = df["dow"] >= 5
    df["is_holiday"] = idx.isin(pt_hol)
    df["is_business_day"] = ~df["is_weekend"]                        # Monday-Friday (bank booking days in this data)
    df["is_working_day"] = ~df["is_weekend"] & ~df["is_holiday"]     # weekdays excluding Portuguese national holidays

    # Business day index from start and from end of month (0 = last weekday of month, -1 = second-to-last, ...)
    periods = idx.to_period("M")
    b_mask = df["is_business_day"]
    b_idx = idx[b_mask]
    df["bday_of_month"] = pd.Series(pd.NA, index=idx, dtype="Int64")
    df["bday_to_end"] = pd.Series(pd.NA, index=idx, dtype="Int64")
    df.loc[b_idx, "bday_of_month"] = (
        pd.Series(np.arange(len(b_idx)), index=b_idx).groupby(periods[b_mask]).rank(ascending=True).astype("Int64")
    )
    df.loc[b_idx, "bday_to_end"] = -(
        pd.Series(np.arange(len(b_idx)), index=b_idx).groupby(periods[b_mask]).rank(ascending=False).astype("Int64") - 1
    )

    # Rule of the 8th: the 8th if Mon-Fri, else next Monday (matches Sprint 1 D3, including 8 Dec)
    day8_dates = set()
    for m in periods.unique():
        d8 = pd.Timestamp(year=m.year, month=m.month, day=8)
        while d8.dayofweek >= 5:
            d8 += pd.Timedelta(days=1)
        day8_dates.add(d8)
    df["is_day8_rule"] = idx.isin(day8_dates)

    df["is_july"] = df["month"] == 7
    df["is_december"] = df["month"] == 12
    df["is_extra_month"] = df["month"].isin([7, 12])
    return df


t0 = time.perf_counter()
cal_table = build_calendar_table(dates.min(), "2023-01-31")
print(f"Calendar table built in {time.perf_counter() - t0:.3f}s: {cal_table.shape[0]} rows x {cal_table.shape[1]} cols")
print("Jan 2023 day-8 rule lands on:", cal_table.loc["2023-01-01":"2023-01-31"].query("is_day8_rule").index[0].strftime("%Y-%m-%d (%A)"))
print("Jan 2023 last 3 business days:",
      cal_table.loc["2023-01-01":"2023-01-31"].query("bday_to_end >= -2")["bday_to_end"].to_dict())

# Verify the calendar flags against actual balance movements on the observed history
typical = np.maximum(np.nanmedian(np.abs(B), axis=1, keepdims=True), 1.0)
rel = dB / typical
valid_obs = np.isfinite(dB)
share_changing = ((dB != 0) & valid_obs).sum(0) / np.maximum(valid_obs.sum(0), 1)
large_inflow_share = np.nanmean(np.where(valid_obs, rel > 0.2, np.nan), 0)

cal_hist = cal_table.loc[dates].copy()
cal_hist["share_changing"] = share_changing
cal_hist["large_inflow_share"] = large_inflow_share

cal_check = pd.DataFrame({
    "weekends": cal_hist[cal_hist.is_weekend][["share_changing", "large_inflow_share"]].mean(),
    "weekday holidays": cal_hist[cal_hist.is_business_day & cal_hist.is_holiday][["share_changing", "large_inflow_share"]].mean(),
    "ordinary weekdays": cal_hist[cal_hist.is_working_day & ~cal_hist.is_day8_rule & (cal_hist.bday_to_end.fillna(-99) < -2)][["share_changing", "large_inflow_share"]].mean(),
    "day-8 rule dates": cal_hist[cal_hist.is_day8_rule][["share_changing", "large_inflow_share"]].mean(),
    "last business day (bday_to_end = 0)": cal_hist[cal_hist.bday_to_end == 0][["share_changing", "large_inflow_share"]].mean(),
    "second-to-last bday (bday_to_end = -1)": cal_hist[cal_hist.bday_to_end == -1][["share_changing", "large_inflow_share"]].mean(),
}).T.round(3)
print("\nObserved activity by calendar flag:")
print(cal_check.to_string())

save_result(cal_table, "03_s6_calendar_table",
            "Shared daily calendar table (2020-01-01 to 2023-01-31): business days, holidays, bday_to_end, day-8 rule, extra months")
save_result(cal_check, "03_s6_calendar_table_check",
            "Observed share changing and large-inflow share across calendar table flags")

# %% [markdown]
# The calendar table matches what the balances actually do. Weekends have zero activity, weekday holidays show lower
# overall movement than ordinary weekdays (about 49% of accounts changing against 64%), and both the day-8 rule and
# the last two business days of the month capture sharp spikes in large inflows (around 14% to 17% of accounts per day
# against 6% on ordinary weekdays). Notice also that in January 2023 the 8th falls on a Sunday, so `is_day8_rule`
# automatically lands on Monday 9 January, and the last business day is Tuesday 31 January. All downstream tasks can
# now rely on this single table instead of recomputing dates ad hoc.

# %% [markdown]
# ### 6.2 Each account's payday, without looking past the cut (T10)
#
#
# In Sprint 1 (D3) we flagged the 40 accounts paid on the 8th and computed a simple modal day of the largest inflow,
# without testing weekend rules, business-day-from-end anchors, or extra-payment months across the whole book. Here we
# build a vectorised detector that assigns every account three attributes using only history before a given cut-off:
# its payday anchor, its weekend rule, and whether July and December pay roughly double an ordinary month.
#
# A critical design choice is what counts as a payday event before matching anchors with a ±1 day tolerance. In D3 we
# saw that checking *any* large inflow (`rel > 0.2`) inside a wide window catches many accounts by chance, because
# volatile accounts cross 20% of their typical balance several times a month. We therefore compare two candidate event
# definitions on the first tuning cut (`2021-12-31`) against a middle-of-the-month chance control (days 15 and 16 under
# the exact same ±1 day rule and threshold): any daily inflow above 20% of typical balance, versus each account's single
# largest daily inflow of each observed month (at least €5).
#
# The typical balance that defines a "large" inflow for the first candidate is taken over the whole history. It only
# enters this comparison, and only the candidate that we reject, so it does not leak into any forecast.

# %%
def build_anchor_schedule(cal_df):
    """For each month period in cal_df, map every candidate payday anchor to its exact timestamp.
    Anchors avoid duplicates: calendar days 1..30 with next/prev weekday rules (31-prev equals bday_end 0),
    plus business days from month end (0, -1, -2) and from month start (1, 2, 3)."""
    periods = cal_df.index.to_period("M").unique()
    anchor_keys = (
        [("bday_end", b) for b in (0, -1, -2)]
        + [("bday_start", b) for b in (1, 2, 3)]
        + [("dom_next", k) for k in range(1, 31)]
        + [("dom_prev", k) for k in range(1, 31)]
    )
    rows = {}
    for m in periods:
        d0, d1 = m.to_timestamp(how="start"), m.to_timestamp(how="end")
        sub = cal_df.loc[d0:d1]
        dim = d1.day
        rec = {}
        for b in (0, -1, -2):
            rec[("bday_end", b)] = sub.index[sub["bday_to_end"] == b][0]
        for b in (1, 2, 3):
            rec[("bday_start", b)] = sub.index[sub["bday_of_month"] == b][0]
        for k in range(1, 31):
            dk = pd.Timestamp(year=m.year, month=m.month, day=min(k, dim))
            dn = dk
            while dn.dayofweek >= 5:
                dn += pd.Timedelta(days=1)
            rec[("dom_next", k)] = dn
            dp = dk
            while dp.dayofweek >= 5:
                dp -= pd.Timedelta(days=1)
            rec[("dom_prev", k)] = dp
        rows[m] = rec
    return anchor_keys, rows


anchor_keys, anchor_schedule = build_anchor_schedule(cal_table)
day_to_col = {d: i for i, d in enumerate(dates)}
all_periods = dates.to_period("M")
u_months = all_periods.unique()

# Precompute monthly top-inflow mask and monthly observation mask once (causal per month)
top_in_mask = np.zeros(dB.shape, dtype=bool)
large_in_mask = (rel > 0.2) & valid_obs
month_observed = np.zeros((B.shape[0], len(u_months)), dtype=bool)
for mi, m in enumerate(u_months):
    cols = np.flatnonzero(all_periods == m)
    month_observed[:, mi] = valid_obs[:, cols].any(axis=1)
    sub_dB = np.where(dB[:, cols] >= MIN_INFLOW_EUR, dB[:, cols], -np.inf)
    best_col = np.argmax(sub_dB, axis=1)
    has_in = np.max(sub_dB, axis=1) > 0
    rows_idx = np.flatnonzero(has_in)
    top_in_mask[rows_idx, cols[best_col[rows_idx]]] = True


def _precompute_anchor_hits(ev_mask):
    """Boolean (accounts x anchors x months) arrays for exact-day hit, +/-1 day hit, and matched amount."""
    n_acc, n_anc, n_m = B.shape[0], len(anchor_keys), len(u_months)
    hit_exact = np.zeros((n_acc, n_anc, n_m), dtype=bool)
    hit_tol1 = np.zeros((n_acc, n_anc, n_m), dtype=bool)
    matched_amt = np.full((n_acc, n_anc, n_m), np.nan, dtype=np.float32)
    n_days = len(dates)
    for mi, m in enumerate(u_months):
        for ai, ak in enumerate(anchor_keys):
            ad = anchor_schedule[m][ak]
            j = day_to_col.get(ad)
            if j is None:
                continue
            hit_exact[:, ai, mi] = ev_mask[:, j]
            lo, hi = max(0, j - 1), min(n_days, j + 2)
            win = ev_mask[:, lo:hi]
            h1 = win.any(axis=1)
            hit_tol1[:, ai, mi] = h1
            if h1.any():
                vals = np.where(win[h1], dB[h1, lo:hi], np.nan)
                matched_amt[h1, ai, mi] = np.nanmax(vals, axis=1)
    return hit_exact, hit_tol1, matched_amt


t0 = time.perf_counter()
top_exact, top_tol1, top_amt = _precompute_anchor_hits(top_in_mask)
_, lrg_tol1, _ = _precompute_anchor_hits(large_in_mask)
print(f"Precomputed anchor hit tensors in {time.perf_counter() - t0:.3f}s")

# Compare event definitions & threshold sensitivity on the 4 tuning cuts (no reserved fold)
ctrl_idx = [i for i, k in enumerate(anchor_keys) if k[0].startswith("dom_") and k[1] in (15, 16)]
comp_rows = []
for cut_day in TUNING:
    m_end = cut_day.to_period("M")
    # Use only complete months strictly ending on or before cut_day
    complete_m = np.array([m.to_timestamp(how="end") <= cut_day for m in u_months])
    obs_cnt = np.maximum(month_observed[:, complete_m].sum(axis=1), 1)
    for ev_name, tol_arr in (("top monthly inflow (>= 5 EUR)", top_tol1), ("any large inflow (rel > 0.2)", lrg_tol1)):
        shares = tol_arr[:, :, complete_m].sum(axis=2) / obs_cnt[:, None]
        best_s = shares.max(axis=1)
        ctrl_s = shares[:, ctrl_idx].max(axis=1)
        for thr in (0.5, 0.6, 0.7, 0.8):
            comp_rows.append({
                "cut": str(cut_day.date()), "event": ev_name, "threshold": thr,
                "matched": int((best_s >= thr).sum()),
                "chance_ctrl_15_16": int((ctrl_s >= thr).sum()),
                "false_positive_pct_of_matched": round(100 * (ctrl_s >= thr).sum() / max((best_s >= thr).sum(), 1), 1),
            })

ev_comp = pd.DataFrame(comp_rows).groupby(["event", "threshold"])[["matched", "chance_ctrl_15_16", "false_positive_pct_of_matched"]].mean().round(1)
print("\nEvent definition & threshold comparison (mean across the 4 tuning cuts):")
print(ev_comp.to_string())
save_result(ev_comp, "03_s6_payday_event_comparison",
            "Tuning-cut mean: top monthly inflow vs any large inflow across thresholds, with middle-of-month chance control")

# %% [markdown]
# The chance control settles the event definition cleanly. Checking *any* large inflow above 20% of the typical balance
# matches more accounts at 60%, but at the cost of flagging roughly 13 to 17 accounts by pure chance on days 15 and 16.
# Restricting to the single largest inflow of each month can match at most one window per month: at the 60% threshold
# it still identifies more than half the book while keeping middle-of-month false positives close to zero. We carry the
# monthly top-inflow definition and the 60% threshold forward, and also extract each account's weekend rule and extra
# months (July and December at least 1.5× an ordinary month of the same year).

# %%
# Tie-breaker priority when tol1 share is identical:
# 1) higher exact-day share, 2) business-day-from-end anchors over fixed calendar days, 3) next_bday over prev_bday
TYPE_PRIORITY = {"bday_end": 4, "dom_next": 3, "bday_start": 2, "dom_prev": 1}
tie_bonus = np.array([TYPE_PRIORITY[k[0]] * 1e-6 for k in anchor_keys])


def detect_paydays(end_date, min_share=PAYDAY_MIN_SHARE, extra_ratio=EXTRA_RATIO_MIN, min_months=6):
    """Causal payday attributes for every account using only months strictly completed by `end_date`."""
    end_ts = pd.Timestamp(end_date)
    complete_m = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
    m_sel = u_months[complete_m]
    m_years = np.array([m.year for m in m_sel])
    m_nums = np.array([m.month for m in m_sel])

    obs_cnt = month_observed[:, complete_m].sum(axis=1)
    denom = np.maximum(obs_cnt, 1)[:, None]
    s_tol1 = top_tol1[:, :, complete_m].sum(axis=2) / denom
    s_exact = top_exact[:, :, complete_m].sum(axis=2) / denom

    score = s_tol1 + 1e-3 * s_exact + tie_bonus[None, :]
    best_i = np.argmax(score, axis=1)
    idx_acc = np.arange(B.shape[0])
    best_s1 = s_tol1[idx_acc, best_i]
    best_se = s_exact[idx_acc, best_i]
    has_payday = (obs_cnt >= min_months) & (best_s1 >= min_share)

    # Extra-payment months (July / December vs ordinary months of the same year)
    A_best = top_amt[idx_acc, best_i, :][:, complete_m].astype(float)
    ratios_jul, ratios_dec = [], []
    for y in np.unique(m_years):
        in_y = m_years == y
        ord_mask = in_y & ~np.isin(m_nums, [7, 12])
        if not ord_mask.any():
            continue
        ord_med = np.nanmedian(A_best[:, ord_mask], axis=1)
        ord_med = np.where(ord_med > 0, ord_med, np.nan)
        if (in_y & (m_nums == 7)).any():
            ratios_jul.append(np.nanmedian(A_best[:, in_y & (m_nums == 7)], axis=1) / ord_med)
        if (in_y & (m_nums == 12)).any():
            ratios_dec.append(np.nanmedian(A_best[:, in_y & (m_nums == 12)], axis=1) / ord_med)

    jul_ratio = np.nanmedian(np.column_stack(ratios_jul), axis=1) if ratios_jul else np.full(B.shape[0], np.nan)
    dec_ratio = np.nanmedian(np.column_stack(ratios_dec), axis=1) if ratios_dec else np.full(B.shape[0], np.nan)
    extra_jul = has_payday & (jul_ratio >= extra_ratio)
    extra_dec = has_payday & (dec_ratio >= extra_ratio)

    anchor_type = np.where(has_payday, [anchor_keys[i][0] for i in best_i], "none")
    anchor_val = np.where(has_payday, [anchor_keys[i][1] for i in best_i], 0)
    weekend_rule = np.select(
        [anchor_type == "dom_next", anchor_type == "dom_prev", np.isin(anchor_type, ["bday_end", "bday_start"])],
        ["next_bday", "prev_bday", "bday_index"],
        default="none",
    )
    anchor_label = np.where(has_payday, [f"{anchor_keys[i][0]}:{anchor_keys[i][1]}" for i in best_i], "none")

    return pd.DataFrame({
        "has_payday": has_payday,
        "anchor_label": anchor_label,
        "anchor_type": anchor_type,
        "anchor_val": anchor_val.astype(int),
        "weekend_rule": weekend_rule,
        "months_observed": obs_cnt,
        "share_tol1": np.round(best_s1, 3),
        "share_exact": np.round(best_se, 3),
        "jul_ratio": np.round(jul_ratio, 2),
        "dec_ratio": np.round(dec_ratio, 2),
        "extra_jul": extra_jul,
        "extra_dec": extra_dec,
        "has_extra_months": extra_jul | extra_dec,
        "has_both_extra": extra_jul & extra_dec,
    }, index=bal.index)


t0 = time.perf_counter()
payday_by_cut = {o: detect_paydays(o) for o in origins}
elapsed = time.perf_counter() - t0
print(f"\ndetect_paydays across all {len(origins)} cuts took {elapsed:.3f}s ({elapsed / len(origins) * 1000:.1f} ms/cut)")

# Summary across cuts (reporting tuning cuts and reserved cut separately)
cut_summaries = []
for o, df_p in payday_by_cut.items():
    role = "reserved" if o == origins[-1] else "tuning"
    cut_summaries.append({
        "cut": str(o.date()), "role": role,
        "accounts_with_payday": int(df_p.has_payday.sum()),
        "pct_with_payday": round(100 * df_p.has_payday.mean(), 1),
        "bday_end_count": int((df_p.anchor_type == "bday_end").sum()),
        "dom_next_8_count": int((df_p.anchor_label == "dom_next:8").sum()),
        "extra_jul_or_dec": int(df_p.has_extra_months.sum()),
        "extra_both_jul_dec": int(df_p.has_both_extra.sum()),
    })
cut_summary_df = pd.DataFrame(cut_summaries)
print("\nPayday detection across cuts:")
print(cut_summary_df.to_string(index=False))

# Stability from the first tuning cut (2021-12-31) to the last tuning cut (2022-11-01)
p_jan = payday_by_cut[TUNING[0]]
p_nov = payday_by_cut[TUNING[-1]]
both_pd = p_jan.has_payday & p_nov.has_payday
stability = pd.Series({
    "accounts with payday at 2021-12-31": int(p_jan.has_payday.sum()),
    "accounts with payday at 2022-11-01": int(p_nov.has_payday.sum()),
    "accounts matched in both": int(both_pd.sum()),
    "same exact anchor in both (% of matched in both)": round(100 * (p_jan.loc[both_pd, "anchor_label"] == p_nov.loc[both_pd, "anchor_label"]).mean(), 1),
    "same weekend rule in both (% of matched in both)": round(100 * (p_jan.loc[both_pd, "weekend_rule"] == p_nov.loc[both_pd, "weekend_rule"]).mean(), 1),
}, name="stability_2021_12_vs_2022_11")
print("\nCut-to-cut stability (tuning cuts):")
print(stability.to_string())

# Detailed breakdown on the last tuning cut (2022-11-01)
top_anchors = (
    p_nov[p_nov.has_payday]
    .groupby(["anchor_label", "weekend_rule"])
    .agg(accounts=("has_payday", "size"), median_tol1=("share_tol1", "median"),
         median_exact=("share_exact", "median"), extra_both=("has_both_extra", "sum"))
    .sort_values("accounts", ascending=False)
)
print("\nTop payday anchors at last tuning cut (2022-11-01):")
print(top_anchors.head(15).round(3).to_string())

save_result(cut_summary_df, "03_s6_payday_cut_summary", "Payday detection summary across all 5 cuts", index=False)
save_result(stability, "03_s6_payday_stability", "Stability of detected payday anchor and weekend rule from 2021-12-31 to 2022-11-01")
save_result(top_anchors.reset_index(), "03_s6_payday_top_anchors",
            "Anchor breakdown at last tuning cut (2022-11-01): counts, hit shares, extra-month counts", index=False)
save_result(p_nov, "03_s6_payday_per_account_last_tuning",
            "Per-account payday attributes learned strictly before 2022-11-01")

# %% [markdown]
# ### Visualising payday structure and extra-payment months
#
# To verify that the detected anchors correspond to distinct economic regimes rather than noise, we inspect the top
# anchor frequencies, the exact-day versus ±1 day match rates, and the distribution of July and December inflow
# ratios across accounts with a payday.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

top12 = top_anchors.head(12)["accounts"].iloc[::-1]
top12.index = [f"{a[0]} ({a[1]})" for a in top12.index]
top12.plot.barh(ax=axes[0], color="tab:blue")
axes[0].set(title="Top 12 payday anchors (2022-11-01 cut)", xlabel="accounts")

matched_nov = p_nov[p_nov.has_payday]
axes[1].hist(matched_nov["share_exact"], bins=20, alpha=0.65, label="exact day", color="tab:orange")
axes[1].hist(matched_nov["share_tol1"], bins=20, alpha=0.65, label="±1 day", color="tab:blue")
axes[1].axvline(PAYDAY_MIN_SHARE, color="red", ls="--", lw=1, label=f"threshold ({PAYDAY_MIN_SHARE:.0%})")
axes[1].set(title="Monthly match rate among matched accounts", xlabel="share of observed months")
axes[1].legend()

r_plot = matched_nov[["jul_ratio", "dec_ratio"]].dropna().clip(0, 3.5)
axes[2].scatter(r_plot["jul_ratio"], r_plot["dec_ratio"], s=16, alpha=0.6, color="tab:green")
axes[2].axvline(EXTRA_RATIO_MIN, color="red", ls="--", lw=1)
axes[2].axhline(EXTRA_RATIO_MIN, color="red", ls="--", lw=1)
axes[2].set(title="July vs December ratio to ordinary months", xlabel="July / ordinary month", ylabel="December / ordinary month")

plt.tight_layout()
save_figure(fig, "03_s6_payday_structure")
plt.show()

# %% [markdown]
# ### 6.3 The payday-aligned profile (T11)
#
# The profile of Sprint 2 groups the last 365 days by calendar day of the month, within two days. That spreads an
# end-of-month salary over days 28 to 31 and mixes the pension of the 8th with its neighbours when the 8th falls on a
# weekend. The aligned profile counts days from each account's expected payday instead (0 on payday, +1 to +15 after
# it, −15 to −1 before the next one), within one day, and keeps the calendar-day profile for accounts without a payday.

# %%
anchor_to_id = {k: i for i, k in enumerate(anchor_keys)}


def build_signed_phase_matrix(cal_df):
    """Precompute signed days from expected payday (anchors x days) from 2020-01-01 through 2023-01-31."""
    # Extend one month past both ends so every day in 2020-01..2023-01 has a prior and next payday
    ext_dates = pd.date_range("2019-12-01", "2023-02-28", freq="D")
    b_ext = ext_dates[ext_dates.dayofweek < 5]
    p_ext = b_ext.to_period("M")
    b_end_ext = pd.Series(-(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=False).to_numpy() - 1), index=b_ext)
    b_sta_ext = pd.Series(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=True).to_numpy(), index=b_ext)

    anchor_dates = {ak: [] for ak in anchor_keys}
    for m in ext_dates.to_period("M").unique():
        d0, d1 = m.to_timestamp(how="start"), m.to_timestamp(how="end")
        dim = d1.day
        sub_end, sub_sta = b_end_ext.loc[d0:d1], b_sta_ext.loc[d0:d1]
        for b in (0, -1, -2):
            anchor_dates[("bday_end", b)].append(sub_end.index[sub_end == b][0])
        for b in (1, 2, 3):
            anchor_dates[("bday_start", b)].append(sub_sta.index[sub_sta == b][0])
        for k in range(1, 31):
            dk = pd.Timestamp(year=m.year, month=m.month, day=min(k, dim))
            dn = dk
            while dn.dayofweek >= 5:
                dn += pd.Timedelta(days=1)
            anchor_dates[("dom_next", k)].append(dn)
            dp = dk
            while dp.dayofweek >= 5:
                dp -= pd.Timedelta(days=1)
            anchor_dates[("dom_prev", k)].append(dp)

    target_ns = cal_df.index.to_numpy().astype("datetime64[D]")
    phase = np.zeros((len(anchor_keys), len(cal_df)), dtype=np.int16)
    for ai, ak in enumerate(anchor_keys):
        pdates = np.array(sorted(set(anchor_dates[ak])), dtype="datetime64[D]")
        pos = np.searchsorted(pdates, target_ns, side="right") - 1
        d_since = (target_ns - pdates[pos]).astype(np.int16)
        d_to = (pdates[pos + 1] - target_ns).astype(np.int16)
        phase[ai] = np.where(d_since <= 15, d_since, -d_to)
    return phase



signed_phase = build_signed_phase_matrix(cal_table)


def anchor_ids_at(end_idx):
    """Causal anchor index (-1 if no payday) using only completed months strictly before `dates[end_idx - 1]`."""
    p_df = detect_paydays(dates[end_idx - 1])
    aids = np.full(B.shape[0], -1, dtype=int)
    for i, (hp, at, av) in enumerate(zip(p_df["has_payday"], p_df["anchor_type"], p_df["anchor_val"])):
        if hp:
            aids[i] = anchor_to_id[(at, int(av))]
    return aids


def aligned_profile_parts(end, anchor_ids, M=365, tol=1, fallback_tol=2):
    """Payday-aligned profile for accounts with `anchor_ids >= 0`, and `dom` profile for the rest."""
    has_pd = anchor_ids >= 0
    T = B[:, :end]
    hist = np.arange(max(0, end - M), end)
    P = np.full((B.shape[0], HORIZON), np.nan)
    C = np.full_like(P, np.nan)

    no_pd_idx = np.flatnonzero(~has_pd)
    if len(no_pd_idx) > 0:
        hd = dom[hist]
        T_no = T[no_pd_idx]
        for h in range(HORIZON):
            diff = np.abs(hd - dom[end + h])
            diff = np.minimum(diff, 31 - diff)
            X = T_no[:, hist[diff <= fallback_tol]]
            med = weighted_median_inv(X)
            P[no_pd_idx, h] = np.where(np.isfinite(med), med, T_no[:, -1])
            C[no_pd_idx, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)

    if has_pd.any():
        for aid in np.unique(anchor_ids[has_pd]):
            acc_idx = np.flatnonzero(anchor_ids == aid)
            ph_all = signed_phase[aid]
            ph_hist = ph_all[hist]
            T_sub = T[acc_idx]
            for h in range(HORIZON):
                diff = np.abs(ph_hist - ph_all[end + h])
                diff = np.minimum(diff, 30 - diff)
                X = T_sub[:, hist[diff <= tol]]
                med = weighted_median_inv(X)
                P[acc_idx, h] = np.where(np.isfinite(med), med, T_sub[:, -1])
                C[acc_idx, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
    return P, C



anchor_cache, aligned_cache = {}, {}


def cached_anchor_ids(end_idx):
    key = dates[end_idx - 1].to_period("M")
    if key not in anchor_cache:
        anchor_cache[key] = anchor_ids_at(end_idx)
    return anchor_cache[key]


def aligned_profile(end):
    """Payday-aligned profile (tol=1) at column `end`, with the payday of each account learned before `end`."""
    if end not in aligned_cache:
        aligned_cache[end] = aligned_profile_parts(end, cached_anchor_ids(end), tol=1)
    return aligned_cache[end]

# %% [markdown]
# #### Which window width, and does it help the LightGBM?
#
# In Sprint 2 (§8), `profile_parts` grouped the last 365 days by calendar day of the month (`dom`) with a ±2 day
# window. That smears end-of-month salaries across days 28 to 31 and mixes day-8 pensions with neighbouring days when
# the 8th falls on a weekend. Here we ask whether aligning the profile by signed days from each account's expected
# payday (0 on payday, +1 to +15 after payday, -15 to -1 before the next payday, keeping `dom` for accounts without
# a payday) improves forecasts in the near-zero segment and as a feature for the volatile-segment LightGBM.
#
# Every comparison below uses only the four tuning windows (`origins[:-1]`, leaving `2022-12-02` reserved), reports
# percentage and euro errors side by side with and without each fold's largest contributor, and checks the paired
# account-level bootstrap 95% confidence interval against Sprint 2.
#
# These two comparisons come from the calendar draft and were made on the near-zero and volatile accounts of Sprint 2
# (with the 20% flag and both guards), with the profile on its own rather than inside the whole pipeline. They choose
# the window width; the test of the chosen profile inside the adopted pipeline follows in 6.4.

# %%
RUN_GBM_T11 = True          # False skips the LightGBM comparison of the aligned profile (about 2 minutes on medium)


METRICS_T11 = [
    "MAPE (official)", "median per-account MAPE", f"MAPE |actual|>={NEAR_ZERO:.0f}",
    "WAPE", "MAE (EUR)", "median AE (EUR)", "sMAPE", "MASE",
]


def evaluate_t11(actual, forecast, naive_last):
    a = np.asarray(actual, float)
    f = np.broadcast_to(np.asarray(forecast, float), a.shape)
    nl = np.broadcast_to(np.asarray(naive_last, float), a.shape)
    fin = np.isfinite(a) & np.isfinite(f)
    ok100 = fin & (np.abs(a) >= NEAR_ZERO)
    err_eur = np.abs(a[fin] - f[fin])
    naive_mae = float(np.mean(np.abs(a[fin] - nl[fin])))
    smape = 200 * np.mean(err_eur / np.maximum(np.abs(a[fin]) + np.abs(f[fin]), 1.0))
    return {
        "MAPE (official)": float(100 * np.mean(ape(a[fin], f[fin]))),
        "median per-account MAPE": float(np.nanmedian(mape_per_account(a, f))),
        f"MAPE |actual|>={NEAR_ZERO:.0f}": float(100 * np.mean(ape(a[ok100], f[ok100]))),
        "WAPE": float(100 * np.sum(err_eur) / np.sum(np.abs(a[fin]))),
        "MAE (EUR)": float(np.mean(err_eur)),
        "median AE (EUR)": float(np.median(err_eur)),
        "sMAPE": float(smape),
        "MASE": float(np.mean(err_eur) / naive_mae) if naive_mae > 0 else np.nan,
    }


def metrics_without_top_t11(actual, forecast, naive_last):
    """Evaluate after dropping the account with the largest total APE in the fold."""
    err = ape(actual, forecast)
    keep = np.arange(len(actual)) != np.nanargmax(np.nansum(err, 1))
    return evaluate_t11(actual[keep], forecast[keep], naive_last[keep])


def paired_bootstrap_masked(A_list, Fc_list, Fr_list, mask_list, n_boot=N_BOOT, seed=RANDOM_STATE, drop_top=False):
    """Account-level paired bootstrap (candidate minus reference) across the tuning folds."""
    rng = np.random.default_rng(seed)
    n_acc, n_f = A_list[0].shape[0], len(A_list)
    ape_c = np.zeros((n_acc, n_f))
    ape_r = np.zeros((n_acc, n_f))
    eur_c = np.zeros((n_acc, n_f))
    eur_r = np.zeros((n_acc, n_f))
    cnt = np.zeros((n_acc, n_f))
    for k, (A, Fc, Fr, m) in enumerate(zip(A_list, Fc_list, Fr_list, mask_list)):
        mm = m.copy()
        if drop_top and mm.any():
            err_ref = np.where(mm[:, None], ape(A, Fr), -1.0)
            mm[int(np.nanargmax(np.nansum(err_ref, 1)))] = False
        fin = mm[:, None] & np.isfinite(A) & np.isfinite(Fc) & np.isfinite(Fr)
        cnt[:, k] = fin.sum(1)
        ape_c[:, k] = np.where(fin, 100 * ape(A, Fc), 0.0).sum(1)
        ape_r[:, k] = np.where(fin, 100 * ape(A, Fr), 0.0).sum(1)
        eur_c[:, k] = np.where(fin, np.abs(A - Fc), 0.0).sum(1)
        eur_r[:, k] = np.where(fin, np.abs(A - Fr), 0.0).sum(1)

    obs_off = float(np.mean(ape_c.sum(0) / np.maximum(cnt.sum(0), 1)) - np.mean(ape_r.sum(0) / np.maximum(cnt.sum(0), 1)))
    obs_mae = float((eur_c.sum() - eur_r.sum()) / np.maximum(cnt.sum(), 1))
    in_seg = cnt.sum(1) > 0
    obs_med = float(np.median(ape_c[in_seg].sum(1) / cnt[in_seg].sum(1)) - np.median(ape_r[in_seg].sum(1) / cnt[in_seg].sum(1)))

    d_off, d_med, d_mae = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_acc, size=n_acc)
        dc = np.maximum(cnt[idx].sum(0), 1)
        d_off[b] = np.mean(ape_c[idx].sum(0) / dc) - np.mean(ape_r[idx].sum(0) / dc)
        d_mae[b] = (eur_c[idx].sum() - eur_r[idx].sum()) / np.maximum(cnt[idx].sum(), 1)
        sub = cnt[idx].sum(1) > 0
        if sub.any():
            d_med[b] = (
                np.median(ape_c[idx][sub].sum(1) / cnt[idx][sub].sum(1))
                - np.median(ape_r[idx][sub].sum(1) / cnt[idx][sub].sum(1))
            )
        else:
            d_med[b] = np.nan

    return pd.DataFrame({
        "diff": [obs_off, obs_med, obs_mae],
        "ci95_low": [np.nanpercentile(d_off, 2.5), np.nanpercentile(d_med, 2.5), np.nanpercentile(d_mae, 2.5)],
        "ci95_high": [np.nanpercentile(d_off, 97.5), np.nanpercentile(d_med, 97.5), np.nanpercentile(d_mae, 97.5)],
    }, index=["MAPE (official) [p.p.]", "median per-account MAPE [p.p.]", "MAE (EUR)"])


def profile_parts_dom(end, M=365, tol=2):
    """Sprint 2 calendar-day profile (kept as reference and fallback for accounts without a payday)."""
    hist = np.arange(max(0, end - M), end)
    hd = dom[hist]
    T = B[:, :end]
    P = np.full((B.shape[0], HORIZON), np.nan)
    C = np.full_like(P, np.nan)
    for h in range(HORIZON):
        diff = np.abs(hd - dom[end + h])
        diff = np.minimum(diff, 31 - diff)
        X = T[:, hist[diff <= tol]]
        med = weighted_median_inv(X)
        P[:, h] = med
        C[:, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
    return np.where(np.isfinite(P), P, T[:, -1:]), C


def eval_near_zero(mode, tol=1, use_q_fixed=True):
    rows_all, rows_notop, A_l, F_l, m_nz_l, m_pd_l = [], [], [], [], [], []
    for o in TUNING:
        e = cut[o]
        T, A = B[:, :e], B[:, e:e + HORIZON]
        nl = np.repeat(T[:, -1:], HORIZON, 1)
        m_nz = segments_v2(T) == "near-zero / overdraft"
        aid = cached_anchor_ids(e)
        P, C = profile_parts_dom(e, tol=2) if mode == "dom" else aligned_profile_parts(e, aid, tol=tol)
        if use_q_fixed:
            q, sh = 0.9, 1.0
        else:
            inner = []
            for ie in (e - 60, e - 30):
                Pi, Ci = profile_parts_dom(ie, tol=2) if mode == "dom" else aligned_profile_parts(ie, cached_anchor_ids(ie), tol=tol)
                inner.append((ie, Pi, Ci))
            scores = {}
            for qg in Q_GRID:
                for sg in S_GRID:
                    s = 0.0
                    for ie, Pi, Ci in inner:
                        Gi = level_shift_guard(recent_range_guard(gated(Pi, Ci, qg, sg), B[:, :ie]), B[:, :ie])
                        s += float(100 * np.mean(ape(B[m_nz, ie:ie + HORIZON], Gi[m_nz])))
                    scores[(qg, sg)] = s
            q, sh = min(scores, key=scores.get)

        G = level_shift_guard(recent_range_guard(gated(P, C, q, sh), T), T)
        fold = str((o + pd.Timedelta(days=1)).date())
        rows_all.append({"fold": fold, **evaluate_t11(A[m_nz], G[m_nz], nl[m_nz])})
        rows_notop.append({"fold": fold, **metrics_without_top_t11(A[m_nz], G[m_nz], nl[m_nz])})
        A_l.append(A); F_l.append(G); m_nz_l.append(m_nz); m_pd_l.append(m_nz & (aid >= 0))
    return pd.DataFrame(rows_all), pd.DataFrame(rows_notop), A_l, F_l, m_nz_l, m_pd_l


nz_specs = [
    ("dom q=0.9 (Sprint 2 ref)", "dom", 2, True),
    ("aligned tol=0 q=0.9", "aligned", 0, True),
    ("aligned tol=1 q=0.9", "aligned", 1, True),
    ("aligned tol=2 q=0.9", "aligned", 2, True),
    ("dom tuned (Sprint 2 ref)", "dom", 2, False),
    ("aligned tol=1 tuned", "aligned", 1, False),
]
nz_runs = {name: eval_near_zero(mode, tol=tol, use_q_fixed=qf) for name, mode, tol, qf in nz_specs}
ref_fixed = nz_runs["dom q=0.9 (Sprint 2 ref)"]
ref_tuned = nz_runs["dom tuned (Sprint 2 ref)"]

nz_table = []
for name, _, _, qf in nz_specs:
    df_all, df_no, *_ = nz_runs[name]
    ref_df = ref_fixed[0] if qf else ref_tuned[0]
    wins = int((df_all["MAPE (official)"] < ref_df["MAPE (official)"]).sum())
    for ver, df_v in (("all accounts", df_all), ("without largest contributor", df_no)):
        nz_table.append({"version": ver, "method": name, "folds_won_of_4": wins, **df_v.drop(columns="fold").mean().to_dict()})

nz_summary = pd.DataFrame(nz_table).set_index(["version", "method"])
print("\n=== T11 Part A: Near-zero segment (mean over 4 tuning folds) ===")
print(nz_summary.round(2).to_string())

# Bootstrap 95% CI for aligned tol=1 (q=0.9) vs dom (q=0.9): all near-zero & payday-only subset
aln_fixed = nz_runs["aligned tol=1 q=0.9"]
boot_rows = []
for scope, masks in (("all near-zero", ref_fixed[4]), ("payday-only near-zero", ref_fixed[5])):
    for drop_top in (False, True):
        b_df = paired_bootstrap_masked(ref_fixed[2], aln_fixed[3], ref_fixed[3], masks, drop_top=drop_top)
        b_df["scope"] = scope
        b_df["version"] = "without top contributor" if drop_top else "all accounts"
        boot_rows.append(b_df.reset_index().rename(columns={"index": "metric"}))
nz_boot = pd.concat(boot_rows, ignore_index=True)
print("\nNear-zero paired bootstrap (aligned tol=1 minus dom, q=0.9, 1000 resamples):")
print(nz_boot.round(3).to_string(index=False))

save_result(nz_summary.reset_index(), "03_s6_aligned_profile_near_zero",
            "T11 near-zero segment comparison across 4 tuning folds (with and without top contributor)", index=False)
save_result(nz_boot, "03_s6_aligned_profile_near_zero_bootstrap",
            "T11 near-zero paired bootstrap 95% CI (aligned tol=1 minus dom, all near-zero and payday-only)", index=False)

# %% [markdown]
# In the near-zero segment, `tol=1` (a three-day window around the aligned payday phase) is clearly the best window
# width: `tol=0` has too few observations per bin (~12 days a year) and `tol=2` smears the signal back out toward the
# unaligned calendar profile. Compared against the Sprint 2 `dom` reference (`q=0.9`), the `tol=1` aligned profile
# improves every measure across 3 of the 4 tuning folds (95.62% vs 95.85% official MAPE, 94.52% vs 94.75% median
# per-account MAPE, 81.65% vs 82.58% on balances of at least €100, and €2,318.97 vs €2,325.07 MAE), with its largest
# gain in January 2022 where the 8th fell on a Saturday (matching the Sunday shift coming in January 2023). On the
# paired account bootstrap, the reduction in euro error is robust (95% CI `[-9.00, -3.73]` EUR across the segment and
# `[-18.60, -8.14]` EUR on accounts with a payday), while the official MAPE confidence interval still crosses zero
# (`[-0.94, +0.49]` p.p.), because the `q=0.9` gate only activates on roughly a third of near-zero days.
#
# Next, we check the second half of T11: whether replacing `dom` with the `tol=1` aligned profile inside the global
# LightGBM features helps on the volatile positive accounts.

# %%
def gbm_features_t11(e, ids_mask, mode="dom", tol=1):
    T = B[:, :e]
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])
    P, C = profile_parts_dom(e, M=365, tol=2) if mode == "dom" else aligned_profile_parts(e, cached_anchor_ids(e), M=365, tol=tol)
    feats = {
        "last": (T[:, -1] - ref) / typical, "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typical,
        "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typical, "min30": (np.nanmin(T[:, -30:], 1) - ref) / typical,
        "max30": (np.nanmax(T[:, -30:], 1) - ref) / typical, "std30": np.nanstd(T[:, -30:], 1) / typical,
        "pos90": np.nanmean(T[:, -90:] > 0, 1), "ref": ref / typical,
    }
    ids = np.where(ids_mask)[0]
    rows = []
    for h in range(HORIZON):
        d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
        d["horizon"] = h + 1
        d["dom"] = dom[e + h]
        d["dow"] = dates[e + h].dayofweek
        d["profile"] = (P[ids, h] - ref[ids]) / typical[ids]
        d["agree"] = C[ids, h]
        d["acct"] = ids
        rows.append(d)
    return pd.concat(rows, ignore_index=True), ref, typical


def gbm_forecast_t11(e, train_mask, predict_mask, mode="dom", tol=1, step=15):
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        X, ref, typical = gbm_features_t11(j, train_mask, mode=mode, tol=tol)
        A = B[X["acct"].to_numpy(), j + X["horizon"].to_numpy() - 1]
        ok = np.isfinite(A) & np.isfinite(X["last"])
        y = (A - ref[X["acct"]]) / typical[X["acct"]]
        w = np.minimum(typical[X["acct"]] / (np.abs(A) + MAPE_OFFSET), WEIGHT_CAP)
        Xs.append(X[ok]); ys.append(y[ok]); ws.append(w[ok])
    X = pd.concat(Xs); y = np.concatenate(ys); w = np.concatenate(ws)
    feats = [c for c in X.columns if c != "acct"]
    model = lgb.LGBMRegressor(**GBM_PARAMS)
    model.fit(X[feats], y, sample_weight=w)
    Xp, ref, typical = gbm_features_t11(e, predict_mask, mode=mode, tol=tol)
    pred = model.predict(Xp[feats]) * typical[Xp["acct"]] + ref[Xp["acct"]]
    out = np.full((B.shape[0], HORIZON), np.nan)
    out[Xp["acct"].to_numpy(), Xp["horizon"].to_numpy() - 1] = pred
    return out


if RUN_GBM_T11:
    gbm_runs = {}
    for label, mode, tol in (("GBM dom profile (Sprint 2 ref)", "dom", 2), ("GBM aligned profile tol=1", "aligned", 1)):
        t0 = time.perf_counter()
        raw_all, raw_no, z_all, z_no = [], [], [], []
        A_l, Fraw_l, Fz_l, m_l = [], [], [], []
        for o in TUNING:
            e = cut[o]; T, A = B[:, :e], B[:, e:e + HORIZON]
            nl = np.repeat(T[:, -1:], HORIZON, 1)
            m = segments_v2(T) == "volatile positive"
            F_in = gbm_forecast_t11(e - HORIZON, m, m, mode=mode, tol=tol)
            A_in = B[:, e - HORIZON:e]
            nl_in = np.repeat(B[:, e - HORIZON - 1:e - HORIZON], HORIZON, 1)
            scored = {c: evaluate_t11(A_in[m], zero_small(F_in, B[:, :e - HORIZON], c)[m], nl_in[m]) for c in ZERO_GRID}
            allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
            c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
            F = gbm_forecast_t11(e, m, m, mode=mode, tol=tol)
            Fz = zero_small(F, T, c_best)
            fold = str((o + pd.Timedelta(days=1)).date())
            raw_all.append({"fold": fold, **evaluate_t11(A[m], F[m], nl[m])})
            raw_no.append({"fold": fold, **metrics_without_top_t11(A[m], F[m], nl[m])})
            z_all.append({"fold": fold, **evaluate_t11(A[m], Fz[m], nl[m])})
            z_no.append({"fold": fold, **metrics_without_top_t11(A[m], Fz[m], nl[m])})
            A_l.append(A); Fraw_l.append(F); Fz_l.append(Fz); m_l.append(m)
        print(f"{label} finished in {time.perf_counter() - t0:.1f}s")
        gbm_runs[label] = (pd.DataFrame(raw_all), pd.DataFrame(raw_no), pd.DataFrame(z_all), pd.DataFrame(z_no), A_l, Fraw_l, Fz_l, m_l)

    ref_g = gbm_runs["GBM dom profile (Sprint 2 ref)"]
    aln_g = gbm_runs["GBM aligned profile tol=1"]
    gbm_rows = []
    for label, run in gbm_runs.items():
        for stage, idx_all, idx_no, ref_idx in (("raw", 0, 1, 0), ("zeroed", 2, 3, 2)):
            wins = int((run[idx_all]["MAPE (official)"] < ref_g[ref_idx]["MAPE (official)"]).sum())
            for ver, df_v in (("all accounts", run[idx_all]), ("without largest contributor", run[idx_no])):
                gbm_rows.append({"stage": stage, "version": ver, "method": label, "folds_won_of_4": wins,
                                 **df_v.drop(columns="fold").mean().to_dict()})
    gbm_summary = pd.DataFrame(gbm_rows).set_index(["stage", "version", "method"])
    print("\n=== T11 Part B: Volatile LightGBM (mean over 4 tuning folds) ===")
    print(gbm_summary.round(2).to_string())

    gbm_boot_rows = []
    for stage, idx_f in (("raw", 5), ("zeroed", 6)):
        for drop_top in (False, True):
            b_df = paired_bootstrap_masked(ref_g[4], aln_g[idx_f], ref_g[idx_f], ref_g[7], drop_top=drop_top)
            b_df["stage"] = stage
            b_df["version"] = "without top contributor" if drop_top else "all accounts"
            gbm_boot_rows.append(b_df.reset_index().rename(columns={"index": "metric"}))
    gbm_boot = pd.concat(gbm_boot_rows, ignore_index=True)
    print("\nVolatile LightGBM paired bootstrap (aligned tol=1 minus dom, 1000 resamples):")
    print(gbm_boot.round(3).to_string(index=False))

    save_result(gbm_summary.reset_index(), "03_s6_aligned_profile_gbm",
                "T11 volatile LightGBM comparison across 4 tuning folds (raw and zeroed, with and without top contributor)", index=False)
    save_result(gbm_boot, "03_s6_aligned_profile_gbm_bootstrap",
                "T11 volatile LightGBM paired bootstrap 95% CI (aligned tol=1 minus dom)", index=False)

# %% [markdown]
# In the volatile accounts, giving the LightGBM the aligned profile instead of the calendar-day profile (only the
# `profile` and `agree` features change) pulls the two measures apart. On the official MAPE it does slightly worse:
# after the small forecasts are set to zero, 88.3% against 87.7% (+0.57 points, 95% interval −0.55 to +1.88), with a
# win in only one of the four tuning folds, so it does not pass the decision rule. In euros it does much better: the
# mean absolute error falls by about €430 (from €5,392 to €4,956; interval −€1,281 to +€1, and below zero before the
# zeroing). The aligned profile places the volatile balances better in time, which matters most for large balances,
# but that does not show on a measure dominated by small ones. It stays out of the LightGBM for now, and it is the
# first candidate if the final evaluation is in euros; T15 tests it again next to the direct payday features (the
# days to the next payday, the extra months).

# %% [markdown]
# ### 6.4 Does the payday-aligned profile improve the adopted pipeline?
#
# The calendar draft compared the aligned profile with the calendar-day profile on their own, on the near-zero
# accounts of Sprint 2 (with the 20% flag and both guards). In the pipeline the profile does not act alone: its gate is
# tuned on the two windows before the cut, and the recent-range guard keeps it inside the range of the last 30 days.
# So we put the aligned profile into the adopted pipeline (Sprint 1 segments without the 20% flag, recent-range guard
# only) and change nothing else. Accounts without a detected payday keep the
# calendar-day profile, as in the draft.

# %%
ALIGNED = "adopted pipeline, payday-aligned profile"
fc_aligned, near_aligned, has_pd = {}, {}, {}
for o in TUNING:
    e = cut[o]
    nz = seg_s1[o] == "near-zero / overdraft"
    F_near = near_forecast(e, nz, ADOPTED_GUARDS, profile=aligned_profile)
    near_aligned[o] = F_near
    fc_aligned[o] = adopted_pipeline(o, near=F_near)
    has_pd[o] = cached_anchor_ids(e) >= 0
    print(f"{fold_name(o)}: aligned profile done ({time.time() - t_start:.0f}s)")

aln_rows = []
for o in TUNING:
    nz = seg_s1[o] == "near-zero / overdraft"
    for name, F in (("adopted pipeline", REFERENCES["adopted pipeline"][o]), (ALIGNED, fc_aligned[o])):
        for scope, m in (("all accounts", np.ones(N_ACC, bool)), ("near-zero accounts", nz),
                         ("near-zero with a payday", nz & has_pd[o]), ("near-zero without a payday", nz & ~has_pd[o])):
            aln_rows.append({"fold": fold_name(o), "system": name, "scope": scope, "accounts": int(m.sum()),
                             **evaluate(actual[o][m], F[m], naive[o][m])})
        aln_rows.append({"fold": fold_name(o), "system": name, "scope": "all accounts, without the largest contributor",
                         "accounts": N_ACC - 1, **metrics_without_top(actual[o], F, naive[o])})
aln_res = pd.DataFrame(aln_rows)
display(aln_res.groupby(["scope", "system"], sort=False)[["accounts"] + METRICS].mean().round(2))
print("Official MAPE by fold, all accounts:")
display(aln_res[aln_res.scope == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)").round(1))

aln_sums = {o: account_sums(actual[o], fc_aligned[o]) for o in TUNING}
nz_masks = {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}
aln_decision = pd.DataFrame([decide(ALIGNED + " (all accounts)", aln_sums, ref_sums["adopted pipeline"]),
                             decide(ALIGNED + " (near-zero accounts)", aln_sums, ref_sums["adopted pipeline"], nz_masks)]
                            ).set_index("candidate")
display(aln_decision.T.round(2))
save_result(aln_res, "03_s6_aligned_profile_pipeline", "Payday-aligned profile inside the adopted pipeline against the "
            "adopted pipeline: all measures by tuning fold, on all accounts and on near-zero accounts with and without "
            "a payday", index=False)
save_result(aln_decision, "03_s6_aligned_profile_decision", "Rule 12 for the payday-aligned profile inside the adopted "
            "pipeline, with and without the bootstrap interval condition")

row = aln_decision.iloc[0]
record_decision("6", "T11", "Does the payday-aligned profile improve the adopted pipeline?",
                "calendar-day profile (+/-2 days) vs payday-aligned profile (+/-1 day from each account's payday, "
                "calendar-day profile for accounts without one), inside the adopted pipeline",
                "rule 12 on all accounts over the four tuning folds",
                f"official MAPE {row['MAPE (official): difference']:+.2f} p.p. "
                f"(CI {row['official MAPE: ci95 low']:+.2f} to {row['official MAPE: ci95 high']:+.2f}), "
                f"median per-account {row['median per-account MAPE: difference']:+.2f} p.p., "
                f"MAE {row['MAE (EUR): difference']:+.1f} EUR, folds won {row['folds won']}",
                "accepted" if row["accepted (rule 12)"] else "not accepted")

# %% [markdown]
# The payday-aligned profile is the first new forecast of this sprint that passes the decision rule. Inside the
# adopted pipeline it lowers the official MAPE by 0.24 points (95% interval −0.41 to −0.02), the median per-account
# MAPE by 1.56 points, the MAPE on balances of at least €100 by 0.51 points and the mean absolute error by €3, and it
# wins in three of the four tuning folds (in October it is 0.2 points worse). The gain is small but consistent, and it
# comes where it should: on the near-zero accounts with a detected payday (about 94 per fold) the official MAPE falls
# from 91.7% to 90.5% and the median per-account MAPE from 95.6% to 93.1%, while the near-zero accounts without a
# payday keep the calendar-day profile and do not move. This confirms, inside the pipeline, what the calendar draft
# had found for the profile on its own.
#
# We adopt it. From here on, the pipeline with the lowest official MAPE so far, which every later section starts from,
# is the adopted pipeline of section 3 with the payday-aligned profile for the near-zero accounts. We call it the
# current best pipeline.

# %%
def best_pipeline(o, **pieces):
    """The current best pipeline (lowest official MAPE so far), which every later section starts from: the adopted pipeline with the payday-aligned profile. Any piece
    can still be replaced (for instance `near` when a candidate changes which accounts are near zero)."""
    pieces.setdefault("near", near_aligned[o])
    return adopted_pipeline(o, **pieces)


BEST = "current best pipeline (adopted pipeline, payday-aligned profile)"
best_fc = {o: fc_aligned[o] for o in TUNING}
best_sums = aln_sums

# %% [markdown]
# ### 6.5 Recurring debits (T12)
#
# In Sprint 1 (D2), recurring payments were identified only when the exact net daily change repeated in at least six
# months with `day_of_month_std <= 2`, and the computation was capped at `MAX_TEST_ACCOUNTS = 1000`. That cap leaves
# out most of the large dataset, and exact-cent equality misses two realities of daily net balances: small rounding
# drift (a debit alternating by ±1 cent) and same-day mixing (a fixed debit combined with ordinary card spending on the
# same day).
#
# Here we test a causal three-layer detector over all accounts: (1) group negative moves (`<= -5 EUR`) within
# ±0.03 EUR, (2) seed candidates appearing isolated in at least 3 months and recover other months on the same anchor
# (±1 day) whose net outflow is at least as large (`dB <= amt + 0.05`), requiring at least 6 total months, recent
# activity, and at least 3× lift over non-anchor weekdays, and (3) detect an optional monthly outflow anchor for
# accounts whose recurring bills are always mixed or slightly variable. We then test both projecting these debits
# directly onto forecasts and passing them as features to the volatile-segment LightGBM.
#
# Like the window-width comparison of 6.3, these tests come from the calendar draft and use the segments of Sprint 2
# (with the 20% flag) and the profile on its own; the features that survive are tested again in section 7.

# %%
# Precompute anchor column lookup across all months (2020-01..2023-01) and out-of-sample window (2023-01)
ext_dates_t12 = pd.date_range("2019-12-01", "2023-02-28", freq="D")
ext_b_t12 = ext_dates_t12[ext_dates_t12.dayofweek < 5]
ext_p_t12 = ext_b_t12.to_period("M")
ext_b_end = pd.Series(-(pd.Series(np.arange(len(ext_b_t12)), index=ext_b_t12).groupby(ext_p_t12).rank(ascending=False).to_numpy() - 1), index=ext_b_t12)
ext_b_sta = pd.Series(pd.Series(np.arange(len(ext_b_t12)), index=ext_b_t12).groupby(ext_p_t12).rank(ascending=True).to_numpy(), index=ext_b_t12)

ext_months_t12 = pd.date_range(dates.min(), "2023-01-31", freq="D").to_period("M").unique()
anchor_ts_by_month = {}
for m in ext_months_t12:
    d0, d1 = m.to_timestamp(how="start"), m.to_timestamp(how="end")
    dim = d1.day
    sub_end, sub_sta = ext_b_end.loc[d0:d1], ext_b_sta.loc[d0:d1]
    rec_m = {}
    for b in (0, -1, -2):
        rec_m[("bday_end", b)] = sub_end.index[sub_end == b][0]
    for b in (1, 2, 3):
        rec_m[("bday_start", b)] = sub_sta.index[sub_sta == b][0]
    for k in range(1, 31):
        dk = pd.Timestamp(year=m.year, month=m.month, day=min(k, dim))
        dn = dk
        while dn.dayofweek >= 5:
            dn += pd.Timedelta(days=1)
        rec_m[("dom_next", k)] = dn
        dp = dk
        while dp.dayofweek >= 5:
            dp -= pd.Timedelta(days=1)
        rec_m[("dom_prev", k)] = dp
    anchor_ts_by_month[m] = rec_m

anchor_col_hist = np.full((len(anchor_keys), len(u_months)), -1, dtype=int)
for mi, m in enumerate(u_months):
    for ai, ak in enumerate(anchor_keys):
        anchor_col_hist[ai, mi] = day_to_col.get(anchor_ts_by_month[m][ak], -1)
m_to_mi = {m: mi for mi, m in enumerate(u_months)}


def _candidate_anchor_indices(dom_med, dom_std):
    if np.isnan(dom_std) or dom_std > 3.5:
        return list(range(len(anchor_keys)))
    k0 = int(np.round(dom_med))
    cands = []
    for idx_a, (at, av) in enumerate(anchor_keys):
        if at.startswith("dom_"):
            dist = min(abs(av - k0), 30 - abs(av - k0))
            if dist <= 2 or (k0 == 31 and av in (1, 2, 29, 30)):
                cands.append(idx_a)
        elif at == "bday_end" and (k0 >= 26 or k0 <= 2):
            cands.append(idx_a)
        elif at == "bday_start" and k0 <= 5:
            cands.append(idx_a)
    return cands


def detect_recurring_debits_d2(end_date):
    """Sprint 1 (D2) baseline without the MAX_TEST_ACCOUNTS cap: exact cents, >= 6 months, dom_std <= 2."""
    end_ts = pd.Timestamp(end_date)
    sel = dates <= end_ts
    D_c, dates_c = dB[:, sel], dates[sel]
    nz = np.isfinite(D_c) & (D_c <= -MIN_INFLOW_EUR)
    ai, ti = np.nonzero(nz)
    tx = pd.DataFrame({"acc_i": ai, "date": dates_c[ti], "amt": np.round(D_c[nz], 2)})
    tx["m"] = tx["date"].dt.to_period("M")
    tx["dom"] = tx["date"].dt.day
    g = tx.groupby(["acc_i", "amt"]).agg(months=("m", "nunique"), dom_med=("dom", "median"), dom_std=("dom", "std"), last_date=("date", "max")).reset_index()
    return g[(g.months >= 6) & (g.dom_std <= 2.0)].copy()


def detect_recurring_debits(end_date, min_seed=3, min_total=6, amt_tol=0.03, max_bg_daily=0.15, min_lift=3.0):
    """Vectorised Seed & Recover detector using only data strictly <= `end_date`."""
    end_ts = pd.Timestamp(end_date)
    sel = dates <= end_ts
    D_c, dates_c = dB[:, sel], dates[sel]
    n_days_c = len(dates_c)
    complete_m = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
    m_idx_c = np.flatnonzero(complete_m)
    if len(m_idx_c) < min_total:
        return pd.DataFrame(columns=["acc_i", "ACCOUNT_ID", "amt", "anchor_id", "anchor", "ex_m", "mix_m", "tot_m", "anc_rate", "bg_daily", "lift", "last_hit"])

    # Precompute padded 3-day window column indices (n_anchors, n_complete_months, 3)
    acols = anchor_col_hist[:, m_idx_c]
    offsets = np.array([-1, 0, 1])[None, None, :]
    win_cols = acols[:, :, None] + offsets
    win_valid = (acols[:, :, None] >= 0) & (win_cols >= 0) & (win_cols < n_days_c)
    win_cols_safe = np.where(win_valid, win_cols, 0)
    is_bday_c = dates_c.dayofweek < 5

    nz = np.isfinite(D_c) & (D_c <= -MIN_INFLOW_EUR)
    ai, ti = np.nonzero(nz)
    tx = pd.DataFrame({"acc_i": ai, "col": ti, "date": dates_c[ti], "amt": np.round(D_c[nz], 2)})
    tx["mi"] = [m_to_mi[m] for m in tx["date"].dt.to_period("M")]
    tx["dom"] = tx["date"].dt.day
    tx = tx.sort_values(["acc_i", "amt"]).reset_index(drop=True)
    new_grp = (tx["acc_i"] != tx["acc_i"].shift(1)) | ((tx["amt"] - tx["amt"].shift(1)).abs() > amt_tol)
    tx["grp"] = new_grp.cumsum()

    cand = tx.groupby(["acc_i", "grp"]).agg(
        amt_med=("amt", "median"), exact_months=("mi", "nunique"),
        last_exact=("date", "max"), dom_med=("dom", "median"), dom_std=("dom", "std"),
    ).reset_index()

    recent_exact_cut = end_ts - pd.Timedelta(days=240)
    recent_any_cut = end_ts - pd.Timedelta(days=120)
    seeds = cand[(cand.exact_months >= min_seed) & (cand.last_exact >= recent_exact_cut)]
    grp_cols = {g: arr for g, arr in tx.groupby("grp")["col"].apply(np.asarray).items()}
    grp_mis = {g: arr for g, arr in tx.groupby("grp")["mi"].apply(np.asarray).items()}

    rows = []
    mi_to_pos = {mi: pos for pos, mi in enumerate(m_idx_c)}
    for r in seeds.itertuples():
        cand_ais = _candidate_anchor_indices(r.dom_med, r.dom_std)
        if not cand_ais:
            continue
        ex_cols = grp_cols[r.grp]
        ex_mis = grp_mis[r.grp]
        row_D = D_c[r.acc_i]
        # Evaluate mixed condition across all complete months x 3-day windows at once for cand_ais
        W_vals = row_D[win_cols_safe[cand_ais]]
        W_hit = win_valid[cand_ais] & np.isfinite(W_vals) & (W_vals <= r.amt_med + 0.05)
        mix_any_m = W_hit.any(axis=2)                                       # (len(cand_ais), n_complete_m)

        best = None
        for k_idx, idx_a in enumerate(cand_ais):
            ex_hits_pos = set()
            last_ex_col = -1
            for ec, emi in zip(ex_cols, ex_mis):
                ac = anchor_col_hist[idx_a, emi]
                if ac >= 0 and abs(ec - ac) <= 1 and emi in mi_to_pos:
                    ex_hits_pos.add(mi_to_pos[emi])
                    if ec > last_ex_col:
                        last_ex_col = int(ec)
            if len(ex_hits_pos) < min_seed:
                continue
            mix_mask = mix_any_m[k_idx].copy()
            if ex_hits_pos:
                mix_mask[list(ex_hits_pos)] = False
            mix_cnt = int(mix_mask.sum())
            tot = len(ex_hits_pos) + mix_cnt
            key = (tot, len(ex_hits_pos))
            if best is None or key > best[0]:
                last_mix_col = int(win_cols_safe[idx_a, mix_mask][W_hit[k_idx, mix_mask]].max()) if mix_cnt > 0 else -1
                best = (key, idx_a, len(ex_hits_pos), mix_cnt, max(last_ex_col, last_mix_col))

        if best is None:
            continue
        _, best_ai, ex_cnt, mix_cnt, last_hc = best
        tot = ex_cnt + mix_cnt
        if tot < min_total or last_hc < 0 or dates_c[last_hc] < recent_any_cut:
            continue

        win_mask = np.zeros(n_days_c, dtype=bool)
        valid_wc = win_cols_safe[best_ai][win_valid[best_ai]]
        win_mask[valid_wc] = True
        bg_mask = (~win_mask) & is_bday_c & np.isfinite(row_D)
        bg_daily = float((row_D[bg_mask] <= r.amt_med + 0.05).mean()) if bg_mask.any() else 1.0
        bg_win = 1.0 - (1.0 - bg_daily) ** 2.14
        obs_m_acc = max(int(month_observed[r.acc_i, complete_m].sum()), 1)
        anc_rate = tot / obs_m_acc
        lift = anc_rate / max(bg_win, 0.01)
        if bg_daily <= max_bg_daily and lift >= min_lift and anc_rate >= 0.45:
            rows.append({
                "acc_i": r.acc_i, "ACCOUNT_ID": bal.index[r.acc_i],
                "amt": round(float(r.amt_med), 2), "anchor_id": int(best_ai),
                "anchor": f"{anchor_keys[best_ai][0]}:{anchor_keys[best_ai][1]}",
                "ex_m": ex_cnt, "mix_m": mix_cnt, "tot_m": tot,
                "anc_rate": round(anc_rate, 3), "bg_daily": round(bg_daily, 3),
                "lift": round(lift, 1), "last_hit": dates_c[last_hc].date(),
            })
    return pd.DataFrame(rows)


def detect_outflow_anchors(end_date, min_share=0.60, min_months=6):
    """Causal layer-3 recurring outflow anchor (largest monthly outflow <= -5 EUR & < -10% typical)."""
    end_ts = pd.Timestamp(end_date)
    sel = dates <= end_ts
    D_c, B_c, dates_c = dB[:, sel], B[:, sel], dates[sel]
    typ_c = np.maximum(np.nanmedian(np.abs(B_c), axis=1, keepdims=True), 1.0)
    rel_c = D_c / typ_c
    p_c = dates_c.to_period("M")
    complete_m = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
    m_sel = u_months[complete_m]

    top_out = np.zeros(D_c.shape, dtype=bool)
    for m in m_sel:
        cols = np.flatnonzero(p_c == m)
        sub = np.where((D_c[:, cols] <= -MIN_INFLOW_EUR) & (rel_c[:, cols] < -0.10), -D_c[:, cols], -np.inf)
        best_c = np.argmax(sub, axis=1)
        ok = np.max(sub, axis=1) > 0
        ri = np.flatnonzero(ok)
        top_out[ri, cols[best_c[ri]]] = True

    obs_cnt = month_observed[:, complete_m].sum(1)
    denom = np.maximum(obs_cnt, 1)[:, None]
    n_m = len(m_sel)
    s_tol1 = np.zeros((B.shape[0], len(anchor_keys)))
    s_exact = np.zeros_like(s_tol1)
    out_excess = np.zeros(B.shape[0])
    n_days_c = len(dates_c)

    for ai in range(len(anchor_keys)):
        h1_cnt = np.zeros(B.shape[0])
        he_cnt = np.zeros(B.shape[0])
        for mi in np.flatnonzero(complete_m):
            j = anchor_col_hist[ai, mi]
            if j >= 0 and j < n_days_c:
                he_cnt += top_out[:, j]
                h1_cnt += top_out[:, max(0, j - 1):min(n_days_c, j + 2)].any(1)
        s_tol1[:, ai] = h1_cnt / denom[:, 0]
        s_exact[:, ai] = he_cnt / denom[:, 0]

    best_i = np.argmax(s_tol1 + 1e-3 * s_exact + tie_bonus[None, :], axis=1)
    best_s1 = s_tol1[np.arange(B.shape[0]), best_i]
    matched = (obs_cnt >= min_months) & (best_s1 >= min_share)

    # Compute excess outflow on matched anchor windows vs non-anchor weekdays
    is_bd = dates_c.dayofweek < 5
    for idx_acc in np.flatnonzero(matched):
        ai = best_i[idx_acc]
        win_c = np.zeros(n_days_c, dtype=bool)
        for mi in np.flatnonzero(complete_m):
            j = anchor_col_hist[ai, mi]
            if 0 <= j < n_days_c:
                win_c[max(0, j - 1):min(n_days_c, j + 2)] = True
        anc_vals = D_c[idx_acc, win_c]
        ord_vals = D_c[idx_acc, (~win_c) & is_bd]
        if np.isfinite(anc_vals).any() and np.isfinite(ord_vals).any():
            # Keep only negative excess (anchor net change more negative than ordinary weekdays)
            out_excess[idx_acc] = min(0.0, float(np.nanmedian(anc_vals) - np.nanmedian(ord_vals)))
    return np.where(matched, best_i, -1), out_excess


def project_recurring_debits(rec_df, end_idx):
    """Project Seed & Recover recurring debits onto [end_idx, end_idx + HORIZON) as (accounts, HORIZON) negative amounts."""
    P_rec = np.zeros((B.shape[0], HORIZON), dtype=float)
    if len(rec_df) == 0:
        return P_rec
    win_dates = pd.date_range(dates[end_idx], periods=HORIZON, freq="D")
    win_map = {d: h for h, d in enumerate(win_dates)}
    win_months = win_dates.to_period("M").unique()
    for r in rec_df.itertuples():
        ak = anchor_keys[r.anchor_id]
        for m in win_months:
            d = anchor_ts_by_month[m][ak]
            h = win_map.get(d)
            if h is not None:
                P_rec[r.acc_i, h] += r.amt
    return P_rec


# Compare D2 vs Seed & Recover across the 4 tuning cuts
t0 = time.perf_counter()
rec_by_cut, d2_by_cut, out_anc_by_cut = {}, {}, {}
t12_cut_rows = []
for o in TUNING:
    d2_df = detect_recurring_debits_d2(o)
    r_df = detect_recurring_debits(o)
    oa_id, oa_exc = detect_outflow_anchors(o)
    rec_by_cut[o] = r_df
    d2_by_cut[o] = d2_df
    out_anc_by_cut[o] = (oa_id, oa_exc)
    t12_cut_rows.append({
        "cut": str(o.date()),
        "d2_pairs": len(d2_df), "d2_accounts": int(d2_df["acc_i"].nunique()),
        "robust_active_pairs": len(r_df), "robust_accounts": int(r_df["acc_i"].nunique()),
        "median_total_months": float(r_df["tot_m"].median()) if len(r_df) else 0.0,
        "median_mixed_months": float(r_df["mix_m"].median()) if len(r_df) else 0.0,
        "outflow_anchor_accounts": int((oa_id >= 0).sum()),
    })
print(f"\nT12 detection across 4 tuning cuts took {time.perf_counter() - t0:.2f}s")
t12_cut_df = pd.DataFrame(t12_cut_rows)
print(t12_cut_df.to_string(index=False))

rec_last = rec_by_cut[TUNING[-1]]
if len(rec_last):
    print("\nTop recovered recurring debits at last tuning cut (2022-11-01):")
    print(rec_last.sort_values(["tot_m", "mix_m"], ascending=False).head(12).to_string(index=False))
save_result(t12_cut_df, "03_s6_recurring_debits_summary",
            "T12 comparison across 4 tuning cuts: D2 baseline vs Seed & Recover active debits and outflow anchors", index=False)
save_result(rec_last, "03_s6_recurring_debits_last_tuning",
            "Active recurring debits detected by Seed & Recover before 2022-11-01", index=False)

# %% [markdown]
# Adding tolerance for ±1 cent drift, `Seed & Recover` for mixed days, a background-rate lift filter, and recency
# filtering changes what gets flagged. Unfiltered D2 found more pairs overall only because it kept inactive 2020/2021
# amounts (including old values before annual updates) and frequent habits. Once we restrict to active debits with a
# genuine anchor spike (`lift >= 3`), `Seed & Recover` keeps roughly 90 to 100 accounts on the medium dataset whose
# debits still fire on fixed anchors in 85% to 100% of months despite being mixed with other spending most of the
# time.
#
# Next we test the two ways of using these projected debits on the four tuning windows: adding them directly to
# existing point forecasts (`naive` and the near-zero aligned profile), versus passing them as features to the
# volatile-segment LightGBM.

# %%
# Test A: Direct addition of projected recurring debits on tuning folds
direct_rows = []
A_nz_l, F_nz_ref_l, F_nz_add_l, m_nz_l = [], [], [], []
A_all_l, F_nv_ref_l, F_nv_add_l, m_rec_l = [], [], [], []
for o in TUNING:
    e = cut[o]
    T, A = B[:, :e], B[:, e:e + HORIZON]
    nl = np.repeat(T[:, -1:], HORIZON, 1)
    P_rec = project_recurring_debits(rec_by_cut[o], e)
    # Cumulative effect over horizon for level forecasts (a debit on day h persists until month-end/payday)
    P_rec_cum = np.cumsum(P_rec, axis=1)
    m_nz = segments_v2(T) == "near-zero / overdraft"
    aid = cached_anchor_ids(e)
    Pa, Ca = aligned_profile_parts(e, aid, tol=1)
    Ga = level_shift_guard(recent_range_guard(gated(Pa, Ca, 0.9, 1.0), T), T)
    Ga_add = Ga + P_rec
    nl_add = nl + P_rec_cum
    fold = str((o + pd.Timedelta(days=1)).date())
    for seg_name, mask, f_ref, f_cand, label_ref, label_cand in (
        ("all accounts", np.ones(B.shape[0], dtype=bool), nl, nl_add, "naive (last value)", "naive + cumulative P_rec"),
        ("near-zero / overdraft", m_nz, Ga, Ga_add, "aligned tol=1 q=0.9", "aligned tol=1 q=0.9 + P_rec"),
    ):
        direct_rows.append({"fold": fold, "scope": seg_name, "method": label_ref, **evaluate_t11(A[mask], f_ref[mask], nl[mask])})
        direct_rows.append({"fold": fold, "scope": seg_name, "method": label_cand, **evaluate_t11(A[mask], f_cand[mask], nl[mask])})
    A_nz_l.append(A); F_nz_ref_l.append(Ga); F_nz_add_l.append(Ga_add); m_nz_l.append(m_nz)
    A_all_l.append(A); F_nv_ref_l.append(nl); F_nv_add_l.append(nl_add); m_rec_l.append(np.any(P_rec != 0, axis=1))

direct_df = pd.DataFrame(direct_rows).groupby(["scope", "method"])[METRICS_T11].mean()
print("\n=== T12 Test A: Direct addition of projected recurring debits (4 tuning folds) ===")
print(direct_df.round(2).to_string())

boot_direct = pd.concat([
    paired_bootstrap_masked(A_nz_l, F_nz_add_l, F_nz_ref_l, m_nz_l).assign(test="near-zero: aligned + P_rec vs aligned"),
    paired_bootstrap_masked(A_all_l, F_nv_add_l, F_nv_ref_l, m_rec_l).assign(test="accounts with P_rec: naive + cum P_rec vs naive"),
])
print("\nDirect addition paired bootstrap (1000 resamples):")
print(boot_direct.round(3).to_string())
save_result(direct_df.reset_index(), "03_s6_recurring_debits_direct_test",
            "T12 Test A: direct addition of projected recurring debits on 4 tuning folds", index=False)
save_result(boot_direct.reset_index().rename(columns={"index": "metric"}), "03_s6_recurring_debits_direct_bootstrap",
            "T12 Test A paired bootstrap 95% CI", index=False)

# Test B: T12 features inside Volatile LightGBM (comparing against T11's GBM aligned tol=1)
rec_cache_t12, oa_cache_t12 = {}, {}


def cached_t12_at(end_idx):
    key = dates[end_idx - 1].to_period("M")
    if key not in rec_cache_t12:
        cut_d = key.to_timestamp(how="end")
        # Ensure strictly <= dates[end_idx - 1]
        cut_d = min(cut_d, dates[end_idx - 1])
        rec_cache_t12[key] = detect_recurring_debits(cut_d)
        oa_cache_t12[key] = detect_outflow_anchors(cut_d)
    return rec_cache_t12[key], oa_cache_t12[key]


def gbm_features_t12(e, ids_mask):
    X, ref, typical = gbm_features_t11(e, ids_mask, mode="aligned", tol=1)
    rec_df, (oa_id, oa_exc) = cached_t12_at(e)
    P_rec = project_recurring_debits(rec_df, e)
    # 3-day rolling window around horizon day h absorbs +/-1 day weekend/booking jitter
    P_rec_pad = np.pad(P_rec, ((0, 0), (1, 1)), mode="constant")
    P_rec_3d = P_rec_pad[:, :-2] + P_rec_pad[:, 1:-1] + P_rec_pad[:, 2:]

    # Projected outflow anchor excess for horizon days
    P_oa = np.zeros((B.shape[0], HORIZON), dtype=float)
    win_dates = pd.date_range(dates[e], periods=HORIZON, freq="D")
    win_months = win_dates.to_period("M").unique()
    for acc_i in np.flatnonzero(oa_id >= 0):
        ak = anchor_keys[oa_id[acc_i]]
        for m in win_months:
            ad = anchor_ts_by_month[m][ak]
            for h, wd in enumerate(win_dates):
                if abs((wd - ad).days) <= 1:
                    P_oa[acc_i, h] = oa_exc[acc_i]

    accts = X["acct"].to_numpy()
    hs = X["horizon"].to_numpy() - 1
    X["rec_debit_day"] = P_rec[accts, hs] / typical[accts]
    X["rec_debit_3d"] = P_rec_3d[accts, hs] / typical[accts]
    X["outflow_anchor_excess"] = P_oa[accts, hs] / typical[accts]
    return X, ref, typical


def gbm_forecast_t12(e, train_mask, predict_mask, step=15):
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        X, ref, typical = gbm_features_t12(j, train_mask)
        A = B[X["acct"].to_numpy(), j + X["horizon"].to_numpy() - 1]
        ok = np.isfinite(A) & np.isfinite(X["last"])
        y = (A - ref[X["acct"]]) / typical[X["acct"]]
        w = np.minimum(typical[X["acct"]] / (np.abs(A) + MAPE_OFFSET), WEIGHT_CAP)
        Xs.append(X[ok]); ys.append(y[ok]); ws.append(w[ok])
    X = pd.concat(Xs); y = np.concatenate(ys); w = np.concatenate(ws)
    feats = [c for c in X.columns if c != "acct"]
    model = lgb.LGBMRegressor(**GBM_PARAMS)
    model.fit(X[feats], y, sample_weight=w)
    Xp, ref, typical = gbm_features_t12(e, predict_mask)
    pred = model.predict(Xp[feats]) * typical[Xp["acct"]] + ref[Xp["acct"]]
    out = np.full((B.shape[0], HORIZON), np.nan)
    out[Xp["acct"].to_numpy(), Xp["horizon"].to_numpy() - 1] = pred
    return out


if RUN_GBM_T11:
    t0 = time.perf_counter()
    raw_all_12, raw_no_12, z_all_12, z_no_12 = [], [], [], []
    A_l12, Fraw_l12, Fz_l12, m_l12 = [], [], [], []
    for o in TUNING:
        e = cut[o]; T, A = B[:, :e], B[:, e:e + HORIZON]
        nl = np.repeat(T[:, -1:], HORIZON, 1)
        m = segments_v2(T) == "volatile positive"
        F_in = gbm_forecast_t12(e - HORIZON, m, m)
        A_in = B[:, e - HORIZON:e]
        nl_in = np.repeat(B[:, e - HORIZON - 1:e - HORIZON], HORIZON, 1)
        scored = {c: evaluate_t11(A_in[m], zero_small(F_in, B[:, :e - HORIZON], c)[m], nl_in[m]) for c in ZERO_GRID}
        allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
        c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
        F = gbm_forecast_t12(e, m, m)
        Fz = zero_small(F, T, c_best)
        fold = str((o + pd.Timedelta(days=1)).date())
        raw_all_12.append({"fold": fold, **evaluate_t11(A[m], F[m], nl[m])})
        raw_no_12.append({"fold": fold, **metrics_without_top_t11(A[m], F[m], nl[m])})
        z_all_12.append({"fold": fold, **evaluate_t11(A[m], Fz[m], nl[m])})
        z_no_12.append({"fold": fold, **metrics_without_top_t11(A[m], Fz[m], nl[m])})
        A_l12.append(A); Fraw_l12.append(F); Fz_l12.append(Fz); m_l12.append(m)
    print(f"\nGBM aligned + T12 features finished in {time.perf_counter() - t0:.1f}s")

    ref_11 = gbm_runs["GBM aligned profile tol=1"]
    t12_gbm_rows = []
    for label, r_raw, r_no, r_z, r_zno, ref_r_i, ref_z_i in (
        ("GBM aligned tol=1 (T11 ref)", ref_11[0], ref_11[1], ref_11[2], ref_11[3], 0, 2),
        ("GBM aligned tol=1 + T12 debits", pd.DataFrame(raw_all_12), pd.DataFrame(raw_no_12), pd.DataFrame(z_all_12), pd.DataFrame(z_no_12), 0, 2),
    ):
        for stage, df_a, df_n, ri in (("raw", r_raw, r_no, ref_r_i), ("zeroed", r_z, r_zno, ref_z_i)):
            wins = int((df_a["MAPE (official)"] < ref_11[ri]["MAPE (official)"]).sum())
            for ver, df_v in (("all accounts", df_a), ("without largest contributor", df_n)):
                t12_gbm_rows.append({"stage": stage, "version": ver, "method": label, "folds_won_of_4": wins,
                                     **df_v.drop(columns="fold").mean().to_dict()})
    t12_gbm_summary = pd.DataFrame(t12_gbm_rows).set_index(["stage", "version", "method"])
    print("\n=== T12 Test B: Volatile LightGBM + T12 recurring debit features (4 tuning folds) ===")
    print(t12_gbm_summary.round(2).to_string())

    t12_boot_rows = []
    for stage, fc_list, ref_idx in (("raw", Fraw_l12, 5), ("zeroed", Fz_l12, 6)):
        for drop_top in (False, True):
            b_df = paired_bootstrap_masked(ref_11[4], fc_list, ref_11[ref_idx], ref_11[7], drop_top=drop_top)
            b_df["stage"] = stage
            b_df["version"] = "without top contributor" if drop_top else "all accounts"
            t12_boot_rows.append(b_df.reset_index().rename(columns={"index": "metric"}))
    t12_gbm_boot = pd.concat(t12_boot_rows, ignore_index=True)
    print("\nT12 GBM paired bootstrap (aligned + T12 minus aligned T11, 1000 resamples):")
    print(t12_gbm_boot.round(3).to_string(index=False))

    save_result(t12_gbm_summary.reset_index(), "03_s6_recurring_debits_gbm",
                "T12 Test B: Volatile LightGBM with vs without T12 recurring-debit features across 4 tuning folds", index=False)
    save_result(t12_gbm_boot, "03_s6_recurring_debits_gbm_bootstrap",
                "T12 Test B paired bootstrap 95% CI (GBM aligned + T12 minus T11)", index=False)

# %% [markdown]
# ### 6.6 Large discretionary outflows and balance-level typology scan (T7 & T8)
#
# With causal paydays (T10) and recurring monthly debits (T12) now available, we close the anomaly analysis opened in
# section 5 by measuring how often accounts make large discretionary purchases outside known bill and salary dates (T7),
# and by scanning all scannable suspicious-activity signatures up to `2022-12-01` (T8, still strictly before the
# reserved fold window starting `2022-12-02`).

# %%
def build_anchor_window_mask(end_idx, anchor_sets_per_acc):
    """Boolean (N_ACC x end_idx) mask True within [-1, +1] of every assigned anchor date strictly < end_idx."""
    mask = np.zeros((N_ACC, end_idx), dtype=bool)
    anc_masks = {}
    for i, anc_set in enumerate(anchor_sets_per_acc):
        for ai in anc_set:
            if ai < 0:
                continue
            if ai not in anc_masks:
                m1 = np.zeros(end_idx, dtype=bool)
                for col in anchor_col_hist[ai]:
                    if 0 <= col < end_idx:
                        m1[max(0, col - 1):min(end_idx, col + 2)] = True
                anc_masks[ai] = m1
            mask[i] |= anc_masks[ai]
    return mask


# T7: Large discretionary outflows (> p99 and max(€100, 0.25*typical)) excluding ±1d T10 paydays & T12 debits at 2022-11-01
e_nov_s6 = cut[TUNING[-1]]
aids_nov_s6 = cached_anchor_ids(e_nov_s6)
rec_df_nov_s6 = rec_by_cut[TUNING[-1]]
l3_out_nov_s6, _ = out_anc_by_cut[TUNING[-1]]
seg_nov_s6 = segments(B[:, :e_nov_s6])

pd_sets_nov_s6 = [{int(aid)} if aid >= 0 else set() for aid in aids_nov_s6]
rec_sets_nov_s6 = [set() for _ in range(N_ACC)]
for r in rec_df_nov_s6.itertuples():
    rec_sets_nov_s6[int(r.acc_i)].add(int(r.anchor_id))
for i, ai in enumerate(l3_out_nov_s6):
    if ai >= 0:
        rec_sets_nov_s6[i].add(int(ai))
excl_t10_t12 = build_anchor_window_mask(e_nov_s6, pd_sets_nov_s6) | build_anchor_window_mask(e_nov_s6, rec_sets_nov_s6)

T_nov_s6, dT_nov_s6 = B[:, :e_nov_s6], dB[:, :e_nov_s6]
typ_nov_s6 = np.maximum(np.nanmedian(np.abs(T_nov_s6), axis=1), 1.0)
mat_floor_s6 = np.maximum(100.0, 0.25 * typ_nov_s6)

t7_rows = []
for i in range(N_ACC):
    obs_days = int(np.isfinite(T_nov_s6[i]).sum())
    yrs = max(obs_days / 365.0, 0.25)
    out_i = np.where(np.isfinite(dT_nov_s6[i]) & (dT_nov_s6[i] < 0), -dT_nov_s6[i], np.nan)
    valid_out = out_i[np.isfinite(out_i)]
    if len(valid_out) >= 10:
        p99, p95 = float(np.percentile(valid_out, 99)), float(np.percentile(valid_out, 95))
    else:
        p99 = p95 = np.nan
    fl = mat_floor_s6[i]
    if np.isfinite(p99):
        raw99 = np.isfinite(out_i) & (out_i > p99) & (out_i >= fl)
        disc99 = raw99 & (~excl_t10_t12[i])
        disc95 = np.isfinite(out_i) & (out_i > p95) & (out_i >= fl) & (~excl_t10_t12[i])
        n_raw99, n_disc99, n_disc95 = int(raw99.sum()), int(disc99.sum()), int(disc95.sum())
        filt_cnt = n_raw99 - n_disc99
        filt_share = float(filt_cnt / n_raw99) if n_raw99 > 0 else np.nan
        med_sz = float(np.median(out_i[disc99])) if n_disc99 > 0 else np.nan
        max_sz = float(np.max(out_i[disc99])) if n_disc99 > 0 else np.nan
    else:
        n_raw99 = n_disc99 = n_disc95 = filt_cnt = 0
        filt_share = med_sz = max_sz = np.nan
    t7_rows.append({
        "ACCOUNT_ID": int(bal.index[i]), "segment": seg_nov_s6[i],
        "has_payday": bool(aids_nov_s6[i] >= 0), "has_recurring_debit": bool(len(rec_sets_nov_s6[i]) > 0),
        "obs_years": round(yrs, 3), "p99_outflow_thr_eur": round(p99, 2) if np.isfinite(p99) else np.nan,
        "material_floor_eur": round(float(fl), 2), "n_p99_raw": n_raw99, "n_p99_disc": n_disc99,
        "n_filtered_t10_t12": filt_cnt, "share_filtered_t10_t12": round(filt_share, 3) if np.isfinite(filt_share) else np.nan,
        "rate_p99_raw_yr": round(n_raw99 / yrs, 3), "rate_p99_disc_yr": round(n_disc99 / yrs, 3),
        "rate_p95_disc_yr": round(n_disc95 / yrs, 3),
        "median_disc_p99_eur": round(med_sz, 2) if np.isfinite(med_sz) else np.nan,
        "max_disc_p99_eur": round(max_sz, 2) if np.isfinite(max_sz) else np.nan,
    })

t7_df = pd.DataFrame(t7_rows).set_index("ACCOUNT_ID")
q_levels_t7 = [0.25, 0.50, 0.75, 0.90, 0.95]
q_rows_t7 = []
for col in ("rate_p99_raw_yr", "rate_p99_disc_yr", "rate_p95_disc_yr", "median_disc_p99_eur"):
    sc = t7_df[col].dropna()
    row = {"metric": col, "scope": "all accounts", "n": int(len(sc)), **{f"p{int(q * 100)}": round(float(sc.quantile(q)), 3) for q in q_levels_t7}, "max": round(float(sc.max()), 3)}
    q_rows_t7.append(row)
for seg_name, grp_df in t7_df.groupby("segment"):
    sc = grp_df["rate_p99_disc_yr"].dropna()
    row = {"metric": "rate_p99_disc_yr", "scope": f"segment: {seg_name}", "n": int(len(sc)), **{f"p{int(q * 100)}": round(float(sc.quantile(q)), 3) for q in q_levels_t7}, "max": round(float(sc.max()), 3)}
    q_rows_t7.append(row)
t7_summary = pd.DataFrame(q_rows_t7)
print("T7 Large discretionary outflows up to 2022-11-01:")
display(t7_summary)
save_result(t7_df, "03_s6_t7_large_outflows", "T7 per-account discretionary outflow rates excluding T10/T12 windows (2022-11-01)")
save_result(t7_summary, "03_s6_t7_large_outflows_summary", "T7 quantile summary by book and Sprint 1 segment (2022-11-01)", index=False)


# T8 Part B: Scan balance-observable typologies strictly <= 2022-11-01 and <= 2022-12-01
def local_daily_scale(T):
    dT_l = np.diff(T, axis=1, prepend=np.nan)
    abs_d = np.where(dT_l == 0, np.nan, np.abs(dT_l))
    loc = pd.DataFrame(abs_d).T.rolling(31, center=True, min_periods=5).median().T.to_numpy()
    acc_med = np.nanmedian(abs_d, axis=1, keepdims=True)
    typ_l = np.maximum(np.nanmedian(np.abs(T), axis=1, keepdims=True), 1.0)
    return np.maximum(np.maximum(np.where(np.isfinite(loc), loc, acc_med), 0.05 * typ_l), 25.0)


def scan_passthrough_only(T, dT_m, typ_v, scale_mat, pd_mask, min_pt_eur=2500.0, max_pt_days=2, rev_tol=0.35):
    n_acc, end_idx = T.shape
    pt_episodes = np.zeros(n_acc, dtype=int)
    pt_vol = np.zeros(n_acc, dtype=float)
    pt_records = []
    for ii in range(n_acc):
        thr_vec = np.maximum(min_pt_eur, np.maximum(5.0 * scale_mat[ii], 0.50 * typ_v[ii]))
        t = 1
        while t < end_idx - 1:
            inf, b_prev = dT_m[ii, t], T[ii, t - 1]
            if np.isfinite(inf) and np.isfinite(b_prev) and (not pd_mask[ii, t]) and (inf >= thr_vec[t]):
                matched_s = None
                for s in range(1, max_pt_days + 1):
                    if t + s >= end_idx:
                        break
                    b_fut = T[ii, t + s]
                    if not np.isfinite(b_fut):
                        continue
                    dropped_enough = (T[ii, t] - b_fut) >= 0.65 * inf
                    reverted = abs(b_fut - b_prev) <= rev_tol * inf
                    drained_after = (b_fut <= max(0.10 * max(b_prev, 0.0), 0.0)) and (b_prev > 0 or b_fut <= 0)
                    if dropped_enough and (reverted or drained_after):
                        matched_s = s
                        break
                if matched_s is not None:
                    pt_episodes[ii] += 1
                    pt_vol[ii] += float(inf)
                    pt_records.append({
                        "ACCOUNT_ID": int(bal.index[ii]), "typology": "pass_through",
                        "event_date": str(dates[t].date()), "pre_level_eur": round(float(b_prev), 2),
                        "peak_level_eur": round(float(T[ii, t]), 2), "post_level_eur": round(float(T[ii, t + matched_s]), 2),
                        "inflow_eur": round(float(inf), 2), "net_change_over_win_eur": round(float(T[ii, t + matched_s] - b_prev), 2),
                        "days_elapsed": int(matched_s),
                    })
                    t += matched_s + 1
                    continue
            t += 1
    return pt_episodes, pt_vol, pt_records


def scan_typologies_at(end_idx, min_pt_eur=2500.0, max_pt_days=2, rev_tol=0.35):
    end_date = dates[end_idx - 1]
    T, dT_m = B[:, :end_idx], dB[:, :end_idx]
    typ_v = np.maximum(np.nanmedian(np.abs(T), axis=1), 1.0)
    scale_mat = local_daily_scale(T)
    aids = cached_anchor_ids(end_idx)
    pd_mask = build_anchor_window_mask(end_idx, [{int(aid)} if aid >= 0 else set() for aid in aids])
    extra_m = np.asarray(dates[:end_idx].month.isin([7, 12]), dtype=bool)
    is_wknd = (dates[:end_idx].dayofweek >= 5)

    drained_flag = np.zeros(N_ACC, dtype=bool)
    drained_prov = np.zeros(N_ACC, dtype=bool)
    drained_records = []
    for ii in range(N_ACC):
        nz_mv = np.abs(dT_m[ii][np.isfinite(dT_m[ii]) & (dT_m[ii] != 0)])
        nm = float(np.median(nz_mv)) if len(nz_mv) else 10.0
        best_ev = None
        for t in range(30, end_idx - 3):
            bw = T[ii, t - 30:t]
            if np.isfinite(bw).sum() < 15:
                continue
            pm = float(np.nanmedian(bw))
            if pm < max(500.0, 3.0 * nm):
                continue
            pa = float(np.mean(np.abs(dT_m[ii, max(0, t - 90):t]) > 0))
            if pa < 0.05:
                continue
            for w in (1, 2, 3):
                te = t + w - 1
                if te >= end_idx - 3 or not np.isfinite(T[ii, te]):
                    continue
                ba = float(T[ii, te])
                if ba <= 0.10 * pm or ba < 0:
                    pb, pd_a = T[ii, te + 1:end_idx], dT_m[ii, te + 1:end_idx]
                    if np.isfinite(pb).sum() >= 3 and float(np.nanmax(pb)) <= max(0.15 * pm, 100.0):
                        paft = float(np.mean(np.isfinite(pd_a) & (np.abs(pd_a) > 0)))
                        if paft < 0.50 * pa:
                            best_ev = {
                                "ACCOUNT_ID": int(bal.index[ii]), "typology": "drained_and_stopped",
                                "event_date": str(dates[te].date()), "pre_level_eur": round(pm, 2),
                                "post_level_eur": round(ba, 2), "drop_eur": round(ba - pm, 2),
                                "pre_activity": round(pa, 3), "post_activity": round(paft, 3),
                                "provisional_last30d": bool((end_idx - 1 - te) <= 30), "days_elapsed": int(w),
                            }
                            break
        if best_ev is not None:
            drained_flag[ii] = True
            drained_prov[ii] = best_ev["provisional_last30d"]
            drained_records.append(best_ev)

    pt_episodes, pt_vol, pt_records = scan_passthrough_only(T, dT_m, typ_v, scale_mat, pd_mask, min_pt_eur, max_pt_days, rev_tol)

    react_flag = np.zeros(N_ACC, dtype=bool)
    for ii in range(N_ACC):
        zero_run = np.isfinite(dT_m[ii]) & (dT_m[ii] == 0)
        ed = np.flatnonzero(np.diff(np.r_[0, zero_run.astype(int), 0]))
        for st_r, en_r in zip(ed[::2], ed[1::2]):
            if (en_r - st_r) >= 90 and en_r < end_idx - 1:
                fut_d = dT_m[ii, en_r:min(end_idx, en_r + 30)]
                if int(np.sum(np.isfinite(fut_d) & (np.abs(fut_d) > 0))) >= 3 or (np.isfinite(fut_d).any() and float(np.nanmax(np.abs(fut_d))) >= max(500.0, 3.0 * typ_v[ii])):
                    react_flag[ii] = True
                    break

    unexpl_cnt = np.zeros(N_ACC, dtype=int)
    for ii in range(N_ACC):
        iv = dT_m[ii][np.isfinite(dT_m[ii]) & (dT_m[ii] > 0)]
        p99_i = float(np.percentile(iv, 99)) if len(iv) >= 10 else np.inf
        thr_u = np.maximum(np.maximum(1000.0, p99_i), 5.0 * scale_mat[ii])
        unexpl_cnt[ii] = int((np.isfinite(dT_m[ii]) & (~pd_mask[ii]) & (~extra_m) & (dT_m[ii] >= thr_u)).sum())

    wknd_days = np.sum(np.isfinite(dT_m[:, is_wknd]) & (dT_m[:, is_wknd] != 0), axis=1)
    bust_flag = np.zeros(N_ACC, dtype=bool)
    round_share = np.zeros(N_ACC, dtype=float)
    near_10k_cnt = np.zeros(N_ACC, dtype=int)
    for ii in range(N_ACC):
        deep = np.isfinite(T[ii]) & (T[ii] < min(-500.0, -0.5 * typ_v[ii]))
        ed = np.flatnonzero(np.diff(np.r_[0, deep.astype(int), 0]))
        if (int((ed[1::2] - ed[::2]).max()) if len(ed) else 0) >= 15 and np.isfinite(T[ii, -1]) and T[ii, -1] <= 0:
            bust_flag[ii] = True
        nz_vals = dT_m[ii][np.isfinite(dT_m[ii]) & (np.abs(dT_m[ii]) >= 10.0)]
        if len(nz_vals) >= 10:
            round_share[ii] = float(np.mean((np.rint(np.abs(nz_vals) * 100).astype(np.int64) % 10000) == 0))
        near_10k_cnt[ii] = int(np.sum(np.isfinite(dT_m[ii]) & (dT_m[ii] >= 9000.0) & (dT_m[ii] <= 9999.99)))
    struct_proxy = (round_share >= 0.20) | (near_10k_cnt >= 2)

    per_acc = pd.DataFrame({
        "ACCOUNT_ID": bal.index.astype(int), "drained_stopped": drained_flag, "drained_provisional": drained_prov,
        "passthrough_episodes": pt_episodes, "passthrough_repeated_2plus": pt_episodes >= 2, "passthrough_total_eur": np.round(pt_vol, 2),
        "reactivated_dormant": react_flag, "unexplained_inflows_cnt": unexpl_cnt, "unexplained_inflows_flag": unexpl_cnt >= 2,
        "weekend_moving_days": wknd_days, "weekend_mover": wknd_days > 0, "bust_out_overdraft": bust_flag,
        "round_amt_share_100": np.round(round_share, 3), "inflows_9k_10k_cnt": near_10k_cnt, "structuring_round_proxy": struct_proxy,
    }).set_index("ACCOUNT_ID")

    summary = {
        "cut_date": str(end_date.date()), "drained_and_stopped": int(drained_flag.sum()), "drained_provisional_last30d": int(drained_prov.sum()),
        "pass_through_1plus": int((pt_episodes >= 1).sum()), "pass_through_repeated_2plus": int((pt_episodes >= 2).sum()),
        "reactivated_dormant": int(react_flag.sum()), "off_payday_unexplained_inflows_2plus": int((unexpl_cnt >= 2).sum()),
        "weekend_movers": int((wknd_days > 0).sum()), "bust_out_overdraft": int(bust_flag.sum()), "structuring_round_proxy": int(struct_proxy.sum()),
    }
    return per_acc, summary, pd.DataFrame(drained_records + pt_records), (T, dT_m, typ_v, scale_mat, pd_mask)


_, sum_nov_t8, _, _ = scan_typologies_at(e_nov_s6)
per_dec_t8, sum_dec_t8, cases_dec_t8, (T_dec_t8, dT_dec_t8, typ_dec_t8, scale_dec_t8, pd_mask_dec_t8) = scan_typologies_at(cut[RESERVED])
t8_summary = pd.DataFrame([sum_nov_t8, sum_dec_t8])
print("\nT8 Balance-observable typology counts (2022-11-01 vs 2022-12-01):")
display(t8_summary)

idx_328_s6 = int(bal.index.get_loc(328)) if 328 in bal.index else None
pt_sens_rows = []
for meur in (500.0, 1000.0, 2500.0, 5000.0):
    for mdays in (2, 3, 5):
        ep_s, _, _ = scan_passthrough_only(T_dec_t8, dT_dec_t8, typ_dec_t8, scale_dec_t8, pd_mask_dec_t8, min_pt_eur=meur, max_pt_days=mdays)
        pt_sens_rows.append({"min_inflow_eur": meur, "max_rev_days": mdays, "accounts_1plus": int((ep_s >= 1).sum()),
                             "accounts_2plus": int((ep_s >= 2).sum()), "acct_328_episodes": int(ep_s[idx_328_s6]) if idx_328_s6 is not None else np.nan})
pt_sens_df = pd.DataFrame(pt_sens_rows)

top_cases_t8 = pd.DataFrame()
if len(cases_dec_t8):
    top_cases_t8 = pd.concat([
        cases_dec_t8[cases_dec_t8.typology == "drained_and_stopped"].sort_values("pre_level_eur", ascending=False).head(15),
        cases_dec_t8[cases_dec_t8.typology == "pass_through"].sort_values("inflow_eur", ascending=False).head(15),
    ], ignore_index=True)

save_result(t8_summary, "03_s6_t8_typology_counts", "T8 balance-observable typology counts at 2022-11-01 and 2022-12-01", index=False)
save_result(pt_sens_df, "03_s6_t8_passthrough_sensitivity", "T8 pass-through threshold sensitivity across min inflow and max reversion days", index=False)
save_result(top_cases_t8, "03_s6_t8_flagged_accounts", "T8 manual-inspection table of top drained-and-stopped and pass-through cases (2022-12-01)", index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
seg_order_t7 = [s for s in ("dormant", "near-zero / overdraft", "stable positive", "volatile positive") if s in t7_df["segment"].unique()]
x_t7 = np.arange(len(seg_order_t7))
w_t7 = 0.35
p90_raw_t7 = [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_raw_yr"].quantile(0.90)) for s in seg_order_t7]
p90_disc_t7 = [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_disc_yr"].quantile(0.90)) for s in seg_order_t7]
axes[0].bar(x_t7 - w_t7 / 2, p90_raw_t7, width=w_t7, color="#aec7e8", label="Raw >p99 (p90 rate/yr)")
axes[0].bar(x_t7 + w_t7 / 2, p90_disc_t7, width=w_t7, color="#1f77b4", label="Excl. T10/T12 (p90 rate/yr)")
axes[0].scatter(x_t7 - w_t7 / 2, [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_raw_yr"].median()) for s in seg_order_t7], color="#333333", s=25, zorder=3, label="Median rate/yr")
axes[0].scatter(x_t7 + w_t7 / 2, [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_disc_yr"].median()) for s in seg_order_t7], color="#d62728", s=25, zorder=3, label="Median excl. T10/T12")
axes[0].set_xticks(x_t7)
axes[0].set_xticklabels(seg_order_t7, rotation=12, ha="right")
axes[0].set_ylim(0, max(p90_raw_t7 + p90_disc_t7) * 1.32)
axes[0].set(title="T7 Large (>p99) outflow propensity by segment (2022-11-01)", ylabel="events per year")
axes[0].legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
axes[0].grid(axis="y", alpha=0.25)

typ_cols_t8 = [
    ("drained_and_stopped", "Drained & stopped"),
    ("pass_through_1plus", "Pass-through (>=1, >=€2.5k, <=2d)"),
    ("pass_through_repeated_2plus", "Pass-through (>=2, >=€2.5k, <=2d)"),
    ("reactivated_dormant", "Reactivated dormant (>=90d flat)"),
    ("off_payday_unexplained_inflows_2plus", "Off-payday unexplained inflows (>=2)"),
    ("bust_out_overdraft", "Sustained deep overdraft (>=15d)"),
    ("structuring_round_proxy", "Structuring / round €100 proxy"),
    ("weekend_movers", "Weekend movers"),
]
vals_t8 = [sum_dec_t8[k] for k, _ in typ_cols_t8][::-1]
axes[1].barh([lbl for _, lbl in typ_cols_t8][::-1], vals_t8, color="#4c72b0")
for yi, v in enumerate(vals_t8):
    axes[1].text(v + max(max(vals_t8) * 0.015, 0.2), yi, str(v), va="center", fontsize=9)
axes[1].set_xlim(0, max(max(vals_t8) * 1.15, 5))
axes[1].set(title=f"T8 Balance-observable typology counts (cut {RESERVED.date()})", xlabel="accounts")
axes[1].grid(axis="x", alpha=0.25)
plt.tight_layout()
save_figure(fig, "03_s6_t7_t8_typologies")
plt.show()

record_decision("6.6", "T7 & T8", "Can irregular discretionary purchases and suspicious typologies be scanned causally from balances?",
                "raw extreme moves vs causal T10/T12 exclusion (T7) and 14-typology observability audit + scan (T8)",
                "exclusion rates and manual verification of top cases up to 2022-12-01",
                f"T7 excludes T10/T12 anchors in {int((t7_df['n_filtered_t10_t12'] > 0).sum())}/{N_ACC} accounts (median {t7_df['rate_p99_disc_yr'].median():.3f}/yr); "
                f"T8 finds {sum_dec_t8['drained_and_stopped']} drained-stopped and {sum_dec_t8['pass_through_1plus']} pass-through (>=€2.5k, <=2d)",
                "descriptive reporting only; 6 of 14 typologies require transaction-level metadata")

# %% [markdown]
# ### What we take from section 6
#
# The calendar and payday work replaces ad-hoc date handling with one causal pipeline: a shared calendar table through
# January 2023 (T9), a vectorised payday detector checked against chance matches (T10), a payday-aligned calendar
# profile with a one-day window (T11), and a recurring-debit detector that copes with rounding drift and with debits
# mixed with other spending on the same day (T12).
#
# Three lessons carry forward. The payday-aligned profile is the first new forecast of this sprint that passes the
# decision rule inside the pipeline (official MAPE −0.24 points, 95% interval −0.41 to −0.02, three of the four tuning
# folds), and it
# is now part of the current best pipeline. Adding the projected recurring debits directly to existing forecasts counts outflows
# twice, because the historical medians already contain them, and makes the error worse. And in the LightGBM of the
# volatile accounts neither the aligned profile nor the recurring debits pass the decision rule on their own: the
# aligned profile costs half a point of official MAPE but cuts the error in euros by about €430, and the recurring
# debits win three folds on the official MAPE while the typical account and the large balances get slightly worse.
# Both remain candidate features for the LightGBM of section 7 (T15), next to the days to the next payday and the
# extra months, tested one at a time with a control for multiple testing.

# %% [markdown]
# ## 7. Better models
#
# *Do the models improve with new features, a tuned segment threshold and calendar regressors?* (T13, T15, T16, T21,
# T24.)

# %% [markdown]
# ### 7.1 From which level of variation does the LightGBM beat the ARIMA? (T16)
#
# The segment rule sends a positive account to the ARIMA when the coefficient of variation of its last year (standard
# deviation over the absolute mean) is below 0.5, and to the LightGBM otherwise. The threshold was set by hand in
# Sprint 1, and it is the most fragile part of the rule: moving it to 0.4 or 0.6 moves 25 to 30 accounts. We first ask
# whether the data themselves suggest a threshold, and then let the forecasts answer: for every positive account we
# forecast with both models and look at where, along the coefficient of variation, one starts to beat the other.

# %%
def coefficient_of_variation(T):
    R = T[:, -365:]
    return np.nanstd(R, 1) / np.abs(np.nanmean(R, 1))


positive = {o: np.isin(seg_s1[o], ["stable positive", "volatile positive"]) for o in TUNING}
cv_fold = {o: coefficient_of_variation(B[:, :cut[o]]) for o in TUNING}
cv_all = np.concatenate([cv_fold[o][positive[o]] for o in TUNING])
x_log = np.log10(np.clip(cv_all, 1e-3, None))
grid_log = np.linspace(x_log.min(), x_log.max(), 400)
bw = 1.06 * x_log.std() * len(x_log) ** (-1 / 5)
density = np.exp(-0.5 * ((grid_log[:, None] - x_log[None, :]) / bw) ** 2).sum(1) / (len(x_log) * bw * np.sqrt(2 * np.pi))
minima = [10 ** grid_log[i] for i in range(1, len(grid_log) - 1) if density[i] < density[i - 1] and density[i] < density[i + 1]]
CV_GRID = [0.3, 0.4, 0.5, 0.6, 0.75]
print(f"Positive accounts per fold: {len(cv_all) / len(TUNING):.0f}; local minima of the density at CV = "
      f"{[round(m, 2) for m in minima]}")
display(pd.DataFrame({"threshold": CV_GRID,
                      "stable accounts per fold": [(cv_all < t).sum() / len(TUNING) for t in CV_GRID],
                      "share stable": [(cv_all < t).mean() for t in CV_GRID]}).round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
axes[0].hist(np.clip(cv_all, None, 2.0), bins=np.arange(0, 2.05, 0.05), color="tab:blue", alpha=0.8)
axes[1].hist(x_log, bins=50, density=True, color="tab:blue", alpha=0.5)
axes[1].plot(grid_log, density, color="black", lw=1.2, label="density (kernel estimate)")
for t in CV_GRID:
    style = dict(color="red", lw=1.4) if t == 0.5 else dict(color="grey", lw=0.9, ls="--")
    axes[0].axvline(t, **style)
    axes[1].axvline(np.log10(t), **style)
ticks = [0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5]
axes[1].set_xticks(np.log10(ticks))
axes[1].set_xticklabels([str(t) for t in ticks])
axes[0].set(xlabel="coefficient of variation (values above 2 shown at 2)", ylabel="accounts (four tuning folds)",
            title="Positive accounts (red: threshold 0.5; grey: 0.3, 0.4, 0.6, 0.75)")
axes[1].set(xlabel="coefficient of variation (log scale)", ylabel="density", title="Is there a natural gap?")
axes[1].legend()
plt.tight_layout()
save_figure(fig, "03_s7_cv_distribution")
plt.show()

# %% [markdown]
# The data do not suggest a threshold. On a log scale the coefficient of variation has a single peak, around 0.7, with
# a shoulder around 0.3, and its density has no valley between 0.3 and 0.75; the only local minimum lies around 11,
# among a handful of accounts whose yearly mean is close to zero, which sit in the volatile group whatever the
# threshold. The threshold of 0.5 falls on the rising side of the peak, where about 14 accounts lie in every band of
# 0.05, which is why moving it moves so many accounts.
#
# So we let the forecasts decide. In each tuning fold we forecast every positive account with the ARIMA without season
# and with the global LightGBM, trained here on all positive accounts so that it has seen accounts of every level of
# variation (the pipeline trains it on the volatile accounts only, which would put the stable accounts outside what it
# has learned). We then sort the accounts by their coefficient of variation and compare the two errors band by band:
# the official MAPE of the band (pooled over its accounts and folds, with a bootstrap interval that resamples
# accounts), the median per-account difference, the mean absolute error in euros, and the share of accounts where
# the LightGBM does better. The point where the difference changes sign is where the LightGBM starts to beat the
# ARIMA, and it should fall in the same place in every fold if it is to be trusted.

# %%
arima_pos, gbm_pos = {}, {}
for o in TUNING:
    arima_pos[o] = arima_forecast(cut[o], positive[o])
    gbm_pos[o] = volatile_forecast(cut[o], positive[o])
    print(f"{fold_name(o)}: ARIMA and LightGBM on all positive accounts done ({time.time() - t_start:.0f}s)")

pair_rows = []
for o in TUNING:
    A = actual[o]
    sa, sg = account_sums(A, arima_pos[o]), account_sums(A, gbm_pos[o])
    for i in np.where(positive[o])[0]:
        pair_rows.append({"fold": fold_name(o), "account": bal.index[i], "cv": cv_fold[o][i], "n": sa["n"][i],
                          "ape ARIMA": sa["ape"][i], "ape LightGBM": sg["ape"][i],
                          "eur ARIMA": sa["eur"][i], "eur LightGBM": sg["eur"][i]})
pairs = pd.DataFrame(pair_rows)
pairs["MAPE ARIMA"] = 100 * pairs["ape ARIMA"] / pairs.n
pairs["MAPE LightGBM"] = 100 * pairs["ape LightGBM"] / pairs.n
pairs["difference"] = pairs["MAPE LightGBM"] - pairs["MAPE ARIMA"]

CV_BANDS = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, np.inf]
pairs["band"] = pd.cut(pairs.cv, CV_BANDS, right=False)
rng_cv = np.random.default_rng(RANDOM_STATE)


def band_stats(d):
    official = 100 * (d["ape LightGBM"].sum() - d["ape ARIMA"].sum()) / d.n.sum()
    accounts = d.account.unique()
    boots = []
    for _ in range(N_BOOT):
        pick = rng_cv.choice(accounts, len(accounts))
        dd = d.set_index("account").loc[pick]
        boots.append(100 * (dd["ape LightGBM"].sum() - dd["ape ARIMA"].sum()) / dd.n.sum())
    per_fold = d.groupby("fold").apply(lambda g: 100 * (g["ape LightGBM"].sum() - g["ape ARIMA"].sum()) / g.n.sum())
    return pd.Series({"account-folds": len(d),
                      "official MAPE, ARIMA": 100 * d["ape ARIMA"].sum() / d.n.sum(),
                      "official MAPE, LightGBM": 100 * d["ape LightGBM"].sum() / d.n.sum(),
                      "difference (LightGBM - ARIMA)": official,
                      "ci95 low": np.percentile(boots, 2.5), "ci95 high": np.percentile(boots, 97.5),
                      "folds where LightGBM is better": f"{int((per_fold < 0).sum())} of {len(per_fold)}",
                      "median per-account difference": d.difference.median(),
                      "MAE difference (EUR)": (d["eur LightGBM"].sum() - d["eur ARIMA"].sum()) / d.n.sum(),
                      "share of accounts where LightGBM is better": (d.difference < 0).mean()})


crossover = pairs.groupby("band", observed=True).apply(band_stats)
display(crossover.round(2))
by_fold = (pairs.groupby(["band", "fold"], observed=True)
           .apply(lambda g: 100 * (g["ape LightGBM"].sum() - g["ape ARIMA"].sum()) / g.n.sum()).unstack())
print("Official MAPE difference (LightGBM - ARIMA) by band and fold:")
display(by_fold.round(1))
save_result(pairs.drop(columns="band"), "03_s7_arima_vs_lightgbm_per_account", "Every positive account and tuning "
            "fold: coefficient of variation and the error of the ARIMA and of the LightGBM", index=False)
save_result(crossover, "03_s7_arima_vs_lightgbm_by_cv", "By band of the coefficient of variation: official MAPE of "
            "both models, difference with bootstrap interval, folds won, median per-account and euro differences")
save_result(by_fold, "03_s7_arima_vs_lightgbm_by_cv_and_fold", "Official MAPE difference (LightGBM - ARIMA) by band "
            "of the coefficient of variation and tuning fold")

# %%
order = pairs.sort_values("cv")
smooth = order.difference.rolling(81, center=True, min_periods=41).median()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
ax = axes[0]
centres = np.arange(len(crossover))
ax.errorbar(centres, crossover["difference (LightGBM - ARIMA)"],
            yerr=[crossover["difference (LightGBM - ARIMA)"] - crossover["ci95 low"],
                  crossover["ci95 high"] - crossover["difference (LightGBM - ARIMA)"]],
            fmt="o", color="black", capsize=3, label="all folds (95% interval)")
for fold in by_fold.columns:
    ax.plot(centres, by_fold[fold].to_numpy(), marker=".", lw=0.8, alpha=0.7, label=f"fold {fold}")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xticks(centres)
ax.set_xticklabels([f"{b.left:g}–{b.right:g}" for b in crossover.index], rotation=30)
ax.set(xlabel="coefficient of variation", ylabel="official MAPE, LightGBM minus ARIMA (p.p.)",
       title="Below zero: the LightGBM is better")
ax.legend(fontsize=7)
ax = axes[1]
ax.scatter(np.log10(order.cv.clip(lower=1e-2)), order.difference.clip(-50, 50), s=6, alpha=0.3, color="tab:blue")
ax.plot(np.log10(order.cv.clip(lower=1e-2)), smooth.clip(-50, 50), color="black", lw=1.5,
        label="running median (81 account-folds)")
ax.axhline(0, color="grey", lw=0.8)
ax.axvline(np.log10(0.5), color="red", lw=1.2, label="current threshold 0.5")
ax.set_xticks(np.log10(ticks))
ax.set_xticklabels([str(t) for t in ticks])
ax.set(xlabel="coefficient of variation (log scale)", ylabel="per-account MAPE, LightGBM minus ARIMA (clipped at ±50)",
       title="Account by account")
ax.legend(fontsize=8)
plt.tight_layout()
save_figure(fig, "03_s7_arima_vs_lightgbm_by_cv")
plt.show()

# %% [markdown]
# There is a crossover, but the three measures place it differently. On the official MAPE the two models tie below a
# coefficient of variation of 0.3; between 0.3 and 0.4 the LightGBM is better in three folds of four (−18 points, 95%
# interval −55 to +0.3); and from 0.4 on it is better in all four folds, with intervals below zero (−30 points between
# 0.4 and 0.5, −77 between 0.5 and 0.6, and more above). On the typical account the running median of the per-account
# difference stays at zero up to about 0.5 and only then turns in favour of the LightGBM. In euros the ARIMA does
# better in every band below 0.5. In accounts with a coefficient of variation between 0.4 and 0.5, then, the LightGBM
# forecasts the days when the balance is low better, which is what the official MAPE rewards, while the ARIMA stays
# closer in euros and the typical account does not tell them apart.
#
# The official MAPE therefore suggests a lower threshold, 0.4 or even 0.3, and nothing suggests a higher one: above 0.5
# the LightGBM is clearly better on every measure that decides, so 0.6 and 0.75 would send to the ARIMA accounts it
# forecasts worse. This comparison trained the LightGBM on all positive accounts, while the pipeline trains it on the
# volatile ones only, so moving the threshold also changes what it learns. We test 0.3 and 0.4 against 0.5 in the
# whole pipeline, with the decision rule.

# %% [markdown]
# #### The threshold in the whole pipeline
#
# For each threshold the stable accounts get the ARIMA (fitted per account, so the forecasts of 7.1 serve) and the
# LightGBM is trained again on the accounts that are volatile under that threshold. The near-zero accounts do not
# change, because the near-zero rule comes before the coefficient of variation. Everything else is the current best
# pipeline. We also run the threshold of 0.5 through the same code, which must reproduce the current best pipeline
# exactly.

# %%
def segments_cv(T, cv_threshold):
    """The Sprint 1 rule with another threshold for the coefficient of variation."""
    seg = segments(T)
    pos = np.isin(seg, ["stable positive", "volatile positive"])
    cv = coefficient_of_variation(T)
    seg[pos & (cv < cv_threshold)] = "stable positive"
    seg[pos & ~(cv < cv_threshold)] = "volatile positive"
    return seg


CV_TESTED = [0.3, 0.4, 0.5]
cv_fc, vol_cv, cv_moved = {}, {}, {}
for t in CV_TESTED:
    cv_fc[t], vol_cv[t] = {}, {}
    for o in TUNING:
        seg_t = segments_cv(B[:, :cut[o]], t)
        vol_t = vol_fc[o] if t == 0.5 else volatile_forecast(cut[o], seg_t == "volatile positive")
        vol_cv[t][o] = vol_t
        cv_fc[t][o] = pipeline(o, seg_t, ADOPTED_GUARDS, drained=drained_by_fold[o], near=near_aligned[o],
                               arima=arima_pos[o], volatile=vol_t)
        cv_moved[(t, o)] = int((seg_t != seg_s1[o]).sum())
    print(f"threshold {t}: done ({time.time() - t_start:.0f}s)")

check = max(np.nanmax(np.abs(cv_fc[0.5][o] - best_fc[o])) for o in TUNING)
print(f"Threshold 0.5 through the same code against the current best pipeline: largest difference {check:.2e} EUR")

cv_rows, cv_dec = [], []
for t in CV_TESTED:
    for o in TUNING:
        cv_rows.append({"threshold": t, "fold": fold_name(o), "accounts that change group": cv_moved[(t, o)],
                        **evaluate(actual[o], cv_fc[t][o], naive[o])})
    if t != 0.5:
        sums_t = {o: account_sums(actual[o], cv_fc[t][o]) for o in TUNING}
        cv_dec.append(decide(f"threshold {t}", sums_t, best_sums))
cv_res = pd.DataFrame(cv_rows)
display(cv_res.groupby("threshold")[["accounts that change group"] + METRICS].mean().round(2))
print("Official MAPE by fold:")
display(cv_res.pivot(index="fold", columns="threshold", values="MAPE (official)").round(1))
cv_decision = pd.DataFrame(cv_dec).set_index("candidate")
print("Against the current best pipeline (threshold 0.5); negative is better:")
display(cv_decision.T.round(2))
save_result(cv_res, "03_s7_cv_threshold_pipeline", "Whole pipeline with the threshold of the coefficient of variation "
            "at 0.3, 0.4 and 0.5: all measures by tuning fold and accounts that change group", index=False)
save_result(cv_decision, "03_s7_cv_threshold_decision", "Rule 12 for the thresholds 0.3 and 0.4 against the current "
            "best pipeline (0.5), with and without the bootstrap interval condition")

best_t = [t for t in CV_TESTED if t != 0.5 and cv_decision.loc[f"threshold {t}", "accepted (rule 12)"]]
record_decision("7.1", "T16", "Which threshold of the coefficient of variation separates stable from volatile accounts?",
                "0.3, 0.4 and 0.5 in the whole pipeline (0.6 and 0.75 ruled out by the account-level comparison)",
                "rule 12 against the current best pipeline",
                "; ".join(f"{c}: official MAPE {r['MAPE (official): difference']:+.2f} p.p., median per-account "
                          f"{r['median per-account MAPE: difference']:+.2f}, folds won {r['folds won']}"
                          for c, r in cv_decision.iterrows()),
                f"accepted: {best_t}" if best_t else "keep 0.5: no other threshold passes the rule")

# %% [markdown]
# The threshold of 0.5 stays. Run through the same code it reproduces the current best pipeline exactly, and neither
# 0.3 nor 0.4 passes the decision rule. The threshold of 0.3 moves about 56 accounts per fold. On average it lowers
# the official MAPE by 2.13 points (95% interval −5.17 to +0.16), the MAPE on balances of at least €100 by 1.02 points
# and the mean absolute error by €216, which takes the MASE from 1.31 to 1.15, and it leaves the median per-account
# MAPE where it was (+0.02). But it wins in only two folds of four, and almost all of its gain on the official MAPE
# comes from January 2022 (−7.56 points, against +0.48 in September, −1.47 in October and +0.02 in November). Reading
# November as a tie so that 0.3 would pass would mean choosing how to read the rule after seeing the result, so we do
# not. The threshold of 0.4 moves about 25 accounts, lowers the official MAPE by 1.25 points, also in two folds of
# four, and makes the typical account slightly worse (+0.09). Both stay as candidates for the final combination of
# section 8, where several small gains are tested together.
#
# One part of the result does not fit what we saw account by account. In every band below 0.5 the ARIMA was closer in
# euros than the LightGBM, so sending those accounts to the LightGBM should cost euros, and yet the threshold of 0.3
# saves €216 of mean absolute error.

# %% [markdown]
# #### Is the gain the threshold, or what the LightGBM learns from?
#
# Lowering the threshold to 0.3 does two things at once. It sends the accounts with a coefficient of variation between
# 0.3 and 0.5 from the ARIMA to the LightGBM, and it trains the LightGBM on more accounts, calmer ones among them, which
# also changes its forecasts for the accounts that were volatile already. The account-level comparison above lets us
# separate the two. For the accounts that change group we add up what they gain or lose when the LightGBM replaces the
# ARIMA, and we set it against the change of the whole pipeline; what is left is the effect on the other accounts. The
# LightGBM of that comparison was trained on all positive accounts and not on the volatile accounts under 0.3, so the
# split is an approximation.

# %%
moved_cv = (pairs.cv >= 0.3) & (pairs.cv < 0.5)
n_points = {fold_name(o): int(np.isfinite(actual[o]).sum()) for o in TUNING}
split_rows = []
for o in TUNING:
    f = fold_name(o)
    g = pairs[moved_cv & (pairs.fold == f)]
    w3 = cv_res[(cv_res.threshold == 0.3) & (cv_res.fold == f)].iloc[0]
    w5 = cv_res[(cv_res.threshold == 0.5) & (cv_res.fold == f)].iloc[0]
    row = {"fold": f, "accounts that change group": len(g),
           "whole pipeline: official MAPE": w3["MAPE (official)"] - w5["MAPE (official)"],
           "accounts that change group: official MAPE": 100 * (g["ape LightGBM"] - g["ape ARIMA"]).sum() / n_points[f],
           "whole pipeline: MAE (EUR)": w3["MAE (EUR)"] - w5["MAE (EUR)"],
           "accounts that change group: MAE (EUR)": (g["eur LightGBM"] - g["eur ARIMA"]).sum() / n_points[f]}
    row["other accounts: official MAPE"] = (row["whole pipeline: official MAPE"]
                                            - row["accounts that change group: official MAPE"])
    row["other accounts: MAE (EUR)"] = row["whole pipeline: MAE (EUR)"] - row["accounts that change group: MAE (EUR)"]
    split_rows.append(row)
gain_split = pd.DataFrame(split_rows).set_index("fold")
gain_split.loc["mean"] = gain_split.mean()
print("Threshold 0.3 minus threshold 0.5 (negative is better), split between the accounts that change group and the rest:")
display(gain_split.round(2).T)
save_result(gain_split, "03_s7_cv_gain_split", "Threshold 0.3 against 0.5: change of the official MAPE and of the MAE "
            "split between the accounts that change group and the other accounts, by tuning fold")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
xpos = np.arange(len(gain_split))
for ax, measure, unit in [(axes[0], "official MAPE", "p.p."), (axes[1], "MAE (EUR)", "EUR")]:
    moved_part = gain_split[f"accounts that change group: {measure}"].to_numpy()
    other_part = gain_split[f"other accounts: {measure}"].to_numpy()
    ax.bar(xpos - 0.2, moved_part, 0.4, color="tab:orange", label="accounts that change group (ARIMA to LightGBM)")
    ax.bar(xpos + 0.2, other_part, 0.4, color="tab:blue", label="other accounts (LightGBM trained on more accounts)")
    ax.plot(xpos, gain_split[f"whole pipeline: {measure}"], "kD", label="whole pipeline")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(gain_split.index)
    ax.set(ylabel=f"threshold 0.3 minus 0.5 ({unit})", title=f"{measure}: below zero, 0.3 is better")
axes[0].legend(fontsize=8)
plt.tight_layout()
save_figure(fig, "03_s7_cv_gain_split")
plt.show()

# %% [markdown]
# If the other accounts carry a real part of the gain, the threshold is not needed to get it: the stable accounts can
# keep the ARIMA while the LightGBM of the volatile accounts is trained on all positive accounts. That is the LightGBM of
# the account-level comparison (its zeroing threshold is also tuned on all positive accounts), whose forecasts are
# already computed, so the test costs no extra run time. We compare it with the current best pipeline by the decision
# rule, on all accounts and on the volatile accounts alone, and we show the same LightGBM with the threshold at 0.3 for
# reference.

# %%
train_all_fc = {t: {o: pipeline(o, segments_cv(B[:, :cut[o]], t), ADOPTED_GUARDS, drained=drained_by_fold[o],
                                 near=near_aligned[o], arima=arima_pos[o], volatile=gbm_pos[o]) for o in TUNING}
                for t in (0.5, 0.3)}
train_all_rows = []
for t, F in train_all_fc.items():
    for o in TUNING:
        train_all_rows.append({"version": f"LightGBM trained on all positive accounts, threshold {t}",
                               "fold": fold_name(o), **evaluate(actual[o], F[o], naive[o])})
for o in TUNING:
    train_all_rows.append({"version": "current best pipeline (LightGBM trained on volatile accounts, threshold 0.5)",
                           "fold": fold_name(o), **evaluate(actual[o], best_fc[o], naive[o])})
train_all_res = pd.DataFrame(train_all_rows)
display(train_all_res.groupby("version", sort=False)[METRICS].mean().round(2))
print("Official MAPE by fold:")
display(train_all_res.pivot(index="fold", columns="version", values="MAPE (official)").round(1))

volatile_mask = {o: seg_s1[o] == "volatile positive" for o in TUNING}
train_all_sums = {t: {o: account_sums(actual[o], F[o]) for o in TUNING} for t, F in train_all_fc.items()}
train_all_dec = pd.DataFrame([
    decide("trained on all positive accounts, threshold 0.5", train_all_sums[0.5], best_sums),
    decide("trained on all positive accounts, threshold 0.5 (volatile accounts only)", train_all_sums[0.5], best_sums,
           masks=volatile_mask),
    decide("trained on all positive accounts, threshold 0.3", train_all_sums[0.3], best_sums),
]).set_index("candidate")
print("Against the current best pipeline; negative is better:")
display(train_all_dec.T.round(2))
save_result(train_all_res, "03_s7_lightgbm_trained_on_all_positive", "Whole pipeline with the LightGBM trained on all "
            "positive accounts (threshold 0.5 and 0.3) and the current best pipeline: all measures by tuning fold",
            index=False)
save_result(train_all_dec, "03_s7_lightgbm_trained_on_all_positive_decision", "Rule 12 for the LightGBM trained on all "
            "positive accounts against the current best pipeline, on all accounts and on the volatile accounts only")

ta5 = train_all_dec.loc["trained on all positive accounts, threshold 0.5"]
ta3 = train_all_dec.loc["trained on all positive accounts, threshold 0.3"]
record_decision("7.1", "T16", "Should the LightGBM of the volatile accounts be trained on all positive accounts?",
                "trained on the volatile accounts (current) vs on all positive accounts, threshold 0.5; the same "
                "LightGBM with the threshold at 0.3 for reference",
                "rule 12 against the current best pipeline",
                f"threshold 0.5: official MAPE {ta5['MAPE (official): difference']:+.2f} p.p., median per-account "
                f"{ta5['median per-account MAPE: difference']:+.2f}, MAE {ta5['MAE (EUR): difference']:+.0f} EUR, folds won "
                f"{ta5['folds won']}; threshold 0.3: official MAPE {ta3['MAPE (official): difference']:+.2f} p.p., "
                f"MAE {ta3['MAE (EUR): difference']:+.0f} EUR, folds won {ta3['folds won']}",
                "accepted" if ta5["accepted (rule 12)"] else "not adopted: does not pass rule 12")

# %% [markdown]
# The split answers the question. The accounts that change group carry the gain on the official MAPE (−2.65 points on
# average, −8.50 of them in January) and cost a little in euros (+€44), as the comparison by band said they would. The
# gain in euros comes from the other accounts: trained on more accounts, the LightGBM forecasts the accounts that were
# volatile already about €261 closer on average, in three folds of four, at a cost of half a point of official MAPE
# (+0.52).
#
# Training the LightGBM on all positive accounts without moving the threshold confirms it, and shows the price. The
# mean absolute error falls by €484 and the MASE from 1.31 to 1.02, close to the last balance in euros; on the
# volatile accounts alone the error falls by about €1,508. But the official MAPE rises by 0.96 points (95% interval
# −0.00 to +2.03), the typical account gets worse (+0.81), and the change wins in one fold of four, so it does not
# pass the decision rule. With the threshold at 0.3 as well, the official MAPE and the error in euros improve on
# average (−1.69 points, −€440) and the typical account does not move (−0.01), but again in one fold of four, with the
# gain coming from January.
#
# The official MAPE and the error in euros pull the LightGBM in different directions. Calmer accounts in the training
# set teach it to stay close to the balance in euros, while the official MAPE rewards the days when the balance is low.
# We keep the current best pipeline as it is. The LightGBM trained on all positive accounts is our strongest candidate
# if the final evaluation is in euros, and it goes into the final combination of section 8 together with the thresholds
# of 0.3 and 0.4.

# %% [markdown]
# ### 7.2 Which Sprint 2 pipeline do we start from? (T21)
#
# Every comparison of this sprint is made against a pipeline inherited from Sprint 2, so the inheritance has to be
# right. Notebook 02 (section 13) reported its pipeline at 464% official MAPE over five folds, against 736% for the last
# balance, with a median per-account MAPE of 72.4% against 68.1% and a WAPE of 17% against 12%: it was accepted
# against the zero forecast only, not against the last balance. Those numbers stand.
#
# Notebook 02 also measured a per-account choice for the near-zero accounts: on the two windows before the cut each
# account gets whichever of the guarded profile, zero or its last balance would have done best. The choice improved the
# typical account and cost official MAPE in every fold, so notebook 02 did not accept it and carried forward the version
# without it. An earlier run of this notebook rebuilt the Sprint 2 pipeline with the choice by mistake, and every
# pipeline of sections 3 to 7 inherited it. We found it here, while reconciling the numbers of Sprint 2, and corrected
# it at the source: section 3 now rebuilds the Sprint 2 pipeline without the choice, as notebook 02 left it, and every
# comparison of this notebook was run again on that base.
#
# We now measure the choice once more, as a candidate against the current best pipeline. We rebuild both versions of
# the Sprint 2 pipeline, and we give the near-zero accounts of the current best pipeline the per-account choice, with
# nothing else changed.

# %%
s2_with_choice = {o: pipeline(o, seg_s2[o], GUARDS_ON,
                              near=near_forecast(cut[o], seg_s2[o] == "near-zero / overdraft", GUARDS_ON, choice=True))
                  for o in TUNING}
near_choice_aln, pick_choice = {}, {}
for o in TUNING:
    near_choice_aln[o], pick_choice[o] = near_forecast(cut[o], seg_s1[o] == "near-zero / overdraft", ADOPTED_GUARDS,
                                                       profile=aligned_profile, return_pick=True, choice=True)
best_with_choice = {o: best_pipeline(o, near=near_choice_aln[o]) for o in TUNING}

T21_SYSTEMS = {"naive (last value)": naive,
               "Sprint 2 pipeline, without the per-account choice (section 3, as notebook 02 left it)":
                   REFERENCES["Sprint 2 pipeline"],
               "Sprint 2 pipeline, with the per-account choice": s2_with_choice,
               "current best pipeline (without the per-account choice)": best_fc,
               "current best pipeline with the per-account choice": best_with_choice}
t21_rows = []
for name, F in T21_SYSTEMS.items():
    for o in TUNING:
        t21_rows.append({"system": name, "fold": fold_name(o), "version": "all accounts",
                         **evaluate(actual[o], F[o], naive[o])})
        t21_rows.append({"system": name, "fold": fold_name(o), "version": "without the largest contributor",
                         **metrics_without_top(actual[o], F[o], naive[o])})
t21_res = pd.DataFrame(t21_rows)
for v in ("all accounts", "without the largest contributor"):
    print(f"=== {v} (mean over the four tuning folds) ===")
    display(t21_res[t21_res.version == v].groupby("system", sort=False)[METRICS].mean().round(2))
print("Official MAPE by fold, all accounts:")
display(t21_res[t21_res.version == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)")
        .round(1))
save_result(t21_res, "03_s7_t21_references", "Last value, the Sprint 2 pipeline without and with the per-account "
            "choice and the current best pipeline without and with it: all measures by tuning fold, with and without "
            "the largest contributor", index=False)

wc_sums = {o: account_sums(actual[o], best_with_choice[o]) for o in TUNING}
t21_decision = pd.DataFrame([
    decide("current best pipeline with the per-account choice", wc_sums, best_sums),
    decide("current best pipeline with the per-account choice (near-zero accounts)", wc_sums, best_sums, nz_masks),
]).set_index("candidate")
print("With the choice, against the current best pipeline (negative is better):")
display(t21_decision.T.round(2))
save_result(t21_decision, "03_s7_t21_per_account_choice_decision", "Rule 12 for adding the per-account choice to "
            "the current best pipeline, on all accounts and on the near-zero accounts")

# %% [markdown]
# Where does the difference come from? Only the near-zero accounts for which the choice picks zero or the last
# balance can move, so we compare, account by account, their MAPE with and without the choice.

# %%
pc_rows = []
for o in TUNING:
    nz = seg_s1[o] == "near-zero / overdraft"
    m_with = mape_per_account(actual[o], best_with_choice[o])
    m_without = mape_per_account(actual[o], best_fc[o])
    for i in np.where(nz & (pick_choice[o] != 0))[0]:
        pc_rows.append({"fold": fold_name(o), "account": bal.index[i], "option chosen": NEAR_OPTIONS[pick_choice[o][i]],
                        "MAPE with the choice": m_with[i], "MAPE without the choice": m_without[i],
                        "contribution to the official MAPE (p.p.)": (m_with[i] - m_without[i]) / N_ACC})
pc = pd.DataFrame(pc_rows)
pc["better with the choice"] = pc["MAPE with the choice"] < pc["MAPE without the choice"]
print("Near-zero accounts whose option would be zero or the last balance, by fold and option:")
display(pc.groupby(["fold", "option chosen"]).agg(
    accounts=("account", "size"), better_with_the_choice=("better with the choice", "mean"),
    median_with=("MAPE with the choice", "median"), median_without=("MAPE without the choice", "median"),
    official_MAPE_effect=("contribution to the official MAPE (p.p.)", "sum")).round(2))
print("The ten account-folds where the choice would cost the most official MAPE:")
display(pc.sort_values("contribution to the official MAPE (p.p.)", ascending=False).head(10).round(2))
save_result(pc, "03_s7_t21_per_account_choice_accounts", "Near-zero accounts for which the per-account choice would "
            "pick zero or the last balance: per-account MAPE with and without the choice, by tuning fold", index=False)

fig, ax = plt.subplots(figsize=(7.5, 6.5))
for opt, colour in (("zero", "tab:orange"), ("last value", "tab:blue")):
    d = pc[pc["option chosen"] == opt]
    ax.scatter(d["MAPE without the choice"].clip(1, 1e4), d["MAPE with the choice"].clip(1, 1e4), s=14, alpha=0.6,
               color=colour, label=f"choice picks {opt} ({len(d)} account-folds)")
ax.plot([1, 1e4], [1, 1e4], color="grey", lw=0.8)
ax.set(xscale="log", yscale="log", xlabel="per-account MAPE without the choice (guarded profile), %",
       ylabel="per-account MAPE with the choice, %",
       title="Below the line the choice helps, above it the choice costs")
ax.legend(fontsize=8)
plt.tight_layout()
save_figure(fig, "03_s7_t21_per_account_choice")
plt.show()

t21 = t21_decision.iloc[0]
record_decision("7.2", "T21", "Should the near-zero accounts get the per-account choice between the guarded profile, "
                "zero and the last balance?",
                "without the choice (as notebook 02 left it, the base of this notebook) vs with it (the base of an "
                "earlier run, by mistake)", "rule 12 against the current best pipeline",
                f"with the choice: official MAPE {t21['MAPE (official): difference']:+.2f} p.p. (without the top "
                f"account {t21['MAPE (official), without top account: difference']:+.2f}), median per-account "
                f"{t21['median per-account MAPE: difference']:+.2f}, MAE {t21['MAE (EUR): difference']:+.0f} EUR, "
                f"folds won {t21['folds won']}",
                "accepted" if t21["accepted (rule 12)"] else "not adopted: does not pass rule 12; the base stays "
                "without the choice, as in notebook 02")

# %% [markdown]
# The reconstruction holds: without the choice, the Sprint 2 pipeline gives 82.9%, 75.9%, 83.3% and 2,001.0% on the
# four tuning folds, the numbers of notebook 02. On this base no decision of sections 4 to 7 changed. The guards and
# the payday-aligned profile pass the rule more clearly than before, and the profile on the current regime, which
# looked promising with the choice, turns worse on the official MAPE.
#
# Adding the per-account choice to the current best pipeline raises the official MAPE by 10.6 points (95% interval
# +6.0 to +16.1), by the same amount without the largest contributor of each fold, and does worse in all four folds;
# it also raises the MAPE on balances of at least €100 by 1.5 points. It lowers the median per-account MAPE by 2.7
# points and the mean absolute error by €79. It does not pass rule 12, so the base stays without it, as notebook 02
# decided.
#
# The accounts show why. In each fold the choice would give about 30 near-zero accounts their last balance and about
# 18 the forecast zero. Zero almost never beats the guarded profile (in 0% to 11% of the cases), but it costs little.
# The last balance is a bet: it wins for about half of those accounts, and for them it helps a lot (in January their
# median MAPE falls from 95% to 72%), but when it loses it loses heavily. An account that was flat for two months
# falls close to zero, and a forecast of its old balance costs thousands of percent (account 412: 2,990% against 97%
# with the profile). Two windows of history cannot tell a reliably flat account from one that was flat by chance, as
# notebook 02 had already found. Inside the near-zero group the choice does not even help the typical account (+0.6
# points); its gain on the median over all accounts comes mostly from near-zero accounts that the last balance takes
# below the overall median of about 70%, while with the profile they sit near 100%.
#
# The current best pipeline is therefore the pipeline of section 6 without the per-account choice: official MAPE
# 561.9% (69.7% without the largest contributor of each fold), median per-account MAPE 70.0%, MAE €3,071 and MASE
# 1.31. If the final evaluation turns out to be in euros, or the typical account weighs more than the official MAPE,
# the choice is the trade-off to revisit, ideally with a longer record before an account is given its last balance.

# %% [markdown]
# ### 7.3 Residuals, new LightGBM features, SARIMAX and Sprint 2 re-checks (T13, T15, T24, T23)
#
# Before assembling the final pipeline in section 8, we close the four remaining modelling questions: whether the
# ARIMA residuals of the stable accounts are white noise and Gaussian (7.3.1), whether causal payday, calendar,
# spending-speed, or level-change features improve the volatile LightGBM under rule 12 (7.3.2), whether explicit T9
# calendar and T10 payday regressors improve the stable ARIMA as SARIMAX (7.3.3), and whether any of the three weak
# rejections inherited from Sprint 2 change under the €1 offset and four tuning folds (7.3.4).

# %% [markdown]
# #### 7.3.1 Are the ARIMA residuals white noise and Gaussian? (T13)
#
# Sprint 1 promised to test residual normality before relying on parametric Gaussian prediction intervals (`±1.96 sigma`).
# At the last tuning cut (`2022-11-01`), we inspect all `stable positive` accounts using `StatsForecast AutoARIMA` (when
# available, with a `statsmodels` AICc grid fallback over `(0,1,0)`, `(1,1,0)`, `(0,1,1)`, `(1,1,1)`, `(2,1,0)`,
# `(0,1,2)`), discard `BURN_IN = 5` initial observations, and run Ljung-Box (`lags 7, 14`) and Jarque-Bera (`alpha = 0.05`).

# %%
ALPHA_T13 = 0.05
BURN_IN_T13 = 5
MIN_SERIES_T13 = 90
CAND_ORDERS_T13 = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 0), (0, 1, 2)]

diag_origin_t13 = TUNING[-1]
diag_cut_t13 = cut[diag_origin_t13]
stable_idx_t13 = np.where(seg_s1[diag_origin_t13] == "stable positive")[0]

series_t13 = []
for ii in stable_idx_t13:
    y = B[ii, :diag_cut_t13]
    fin = np.isfinite(y)
    if fin.sum() < MIN_SERIES_T13 + BURN_IN_T13:
        continue
    last_bad = np.where(~fin)[0]
    st0 = int(last_bad[-1] + 1) if len(last_bad) else 0
    if len(y[st0:]) >= MIN_SERIES_T13 + BURN_IN_T13:
        series_t13.append((int(bal.index[ii]), y[st0:], dates[st0:diag_cut_t13]))

t0_t13 = time.perf_counter()
fitted_t13 = []
sf_t13_df = pd.concat([pd.DataFrame({"unique_id": acc_id, "ds": dsv, "y": yv}) for acc_id, yv, dsv in series_t13], ignore_index=True)
sf_t13 = StatsForecast(models=[AutoARIMA(season_length=1)], freq="D", n_jobs=N_JOBS)
sf_t13.forecast(df=sf_t13_df, h=1, fitted=True)
insample_t13 = sf_t13.forecast_fitted_values()
for acc_id, _, _ in series_t13:
    sub = insample_t13.loc[insample_t13["unique_id"] == acc_id].sort_values("ds")
    resid = (sub["y"].to_numpy() - sub["AutoARIMA"].to_numpy())[BURN_IN_T13:]
    resid = resid[np.isfinite(resid)]
    fitted_t13.append((acc_id, "AutoARIMA", resid))

diag_rows_t13 = []
resid_store_t13 = {}
for acc_id, m_lbl, resid in fitted_t13:
    if len(resid) < 20:
        continue
    lb = acorr_ljungbox(resid, lags=[7, 14], return_df=True)
    lb_p7, lb_p14 = float(lb.loc[7, "lb_pvalue"]), float(lb.loc[14, "lb_pvalue"])
    jb_stat, jb_p = stats.jarque_bera(resid)
    diag_rows_t13.append({
        "ACCOUNT_ID": acc_id, "model": m_lbl, "n_resid": int(len(resid)),
        "resid_mean": float(np.mean(resid)), "resid_std": float(np.std(resid, ddof=1)),
        "resid_skew": float(stats.skew(resid, bias=False)), "resid_excess_kurt": float(stats.kurtosis(resid, fisher=True, bias=False)),
        "zero_resid_share": float(np.mean(np.abs(resid) < 1e-6)),
        "lb_pvalue_lag7": lb_p7, "lb_pvalue_lag14": lb_p14, "jb_stat": float(jb_stat), "jb_pvalue": float(jb_p),
        "pass_lb7": lb_p7 > ALPHA_T13, "pass_lb14": lb_p14 > ALPHA_T13, "pass_jb": float(jb_p) > ALPHA_T13,
    })
    resid_store_t13[acc_id] = (m_lbl, resid)

diag_df_t13 = pd.DataFrame(diag_rows_t13).set_index("ACCOUNT_ID").sort_index()
t13_summary = pd.DataFrame([{
    "cut_date": str(diag_origin_t13.date()), "n_accounts": int(len(diag_df_t13)),
    "pct_pass_lb7": round(100.0 * diag_df_t13["pass_lb7"].mean(), 2),
    "pct_pass_lb14": round(100.0 * diag_df_t13["pass_lb14"].mean(), 2),
    "pct_pass_jb": round(100.0 * diag_df_t13["pass_jb"].mean(), 2),
    "median_skew": round(float(diag_df_t13["resid_skew"].median()), 3),
    "median_excess_kurt": round(float(diag_df_t13["resid_excess_kurt"].median()), 2),
}])
print(f"T13 residual diagnostics across {len(diag_df_t13)} stable accounts ({time.perf_counter() - t0_t13:.1f}s):")
display(t13_summary)
save_result(diag_df_t13, "03_s7_t13_arima_residuals", "T13 per-account ARIMA residual diagnostics (Ljung-Box, Jarque-Bera, skew, kurtosis)")
save_result(t13_summary, "03_s7_t13_arima_residuals_summary", "T13 aggregate pass rates and tail statistics on stable accounts", index=False)

sorted_acc_t13 = diag_df_t13.sort_values("resid_excess_kurt").index.to_list()
if len(sorted_acc_t13) >= 3:
    ex_ids_t13 = [sorted_acc_t13[0], sorted_acc_t13[len(sorted_acc_t13) // 2], sorted_acc_t13[-1]]
    ex_tags_t13 = ["Lowest excess kurtosis", "Median excess kurtosis", "Highest excess kurtosis"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.2))
    for col, (acc_id, tag) in enumerate(zip(ex_ids_t13, ex_tags_t13)):
        row = diag_df_t13.loc[acc_id]
        m_lbl, resid = resid_store_t13[acc_id]
        r_std = (resid - resid.mean()) / max(resid.std(ddof=1), 1e-9)
        ax_qq = axes[0, col]
        stats.probplot(r_std, dist="norm", plot=ax_qq)
        ax_qq.get_lines()[0].set_markersize(3.0)
        ax_qq.get_lines()[0].set_alpha(0.65)
        ax_qq.get_lines()[1].set_color("#c44e52")
        ax_qq.set_title(f"{tag}\nAccount {acc_id} · LB14 p={row['lb_pvalue_lag14']:.3f} · JB p={row['jb_pvalue']:.1e} · kurt={row['resid_excess_kurt']:.1f}", fontsize=9)
        ax_qq.grid(alpha=0.25)
        ax_h = axes[1, col]
        lo, hi = np.percentile(resid, [1, 99])
        clipped = np.clip(resid, lo - 0.1 * max(hi - lo, 1e-6), hi + 0.1 * max(hi - lo, 1e-6))
        ax_h.hist(clipped, bins=35, density=True, color="#4c72b0", alpha=0.72, edgecolor="white", linewidth=0.4)
        xs = np.linspace(clipped.min(), clipped.max(), 200)
        ax_h.plot(xs, stats.norm.pdf(xs, resid.mean(), max(resid.std(ddof=1), 1e-9)), color="#c44e52", lw=1.8, label="Gaussian fit")
        ax_h.set_title(f"1-99% residual histogram (zero share {100 * row['zero_resid_share']:.1f}%)", fontsize=9)
        ax_h.legend(frameon=False, fontsize=8)
        ax_h.grid(alpha=0.25)
    plt.tight_layout()
    save_figure(fig, "03_s7_t13_arima_qq")
    plt.show()

record_decision("7.3.1", "T13", "Are stable-account ARIMA residuals white noise and Gaussian?",
                "white-noise (Ljung-Box lags 7/14) and normality (Jarque-Bera) checks on ARIMA residuals",
                "alpha = 0.05 across all stable positive accounts at 2022-11-01",
                f"pass LB(7) {t13_summary.loc[0, 'pct_pass_lb7']:.1f}%, LB(14) {t13_summary.loc[0, 'pct_pass_lb14']:.1f}%, "
                f"pass JB normality {t13_summary.loc[0, 'pct_pass_jb']:.1f}% (median skew {t13_summary.loc[0, 'median_skew']:.2f}, excess kurt {t13_summary.loc[0, 'median_excess_kurt']:.1f})",
                "linear dynamics are captured, normality fails cleanly; prediction intervals (T25) must be empirical or bootstrap-based")

# %% [markdown]
# Across all 138 `stable positive` accounts at `2022-11-01`, `92.8%` (`92.75%`) pass Ljung-Box at lag 7 and `81.9%` (`81.88%`)
# at lag 14, so random-walk and low-order ARIMA already capture linear autocorrelation. By contrast, **0%** pass
# Jarque-Bera normality: every series combines a mass of exact-zero moves on quiet days with heavy positive salary
# jumps (median skewness `3.74` and median excess kurtosis `99.3`). Parametric Gaussian intervals (`±1.96 sigma`) would
# over-cover calm weeks and severely under-cover paydays, so any prediction intervals (T25) must be empirical.

# %% [markdown]
# #### 7.3.2 New causal features for the volatile LightGBM (T15)
#
# Next we test four causal feature groups inside `best_pipeline` by forward stepwise selection under rule 12:
# `payday_clock` (whether the account has a T10 payday, days since last / to next payday, and the T11 aligned profile
# `aligned_profile`), `calendar` (five T9 indicators), `spending_speed` (median 2-day and 5-day post-payday outflows,
# 14-day spend rate, current drawdown, 30-day outflow average), and `level_change` (`med30 / med365` and trailing
# 90-day share below 10% of yearly median). A single vectorised `float32` origin cache avoids recomputing features.

# %%
def _build_payday_distances(cal_df):
    ext_dates = pd.date_range("2019-12-01", "2023-02-28", freq="D")
    b_ext = ext_dates[ext_dates.dayofweek < 5]
    p_ext = b_ext.to_period("M")
    b_end = pd.Series(-(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=False).to_numpy() - 1), index=b_ext)
    b_sta = pd.Series(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=True).to_numpy(), index=b_ext)
    a_dates = {ak: [] for ak in anchor_keys}
    for m in ext_dates.to_period("M").unique():
        d0, d1 = m.to_timestamp(how="start"), m.to_timestamp(how="end")
        sub_e, sub_s = b_end.loc[d0:d1], b_sta.loc[d0:d1]
        for b in (0, -1, -2):
            a_dates[("bday_end", b)].append(sub_e.index[sub_e == b][0])
        for b in (1, 2, 3):
            a_dates[("bday_start", b)].append(sub_s.index[sub_s == b][0])
        for k in range(1, 31):
            dk = pd.Timestamp(year=m.year, month=m.month, day=min(k, d1.day))
            dn = dk
            while dn.dayofweek >= 5:
                dn += pd.Timedelta(days=1)
            a_dates[("dom_next", k)].append(dn)
            dp = dk
            while dp.dayofweek >= 5:
                dp -= pd.Timedelta(days=1)
            a_dates[("dom_prev", k)].append(dp)
    target_ns = cal_df.index.to_numpy().astype("datetime64[D]")
    ds_mat = np.zeros((len(anchor_keys), len(cal_df)), dtype=np.int16)
    dt_mat = np.zeros((len(anchor_keys), len(cal_df)), dtype=np.int16)
    for ai, ak in enumerate(anchor_keys):
        pdates = np.array(sorted(set(a_dates[ak])), dtype="datetime64[D]")
        pos = np.searchsorted(pdates, target_ns, side="right") - 1
        ds_mat[ai] = (target_ns - pdates[pos]).astype(np.int16)
        dt_mat[ai] = (pdates[pos + 1] - target_ns).astype(np.int16)
    return ds_mat, dt_mat


days_since_mat, days_to_mat = _build_payday_distances(cal_table)
cal_arr_t15 = {
    "is_business_day": cal_table["is_business_day"].to_numpy(dtype=float),
    "is_holiday": cal_table["is_holiday"].to_numpy(dtype=float),
    "bday_to_end": pd.to_numeric(cal_table["bday_to_end"], errors="coerce").to_numpy(dtype=float),
    "is_day8_rule": cal_table["is_day8_rule"].to_numpy(dtype=float),
    "is_extra_month": cal_table["is_extra_month"].to_numpy(dtype=float),
}

BASE_FEATS_T15 = ["last", "mean30", "med90", "min30", "max30", "std30", "pos90", "ref", "horizon", "dom", "dow", "profile", "agree"]
FEAT_GROUPS_T15 = {
    "payday_clock": ["has_payday", "days_since_payday", "days_to_payday", "profile_aligned", "agree_aligned"],
    "calendar": ["is_business_day", "is_holiday", "bday_to_end", "is_day8_rule", "is_extra_month"],
    "spending_speed": ["imm_outflow_2d", "spend_5d", "spend_rate_14d", "drawdown_since_pd", "neg_flow_30d"],
    "level_change": ["med30_over_med365", "share90_below_10pct"],
}
ALL_FEATS_T15 = BASE_FEATS_T15 + sum(FEAT_GROUPS_T15.values(), [])
FEAT_IDX_T15 = {f: k for k, f in enumerate(ALL_FEATS_T15)}

vol_masks_t15 = {o: seg_s1[o] == "volatile positive" for o in TUNING}
vol_union_t15 = np.zeros(N_ACC, dtype=bool)
for m in vol_masks_t15.values():
    vol_union_t15 |= m
vol_union_ids_t15 = np.flatnonzero(vol_union_t15)
needed_cuts_t15 = sorted(set(range(365, max(cut[o] for o in TUNING) - HORIZON + 1, 15)) | {cut[o] - HORIZON for o in TUNING} | {cut[o] for o in TUNING})


def _build_origin_t15(j):
    T = B[:, :j]
    typ = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])
    P_cal, C_cal = profile_parts(j)
    P_aln, C_aln = aligned_profile(j)
    aids = cached_anchor_ids(j)

    med365 = np.nanmedian(T[:, -365:], 1)
    denom365 = np.maximum(np.abs(med365), EPS)
    med30_over_med365 = np.clip(np.nanmedian(T[:, -30:], 1) / denom365, -20.0, 20.0)
    share90_below_10pct = np.nanmean(np.abs(T[:, -90:]) < 0.10 * denom365[:, None], 1)
    d30 = np.diff(B[:, max(0, j - 31):j], axis=1)
    neg_flow_30d = -np.nanmean(np.minimum(d30, 0.0), axis=1) / typ

    imm2, sp5, sr14, dd_cur = np.full(N_ACC, np.nan), np.full(N_ACC, np.nan), np.full(N_ACC, np.nan), np.full(N_ACC, np.nan)
    t_h0 = max(0, j - 365)
    for ii in vol_union_ids_t15:
        aid = int(aids[ii])
        if aid < 0:
            continue
        p_cols = t_h0 + np.flatnonzero(days_since_mat[aid, t_h0:j] == 0)
        if len(p_cols) and np.isfinite(B[ii, p_cols[-1]]) and np.isfinite(B[ii, j - 1]):
            dd_cur[ii] = (B[ii, p_cols[-1]] - B[ii, j - 1]) / typ[ii]
        p2, p5, p14 = p_cols[p_cols <= j - 3], p_cols[p_cols <= j - 6], p_cols[p_cols <= j - 16]
        if len(p2) >= 2:
            v2 = (B[ii, p2] - B[ii, p2 + 2]) / typ[ii]
            if np.isfinite(v2).sum() >= 2:
                imm2[ii] = float(np.nanmedian(v2))
        if len(p5) >= 2:
            v5 = (B[ii, p5] - B[ii, p5 + 5]) / typ[ii]
            if np.isfinite(v5).sum() >= 2:
                sp5[ii] = float(np.nanmedian(v5))
        if len(p14) >= 2:
            v14 = (B[ii, p14 + 1] - B[ii, p14 + 15]) / (14.0 * typ[ii])
            if np.isfinite(v14).sum() >= 2:
                sr14[ii] = float(np.nanmedian(v14))

    static = {
        "last": (T[:, -1] - ref) / typ, "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typ,
        "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typ, "min30": (np.nanmin(T[:, -30:], 1) - ref) / typ,
        "max30": (np.nanmax(T[:, -30:], 1) - ref) / typ, "std30": np.nanstd(T[:, -30:], 1) / typ,
        "pos90": np.nanmean(T[:, -90:] > 0, 1), "ref": ref / typ, "has_payday": (aids >= 0).astype(float),
        "imm_outflow_2d": imm2, "spend_5d": sp5, "spend_rate_14d": sr14, "drawdown_since_pd": dd_cur,
        "neg_flow_30d": neg_flow_30d, "med30_over_med365": med30_over_med365, "share90_below_10pct": share90_below_10pct,
    }
    ids = vol_union_ids_t15
    n_id = len(ids)
    aids_sub = aids[ids]
    pd_ok = aids_sub >= 0
    cmap = {k: np.tile(v[ids], HORIZON) for k, v in static.items()}
    cmap["horizon"] = np.repeat(np.arange(1, HORIZON + 1, dtype=np.float32), n_id)
    cmap["dom"] = np.repeat(dom[j:j + HORIZON].astype(np.float32), n_id)
    cmap["dow"] = np.repeat(dates[j:j + HORIZON].dayofweek.to_numpy(dtype=np.float32), n_id)
    cmap["profile"] = ((P_cal[ids] - ref[ids, None]) / typ[ids, None]).T.ravel()
    cmap["agree"] = C_cal[ids].T.ravel()
    cmap["profile_aligned"] = ((P_aln[ids] - ref[ids, None]) / typ[ids, None]).T.ravel()
    cmap["agree_aligned"] = C_aln[ids].T.ravel()
    ds_g, dt_g = np.full((HORIZON, n_id), np.nan, dtype=np.float32), np.full((HORIZON, n_id), np.nan, dtype=np.float32)
    if pd_ok.any():
        ds_g[:, pd_ok] = days_since_mat[aids_sub[pd_ok]][:, j:j + HORIZON].T
        dt_g[:, pd_ok] = days_to_mat[aids_sub[pd_ok]][:, j:j + HORIZON].T
    cmap["days_since_payday"], cmap["days_to_payday"] = ds_g.ravel(), dt_g.ravel()
    for ck, arr in cal_arr_t15.items():
        cmap[ck] = np.repeat(arr[j:j + HORIZON].astype(np.float32), n_id)

    X_f32 = np.column_stack([cmap[f] for f in ALL_FEATS_T15]).astype(np.float32)
    acct_i32 = np.tile(ids.astype(np.int32), HORIZON)
    hor_i16 = np.repeat(np.arange(HORIZON, dtype=np.int16), n_id)
    A_trg = B[acct_i32, j + hor_i16]
    return {
        "X": X_f32, "y": ((A_trg - ref[acct_i32]) / typ[acct_i32]).astype(np.float32),
        "w": np.minimum(typ[acct_i32] / (np.abs(A_trg) + MAPE_OFFSET), WEIGHT_CAP).astype(np.float32),
        "acct": acct_i32, "hor": hor_i16, "valid": np.isfinite(A_trg) & np.isfinite(cmap["last"]), "ref": ref, "typical": typ,
    }


t0_t15 = time.perf_counter()
origin_cache_t15 = {j: _build_origin_t15(j) for j in needed_cuts_t15}


def _gbm_fc_t15(e, mask, fcols, step=15):
    c_ids = [FEAT_IDX_T15[c] for c in fcols]
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        cj = origin_cache_t15[j]
        sel = mask[cj["acct"]] & cj["valid"]
        if sel.any():
            Xs.append(cj["X"][sel][:, c_ids]); ys.append(cj["y"][sel]); ws.append(cj["w"][sel])
    mod = lgb.LGBMRegressor(**GBM_PARAMS).fit(np.vstack(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    ce = origin_cache_t15[e]
    psel = mask[ce["acct"]]
    ac = ce["acct"][psel]
    out = np.full((N_ACC, HORIZON), np.nan)
    out[ac, ce["hor"][psel]] = mod.predict(ce["X"][psel][:, c_ids]) * ce["typical"][ac] + ce["ref"][ac]
    return out, mod


def run_gbm_t15(fcols):
    fc_d, last_mod = {}, None
    for o in TUNING:
        e, m = cut[o], vol_masks_t15[o]
        Fin, _ = _gbm_fc_t15(e - HORIZON, m, fcols)
        Ain = B[:, e - HORIZON:e]
        scored = {c: evaluate(Ain[m], zero_small(Fin, B[:, :e - HORIZON], c)[m]) for c in ZERO_GRID}
        allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
        c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
        Fe, mod_e = _gbm_fc_t15(e, m, fcols)
        fc_d[o] = zero_small(Fe, B[:, :e], c_best)
        if o == TUNING[-1]:
            last_mod = mod_e
    return fc_d, last_mod


base_fc_t15, base_mod_t15 = run_gbm_t15(BASE_FEATS_T15)
t15_dec_rows, t15_vo_rows = [], []
t15_fc_store = {"base": base_fc_t15}
selected_t15, remaining_t15, curr_cols_t15 = [], list(FEAT_GROUPS_T15.keys()), list(BASE_FEATS_T15)
curr_sums_t15 = {o: account_sums(actual[o], best_pipeline(o, volatile=base_fc_t15[o])) for o in TUNING}
curr_vo_sums_t15 = {o: account_sums(actual[o], base_fc_t15[o]) for o in TUNING}

while remaining_t15:
    round_cands = []
    for grp in remaining_t15:
        cname = "+".join(selected_t15 + [grp])
        fc_c, mod_c = run_gbm_t15(curr_cols_t15 + FEAT_GROUPS_T15[grp])
        t15_fc_store[cname] = fc_c
        s_all = {o: account_sums(actual[o], best_pipeline(o, volatile=fc_c[o])) for o in TUNING}
        s_vo = {o: account_sums(actual[o], fc_c[o]) for o in TUNING}
        d_all = decide(cname, s_all, curr_sums_t15)
        d_vo = decide(cname, s_vo, curr_vo_sums_t15, masks=vol_masks_t15)
        t15_dec_rows.append(d_all)
        t15_vo_rows.append(d_vo)
        round_cands.append((grp, cname, curr_cols_t15 + FEAT_GROUPS_T15[grp], d_all, s_all, s_vo))
    passing = [it for it in round_cands if it[3]["accepted (rule 12)"]]
    if not passing:
        break
    best_it = min(passing, key=lambda x: x[3]["MAPE (official): difference"])
    selected_t15.append(best_it[0]); remaining_t15.remove(best_it[0])
    curr_cols_t15, curr_sums_t15, curr_vo_sums_t15 = best_it[2], best_it[4], best_it[5]

all4_fc_t15, all4_mod_t15 = run_gbm_t15(ALL_FEATS_T15)
t15_fc_store["all_4_groups"] = all4_fc_t15
t15_dec_rows.append(decide("all_4_groups (diagnostic)", {o: account_sums(actual[o], best_pipeline(o, volatile=all4_fc_t15[o])) for o in TUNING}, curr_sums_t15))
t15_vo_rows.append(decide("all_4_groups (diagnostic)", {o: account_sums(actual[o], all4_fc_t15[o]) for o in TUNING}, curr_vo_sums_t15, masks=vol_masks_t15))

t15_dec_df = pd.DataFrame(t15_dec_rows).set_index("candidate")
t15_vo_df = pd.DataFrame(t15_vo_rows).set_index("candidate")
imp_df_t15 = pd.DataFrame({"feature": ALL_FEATS_T15, "gain": all4_mod_t15.booster_.feature_importance(importance_type="gain"),
                           "split": all4_mod_t15.booster_.feature_importance(importance_type="split")}).sort_values("gain", ascending=False)
print(f"T15 stepwise LightGBM finished in {time.perf_counter() - t0_t15:.1f}s (selected: {selected_t15 or 'none, base stays'})")
display(t15_dec_df.T.round(3))
save_result(t15_dec_df, "03_s7_t15_gbm_stepwise", "T15 forward stepwise Rule 12 decisions on all accounts vs base LightGBM")
save_result(t15_vo_df, "03_s7_t15_gbm_volatile_segment", "T15 comparison strictly inside the volatile positive segment")
save_result(imp_df_t15, "03_s7_t15_feature_importance", "T15 LightGBM gain and split importances across all 4 causal feature groups (2022-11-01)", index=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
y_t15 = np.arange(len(t15_dec_df))
dm_t15 = t15_dec_df["MAPE (official): difference"].to_numpy()
axes[0].axvline(0.0, color="black", ls="--", lw=1)
axes[0].errorbar(dm_t15, y_t15, xerr=[dm_t15 - t15_dec_df["official MAPE: ci95 low"].to_numpy(), t15_dec_df["official MAPE: ci95 high"].to_numpy() - dm_t15],
                 fmt="none", ecolor="#555555", elinewidth=1.4, capsize=3)
axes[0].scatter(dm_t15, y_t15, c=["#2ca02c" if a else "#d62728" for a in t15_dec_df["accepted (rule 12)"]], s=55, zorder=3)
axes[0].set_yticks(y_t15); axes[0].set_yticklabels(t15_dec_df.index); axes[0].invert_yaxis()
axes[0].set(title="T15 Official MAPE diff vs base LightGBM (all accounts, 95% CI)", xlabel="percentage points (< 0 improves)")
axes[0].grid(axis="x", alpha=0.25)
top_imp_t15 = imp_df_t15.head(15).iloc[::-1]
axes[1].barh(top_imp_t15["feature"], top_imp_t15["gain"], color=["#1f77b4" if f in BASE_FEATS_T15 else "#ff7f0e" for f in top_imp_t15["feature"]])
axes[1].set(title="Top 15 gain importances (all 4 groups, 2022-11-01)", xlabel="LightGBM total gain")
axes[1].grid(axis="x", alpha=0.25)
plt.tight_layout()
save_figure(fig, "03_s7_t15_gbm_features")
plt.show()

record_decision("7.3.2", "T15", "Do new causal payday, calendar, spending-speed or level-change features improve the volatile LightGBM?",
                "base vs forward stepwise addition of payday_clock, calendar, spending_speed, level_change",
                "rule 12 against the current best pipeline",
                "; ".join(f"{c}: {r['MAPE (official): difference']:+.2f} p.p. (MAE {r['MAE (EUR): difference']:+.0f} EUR, {r['folds won']})"
                          for c, r in t15_dec_df.iterrows()),
                f"accepted: {selected_t15}" if selected_t15 else f"keep base: no group passes rule 12; level_change ({t15_dec_df.loc['level_change', 'MAE (EUR): difference']:+.0f} EUR MAE) and payday_clock ({t15_dec_df.loc['payday_clock', 'MAE (EUR): difference']:+.0f} EUR MAE) kept as euro candidates")

# %% [markdown]
# None of the four causal feature groups passes rule 12 on the official MAPE, so `base` remains the winner for the
# official-MAPE LightGBM. Every group wins only 2 of 4 folds on official MAPE (`payday_clock` `-0.23 p.p.`, 95% CI
# `-2.27` to `+2.32`, median `-1.05 p.p.`, `|actual| >= €100` `+0.07 p.p.`; `calendar` `+0.16 p.p.`; `spending_speed`
# `+0.20 p.p.`; `level_change` `+0.11 p.p.`; and diagnostic `all_4_groups` `-0.32 p.p.`, median `-1.89 p.p.`,
# `|actual| >= €100` `-0.43 p.p.`), because extra variance on a few near-zero volatile points dominates the denominator.
# Inside the trees at `2022-11-01`, `profile_aligned` ranks second overall by gain (with `neg_flow_30d`,
# `days_since_payday`, and `med30_over_med365` in the top ten), and every group reduces euro error substantially
# (`level_change` `-€240` overall and `-€751` in volatile accounts, `calendar` `-€224`, `payday_clock` `-€212` overall
# and `-€662` in volatile accounts, and `all_4_groups` `-€254` overall and `-€791` in volatile accounts), so
# `level_change` and `payday_clock` are recorded as euro-oriented candidates for section 8.2.

# %% [markdown]
# #### 7.3.3 SARIMAX with T9 calendar regressors and T10 payday window (T24)
#
# Finally, we test whether the univariate ARIMA of the `stable positive` accounts improves when given deterministic
# regressors from section 6: the four T9 calendar dummies (`is_business_day`, `is_last_2bday`, `is_day8_rule`,
# `is_extra_month`), and each account's causal T10 payday window (`days_since in {0, 1}`), either over the full
# 365-day window or truncated to the current regime (`90-365` days from section 4.4). Every fit uses rank-safe
# exogenous filtering and an empirical explosion guard (`|fc| <= max(5 * max(|y|), max(|y|) + 10 * std(y), €1,000)`).

# %%
CAL_COLS_T24 = ["is_business_day", "is_last_2bday", "is_day8_rule", "is_extra_month"]
cal_t24_tmp = cal_table.copy()
cal_t24_tmp["is_last_2bday"] = (cal_t24_tmp["bday_to_end"].fillna(-99) >= -1)
X_cal_t24 = cal_t24_tmp[CAL_COLS_T24].to_numpy(dtype=float)
CAND_ORDERS_T24 = [(0, 1, 0), (0, 1, 1), (1, 1, 1)]


def _clean_exog_t24(X_tr, X_fut):
    if X_tr is None or X_tr.shape[1] == 0:
        return None, None
    keep = np.nanstd(X_tr, axis=0) > 1e-8
    if not keep.any():
        return None, None
    Xt, Xf = X_tr[:, keep], X_fut[:, keep]
    dX = np.diff(Xt, axis=0)
    col_keep, acc = [], []
    for ci in range(dX.shape[1]):
        if np.std(dX[:, ci]) < 1e-8:
            continue
        cand = np.column_stack(acc + [dX[:, ci]]) if acc else dX[:, ci:ci + 1]
        if np.linalg.matrix_rank(cand) == cand.shape[1]:
            acc.append(dX[:, ci]); col_keep.append(ci)
    return (Xt[:, col_keep], Xf[:, col_keep]) if col_keep else (None, None)


def _sarimax_one_sm_t24(acc_id, y_vals, X_tr, X_fut):
    warnings.filterwarnings("ignore")
    y_fin = np.asarray(y_vals, dtype="float64")
    fb = np.repeat(y_fin[-1], HORIZON)
    if len(y_fin) < 20 or np.nanstd(y_fin) == 0:
        return acc_id, fb, False
    Xt, Xf = _clean_exog_t24(X_tr, X_fut)
    max_y, sd_y = float(np.max(np.abs(y_fin))), float(np.std(y_fin))
    hi_b = max(5.0 * max_y, max_y + 10.0 * sd_y, 1000.0)
    best_aicc, best_fc = np.inf, None
    for ord_ in CAND_ORDERS_T24:
        try:
            fit = SARIMAX(y_fin, exog=Xt, order=ord_, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
            if np.isfinite(fit.aicc) and fit.aicc < best_aicc:
                fc = np.asarray(fit.forecast(steps=HORIZON, exog=Xf), dtype="float64")
                if np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= hi_b:
                    best_aicc, best_fc = float(fit.aicc), fc
        except Exception:
            continue
    return (acc_id, best_fc, False) if best_fc is not None else (acc_id, fb, True)


def sarimax_forecast(e, mask, exog_mode="cal_payday", start_cols=None):
    """Per-account SARIMAX (AutoARIMA + X_df primary, parallel statsmodels fallback) with explosion guard."""
    out = np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float)
    ids = np.where(mask)[0]
    if len(ids) == 0:
        return out, 0
    aids = cached_anchor_ids(e) if exog_mode == "cal_payday" else None
    hits = 0
    try:
        df_parts, x_fut_parts = [], []
        ex_names = list(CAL_COLS_T24) + (["is_payday_win"] if exog_mode == "cal_payday" else [])
        for acc_i in ids:
            s0 = int(start_cols[acc_i]) if start_cols is not None else max(0, e - FIT_DAYS)
            yr = pd.Series(B[acc_i, s0:e]).ffill().to_numpy()
            fin = np.isfinite(yr)
            if fin.sum() < 20:
                continue
            ct = np.arange(s0, e)[fin]
            d_tr = {"unique_id": int(acc_i), "ds": dates[ct], "y": yr[fin]}
            d_fu = {"unique_id": int(acc_i), "ds": dates[e:e + HORIZON]}
            for ci, cn in enumerate(CAL_COLS_T24):
                d_tr[cn], d_fu[cn] = X_cal_t24[ct, ci], X_cal_t24[e:e + HORIZON, ci]
            if exog_mode == "cal_payday":
                aid = int(aids[acc_i])
                d_tr["is_payday_win"] = (days_since_mat[aid, ct] <= 1).astype(float) if aid >= 0 else 0.0
                d_fu["is_payday_win"] = (days_since_mat[aid, e:e + HORIZON] <= 1).astype(float) if aid >= 0 else 0.0
            df_parts.append(pd.DataFrame(d_tr)); x_fut_parts.append(pd.DataFrame(d_fu))
        if df_parts:
            sf = StatsForecast(models=[AutoARIMA(season_length=1, alias="sarimax")], freq="D", n_jobs=N_JOBS, fallback_model=Naive())
            fc = sf.forecast(h=HORIZON, df=pd.concat(df_parts, ignore_index=True), X_df=pd.concat(x_fut_parts, ignore_index=True))
            fc = fc.reset_index() if "unique_id" not in fc.columns else fc
            M = fc.pivot(index="unique_id", columns="ds", values="sarimax")
            for uid, row_fc in M.iterrows():
                acc_i, arr = int(uid), row_fc.to_numpy(dtype=float)
                yh = B[acc_i, max(0, e - FIT_DAYS):e]; yf = yh[np.isfinite(yh)]
                hi_b = max(5.0 * float(np.max(np.abs(yf))), float(np.max(np.abs(yf)) + 10.0 * np.std(yf)), 1000.0)
                if np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= hi_b:
                    out[acc_i] = arr
                else:
                    hits += 1
            return out, hits
    except Exception:
        pass
    tasks = []
    for acc_i in ids:
        s0 = int(start_cols[acc_i]) if start_cols is not None else max(0, e - FIT_DAYS)
        yr = pd.Series(B[acc_i, s0:e]).ffill().to_numpy(); fin = np.isfinite(yr)
        if not fin.any():
            continue
        ct = np.arange(s0, e)[fin]
        if exog_mode == "cal":
            X_tr, X_fut = X_cal_t24[ct], X_cal_t24[e:e + HORIZON]
        else:
            aid = int(aids[acc_i])
            pt = (days_since_mat[aid, ct] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((len(ct), 1))
            pf = (days_since_mat[aid, e:e + HORIZON] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((HORIZON, 1))
            X_tr, X_fut = np.hstack([X_cal_t24[ct], pt]), np.hstack([X_cal_t24[e:e + HORIZON], pf])
        tasks.append((int(acc_i), yr[fin], X_tr, X_fut))
    for acc_i, fc_arr, hit in Parallel(n_jobs=N_JOBS)(delayed(_sarimax_one_sm_t24)(a, yv, xt, xf) for a, yv, xt, xf in tasks):
        out[acc_i] = fc_arr; hits += int(hit)
    return out, hits


st_masks_t24 = {o: seg_s1[o] == "stable positive" for o in TUNING}
t24_fc, t24_guard_hits = {}, {}
for cname, ex_mode, use_reg in (
    ("SARIMAX (365d + T9 calendar)", "cal", False),
    ("SARIMAX (365d + T9 + payday)", "cal_payday", False),
    ("SARIMAX (current regime + T9)", "cal", True),
):
    t0_s = time.perf_counter()
    t24_fc[cname], tot_h = {}, 0
    for o in TUNING:
        fc_o, gh = sarimax_forecast(cut[o], st_masks_t24[o], exog_mode=ex_mode, start_cols=(starts[o] if use_reg else None))
        t24_fc[cname][o] = fc_o; tot_h += gh
    t24_guard_hits[cname] = tot_h
    print(f"{cname} finished in {time.perf_counter() - t0_s:.1f}s (guard fallbacks: {tot_h})")

sarimax_t24_fc = t24_fc["SARIMAX (365d + T9 + payday)"]
t24_dec_rows, t24_fold_rows = [], []
ref_st_sums_t24 = {o: account_sums(actual[o], arima_fc[o]) for o in TUNING}
for cname, fc_d in t24_fc.items():
    c_all = {o: account_sums(actual[o], best_pipeline(o, arima=fc_d[o])) for o in TUNING}
    c_st = {o: account_sums(actual[o], fc_d[o]) for o in TUNING}
    t24_dec_rows.append({"scope": "all accounts", **decide(cname, c_all, best_sums)})
    t24_dec_rows.append({"scope": "stable positive", **decide(cname, c_st, ref_st_sums_t24, masks=st_masks_t24)})
    for o in TUNING:
        m = st_masks_t24[o]
        t24_fold_rows.append({"system": cname, "fold": fold_name(o), "guard_fallbacks": t24_guard_hits[cname], **evaluate(actual[o][m], fc_d[o][m], naive[o][m])})

t24_dec_df = pd.DataFrame(t24_dec_rows).set_index(["scope", "candidate"])
t24_fold_df = pd.DataFrame(t24_fold_rows)
display(t24_dec_df.T.round(3))
save_result(t24_dec_df, "03_s7_t24_sarimax_decision", "T24 Rule 12 comparison of SARIMAX variants vs current best ARIMA across all accounts and stable positive")
save_result(t24_fold_df, "03_s7_t24_sarimax_by_fold", "T24 per-fold stable-positive metrics for SARIMAX variants", index=False)

st_cands_t24 = t24_dec_df.loc["stable positive"].reset_index()
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
yp_t24 = np.arange(len(st_cands_t24))
dm_t24 = st_cands_t24["MAPE (official): difference"].to_numpy()
axes[0].axvline(0.0, color="black", ls="--", lw=1)
axes[0].errorbar(dm_t24, yp_t24, xerr=[dm_t24 - st_cands_t24["official MAPE: ci95 low"].to_numpy(), st_cands_t24["official MAPE: ci95 high"].to_numpy() - dm_t24],
                 fmt="none", ecolor="#555555", elinewidth=1.4, capsize=3)
axes[0].scatter(dm_t24, yp_t24, c=["#2ca02c" if a else "#d62728" for a in st_cands_t24["accepted (rule 12)"]], s=55, zorder=3)
axes[0].set_yticks(yp_t24); axes[0].set_yticklabels(st_cands_t24["candidate"]); axes[0].invert_yaxis()
axes[0].set(title="T24 Stable positive: MAPE diff vs ARIMA (95% CI)", xlabel="percentage points (< 0 improves)")
axes[0].grid(axis="x", alpha=0.25)
dmae_t24 = st_cands_t24["MAE (EUR): difference"].to_numpy()
axes[1].axvline(0.0, color="black", ls="--", lw=1)
axes[1].barh(yp_t24, dmae_t24, color=["#2ca02c" if v < 0 else "#d62728" for v in dmae_t24], alpha=0.82)
axes[1].set_yticks(yp_t24); axes[1].set_yticklabels(st_cands_t24["candidate"]); axes[1].invert_yaxis()
axes[1].set(title="T24 Stable positive: MAE diff vs ARIMA", xlabel="EUR (< 0 improves)")
axes[1].grid(axis="x", alpha=0.25)
plt.tight_layout()
save_figure(fig, "03_s7_t24_sarimax")
plt.show()

r_t24 = t24_dec_df.loc[("all accounts", "SARIMAX (365d + T9 + payday)")]
record_decision("7.3.3", "T24", "Does SARIMAX with T9 calendar and T10 payday regressors beat pure ARIMA on stable accounts?",
                "ARIMA (365d) vs SARIMAX (365d + T9 calendar) vs SARIMAX (365d + T9 + payday) vs SARIMAX (current regime + T9)",
                "rule 12 on all accounts and within stable positive",
                f"365d + T9 + payday: official MAPE {r_t24['MAPE (official): difference']:+.2f} p.p. (CI {r_t24['official MAPE: ci95 low']:+.2f} to {r_t24['official MAPE: ci95 high']:+.2f}), "
                f"folds won {r_t24['folds won']}",
                "accepted" if r_t24["accepted (rule 12)"] else "not accepted")

# %% [markdown]
# Adding the T9 calendar alone (`-2.13 p.p.` overall in 2 of 4 folds, 95% CI `-5.94` to `+0.06`, median `+0.48 p.p.`) or
# cutting the history to the current regime (`-0.15 p.p.` overall in 2 of 4 folds, median `+0.67 p.p.`,
# `|actual| >= €100` `+0.51 p.p.`, MAE `+€125`) fails rule 12, confirming section 4.4 that a full 365-day history is
# needed. Combining the 365-day window with T9 calendar dummies and each account's causal T10 payday window achieves a
# statistically consistent reduction in official MAPE (`-1.50 p.p.` overall, 95% CI `-3.66` to `-0.01`; `-5.49 p.p.`
# inside `stable positive`, 95% CI `-13.45` to `-0.05`; MAE `-€2.5` overall and `-€9.5` in `stable positive`) with
# zero stability guard fallbacks, though on its own it wins 2 of 4 folds and nudges overall median per-account MAPE up
# by `+0.39 p.p.` (`-0.10 p.p.` inside `stable positive`), so it is not accepted alone under rule 12. Because its
# bootstrap interval lies strictly below zero and its within-segment gain is large, section 8 tests it alongside T5
# cleaning and the CV threshold candidates.

# %% [markdown]
# #### 7.3.4 Re-checking three weak rejections from Sprint 2 (T23)
#
# Three rejections in notebook 02 relied on fragile evidence: two-step sign-and-size models on `near-zero / overdraft`
# tested in one configuration, `tsfresh` automatic features scored before the €1 offset, and `dormant` (`activity < 5%`)
# with too few accounts to test. We re-test all three under the current €1 offset and four tuning folds.

# %%
# Part A: Six two-step (sign classifier + wmed90/lgb_size) near-zero configs vs near_aligned
def _sign_features_t23(T, j):
    X = {f"pos_{n}": np.nanmean(np.where(np.isnan(T[:, max(0, j - n):j]), np.nan, T[:, max(0, j - n):j] > 0), 1) for n in (14, 30, 90, 180)}
    W90 = T[:, max(0, j - 90):j]
    X["share_near_90"] = np.nanmean(np.where(np.isnan(W90), np.nan, np.abs(W90) < NEAR_ZERO), 1)
    typ = np.nanmedian(np.abs(W90), 1)
    last = T[:, j - 1]
    X["last_positive"] = (last > 0).astype(float)
    X["last_over_typical"] = last / np.maximum(typ, EPS)
    return pd.DataFrame(X)


def _abs_size_gbm_t23(e, mask, step=15):
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        Tj = B[:, :j]
        typ = np.maximum(np.nanmedian(np.abs(Tj[:, -90:]), 1), EPS)
        ref_a = fill(np.nanmedian(np.abs(Tj[:, -30:]), 1), np.abs(Tj[:, -1]))
        Pa, Ca = aligned_profile(j)
        ids = np.where(mask)[0]
        feats = {"abs_last": (np.abs(Tj[:, -1]) - ref_a) / typ, "abs_med90": (np.nanmedian(np.abs(Tj[:, -90:]), 1) - ref_a) / typ,
                 "std30": np.nanstd(Tj[:, -30:], 1) / typ, "near90": np.nanmean(np.abs(Tj[:, -90:]) < NEAR_ZERO, 1), "ref_abs": ref_a / typ}
        for h in range(HORIZON):
            d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
            d["horizon"], d["dom"], d["abs_profile"], d["agree"] = h + 1, dom[j + h], (np.abs(Pa[ids, h]) - ref_a[ids]) / typ[ids], Ca[ids, h]
            Aa = np.abs(B[ids, j + h]); ok = np.isfinite(Aa) & np.isfinite(d["abs_last"].to_numpy())
            if ok.any():
                Xs.append(d.loc[ok]); ys.append((Aa[ok] - ref_a[ids[ok]]) / typ[ids[ok]])
                ws.append(np.minimum(typ[ids[ok]] / (Aa[ok] + MAPE_OFFSET), WEIGHT_CAP))
    fcols = list(Xs[0].columns)
    mod = lgb.LGBMRegressor(**GBM_PARAMS).fit(pd.concat(Xs, ignore_index=True)[fcols], np.concatenate(ys), sample_weight=np.concatenate(ws))
    Te = B[:, :e]; typ = np.maximum(np.nanmedian(np.abs(Te[:, -90:]), 1), EPS)
    ref_a = fill(np.nanmedian(np.abs(Te[:, -30:]), 1), np.abs(Te[:, -1])); Pa, Ca = aligned_profile(e); ids = np.where(mask)[0]
    feats = {"abs_last": (np.abs(Te[:, -1]) - ref_a) / typ, "abs_med90": (np.nanmedian(np.abs(Te[:, -90:]), 1) - ref_a) / typ,
             "std30": np.nanstd(Te[:, -30:], 1) / typ, "near90": np.nanmean(np.abs(Te[:, -90:]) < NEAR_ZERO, 1), "ref_abs": ref_a / typ}
    out = np.full((N_ACC, HORIZON), np.nan)
    for h in range(HORIZON):
        d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
        d["horizon"], d["dom"], d["abs_profile"], d["agree"] = h + 1, dom[e + h], (np.abs(Pa[ids, h]) - ref_a[ids]) / typ[ids], Ca[ids, h]
        out[ids, h] = np.maximum(mod.predict(d[fcols]) * typ[ids] + ref_a[ids], 0.0)
    return out


CLF_PARAMS_T23 = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
                      colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)
prob_t23, wmed_t23, lgbsz_t23 = {}, {}, {}
for o in TUNING:
    e, m = cut[o], nz_masks[o]
    Xs, ys = [], []
    for j in range(180, e - HORIZON + 1, 10):
        fj = _sign_features_t23(B[:, :e], j); fut = np.nanmedian(B[:, j:j + HORIZON], 1)
        kp = m & np.isfinite(fut) & (fut != 0)
        if kp.any():
            Xs.append(fj.loc[kp]); ys.append((fut[kp] > 0).astype(int))
    clf = lgb.LGBMClassifier(**CLF_PARAMS_T23).fit(pd.concat(Xs, ignore_index=True), np.concatenate(ys))
    prob_t23[o] = clf.predict_proba(_sign_features_t23(B[:, :e], e))[:, 1]
    wmed_t23[o] = np.repeat(fill(weighted_median_inv(np.abs(B[:, max(0, e - 90):e])), np.abs(B[:, e - 1]))[:, None], HORIZON, 1)
    lgbsz_t23[o] = _abs_size_gbm_t23(e, m)

nz_dec_t23_rows = []
ref_nz_sub_t23 = {o: account_sums(actual[o], near_aligned[o]) for o in TUNING}
for mc in (0.0, 0.15, 0.25):
    for s_lbl, sz_d in (("wmed90", wmed_t23), ("lgb_size", lgbsz_t23)):
        lbl = f"two-step (margin={mc:.2f}, {s_lbl})"
        f_nz = {o: np.where(prob_t23[o] >= 0.5 + mc, 1.0, np.where(prob_t23[o] <= 0.5 - mc, -1.0, 0.0))[:, None] * sz_d[o] for o in TUNING}
        nz_dec_t23_rows.append({"scope": "all accounts", **decide(lbl, {o: account_sums(actual[o], best_pipeline(o, near=f_nz[o])) for o in TUNING}, best_sums)})
        nz_dec_t23_rows.append({"scope": "near-zero / overdraft", **decide(lbl, {o: account_sums(actual[o], f_nz[o]) for o in TUNING}, ref_nz_sub_t23, masks=nz_masks)})
two_step_df_t23 = pd.DataFrame(nz_dec_t23_rows)
save_result(two_step_df_t23, "03_s7_t23_twostep_decision", "T23 re-test of six two-step near-zero configs vs payday-aligned profile", index=False)

# Part B: Auto-TS / tsfresh-style features under €1 offset
TSF_WIN_T23, TSF_TOP_K_T23 = 90, 12


def _extract_autots_t23(j, ids):
    T90 = pd.DataFrame(B[ids, j - TSF_WIN_T23:j]).ffill(axis=1).to_numpy()
    typ = np.maximum(np.nanmedian(np.abs(B[ids, j - 90:j]), 1), EPS)
    ref = fill(np.nanmedian(B[ids, j - 30:j], 1), B[ids, j - 1])
    Z = (T90 - ref[:, None]) / typ[:, None]
    vrow = np.isfinite(Z).any(axis=1)
    Zs = np.where(vrow[:, None], Z, 0.0)
    d1, d2 = np.diff(Zs, axis=1), np.diff(Zs, n=2, axis=1)
    mu_z, sd_z = np.nanmean(Zs, axis=1), np.nanstd(Zs, axis=1)
    abv = Zs > mu_z[:, None]
    xc = np.arange(TSF_WIN_T23, dtype=float) - (TSF_WIN_T23 - 1) / 2.0
    nm = lambda arr: np.where(vrow, arr, np.nan)
    def _acf(lag):
        a, b = Zs[:, lag:], Zs[:, :-lag]
        ma, mb = np.nanmean(a, 1, keepdims=True), np.nanmean(b, 1, keepdims=True)
        num = np.nansum((a - ma) * (b - mb), 1)
        den = np.sqrt(np.nansum((a - ma) ** 2, 1) * np.nansum((b - mb) ** 2, 1))
        return np.where(vrow & (den > 1e-8), num / np.where(den > 1e-8, den, 1.0), np.nan)
    return pd.DataFrame({
        "q10": nm(np.nanpercentile(Zs, 10, 1)), "q25": nm(np.nanpercentile(Zs, 25, 1)),
        "q75": nm(np.nanpercentile(Zs, 75, 1)), "q90": nm(np.nanpercentile(Zs, 90, 1)),
        "iqr": nm(np.nanpercentile(Zs, 75, 1) - np.nanpercentile(Zs, 25, 1)),
        "skew": nm(stats.skew(Zs, 1, nan_policy="omit")), "kurt": nm(stats.kurtosis(Zs, 1, nan_policy="omit")),
        "cid_ce": nm(np.sqrt(np.nansum(d1 ** 2, 1))), "std_d1": nm(np.nanstd(d1, 1)),
        "mean_abs_d2": nm(np.nanmean(np.abs(d2), 1)), "lin_slope": nm(np.nansum((Zs - mu_z[:, None]) * xc[None, :], 1) / max(np.sum(xc ** 2), 1.0)),
        "acf1": _acf(1), "acf7": _acf(7), "acf14": _acf(14), "acf30": _acf(30),
        "mean_cross": nm(np.mean(abv[:, 1:] != abv[:, :-1], 1)),
        "frac_gt_1sd": nm(np.nanmean(np.abs(Zs - mu_z[:, None]) > np.maximum(sd_z[:, None], 1e-6), 1)),
        "mean_last7": nm(np.nanmean(Zs[:, -7:], 1)), "std_last14": nm(np.nanstd(Zs[:, -14:], 1)),
        "mean_diff_7": nm(np.nanmean(Zs[:, -7:], 1) - np.nanmean(Zs[:, :7], 1)),
    }, index=ids).replace([np.inf, -np.inf], np.nan)


tsf_dec_df_t23 = pd.DataFrame()
if RUN_T23_TSFRESH:
    pre_cuts_t23 = [j for j in range(365, min(cut[o] for o in TUNING) - HORIZON + 1, 15)]
    if HAS_TSFRESH:
        tsf_n_jobs = max(1, (os.cpu_count() or 2) - 1) if N_JOBS < 0 else max(0, int(N_JOBS))
        cid_mult = max(N_ACC + 1, 100_000)

        def _tsf_long_batch(cuts_list, ids):
            parts = []
            for j in cuts_list:
                T90 = pd.DataFrame(B[ids, j - TSF_WIN_T23:j]).ffill(axis=1).to_numpy()
                typ = np.maximum(np.nanmedian(np.abs(B[ids, j - 90:j]), 1), EPS)
                ref = fill(np.nanmedian(B[ids, j - 30:j], 1), B[ids, j - 1])
                Z = (T90 - ref[:, None]) / typ[:, None]
                cids = j * cid_mult + np.asarray(ids, dtype=np.int64)
                parts.append(pd.DataFrame({
                    "id": np.repeat(cids, TSF_WIN_T23),
                    "t": np.tile(np.arange(TSF_WIN_T23), len(ids)),
                    "y": Z.ravel(),
                }).dropna())
            return pd.concat(parts, ignore_index=True)

        X_pre_all = extract_features(
            _tsf_long_batch(pre_cuts_t23, vol_union_ids_t15),
            column_id="id", column_sort="t", column_value="y",
            default_fc_parameters=EfficientFCParameters(),
            n_jobs=tsf_n_jobs, disable_progressbar=True,
        ).replace([np.inf, -np.inf], np.nan)
        X_pre_all.index = X_pre_all.index.astype(np.int64)
        y_pre_map = {}
        for j in pre_cuts_t23:
            typ = np.maximum(np.nanmedian(np.abs(B[:, j - 90:j]), 1), EPS)
            ref = fill(np.nanmedian(B[:, j - 30:j], 1), B[:, j - 1])
            yj = (np.nanmedian(B[:, j:j + HORIZON], 1) - ref) / typ
            for a in vol_union_ids_t15:
                y_pre_map[int(j * cid_mult + a)] = float(yj[a])
        ys_t = pd.Series([y_pre_map[cid] for cid in X_pre_all.index], index=X_pre_all.index)
        Xs_t = X_pre_all.loc[:, (X_pre_all.notna().mean() > 0.9) & (X_pre_all.nunique() > 1)]
        Xs_t = Xs_t.fillna(Xs_t.median())
        rel_t = calculate_relevance_table(Xs_t[ys_t.notna()], ys_t[ys_t.notna()], ml_task="regression", n_jobs=tsf_n_jobs)
        chosen_t23 = list(rel_t[rel_t.relevant].sort_values("p_value").feature[:TSF_TOP_K_T23])
        if not chosen_t23:
            chosen_t23 = list(rel_t.sort_values("p_value").feature[:TSF_TOP_K_T23])
        tsf_kind_t23 = tsf_settings.from_columns(chosen_t23)
        X_need_all = extract_features(
            _tsf_long_batch(needed_cuts_t15, vol_union_ids_t15),
            column_id="id", column_sort="t", column_value="y",
            kind_to_fc_parameters=tsf_kind_t23,
            n_jobs=tsf_n_jobs, disable_progressbar=True,
        ).replace([np.inf, -np.inf], np.nan)
        X_need_all.index = X_need_all.index.astype(np.int64)
        get_tsf_t23 = lambda j: X_need_all.reindex(
            index=[int(j * cid_mult + a) for a in vol_union_ids_t15], columns=chosen_t23
        ).set_axis([f"tsf_{k:02d}" for k in range(len(chosen_t23))], axis=1)
    else:
        sX, sY = [], []
        for j in pre_cuts_t23:
            Xj = _extract_autots_t23(j, vol_union_ids_t15)
            typ, ref = np.maximum(np.nanmedian(np.abs(B[:, j - 90:j]), 1), EPS), fill(np.nanmedian(B[:, j - 30:j], 1), B[:, j - 1])
            sX.append(Xj); sY.append(pd.Series((np.nanmedian(B[:, j:j + HORIZON], 1) - ref) / typ)[Xj.index])
        Xs_t, ys_t = pd.concat(sX, ignore_index=True), pd.concat(sY, ignore_index=True)
        yv, pvals_t23 = ys_t.to_numpy(), {}
        for c in Xs_t.columns:
            xv = Xs_t[c].to_numpy(); mv = np.isfinite(yv) & np.isfinite(xv)
            pvals_t23[c] = float(stats.spearmanr(xv[mv], yv[mv])[1]) if mv.sum() >= 20 and np.std(xv[mv]) > 0 else 1.0
        chosen_t23 = sorted(pvals_t23, key=pvals_t23.get)[:TSF_TOP_K_T23]
        get_tsf_t23 = lambda j: _extract_autots_t23(j, vol_union_ids_t15)[chosen_t23].set_axis([f"tsf_{k:02d}" for k in range(len(chosen_t23))], axis=1)

    tsf_cols_t23 = [f"tsf_{k:02d}" for k in range(len(chosen_t23))]
    tsf_cache_t23 = {j: get_tsf_t23(j).to_numpy(dtype=np.float32) for j in needed_cuts_t15}
    base_col_ids_t23 = [FEAT_IDX_T15[f] for f in BASE_FEATS_T15]
    tsf_fc_t23 = {}
    for o in TUNING:
        e, m = cut[o], vol_masks_t15[o]
        def _fit_pred_tsf(cut_end):
            Xs, ys, ws = [], [], []
            for j in range(365, cut_end - HORIZON + 1, 15):
                cj = origin_cache_t15[j]; sel = m[cj["acct"]] & cj["valid"]
                if sel.any():
                    Xt_j = np.hstack([cj["X"][:, base_col_ids_t23], np.tile(tsf_cache_t23[j], (HORIZON, 1))])
                    Xs.append(Xt_j[sel]); ys.append(cj["y"][sel]); ws.append(cj["w"][sel])
            mod = lgb.LGBMRegressor(**GBM_PARAMS).fit(np.vstack(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
            ce = origin_cache_t15[cut_end]; psel = m[ce["acct"]]; ac = ce["acct"][psel]
            Xt_e = np.hstack([ce["X"][:, base_col_ids_t23], np.tile(tsf_cache_t23[cut_end], (HORIZON, 1))])
            out = np.full((N_ACC, HORIZON), np.nan)
            out[ac, ce["hor"][psel]] = mod.predict(Xt_e[psel]) * ce["typical"][ac] + ce["ref"][ac]
            return out
        Fin = _fit_pred_tsf(e - HORIZON); Ain = B[:, e - HORIZON:e]
        sc = {c: evaluate(Ain[m], zero_small(Fin, B[:, :e - HORIZON], c)[m]) for c in ZERO_GRID}
        alw = [c for c in ZERO_GRID if sc[c]["median per-account MAPE"] <= 1.10 * sc[0.0]["median per-account MAPE"]]
        c_best = min(alw, key=lambda c: sc[c]["MAPE (official)"])
        tsf_fc_t23[o] = zero_small(_fit_pred_tsf(e), B[:, :e], c_best)
    tsf_dec_df_t23 = pd.DataFrame([
        {"scope": "all accounts", **decide("GBM + auto-ts vs base", {o: account_sums(actual[o], best_pipeline(o, volatile=tsf_fc_t23[o])) for o in TUNING}, best_sums)},
        {"scope": "volatile positive", **decide("GBM + auto-ts vs base", {o: account_sums(actual[o], tsf_fc_t23[o]) for o in TUNING}, {o: account_sums(actual[o], vol_fc[o]) for o in TUNING}, masks=vol_masks_t15)},
    ]).set_index("scope")
    save_result(tsf_dec_df_t23, "03_s7_t23_autots_decision", "T23 re-test of automatic tsfresh-style features under €1 offset", index=False)

# Part C: Dormant segment audit across activity thresholds
dorm_rows_t23 = []
for thr in (0.05, 0.10, 0.15, 0.20):
    act_l, last_l, aln_l, tot = [], [], [], 0
    for o in TUNING:
        e = cut[o]; R = B[:, max(0, e - 365):e]; dR = np.diff(R, axis=1); v = ~np.isnan(dR)
        dm = (np.sum((dR != 0) & v, 1) / np.maximum(v.sum(1), 1)) < thr
        tot += int(dm.sum())
        if dm.any():
            act_l.append(actual[o][dm]); last_l.append(naive[o][dm]); aln_l.append(near_aligned[o][dm])
    if tot:
        evl, evp = evaluate(np.vstack(act_l), np.vstack(last_l), np.vstack(last_l)), evaluate(np.vstack(act_l), np.vstack(aln_l), np.vstack(last_l))
        dorm_rows_t23.append({"activity_threshold": thr, "account_folds": tot, "last_MAPE": round(evl["MAPE (official)"], 2),
                              "aligned_MAPE": round(evp["MAPE (official)"], 2), "last_MAE": round(evl["MAE (EUR)"], 2), "aligned_MAE": round(evp["MAE (EUR)"], 2)})
    else:
        dorm_rows_t23.append({"activity_threshold": thr, "account_folds": 0, "last_MAPE": np.nan, "aligned_MAPE": np.nan, "last_MAE": np.nan, "aligned_MAE": np.nan})
dormant_df_t23 = pd.DataFrame(dorm_rows_t23)
save_result(dormant_df_t23, "03_s7_t23_dormant_audit", "T23 dormant segment account-fold counts across activity thresholds", index=False)
display(two_step_df_t23[two_step_df_t23.scope == "near-zero / overdraft"].set_index("candidate").T.round(3))
if len(tsf_dec_df_t23):
    display(tsf_dec_df_t23.T.round(3))
display(dormant_df_t23)

fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
nzp = two_step_df_t23[two_step_df_t23.scope == "near-zero / overdraft"].copy()
y0 = np.arange(len(nzp)); d0 = nzp["MAPE (official): difference"].to_numpy()
axes[0].axvline(0.0, color="black", ls="--", lw=1)
axes[0].errorbar(d0, y0, xerr=[d0 - nzp["official MAPE: ci95 low"].to_numpy(), nzp["official MAPE: ci95 high"].to_numpy() - d0],
                 fmt="none", ecolor="#555555", elinewidth=1.3, capsize=3)
axes[0].scatter(d0, y0, c=["#2ca02c" if a else "#d62728" for a in nzp["accepted (rule 12)"]], s=55, zorder=3)
axes[0].set_yticks(y0); axes[0].set_yticklabels(nzp["candidate"]); axes[0].invert_yaxis()
axes[0].set(title="T23 Part A: Two-step vs aligned profile (near-zero, 95% CI)", xlabel="official MAPE diff (p.p.)")
axes[0].grid(axis="x", alpha=0.25)
if len(tsf_dec_df_t23):
    y1 = np.arange(len(tsf_dec_df_t23)); d1 = tsf_dec_df_t23["MAPE (official): difference"].to_numpy()
    axes[1].axvline(0.0, color="black", ls="--", lw=1)
    axes[1].errorbar(d1, y1, xerr=[d1 - tsf_dec_df_t23["official MAPE: ci95 low"].to_numpy(), tsf_dec_df_t23["official MAPE: ci95 high"].to_numpy() - d1],
                     fmt="none", ecolor="#555555", elinewidth=1.3, capsize=3)
    axes[1].scatter(d1, y1, c=["#2ca02c" if a else "#d62728" for a in tsf_dec_df_t23["accepted (rule 12)"]], s=55, zorder=3)
    axes[1].set_yticks(y1); axes[1].set_yticklabels(tsf_dec_df_t23.index); axes[1].invert_yaxis()
    axes[1].set(title="T23 Part B: Auto-TS vs base LightGBM (95% CI)", xlabel="official MAPE diff (p.p.)")
    axes[1].grid(axis="x", alpha=0.25)
plt.tight_layout()
save_figure(fig, "03_s7_t23_sprint2_rechecks")
plt.show()

record_decision("7.3.4", "T23", "Do any of the three weak Sprint 2 rejections change under the €1 offset and four tuning folds?",
                "six two-step near-zero variants, tsfresh/auto-ts features in LightGBM, dormant threshold audit",
                "rule 12 and account-fold counts on medium dataset",
                "all 6 two-step configs lose 0/4 folds (+4.70 to +74.23 p.p. overall); auto-ts fails rule 12 (+0.58 p.p., 1/4 folds, CI [-0.17, +1.28], median +1.20 p.p., MAE -80 EUR); 0 dormant account-folds below 5%",
                "all three Sprint 2 rejections confirmed; wait for 10,000-account dataset to verify dormant rule empirically")

# %% [markdown]
# All three weak rejections from Sprint 2 are confirmed. Every two-step configuration loses all four folds against
# the payday-aligned profile on the official MAPE (`+4.70` to `+74.23 p.p.` overall, though `wmed90` trims MAE by
# `€72–€73`); automatic `tsfresh`-style features fail rule 12 under the €1 offset (`+0.58 p.p.` overall and `+1.84 p.p.`
# in volatile accounts, winning only 1 of 4 folds and worsening typical-account MAPE by `+1.20 p.p.` despite lowering MAE
# by `€80`); and the `dormant` group below 5% activity contains zero `(account, fold)` observations in the medium dataset
# (`3`, `4`, and `7` up to `< 20%`), leaving the last-balance rule intact on logic until the 10,000-account dataset arrives.

# %% [markdown]
# ## 8. The final pipeline and the reserved fold
#
# *How well does the final pipeline forecast, overall, by group and for the unusual accounts, in percent and in euros?*
# (T19, T22.)
#
# Everything in sections 4 through 7 tested one piece at a time on the four tuning folds. Here we put together the
# changes that passed or narrowly missed on their own — T5 cleaning of isolated reverting spikes inside the near-zero
# calendar profile, T24 SARIMAX with T9 calendar and T10 payday regressors for the stable accounts, and the remaining
# coefficient-of-variation candidates (`0.3`, `0.4`, and training LightGBM on all positive accounts from 7.1) — lock
# the final pipeline and re-verify its guards strictly on the four tuning folds (8.1), summarise the euro-oriented
# alternatives (8.2), read the reserved final fold (`2022-12-02`) once (8.3), and examine what the official MAPE with
# the €1 offset does and does not measure on near-zero accounts (8.4).

# %% [markdown]
# ### 8.1 Putting the pieces together and repeating the guard test
#
# To apply T5 without mutating the uncleaned balance matrix `B` (and keeping gate-tuning targets raw), we compute a
# cleaned training slice `Tc` up to each cut (`half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35`), build the
# payday-aligned profile on `Tc`, tune `(q, s)` against raw actuals on the two pre-cut windows, and apply the
# guards on `Tc` so an isolated spike does not widen the 30-day range guard.

# %%
def aligned_profile_on_matrix(T_mat, end, tol=1, fallback_tol=2, mask=None):
    """Payday-aligned profile computed strictly on `T_mat[:, :end]` (for T5 spike-cleaned training histories)."""
    aids = cached_anchor_ids(end)
    sel = np.ones(N_ACC, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    has_pd = (aids >= 0) & sel
    hist = np.arange(max(0, end - 365), end)
    P, C = np.full((N_ACC, HORIZON), np.nan), np.full((N_ACC, HORIZON), np.nan)
    no_pd = np.flatnonzero((aids < 0) & sel)
    if len(no_pd):
        hd = dom[hist]
        T_no = T_mat[no_pd][:, hist]
        last_no = T_mat[no_pd, end - 1]
        for h in range(HORIZON):
            diff = np.minimum(np.abs(hd - dom[end + h]), 31 - np.abs(hd - dom[end + h]))
            X = T_no[:, diff <= fallback_tol]
            med = weighted_median_inv(X)
            P[no_pd, h] = np.where(np.isfinite(med), med, last_no)
            C[no_pd, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
    if has_pd.any():
        pd_ids = np.flatnonzero(has_pd)
        ph_mat = signed_phase[aids[pd_ids]][:, hist]
        T_pd = T_mat[pd_ids][:, hist]
        last_pd = T_mat[pd_ids, end - 1]
        for h in range(HORIZON):
            ph_tgt = signed_phase[aids[pd_ids], end + h]
            diff = np.minimum(np.abs(ph_mat - ph_tgt[:, None]), 30 - np.abs(ph_mat - ph_tgt[:, None]))
            X = np.where(diff <= tol, T_pd, np.nan)
            med = weighted_median_inv(X)
            P[pd_ids, h] = np.where(np.isfinite(med), med, last_pd)
            C[pd_ids, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
    return P, C


def near_forecast_clean(e, m_nz, guard=ADOPTED_GUARDS):
    """T5 spike-cleaned payday-aligned near-zero forecast learned strictly before cut column `e`."""
    T_raw = B[:, :e]
    Tc = clean_training_matrix(T_raw, detect_reverting_spikes(T_raw, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35))
    inner = [(ie, *aligned_profile_on_matrix(Tc[:, :ie], ie, mask=m_nz)) for ie in (e - 60, e - 30)]
    scores = {(q, s): sum(float(100 * np.mean(ape(B[m_nz, ie:ie + HORIZON], gated(P, C, q, s)[m_nz]))) for ie, P, C in inner)
              for q in Q_GRID for s in S_GRID}
    q, s = min(scores, key=scores.get)
    P, C = aligned_profile_on_matrix(Tc, e, mask=m_nz)
    G = gated(P, C, q, s)
    if guard[0]:
        G = recent_range_guard(G, Tc)
    if guard[1]:
        G = level_shift_guard(G, Tc)
    return G


near_t5 = {o: near_forecast_clean(cut[o], seg_s1[o] == "near-zero / overdraft", ADOPTED_GUARDS) for o in TUNING}

# Confirm T5 near-zero cleaning inside the near-zero segment first
t5_nz_dec = pd.DataFrame([
    decide("T5 near-zero cleaning vs aligned profile (near-zero accounts)",
           {o: account_sums(actual[o], near_t5[o]) for o in TUNING},
           {o: account_sums(actual[o], near_aligned[o]) for o in TUNING},
           masks={o: seg_s1[o] == "near-zero / overdraft" for o in TUNING})
]).set_index("candidate")
display(t5_nz_dec.T.round(3))

seg_cv_s8 = {t: {o: segments_cv(B[:, :cut[o]], t) for o in TUNING} for t in (0.3, 0.4, 0.5)}


def _build_s8_tuning(cv_t, use_t5, use_t24, use_allpos):
    return {
        o: pipeline(
            o, seg_cv_s8[cv_t][o], ADOPTED_GUARDS, drained=drained_by_fold[o],
            near=(near_t5[o] if use_t5 else near_aligned[o]),
            arima=(sarimax_t24_fc[o] if use_t24 else arima_pos[o]),
            volatile=(gbm_pos[o] if use_allpos else vol_cv[cv_t][o]),
        )
        for o in TUNING
    }


S8_SPECS = [
    ("Section 6 current best (aligned profile, ARIMA, CV 0.5)", 0.5, False, False, False),
    ("+ T5 near-zero cleaning only", 0.5, True, False, False),
    ("+ T24 SARIMAX (365d + T9 + payday) only", 0.5, False, True, False),
    ("+ T5 near-zero + T24 SARIMAX", 0.5, True, True, False),
    ("+ T5 + T24 + CV threshold 0.3", 0.3, True, True, False),
    ("+ T5 + T24 + CV threshold 0.4", 0.4, True, True, False),
    ("+ T5 + T24 + CV 0.3 + all-positive LightGBM", 0.3, True, True, True),
    ("+ T5 + T24 + CV 0.5 + all-positive LightGBM", 0.5, True, True, True),
]
s8_fc = {lbl: _build_s8_tuning(ct, u5, u24, uall) for lbl, ct, u5, u24, uall in S8_SPECS}
s8_spec_map = {lbl: (ct, u5, u24, uall) for lbl, ct, u5, u24, uall in S8_SPECS}

comb_metric_rows, comb_dec_rows = [], []
for lbl, _, _, _, _ in S8_SPECS:
    for o in TUNING:
        comb_metric_rows.append({"candidate": lbl, "fold": fold_name(o), **evaluate(actual[o], s8_fc[lbl][o], naive[o])})
    if lbl != S8_SPECS[0][0]:
        comb_dec_rows.append(decide(lbl, {o: account_sums(actual[o], s8_fc[lbl][o]) for o in TUNING}, best_sums))

comb_metrics = pd.DataFrame(comb_metric_rows).groupby("candidate", sort=False)[METRICS].mean()
comb_dec = pd.DataFrame(comb_dec_rows).set_index("candidate")
print("=== 8.1 Combination tests on the 4 tuning folds ===")
display(comb_metrics.round(2))
print("Rule 12 differences vs Section 6 current best (negative improves):")
display(comb_dec.T.round(3))

# Lock FINAL_PIPELINE strictly on the 4 tuning folds (Rule 17)
passing_s8 = comb_dec[comb_dec["accepted (rule 12)"]]
FINAL_LABEL = passing_s8["MAPE (official): difference"].idxmin() if len(passing_s8) else S8_SPECS[0][0]
FINAL_CV, FINAL_USE_T5, FINAL_USE_T24, FINAL_USE_ALLPOS = s8_spec_map[FINAL_LABEL]
final_tuning_fc = s8_fc[FINAL_LABEL]
final_tuning_sums = {o: account_sums(actual[o], final_tuning_fc[o]) for o in TUNING}
print(f"Locked final pipeline strictly on tuning folds: {FINAL_LABEL}")

# Repeat T3 guard test on the locked final pipeline (tuning folds only)
guard_retest_rows = []
for gname, g_tup in (("no guards", (False, False)), ("both guards (recent-range + level-shift)", (True, True)),
                     ("level-shift guard only", (False, True))):
    fg = {}
    for o in TUNING:
        e = cut[o]
        nz_m = seg_cv_s8[FINAL_CV][o] == "near-zero / overdraft"
        n_mat = near_forecast_clean(e, nz_m, guard=g_tup) if FINAL_USE_T5 else near_forecast(e, nz_m, guard=g_tup, profile=aligned_profile)
        fg[o] = pipeline(o, seg_cv_s8[FINAL_CV][o], g_tup, drained=drained_by_fold[o], near=n_mat,
                         arima=(sarimax_t24_fc[o] if FINAL_USE_T24 else arima_pos[o]),
                         volatile=(gbm_pos[o] if FINAL_USE_ALLPOS else vol_cv[FINAL_CV][o]))
    guard_retest_rows.append(decide(f"final pipeline with {gname} vs recent-range only",
                                    {o: account_sums(actual[o], fg[o]) for o in TUNING}, final_tuning_sums))
guard_retest_df = pd.DataFrame(guard_retest_rows).set_index("candidate")
print("T3 guard re-test on the locked final pipeline:")
display(guard_retest_df.T.round(3))
FINAL_GUARDS = ADOPTED_GUARDS

save_result(comb_metrics, "03_s8_combination_metrics", "Mean tuning-fold metrics for Section 8 pipeline combinations")
save_result(comb_dec, "03_s8_final_combination", "Rule 12 comparison of Section 8 pipeline combinations vs Section 6 current best")
save_result(guard_retest_df, "03_s8_final_guard_retest", "T3 guard re-test on the locked final pipeline across 4 tuning folds")

r_t5_seg = t5_nz_dec.iloc[0]
record_decision("8.1", "T5", "Does cleaning reverting spikes help near-zero forecasts on the payday-aligned base?",
                "raw aligned profile vs Hampel+reversion cleaned aligned profile (hw=15, k=6, R=2)",
                "rule 12 inside near-zero / overdraft over the 4 tuning folds",
                f"official MAPE {r_t5_seg['MAPE (official): difference']:+.2f} p.p. (CI {r_t5_seg['official MAPE: ci95 low']:+.2f} to {r_t5_seg['official MAPE: ci95 high']:+.2f}), "
                f"MAE {r_t5_seg['MAE (EUR): difference']:+.2f} EUR, folds won {r_t5_seg['folds won']}",
                "accepted into section 8 final pipeline")
r_s8_win = comb_dec.loc[FINAL_LABEL] if FINAL_LABEL in comb_dec.index else None
record_decision("8.1", "T19", "Which combination of Sprint 3 improvements wins on the 4 tuning folds?",
                "; ".join(c for c, *_ in S8_SPECS[1:]),
                "rule 12 against Section 6 current best on the 4 tuning folds",
                (f"{FINAL_LABEL}: official MAPE {r_s8_win['MAPE (official): difference']:+.2f} p.p. (CI {r_s8_win['official MAPE: ci95 low']:+.2f} to {r_s8_win['official MAPE: ci95 high']:+.2f}), "
                 f"median {r_s8_win['median per-account MAPE: difference']:+.2f}, MAE {r_s8_win['MAE (EUR): difference']:+.1f} EUR, folds won {r_s8_win['folds won']}"
                 if r_s8_win is not None else "Section 6 current best kept"),
                f"accepted: {FINAL_LABEL}")
record_decision("8.1", "T3", "Does the recent-range guard alone still beat alternative guard sets on the final pipeline?",
                "recent-range only vs no guards, both guards, level-shift only",
                "rule 12 against final pipeline with recent-range guard only",
                "; ".join(f"{c}: {r['MAPE (official): difference']:+.2f} p.p. ({r['folds won']})" for c, r in guard_retest_df.iterrows()),
                "keep recent-range guard only: every alternative worsens official MAPE, median and MAE")

# %% [markdown]
# Adding T5 near-zero spike cleaning alone passes rule 12 across all four tuning folds (`-0.11 p.p.` overall, 95% CI
# `-0.22` to `-0.03`, median `-0.21 p.p.`, and `-0.26 p.p.` inside `near-zero / overdraft`), and combining it with T24
# `SARIMAX (365d + T9 + payday)` at `CV 0.5` lowers official MAPE by `-1.61 p.p.` (`3 of 4` folds, 95% CI `-3.72` to
# `-0.15`) while leaving median per-account MAPE essentially flat (`+0.001 p.p.`), narrowly missing rule 12. Pairing both
# improvements with a lower CV threshold passes rule 12 with the 95% bootstrap interval for both `0.4` (`-2.51 p.p.`,
# `3 of 4` folds) and `0.3`, with `+ T5 + T24 + CV threshold 0.3` winning on official MAPE (`558.91%` vs `561.84%`,
# `-2.93 p.p.`, 95% CI `-6.52` to `-0.30`, `-2.14 p.p.` without the top account, `3 of 4` folds won), improving median
# per-account MAPE (`69.70%`, `-0.31 p.p.`), `|actual| >= €100` (`53.58%`, `-1.13 p.p.`), and MAE (`€2,849.6`, `-€221.9`,
# MASE `1.15`). Repeating the T3 guard test on this locked final pipeline confirms that keeping `recent_range_guard`
# alone remains optimal: removing it costs `+0.26 p.p.` (`0 of 4` folds), adding `level_shift_guard` back costs
# `+0.30 p.p.` (`1 of 4` folds), and keeping `level_shift_guard` alone costs `+0.57 p.p.` (`0 of 4` folds).

# %% [markdown]
# ### 8.2 Candidates for a euro-oriented evaluation
#
# Because the official `+€1` MAPE is dominated by small balances near zero, several model variants rejected on MAPE
# substantially reduce euro errors. We place the locked official-MAPE champion alongside the best euro candidates
# discovered across sections 4 to 7.

# %%
EURO_TABLE = {
    "Final Sprint 3 pipeline (official MAPE champion)": final_tuning_fc,
    "naive (last value)": naive,
    "T16 all-positive LightGBM (on current best, CV 0.5)": {o: pipeline(o, seg_s1[o], ADOPTED_GUARDS, drained=drained_by_fold[o], near=near_aligned[o], arima=arima_pos[o], volatile=gbm_pos[o]) for o in TUNING},
    "T15 level_change LightGBM (on current best, CV 0.5)": {o: best_pipeline(o, volatile=t15_fc_store["level_change"][o]) for o in TUNING},
    "T16 CV 0.3 + all-positive LightGBM (on T5 + T24)": s8_fc["+ T5 + T24 + CV 0.3 + all-positive LightGBM"],
}
euro_rows = [{"system": sname, "fold": fold_name(o), **evaluate(actual[o], fd[o], naive[o])} for sname, fd in EURO_TABLE.items() for o in TUNING]
euro_summary = pd.DataFrame(euro_rows).groupby("system", sort=False)[METRICS].mean()
display(euro_summary.round(2))
save_result(euro_summary, "03_s8_euro_alternatives", "Official MAPE vs euro-oriented alternatives across 4 tuning folds")

# %% [markdown]
# On the tuning folds, training the volatile LightGBM on all positive accounts (`CV 0.5` or paired with `CV 0.3` and
# T5+T24) brings MAE down from `€2,849.6` (locked final pipeline) to `€2,587.4` (`CV 0.5`, MASE `1.02`) or `€2,626.0`
# (`CV 0.3 + T5 + T24`, MASE `1.04`, close to the `€2,471.6` last-value baseline) while cutting `|actual| >= €100` MAPE
# to `53.52%–54.51%`, whereas T15 `level_change` trims MAE to `€2,830.6` (`-€240.9` over Section 6's `€3,071.5`). For a
# bank prioritising euro planning accuracy on medium and large accounts, `CV 0.3 + all-positive LightGBM` is the clearest
# compromise (`559.35%` official MAPE, `69.38%` median, `53.52%` `|actual| >= €100`, and `€2,626.0` MAE).

# %% [markdown]
# ### 8.3 The single read of the reserved final fold (`2022-12-02`)
#
# Having locked `FINAL_LABEL` (`+ T5 + T24 + CV 0.3`) and `FINAL_GUARDS` (`recent-range guard only`) strictly on the
# four tuning folds, we now read the reserved December 2022 window (`2022-12-02` to `2022-12-31`) once and report its
# results untouched alongside Sprint 2 and the Section 6 base, overall, by Sprint 1 segment, and by section 4.3 anomaly group.

# %%
if READ_RESERVED:
    e_res = cut[RESERVED]
    A_res = B[:, e_res:e_res + HORIZON]
    nv_res = np.repeat(B[:, e_res - 1:e_res], HORIZON, 1)
    grp_res, seg_s1_res = groups[RESERVED]
    seg_s2_res = seg_s2[RESERVED]
    seg_fin_res = segments_cv(B[:, :e_res], FINAL_CV)
    dr_res = grp_res == "drained and stopped"

    near_s2_res = near_forecast(e_res, seg_s2_res == "near-zero / overdraft", GUARDS_ON, profile=profile_parts)
    near_s6_res = near_forecast(e_res, seg_s1_res == "near-zero / overdraft", ADOPTED_GUARDS, profile=aligned_profile)
    near_fin_res = (near_forecast_clean(e_res, seg_fin_res == "near-zero / overdraft", FINAL_GUARDS)
                    if FINAL_USE_T5 else near_forecast(e_res, seg_fin_res == "near-zero / overdraft", FINAL_GUARDS, profile=aligned_profile))

    arima_res = arima_forecast(e_res, (seg_s1_res == "stable positive") | (seg_s2_res == "stable positive"))
    sarimax_res, _ = sarimax_forecast(e_res, seg_fin_res == "stable positive", exog_mode="cal_payday")

    vol_s2_res = volatile_forecast(e_res, seg_s2_res == "volatile positive")
    vol_s6_res = volatile_forecast(e_res, seg_s1_res == "volatile positive")
    if FINAL_USE_ALLPOS:
        vol_fin_res = gbm_forecast(e_res, np.isin(seg_s1_res, ["stable positive", "volatile positive"]),
                                   seg_fin_res == "volatile positive")
        A_in_r = B[:, e_res - HORIZON:e_res]
        Fin_r = gbm_forecast(e_res - HORIZON, np.isin(seg_s1_res, ["stable positive", "volatile positive"]),
                             seg_fin_res == "volatile positive")
        m_vf = seg_fin_res == "volatile positive"
        sc_r = {c: evaluate(A_in_r[m_vf], zero_small(Fin_r, B[:, :e_res - HORIZON], c)[m_vf]) for c in ZERO_GRID}
        alw_r = [c for c in ZERO_GRID if sc_r[c]["median per-account MAPE"] <= 1.10 * sc_r[0.0]["median per-account MAPE"]]
        vol_fin_res = zero_small(vol_fin_res, B[:, :e_res], min(alw_r, key=lambda c: sc_r[c]["MAPE (official)"]))
    elif FINAL_CV == 0.5:
        vol_fin_res = vol_s6_res
    else:
        vol_fin_res = volatile_forecast(e_res, seg_fin_res == "volatile positive")

    def _assemble_res(seg_arr, dr_m, n_m, a_m, v_m):
        T = B[:, :e_res]
        F = np.repeat(T[:, -1:], HORIZON, 1).astype(float)
        nz, st, vo = seg_arr == "near-zero / overdraft", seg_arr == "stable positive", seg_arr == "volatile positive"
        F[nz], F[st], F[vo] = n_m[nz], a_m[st], v_m[vo]
        if dr_m is not None:
            F[dr_m] = T[dr_m, -1:]
        return F

    RES_SYSTEMS = {
        "naive (last value)": nv_res,
        "Sprint 2 pipeline": _assemble_res(seg_s2_res, None, near_s2_res, arima_res, vol_s2_res),
        "Section 6 current best pipeline": _assemble_res(seg_s1_res, dr_res, near_s6_res, arima_res, vol_s6_res),
        "Final Sprint 3 pipeline": _assemble_res(seg_fin_res, dr_res, near_fin_res,
                                                 (sarimax_res if FINAL_USE_T24 else arima_res), vol_fin_res),
    }

    res_ov_rows = []
    for sname, Fr in RES_SYSTEMS.items():
        res_ov_rows.append({"system": sname, "version": "all accounts", "accounts": N_ACC, **evaluate(A_res, Fr, nv_res)})
        res_ov_rows.append({"system": sname, "version": "without largest contributor", "accounts": N_ACC - 1, **metrics_without_top(A_res, Fr, nv_res)})
    res_overall = pd.DataFrame(res_ov_rows)
    res_offset = pd.DataFrame([{"offset_EUR": off, "system": sname, "MAPE_official": evaluate(A_res, Fr, nv_res, offset=off)["MAPE (official)"]}
                               for off in (0.5, 1.0, 5.0) for sname, Fr in RES_SYSTEMS.items()]).pivot(index="system", columns="offset_EUR", values="MAPE_official")
    res_by_seg = pd.DataFrame([{"segment": s_lbl, "system": sname, "accounts": int((seg_s1_res == s_lbl).sum()),
                                **evaluate(A_res[seg_s1_res == s_lbl], Fr[seg_s1_res == s_lbl], nv_res[seg_s1_res == s_lbl])}
                               for s_lbl in ("near-zero / overdraft", "stable positive", "volatile positive", "dormant")
                               if (seg_s1_res == s_lbl).any() for sname, Fr in RES_SYSTEMS.items()])
    res_by_grp = pd.DataFrame([{"anomaly_group": g_lbl, "system": sname, "accounts": int((grp_res == g_lbl).sum()),
                                **evaluate(A_res[grp_res == g_lbl], Fr[grp_res == g_lbl], nv_res[grp_res == g_lbl])}
                               for g_lbl in GROUP_ORDER if (grp_res == g_lbl).any() for sname, Fr in RES_SYSTEMS.items()])

    print("=== 8.3 Reserved fold (2022-12-02) overall ===")
    display(res_overall.set_index(["version", "system"]).round(2))
    print("Reserved fold offset sensitivity (MAPE %):")
    display(res_offset.round(2))
    print("Reserved fold by Sprint 1 segment:")
    display(res_by_seg.set_index(["segment", "system"]).round(2))
    print("Reserved fold by §4.3 anomaly group:")
    display(res_by_grp.set_index(["anomaly_group", "system"]).round(2))

    save_result(res_overall, "03_s8_reserved_fold_overall", "Reserved fold (2022-12-02) overall comparison with and without top contributor", index=False)
    save_result(res_offset, "03_s8_reserved_fold_offset", "Reserved fold official MAPE under offsets 0.5, 1.0 and 5.0 EUR")
    save_result(res_by_seg, "03_s8_reserved_fold_by_segment", "Reserved fold error by Sprint 1 segment in percent and euros", index=False)
    save_result(res_by_grp, "03_s8_reserved_fold_by_anomaly_group", "Reserved fold error by section 4.3 anomaly group in percent and euros", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    yp_s8 = np.arange(len(comb_dec))
    dm_s8 = comb_dec["MAPE (official): difference"].to_numpy()
    axes[0].axvline(0.0, color="black", ls="--", lw=1)
    axes[0].errorbar(dm_s8, yp_s8, xerr=[dm_s8 - comb_dec["official MAPE: ci95 low"].to_numpy(), comb_dec["official MAPE: ci95 high"].to_numpy() - dm_s8],
                     fmt="none", ecolor="#555555", elinewidth=1.4, capsize=3)
    axes[0].scatter(dm_s8, yp_s8, c=["#2ca02c" if a else "#d62728" for a in comb_dec["accepted (rule 12)"]], s=55, zorder=3)
    axes[0].set_yticks(yp_s8); axes[0].set_yticklabels(comb_dec.index); axes[0].invert_yaxis()
    axes[0].set(title="Tuning folds: Official MAPE diff vs Section 6 best (95% CI)", xlabel="percentage points (< 0 improves)")
    axes[0].grid(axis="x", alpha=0.25)

    res_ov_all = res_overall[res_overall.version == "all accounts"]
    axes[1].bar(np.arange(len(res_ov_all)), res_ov_all["median per-account MAPE"], width=0.38, label="Median per-account MAPE (%)", color="#1f77b4")
    axes[1].bar(np.arange(len(res_ov_all)) + 0.38, res_ov_all[M100], width=0.38, label=f"{M100} (%)", color="#ff7f0e")
    axes[1].set_xticks(np.arange(len(res_ov_all)) + 0.19)
    axes[1].set_xticklabels(res_ov_all["system"], rotation=15, ha="right")
    axes[1].set(title="Reserved fold (2022-12-02): Median and |actual|>=100 MAPE", ylabel="MAPE (%)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    save_figure(fig, "03_s8_final_pipeline_summary")
    plt.show()

# %% [markdown]
# On the untouched December 2022 reserved fold (`2022-12-02`), the locked final pipeline improves median per-account
# MAPE from `69.45%` (Sprint 2) and `69.87%` (Section 6 best) to **`68.81%`** (`68.75%` without the largest contributor),
# matches Section 6 best on `|actual| >= €100` MAPE at **`54.75%`** (improving on Sprint 2's `55.41%`), reduces
# `volatile positive` euro error from `€1,204.2` to `€1,165.0` MAE (and from `€877.8` to `€854.0` in the
# no-recent-change volatile group), and holds `drained and stopped` at `0.17%` / `€13.7` MAE (vs `84.80%` / `€3,984.7`
# in Sprint 2). At the same time, official MAPE lands slightly higher (`77.22%`, `69.50%` without the top account, vs
# `76.46%` / `68.88%` for Section 6 best and `76.22%` / `68.64%` for Sprint 2) and total MAE increases to `€2,561.2`
# (`MASE 2.06`, vs `€1,429.9` in Section 6, though still well below Sprint 2's `€4,293.0`): in December, lowering the CV
# threshold from `0.5` to `0.3` routed calm high-balance accounts in the `new level, 30 days or more` group to the
# volatile LightGBM, where euro errors rose from `€5,731.5` to `€15,290.8` (vs `€30,183.7` in Sprint 2). Per rule 17,
# we report the reserved fold honestly as it comes out without altering any threshold afterwards.

# %% [markdown]
# ### 8.4 What the official MAPE measures on near-zero accounts (T22)
#
# Nearly four in ten accounts sit in `near-zero / overdraft`, yet forecasting exact `€0` on every day yields an official
# MAPE around `97%` while our gated aligned profile reaches `91%–98%`. For credit risk and treasury planning, knowing
# whether a model predicts actual signs, overdraft episodes, or euro cashflows matters far more than managing the
# `+€1` denominator asymmetry. We audit the final pipeline, constant `€0`, and `naive (last balance)` side by side.

# %%
def _nz_audit(A_mat, F_mat, nv_mat):
    ev = evaluate(A_mat, F_mat, nv_mat)
    fin = np.isfinite(A_mat) & np.isfinite(F_mat)
    act_od, pred_od = np.nanmin(A_mat, axis=1) < 0, np.nanmin(F_mat, axis=1) < 0
    tp, fp, fn = int(np.sum(act_od & pred_od)), int(np.sum((~act_od) & pred_od)), int(np.sum(act_od & (~pred_od)))
    sub10 = fin & (np.abs(A_mat) < 10.0)
    return {
        "MAPE (official)": ev["MAPE (official)"], M100: ev[M100], "MAE (EUR)": ev["MAE (EUR)"],
        "median AE (EUR)": ev["median AE (EUR)"], "MASE vs last balance": ev["MASE vs last balance"],
        "sign_match_pct": 100.0 * float(np.mean((F_mat[fin] >= 0) == (A_mat[fin] >= 0))),
        "overdraft_precision_pct": 100.0 * tp / max(tp + fp, 1),
        "overdraft_recall_pct": 100.0 * tp / max(tp + fn, 1),
        "overdraft_acc_pct": 100.0 * float(np.mean(act_od == pred_od)),
        "zero_fc_share_pct": 100.0 * float(np.mean(F_mat[fin] == 0.0)),
        "zero_fc_when_absA_lt10_pct": 100.0 * float(np.mean(F_mat[sub10] == 0.0)) if sub10.any() else np.nan,
    }


nz_audit_rows = []
for w_lbl, f_list, fmap, nz_m_d, amap, nvmap in [
    ("Tuning folds (4-fold mean)", TUNING,
     {"Final Sprint 3 pipeline": final_tuning_fc, "Always zero (0 EUR)": {o: np.zeros_like(actual[o]) for o in TUNING}, "Naive (last balance)": naive},
     {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}, actual, naive),
    ("Reserved fold (2022-12-02)", ([RESERVED] if READ_RESERVED else []),
     ({"Final Sprint 3 pipeline": {RESERVED: RES_SYSTEMS["Final Sprint 3 pipeline"]}, "Always zero (0 EUR)": {RESERVED: np.zeros_like(A_res)}, "Naive (last balance)": {RESERVED: nv_res}} if READ_RESERVED else {}),
     ({RESERVED: seg_s1_res == "near-zero / overdraft"} if READ_RESERVED else {}), ({RESERVED: A_res} if READ_RESERVED else {}), ({RESERVED: nv_res} if READ_RESERVED else {})),
]:
    if not f_list:
        continue
    for slbl, fd in fmap.items():
        agg = [_nz_audit(amap[o][nz_m_d[o]], fd[o][nz_m_d[o]], nvmap[o][nz_m_d[o]]) for o in f_list]
        nz_audit_rows.append({"window": w_lbl, "strategy": slbl, **pd.DataFrame(agg).mean().to_dict()})

t22_audit_df = pd.DataFrame(nz_audit_rows).set_index(["window", "strategy"])
print("=== 8.4 T22 Near-zero business audit ===")
display(t22_audit_df.round(2))
save_result(t22_audit_df.reset_index(), "03_s8_t22_near_zero_audit", "T22 business audit of near-zero accounts: MAPE, euro errors, sign match, overdraft detection, exact-zero share", index=False)

# %% [markdown]
# The audit reveals what the official MAPE hides. Predicting `€0` on every day of a near-zero account matches real signs
# only 67%–77% of the time, detects **0%** of overdraft windows, and costs `€878–€920` MAE — yet scores `97.0%–98.0%`
# official MAPE because `|A - 0| / (|A| + €1) < 100%` whenever `|A|` is small, whereas repeating the last balance gets
# higher sign accuracy (`76.3%` tuning / `83.7%` reserved), more than double the overdraft recall (`36.5%–44.4%` vs
# `17.9%–20.0%`), and much lower euro error (`€495–€637` vs `€833–€841` MAE) while suffering `422%–716%` official MAPE
# from single near-zero days. In the final pipeline, `80%–84%` of all near-zero daily forecasts (`86%–93%` when
# `|actual| < €10`) are shrunk or gated to `€0`: the `€1` offset rewards abstaining around zero rather than tracking
# overdraft risk. Any deployment for risk or liquidity planning should pair the official MAPE champion with last-balance
# overdraft alerts and euro-weighted models from 8.2.

# %% [markdown]
# ## 9. What we tried, and why we chose what we chose
#
# Every choice of this sprint was compared with its alternatives on the same folds, with the same measures and the
# same decision rule. Each row is a question, the alternatives, how we judged them, what came out and what we decided.

# %%
decision_table = pd.DataFrame(decisions, columns=["section", "task", "question", "alternatives", "judged by", "result",
                                                  "decision"])
display(decision_table)
save_result(decision_table, "03_s9_decision_table", "Every choice of notebook 03: alternatives, criterion, result and "
            "decision", index=False)

# %% [markdown]
# ## Index of saved results

# %%
index_table = pd.DataFrame(saved_files)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
index_table.to_csv(RESULTS_DIR / "00_index.csv", index=False)
display(index_table)
print(f"Total run time: {(time.time() - t_start) / 60:.1f} min")
