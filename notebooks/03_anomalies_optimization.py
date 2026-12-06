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
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, Naive
from IPython.display import display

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
READ_RESERVED = False       # the reserved final fold is read once, in section 8, and only there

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
# two guards and a per-account choice between the guarded profile, zero and the last balance. Stable accounts get the
# ARIMA without season, volatile accounts the global LightGBM with small forecasts set to zero, dormant accounts the
# last balance.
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


def profile_parts(end, M=365, tol=2):
    """For the HORIZON days after column `end`: calendar-profile level and the share of past same-day balances that have
    the same sign as it. Uses columns before `end` only (notebook 02, section 8)."""
    key = (end, M, tol)
    if key not in _profile_cache:
        hist = np.arange(max(0, end - M), end)
        hd = dom[hist]
        T = B[:, :end]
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


def near_forecast(e, tune_mask, guard=GUARDS_ON, profile=None, return_pick=False):
    """Near-zero forecast of every account (only used for the accounts of the near-zero group). With return_pick, also
    the option chosen for each account (0 guarded profile, 1 zero, 2 last value)."""
    q, sh = tune_gate(e, tune_mask, profile)
    opts = near_options(e, q, sh, guard, profile)
    pick = near_choice(e, q, sh, guard, profile)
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


def arima_forecast(e, mask):
    """AutoARIMA without season, fitted per account (accounts in mask) on the FIT_DAYS days before column e."""
    out = np.full((N_ACC, HORIZON), np.nan)
    ids = np.where(mask)[0]
    if len(ids) > 0:
        W = pd.DataFrame(B[ids, e - FIT_DAYS:e]).ffill(axis=1).to_numpy()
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
# The rebuilt Sprint 2 pipeline must give the official MAPE that notebook 02 reported on these folds (92.2%, 90.2%,
# 95.6% and 2,007.0%), so that every comparison of this sprint starts from the same place.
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
# differently?* (T1 to T4; drafts `03_change_points.py`, `03_drain_types.py`, `03_anomaly_segments.py`,
# `03_regime_levels.py`.)

# %% [markdown]
# ## 5. Unusual days and unusual accounts
#
# *Which days and which accounts are unusual, and does cleaning them help the forecast?* (T5 to T8, T23.)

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
# accounts of Sprint 2 (with the 20% flag and both guards). In the pipeline a near-zero account does not simply get
# the profile: the gate of the profile is tuned on the two windows before the cut, and each account then gets
# whichever of the guarded profile, zero or the last balance would have done best on those two windows. A better
# profile only counts where it is chosen. So we put the aligned profile into the adopted pipeline (Sprint 1 segments
# without the 20% flag, recent-range guard only) and change nothing else. Accounts without a detected payday keep the
# calendar-day profile, as in the draft.

# %%
ALIGNED = "adopted pipeline, payday-aligned profile"
fc_aligned, near_aligned, pick_ref, pick_aln, has_pd = {}, {}, {}, {}, {}
for o in TUNING:
    e = cut[o]
    nz = seg_s1[o] == "near-zero / overdraft"
    F_near, pick_aln[o] = near_forecast(e, nz, ADOPTED_GUARDS, profile=aligned_profile, return_pick=True)
    _, pick_ref[o] = near_forecast(e, nz, ADOPTED_GUARDS, return_pick=True)
    near_aligned[o] = F_near
    fc_aligned[o] = adopted_pipeline(o, near=F_near)
    has_pd[o] = cached_anchor_ids(e) >= 0
    print(f"{fold_name(o)}: aligned profile done ({time.time() - t_start:.0f}s)")

aln_rows, pick_rows = [], []
for o in TUNING:
    nz = seg_s1[o] == "near-zero / overdraft"
    for name, F in (("adopted pipeline", REFERENCES["adopted pipeline"][o]), (ALIGNED, fc_aligned[o])):
        for scope, m in (("all accounts", np.ones(N_ACC, bool)), ("near-zero accounts", nz),
                         ("near-zero with a payday", nz & has_pd[o]), ("near-zero without a payday", nz & ~has_pd[o])):
            aln_rows.append({"fold": fold_name(o), "system": name, "scope": scope, "accounts": int(m.sum()),
                             **evaluate(actual[o][m], F[m], naive[o][m])})
        aln_rows.append({"fold": fold_name(o), "system": name, "scope": "all accounts, without the largest contributor",
                         "accounts": N_ACC - 1, **metrics_without_top(actual[o], F, naive[o])})
    for name, pk in (("calendar-day profile", pick_ref[o]), ("payday-aligned profile", pick_aln[o])):
        pick_rows.append({"fold": fold_name(o), "profile": name,
                          **{opt: int(((pk == k) & nz).sum()) for k, opt in enumerate(NEAR_OPTIONS)},
                          "of which with a payday, profile chosen": int(((pk == 0) & nz & has_pd[o]).sum())})
aln_res = pd.DataFrame(aln_rows)
display(aln_res.groupby(["scope", "system"], sort=False)[["accounts"] + METRICS].mean().round(2))
print("Official MAPE by fold, all accounts:")
display(aln_res[aln_res.scope == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)").round(1))
print("Near-zero accounts by the option the per-account choice picked:")
display(pd.DataFrame(pick_rows).set_index(["fold", "profile"]))

aln_sums = {o: account_sums(actual[o], fc_aligned[o]) for o in TUNING}
nz_masks = {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}
aln_decision = pd.DataFrame([decide(ALIGNED + " (all accounts)", aln_sums, ref_sums["adopted pipeline"]),
                             decide(ALIGNED + " (near-zero accounts)", aln_sums, ref_sums["adopted pipeline"], nz_masks)]
                            ).set_index("candidate")
display(aln_decision.T.round(2))
save_result(aln_res, "03_s6_aligned_profile_pipeline", "Payday-aligned profile inside the adopted pipeline against the "
            "adopted pipeline: all measures by tuning fold, on all accounts and on near-zero accounts with and without "
            "a payday", index=False)
save_result(pd.DataFrame(pick_rows), "03_s6_aligned_profile_choice", "Near-zero accounts by the option chosen per "
            "account, with the calendar-day and the payday-aligned profile", index=False)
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
# The payday-aligned profile is the first change of this sprint that passes the decision rule. Inside the adopted
# pipeline it lowers the official MAPE by 0.23 points (95% interval −0.37 to −0.08), the median per-account MAPE by
# 0.75 points, the MAPE on balances of at least €100 by 0.41 points and the mean absolute error by €2, and it wins in
# all four tuning folds. The gain is small but consistent, and it comes where it should: on the near-zero accounts with
# a detected payday (about 94 per fold) the official MAPE falls from 111.4% to 110.2% and the median per-account MAPE
# from 96.2% to 94.5%, while the near-zero accounts without a payday keep the calendar-day profile and do not move. The
# per-account choice still picks the profile for about 150 of the 200 near-zero accounts, so the better profile does
# reach the forecast. This confirms, inside the pipeline, what the calendar draft had found for the profile on its own.
#
# We adopt it. From here on, the pipeline that every later section starts from, the **champion**, is the adopted
# pipeline of section 3 with the payday-aligned profile for the near-zero accounts.

# %%
def champion_pipeline(o, **pieces):
    """The pipeline every later section starts from: the adopted pipeline with the payday-aligned profile. Any piece
    can still be replaced (for instance `near` when a candidate changes which accounts are near zero)."""
    pieces.setdefault("near", near_aligned[o])
    return adopted_pipeline(o, **pieces)


CHAMPION = "champion (adopted pipeline, payday-aligned profile)"
champion_fc = {o: fc_aligned[o] for o in TUNING}
champion_sums = aln_sums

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
# ### What we take from section 6
#
# The calendar and payday work replaces ad-hoc date handling with one causal pipeline: a shared calendar table through
# January 2023 (T9), a vectorised payday detector checked against chance matches (T10), a payday-aligned calendar
# profile with a one-day window (T11), and a recurring-debit detector that copes with rounding drift and with debits
# mixed with other spending on the same day (T12).
#
# Three lessons carry forward. The payday-aligned profile is the first change of this sprint that passes the decision
# rule inside the pipeline (official MAPE −0.23 points, 95% interval −0.37 to −0.08, all four tuning folds), and it
# is now part of the champion. Adding the projected recurring debits directly to existing forecasts counts outflows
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
# ## 8. The final pipeline and the reserved fold
#
# *How well does the final pipeline forecast, overall, by group and for the unusual accounts, in percent and in euros?*
# (T19, T22, T25.) This is the only section that reads the reserved fold.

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
