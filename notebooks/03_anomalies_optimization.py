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


def tune_gate(e, m):
    """Gate threshold and profile factor for the cut e, tuned on the two windows before it using accounts in m."""
    inner = [(e - 60, profile_parts(e - 60)), (e - 30, profile_parts(e - 30))]
    scores = {(q, sh): sum(100 * np.mean(ape(B[m, ie:ie + HORIZON], gated(P, C, q, sh)[m])) for ie, (P, C) in inner)
              for q in Q_GRID for sh in S_GRID}
    return min(scores, key=scores.get)


def near_options(e, q, sh, guard=GUARDS_ON):
    """The three near-zero forecasts for the HORIZON days after column e, stacked as (accounts, HORIZON, 3)."""
    T = B[:, :e]
    P, C = profile_parts(e)
    G = gated(P, C, q, sh)
    if guard[0]:
        G = recent_range_guard(G, T)
    if guard[1]:
        G = level_shift_guard(G, T)
    return np.stack([G, np.zeros_like(G), np.repeat(T[:, -1:], HORIZON, 1)], axis=2)


def near_choice(e, q, sh, guard=GUARDS_ON):
    """Per account: index of the near-zero option with the lowest MAPE summed over the two windows before e."""
    score = np.zeros((N_ACC, len(NEAR_OPTIONS)))
    for ie in (e - 60, e - 30):
        opts = near_options(ie, q, sh, guard)
        Ain = B[:, ie:ie + HORIZON]
        for k in range(len(NEAR_OPTIONS)):
            score[:, k] += np.nan_to_num(mape_per_account(Ain, opts[:, :, k]), nan=0.0)
    return score.argmin(1)


def near_forecast(e, tune_mask, guard=GUARDS_ON):
    """Near-zero forecast of every account (only used for the accounts of the near-zero group)."""
    q, sh = tune_gate(e, tune_mask)
    opts = near_options(e, q, sh, guard)
    pick = near_choice(e, q, sh, guard)
    return np.take_along_axis(opts, pick[:, None, None].repeat(HORIZON, 1), axis=2)[:, :, 0]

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
# *When does money come in for each account, and does a profile aligned with that day forecast better?* (T9 to T12;
# draft `03_calendar_payday.py`.)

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
