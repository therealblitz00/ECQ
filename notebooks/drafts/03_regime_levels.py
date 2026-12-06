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
# # Sprint 3 draft · Levels on the current regime
#
# Draft for the section of notebook 03 that asks whether the models should learn only from the current regime of each
# account. Several pieces of the pipeline look at a fixed window of the past, almost always the last year. When an
# account changed level two months ago, that year mixes ten months of the old level with two of the new one. Here we
# cut the history of each account at its last large change of level and let the same models learn from what came
# after it. We change one piece at a time and compare it with the pipeline adopted in the anomaly-segmentation section.
#
# The draft runs from the CSV of balances alone, so it recomputes the change points, the account states and the parts
# of the pipeline it needs. It is not a deliverable: its code and text move into notebook 03.

# ## 0. Setup

# %%
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import ruptures as rpt
from joblib import Parallel, delayed
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, Naive
from IPython.display import display

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (12, 4)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while we develop; medium-dataset.csv for the results
HORIZON = 30                # forecast horizon (days)
NEAR_ZERO = 100.0           # |balance| below this (EUR) counts as near zero
MAPE_OFFSET = 1.0           # EUR added to |actual| in the official MAPE denominator
EPS = 1.0                   # floor (EUR) for scaling weights
FIT_DAYS = 365              # history used to fit the ARIMA of each stable account
N_JOBS = -1                 # parallel workers (-1 = all cores)
N_BOOT = 1000               # account-level bootstrap replicates
RANDOM_STATE = 42

PROJECT_ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists())
RESULTS_DIR = PROJECT_ROOT / "data" / "sprint3"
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

# %% [markdown]
# ## 1. The data, prepared as in Sprint 1
#
# Until 6 August 2022 each column holds the closing balance of the previous day, and the column of 5 August holds the
# sum of two closing balances. We move the early columns back one day, repair the corrupted day and fill the one
# weekend gap that the shift leaves.
#
# The cuts are the ones of Sprint 2. The last one (1 December 2022) is the reserved final fold: nothing in this section
# is chosen or scored on it. We only count how many accounts fall in each group there, which uses the history before
# the cut and nothing after it.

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
# The measures are those of Sprint 2 with the errors in euros next to them: the official MAPE (with €1 added to the
# absolute balance in the denominator, so that a zero balance is defined), the median MAPE across accounts, the MAPE on
# balances of at least €100, the WAPE, and the mean and median absolute error in euros. Every comparison is also
# reported without the account that contributes most to the error of each fold.
#
# The decision rule is rule 12 of the Sprint 3 plan. A change is accepted when, on the four tuning folds, it lowers the
# official MAPE without raising the median per-account MAPE or the MAPE on balances of at least €100, wins in at least
# three of the four folds, and its gain is not compatible with luck: the 95% interval of the paired difference, from a
# bootstrap that resamples accounts (the same accounts in every fold), must lie below zero.

# %%
def ape(actual, forecast):
    """Absolute percentage error of every point, with the €1 offset in the denominator."""
    return np.abs(actual - forecast) / (np.abs(actual) + MAPE_OFFSET)


def mape_per_account(actual, forecast):
    a = np.asarray(actual, float)
    f = np.asarray(np.broadcast_to(forecast, a.shape), float)
    ok = np.isfinite(a) & np.isfinite(f)
    return 100 * np.nanmean(np.where(ok, ape(a, np.where(ok, f, 0.0)), np.nan), axis=1)


M100 = f"MAPE |actual|>={NEAR_ZERO:.0f}"
METRICS = ["MAPE (official)", "median per-account MAPE", M100, "WAPE", "MAE (EUR)", "median AE (EUR)"]


def evaluate(actual, forecast):
    a = np.asarray(actual, float)
    f = np.broadcast_to(np.asarray(forecast, float), a.shape)
    fin = np.isfinite(a) & np.isfinite(f)
    big = fin & (np.abs(a) >= NEAR_ZERO)
    err = np.abs(a[fin] - f[fin])
    return {"MAPE (official)": 100 * np.mean(ape(a[fin], f[fin])),
            "median per-account MAPE": float(np.nanmedian(mape_per_account(a, f))),
            M100: 100 * np.mean(ape(a[big], f[big])) if big.any() else np.nan,
            "WAPE": 100 * err.sum() / max(np.abs(a[fin]).sum(), EPS),
            "MAE (EUR)": float(err.mean()), "median AE (EUR)": float(np.median(err))}


def metrics_without_top(actual, forecast):
    """Scores after removing the account with the largest total percentage error."""
    f = np.broadcast_to(np.asarray(forecast, float), actual.shape)
    keep = np.arange(len(actual)) != np.nanargmax(np.nansum(ape(actual, f), 1))
    return evaluate(actual[keep], f[keep])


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
    masks (optional) map each fold to the accounts in scope. Returns the observed difference (candidate minus
    reference, mean over folds), its 95% bootstrap interval, and the folds won on the official MAPE."""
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


def rule12(comp, wins, n_folds):
    """Rule 12 of the plan: better official MAPE, no worse typical account and large balances, interval below zero,
    and a win in at least 3 of 4 folds."""
    d = comp["difference"]
    return bool(d["MAPE (official)"] < 0 and d["median per-account MAPE"] <= 0 and d[M100] <= 0
                and comp.loc["MAPE (official)", "ci95 high"] < 0 and wins >= n_folds - 1)

# %% [markdown]
# ## 3. Change points and account states, as in the previous sections
#
# We repeat, without changing anything, the change points of the change-point section (`ruptures` with PELT and the
# `l1` cost on the balance divided by the account's normal movement, regimes of at least 30 days, a 5-day grid and a
# penalty of 5 times log(n)) and the events, types and states of the section on drains and level changes. We need the
# change points to know where the current regime of each account begins, and the states to keep the pipeline adopted
# in the anomaly-segmentation section, which forecasts the drained and stopped accounts with their last balance.

# %%
MIN_SIZE = 30               # shortest regime (days)
JUMP = 5                    # breakpoints are searched on a 5-day grid
PEN_CHOSEN = 5              # penalty factor chosen with artificial shifts (change-point section)
NOISE_WINDOW = 365          # days of the centred rolling median against which normal movement is measured


def robust_scale(r):
    """Normal-consistent median absolute deviation, with a floor so that a flat account does not give zero."""
    return max(1.4826 * np.median(np.abs(r - np.median(r))), 1.0)


def rolling_level(x, window):
    return x.rolling(window, center=True, min_periods=min(window, len(x)) // 3).median()


def normal_movement(x):
    """The larger of the spread around a one-year median and the typical month-to-month change of the monthly median."""
    daily = robust_scale((x - rolling_level(x, NOISE_WINDOW)).to_numpy())
    monthly = 1.4826 * np.median(np.abs(x.resample("MS").median().diff().dropna()))
    return max(daily, monthly)


def change_points(x):
    """Dates where a new regime starts in the raw balance x (no missing values)."""
    if len(x) < 3 * MIN_SIZE:
        return []
    z = (x.to_numpy() / normal_movement(x)).reshape(-1, 1)
    breaks = rpt.Pelt(model="l1", min_size=MIN_SIZE, jump=JUMP).fit(z).predict(pen=PEN_CHOSEN * np.log(len(z)))
    return [x.index[b] for b in breaks[:-1]]


def change_point_rows(acc):
    """Every change point of one account at every cut, found with the history before the cut only."""
    rows = []
    for cut_day in origins:
        x = bal.loc[acc, :cut_day].dropna()
        if len(x) < 3 * MIN_SIZE:
            continue
        noise = normal_movement(x)
        for d in change_points(x):
            before = float(x.loc[:d - pd.Timedelta(days=1)].tail(MIN_SIZE).median())
            after = float(x.loc[d:].head(MIN_SIZE).median())
            rows.append({"account": acc, "cut": cut_day, "change_point": d, "median_before": before,
                         "median_after": after, "change_eur": after - before,
                         "direction": "up" if after > before else "down", "normal_movement": noise})
    return rows


cp_rows = Parallel(n_jobs=N_JOBS)(delayed(change_point_rows)(a) for a in bal.index)
cps = pd.DataFrame([r for rows in cp_rows for r in rows])
cps["units"] = cps.change_eur.abs() / cps.normal_movement
print(f"{len(cps)} change points over the {len(origins)} cuts ({time.time() - t_start:.0f}s)")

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


def events_for(acc):
    rows = []
    for cut_day in origins:
        x = bal.loc[acc, :cut_day].dropna()
        if len(x) < 3 * MIN_SIZE:
            continue
        g = cps[(cps.account == acc) & (cps.cut == cut_day)]
        for e in account_events(g, x):
            rows.append({"account": acc, "cut": cut_day, **e})
    return rows


ev_rows = Parallel(n_jobs=N_JOBS)(delayed(events_for)(a) for a in bal.index)
events = pd.DataFrame([r for rows in ev_rows for r in rows])
print(f"{len(events)} events ({time.time() - t_start:.0f}s)")

# %%
SPEED_WINDOW = 30           # days on either side of a change where its speed is measured
ACTIVITY_DAYS = 90          # days before a change used for its activity
ACTIVITY_AFTER_DAYS = 365   # days after a change used for activity (fewer when the cut comes first)
RETURN_SHARE = 0.25         # back to within this share of the change from the old level counts as a return
RETURN_DAYS = 180           # a return counts only within this many days after the move is complete
LEFT_MAX = 0.10             # a drop that leaves at most this share of the old level empties the account
STOP_RATIO = 0.5            # activity after below this share of the activity before means the account stopped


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


def parked_money(d, back_share=RETURN_SHARE):
    """True for a drop that takes the account back to where it was before its last rise, and for that rise."""
    parked = pd.Series(False, index=d.index)
    singles = d[d.type.isin(["level change", "recent change", "peak"])].sort_values("start")
    for _, g in singles.groupby(["account", "cut"]):
        rise = None
        for i, r in g.iterrows():
            if r.direction == "up":
                rise = (i, r)
            elif rise is not None and r.type != "peak":
                j, up = rise
                if abs(r.level_after - up.level_before) <= back_share * abs(up.size_eur):
                    parked[i] = True
                    if up.type != "peak":
                        parked[j] = True
    return parked


def classify(d, left_max=LEFT_MAX, stop_ratio=STOP_RATIO):
    """Type of every event in the table of measures `d`."""
    normal = d.size_eur.abs() / d.units
    held_money = d.level_before >= LARGE_UNITS * normal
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


desc_rows = Parallel(n_jobs=N_JOBS)(delayed(describe_account)(a) for a in bal.index)
described = pd.DataFrame([r for rows in desc_rows for r in rows])
described["kind"] = classify(described)
described["provisional"] = described.type == "recent change"
print(f"{len(described)} typed events ({time.time() - t_start:.0f}s)")

# %%
NEW_LEVEL_DAYS = 180        # a change of level in this many days before the cut makes the level new
TREND_RECENT_DAYS = 90      # a trend that ended this many days before the cut is still going
LEVEL_KINDS = ["moved up", "partial drop", "drained, still active", "parked and left"]


def account_state(acc):
    """State of one account at every cut (as in the previous section), plus the dates of its last trend."""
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
        elif last_move is not None and (cut_day - pd.Timestamp(last_move.start)).days <= NEW_LEVEL_DAYS:
            state = "new level"
        elif len(trends) and (cut_day - pd.Timestamp(trends.end.max())).days <= TREND_RECENT_DAYS:
            state = "steady trend"
        else:
            state = "no recent change"
        last_trend = trends.loc[pd.to_datetime(trends.end).idxmax()] if len(trends) else None
        rows.append({"account": acc, "cut": cut_day, "state": state,
                     "last_change": pd.Timestamp(last_move.start) if last_move is not None else pd.NaT,
                     "last_change_kind": last_move.kind if last_move is not None else None,
                     "provisional": bool(last_move.provisional) if last_move is not None else False,
                     "trend_start": pd.Timestamp(last_trend.start) if last_trend is not None else pd.NaT,
                     "trend_end": pd.Timestamp(last_trend.end) if last_trend is not None else pd.NaT,
                     "trend_direction": last_trend.direction if last_trend is not None else None})
    return rows


state_rows = Parallel(n_jobs=N_JOBS)(delayed(account_state)(a) for a in bal.index)
states = pd.DataFrame([r for rows in state_rows for r in rows])
state_counts = states.pivot_table(index="state", columns="cut", values="account", aggfunc="count").fillna(0).astype(int)
state_counts.columns = [str(c.date()) for c in state_counts.columns]
print(f"Accounts in each state, by cut ({time.time() - t_start:.0f}s):")
display(state_counts)

# %% [markdown]
# ## 4. The pipeline we start from
#
# The reference is the pipeline adopted in the anomaly-segmentation section: the segment rule of Sprint 1 without the
# 20% flag (near-zero or overdraft, stable positive, volatile positive, dormant), the last balance for the accounts
# that drained and stopped, and, for the near-zero accounts, the calendar profile with the recent-range guard only.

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




seg_by_fold = {o: segments(B[:, :cut[o]]) for o in TUNING}
drained_by_fold = {}
for o in TUNING:
    s = states[states.cut == o].set_index("account").reindex(bal.index)
    drained_by_fold[o] = (s["state"] == "drained and stopped").to_numpy()
ADOPTED_GUARDS = (True, False)              # recent-range guard on, level-shift guard off
display(pd.DataFrame({fold_name(o): pd.Series(seg_by_fold[o]).value_counts() for o in TUNING}).fillna(0).astype(int))

# %% [markdown]
# ## 5. The pieces of the pipeline
#
# These are the pieces of section 12 of notebook 02, copied without change: the calendar profile of the near-zero
# accounts with its gate tuned on the two windows before the cut and the per-account choice between the guarded
# profile, zero and the last balance; the ARIMA without season for the stable accounts; and the global LightGBM with
# small forecasts set to zero for the volatile accounts. The only change is that the ARIMA can now start its history
# on a different day for each account.

# %%
_profile_cache = {}


def profile_parts(end, M=365, tol=2, start=None):
    """For the HORIZON days after column `end`: calendar-profile level and the share of past same-day balances that have
    the same sign as it. Uses columns before `end` only (notebook 02, section 8). When `start` is given, each account
    only uses its balances from column start[i] on, kept between MIN_REGIME_DAYS and M days before `end`."""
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


def tune_gate(e, m, start=None):
    """Gate threshold and profile factor for the cut e, tuned on the two windows before it using accounts in m."""
    inner = [(e - 60, profile_parts(e - 60, start=start)), (e - 30, profile_parts(e - 30, start=start))]
    scores = {(q, sh): sum(100 * np.mean(ape(B[m, ie:ie + HORIZON], gated(P, C, q, sh)[m])) for ie, (P, C) in inner)
              for q in Q_GRID for sh in S_GRID}
    return min(scores, key=scores.get)


def near_options(e, q, sh, guard=GUARDS_ON, start=None):
    """The three near-zero forecasts for the HORIZON days after column e, stacked as (accounts, HORIZON, 3)."""
    T = B[:, :e]
    P, C = profile_parts(e, start=start)
    G = gated(P, C, q, sh)
    if guard[0]:
        G = recent_range_guard(G, T)
    if guard[1]:
        G = level_shift_guard(G, T)
    return np.stack([G, np.zeros_like(G), np.repeat(T[:, -1:], HORIZON, 1)], axis=2)


def near_choice(e, q, sh, guard=GUARDS_ON, start=None):
    """Per account: index of the near-zero option with the lowest MAPE summed over the two windows before e."""
    score = np.zeros((N_ACC, len(NEAR_OPTIONS)))
    for ie in (e - 60, e - 30):
        opts = near_options(ie, q, sh, guard, start)
        Ain = B[:, ie:ie + HORIZON]
        for k in range(len(NEAR_OPTIONS)):
            score[:, k] += np.nan_to_num(mape_per_account(Ain, opts[:, :, k]), nan=0.0)
    return score.argmin(1)


def near_forecast(e, tune_mask, guard=GUARDS_ON, start=None):
    """Near-zero forecast of every account (only used for the accounts of the near-zero group). With `start`, the
    calendar profile uses only the current regime of each account."""
    q, sh = tune_gate(e, tune_mask, start)
    opts = near_options(e, q, sh, guard, start)
    pick = near_choice(e, q, sh, guard, start)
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


def arima_forecast(e, mask, start=None):
    """AutoARIMA without season, fitted per account (accounts in mask) on the FIT_DAYS days before column e, or, when
    `start` is given, from column start[i] of each account onwards (never more than FIT_DAYS days)."""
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


vol_fc, arima_fc = {}, {}
for o in TUNING:
    e = cut[o]
    vol_fc[o] = volatile_forecast(e, seg_by_fold[o] == "volatile positive")
    arima_fc[o] = arima_forecast(e, seg_by_fold[o] == "stable positive")
    print(f"{fold_name(o)}: LightGBM and ARIMA done ({time.time() - t_start:.0f}s)")


def adopted_pipeline(o, arima=None, near_start=None):
    """The pipeline adopted in the anomaly-segmentation section: Sprint 1 segments without the 20% flag, the recent-range
    guard only, and the last balance for the drained and stopped accounts. `arima` replaces the ARIMA forecasts;
    `near_start` makes the calendar profile of the near-zero accounts use only the current regime."""
    e = cut[o]
    T = B[:, :e]
    seg = seg_by_fold[o]
    F = np.repeat(T[:, -1:], HORIZON, 1).astype(float)              # dormant and drained: last balance
    near = seg == "near-zero / overdraft"
    F[near] = near_forecast(e, near, ADOPTED_GUARDS, near_start)[near]
    st, vo = seg == "stable positive", seg == "volatile positive"
    F[st] = (arima_fc[o] if arima is None else arima)[st]
    F[vo] = vol_fc[o][vo]
    F[drained_by_fold[o]] = T[drained_by_fold[o], -1:]
    return F

# %% [markdown]
# ## 6. Where does the current regime of each account begin?
#
# A change of level is **large** when the level after it differs from the level before it by at least three times the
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
        m = seg_by_fold[o] == sname
        d = days[m]
        hist_rows.append({"fold": fold_name(o), "segment": sname, "accounts": int(m.sum()),
                          "history shortened": int((d < FIT_DAYS).sum()),
                          "at the 90-day minimum": int((d == MIN_REGIME_DAYS).sum()),
                          "median days of history (shortened only)": float(np.median(d[d < FIT_DAYS])) if (d < FIT_DAYS).any() else np.nan})
history = pd.DataFrame(hist_rows)
display(history)
save_result(history, "03_regime_history_length", "Per tuning fold and segment: accounts whose history is shortened "
            "to the current regime (last large change, 90 to 365 days)", index=False)

# %% [markdown]
# ## 7. First piece: the ARIMA of the stable accounts
#
# The ARIMA learns from the last 365 days the level, the short-term dynamics and, through its differencing, the
# average drift of each account. When the account changed level during that year, the drift mixes the two regimes:
# account 204, for instance, went into January 2022 with the slope of a whole year of slow decline. We fit the same
# ARIMA on the current regime only and change nothing else in the pipeline.

# %%
arima_regime = {}
for o in TUNING:
    m = seg_by_fold[o] == "stable positive"
    arima_regime[o] = arima_forecast(cut[o], m, start=starts[o])
    print(f"{fold_name(o)}: ARIMA on the current regime done ({time.time() - t_start:.0f}s)")

REF = "adopted pipeline (ARIMA on 365 days)"
CAND = "ARIMA on the current regime"
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
fc = {o: {REF: adopted_pipeline(o), CAND: adopted_pipeline(o, arima=arima_regime[o]),
          "naive (last value)": np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1)} for o in TUNING}
SYSTEMS = list(fc[TUNING[0]])
sums = {name: {o: account_sums(actual[o], fc[o][name]) for o in TUNING} for name in SYSTEMS}

rows = []
for o in TUNING:
    st = seg_by_fold[o] == "stable positive"
    short = st & (cut[o] - starts[o] < FIT_DAYS)
    for name in SYSTEMS:
        for scope, m in (("all accounts", np.ones(N_ACC, bool)), ("stable accounts", st),
                         ("stable, history shortened", short), ("stable, history unchanged", st & ~short)):
            rows.append({"fold": fold_name(o), "system": name, "scope": scope, "accounts": int(m.sum()),
                         **evaluate(actual[o][m], fc[o][name][m])})
        rows.append({"fold": fold_name(o), "system": name, "scope": "all accounts, without the largest contributor",
                     "accounts": N_ACC - 1, **metrics_without_top(actual[o], fc[o][name])})
res = pd.DataFrame(rows)
summary = res.groupby(["scope", "system"], sort=False)[["accounts"] + METRICS].mean()
display(summary.round(1))
print("Official MAPE by fold, all accounts:")
display(res[res.scope == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)").round(1))
save_result(res, "03_regime_arima_by_fold", "ARIMA on the current regime against the adopted pipeline: all measures "
            "by tuning fold, on all accounts and on the stable accounts with and without a shortened history",
            index=False)

# %% [markdown]
# Rule 12 compares the candidate with the reference on all accounts. We report the bootstrap interval of every
# difference, but the verdict below does not depend on it: a change is accepted when it lowers the official MAPE,
# does not raise the median per-account MAPE or the MAPE on balances of at least €100, and wins in at least three of
# the four tuning folds. The verdict with the interval condition is shown next to it.

# %%
def rule12_no_ci(comp, wins, n_folds):
    d = comp["difference"]
    return bool(d["MAPE (official)"] < 0 and d["median per-account MAPE"] <= 0 and d[M100] <= 0
                and wins >= n_folds - 1)


comp, wins, nf = compare(sums[CAND], sums[REF])
stable_masks = {o: seg_by_fold[o] == "stable positive" for o in TUNING}
comp_st, wins_st, _ = compare(sums[CAND], sums[REF], stable_masks)
verdict = pd.DataFrame([{"scope": "all accounts", "folds won (of 4)": wins,
                         "accepted (rule 12 without the interval)": rule12_no_ci(comp, wins, nf),
                         "accepted (rule 12 with the interval)": rule12(comp, wins, nf)},
                        {"scope": "stable accounts only", "folds won (of 4)": wins_st,
                         "accepted (rule 12 without the interval)": rule12_no_ci(comp_st, wins_st, nf),
                         "accepted (rule 12 with the interval)": rule12(comp_st, wins_st, nf)}]).set_index("scope")
print("Candidate minus reference (negative is better), mean over the four tuning folds:")
display(comp.round(2))
print("Stable accounts only:")
display(comp_st.round(2))
display(verdict)
save_result(pd.concat([comp.assign(scope="all accounts"), comp_st.assign(scope="stable accounts")])
            .reset_index(names="measure"), "03_regime_arima_bootstrap",
            "ARIMA on the current regime minus the adopted pipeline: difference and 95% bootstrap interval by measure",
            index=False)
save_result(verdict, "03_regime_arima_decision", "Rule 12 for the ARIMA on the current regime, with and without the "
            "bootstrap interval condition")

# %% [markdown]
# To see what the shorter history does in practice we plot, for the stable accounts whose history was shortened, the
# three that gain most and the three that lose most from it, pooling the four tuning folds.

# %%
gain_rows = []
for o in TUNING:
    st = seg_by_fold[o] == "stable positive"
    short = st & (cut[o] - starts[o] < FIT_DAYS)
    n = sums[REF][o]["n"].sum()
    contrib = 100 * (sums[CAND][o]["ape"] - sums[REF][o]["ape"]) / n
    for i in np.where(short)[0]:
        gain_rows.append({"fold": fold_name(o), "o": o, "i": i, "account": bal.index[i],
                          "days of history": int(cut[o] - starts[o][i]), "contribution (p.p.)": contrib[i]})
gains = pd.DataFrame(gain_rows).sort_values("contribution (p.p.)")
display(gains.drop(columns=["o", "i"]).head(5).round(2))
display(gains.drop(columns=["o", "i"]).tail(5).round(2))
save_result(gains.drop(columns=["o", "i"]), "03_regime_arima_per_account", "Stable accounts with a shortened "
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
        ax.plot(bal.columns[e:e + HORIZON], fc[r.o][REF][r.i], lw=1.2, ls="--", color="tab:orange",
                label="ARIMA on 365 days")
        ax.plot(bal.columns[e:e + HORIZON], fc[r.o][CAND][r.i], lw=1.2, color="tab:green",
                label="ARIMA on the current regime")
        ax.set_title(f"Account {r.account}, fold {r.fold}: {r[6]:+.2f} p.p. of official MAPE "
                     f"({r[5]} days of history)", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left")
    plt.tight_layout()
    FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "sprint3"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "03_regime_arima_examples.png", dpi=110)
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
# ## 8. Second piece: the calendar profile of the near-zero accounts
#
# The near-zero accounts are forecast with a calendar profile: for each day ahead, the MAPE-weighted median of the
# balances on the same days of the month (within two days) over the last 365 days, kept only when the sign of past
# balances agrees often enough. This is where most of the official MAPE comes from, and where the most accounts get a
# shorter history. We now build the profile only from the current regime of each account, with the same limits of 90
# and 365 days, and change nothing else. The gate and the per-account choice are tuned as before, on the two windows
# before the cut, with the profile built the same way.

# %%
CAND_P = "profile on the current regime"
for o in TUNING:
    fc[o][CAND_P] = adopted_pipeline(o, near_start=starts[o])
    print(f"{fold_name(o)}: profile on the current regime done ({time.time() - t_start:.0f}s)")
SYSTEMS = list(fc[TUNING[0]])
sums[CAND_P] = {o: account_sums(actual[o], fc[o][CAND_P]) for o in TUNING}

rows_p = []
for o in TUNING:
    nz = seg_by_fold[o] == "near-zero / overdraft"
    short = nz & (cut[o] - starts[o] < FIT_DAYS)
    for name in (REF, CAND_P):
        for scope, m in (("all accounts", np.ones(N_ACC, bool)), ("near-zero accounts", nz),
                         ("near-zero, history shortened", short), ("near-zero, history unchanged", nz & ~short)):
            rows_p.append({"fold": fold_name(o), "system": name, "scope": scope, "accounts": int(m.sum()),
                           **evaluate(actual[o][m], fc[o][name][m])})
        rows_p.append({"fold": fold_name(o), "system": name, "scope": "all accounts, without the largest contributor",
                       "accounts": N_ACC - 1, **metrics_without_top(actual[o], fc[o][name])})
res_p = pd.DataFrame(rows_p)
display(res_p.groupby(["scope", "system"], sort=False)[["accounts"] + METRICS].mean().round(1))
print("Official MAPE by fold, all accounts:")
display(res_p[res_p.scope == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)").round(1))
save_result(res_p, "03_regime_profile_by_fold", "Calendar profile on the current regime against the adopted pipeline: "
            "all measures by tuning fold, on all accounts and on the near-zero accounts with and without a shortened "
            "history", index=False)

comp_p, wins_p, nf = compare(sums[CAND_P], sums[REF])
nz_masks = {o: seg_by_fold[o] == "near-zero / overdraft" for o in TUNING}
comp_pn, wins_pn, _ = compare(sums[CAND_P], sums[REF], nz_masks)
verdict_p = pd.DataFrame([{"scope": "all accounts", "folds won (of 4)": wins_p,
                           "accepted (rule 12 without the interval)": rule12_no_ci(comp_p, wins_p, nf),
                           "accepted (rule 12 with the interval)": rule12(comp_p, wins_p, nf)},
                          {"scope": "near-zero accounts only", "folds won (of 4)": wins_pn,
                           "accepted (rule 12 without the interval)": rule12_no_ci(comp_pn, wins_pn, nf),
                           "accepted (rule 12 with the interval)": rule12(comp_pn, wins_pn, nf)}]).set_index("scope")
print("Candidate minus reference (negative is better), mean over the four tuning folds:")
display(comp_p.round(2))
print("Near-zero accounts only:")
display(comp_pn.round(2))
display(verdict_p)
save_result(pd.concat([comp_p.assign(scope="all accounts"), comp_pn.assign(scope="near-zero accounts")])
            .reset_index(names="measure"), "03_regime_profile_bootstrap",
            "Calendar profile on the current regime minus the adopted pipeline: difference and 95% bootstrap interval "
            "by measure", index=False)
save_result(verdict_p, "03_regime_profile_decision", "Rule 12 for the calendar profile on the current regime, with "
            "and without the bootstrap interval condition")

# %%
gain_rows_p = []
for o in TUNING:
    nz = seg_by_fold[o] == "near-zero / overdraft"
    short = nz & (cut[o] - starts[o] < FIT_DAYS)
    n = sums[REF][o]["n"].sum()
    contrib = 100 * (sums[CAND_P][o]["ape"] - sums[REF][o]["ape"]) / n
    for i in np.where(short)[0]:
        gain_rows_p.append({"fold": fold_name(o), "o": o, "i": i, "account": bal.index[i],
                            "days of history": int(cut[o] - starts[o][i]), "contribution (p.p.)": contrib[i]})
gains_p = pd.DataFrame(gain_rows_p).sort_values("contribution (p.p.)")
c = gains_p["contribution (p.p.)"]
print(f"{len(gains_p)} near-zero cases with a shortened history: {(c < 0).sum()} improve, {(c > 0).sum()} get worse, "
      f"{(c == 0).sum()} unchanged")
display(gains_p.drop(columns=["o", "i"]).head(5).round(2))
display(gains_p.drop(columns=["o", "i"]).tail(5).round(2))
save_result(gains_p.drop(columns=["o", "i"]), "03_regime_profile_per_account", "Near-zero accounts with a shortened "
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
        ax.plot(bal.columns[e:e + HORIZON], fc[r.o][REF][r.i], lw=1.2, ls="--", color="tab:orange",
                label="profile on 365 days")
        ax.plot(bal.columns[e:e + HORIZON], fc[r.o][CAND_P][r.i], lw=1.2, color="tab:green",
                label="profile on the current regime")
        ax.set_title(f"Account {r.account}, fold {r.fold}: {r[6]:+.2f} p.p. of official MAPE "
                     f"({r[5]} days of history)", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_regime_profile_examples.png", dpi=110)
    plt.show()

# %% [markdown]
# The profile on the current regime does a little better on average, on every measure: over the four tuning folds
# it changes the official MAPE by −0.51 points (95% interval −2.68 to +1.22), the median per-account MAPE by −0.35
# points, the MAPE on balances of at least €100 by −0.66 points (−1.66 to −0.10) and the mean absolute error by
# −€12 (−€41 to −€0.3). On the near-zero accounts whose history was shortened (about 78 of 202 in each fold) the
# official MAPE falls from 140% to 132%. It wins in only two of the four folds, though, so rule 12 rejects it with or
# without the interval condition.
#
# The gain on the official MAPE is fragile. One account (402) contributes −3.0 points in the October fold, more than
# the whole mean gain; without it the official MAPE would turn into a small loss. The plots show that the largest
# gains do not come from a better profile but from a different per-account choice: with the shorter history, accounts
# 402 and 442 moved from the last balance to zero or a lower profile just before they emptied. The largest losses come
# from a 90-day profile that repeats a recent peak in the next month (accounts 316 and 21). And some near-zero accounts
# whose history did not change get slightly worse (104.6% to 107.2%), because the gate of the profile is tuned on all
# near-zero accounts together, so changing the profile of some moves the gate for all.
#
# We do not adopt it. We keep it as the first candidate to test again if the final evaluation is in euros, where the
# gain is outside what luck would give, or if the final pipeline (T19) combines several small improvements. We did not
# try further variants (for instance, keeping the gate tuned on the full-year profile), because each new attempt on
# the same four folds raises the chance of finding a gain by luck.

# %% [markdown]
# ## What we take from this section
#
# We asked whether the models should learn only from the current regime of each account, cut at its last large change
# of level, with between 90 and 365 days of history. About a third of the accounts in each fold had a large change in
# the year before the cut and got a shorter history.
#
# For the ARIMA of the stable accounts the answer is no: the official MAPE does not move (+0.06 points), the error in
# euros gets worse (+€108) and the gains and losses of individual accounts cancel. A year of history teaches the ARIMA
# that the balance returns towards its usual level after a salary peak, and a shorter history loses that. For the
# calendar profile of the near-zero accounts the answer is not yet: every measure improves a little on average, and
# clearly so on balances of at least €100 and in euros, but it wins in only two of the four folds and its gain on the
# official MAPE rests on one account. Neither change enters the pipeline; the profile on the current regime is kept as
# a candidate for an evaluation in euros.
#
# Together with the anomaly-segmentation section, this tells us that the models of Sprint 2 already adapt to changes of
# level on their own. The remaining error of the near-zero accounts comes from the timing of money coming in and going
# out, which is what the payday and calendar work (T10, T11, T24) addresses, rather than from the level the models
# learn.

# %%
index = pd.DataFrame(saved_files)
display(index)
print(f"Total run time: {(time.time() - t_start) / 60:.1f} min")
