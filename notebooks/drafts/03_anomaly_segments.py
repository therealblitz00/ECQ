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
# # Sprint 3 draft · Anomaly segmentation
#
# Draft for the section of notebook 03 that replaces the 20% rule of Sprint 2 with a segmentation based on what
# happened to each account. Before the usual segments, every account is placed by its state at the cut: drained and
# stopped, on a new level after a change, in a steady trend, or with no recent change. Only the last group goes through
# the segment rule of Sprint 1, now without the 20% condition. We then ask whether the new pipeline forecasts better
# than the one of Sprint 2, and where any difference comes from.
#
# The draft runs from the CSV of balances alone, like every notebook of the project, so it recomputes the change points
# and the account states of the two previous sections, and the parts of the Sprint 2 pipeline it needs. It is not a
# deliverable: its code and text move into notebook 03.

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
# ## 3. The state of each account, as in the two previous sections
#
# We repeat, without changing anything, the change points of the change-point section (`ruptures` with PELT and the
# `l1` cost on the balance divided by the account's normal movement, regimes of at least 30 days, a 5-day grid and a
# penalty of 5 times log(n)) and the events, measures, types and states of the section on drains and level changes.
# The only addition is that the state now keeps the dates of the last trend, which the trend forecasts of section 6
# need. This is the slowest part of the draft (about ten minutes on the medium dataset).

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
# ## 4. The new segmentation
#
# Each account now gets one group at each cut. The anomaly groups come first and are kept apart:
#
# - **drained and stopped**;
# - **new level, 30 days or more**: the last change of level happened between 30 and 180 days before the cut, so the
#   detector has dated it;
# - **new level, last 30 days**: the change is in the blind spot of the detector, flagged by the median of the last 7
#   days, and provisional; we do not know its exact day yet;
# - **steady trend**.
#
# The accounts with no recent change go through the segment rule of Sprint 1 (dormant, near-zero or overdraft, stable
# positive, volatile positive) without the 20% condition that Sprint 2 added. That condition moved a stable account to
# the near-zero group when its lowest balance of the last year had been below 20% of its median. It was a hand-made
# detector of change, chosen on the same folds where it was scored; the states of the previous section now do that
# job with a method we can describe and test.

# %%
SPECIAL = ["drained and stopped", "new level, 30 days or more", "new level, last 30 days", "steady trend"]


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
    """Sprint 2: the Sprint 1 rule plus the 20% flag (stable accounts whose lowest balance of the last year was below
    20% of their median go to the near-zero group)."""
    seg = segments(T)
    R = T[:, -365:]
    ratio = np.nanmin(R, 1) / np.nanmedian(R, 1)
    seg[(seg == "stable positive") & (ratio < FLAG_RATIO)] = "near-zero / overdraft"
    return seg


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
save_result(sizes, "03_anomaly_group_sizes", "Accounts in each group of the new segmentation (anomaly groups, then "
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
save_result(cross, "03_anomaly_group_vs_sprint2", "Sprint 2 segment against the new group, accounts summed over "
            "the four tuning folds")
save_result(moves, "03_anomaly_group_changes", "Per cut: accounts that change group against Sprint 2, and what "
            "happened to the accounts flagged by the 20% rule")

# %% [markdown]
# Most of the accounts that the 20% flag sent to the near-zero group are back in the stable group, so we look at them.
# For the last tuning cut we plot the four that spent the fewest days below 20% of their median during the last year
# and the four that spent the most, with the 30 days that followed the cut.

# %%
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "sprint3"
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
save_result(flagged_back, "03_rule20_flagged_now_stable", "Accounts flagged by the 20% rule that are stable under "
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
fig.savefig(FIGURES_DIR / "03_rule20_flagged_accounts.png", dpi=110)
plt.show()

# %% [markdown]
# None of these accounts looks anomalous. They are salary accounts: the balance jumps when the salary arrives and
# falls until the next one. In one month the balance fell lower than usual, or the low days belong to a level that
# ended almost a year before the cut, and that was enough for the flag to treat the account as near zero for a whole
# year. The one account that is drifting towards zero (349) is still cyclical; it is hard to forecast, not anomalous.
#
# Section 9 measures what dropping the flag does on its own (the pipeline "Sprint 1 rule, no 20% flag" against
# Sprint 2). Over the four tuning folds it changes the official MAPE by +1.6 points (95% interval −0.6 to +4.8), the
# median per-account MAPE by −1.4 points (−2.9 to +0.3) and the mean absolute error by −€28 (−€67 to +€1). None of the
# differences can be told apart from luck. The flag was chosen while looking at the folds where it was scored, and the
# accounts it catches are mostly ordinary salary accounts that touched the threshold once. **We drop the 20% flag** and
# keep the simpler rule. Strictly, rule 12 accepts a change only when it wins; here we apply it to a rule that should
# not have entered without passing it, and between two versions that do equally well we keep the one that was not
# tuned on the test folds.

# %% [markdown]
# ## 5. The Sprint 2 pipeline, rebuilt
#
# To compare like with like we rebuild the pipeline of Sprint 2 (section 12 of notebook 02) with the same pieces:
# near-zero accounts get the gated calendar profile with its gate tuned on the two windows before the cut, the two
# guards, and the per-account choice between the guarded profile, zero and the last balance; stable accounts get the
# ARIMA without season; volatile accounts get the global LightGBM with small forecasts set to zero; dormant accounts get
# the last balance. Each piece depends on the cut and on which accounts are in its group, so we compute the expensive
# ones once per fold. The 20% flag only moves accounts from the stable group to the near-zero one, so the volatile
# group, and with it the LightGBM, is the same with and without the flag. The ARIMA is fitted on every account that is
# stable under the Sprint 1 rule, which covers both versions.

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


vol_fc, arima_fc = {}, {}
for o in TUNING:
    e = cut[o]
    base = groups[o][1]
    vol_fc[o] = volatile_forecast(e, base == "volatile positive")
    arima_fc[o] = arima_forecast(e, base == "stable positive")
    print(f"{fold_name(o)}: LightGBM and ARIMA done ({time.time() - t_start:.0f}s)")


def assemble(o, seg, tune_mask, guard=GUARDS_ON):
    """Segment pipeline of Sprint 2 for the segment labels seg (accounts in other groups keep the last balance)."""
    e = cut[o]
    T = B[:, :e]
    F = np.repeat(T[:, -1:], HORIZON, 1).astype(float)              # dormant: last balance
    near = seg == "near-zero / overdraft"
    F[near] = near_forecast(e, tune_mask, guard)[near]
    st, vo = seg == "stable positive", seg == "volatile positive"
    F[st] = arima_fc[o][st]
    F[vo] = vol_fc[o][vo]
    return F

# %% [markdown]
# ## 6. Forecasts for the anomaly groups
#
# Each anomaly group needs its own forecast. We fixed the default of each group before looking at any result, from
# what the previous sections taught us, and we score the alternatives next to it.
#
# - **Drained and stopped**: the last balance, which is exact for an account that no longer moves. Alternative: zero.
# - **New level, 30 days or more**: the median since the change, which uses only the new level and as many days of it
#   as there are. Alternatives: the median of the last 30 days (which the change-point section found slightly better,
#   on two folds and without a bootstrap) and the normal segment of the account, as if the change had not happened.
# - **New level, last 30 days**: here the median of the last 30 days mixes the old level with the new one, and the date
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
# - **Steady trend**: a forecast that continues the trend. The level is the median of the last 30 days, which is less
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
# ## 7. The pipelines we compare
#
# We score four versions of the whole pipeline on every account of the four tuning folds, with the last balance and
# the median of the last 30 days as references:
#
# - **Sprint 2**: the rebuilt pipeline, with the 20% flag;
# - **Sprint 1 rule, no 20% flag**: the same strategies, segments by the Sprint 1 rule; it shows what dropping the flag
#   does on its own;
# - **no 20% flag, drained accounts on last balance**: the previous version with the one anomaly forecast we adopt
#   (section 8), which is the version this section hands on to the final pipeline;
# - **T3 (anomaly groups)**: the anomaly groups with their default forecasts, and the Sprint 1 rule without the flag
#   for the rest; the gate of the near-zero profile is tuned on the near-zero accounts with no recent change;
# - **T3 without guards**, **T3, range guard only** and **T3, level-shift guard only**: the review of the two guards of
#   Sprint 2, which were hand-made detectors of change of the same kind as the 20% flag.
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

fc = {}                     # fc[fold][system] = forecast matrix
opt_fc = {}                 # opt_fc[fold][option] = forecast matrix for the anomaly groups
extras = {}
for o in TUNING:
    e = cut[o]
    T = B[:, :e]
    grp, base = groups[o]
    s2 = seg_s2[o]
    no_change = ~np.isin(grp, SPECIAL)
    F_s2 = assemble(o, s2, s2 == "near-zero / overdraft")
    F_s1 = assemble(o, base, base == "near-zero / overdraft")
    opts, extras[o] = anomaly_options(o, grp)
    opts["normal segment"] = F_s1
    near_base = (base == "near-zero / overdraft")[:, None]
    for name in ("median since the change", "median since the estimated day"):
        opts[name + KEEP_NEAR] = np.where(near_base, F_s1, opts[name])
    opt_fc[o] = opts

    def t3(guard):
        F = assemble(o, base, (base == "near-zero / overdraft") & no_change, guard)
        for g, name in DEFAULT.items():
            m = grp == g
            F[m] = opts[name][m]
        return F

    def adopted(guard):
        F = F_s1.copy() if guard == GUARDS_ON else assemble(o, base, base == "near-zero / overdraft", guard)
        drained = grp == "drained and stopped"
        F[drained] = opts["last balance"][drained]
        return F

    fc[o] = {"naive (last value)": np.repeat(T[:, -1:], HORIZON, 1),
             "median of last 30 days": opts["median of last 30 days"],
             PIPE_S2: F_s2, PIPE_S1: F_s1, PIPE_ADOPTED: adopted(GUARDS_ON),
             **{name: adopted(g) for name, g in ADOPTED_GUARD_VARIANTS.items()},
             PIPE_T3: t3(GUARDS_ON),
             **{name: t3(g) for name, g in GUARD_VARIANTS.items()}}
    print(f"{fold_name(o)}: pipelines assembled ({time.time() - t_start:.0f}s)")

SYSTEMS = list(fc[TUNING[0]])
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
sums = {name: {o: account_sums(actual[o], fc[o][name]) for o in TUNING} for name in SYSTEMS}

# %% [markdown]
# ## 8. Which forecast for each anomaly group?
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
                             **evaluate(actual[o][m], F[m])})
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
save_result(grp_res, "03_anomaly_group_forecasts_by_fold", "Per anomaly group, forecast and tuning fold: all "
            "measures on the accounts of the group", index=False)
save_result(grp_summary, "03_anomaly_group_forecasts", "Per anomaly group and forecast: mean over the four tuning "
            "folds, with the Sprint 2 forecast of the same accounts")
save_result(grp_cmp, "03_anomaly_group_forecasts_bootstrap", "Per anomaly group and forecast: paired difference "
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
# ### What we take from the anomaly groups
#
# On the official MAPE, no new forecast beats what Sprint 2 already gave the same accounts, with one exception. The
# reason is the asymmetry of the measure: on a balance of €10, forecasting €0 costs 91% and forecasting €1,000 costs
# 9,000%. Many accounts on a new level live near zero, and a median of their recent balances lands above the actual
# balance on enough days to dominate the score. The models of Sprint 2 (ARIMA for the stable accounts, LightGBM for the
# volatile ones) already follow the most recent balances, so they adapt to a change of level on their own; a median
# since the change adds little that they do not already see.
#
# We take two decisions from this section.
#
# - **Drained and stopped accounts get the last balance.** Their official MAPE falls from 41% (Sprint 2) to 1.8%, and
#   the mean error from about €3,100 to €140. The group has only three cases over the four tuning folds, so no
#   bootstrap can support the choice; we adopt it because it is the natural forecast for an account that no longer
#   moves, and we say that the evidence is thin.
# - **The forecasts based on medians are kept as the alternative for an evaluation in euros.** In both new-level groups
#   most of them lower the mean absolute error against Sprint 2, by about €1,300 to €5,000 per account and day, with
#   wide intervals. The clearest
#   case is the median since the estimated day of the change for the accounts whose change happened in the last
#   30 days, with the near-zero accounts left on their own strategy: −€2,051, with a 95% interval below zero. It costs
#   22 points of official MAPE, so it does not enter the pipeline while the official measure is the MAPE. If the final
#   evaluation turns out to be in euros (the open question of the €224 reference), it is the first candidate to test.
#
# The trend forecasts all lose to the ARIMA of Sprint 2, including the damped trend (16.1% against 11.5%). The
# compounded daily rate, which reads the trend as a percentage, explodes on accounts with small balances (19,295%) and
# is rejected.

# %% [markdown]
# ## 9. The whole pipeline: does the new segmentation forecast better?
#
# We now score every version on all accounts, fold by fold, with and without the account that contributes most to the
# error of each fold, and apply rule 12 against Sprint 2.

# %%
all_rows = []
for o in TUNING:
    for name in SYSTEMS:
        all_rows.append({"fold": fold_name(o), "system": name, "version": "all accounts",
                         **evaluate(actual[o], fc[o][name])})
        all_rows.append({"fold": fold_name(o), "system": name, "version": "without the largest contributor",
                         **metrics_without_top(actual[o], fc[o][name])})
overall = pd.DataFrame(all_rows)
for v in ("all accounts", "without the largest contributor"):
    print(f"\n=== {v} (mean over the four tuning folds) ===")
    display(overall[overall.version == v].groupby("system", sort=False)[METRICS].mean().round(1))
print("\n=== official MAPE by fold, all accounts ===")
display(overall[overall.version == "all accounts"].pivot(index="fold", columns="system", values="MAPE (official)")
        [SYSTEMS].round(1))
save_result(overall, "03_anomaly_pipeline_by_fold", "Whole pipeline (Sprint 2, Sprint 1 rule without the flag, T3 "
            "and its guard variants, baselines) on all accounts, by tuning fold, with and without the largest "
            "contributor", index=False)

# %%
verdict_rows, boot_rows = [], []
for name in [PIPE_S1, PIPE_ADOPTED, "adopted, range guard only", PIPE_T3, *GUARD_VARIANTS]:
    comp, wins, nf = compare(sums[name], sums[PIPE_S2])
    verdict_rows.append({"system": name, "folds won (of 4)": wins, "accepted by rule 12": rule12(comp, wins, nf),
                         **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS}})
    boot_rows.append(comp.assign(system=name).reset_index(names="measure"))
verdict = pd.DataFrame(verdict_rows).set_index("system")
boot = pd.concat(boot_rows, ignore_index=True)[["system", "measure", "difference", "ci95 low", "ci95 high"]]
print("Against Sprint 2 (candidate minus Sprint 2, mean over the four tuning folds; negative is better):")
display(verdict.round(2))
display(boot.round(2))
save_result(verdict, "03_anomaly_pipeline_decision", "Rule 12 against the Sprint 2 pipeline: differences, folds "
            "won and verdict for each new version")
save_result(boot, "03_anomaly_pipeline_bootstrap", "Paired bootstrap of each new version against Sprint 2: "
            "difference and 95% interval by measure", index=False)

# %% [markdown]
# ### The two guards of Sprint 2
#
# Sprint 2 protects the profile forecast of the near-zero accounts with two hand-made rules. The recent-range guard
# keeps every forecast inside the lowest and highest balance of the last 30 days. The level-shift guard forecasts zero
# for an account whose median of the last 7 days is below one fifth or above five times its median of the last year.
# Both were chosen on the same folds where they were scored, like the 20% flag.
#
# Inside the T3 pipeline, switching the guards off, or keeping only one of them, moved the official MAPE and the
# median per-account MAPE by less than half a point. That pipeline is not the one we keep, so we repeat the test on the
# version we adopt (no 20% flag, drained accounts on the last balance). Here the change under test is removing a guard,
# so each version without one or both guards is the candidate and the adopted version with both guards is the
# reference: a negative difference means the pipeline does better without them.

# %%
guard_rows, guard_boot_rows = [], []
for name in ADOPTED_GUARD_VARIANTS:
    comp, wins, nf = compare(sums[name], sums[PIPE_ADOPTED])
    guard_rows.append({"system": name, "folds won (of 4)": wins, "accepted by rule 12": rule12(comp, wins, nf),
                       **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS}})
    guard_boot_rows.append(comp.assign(system=name).reset_index(names="measure"))
guard_verdict = pd.DataFrame(guard_rows).set_index("system")
guard_boot = pd.concat(guard_boot_rows, ignore_index=True)[["system", "measure", "difference", "ci95 low", "ci95 high"]]
print("Removing guards from the adopted version (candidate minus adopted with both guards; negative is better):")
display(guard_verdict.round(2))
display(guard_boot.round(2))
save_result(guard_verdict, "03_guards_decision", "Rule 12 for removing the Sprint 2 guards from the adopted "
            "pipeline: differences against the version with both guards, folds won and verdict")
save_result(guard_boot, "03_guards_bootstrap", "Paired bootstrap of the adopted pipeline without one or both guards "
            "against the version with both guards: difference and 95% interval by measure", index=False)

# %% [markdown]
# Every difference is below half a point of MAPE: the guards change few forecasts. They do not do the same job,
# though.
#
# The **recent-range guard** does a small but real job. Without it (level-shift guard only) the pipeline is worse on
# every measure and does not win in any fold, and on balances of at least €100 (+0.25 points, 95% interval +0.02 to +0.69)
# and in euros (+€0.67, +€0.09 to +€1.74) the loss is outside what luck would give. **We keep it.**
#
# The **level-shift guard** does not help. Without it (range guard only) the pipeline is slightly better on every
# measure and in three of the four folds: −0.10 points of official MAPE (−0.28 to +0.07), −0.32 points on the median
# account, −0.15 points on balances of at least €100 (−0.29 to −0.02) and −€0.89 of mean error (−€1.54 to −€0.33).
# Strictly, rule 12 does not accept the removal, because the interval of the official MAPE still touches zero. We are
# in the same position as with the 20% flag: a hand-made rule, chosen on the folds where it was scored, that brings no
# measurable gain. **We drop the level-shift guard** and keep the simpler pipeline.
#
# The version this section hands on to the final pipeline is therefore the Sprint 1 rule without the 20% flag, the
# last balance for the drained and stopped accounts, and the recent-range guard alone ("adopted, range guard only").

# %% [markdown]
# ## 10. Where does the difference come from?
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
save_result(decomp, "03_anomaly_pipeline_decomposition", "Official MAPE difference T3 minus Sprint 2 (p.p.), split "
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
save_result(blame, "03_rule20_flagged_contribution", "Accounts flagged by the 20% rule and now stable: share of the "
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
fig.savefig(FIGURES_DIR / "03_rule20_costliest_account.png", dpi=110)
plt.show()

# %% [markdown]
# ## What we take from this section
#
#
# We asked whether the 20% rule of Sprint 2 could be replaced by groups built on what happened to each account. About
# one account in four changes group against Sprint 2, and only one in four of the accounts that the 20% rule flagged
# shows up as an anomaly in the account states: the rest are ordinary salary accounts that touched the threshold once.
#
# Giving the anomaly groups forecasts of their own does not lower the official MAPE. With the defaults we fixed before
# looking at the results, the whole pipeline is 265 points worse than Sprint 2 (95% interval +55 to +621) and loses in
# all four tuning folds. Almost all of the loss comes from the accounts whose level changed in the last 30 days: a median
# of their recent balances lands above the actual balance of accounts that have just fallen close to zero, and the
# official MAPE punishes that heavily. The models of Sprint 2 already follow the latest balances, so they adapt to a
# change of level on their own. In euros the medians do better, and we keep them as the first alternative if the final
# evaluation turns out to be in euros.
#
# We hand on to the final pipeline the Sprint 1 rule without the 20% flag, the last balance for the drained and stopped
# accounts (three cases only, chosen on logic rather than on evidence) and the recent-range guard alone, without the
# level-shift guard. Against Sprint 2 it changes the official MAPE by +1.5 points (−0.8 to +4.7), the median
# per-account MAPE by −1.7 points (−3.1 to +0.4) and the mean absolute error by −€31 (−€69 to −€1), and it wins in three
# of the four tuning folds. Strictly it does not pass rule 12, because its mean official MAPE is slightly higher. We
# keep it because the two versions cannot be told apart on the MAPE, it is simpler, and it no longer carries two rules
# that were tuned on the folds where they were scored.
#
# The cost is known and concentrated. Accounts that drain slowly towards zero over many months, such as accounts 204
# and 349, lose the protection that the 20% rule gave them by accident; account 204 alone explains 4.3 of the 5.0
# points lost in the first fold. The change-point detector looks for steps, not ramps, so it does not catch them either.
# A detector of slow drains is left for later work.
#
# Two notes for the other tasks. The anomaly groups are the list of unusual accounts for the final evaluation by group
# (T19). And levels computed since the last change (T4) should be expected to struggle on the official MAPE for the
# same reason as the medians here.

# %%
index = pd.DataFrame(saved_files)
display(index)
print(f"Total run time: {(time.time() - t_start) / 60:.1f} min")
