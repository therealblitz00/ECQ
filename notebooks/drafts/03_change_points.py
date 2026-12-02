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
# # Sprint 3 draft · Change points per account
#
# Draft for the change-point section of notebook 03. It runs from the CSV of balances alone, like every notebook of
# the project. It is not a deliverable: its code and text move into notebook 03.

# %% [markdown]
# ## 0. Setup

# %%
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ruptures as rpt
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (12, 4)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while we develop; medium-dataset.csv for the results
HORIZON = 30                # forecast horizon (days)
N_JOBS = -1                 # parallel workers for the per-account detection (-1 = all cores)
RANDOM_STATE = 42
RUN_MARGIN_SENSITIVITY = True   # section 5: repeat the calibration with breakpoints on every day (slow: 30-60 min on medium)

PROJECT_ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists())
RESULTS_DIR = PROJECT_ROOT / "data" / "sprint3"
saved_files = []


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
print(f"{bal.shape[0]} accounts, {bal.shape[1]} days, {bal.columns.min().date()} to {bal.columns.max().date()}")

# The same validation cuts as Sprint 2: January 2022 and the four last 30-day windows of 2022.
last_day = bal.columns.max()
origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
print("Cuts (last day of training):", [str(o.date()) for o in origins])
print("Missing values:", int(bal.isna().sum().sum()))

# %% [markdown]
# ### Missing values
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
# ## 2. The detector we already have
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
# We look at a fixed sample of accounts throughout this section, so that every figure shows the same series: the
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
# ## 3. Taking the calendar cycle out
#
# We follow the two-step approach of Maddanu, Proietti and Crupi (2025) for daily bank balances: first remove the
# regular part of each series with a robust fit, then look for anomalies in what is left. They fit a quadratic trend
# with one weekly and one monthly harmonic by least trimmed squares. We change two things, both for reasons found in
# our own data:
#
# - **Monthly harmonics follow the calendar month, not a fixed 30-day period.** In Sprint 1 (§9) a fixed period drifted
#   against real months and made STL unusable; here the phase is the position of the day inside its own month, so
#   payday falls at the same phase every month. We use three monthly harmonics, because the payday cycle is a
#   saw-tooth (a sharp rise and a slow fall), and one weekly harmonic.
# - **The level is a rolling median, not a quadratic trend.** Our accounts jump between levels, and a smooth trend would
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
# ## 4. Change points with `ruptures`
#
# `ruptures` (Truong, Oudre and Vayatis, 2020) splits a series into segments by minimising the total cost of the
# segments plus a penalty for each new segment. We use:
#
# - **PELT**, which finds the exact best split for a given penalty and is fast enough for thousands of accounts.
# - **The `l1` cost**, the sum of absolute deviations from each segment's median. A single large payment moves a median
#   much less than a mean, so one-day spikes do not create segments by themselves.
# - **A minimum segment of 30 days**, the same window as D7: a regime shorter than our forecast horizon does not matter
#   for the forecast, and it keeps paydays from opening segments.
# - **Breakpoints on a 5-day grid** (`jump = 5`), which makes the search about 25 times faster for a loss of a few days
#   of precision on the date, small against the 30-day minimum segment.
# - **A penalty proportional to log(n)**, as in the BIC, on the series divided by the account's normal movement, so
#   that one value works for accounts of any size. The factor below is provisional; section 5 chooses it from the data.
#
# We run it on the raw balance and on the balance without the calendar cycle, to see what removing the cycle changes.

# %%
MIN_SIZE = 30               # shortest regime (days)
JUMP = 5                    # breakpoints are searched on a 5-day grid
PEN_FACTOR = 3.0            # provisional; chosen in section 5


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
# ## 5. Choosing the penalty with artificial shifts
#
# The penalty decides how large a change must be before it counts, and we do not want to set it by eye. We have no
# list of true change points, so we create some: we add a permanent shift of known size and date to real accounts and
# check how many of them the method finds. Desai, Kosse and Sharples (2024) test their payment-monitoring models in
# the same way, with transactions they altered on purpose, and Maddanu, Proietti and Crupi (2025) measure their
# level-shift detection on simulated shifts of one to one and a half times the noise of each series.
#
# - **Only data up to the first cut (31 December 2021)**, so that the choice cannot be influenced by the windows we
#   use to judge the forecasts.
# - **One shift per account and size**, at a random date at least 60 days from either end, up or down at random. Its
#   size is 1, 2 or 3 times the account's normal movement, so that the test means the same thing for small and large
#   accounts.
# - **A shift counts as found** if the method places a change point within 15 days of it (three steps of the 5-day
#   grid).
# - **The price of a low penalty** is a method that sees changes everywhere. We measure it as the number of change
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
save_result(calib_table, "03_change_point_penalty_calibration",
            "Share of artificial shifts found and change points per year, by penalty factor and version")

# %% [markdown]
# Two choices are left, and we make both with this table only.
#
# - **Version.** We compare the two versions at the same number of change points per year (interpolating between the
#   penalties tried) and keep the one that finds more of the 3-unit shifts on average. Comparing at the same penalty
#   would favour the busier version.
# - **Penalty.** Lowering the penalty always finds more shifts and always flags more changes. We start from the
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
save_result(gain_table.round(4), "03_change_point_penalty_elbow",
            "Gain in shifts found per extra change point per year, between successive penalties")

fig, ax = plt.subplots(figsize=(8, 4.5))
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
plt.tight_layout()
plt.show()

# %% [markdown]
# ### How much does the 15-day margin matter?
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
    save_result(margin_table, "03_change_point_margin_sensitivity", "Breakpoints on every day: chosen penalty and share "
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
# On the medium dataset the margin does not drive the choice: with breakpoints on every day, the elbow rule picks the
# same penalty factor (5) for margins of 2, 5, 10 and 15 days, with 1.8 change points per year. What the margin changes
# is only how many shifts count as found: 74% within 2 days, 79% within 5, 84% within 10 and 88% within 15. The date is
# usually exact: for the shifts found within 30 days, half are placed on the very day and three quarters within one
# day; the remaining tenth are 12 days or more away, mostly where a payday or a large payment sits next to the shift.
# We keep the 5-day grid for the change points of section 7, because searching every day is several times slower and
# would not scale to the large dataset; the next tasks should read each date as accurate to within a few days.

# %%
cp_chosen = {a: ruptures_change_points(bal.loc[a], remove=CYCLE_REMOVED, pen_factor=PEN_CHOSEN) for a in sample_ids}
comparison["ruptures, chosen"] = pd.Series({a: len(v) for a, v in cp_chosen.items()})
print(comparison.to_string())
plot_change_points(sample_ids, cp_chosen, f"ruptures with the chosen setting ({version[CYCLE_REMOVED]}, "
                                          f"penalty factor {PEN_CHOSEN})")

# %% [markdown]
# ## 6. Do change points help to forecast the level?
#
# A natural use of change points is to forecast with the median of the balance since the last change. Before the next
# tasks build on them, we check whether this beats simpler windows. At two inner cuts before 31 December 2021 (60 and
# 30 days before it) we forecast the next 30 days of the calibration accounts with the median since the last change
# point (at most one year back) and with the median of the last 30, 90 and 365 days, scored with the official MAPE and
# the median per-account MAPE.
#
# A first version of this section used this comparison to choose the penalty. On the medium dataset it chose the
# lowest penalty tried and cut savings accounts almost every month: the forecast rewards a short window, and the
# lowest penalty is simply the way to get one. That is why section 5 chooses the penalty from the artificial shifts
# alone, and why this section only answers the question in its title.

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
        actual = bal.loc[acc, cut_day + pd.Timedelta(days=1):cut_day + pd.Timedelta(days=HORIZON)].to_numpy()
        if len(x) < MIN_HISTORY or np.isnan(actual).any():
            continue
        found = ruptures_change_points(x, remove=CYCLE_REMOVED, pen_factor=PEN_CHOSEN)
        forecasts = {"median since the last change point": regime_level(x, found)}
        for w in (30, 90, 365):
            forecasts[f"median of the last {w} days"] = float(x.tail(w).median())
        for name, f in forecasts.items():
            rows.append({"account": acc, "cut": cut_day, "forecast type": name, "actual": actual, "forecast": f})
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
save_result(level_scores.round(2), "03_level_forecast_since_change_point",
            "Official and median per-account MAPE at two inner cuts: median since the last change point vs fixed windows")

# %% [markdown]
# On the medium dataset the median since the last change point (official MAPE 217.6%, median per-account MAPE 82.3%)
# beats the medians of the last 90 days (242.1%, 85.6%) and of the last year (272.9%, 93.4%), but not the median of the
# last 30 days (197.9%, 78.0%). As a forecast of the level, change points add nothing to a short window: the most recent
# month already carries the current level. Their use is elsewhere: they say when an account moved to a new level, by
# how much and in which direction, which is what the drain analysis, the anomaly segmentation and the regime levels
# need. The median of the last 30 days is also a simple reference worth keeping for the final pipeline.

# %% [markdown]
# ## 7. Change points at every cut
#
# This is the result the next tasks use. For every account and every cut we search the history before the cut only,
# and record each change point with the median balance of the 30 days before and after it, the size of the change in
# euros and its direction. A change found close to the cut has fewer than 30 days after it inside the history; its
# "after" median uses the days available.

# %%
def change_point_rows(acc):
    rows = []
    for cut_day in origins:
        x = bal.loc[acc, :cut_day].dropna()
        for d in ruptures_change_points(x, remove=CYCLE_REMOVED, pen_factor=PEN_CHOSEN):
            before = float(x.loc[:d - pd.Timedelta(days=1)].tail(MIN_SIZE).median())
            after = float(x.loc[d:].head(MIN_SIZE).median())
            rows.append({"account": acc, "cut": cut_day.date(), "change_point": d.date(),
                         "median_before": round(before, 2), "median_after": round(after, 2),
                         "change_eur": round(after - before, 2), "direction": "up" if after > before else "down"})
    return rows


cp_rows = Parallel(n_jobs=N_JOBS)(delayed(change_point_rows)(a) for a in bal.index)
change_points = pd.DataFrame([r for rows in cp_rows for r in rows])
save_result(change_points, "03_change_points_per_account", "Per account and cut: every change point found with the "
            "history before the cut, with the median before and after, the change in euros and its direction",
            index=False)

last = change_points[change_points.cut == origins[-1].date()]
per_account = last.groupby("account").size().reindex(bal.index).fillna(0)
summary = pd.Series({
    "accounts with at least one change": int((per_account > 0).sum()),
    "median change points per account": float(per_account.median()),
    "share of changes that go down": round(float((last.direction == "down").mean()), 2),
    "median size of a change (EUR)": round(float(last.change_eur.abs().median()), 0),
}, name=f"last cut ({origins[-1].date()})")
print(summary.to_string())
save_result(summary, "03_change_points_summary", "At the last cut: how many accounts change, how often, in which "
            "direction and by how much")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(per_account, bins=np.arange(per_account.max() + 2) - 0.5)
ax.set(xlabel="change points per account (history up to the last cut)", ylabel="accounts",
       title="How many times each account changed level")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## What we take from this section
#
# - **The Sprint 1 detector (D7) fails in both directions.** It flags the monthly payday cycle as changes in accounts
#   near zero (up to 27 in three years) and misses clear jumps in large accounts, because its threshold is tied to the
#   typical balance instead of to how much the account normally moves.
# - **`ruptures` (PELT, l1 cost, regimes of at least 30 days) on the balance scaled by its normal movement** fixes
#   both. On the medium dataset the setting chosen with artificial shifts (raw balance, penalty factor 5) finds 87% of
#   shifts of three units and flags 1.8 change points per year on accounts without artificial shifts. Removing the
#   calendar cycle first did not find more shifts at the same number of changes, so we keep the raw balance.
# - **The choice does not depend on the 15-day margin.** With breakpoints on every day the same penalty is chosen for
#   margins of 2 to 15 days, and three quarters of the shifts found are dated within one day of the true date.
# - **At the last cut, 487 of 500 accounts changed level at least once**, five times in the median account, by a
#   median of about €1 100; 43% of the changes go down.
# - **Steady growth is still cut into a few pieces**, because the method looks for steps between flat stretches.
#   Those changes are small and all in the same direction, and the next tasks should read them as a trend.
# - **For the forecast itself, change points do not beat the median of the last 30 days.** They are an input for the
#   anomaly work, not a forecasting method on their own.

# %% [markdown]
# ## Index of saved results

# %%
print(pd.DataFrame(saved_files).to_string(index=False))
