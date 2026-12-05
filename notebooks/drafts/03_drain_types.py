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
# # Sprint 3 draft · Types of drain and level change
#
# Draft for the section of notebook 03 that classifies each change of level: an account that empties and stops, one
# that empties and stays active, one that moves up to a new level, and a peak that comes back. It runs from the CSV of
# balances alone, like every notebook of the project, so it recomputes the change points of the previous section
# instead of reading them from a file. It is not a deliverable: its code and text move into notebook 03.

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
# ## 2. Change points, as chosen in the change-point section
#
# We reuse the detector and the setting chosen there, without changing anything: `ruptures` with PELT and the `l1`
# cost on the raw balance divided by the account's normal movement, regimes of at least 30 days, breakpoints on a
# 5-day grid and a penalty of 5 times log(n), the elbow of the trade-off between artificial shifts found and change
# points flagged. In notebook 03 these lines are the ones of that section; here they are repeated so that the draft
# runs on its own.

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
last = cps[cps.cut == origins[-1]]
print(f"{len(cps)} change points over the {len(origins)} cuts; at the last cut {len(last)} in "
      f"{last.account.nunique()} of {bal.shape[0]} accounts")
print(last.direction.value_counts().to_string())

# %% [markdown]
# We follow a fixed set of accounts through the section. In the medium dataset these are an account that empties a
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
        pts = last[last.account == a]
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
# ## 3. From change points to events
#
# The change points are the raw material, but some of them only make sense together, and the most recent days before a
# cut have none. Before classifying anything we turn the list of each account, at each cut, into a list of events.
#
# - **Large and small changes.** We measure each change in units of the account's normal movement, as in the
#   change-point section. A change of 3 units or more is large: it is the size of the artificial shifts the detector
#   was tuned to find (87% of them found). On the medium dataset half of the changes are below 2.1 units and a quarter
#   above 4.1.
# - **Peaks.** A large change followed, within 90 days, by a change in the opposite direction that brings the balance
#   back to within a quarter of the first change is one event: money that came in and went out (or the reverse). The
#   detector only sees peaks that last at least 30 days; shorter ones belong to the cleaning of isolated spikes.
# - **Trends.** Three or more small changes in a row in the same direction, at most 120 days apart, are one event: an
#   account that grows or shrinks steadily and that the detector, which looks for steps between flat stretches, cuts
#   into pieces. A large change breaks a trend.
# - **Level changes.** The large changes that are not part of a peak.
# - **Minor changes.** The small changes that are not part of a trend; we keep them but do not classify them.
# - **Recent changes.** A regime must last 30 days before the detector can see it, so a change in the last 30 days
#   before a cut is invisible to it. We compare the median of the last 7 days with the median since the last change
#   point (at most 90 days back, and stopping 30 days before the cut) and flag a recent change when the difference is
#   of 3 units or more. These are provisional: the account may still come back.
#
# Every threshold above is ours; section 4 shows how the counts move when each of them changes.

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
print(f"Events at the last cut ({origins[-1].date()}), from {len(last)} change points:")
print(counts.to_string())
save_result(events.assign(cut=events.cut.dt.date, start=events.start.dt.date, end=events.end.dt.date).round(2),
            "03_events_per_account", "Per account and cut: level changes, peaks, trends, minor and recent changes "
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
# ## 4. How much the counts depend on our thresholds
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
save_result(threshold_table, "03_event_threshold_sensitivity", "Events of each type at the last cut when one "
            "threshold changes at a time", index=False)

# %% [markdown]
# ## 5. What each event looks like
#
# To tell the types apart we measure five things for every level change, peak, trend and recent change, always with
# the history up to the cut only.
#
# - **Size**, in euros, in units of normal movement, and as a share of the level before: a drop of €5 000 means
#   something different in an account of €6 000 and in one of €600 000.
# - **Speed**: how many days the balance took to cover the middle 80% of the move (from 10% to 90% of the way from the
#   old level to the new one), searched in the 30 days on either side of the change. A drain in one or two days reads
#   differently from one spread over a month.
# - **Level after**: the median of the 30 days after the change (fewer when the cut comes first), and what is left of
#   the old level, as a share.
# - **Activity after**: the share of days on which the balance moved after the change, until the cut and at most one
#   year, next to the same share in the 90 days before it; for a recent change, in its last 7 days. An account that
#   keeps moving is still in use; one that stops moving is not. A first version looked only at the 90 days after the
#   change, and an account that was quiet for three months and then moved again for a year was taken as stopped.
# - **Return**: whether the balance came back to within a quarter of the change from the old level, in the 180 days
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
            "03_event_measures", "Per event (level changes, peaks, trends, recent changes) and cut: size, speed, "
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
# ## 6. The types
#
# With these measures each event gets one type. The rules read the picture above.
#
# - **Came back**: a peak, or a level change after which the balance returned to within a quarter of the change from
#   the old level within 180 days. The money passed through.
# - **Parked and left**: a drop that takes the account back to within a quarter of its last rise from where it was
#   before that rise (a level change up, or a peak), however long the money stayed; the rise gets the same type. Checking the cases by eye (section 7) showed accounts that
#   are usually near zero, receive a large amount, keep it for months and then return to near zero; with the 180-day
#   limit alone their drop looked like an emptied account. Possible readings: savings parked for a while, the proceeds
#   of a sale waiting to be used.
# - **Drained and stopped**: a drop that leaves at most 10% of the old level (or ends below zero), from an old level
#   that was itself large for the account (at least 3 units of its normal movement), and after which the account moves
#   on less than half as many days as before. Possible readings: the account was closed or its holder died. The
#   condition on the old level was added after checking the cases by eye: an account that lives near zero and slips
#   from €600 to a small overdraft has lost almost all its balance in relative terms, but it held little to begin
#   with.
# - **Drained, still active**: the same drop, but the account keeps moving at least half as often as before. Possible
#   readings: a large purchase or a transfer to another account.
# - **Partial drop**: a drop that leaves more than 10% of the old level. A large expense, not an emptied account.
# - **Moved up**: a rise that stays. Possible readings: an inheritance, the sale of an asset, a new salary.
# - **Trend up** and **trend down**: steady growth or decline, kept apart from single events.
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
            "03_event_types", "Per event and cut: the measures of section 5 and the type given by the rules of "
            "section 6", index=False)

# %% [markdown]
# We check how much the number of drained-and-stopped accounts, the group that matters most for the next steps,
# depends on the two thresholds of this section and on the size from which a change counts as large (section 3), at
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
save_result(kind_sensitivity, "03_type_threshold_sensitivity", "Drained-and-stopped and drained-still-active "
            "accounts at the last cut when one threshold changes at a time", index=False)

# %%
stopped_list = (d_last[d_last.kind == "drained and stopped"]
                .sort_values("size_eur")[["account", "type", "start", "level_before", "level_after", "share_left",
                                          "speed_days", "active_before", "active_after", "provisional"]])
print("Drained-and-stopped accounts at the last cut:")
print(stopped_list.round(2).to_string(index=False))

# %% [markdown]
# ## 7. Checking the cases by eye
#
# Rules this simple need to be read against the series they classify. We plot the four drained-and-stopped accounts
# and the six drained-but-active accounts with the largest drops, with the old and the new level, and look closely at
# account 152, whose drop falls on 5 August 2022, the day repaired in Sprint 1 when the calendar changed.

# %%
def plot_cases(rows, title):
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
# ## 8. The state of each account at each cut
#
# The anomaly segmentation needs one label per account and cut, not a list of events. We give each account the state
# that describes where it stands on the last day of its history:
#
# - **Drained and stopped**: it has a drained-and-stopped event.
# - **New level**: its last event that moved the level (moved up, partial drop, drained but active, parked and left)
#   happened in the 180 days before the cut, so that a fixed window of a year would mix the old level with the new.
# - **Steady trend**: it is in a trend that ended less than 90 days before the cut.
# - **No recent change**: none of the above. These accounts follow the segmentation of Sprint 1.
#
# Changes found in the last 30 days are provisional and are marked as such. We also keep the date of the last change
# and the median balance since then, which is what the regime levels will use.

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
        rows.append({"account": acc, "cut": cut_day, "state": state,
                     "last_change": since.date() if last_move is not None else None,
                     "last_change_kind": last_move.kind if last_move is not None else None,
                     "provisional": bool(last_move.provisional) if last_move is not None else False,
                     "median_since_last_change": float(x.loc[since:].median())})
    return rows


state_rows = Parallel(n_jobs=N_JOBS)(delayed(account_state)(a) for a in bal.index)
states = pd.DataFrame([r for rows in state_rows for r in rows])
state_counts = states.pivot_table(index="state", columns="cut", values="account", aggfunc="count").fillna(0).astype(int)
state_counts.columns = [str(c.date()) for c in state_counts.columns]
print("Accounts in each state, by cut:")
print(state_counts.to_string())
print(f"\nOf the new levels at the last cut, provisional (found in the last 30 days): "
      f"{int(states[(states.cut == origins[-1]) & (states.state == 'new level')].provisional.sum())}")
save_result(states.assign(cut=states.cut.dt.date).round(2), "03_account_state_per_cut",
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
# ## What we take from this section
#
# - **Change points become events.** Large changes (at least 3 units of the account's normal movement) are level
#   changes or, when the balance comes back within 90 days, peaks; runs of small changes in one direction are trends;
#   a separate check finds changes in the last 30 days before a cut, which the detector cannot see.
# - **Each event gets a type from five measures** (size, speed, level after, activity after, return). On the medium
#   dataset most changes pass through: at the last cut 248 accounts have money that came back within six months and
#   50 have money that stayed for months and then left.
# - **Drained and stopped is rare**: two accounts, 328 (from about €132 000 to zero in November 2022, provisional) and
#   152 (from about €21 000 to an overdraft of €7 200 on 5 August 2022, almost no movement since). The count stays at
#   one or two for every threshold we tried. The drop of account 152 falls on the day repaired when the calendar
#   changed, but the overdraft is already in the columns that were not repaired, so the drop is real; the repair only
#   decides whether it happened on the 5th or the 6th.
# - **Drained but still active is a group of about 17 accounts**, large drops after which the account keeps being used,
#   but its size depends on how little must be left for a drop to count as a drain (8 to 28 accounts for 5% to 20%).
# - **Checking the cases by eye changed three rules**: money that is parked for months and then leaves is its own type,
#   activity after a drop is measured over up to a year, and a drain must start from a level that was large for the
#   account. Without these, four accounts were called drained and stopped, and two of them were not.
# - **The readings are hypotheses.** The balances show that an account emptied and stopped, not that it was closed or
#   that its holder died, and the same holds for purchases, inheritances or parked savings.
