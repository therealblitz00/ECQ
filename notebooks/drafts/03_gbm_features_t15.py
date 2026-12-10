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
# # Sprint 3 draft · New LightGBM features for volatile accounts (T15)
#
# Draft for section 7.3 of notebook 03. It runs from the CSV of balances alone, like every notebook of the project,
# and tests whether giving the global volatile-account LightGBM causal information from the calendar (T9), each
# account's payday clock and aligned profile (T10/T11), post-payday spending speed, and cheap level-change ratios
# improves the current best pipeline on the four tuning folds under Rule 12. The final 30-day block (`2022-12-02`
# onwards) stays reserved and is never read here.

# %% [markdown]
# ## 0. Setup

# %%
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb

try:
    import holidays as _holidays
except ImportError:
    _holidays = None

try:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, Naive
    HAS_STATSFORECAST = True
except ImportError:
    HAS_STATSFORECAST = False

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (14, 5)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while developing; medium-dataset.csv for final results
HORIZON = 30
NEAR_ZERO = 100.0
MAPE_OFFSET = 1.0
EPS = 1.0
FIT_DAYS = 365
RANDOM_STATE = 42
N_BOOT = 1000
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

# Shared T9-T11 parameters
MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]
ADOPTED_GUARDS = (True, False)      # recent-range guard on, level-shift guard off
PER_ACCOUNT_CHOICE = False          # matched to notebook 02 & T21

# Volatile LightGBM parameters matching notebook 03 section 3
WEIGHT_CAP = 10.0
GBM_PARAMS = dict(
    objective="l1",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    verbose=-1,
)
ZERO_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

PROJECT_ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists())
RESULTS_DIR = PROJECT_ROOT / "data" / "sprint3"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "sprint3"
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


def save_figure(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# %% [markdown]
# ## 1. Data, calendar realignment, folds, and Rule 12 scoring
#
# We realign the calendar strictly as in Sprint 1, split into the four tuning folds (`2021-12-31`, `2022-09-02`,
# `2022-10-02`, `2022-11-01` cuts -> origins starting the next day) and leave the final block (`2022-12-02` onwards)
# untouched. To control multiple-testing risk across four candidate feature groups, we apply **forward stepwise
# Rule 12** and report both the standard 95% paired account bootstrap interval and the stricter 99% bootstrap
# interval alongside MAE and MASE versus the last balance.

# %%
t_start = time.perf_counter()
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
    out.columns.name = "date"
    return out


bal = realign_calendar(raw)
B = bal.to_numpy()
dates = bal.columns
N_ACC, N_DAYS = B.shape
dB = np.diff(B, axis=1, prepend=np.nan)
dom = dates.day.to_numpy()

last_day = dates.max()
origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
TUNING = origins[:-1]
col_index = {d: i for i, d in enumerate(dates)}
cut = {o: col_index[o] + 1 for o in origins}
print(f"{N_ACC} accounts, {N_DAYS} days ({dates.min().date()} to {dates.max().date()})")


def segments(T):
    """Sprint 1 rule-based segments using strictly the last 365 days before cut."""
    R = T[:, -365:]
    dR = np.diff(R, axis=1)
    valid = ~np.isnan(dR)
    activity = np.sum((dR != 0) & valid, 1) / np.maximum(valid.sum(1), 1)
    near = np.nanmean(np.where(np.isnan(R), np.nan, np.abs(R) < NEAR_ZERO), 1)
    neg = np.nanmean(np.where(np.isnan(R), np.nan, R < 0), 1)
    cv = np.nanstd(R, 1) / np.abs(np.nanmean(R, 1))
    return np.select([activity < 0.05, (near > 0.25) | (neg > 0.25), cv < 0.5],
                     ["dormant", "near-zero / overdraft", "stable positive"], default="volatile positive").astype(object)


def ape(actual, forecast, offset=MAPE_OFFSET):
    return np.abs(actual - forecast) / (np.abs(actual) + offset)


def mape_per_account(actual, forecast):
    a = np.asarray(actual, float)
    f = np.asarray(np.broadcast_to(forecast, a.shape), float)
    ok = np.isfinite(a) & np.isfinite(f)
    return 100 * np.nanmean(np.where(ok, ape(a, np.where(ok, f, 0.0)), np.nan), axis=1)


M100 = f"MAPE |actual|>={NEAR_ZERO:.0f}"


def evaluate(actual, forecast, naive=None):
    a = np.asarray(actual, float)
    f = np.broadcast_to(np.asarray(forecast, float), a.shape)
    fin = np.isfinite(a) & np.isfinite(f)
    big = fin & (np.abs(a) >= NEAR_ZERO)
    err = np.abs(a[fin] - f[fin])
    mase = np.nan
    if naive is not None:
        nv = np.broadcast_to(np.asarray(naive, float), a.shape)
        mase = float(err.sum() / max(np.abs(a[fin] - nv[fin]).sum(), EPS))
    return {
        "MAPE (official)": 100 * float(np.mean(ape(a[fin], f[fin]))),
        "median per-account MAPE": float(np.nanmedian(mape_per_account(a, f))),
        M100: 100 * float(np.mean(ape(a[big], f[big]))) if big.any() else np.nan,
        "MAE (EUR)": float(err.mean()),
        "MASE vs last balance": mase,
    }


def account_sums(A, F, naive_A=None):
    fin = np.isfinite(A) & np.isfinite(F)
    e = np.where(fin, ape(np.where(fin, A, 0.0), np.where(fin, F, 0.0)), 0.0)
    big = fin & (np.abs(np.where(fin, A, 0.0)) >= NEAR_ZERO)
    eur = np.abs(np.where(fin, A - F, 0.0)).sum(1)
    n_err = np.abs(np.where(fin, A - naive_A, 0.0)).sum(1) if naive_A is not None else np.zeros(A.shape[0])
    return {"ape": e.sum(1), "n": fin.sum(1), "ape100": np.where(big, e, 0.0).sum(1), "n100": big.sum(1),
            "eur": eur, "naive_eur": n_err}


BOOT_METRICS = ["MAPE (official)", "MAPE (official), without top account", "median per-account MAPE", M100,
                "MAE (EUR)", "MASE vs last balance"]


def fold_stats(s, idx):
    if len(idx) == 0:
        return np.full(len(BOOT_METRICS), np.nan)
    a, n = s["ape"][idx], s["n"][idx]
    keep = idx != idx[np.argmax(a)]
    per = a[n > 0] / n[n > 0]
    mase = s["eur"][idx].sum() / max(s["naive_eur"][idx].sum(), EPS)
    return np.array([
        100 * a.sum() / max(n.sum(), 1),
        100 * a[keep].sum() / max(n[keep].sum(), 1) if keep.any() else np.nan,
        100 * np.median(per) if len(per) else np.nan,
        100 * s["ape100"][idx].sum() / max(s["n100"][idx].sum(), 1),
        s["eur"][idx].sum() / max(n.sum(), 1),
        mase,
    ])


def compare(cand, ref, masks=None, n_boot=N_BOOT, seed=RANDOM_STATE):
    folds = list(cand)
    masks = masks or {f: np.ones(N_ACC, bool) for f in folds}
    ids = {f: np.where(masks[f])[0] for f in folds}
    obs = np.nanmean([fold_stats(cand[f], ids[f]) - fold_stats(ref[f], ids[f]) for f in folds], 0)
    per_fold = [fold_stats(cand[f], ids[f])[0] - fold_stats(ref[f], ids[f])[0] for f in folds]
    rng = np.random.default_rng(seed)
    diffs = np.empty((n_boot, len(BOOT_METRICS)))
    for b in range(n_boot):
        draw = rng.integers(0, N_ACC, N_ACC)
        diffs[b] = np.nanmean(
            [fold_stats(cand[f], draw[masks[f][draw]]) - fold_stats(ref[f], draw[masks[f][draw]]) for f in folds], 0
        )
    out = pd.DataFrame({
        "difference": obs,
        "ci95 low": np.nanpercentile(diffs, 2.5, 0),
        "ci95 high": np.nanpercentile(diffs, 97.5, 0),
        "ci99 low": np.nanpercentile(diffs, 0.5, 0),
        "ci99 high": np.nanpercentile(diffs, 99.5, 0),
    }, index=BOOT_METRICS)
    return out, int(np.sum(np.array(per_fold) < 0)), len(folds)


def rule12(comp, wins, n_folds, ci_col=None):
    d = comp["difference"]
    ok = (d["MAPE (official)"] < 0 and d["median per-account MAPE"] <= 0
          and d[M100] <= 0 and wins >= n_folds - 1)
    if ci_col is not None:
        ok = ok and comp.loc["MAPE (official)", ci_col] < 0
    return bool(ok)


def decide(name, cand_sums, ref_sums, masks=None, round_label="R1"):
    comp, wins, nf = compare(cand_sums, ref_sums, masks)
    return {
        "round": round_label,
        "candidate": name,
        "folds won": f"{wins} of {nf}",
        **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS},
        "official MAPE: ci95 low": comp.loc["MAPE (official)", "ci95 low"],
        "official MAPE: ci95 high": comp.loc["MAPE (official)", "ci95 high"],
        "official MAPE: ci99 low": comp.loc["MAPE (official)", "ci99 low"],
        "official MAPE: ci99 high": comp.loc["MAPE (official)", "ci99 high"],
        "accepted (rule 12)": rule12(comp, wins, nf),
        "accepted (rule 12 + 95% CI)": rule12(comp, wins, nf, ci_col="ci95 high"),
        "accepted (rule 12 + 99% CI)": rule12(comp, wins, nf, ci_col="ci99 high"),
    }


# %% [markdown]
# ## 2. T9 calendar table and T10/T11 causal payday & profile helpers
#
# We rebuild the project calendar table (`2020-01-01` to `2023-01-31`) and the causal payday anchor detector strictly
# from complete months before each origin `e`. In addition to the signed payday phase used for the aligned profile,
# we retain both non-negative distance matrices `days_since` (days elapsed since the account's latest expected payday)
# and `days_to` (days remaining until the next expected payday) so every LightGBM cut gets exact causal payday clocks.

# %%
def _easter_sunday(year):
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
    if _holidays is not None:
        return set(pd.Timestamp(d) for d in _holidays.Portugal(years=years))
    fixed = [(1, 1), (4, 25), (5, 1), (6, 10), (8, 15), (10, 5), (11, 1), (12, 1), (12, 8), (12, 25)]
    out = set()
    for y in years:
        for mo, da in fixed:
            out.add(pd.Timestamp(year=y, month=mo, day=da))
        easter = _easter_sunday(y)
        out.add(easter - pd.Timedelta(days=2))
        out.add(easter)
        out.add(easter + pd.Timedelta(days=60))
    return out


def build_calendar_table(start_date="2020-01-01", end_date="2023-01-31"):
    idx = pd.date_range(start_date, end_date, freq="D", name="date")
    pt_hol = portugal_holidays(range(idx.min().year, idx.max().year + 1))
    df = pd.DataFrame(index=idx)
    df["year"] = idx.year
    df["month"] = idx.month
    df["dom"] = idx.day
    df["dow"] = idx.dayofweek
    df["is_weekend"] = df["dow"] >= 5
    df["is_holiday"] = idx.isin(pt_hol)
    df["is_business_day"] = ~df["is_weekend"]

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

    day8_dates = set()
    for m in periods.unique():
        d8 = pd.Timestamp(year=m.year, month=m.month, day=8)
        while d8.dayofweek >= 5:
            d8 += pd.Timedelta(days=1)
        day8_dates.add(d8)
    df["is_day8_rule"] = idx.isin(day8_dates)
    df["is_extra_month"] = df["month"].isin([7, 12])
    return df


cal_table = build_calendar_table(dates.min(), "2023-01-31")
cal_arr = {
    "is_business_day": cal_table["is_business_day"].to_numpy(dtype=float),
    "is_holiday": cal_table["is_holiday"].to_numpy(dtype=float),
    "bday_to_end": pd.to_numeric(cal_table["bday_to_end"], errors="coerce").to_numpy(dtype=float),
    "is_day8_rule": cal_table["is_day8_rule"].to_numpy(dtype=float),
    "is_extra_month": cal_table["is_extra_month"].to_numpy(dtype=float),
}


def build_payday_matrices(cal_df):
    """Build anchor schedule and precompute signed phase, days_since, and days_to matrices (anchors x days)."""
    ext_dates = pd.date_range("2019-12-01", "2023-02-28", freq="D")
    b_ext = ext_dates[ext_dates.dayofweek < 5]
    p_ext = b_ext.to_period("M")
    b_end = pd.Series(-(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=False).to_numpy() - 1), index=b_ext)
    b_sta = pd.Series(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=True).to_numpy(), index=b_ext)

    anchor_keys = (
        [("bday_end", b) for b in (0, -1, -2)]
        + [("bday_start", b) for b in (1, 2, 3)]
        + [("dom_next", k) for k in range(1, 31)]
        + [("dom_prev", k) for k in range(1, 31)]
    )
    anchor_dates = {ak: [] for ak in anchor_keys}
    for m in ext_dates.to_period("M").unique():
        d0, d1 = m.to_timestamp(how="start"), m.to_timestamp(how="end")
        sub_e, sub_s = b_end.loc[d0:d1], b_sta.loc[d0:d1]
        for b in (0, -1, -2):
            anchor_dates[("bday_end", b)].append(sub_e.index[sub_e == b][0])
        for b in (1, 2, 3):
            anchor_dates[("bday_start", b)].append(sub_s.index[sub_s == b][0])
        for k in range(1, 31):
            dk = pd.Timestamp(year=m.year, month=m.month, day=min(k, d1.day))
            dn = dk
            while dn.dayofweek >= 5:
                dn += pd.Timedelta(days=1)
            anchor_dates[("dom_next", k)].append(dn)
            dp = dk
            while dp.dayofweek >= 5:
                dp -= pd.Timedelta(days=1)
            anchor_dates[("dom_prev", k)].append(dp)

    target_ns = cal_df.index.to_numpy().astype("datetime64[D]")
    n_anc, n_cal = len(anchor_keys), len(cal_df)
    phase = np.zeros((n_anc, n_cal), dtype=np.int16)
    days_since = np.zeros((n_anc, n_cal), dtype=np.int16)
    days_to = np.zeros((n_anc, n_cal), dtype=np.int16)
    for ai, ak in enumerate(anchor_keys):
        pdates = np.array(sorted(set(anchor_dates[ak])), dtype="datetime64[D]")
        pos = np.searchsorted(pdates, target_ns, side="right") - 1
        ds = (target_ns - pdates[pos]).astype(np.int16)
        dt = (pdates[pos + 1] - target_ns).astype(np.int16)
        days_since[ai] = ds
        days_to[ai] = dt
        phase[ai] = np.where(ds <= 15, ds, -dt)
    return anchor_keys, anchor_dates, ext_dates.to_period("M").unique(), phase, days_since, days_to


anchor_keys, anchor_dates, ext_m_all, signed_phase, days_since_mat, days_to_mat = build_payday_matrices(cal_table)
all_p = dates.to_period("M")
u_months = all_p.unique()
ext_m_map = {m: i for i, m in enumerate(ext_m_all)}

top_in_mask = np.zeros(dB.shape, dtype=bool)
month_obs = np.zeros((N_ACC, len(u_months)), dtype=bool)
for mi, m in enumerate(u_months):
    cols = np.flatnonzero(all_p == m)
    month_obs[:, mi] = np.isfinite(dB[:, cols]).any(1)
    sub = np.where(dB[:, cols] >= MIN_INFLOW_EUR, dB[:, cols], -np.inf)
    bi = np.argmax(sub, axis=1)
    ok = np.max(sub, axis=1) > 0
    top_in_mask[np.flatnonzero(ok), cols[bi[ok]]] = True

top_ex = np.zeros((N_ACC, len(anchor_keys), len(u_months)), dtype=bool)
top_t1 = np.zeros_like(top_ex)
for mi, m in enumerate(u_months):
    em = ext_m_map[m]
    for ai, ak in enumerate(anchor_keys):
        j = col_index.get(anchor_dates[ak][em])
        if j is not None:
            top_ex[:, ai, mi] = top_in_mask[:, j]
            top_t1[:, ai, mi] = top_in_mask[:, max(0, j - 1):min(N_DAYS, j + 2)].any(1)

tie_bonus = np.array([{"bday_end": 4, "dom_next": 3, "bday_start": 2, "dom_prev": 1}[k[0]] * 1e-6 for k in anchor_keys])
_aid_cache = {}


def anchor_ids_at(end_idx):
    """Causal anchor index (-1 if no payday) learned strictly from months completed <= dates[end_idx - 1]."""
    key = dates[end_idx - 1].to_period("M")
    if key not in _aid_cache:
        end_ts = dates[end_idx - 1]
        cm = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
        oc = month_obs[:, cm].sum(1)
        denom = np.maximum(oc, 1)[:, None]
        s1 = top_t1[:, :, cm].sum(2) / denom
        se = top_ex[:, :, cm].sum(2) / denom
        bi = np.argmax(s1 + 1e-3 * se + tie_bonus[None, :], axis=1)
        ok = (oc >= 6) & (s1[np.arange(N_ACC), bi] >= PAYDAY_MIN_SHARE)
        _aid_cache[key] = np.where(ok, bi, -1)
    return _aid_cache[key]


def weighted_median_inv(A):
    valid = np.isfinite(A)
    w = np.where(valid, 1.0 / (np.abs(np.where(valid, A, 0.0)) + MAPE_OFFSET), 0.0)
    order = np.argsort(np.where(valid, A, np.inf), axis=1)
    As = np.take_along_axis(A, order, 1)
    cw = np.cumsum(np.take_along_axis(w, order, 1), 1)
    tot = cw[:, -1]
    idx = (cw >= tot[:, None] / 2).argmax(1)
    return np.where(tot > 0, As[np.arange(len(A)), idx], np.nan)


_prof_cache, _aln_cache = {}, {}


def profile_parts(end, M=365, tol=2, mask=None):
    """Calendar-day profile (weighted median and sign agreement) for horizon days after `end`."""
    m_key = None if mask is None else hash(np.asarray(mask, bool).tobytes())
    key = (end, M, tol, m_key)
    if key not in _prof_cache:
        sel = np.ones(N_ACC, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        ids = np.flatnonzero(sel)
        hist = np.arange(max(0, end - M), end)
        hd = dom[hist]
        T_sub = B[ids, :end]
        P = np.full((N_ACC, HORIZON), np.nan)
        C = np.full_like(P, np.nan)
        if len(ids):
            last_sub = T_sub[:, -1]
            for h in range(HORIZON):
                diff = np.minimum(np.abs(hd - dom[end + h]), 31 - np.abs(hd - dom[end + h]))
                X = T_sub[:, hist[diff <= tol] - hist[0]]
                med = weighted_median_inv(X)
                P[ids, h] = np.where(np.isfinite(med), med, last_sub)
                C[ids, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        _prof_cache[key] = (P, C)
    return _prof_cache[key]


def aligned_profile_parts(end, tol=1, fallback_tol=2, mask=None):
    """Payday-aligned profile for payday accounts (`anchor_ids >= 0`), calendar-day profile otherwise."""
    m_key = None if mask is None else hash(np.asarray(mask, bool).tobytes())
    key = (end, tol, fallback_tol, m_key)
    if key not in _aln_cache:
        aids = anchor_ids_at(end)
        sel = np.ones(N_ACC, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        has_pd = (aids >= 0) & sel
        hist = np.arange(max(0, end - 365), end)
        h0 = hist[0]
        P = np.full((N_ACC, HORIZON), np.nan)
        C = np.full_like(P, np.nan)

        no_pd = np.flatnonzero((aids < 0) & sel)
        if len(no_pd):
            hd = dom[hist]
            T_no = B[no_pd, :end]
            last_no = T_no[:, -1]
            for h in range(HORIZON):
                diff = np.minimum(np.abs(hd - dom[end + h]), 31 - np.abs(hd - dom[end + h]))
                X = T_no[:, hist[diff <= fallback_tol] - h0]
                med = weighted_median_inv(X)
                P[no_pd, h] = np.where(np.isfinite(med), med, last_no)
                C[no_pd, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)

        if has_pd.any():
            pd_ids = np.flatnonzero(has_pd)
            ph_mat = signed_phase[aids[pd_ids]][:, hist]
            T_pd_hist = B[pd_ids][:, hist]
            last_pd = B[pd_ids, end - 1]
            for h in range(HORIZON):
                ph_tgt = signed_phase[aids[pd_ids], end + h]
                diff = np.abs(ph_mat - ph_tgt[:, None])
                diff = np.minimum(diff, 30 - diff)
                X = np.where(diff <= tol, T_pd_hist, np.nan)
                med = weighted_median_inv(X)
                P[pd_ids, h] = np.where(np.isfinite(med), med, last_pd)
                C[pd_ids, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        _aln_cache[key] = (P, C)
    return _aln_cache[key]


# %% [markdown]
# ## 3. Non-volatile reference forecasts of the current best pipeline
#
# Since T15 changes only the `volatile positive` LightGBM forecasts, the forecasts of the `dormant`,
# `near-zero / overdraft` (aligned profile + recent-range guard), and `stable positive` (ARIMA) segments are fixed
# across every T15 candidate. We compute them once per tuning fold so `full_pipeline_sums` scores any LightGBM
# variant identically on the entire book as well as inside the `volatile positive` segment.

# %%
def gated(P, C, q, s):
    return np.where(C >= q, P * s, 0.0)


def recent_range_guard(G, T, days=30):
    lo, hi = np.nanmin(T[:, -days:], 1)[:, None], np.nanmax(T[:, -days:], 1)[:, None]
    return np.where(G != 0, np.clip(G, lo, hi), 0.0)


def near_aligned_forecast(e, m_nz):
    inner = [(ie, *aligned_profile_parts(ie, mask=m_nz)) for ie in (e - 60, e - 30)]
    scores = {
        (q, s): sum(float(100 * np.mean(ape(B[m_nz, ie:ie + HORIZON], gated(P, C, q, s)[m_nz]))) for ie, P, C in inner)
        for q in Q_GRID for s in S_GRID
    }
    q, s = min(scores, key=scores.get)
    P, C = aligned_profile_parts(e, mask=m_nz)
    return recent_range_guard(gated(P, C, q, s), B[:, :e])


def arima_forecast(e, mask):
    """AutoARIMA for stable positive accounts when `statsforecast` is installed; otherwise constant last balance.
    Because T15 only alters volatile accounts, `stable positive` cancels identically in paired differences and sits
    far below the global ~70% per-account median under both ARIMA and last balance."""
    out = np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float)
    ids = np.where(mask)[0]
    if len(ids) == 0 or not HAS_STATSFORECAST:
        return out
    W = pd.DataFrame(B[ids, max(0, e - FIT_DAYS):e]).ffill(axis=1).to_numpy()
    n_fit_len = W.shape[1]
    try:
        long = pd.DataFrame({
            "unique_id": np.repeat(ids, n_fit_len),
            "ds": np.tile(dates[e - n_fit_len:e], len(ids)),
            "y": W.ravel(),
        }).dropna()
        sf = StatsForecast(models=[AutoARIMA(season_length=1, alias="arima_ns")], freq="D",
                           n_jobs=N_JOBS, fallback_model=Naive())
        fc = sf.forecast(h=HORIZON, df=long)
        fc = fc.reset_index() if "unique_id" not in fc.columns else fc
        M = fc.pivot(index="unique_id", columns="ds", values="arima_ns")
        out[M.index.to_numpy().astype(int)] = M.to_numpy()
    except Exception:
        pass
    return np.where(np.isfinite(out), out, B[:, e - 1][:, None])


seg_s1 = {o: segments(B[:, :cut[o]]) for o in TUNING}
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
naive = {o: np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1) for o in TUNING}
vo_masks = {o: seg_s1[o] == "volatile positive" for o in TUNING}
nz_masks = {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}

non_vol_base = {}
for o in TUNING:
    e = cut[o]
    F = np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float)
    F[nz_masks[o]] = near_aligned_forecast(e, nz_masks[o])[nz_masks[o]]
    st = seg_s1[o] == "stable positive"
    F[st] = arima_forecast(e, st)[st]
    non_vol_base[o] = F
print(f"Non-volatile reference forecasts ready ({time.perf_counter() - t_start:.1f}s)", flush=True)


def full_pipeline_sums(vo_fc_by_fold):
    sums = {}
    for o in TUNING:
        F = non_vol_base[o].copy()
        m = vo_masks[o]
        F[m] = vo_fc_by_fold[o][m]
        sums[o] = account_sums(actual[o], F, naive[o])
    return sums


# %% [markdown]
# ## 4. Causal origin cache and the four T15 feature groups
#
# Instead of recomputing rolling statistics and profiles repeatedly for every LightGBM variant, we precompute a
# single causal feature table at every needed cut `j` strictly from `B[:, :j]` over the union of accounts that appear
# in `volatile positive` in any tuning fold. Each candidate feature group then selects a clean subset of columns:
#
# 1. **Payday clock (`payday_clock`):** `has_payday`, `days_since_payday`, `days_to_payday`, `profile_aligned`, `agree_aligned`
# 2. **T9 calendar (`calendar`):** `is_business_day`, `is_holiday`, `bday_to_end`, `is_day8_rule`, `is_extra_month`
# 3. **Spending speed (`spending_speed`):** median `2`-day immediate post-payday outflow (`imm_outflow_2d`), `5`-day outflow (`spend_5d`), `14`-day daily spend rate (`spend_rate_14d`), current cycle drawdown (`drawdown_since_pd`), and 30-day average daily outflow (`neg_flow_30d`, defined for all accounts)
# 4. **Level-change signals (`level_change`):** `med30_over_med365` and `share90_below_10pct`

# %%
BASE_FEATURES = [
    "last", "mean30", "med90", "min30", "max30", "std30", "pos90", "ref",
    "horizon", "dom", "dow", "profile", "agree",
]
FEATURE_GROUPS = {
    "payday_clock": ["has_payday", "days_since_payday", "days_to_payday", "profile_aligned", "agree_aligned"],
    "calendar": ["is_business_day", "is_holiday", "bday_to_end", "is_day8_rule", "is_extra_month"],
    "spending_speed": ["imm_outflow_2d", "spend_5d", "spend_rate_14d", "drawdown_since_pd", "neg_flow_30d"],
    "level_change": ["med30_over_med365", "share90_below_10pct"],
}
ALL_FEATURES = BASE_FEATURES + sum(FEATURE_GROUPS.values(), [])
FEAT_IDX = {f: k for k, f in enumerate(ALL_FEATURES)}

vol_union = np.zeros(N_ACC, dtype=bool)
for m in vo_masks.values():
    vol_union |= m
vol_union_ids = np.flatnonzero(vol_union)

max_e = max(cut[o] for o in TUNING)
needed_cuts = sorted(
    set(range(365, max_e - HORIZON + 1, 15))
    | {cut[o] - HORIZON for o in TUNING}
    | {cut[o] for o in TUNING}
)


def fill(x, fb):
    return np.where(np.isfinite(x), x, fb)


def build_origin_table(j):
    """Build causal base + 4 T15 feature groups for cut index `j` over `vol_union_ids`."""
    T = B[:, :j]
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])

    P_cal, C_cal = profile_parts(j, mask=vol_union)
    P_aln, C_aln = aligned_profile_parts(j, mask=vol_union)
    aids = anchor_ids_at(j)

    # Group 4 (level_change) & non-payday 30d outflow computed strictly before j
    med365 = np.nanmedian(T[:, -365:], 1)
    denom365 = np.maximum(np.abs(med365), EPS)
    med30_over_med365 = np.clip(np.nanmedian(T[:, -30:], 1) / denom365, -20.0, 20.0)
    share90_below_10pct = np.nanmean(np.abs(T[:, -90:]) < 0.10 * denom365[:, None], 1)

    d30 = np.diff(B[:, max(0, j - 31):j], axis=1)
    neg_flow_30d = -np.nanmean(np.minimum(d30, 0.0), axis=1) / typical

    # Group 3 (post-payday spending speeds) computed strictly from cycles closing < j
    imm2 = np.full(N_ACC, np.nan)
    sp5 = np.full(N_ACC, np.nan)
    sr14 = np.full(N_ACC, np.nan)
    dd_cur = np.full(N_ACC, np.nan)
    t_hist0 = max(0, j - 365)
    for i in vol_union_ids:
        aid = int(aids[i])
        if aid < 0:
            continue
        p_cols = t_hist0 + np.flatnonzero(days_since_mat[aid, t_hist0:j] == 0)
        if len(p_cols):
            p_last = int(p_cols[-1])
            if np.isfinite(B[i, p_last]) and np.isfinite(B[i, j - 1]):
                dd_cur[i] = (B[i, p_last] - B[i, j - 1]) / typical[i]
        p2 = p_cols[p_cols <= j - 3]
        if len(p2) >= 2:
            v2 = (B[i, p2] - B[i, p2 + 2]) / typical[i]
            if np.isfinite(v2).sum() >= 2:
                imm2[i] = float(np.nanmedian(v2))
        p5 = p_cols[p_cols <= j - 6]
        if len(p5) >= 2:
            v5 = (B[i, p5] - B[i, p5 + 5]) / typical[i]
            if np.isfinite(v5).sum() >= 2:
                sp5[i] = float(np.nanmedian(v5))
        p14 = p_cols[p_cols <= j - 16]
        if len(p14) >= 2:
            v14 = (B[i, p14 + 1] - B[i, p14 + 15]) / (14.0 * typical[i])
            if np.isfinite(v14).sum() >= 2:
                sr14[i] = float(np.nanmedian(v14))

    static = {
        "last": (T[:, -1] - ref) / typical,
        "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typical,
        "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typical,
        "min30": (np.nanmin(T[:, -30:], 1) - ref) / typical,
        "max30": (np.nanmax(T[:, -30:], 1) - ref) / typical,
        "std30": np.nanstd(T[:, -30:], 1) / typical,
        "pos90": np.nanmean(T[:, -90:] > 0, 1),
        "ref": ref / typical,
        "has_payday": (aids >= 0).astype(float),
        "imm_outflow_2d": imm2,
        "spend_5d": sp5,
        "spend_rate_14d": sr14,
        "drawdown_since_pd": dd_cur,
        "neg_flow_30d": neg_flow_30d,
        "med30_over_med365": med30_over_med365,
        "share90_below_10pct": share90_below_10pct,
    }

    ids = vol_union_ids
    n_id = len(ids)
    aids_sub = aids[ids]
    pd_ok = aids_sub >= 0

    cols_map = {k: np.tile(v[ids], HORIZON) for k, v in static.items()}
    cols_map["horizon"] = np.repeat(np.arange(1, HORIZON + 1, dtype=np.float32), n_id)
    cols_map["dom"] = np.repeat(dom[j:j + HORIZON].astype(np.float32), n_id)
    cols_map["dow"] = np.repeat(dates[j:j + HORIZON].dayofweek.to_numpy(dtype=np.float32), n_id)
    cols_map["profile"] = ((P_cal[ids] - ref[ids, None]) / typical[ids, None]).T.ravel()
    cols_map["agree"] = C_cal[ids].T.ravel()
    cols_map["profile_aligned"] = ((P_aln[ids] - ref[ids, None]) / typical[ids, None]).T.ravel()
    cols_map["agree_aligned"] = C_aln[ids].T.ravel()

    ds_grid = np.full((HORIZON, n_id), np.nan, dtype=np.float32)
    dt_grid = np.full((HORIZON, n_id), np.nan, dtype=np.float32)
    if pd_ok.any():
        ds_grid[:, pd_ok] = days_since_mat[aids_sub[pd_ok]][:, j:j + HORIZON].T
        dt_grid[:, pd_ok] = days_to_mat[aids_sub[pd_ok]][:, j:j + HORIZON].T
    cols_map["days_since_payday"] = ds_grid.ravel()
    cols_map["days_to_payday"] = dt_grid.ravel()

    for c_k, arr in cal_arr.items():
        cols_map[c_k] = np.repeat(arr[j:j + HORIZON].astype(np.float32), n_id)

    X_f32 = np.column_stack([cols_map[f] for f in ALL_FEATURES]).astype(np.float32)
    acct_i32 = np.tile(ids.astype(np.int32), HORIZON)
    hor_i16 = np.repeat(np.arange(HORIZON, dtype=np.int16), n_id)
    A_target = B[acct_i32, j + hor_i16]
    y_f32 = ((A_target - ref[acct_i32]) / typical[acct_i32]).astype(np.float32)
    w_f32 = np.minimum(typical[acct_i32] / (np.abs(A_target) + MAPE_OFFSET), WEIGHT_CAP).astype(np.float32)
    valid = np.isfinite(A_target) & np.isfinite(cols_map["last"])
    return {
        "X": X_f32, "y": y_f32, "w": w_f32, "acct": acct_i32,
        "hor": hor_i16, "valid": valid, "ref": ref, "typical": typical,
    }


t_cache0 = time.perf_counter()
origin_cache = {j: build_origin_table(j) for j in needed_cuts}
print(f"Precomputed causal origin cache ({len(needed_cuts)} cuts x {len(vol_union_ids)} volatile accounts) "
      f"in {time.perf_counter() - t_cache0:.2f}s", flush=True)


def zero_small(F, T, c):
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    return np.where(np.abs(F) < c * typical[:, None], 0.0, F)


def gbm_forecast_cached(e, mask, feature_cols, step=15):
    col_ids = [FEAT_IDX[c] for c in feature_cols]
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        c_j = origin_cache[j]
        sel = mask[c_j["acct"]] & c_j["valid"]
        if sel.any():
            Xs.append(c_j["X"][sel][:, col_ids])
            ys.append(c_j["y"][sel])
            ws.append(c_j["w"][sel])
    X_tr = np.vstack(Xs)
    y_tr = np.concatenate(ys)
    w_tr = np.concatenate(ws)
    model = lgb.LGBMRegressor(**GBM_PARAMS).fit(X_tr, y_tr, sample_weight=w_tr)

    c_e = origin_cache[e]
    p_sel = mask[c_e["acct"]]
    ac_p = c_e["acct"][p_sel]
    pred = model.predict(c_e["X"][p_sel][:, col_ids]) * c_e["typical"][ac_p] + c_e["ref"][ac_p]
    out = np.full((N_ACC, HORIZON), np.nan)
    out[ac_p, c_e["hor"][p_sel]] = pred
    return out, model


def run_gbm_variant(feature_cols):
    fc_by_fold = {}
    last_model = None
    c_picks = []
    for o in TUNING:
        e = cut[o]
        m = vo_masks[o]
        F_in, _ = gbm_forecast_cached(e - HORIZON, m, feature_cols)
        A_in = B[:, e - HORIZON:e]
        scored = {c: evaluate(A_in[m], zero_small(F_in, B[:, :e - HORIZON], c)[m]) for c in ZERO_GRID}
        allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
        c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
        c_picks.append(c_best)
        F_e, mod_e = gbm_forecast_cached(e, m, feature_cols)
        fc_by_fold[o] = zero_small(F_e, B[:, :e], c_best)
        if o == TUNING[-1]:
            last_model = mod_e
    return fc_by_fold, last_model, c_picks


# %% [markdown]
# ## 5. Forward stepwise Rule 12 evaluation and diagnostics
#
# First we confirm the `base` volatile LightGBM inside the current best pipeline, then run Round 1 testing each of
# the four feature groups separately against `base`. Whenever one or more groups pass Rule 12 on the full book, we
# lock in the strongest passing group (largest reduction in official MAPE) and re-test the remaining groups on top of it
# until no remaining group clears Rule 12. Finally, we evaluate all four groups together as an empirical check against
# overfitting.

# %%
t_eval0 = time.perf_counter()
base_fc, base_model, base_cs = run_gbm_variant(BASE_FEATURES)
base_all_sums = full_pipeline_sums(base_fc)
base_vo_sums = {o: account_sums(actual[o], base_fc[o], naive[o]) for o in TUNING}

base_eval_all = pd.DataFrame([evaluate(actual[o], np.where(vo_masks[o][:, None], base_fc[o], non_vol_base[o]), naive[o])
                              for o in TUNING], index=[str(o.date()) for o in TUNING])
base_eval_vo = pd.DataFrame([evaluate(actual[o][vo_masks[o]], base_fc[o][vo_masks[o]], naive[o][vo_masks[o]])
                             for o in TUNING], index=[str(o.date()) for o in TUNING])
print(f"\nBase pipeline full mean across 4 folds: official MAPE {base_eval_all['MAPE (official)'].mean():.2f}% | "
      f"volatile-only MAPE {base_eval_vo['MAPE (official)'].mean():.2f}% | "
      f"volatile MAE {base_eval_vo['MAE (EUR)'].mean():.1f} EUR | c picks {base_cs}")

all_decisions = []
vo_decisions = []
fold_rows = []
variants_store = {"base": (base_fc, base_model, BASE_FEATURES)}


def _record_fold_metrics(label, fc_dict):
    for o in TUNING:
        full_fc = np.where(vo_masks[o][:, None], fc_dict[o], non_vol_base[o])
        ev_all = evaluate(actual[o], full_fc, naive[o])
        ev_vo = evaluate(actual[o][vo_masks[o]], fc_dict[o][vo_masks[o]], naive[o][vo_masks[o]])
        fold_rows.append({
            "variant": label,
            "fold": str(o.date()),
            "all_official_MAPE": ev_all["MAPE (official)"],
            "all_MAE_EUR": ev_all["MAE (EUR)"],
            "volatile_official_MAPE": ev_vo["MAPE (official)"],
            "volatile_median_MAPE": ev_vo["median per-account MAPE"],
            "volatile_MAE_EUR": ev_vo["MAE (EUR)"],
            "volatile_MASE": ev_vo["MASE vs last balance"],
        })


_record_fold_metrics("base", base_fc)

selected_groups = []
remaining = list(FEATURE_GROUPS.keys())
curr_cols = list(BASE_FEATURES)
curr_all_sums = base_all_sums
curr_vo_sums = base_vo_sums
curr_label = "base"
round_num = 1

while remaining:
    r_label = f"Round {round_num} (vs {curr_label})"
    round_cands = []
    for grp in remaining:
        cand_name = "+".join(selected_groups + [grp])
        cand_cols = curr_cols + FEATURE_GROUPS[grp]
        fc_c, mod_c, cs_c = run_gbm_variant(cand_cols)
        c_all_sums = full_pipeline_sums(fc_c)
        c_vo_sums = {o: account_sums(actual[o], fc_c[o], naive[o]) for o in TUNING}

        dec_all = decide(cand_name, c_all_sums, curr_all_sums, round_label=r_label)
        dec_vo = decide(cand_name, c_vo_sums, curr_vo_sums, masks=vo_masks, round_label=r_label)
        print(f"  [{r_label}] {cand_name}: official MAPE {dec_all['MAPE (official): difference']:+.3f} p.p. "
              f"({dec_all['folds won']}) | vol MAE {dec_vo['MAE (EUR): difference']:+.1f} EUR | "
              f"rule12={dec_all['accepted (rule 12)']}", flush=True)
        all_decisions.append(dec_all)
        vo_decisions.append(dec_vo)
        variants_store[cand_name] = (fc_c, mod_c, cand_cols)
        if round_num == 1:
            _record_fold_metrics(grp, fc_c)
        round_cands.append((grp, cand_name, cand_cols, dec_all, c_all_sums, c_vo_sums, fc_c))

    passing = [item for item in round_cands if item[3]["accepted (rule 12)"]]
    if not passing:
        break
    best_item = min(passing, key=lambda x: x[3]["MAPE (official): difference"])
    selected_groups.append(best_item[0])
    remaining.remove(best_item[0])
    curr_label = best_item[1]
    curr_cols = best_item[2]
    curr_all_sums = best_item[4]
    curr_vo_sums = best_item[5]
    if round_num > 1:
        _record_fold_metrics(curr_label, best_item[6])
    round_num += 1

# Stepwise winner vs base (overall net delta)
if selected_groups:
    win_name = "+".join(selected_groups)
    win_fc, win_model, win_cols = variants_store[win_name]
    win_all_sums = full_pipeline_sums(win_fc)
    win_vo_sums = {o: account_sums(actual[o], win_fc[o], naive[o]) for o in TUNING}
    all_decisions.append(decide(f"STEPWISE WINNER ({win_name}) vs base", win_all_sums, base_all_sums, round_label="Summary"))
    vo_decisions.append(decide(f"STEPWISE WINNER ({win_name}) vs base", win_vo_sums, base_vo_sums, masks=vo_masks, round_label="Summary"))
else:
    win_name = "base"
    win_fc, win_model, win_cols = base_fc, base_model, BASE_FEATURES

# All 4 groups diagnostic vs base
all4_cols = BASE_FEATURES + sum(FEATURE_GROUPS.values(), [])
all4_fc, all4_model, all4_cs = run_gbm_variant(all4_cols)
all4_all_sums = full_pipeline_sums(all4_fc)
all4_vo_sums = {o: account_sums(actual[o], all4_fc[o], naive[o]) for o in TUNING}
all_decisions.append(decide("all_4_groups vs base (diagnostic)", all4_all_sums, base_all_sums, round_label="Diagnostic"))
vo_decisions.append(decide("all_4_groups vs base (diagnostic)", all4_vo_sums, base_vo_sums, masks=vo_masks, round_label="Diagnostic"))
_record_fold_metrics("all_4_groups", all4_fc)

print(f"\nT15 evaluation finished in {time.perf_counter() - t_eval0:.1f}s | Stepwise winner: {win_name}")

dec_all_df = pd.DataFrame(all_decisions)
dec_vo_df = pd.DataFrame(vo_decisions)
by_fold_df = pd.DataFrame(fold_rows)

print("\n=== T15 Rule 12 Decisions (All Accounts) ===")
print(dec_all_df.set_index(["round", "candidate"]).T.round(3).to_string())
print("\n=== T15 Rule 12 Decisions (Volatile Positive Segment Only) ===")
print(dec_vo_df.set_index(["round", "candidate"]).T.round(3).to_string())

imp_model = win_model if selected_groups else all4_model
imp_cols = win_cols if selected_groups else all4_cols
imp_label = win_name if selected_groups else "all_4_groups"
imp_df = pd.DataFrame({
    "feature": imp_cols,
    "gain": imp_model.booster_.feature_importance(importance_type="gain"),
    "split": imp_model.booster_.feature_importance(importance_type="split"),
}).sort_values("gain", ascending=False).reset_index(drop=True)
print(f"\nTop 15 LightGBM features by gain on 2022-11-01 ({imp_label}):")
print(imp_df.head(15).round(2).to_string(index=False))

save_result(dec_all_df, "03_t15_gbm_stepwise_decisions",
            "T15 forward stepwise Rule 12 decisions on all accounts (with 95% and 99% bootstrap CIs)", index=False)
save_result(dec_vo_df, "03_t15_gbm_volatile_segment",
            "T15 forward stepwise comparison strictly on volatile positive accounts", index=False)
save_result(by_fold_df, "03_t15_gbm_by_fold",
            "Per-fold MAPE, MAE, and MASE for base, Round-1 T15 groups, stepwise winner, and all-4 diagnostic", index=False)
save_result(imp_df, "03_t15_feature_importance",
            "Feature importances (gain and split) of the selected/diagnostic LightGBM model at 2022-11-01", index=False)

# %% [markdown]
# ## 6. Visual comparison and conclusions

# %%
# Plot Round-1 single-group differences + stepwise winner + all-4 diagnostic (all vs base, official MAPE +/- 95% CI)
plot_rows = []
for g in FEATURE_GROUPS:
    r = dec_all_df[(dec_all_df["round"].str.startswith("Round 1")) & (dec_all_df["candidate"] == g)].iloc[0]
    plot_rows.append(r)
if selected_groups:
    plot_rows.append(dec_all_df[dec_all_df["round"] == "Summary"].iloc[0])
plot_rows.append(dec_all_df[dec_all_df["round"] == "Diagnostic"].iloc[0])
plot_df = pd.DataFrame(plot_rows)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

y_pos = np.arange(len(plot_df))
diff_vals = plot_df["MAPE (official): difference"].to_numpy()
lo_err = diff_vals - plot_df["official MAPE: ci95 low"].to_numpy()
hi_err = plot_df["official MAPE: ci95 high"].to_numpy() - diff_vals
colors = ["#2ca02c" if acc else "#d62728" for acc in plot_df["accepted (rule 12)"]]

axes[0].axvline(0.0, color="black", ls="--", lw=1)
axes[0].errorbar(diff_vals, y_pos, xerr=[lo_err, hi_err], fmt="none", ecolor="#555555", elinewidth=1.4, capsize=3)
axes[0].scatter(diff_vals, y_pos, c=colors, s=55, zorder=3)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(plot_df["candidate"])
axes[0].invert_yaxis()
axes[0].set(title="T15 Official MAPE change vs base (all accounts, 95% CI)", xlabel="difference in percentage points (< 0 improves)")
axes[0].grid(axis="x", alpha=0.25)

top_imp = imp_df.head(15).iloc[::-1]
bar_colors = ["#1f77b4" if f in BASE_FEATURES else "#ff7f0e" for f in top_imp["feature"]]
axes[1].barh(top_imp["feature"], top_imp["gain"], color=bar_colors)
axes[1].set(title=f"Top 15 gain importances ({imp_label}, 2022-11-01)", xlabel="LightGBM total gain")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
save_figure(fig, "03_s7_t15_gbm_features")
plt.close(fig)

# %% [markdown]
# **Findings on `medium-dataset.csv` (`500` accounts, `227` ever volatile across the tuning folds):**
# None of the four candidate feature groups passes forward stepwise Rule 12, so **`base` remains the winner** for the
# official-MAPE LightGBM model:
#
# - **`payday_clock`**: `+0.959 p.p.` official MAPE (`1/4` folds won, 95% CI `[-1.183, +3.673]`, 99% CI
#   `[-1.568, +4.863]`), despite improving median per-account MAPE (`-1.469 p.p.`), `|actual| >= €100` (`-0.876 p.p.`),
#   overall MAE (`-€64.2`, `-€199.6` on volatile accounts), and volatile official MAPE without the top account
#   (`-1.625 p.p.`).
# - **`calendar`**: `-0.222 p.p.` official MAPE (`2/4` folds won, 95% CI `[-1.597, +1.017]`), failing Rule 12 on folds
#   won and worsening median per-account MAPE (`+1.253 p.p.`), `|actual| >= €100` (`+0.613 p.p.`), and MAE (`+€69.0`).
# - **`spending_speed`**: `+1.119 p.p.` official MAPE (`1/4` folds won, 95% CI `[-0.047, +2.643]`) and `+€18.7` MAE,
#   with modest gains on median per-account MAPE (`-0.875 p.p.`) and `|actual| >= €100` (`-0.344 p.p.`).
# - **`level_change`**: `+0.449 p.p.` official MAPE (`1/4` folds won, 95% CI `[-0.911, +1.875]`), **but cuts MAE by
#   `-€163.4` overall (`-€508.8` on volatile accounts, MASE `-0.047` overall / `-0.110` volatile)** — the strongest euro
#   improvement of any group.
# - **`all_4_groups` (diagnostic)**: `+1.022 p.p.` official MAPE (`1/4` folds won, 95% CI `[-1.193, +3.965]`), while
#   improving median per-account MAPE (`-2.231 p.p.`), `|actual| >= €100` (`-1.246 p.p.`), and overall MAE (`-€91.0`,
#   `-€283.0` volatile).
#
# In short, LightGBM uses the new covariates (`profile_aligned` ranks 2nd in total gain and `days_since_payday` 5th),
# and those features genuinely improve euro accuracy and typical/large balances, but extra variance on one or two
# extreme low-balance points prevents any group from beating `base` under the official `+€1` MAPE decision rule. We keep
# `base` in the official pipeline and record `level_change` and `payday_clock` as candidates for a euro-focused
# evaluation in section 8.

# %%
print("\nRegistered outputs:")
print(pd.DataFrame(saved_files).to_string(index=False))
