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
# # Sprint 3 draft · SARIMAX with T9 calendar regressors and current regime (T24)
#
# Draft for section 7.3 of notebook 03. It runs from the CSV of balances alone, like every notebook of the project,
# and tests whether adding deterministic calendar regressors from T9 (business days, last two business days of the
# month, day-8 pension rule, July/December extra months, plus each account's causal T10 payday window) and truncating
# training history to the current regime (`>= 90` days since the last large change point) improves the ARIMA forecasts
# on `stable positive` accounts under Rule 12. The final block (`2022-12-02` onwards) stays reserved and untouched.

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
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import holidays as _holidays
except ImportError:
    _holidays = None

try:
    import ruptures as _rpt
except ImportError:
    _rpt = None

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
MIN_REGIME_DAYS = 90
LARGE_UNITS = 3.0
RANDOM_STATE = 42
N_BOOT = 1000
N_JOBS = max(1, (os.cpu_count() or 2) - 1)

# Shared T9-T11 parameters
MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]
CAND_ORDERS = [(0, 1, 0), (0, 1, 1), (1, 1, 1)]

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
# ## 1. Data, calendar realignment, folds, and Rule 12 helpers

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
    """Sprint 1 rule-based segments over trailing 365 days."""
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
    }, index=BOOT_METRICS)
    return out, int(np.sum(np.array(per_fold) < 0)), len(folds)


def rule12(comp, wins, n_folds, use_interval=False):
    d = comp["difference"]
    ok = (d["MAPE (official)"] < 0 and d["median per-account MAPE"] <= 0
          and d[M100] <= 0 and wins >= n_folds - 1)
    if use_interval:
        ok = ok and comp.loc["MAPE (official)", "ci95 high"] < 0
    return bool(ok)


def decide(name, cand_sums, ref_sums, masks=None, scope="all accounts"):
    comp, wins, nf = compare(cand_sums, ref_sums, masks)
    return {
        "scope": scope,
        "candidate": name,
        "folds won": f"{wins} of {nf}",
        **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS},
        "official MAPE: ci95 low": comp.loc["MAPE (official)", "ci95 low"],
        "official MAPE: ci95 high": comp.loc["MAPE (official)", "ci95 high"],
        "accepted (rule 12)": rule12(comp, wins, nf),
        "accepted (rule 12 with the interval)": rule12(comp, wins, nf, use_interval=True),
    }


# %% [markdown]
# ## 2. T9 calendar regressors, T10 payday window, and causal current regime
#
# From the shared T9 calendar table we select four clean, deterministic regressors matching economic calendar effects:
# `is_business_day` (weekend zero-booking effect), `is_last_2bday` (end-of-month salaries), `is_day8_rule` (pensions on
# the 8th or next Monday), and `is_extra_month` (July/December extra payments). We also compute each account's causal
# payday window (`days_since in {0, 1}`) strictly before `cut` and each `stable positive` account's causal current
# regime start (via `ruptures` PELT when installed, or an `l1` median-shift fallback when absent), clipped to
# `[e - 365, e - 90]`.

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
    df["month"] = idx.month
    df["dow"] = idx.dayofweek
    df["is_weekend"] = df["dow"] >= 5
    df["is_holiday"] = idx.isin(pt_hol)
    df["is_business_day"] = ~df["is_weekend"]
    periods = idx.to_period("M")
    b_mask = df["is_business_day"]
    b_idx = idx[b_mask]
    df["bday_to_end"] = pd.Series(pd.NA, index=idx, dtype="Int64")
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
CAL_COLS = ["is_business_day", "is_last_2bday", "is_day8_rule", "is_extra_month"]
cal_table["is_last_2bday"] = (cal_table["bday_to_end"].fillna(-99) >= -1)
X_cal = cal_table[CAL_COLS].to_numpy(dtype=float)


def build_payday_matrices(cal_df):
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
    for ai, ak in enumerate(anchor_keys):
        pdates = np.array(sorted(set(anchor_dates[ak])), dtype="datetime64[D]")
        pos = np.searchsorted(pdates, target_ns, side="right") - 1
        ds = (target_ns - pdates[pos]).astype(np.int16)
        dt = (pdates[pos + 1] - target_ns).astype(np.int16)
        days_since[ai] = ds
        phase[ai] = np.where(ds <= 15, ds, -dt)
    return anchor_keys, anchor_dates, ext_dates.to_period("M").unique(), phase, days_since


anchor_keys, anchor_dates, ext_m_all, signed_phase, days_since_mat = build_payday_matrices(cal_table)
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


_aln_cache = {}


def aligned_profile_parts(end, tol=1, fallback_tol=2, mask=None):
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
                diff = np.minimum(np.abs(ph_mat - ph_tgt[:, None]), 30 - np.abs(ph_mat - ph_tgt[:, None]))
                X = np.where(diff <= tol, T_pd_hist, np.nan)
                med = weighted_median_inv(X)
                P[pd_ids, h] = np.where(np.isfinite(med), med, last_pd)
                C[pd_ids, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        _aln_cache[key] = (P, C)
    return _aln_cache[key]


def gated(P, C, q, s):
    return np.where(C >= q, P * s, 0.0)


def recent_range_guard(G, T, days=30):
    lo, hi = np.nanmin(T[:, -days:], 1)[:, None], np.nanmax(T[:, -days:], 1)[:, None]
    return np.where(G != 0, np.clip(G, lo, hi), 0.0)


def near_aligned_forecast(e, m_nz):
    inner = [(ie, *aligned_profile_parts(ie, mask=m_nz)) for ie in (e - 60, e - 30)]
    scores = {(q, s): sum(float(100 * np.mean(ape(B[m_nz, ie:ie + HORIZON], gated(P, C, q, s)[m_nz])))
                          for ie, P, C in inner) for q in Q_GRID for s in S_GRID}
    q, s = min(scores, key=scores.get)
    P, C = aligned_profile_parts(e, mask=m_nz)
    return recent_range_guard(gated(P, C, q, s), B[:, :e])


def regime_start_for_cut(e, stable_mask):
    """Causal current-regime start index in [e - FIT_DAYS, e - MIN_REGIME_DAYS] for each account."""
    starts = np.full(N_ACC, max(0, e - FIT_DAYS), dtype=int)
    lo_min = max(0, e - FIT_DAYS)
    hi_max = max(lo_min, e - MIN_REGIME_DAYS)
    for i in np.flatnonzero(stable_mask):
        w = B[i, lo_min:e]
        fin = np.isfinite(w)
        if fin.sum() < MIN_REGIME_DAYS + 30:
            starts[i] = lo_min
            continue
        dw = np.diff(w[fin])
        nz = np.abs(dw[dw != 0])
        scale = float(np.median(nz)) if len(nz) else float(np.std(dw) or 1.0)
        scale = max(scale, 1.0)
        picked = lo_min
        if _rpt is not None:
            try:
                sig = (w / scale)[fin]
                bkps = _rpt.Pelt(model="l1", min_size=30, jump=5).fit(sig).predict(pen=5.0 * np.log(len(sig)))
                for b in bkps[:-1]:
                    if b >= 30 and len(sig) - b >= 30:
                        pre_m = float(np.median(w[fin][max(0, b - 30):b]))
                        post_m = float(np.median(w[fin][b:min(len(sig), b + 30)]))
                        if abs(post_m - pre_m) >= LARGE_UNITS * scale:
                            picked = lo_min + int(np.flatnonzero(fin)[b])
            except Exception:
                pass
        else:
            vals = np.where(fin, w, np.nanmedian(w))
            best_pos, best_jump = None, 0.0
            for k in range(30, len(vals) - 30, 5):
                jmp = abs(float(np.median(vals[k:k + 30])) - float(np.median(vals[k - 30:k])))
                if jmp >= LARGE_UNITS * scale and jmp >= best_jump:
                    best_jump = jmp
                    best_pos = k
            if best_pos is not None:
                picked = lo_min + best_pos
        starts[i] = int(np.clip(picked, lo_min, hi_max))
    return starts


# %% [markdown]
# ## 3. Dual-backend SARIMAX engine with stability guard
#
# When `statsforecast` is installed, we use `AutoARIMA(season_length=1)` with external regressors passed via `df` and
# `X_df`; otherwise we fit `statsmodels` `SARIMAX` across `[(0, 1, 0), (0, 1, 1), (1, 1, 1)]` in parallel by AICc.
# For each account's training window we drop any zero-variance or collinear exogenous columns before fitting, and wrap
# every forecast in an empirical explosion guard (`|fc| <= max(5 * max(|y|), max(|y|) + 10 * std(y), €1,000)`),
# counting and reporting every guard fallback cleanly.

# %%
def _clean_exog_train_fut(X_tr, X_fut):
    """Drop zero-variance or rank-deficient differenced columns strictly from X_tr; apply exact same mask to X_fut."""
    if X_tr is None or X_tr.shape[1] == 0:
        return None, None
    keep = np.nanstd(X_tr, axis=0) > 1e-8
    if not keep.any():
        return None, None
    Xt = X_tr[:, keep]
    Xf = X_fut[:, keep]
    # Check rank of first differences (since d=1 inside SARIMAX)
    dX = np.diff(Xt, axis=0)
    col_keep = []
    accepted = []
    for c_idx in range(dX.shape[1]):
        if np.std(dX[:, c_idx]) < 1e-8:
            continue
        cand = np.column_stack(accepted + [dX[:, c_idx]]) if accepted else dX[:, c_idx:c_idx + 1]
        if np.linalg.matrix_rank(cand) == cand.shape[1]:
            accepted.append(dX[:, c_idx])
            col_keep.append(c_idx)
    if not col_keep:
        return None, None
    return Xt[:, col_keep], Xf[:, col_keep]


def _sarimax_one_sm(acc_id, y_vals, X_tr, X_fut):
    warnings.filterwarnings("ignore")
    y_fin = np.asarray(y_vals, dtype="float64")
    fallback = np.repeat(y_fin[-1], HORIZON)
    if len(y_fin) < 20 or np.nanstd(y_fin) == 0:
        return acc_id, fallback, False

    Xt, Xf = _clean_exog_train_fut(X_tr, X_fut)
    max_abs_y = float(np.max(np.abs(y_fin)))
    sd_y = float(np.std(y_fin))
    hi_bound = max(5.0 * max_abs_y, max_abs_y + 10.0 * sd_y, 1000.0)

    best_aicc = np.inf
    best_fc = None
    for ord_ in CAND_ORDERS:
        try:
            mod = SARIMAX(y_fin, exog=Xt, order=ord_, enforce_stationarity=False, enforce_invertibility=False)
            fit = mod.fit(disp=False, maxiter=50)
            if np.isfinite(fit.aicc) and fit.aicc < best_aicc:
                fc = np.asarray(fit.forecast(steps=HORIZON, exog=Xf), dtype="float64")
                if np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= hi_bound:
                    best_aicc = float(fit.aicc)
                    best_fc = fc
        except Exception:
            continue

    if best_fc is None:
        # Retry pure ARIMA without exog if exog caused numerical issues
        if Xt is not None:
            for ord_ in CAND_ORDERS:
                try:
                    fit = SARIMAX(y_fin, exog=None, order=ord_, enforce_stationarity=False,
                                  enforce_invertibility=False).fit(disp=False, maxiter=50)
                    fc = np.asarray(fit.forecast(steps=HORIZON), dtype="float64")
                    if np.isfinite(fit.aicc) and np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= hi_bound:
                        return acc_id, fc, True
                except Exception:
                    continue
        return acc_id, fallback, True
    return acc_id, best_fc, False


def fit_sarimax_fold(e, mask, exog_mode="none", start_cols=None):
    """Fit ARIMA / SARIMAX per account on `mask` before cut `e`."""
    out = np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float)
    ids = np.where(mask)[0]
    if len(ids) == 0:
        return out, 0

    aids = anchor_ids_at(e) if exog_mode == "cal_payday" else None
    n_guard_hits = 0

    # Primary StatsForecast path when installed
    if HAS_STATSFORECAST:
        try:
            df_parts = []
            x_fut_parts = []
            base_exog_names = list(CAL_COLS) if exog_mode in ("cal", "cal_payday") else []
            if exog_mode == "cal_payday":
                base_exog_names = base_exog_names + ["is_payday_win"]

            for acc_i in ids:
                s0 = int(start_cols[acc_i]) if start_cols is not None else max(0, e - FIT_DAYS)
                y_raw = pd.Series(B[acc_i, s0:e]).ffill().to_numpy()
                fin = np.isfinite(y_raw)
                if fin.sum() < 20:
                    continue
                cols_tr = np.arange(s0, e)[fin]
                d_tr = {"unique_id": int(acc_i), "ds": dates[cols_tr], "y": y_raw[fin]}
                d_fu = {"unique_id": int(acc_i), "ds": dates[e:e + HORIZON]}
                if exog_mode in ("cal", "cal_payday"):
                    for ci, cn in enumerate(CAL_COLS):
                        d_tr[cn] = X_cal[cols_tr, ci]
                        d_fu[cn] = X_cal[e:e + HORIZON, ci]
                if exog_mode == "cal_payday":
                    aid = int(aids[acc_i])
                    if aid >= 0:
                        d_tr["is_payday_win"] = (days_since_mat[aid, cols_tr] <= 1).astype(float)
                        d_fu["is_payday_win"] = (days_since_mat[aid, e:e + HORIZON] <= 1).astype(float)
                    else:
                        d_tr["is_payday_win"] = 0.0
                        d_fu["is_payday_win"] = 0.0
                df_parts.append(pd.DataFrame(d_tr))
                x_fut_parts.append(pd.DataFrame(d_fu))

            if df_parts:
                sf_df = pd.concat(df_parts, ignore_index=True)
                X_df = pd.concat(x_fut_parts, ignore_index=True) if base_exog_names else None
                sf = StatsForecast(models=[AutoARIMA(season_length=1, alias="sarimax")], freq="D",
                                   n_jobs=N_JOBS, fallback_model=Naive())
                fc = sf.forecast(h=HORIZON, df=sf_df, X_df=X_df) if X_df is not None else sf.forecast(h=HORIZON, df=sf_df)
                fc = fc.reset_index() if "unique_id" not in fc.columns else fc
                M = fc.pivot(index="unique_id", columns="ds", values="sarimax")
                for uid, row_fc in M.iterrows():
                    acc_i = int(uid)
                    arr = row_fc.to_numpy(dtype=float)
                    y_hist = B[acc_i, max(0, e - FIT_DAYS):e]
                    y_fin = y_hist[np.isfinite(y_hist)]
                    hi_b = max(5.0 * float(np.max(np.abs(y_fin))), float(np.max(np.abs(y_fin)) + 10.0 * np.std(y_fin)), 1000.0)
                    if np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= hi_b:
                        out[acc_i] = arr
                    else:
                        n_guard_hits += 1
                return out, n_guard_hits
        except Exception:
            pass

    # Parallel statsmodels SARIMAX fallback
    tasks = []
    for acc_i in ids:
        s0 = int(start_cols[acc_i]) if start_cols is not None else max(0, e - FIT_DAYS)
        y_raw = pd.Series(B[acc_i, s0:e]).ffill().to_numpy()
        fin = np.isfinite(y_raw)
        if not fin.any():
            continue
        cols_tr = np.arange(s0, e)[fin]
        if exog_mode == "none":
            X_tr = X_fut = None
        elif exog_mode == "cal":
            X_tr = X_cal[cols_tr]
            X_fut = X_cal[e:e + HORIZON]
        else:
            aid = int(aids[acc_i])
            pd_tr = (days_since_mat[aid, cols_tr] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((len(cols_tr), 1))
            pd_fu = (days_since_mat[aid, e:e + HORIZON] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((HORIZON, 1))
            X_tr = np.hstack([X_cal[cols_tr], pd_tr])
            X_fut = np.hstack([X_cal[e:e + HORIZON], pd_fu])
        tasks.append((int(acc_i), y_raw[fin], X_tr, X_fut))

    res = Parallel(n_jobs=N_JOBS)(delayed(_sarimax_one_sm)(a, yv, xt, xf) for a, yv, xt, xf in tasks)
    for acc_i, fc_arr, hit in res:
        out[acc_i] = fc_arr
        n_guard_hits += int(hit)
    return out, n_guard_hits


# %% [markdown]
# ## 4. Evaluation across the four tuning folds under Rule 12
#
# We evaluate `ARIMA (365d, no exog)`, `SARIMAX (365d + T9 calendar)`, `SARIMAX (365d + T9 + payday)`, and
# `SARIMAX (current regime + T9)`, plus `naive (last value)` on the `stable positive` segment, judging every change
# both on the whole book (plugging into identical non-stable reference forecasts) and strictly within the
# `stable positive` accounts.

# %%
seg_s1 = {o: segments(B[:, :cut[o]]) for o in TUNING}
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
naive = {o: np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1) for o in TUNING}
st_masks = {o: seg_s1[o] == "stable positive" for o in TUNING}
nz_masks = {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}

starts = {o: regime_start_for_cut(cut[o], st_masks[o]) for o in TUNING}

non_st_base = {}
for o in TUNING:
    e = cut[o]
    F = np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float)
    F[nz_masks[o]] = near_aligned_forecast(e, nz_masks[o])[nz_masks[o]]
    non_st_base[o] = F

SYSTEM_SPECS = [
    ("ARIMA (365d, no exog)", "none", False),
    ("SARIMAX (365d + T9 calendar)", "cal", False),
    ("SARIMAX (365d + T9 + payday)", "cal_payday", False),
    ("SARIMAX (current regime + T9)", "cal", True),
]

fc_st = {}
guard_counts = {}
for sys_name, ex_mode, use_reg in SYSTEM_SPECS:
    t_s = time.perf_counter()
    fc_st[sys_name] = {}
    tot_hits = 0
    for o in TUNING:
        sc = starts[o] if use_reg else None
        fc_o, gh = fit_sarimax_fold(cut[o], st_masks[o], exog_mode=ex_mode, start_cols=sc)
        fc_st[sys_name][o] = fc_o
        tot_hits += gh
    guard_counts[sys_name] = tot_hits
    print(f"{sys_name} done in {time.perf_counter() - t_s:.1f}s (stability guard fallbacks: {tot_hits})", flush=True)

fc_st["naive (last value)"] = {o: naive[o] for o in TUNING}


def to_sums(fc_dict):
    all_s, st_s = {}, {}
    for o in TUNING:
        F_full = non_st_base[o].copy()
        m = st_masks[o]
        F_full[m] = fc_dict[o][m]
        all_s[o] = account_sums(actual[o], F_full, naive[o])
        st_s[o] = account_sums(actual[o], fc_dict[o], naive[o])
    return all_s, st_s


sums_by_sys = {name: to_sums(fc_dict) for name, fc_dict in fc_st.items()}

by_fold_rows = []
for sys_name in fc_st:
    for o in TUNING:
        m = st_masks[o]
        F_full = np.where(m[:, None], fc_st[sys_name][o], non_st_base[o])
        ev_all = evaluate(actual[o], F_full, naive[o])
        ev_st = evaluate(actual[o][m], fc_st[sys_name][o][m], naive[o][m])
        by_fold_rows.append({
            "system": sys_name,
            "fold": str(o.date()),
            "stable_accounts": int(m.sum()),
            "stable_official_MAPE": ev_st["MAPE (official)"],
            "stable_median_MAPE": ev_st["median per-account MAPE"],
            "stable_MAE_EUR": ev_st["MAE (EUR)"],
            "stable_MASE": ev_st["MASE vs last balance"],
            "all_official_MAPE": ev_all["MAPE (official)"],
            "all_MAE_EUR": ev_all["MAE (EUR)"],
            "guard_fallbacks": guard_counts.get(sys_name, 0),
        })

by_fold_df = pd.DataFrame(by_fold_rows)
summary_df = by_fold_df.groupby("system", sort=False)[[
    "stable_official_MAPE", "stable_median_MAPE", "stable_MAE_EUR", "stable_MASE", "all_official_MAPE", "all_MAE_EUR", "guard_fallbacks"
]].mean()
print("\n=== T24 Mean Metrics Across 4 Tuning Folds ===")
print(summary_df.round(2).to_string())

ref_name = "ARIMA (365d, no exog)"
ref_all, ref_st = sums_by_sys[ref_name]
dec_rows = []
for sys_name, _, _ in SYSTEM_SPECS[1:]:
    cand_all, cand_st = sums_by_sys[sys_name]
    dec_rows.append(decide(f"{sys_name} vs ARIMA", cand_all, ref_all, scope="all accounts"))
    dec_rows.append(decide(f"{sys_name} vs ARIMA", cand_st, ref_st, masks=st_masks, scope="stable positive"))

# Also check ARIMA (365d) vs naive on stable positive as reference context
dec_rows.append(decide("ARIMA (365d, no exog) vs naive", ref_st, sums_by_sys["naive (last value)"][1],
                       masks=st_masks, scope="stable positive"))

dec_df = pd.DataFrame(dec_rows)
print("\n=== T24 Rule 12 Decisions ===")
print(dec_df.set_index(["scope", "candidate"]).T.round(3).to_string())

save_result(dec_df, "03_t24_sarimax_decisions",
            "T24 Rule 12 comparison of SARIMAX with T9 calendar / payday / regime vs ARIMA (365d)")
save_result(summary_df, "03_t24_sarimax_summary",
            "T24 4-fold mean accuracy on stable positive and all accounts")
save_result(by_fold_df, "03_t24_sarimax_by_fold",
            "T24 per-fold metrics for ARIMA, SARIMAX variants, and naive last value", index=False)

# %% [markdown]
# ## 5. Visual comparison and conclusions

# %%
st_cands = dec_df[(dec_df["scope"] == "stable positive") & (dec_df["candidate"].str.endswith("vs ARIMA"))].copy()
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

y_pos = np.arange(len(st_cands))
d_mape = st_cands["MAPE (official): difference"].to_numpy()
lo_m = d_mape - st_cands["official MAPE: ci95 low"].to_numpy()
hi_m = st_cands["official MAPE: ci95 high"].to_numpy() - d_mape
cols_m = ["#2ca02c" if acc else "#d62728" for acc in st_cands["accepted (rule 12)"]]

axes[0].axvline(0.0, color="black", ls="--", lw=1)
axes[0].errorbar(d_mape, y_pos, xerr=[lo_m, hi_m], fmt="none", ecolor="#555555", elinewidth=1.4, capsize=3)
axes[0].scatter(d_mape, y_pos, c=cols_m, s=55, zorder=3)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(st_cands["candidate"].str.replace(" vs ARIMA", "", regex=False))
axes[0].invert_yaxis()
axes[0].set(title="T24 Stable positive: MAPE diff vs ARIMA (95% CI)", xlabel="percentage points (< 0 improves)")
axes[0].grid(axis="x", alpha=0.25)

d_mae = st_cands["MAE (EUR): difference"].to_numpy()
axes[1].axvline(0.0, color="black", ls="--", lw=1)
axes[1].barh(y_pos, d_mae, color=["#2ca02c" if v < 0 else "#d62728" for v in d_mae], alpha=0.82)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(st_cands["candidate"].str.replace(" vs ARIMA", "", regex=False))
axes[1].invert_yaxis()
axes[1].set(title="T24 Stable positive: MAE diff vs ARIMA", xlabel="EUR (< 0 improves)")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
save_figure(fig, "03_s7_t24_sarimax")
plt.close(fig)

# %% [markdown]
# **Findings on `medium-dataset.csv` (`500` accounts; `136–138` `stable positive` per fold):**
#
# - **`SARIMAX (365d + T9 calendar)`** alone lowers official MAPE (`-0.533 p.p.` overall, `-1.970 p.p.` in `stable
#   positive`) but wins only `2/4` folds (`95% CI [-1.730, +0.262]` overall, `[-6.281, +0.914]` stable) and raises
#   median per-account MAPE in `stable positive` (`+0.249 p.p.`) and MAE (`+€8.70` overall / `+€31.72` stable): **not
#   accepted**.
# - **`SARIMAX (365d + T9 + payday)`** (adding each account's causal T10 payday window `is_payday_win`) **passes Rule
#   12 including the 95% bootstrap interval condition** in both scopes (`0` stability guard fallbacks across all `548`
#   account-folds):
#   - **All accounts:** `3/4` folds won, **`-1.060 p.p.` official MAPE** (`95% CI [-2.493, -0.039]`), `-1.082 p.p.`
#     without top account, `-0.338 p.p.` median per-account MAPE, `-0.206 p.p.` on `|actual| >= €100`, `+€5.30` MAE.
#   - **`stable positive`:** `3/4` folds won, **`-3.899 p.p.` official MAPE** (`95% CI [-9.276, -0.153]`), `-2.395 p.p.`
#     without top account, `-0.006 p.p.` median per-account MAPE, `-0.619 p.p.` on `|actual| >= €100`, `+€19.28` MAE.
#   - The largest gain lands in the January fold (`2021-12-31` cut: `62.92% -> 48.97%` inside `stable positive`) where
#     T9 extra-month + T10 payday timing align December bonuses and January inflows.
# - **`SARIMAX (current regime + T9)`** worsens both MAPE (`+1.913 p.p.` overall, `+7.002 p.p.` stable, `1/4` folds)
#   and MAE (`+€14.25` overall, `+€52.22` stable), confirming T4 that a full 365-day window is essential.
# - **`SARIMAX (365d + T9 + payday)` moves forward into section 8 (T19)** alongside `base` / T5 near-zero cleaning to
#   verify its effect inside the full `StatsForecast` / LightGBM pipeline before touching the reserved fold.

# %%
print(f"\nFinished in {time.perf_counter() - t_start:.1f}s. Registered outputs:")
print(pd.DataFrame(saved_files).to_string(index=False))
