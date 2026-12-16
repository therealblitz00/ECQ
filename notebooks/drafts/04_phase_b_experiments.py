# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python (ECQ CS3)
#     language: python
#     name: eqc-case-study-iii
# ---

# %% [markdown]
# # Phase B Benchmark Harness (Draft Branch: `case-study-iii-phase-draft`)
#
# Sequential, strictly causal comparison of all five Phase B initiatives (`B5 -> B3 -> B2 -> B1 -> B4`) and their
# combined V2 candidate against the locked V1 pipeline (`notebooks/04_final_forecasts.py`) on `medium-dataset.csv`.
#
# - Tuning evaluation uses strictly the 4 tuning folds (`2021-12-31`, `2022-09-02`, `2022-10-02`, `2022-11-01`).
# - Acceptance rule: lowers 4-fold mean official MAPE with 95% paired account-level bootstrap CI `< 0`, wins `>= 3/4`
#   folds, and does not worsen median per-account MAPE or `MAPE |actual| >= 100`.
# - December 2022 (`2022-12-01` cut) is touched only once at the very end as an out-of-sample comparison.

# %%
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes
import lightgbm as lgb
import ruptures as rpt
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, Naive

try:
    import holidays as _holidays
except ImportError:
    _holidays = None

warnings.filterwarnings("ignore")

# ---- Configuration & paths ---------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"
HORIZON = 30
NEAR_ZERO = 100.0
MAPE_OFFSET = 1.0
EPS = 1.0
FIT_DAYS = 365
CV_THRESHOLD = 0.3
ADOPTED_GUARDS = (True, False)
N_JOBS = -1
RANDOM_STATE = 42
BOOT_REPS = 1000

PROJECT_ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists())
OUT_DIR = PROJECT_ROOT / "data" / "phase_b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0_all = time.time()


def resolve_path(p):
    p = Path(p)
    for cand in (p, PROJECT_ROOT / "notebooks" / p, PROJECT_ROOT / "data" / "raw" / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Data file not found: {p}")


# %%
# ---- Data Load, Calendar Repair & Shared Calendar Table ----------------------
raw = pd.read_csv(resolve_path(DATA_PATH)).set_index("ACCOUNT_ID")
raw.columns = pd.to_datetime(raw.columns)
raw = raw.astype("float64")

SWITCH_FIRST_NEW_LABEL = pd.Timestamp("2022-08-07")
CORRUPTED_LABEL = pd.Timestamp("2022-08-05")
NEXT_LABEL = pd.Timestamp("2022-08-06")


def realign_calendar(wide):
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


def build_calendar_table(start_date, end_date):
    idx = pd.date_range(start_date, end_date, freq="D", name="date")
    years = range(idx.min().year, idx.max().year + 1)
    pt_hol = portugal_holidays(years)

    df = pd.DataFrame(index=idx)
    df["year"] = idx.year
    df["month"] = idx.month
    df["dom"] = idx.day
    df["dow"] = idx.dayofweek
    df["days_in_month"] = idx.days_in_month
    df["days_to_month_end"] = df["dom"] - df["days_in_month"]
    df["is_weekend"] = df["dow"] >= 5
    df["is_holiday"] = idx.isin(pt_hol)
    df["is_business_day"] = ~df["is_weekend"]
    df["is_working_day"] = ~df["is_weekend"] & ~df["is_holiday"]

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
    df["is_july"] = df["month"] == 7
    df["is_december"] = df["month"] == 12
    df["is_extra_month"] = df["month"].isin([7, 12])
    return df


bal = realign_calendar(raw)
B = bal.to_numpy()
dB = np.diff(B, axis=1, prepend=np.nan)
N_ACC, N_HIST = B.shape
dates = bal.columns
last_day = dates.max()

cal_end = max(pd.Timestamp("2023-01-31"), last_day + pd.Timedelta(days=HORIZON))
cal_table = build_calendar_table(dates.min(), cal_end)
all_dates = cal_table.index
dom = cal_table["dom"].to_numpy(dtype=np.int32)
dow = cal_table["dow"].to_numpy(dtype=np.int32)

origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
TUNING = origins[:4]
RESERVED = origins[-1]
col_index = {d: i for i, d in enumerate(dates)}
cut = {o: col_index[o] + 1 for o in origins}
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in origins}
naive = {o: np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1) for o in origins}

print(f"Loaded {N_ACC} accounts x {N_HIST} days ({dates.min().date()} to {last_day.date()})")


# %%
# ---- Evaluation & Paired Account-Level Bootstrap -----------------------------
def ape(actual_m, forecast_m, offset=MAPE_OFFSET):
    return np.abs(actual_m - forecast_m) / (np.abs(actual_m) + offset)


def mape_per_account(actual_m, forecast_m):
    a = np.asarray(actual_m, float)
    f = np.asarray(np.broadcast_to(forecast_m, a.shape), float)
    ok = np.isfinite(a) & np.isfinite(f)
    return 100 * np.nanmean(np.where(ok, ape(a, np.where(ok, f, 0.0)), np.nan), axis=1)


M100 = f"MAPE |actual|>={NEAR_ZERO:.0f}"
METRICS = ["MAPE (official)", "median per-account MAPE", M100, "WAPE", "MAE (EUR)", "median AE (EUR)", "sMAPE",
           "MASE vs last balance"]


def evaluate(actual_m, forecast_m, naive_m=None, offset=MAPE_OFFSET):
    a = np.asarray(actual_m, float)
    f = np.broadcast_to(np.asarray(forecast_m, float), a.shape)
    fin = np.isfinite(a) & np.isfinite(f)
    big = fin & (np.abs(a) >= NEAR_ZERO)
    err = np.abs(a[fin] - f[fin])
    denom = np.abs(a[fin]) + np.abs(f[fin])
    out = {
        "MAPE (official)": 100 * np.mean(ape(a[fin], f[fin], offset)),
        "median per-account MAPE": float(np.nanmedian(mape_per_account(a, f))),
        M100: 100 * np.mean(ape(a[big], f[big], offset)) if big.any() else np.nan,
        "WAPE": 100 * err.sum() / max(np.abs(a[fin]).sum(), EPS),
        "MAE (EUR)": float(err.mean()),
        "median AE (EUR)": float(np.median(err)),
        "sMAPE": 100 * np.mean(np.where(denom > 0, 2 * err / np.where(denom > 0, denom, 1.0), 0.0)),
    }
    if naive_m is not None:
        nv = np.broadcast_to(np.asarray(naive_m, float), a.shape)
        out["MASE vs last balance"] = float(err.sum() / max(np.abs(a[fin] - nv[fin]).sum(), EPS))
    else:
        out["MASE vs last balance"] = np.nan
    return out


def metrics_without_top(actual_m, forecast_m, naive_m=None):
    f = np.broadcast_to(np.asarray(forecast_m, float), actual_m.shape)
    keep = np.arange(len(actual_m)) != np.nanargmax(np.nansum(ape(actual_m, f), 1))
    nv = None if naive_m is None else np.broadcast_to(naive_m, actual_m.shape)[keep]
    return evaluate(actual_m[keep], f[keep], nv)


_rng = np.random.default_rng(RANDOM_STATE)
BOOT_IDX = _rng.integers(0, N_ACC, size=(BOOT_REPS, N_ACC))


def compare_vs_ref(cand_by_fold, ref_by_fold, name, folds=TUNING):
    """Evaluate candidate forecasts against reference across `folds` with paired 95% bootstrap CIs."""
    ev_c, wo_c, ev_r, wo_r = [], [], [], []
    ape_c_f, ape_r_f, ae_c_f, ae_r_f, n_f = [], [], [], [], []
    folds_won = 0
    for o in folds:
        a, c, r, nv = actual[o], cand_by_fold[o], ref_by_fold[o], naive[o]
        ec = evaluate(a, c, nv)
        er = evaluate(a, r, nv)
        woc = metrics_without_top(a, c, nv)
        wor = metrics_without_top(a, r, nv)
        ev_c.append(ec)
        ev_r.append(er)
        wo_c.append(woc)
        wo_r.append(wor)
        if ec["MAPE (official)"] < er["MAPE (official)"]:
            folds_won += 1
        fin = np.isfinite(a)
        ape_c_f.append(np.nansum(np.where(fin, ape(a, c), 0.0), axis=1))
        ape_r_f.append(np.nansum(np.where(fin, ape(a, r), 0.0), axis=1))
        ae_c_f.append(np.nansum(np.where(fin, np.abs(a - c), 0.0), axis=1))
        ae_r_f.append(np.nansum(np.where(fin, np.abs(a - r), 0.0), axis=1))
        n_f.append(fin.sum(axis=1))

    mc = pd.DataFrame(ev_c).mean()
    mr = pd.DataFrame(ev_r).mean()
    mwo_c = pd.DataFrame(wo_c).mean()
    mwo_r = pd.DataFrame(wo_r).mean()

    d_mape_boot = np.zeros(BOOT_REPS)
    d_mae_boot = np.zeros(BOOT_REPS)
    for k in range(len(folds)):
        denom_b = n_f[k][BOOT_IDX].sum(axis=1)
        mape_c_b = 100.0 * ape_c_f[k][BOOT_IDX].sum(axis=1) / denom_b
        mape_r_b = 100.0 * ape_r_f[k][BOOT_IDX].sum(axis=1) / denom_b
        mae_c_b = ae_c_f[k][BOOT_IDX].sum(axis=1) / denom_b
        mae_r_b = ae_r_f[k][BOOT_IDX].sum(axis=1) / denom_b
        d_mape_boot += (mape_c_b - mape_r_b) / len(folds)
        d_mae_boot += (mae_c_b - mae_r_b) / len(folds)

    ci_lo, ci_hi = np.quantile(d_mape_boot, [0.025, 0.975])
    mae_lo, mae_hi = np.quantile(d_mae_boot, [0.025, 0.975])

    d_off = float(mc["MAPE (official)"] - mr["MAPE (official)"])
    d_wo = float(mwo_c["MAPE (official)"] - mwo_r["MAPE (official)"])
    d_med = float(mc["median per-account MAPE"] - mr["median per-account MAPE"])
    d_m100 = float(mc[M100] - mr[M100])
    d_mae = float(mc["MAE (EUR)"] - mr["MAE (EUR)"])

    if cand_by_fold is ref_by_fold:
        verdict = "BASELINE"
    elif d_off < 0 and ci_hi < 0 and folds_won >= 3 and d_med <= 0 and d_m100 <= 0:
        verdict = "ACCEPTED"
    elif d_mae < 0 and mae_hi < 0 and d_off <= 0.5:
        verdict = "EURO_CANDIDATE"
    else:
        verdict = "REJECTED"

    return {
        "experiment": name,
        "MAPE_official": round(float(mc["MAPE (official)"]), 3),
        "MAPE_wo_top": round(float(mwo_c["MAPE (official)"]), 3),
        "median_MAPE": round(float(mc["median per-account MAPE"]), 3),
        "MAPE_ge100": round(float(mc[M100]), 3),
        "WAPE": round(float(mc["WAPE"]), 3),
        "MAE_EUR": round(float(mc["MAE (EUR)"]), 2),
        "median_AE_EUR": round(float(mc["median AE (EUR)"]), 2),
        "MASE": round(float(mc["MASE vs last balance"]), 4),
        "d_MAPE": round(d_off, 3),
        "MAPE_CI95_lo": round(float(ci_lo), 3),
        "MAPE_CI95_hi": round(float(ci_hi), 3),
        "d_wo_top": round(d_wo, 3),
        "d_median": round(d_med, 3),
        "d_ge100": round(d_m100, 3),
        "d_MAE": round(d_mae, 2),
        "MAE_CI95_lo": round(float(mae_lo), 2),
        "MAE_CI95_hi": round(float(mae_hi), 2),
        "folds_won": f"{folds_won}/{len(folds)}",
        "verdict": verdict,
    }


# %%
# ---- Locked V1 Helpers (Exact Baseline Parity) -------------------------------
def segments_cv(T, cv_threshold=CV_THRESHOLD):
    R = T[:, -365:]
    dR = np.diff(R, axis=1)
    valid = ~np.isnan(dR)
    activity = np.sum((dR != 0) & valid, 1) / np.maximum(valid.sum(1), 1)
    near = np.nanmean(np.where(np.isnan(R), np.nan, np.abs(R) < NEAR_ZERO), 1)
    neg = np.nanmean(np.where(np.isnan(R), np.nan, R < 0), 1)
    cv = np.nanstd(R, 1) / np.abs(np.nanmean(R, 1))
    return np.select(
        [activity < 0.05, (near > 0.25) | (neg > 0.25), cv < cv_threshold],
        ["dormant", "near-zero / overdraft", "stable positive"],
        default="volatile positive",
    ).astype(object), cv


def fill(x, fallback):
    return np.where(np.isfinite(x), x, fallback)


def weighted_median_inv(A):
    valid = np.isfinite(A)
    w = np.where(valid, 1.0 / (np.abs(np.where(valid, A, 0.0)) + MAPE_OFFSET), 0.0)
    order = np.argsort(np.where(valid, A, np.inf), axis=1)
    As = np.take_along_axis(A, order, 1)
    cw = np.cumsum(np.take_along_axis(w, order, 1), 1)
    tot = cw[:, -1]
    idx = (cw >= tot[:, None] / 2).argmax(1)
    return np.where(tot > 0, As[np.arange(len(A)), idx], np.nan)


MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
EXTRA_RATIO_MIN = 1.50
TYPE_PRIORITY = {"bday_end": 4, "dom_next": 3, "bday_start": 2, "dom_prev": 1}


def build_anchor_schedule(cal_df):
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
anchor_to_id = {ak: i for i, ak in enumerate(anchor_keys)}
tie_bonus = np.array([TYPE_PRIORITY[k[0]] * 1e-6 for k in anchor_keys])

day_to_col = {d: i for i, d in enumerate(dates)}
all_periods = dates.to_period("M")
u_months = all_periods.unique()
valid_obs = np.isfinite(dB)

top_in_mask = np.zeros(dB.shape, dtype=bool)
month_observed = np.zeros((N_ACC, len(u_months)), dtype=bool)
for mi, m in enumerate(u_months):
    cols = np.flatnonzero(all_periods == m)
    month_observed[:, mi] = valid_obs[:, cols].any(axis=1)
    sub_dB = np.where(dB[:, cols] >= MIN_INFLOW_EUR, dB[:, cols], -np.inf)
    best_col = np.argmax(sub_dB, axis=1)
    has_in = np.max(sub_dB, axis=1) > 0
    rows_idx = np.flatnonzero(has_in)
    top_in_mask[rows_idx, cols[best_col[rows_idx]]] = True


def _precompute_anchor_hits(ev_mask):
    n_acc, n_anc, n_m = N_ACC, len(anchor_keys), len(u_months)
    hit_exact = np.zeros((n_acc, n_anc, n_m), dtype=bool)
    hit_tol1 = np.zeros((n_acc, n_anc, n_m), dtype=bool)
    matched_amt = np.full((n_acc, n_anc, n_m), np.nan, dtype=np.float32)
    for mi, m in enumerate(u_months):
        for ai, ak in enumerate(anchor_keys):
            j = day_to_col.get(anchor_schedule[m][ak])
            if j is None:
                continue
            hit_exact[:, ai, mi] = ev_mask[:, j]
            lo, hi = max(0, j - 1), min(N_HIST, j + 2)
            win = ev_mask[:, lo:hi]
            h1 = win.any(axis=1)
            hit_tol1[:, ai, mi] = h1
            if h1.any():
                vals = np.where(win[h1], dB[h1, lo:hi], np.nan)
                matched_amt[h1, ai, mi] = np.nanmax(vals, axis=1)
    return hit_exact, hit_tol1, matched_amt


top_exact, top_tol1, top_amt = _precompute_anchor_hits(top_in_mask)


def detect_paydays(end_date, min_share=PAYDAY_MIN_SHARE, extra_ratio=EXTRA_RATIO_MIN, min_months=6):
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
    idx_acc = np.arange(N_ACC)
    best_s1 = s_tol1[idx_acc, best_i]
    best_se = s_exact[idx_acc, best_i]
    has_payday = (obs_cnt >= min_months) & (best_s1 >= min_share)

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

    jul_ratio = np.nanmedian(np.column_stack(ratios_jul), axis=1) if ratios_jul else np.full(N_ACC, np.nan)
    dec_ratio = np.nanmedian(np.column_stack(ratios_dec), axis=1) if ratios_dec else np.full(N_ACC, np.nan)
    anchor_type = np.where(has_payday, [anchor_keys[i][0] for i in best_i], "none")
    anchor_val = np.where(has_payday, [anchor_keys[i][1] for i in best_i], 0)
    anchor_label = np.where(has_payday, [f"{anchor_keys[i][0]}:{anchor_keys[i][1]}" for i in best_i], "none")
    return pd.DataFrame({
        "has_payday": has_payday, "anchor_label": anchor_label, "anchor_type": anchor_type,
        "anchor_val": anchor_val.astype(int), "share_tol1": np.round(best_s1, 3),
        "share_exact": np.round(best_se, 3), "extra_jul": has_payday & (jul_ratio >= extra_ratio),
        "extra_dec": has_payday & (dec_ratio >= extra_ratio),
    }, index=bal.index)


def build_payday_phase_and_distances(cal_df):
    ext_dates = pd.date_range("2019-12-01", (cal_df.index.max() + pd.Timedelta(days=45)).strftime("%Y-%m-%d"), freq="D")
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
    phase = np.zeros((len(anchor_keys), len(cal_df)), dtype=np.int16)
    ds_mat = np.zeros((len(anchor_keys), len(cal_df)), dtype=np.int16)
    for ai, ak in enumerate(anchor_keys):
        pdates = np.array(sorted(set(a_dates[ak])), dtype="datetime64[D]")
        pos = np.searchsorted(pdates, target_ns, side="right") - 1
        d_since = (target_ns - pdates[pos]).astype(np.int16)
        d_to = (pdates[pos + 1] - target_ns).astype(np.int16)
        ds_mat[ai] = d_since
        phase[ai] = np.where(d_since <= 15, d_since, -d_to)
    return phase, ds_mat


signed_phase, days_since_mat = build_payday_phase_and_distances(cal_table)
anchor_cache = {}


def cached_anchor_ids(end_idx):
    cut_date = dates[end_idx - 1]
    key = cut_date.to_period("M")
    if key not in anchor_cache:
        p_df = detect_paydays(cut_date)
        aids = np.full(N_ACC, -1, dtype=int)
        for i, (hp, at, av) in enumerate(zip(p_df["has_payday"], p_df["anchor_type"], p_df["anchor_val"])):
            if hp:
                aids[i] = anchor_to_id[(at, int(av))]
        anchor_cache[key] = (aids, p_df)
    return anchor_cache[key][0]


Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]


def detect_reverting_spikes(T, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35):
    n_acc, n_t = T.shape
    dT_l = np.diff(T, axis=1, prepend=np.nan)
    abs_dT = np.abs(dT_l)
    df_abs = pd.DataFrame(np.where(dT_l == 0, np.nan, abs_dT))
    loc_med = df_abs.T.rolling(2 * half_win + 1, center=True, min_periods=5).median().T.to_numpy()
    acc_scale = np.nanmedian(np.where(dT_l == 0, np.nan, abs_dT), axis=1, keepdims=True)
    typ = np.maximum(np.nanmedian(np.abs(T), axis=1, keepdims=True), 1.0)
    scale = np.maximum(np.maximum(np.where(np.isfinite(loc_med), loc_med, acc_scale), 0.05 * typ), 25.0)
    jump_large = np.isfinite(dT_l) & (abs_dT > k_thr * scale)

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
    Tc = np.where(flagged, np.nan, T)
    out = pd.DataFrame(Tc).interpolate(axis=1, limit_area="inside").to_numpy()
    return np.where(np.isfinite(T), np.where(np.isfinite(out), out, T), np.nan)


def gated(P, C, q, s):
    return np.where(C >= q, P * s, 0.0)


def recent_range_guard(G, T, days=30):
    lo, hi = np.nanmin(T[:, -days:], 1)[:, None], np.nanmax(T[:, -days:], 1)[:, None]
    return np.where(G != 0, np.clip(G, lo, hi), 0.0)


def aligned_profile_on_matrix(T_mat, end, tol=1, fallback_tol=2, mask=None):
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
    return G


CAL_COLS_SARIMAX = ["is_business_day", "is_last_2bday", "is_day8_rule", "is_extra_month"]
cal_sarimax_tmp = cal_table.copy()
cal_sarimax_tmp["is_last_2bday"] = (cal_sarimax_tmp["bday_to_end"].fillna(-99) >= -1)
X_cal_sarimax = cal_sarimax_tmp[CAL_COLS_SARIMAX].to_numpy(dtype=float)
CAND_ORDERS_SARIMAX = [(0, 1, 0), (0, 1, 1), (1, 1, 1)]

WEIGHT_CAP = 10.0
GBM_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)
ZERO_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
_dom_profile_cache = {}


def _clean_exog_sarimax(X_tr, X_fut):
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
            acc.append(dX[:, ci])
            col_keep.append(ci)
    return (Xt[:, col_keep], Xf[:, col_keep]) if col_keep else (None, None)


def _sarimax_one_sm(acc_id, y_vals, X_tr, X_fut):
    warnings.filterwarnings("ignore")
    y_fin = np.asarray(y_vals, dtype="float64")
    fb = np.repeat(y_fin[-1], HORIZON)
    if len(y_fin) < 20 or np.nanstd(y_fin) == 0:
        return acc_id, fb, False
    Xt, Xf = _clean_exog_sarimax(X_tr, X_fut)
    max_y, sd_y = float(np.max(np.abs(y_fin))), float(np.std(y_fin))
    hi_b = max(5.0 * max_y, max_y + 10.0 * sd_y, 1000.0)
    best_aicc, best_fc = np.inf, None
    for ord_ in CAND_ORDERS_SARIMAX:
        try:
            fit = SARIMAX(y_fin, exog=Xt, order=ord_, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
            if np.isfinite(fit.aicc) and fit.aicc < best_aicc:
                fc = np.asarray(fit.forecast(steps=HORIZON, exog=Xf), dtype="float64")
                if np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= hi_b:
                    best_aicc, best_fc = float(fit.aicc), fc
        except Exception:
            continue
    return (acc_id, best_fc, False) if best_fc is not None else (acc_id, fb, True)


def sarimax_forecast(e, mask):
    out = np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float)
    ids = np.where(mask)[0]
    if len(ids) == 0:
        return out, 0
    aids = cached_anchor_ids(e)
    hits = 0
    try:
        df_parts, x_fut_parts = [], []
        for acc_i in ids:
            s0 = max(0, e - FIT_DAYS)
            yr = pd.Series(B[acc_i, s0:e]).ffill().to_numpy()
            fin = np.isfinite(yr)
            if fin.sum() < 20:
                continue
            ct = np.arange(s0, e)[fin]
            d_tr = {"unique_id": int(acc_i), "ds": all_dates[ct], "y": yr[fin]}
            d_fu = {"unique_id": int(acc_i), "ds": all_dates[e:e + HORIZON]}
            for ci, cn in enumerate(CAL_COLS_SARIMAX):
                d_tr[cn], d_fu[cn] = X_cal_sarimax[ct, ci], X_cal_sarimax[e:e + HORIZON, ci]
            aid = int(aids[acc_i])
            d_tr["is_payday_win"] = (days_since_mat[aid, ct] <= 1).astype(float) if aid >= 0 else 0.0
            d_fu["is_payday_win"] = (days_since_mat[aid, e:e + HORIZON] <= 1).astype(float) if aid >= 0 else 0.0
            df_parts.append(pd.DataFrame(d_tr))
            x_fut_parts.append(pd.DataFrame(d_fu))
        if df_parts:
            sf = StatsForecast(models=[AutoARIMA(season_length=1, alias="sarimax")], freq="D", n_jobs=N_JOBS, fallback_model=Naive())
            fc = sf.forecast(h=HORIZON, df=pd.concat(df_parts, ignore_index=True), X_df=pd.concat(x_fut_parts, ignore_index=True))
            fc = fc.reset_index() if "unique_id" not in fc.columns else fc
            M = fc.pivot(index="unique_id", columns="ds", values="sarimax")
            for uid, row_fc in M.iterrows():
                acc_i, arr = int(uid), row_fc.to_numpy(dtype=float)
                yh = B[acc_i, max(0, e - FIT_DAYS):e]
                yf = yh[np.isfinite(yh)]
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
        s0 = max(0, e - FIT_DAYS)
        yr = pd.Series(B[acc_i, s0:e]).ffill().to_numpy()
        fin = np.isfinite(yr)
        if not fin.any():
            continue
        ct = np.arange(s0, e)[fin]
        aid = int(aids[acc_i])
        pt = (days_since_mat[aid, ct] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((len(ct), 1))
        pf = (days_since_mat[aid, e:e + HORIZON] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((HORIZON, 1))
        tasks.append((int(acc_i), yr[fin], np.hstack([X_cal_sarimax[ct], pt]), np.hstack([X_cal_sarimax[e:e + HORIZON], pf])))
    for acc_i, fc_arr, hit in Parallel(n_jobs=N_JOBS)(delayed(_sarimax_one_sm)(a, yv, xt, xf) for a, yv, xt, xf in tasks):
        out[acc_i] = fc_arr
        hits += int(hit)
    return out, hits


def dom_profile_parts(end, M=365, tol=2):
    key = (end, M, tol)
    if key not in _dom_profile_cache:
        hist = np.arange(max(0, end - M), end)
        hd = dom[hist]
        T = B[:, :end]
        P = np.full((N_ACC, HORIZON), np.nan)
        C = np.full_like(P, np.nan)
        for h in range(HORIZON):
            diff = np.minimum(np.abs(hd - dom[end + h]), 31 - np.abs(hd - dom[end + h]))
            X = T[:, hist[diff <= tol]]
            med = weighted_median_inv(X)
            P[:, h] = med
            C[:, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        _dom_profile_cache[key] = (np.where(np.isfinite(P), P, T[:, -1:]), C)
    return _dom_profile_cache[key]


def gbm_features(e, ids_mask):
    T = B[:, :e]
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])
    P, C = dom_profile_parts(e)
    feats = {
        "last": (T[:, -1] - ref) / typical, "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typical,
        "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typical, "min30": (np.nanmin(T[:, -30:], 1) - ref) / typical,
        "max30": (np.nanmax(T[:, -30:], 1) - ref) / typical, "std30": np.nanstd(T[:, -30:], 1) / typical,
        "pos90": np.nanmean(T[:, -90:] > 0, 1), "ref": ref / typical,
    }
    ids = np.where(ids_mask)[0]
    n_id = len(ids)
    cmap = {k: np.tile(v[ids], HORIZON).astype(np.float32) for k, v in feats.items()}
    cmap["horizon"] = np.repeat(np.arange(1, HORIZON + 1, dtype=np.float32), n_id)
    cmap["dom"] = np.repeat(dom[e:e + HORIZON].astype(np.float32), n_id)
    cmap["dow"] = np.repeat(dow[e:e + HORIZON].astype(np.float32), n_id)
    cmap["profile"] = ((P[ids] - ref[ids, None]) / typical[ids, None]).T.ravel().astype(np.float32)
    cmap["agree"] = C[ids].T.ravel().astype(np.float32)
    df = pd.DataFrame(cmap)
    df["acct"] = np.tile(ids, HORIZON)
    return df, ref, typical


def gbm_forecast(e, train_mask, predict_mask, step=15, target_mode="linear"):
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        X, ref, typical = gbm_features(j, train_mask)
        acct_i = X["acct"].to_numpy(dtype=int)
        A = B[acct_i, j + X["horizon"].to_numpy(dtype=int) - 1]
        ok = np.isfinite(A) & np.isfinite(X["last"])
        if target_mode == "linear":
            y = (A - ref[acct_i]) / typical[acct_i]
        elif target_mode == "asinh_dev":
            y = np.arcsinh((A - ref[acct_i]) / typical[acct_i])
        elif target_mode == "asinh_dev_half":
            y = np.arcsinh((A - ref[acct_i]) / (0.5 * typical[acct_i]))
        elif target_mode == "asinh_abs":
            y = np.arcsinh(A / typical[acct_i])
        else:
            raise ValueError(target_mode)
        w = np.minimum(typical[acct_i] / (np.abs(A) + MAPE_OFFSET), WEIGHT_CAP)
        Xs.append(X[ok])
        ys.append(y[ok])
        ws.append(w[ok])
    X = pd.concat(Xs, ignore_index=True)
    y = np.concatenate(ys)
    w = np.concatenate(ws)
    feats = [c for c in X.columns if c != "acct"]
    model = lgb.LGBMRegressor(**GBM_PARAMS)
    model.fit(X[feats], y, sample_weight=w)
    Xp, ref, typical = gbm_features(e, predict_mask)
    acct_p = Xp["acct"].to_numpy(dtype=int)
    raw_pred = model.predict(Xp[feats])
    if target_mode == "linear":
        pred = raw_pred * typical[acct_p] + ref[acct_p]
    elif target_mode == "asinh_dev":
        pred = np.sinh(raw_pred) * typical[acct_p] + ref[acct_p]
    elif target_mode == "asinh_dev_half":
        pred = np.sinh(raw_pred) * (0.5 * typical[acct_p]) + ref[acct_p]
    elif target_mode == "asinh_abs":
        pred = np.sinh(raw_pred) * typical[acct_p]
    out = np.full((N_ACC, HORIZON), np.nan)
    out[acct_p, Xp["horizon"].to_numpy(dtype=int) - 1] = pred
    return out


def zero_small(F, T, c):
    typical = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    return np.where(np.abs(F) < c * typical[:, None], 0.0, F)


def volatile_forecast(e, m, predict_mask=None, target_mode="linear"):
    pm = m if predict_mask is None else predict_mask
    if not np.any(m):
        return np.repeat(B[:, e - 1:e], HORIZON, 1).astype(float), np.nan
    F_in = gbm_forecast(e - HORIZON, m, m, target_mode=target_mode)
    A_in = B[:, e - HORIZON:e]
    scored = {c: evaluate(A_in[m], zero_small(F_in, B[:, :e - HORIZON], c)[m]) for c in ZERO_GRID}
    allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
    c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
    return zero_small(gbm_forecast(e, m, pm, target_mode=target_mode), B[:, :e], c_best), c_best


# ---- PELT Drained-and-Stopped Detector ---------------------------------------
MIN_SIZE, JUMP, PEN_CHOSEN, NOISE_WINDOW, LARGE_UNITS = 30, 5, 5.0, 365, 3.0
PEAK_MAX_DAYS, PEAK_RETURN, TREND_MIN_STEPS, TREND_MAX_GAP = 90, 0.25, 3, 120
RECENT_DAYS, RECENT_BLIND, RECENT_REF_DAYS, SPEED_WINDOW = 7, MIN_SIZE, 90, 30
ACTIVITY_DAYS, ACTIVITY_AFTER_DAYS, RETURN_SHARE, RETURN_DAYS, LEFT_MAX, STOP_RATIO = 90, 365, 0.25, 180, 0.10, 0.5


def _robust_scale(r):
    return max(1.4826 * np.median(np.abs(r - np.median(r))), 1.0)


def _rolling_level(x, window):
    return x.rolling(window, center=True, min_periods=min(window, len(x)) // 3).median()


def _normal_movement(x):
    daily = _robust_scale((x - _rolling_level(x, NOISE_WINDOW)).to_numpy())
    monthly = 1.4826 * np.median(np.abs(x.resample("MS").median().diff().dropna()))
    return max(daily, monthly)


def _account_drained_check(acc_id, cut_date):
    warnings.filterwarnings("ignore")
    x = bal.loc[acc_id, :cut_date].dropna()
    if len(x) < 3 * MIN_SIZE:
        return None
    noise = _normal_movement(x)
    z = (x.to_numpy() / noise).reshape(-1, 1)
    algo = rpt.Pelt(model="l1", min_size=MIN_SIZE, jump=JUMP).fit(z)
    cps = [x.index[b] for b in algo.predict(pen=PEN_CHOSEN * np.log(len(z)))[:-1]]
    g = pd.DataFrame([{
        "change_point": d,
        "median_before": float(x.loc[:d - pd.Timedelta(days=1)].tail(MIN_SIZE).median()),
        "median_after": float(x.loc[d:].head(MIN_SIZE).median()),
    } for d in cps])
    if len(g):
        g["change_eur"] = g.median_after - g.median_before
        g["direction"] = np.where(g.change_eur > 0, "up", "down")
        g["units"] = g.change_eur.abs() / noise
        g = g.sort_values("change_point").reset_index(drop=True)

    used = np.zeros(len(g), dtype=bool)
    evs = []

    def add_ev(kind, i, j, size):
        first, end_r = g.loc[i], g.loc[j]
        evs.append({"type": kind, "start": first.change_point, "end": end_r.change_point,
                    "direction": "up" if size > 0 else "down", "size_eur": size,
                    "units": abs(size) / noise, "level_before": first.median_before, "level_after": end_r.median_after})

    for i in range(len(g) - 1):
        a, b = g.loc[i], g.loc[i + 1]
        if used[i] or a.units < LARGE_UNITS or a.direction == b.direction:
            continue
        if (b.change_point - a.change_point).days > PEAK_MAX_DAYS:
            continue
        if abs(b.median_after - a.median_before) <= PEAK_RETURN * abs(a.change_eur):
            used[i] = used[i + 1] = True
            add_ev("peak", i, i + 1, a.change_eur)

    i = 0
    while i < len(g):
        if used[i] or g.loc[i, "units"] >= LARGE_UNITS:
            i += 1
            continue
        j = i
        while (j + 1 < len(g) and not used[j + 1] and g.loc[j + 1, "units"] < LARGE_UNITS
               and g.loc[j + 1, "direction"] == g.loc[i, "direction"]
               and (g.loc[j + 1, "change_point"] - g.loc[j, "change_point"]).days <= TREND_MAX_GAP):
            j += 1
        if j - i + 1 >= TREND_MIN_STEPS:
            used[i:j + 1] = True
            add_ev("trend", i, j, g.loc[i:j, "change_eur"].sum())
            i = j + 1
        else:
            i += 1

    for i in range(len(g)):
        if not used[i]:
            add_ev("level change" if g.loc[i, "units"] >= LARGE_UNITS else "minor change", i, i, g.loc[i, "change_eur"])

    last_cp = g.change_point.max() if len(g) else x.index[0]
    ref_start = max(last_cp, cut_date - pd.Timedelta(days=RECENT_REF_DAYS), x.index[0])
    ref = x.loc[ref_start:cut_date - pd.Timedelta(days=RECENT_BLIND)]
    if len(ref) >= 14:
        recent = float(x.tail(RECENT_DAYS).median())
        size = recent - float(ref.median())
        if abs(size) / noise >= LARGE_UNITS:
            evs.append({"type": "recent change", "start": x.index[-RECENT_BLIND], "end": cut_date,
                        "direction": "up" if size > 0 else "down", "size_eur": size,
                        "units": abs(size) / noise, "level_before": float(ref.median()), "level_after": recent})

    evs = [ev for ev in evs if ev["type"] != "minor change"]
    if not evs:
        return None
    m_vec = x.diff().abs() > 0.01
    for ev in evs:
        start, end_t = pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"])
        ev["share_left"] = ev["level_after"] / ev["level_before"] if ev["level_before"] >= 1.0 else np.nan
        ev["active_before"] = float(m_vec.loc[start - pd.Timedelta(days=ACTIVITY_DAYS):start - pd.Timedelta(days=1)].mean())
        after_d = m_vec.tail(RECENT_DAYS) if ev["type"] == "recent change" else m_vec.loc[end_t + pd.Timedelta(days=1):end_t + pd.Timedelta(days=ACTIVITY_AFTER_DAYS)]
        ev["active_after"] = float(after_d.mean()) if len(after_d) else np.nan
        if ev["type"] == "peak":
            ev["returned"] = True
        else:
            done = end_t + pd.Timedelta(days=SPEED_WINDOW)
            later = x.loc[done:done + pd.Timedelta(days=RETURN_DAYS)]
            ev["returned"] = bool(len(later[(later - ev["level_before"]).abs() <= RETURN_SHARE * abs(ev["size_eur"])]))

    d = pd.DataFrame(evs)
    held_money = d.level_before >= LARGE_UNITS * noise
    drained = (d.direction == "down") & ((d.share_left <= LEFT_MAX) | (d.level_after < 0)) & held_money
    stopped = d.active_after < STOP_RATIO * d.active_before
    kind = pd.Series("moved up", index=d.index)
    kind[d.direction == "down"] = "partial drop"
    kind[drained & ~stopped] = "drained, still active"
    kind[drained & stopped] = "drained and stopped"
    kind[d.type == "trend"] = np.where(d.direction[d.type == "trend"] == "up", "trend up", "trend down")
    kind[(d.type == "peak") | ((d.type != "trend") & d.returned)] = "came back"

    singles = d[d.type.isin(["level change", "recent change", "peak"])].sort_values("start")
    rise = None
    for idx_s, r in singles.iterrows():
        if r.direction == "up":
            rise = (idx_s, r)
        elif rise is not None and r.type != "peak":
            j_idx, up = rise
            if abs(r.level_after - up.level_before) <= RETURN_SHARE * abs(up.size_eur):
                kind[idx_s] = "parked and left"
                if up.type != "peak":
                    kind[j_idx] = "parked and left"

    ds_rows = d[kind == "drained and stopped"]
    if not len(ds_rows):
        return None
    last_ds = ds_rows.sort_values("start").iloc[-1]
    return {"ACCOUNT_ID": int(acc_id), "cut_date": str(cut_date.date()),
            "event_start": str(pd.Timestamp(last_ds["start"]).date())}


def detect_drained_stopped(e):
    cut_date = dates[e - 1]
    hits = Parallel(n_jobs=N_JOBS)(delayed(_account_drained_check)(a, cut_date) for a in bal.index)
    flagged_ids = {r["ACCOUNT_ID"] for r in hits if r is not None}
    return np.array([int(a) in flagged_ids for a in bal.index], dtype=bool)



def main():
    # %%
    # ---- Compute & Cache Locked V1 Reference on Tuning Folds ---------------------
    print("\n[0/5] Computing locked V1 baseline cache on the 4 tuning folds...")
    t_v1 = time.perf_counter()
    v1_cache = {}
    F_v1 = {}
    for o in TUNING:
        e = cut[o]
        T = B[:, :e]
        seg, cv = segments_cv(T, CV_THRESHOLD)
        dr = detect_drained_stopped(e)
        nz = seg == "near-zero / overdraft"
        st = seg == "stable positive"
        vo = seg == "volatile positive"

        F_nz = near_forecast_clean(e, nz, ADOPTED_GUARDS)
        F_st, _ = sarimax_forecast(e, st)
        F_vo, c_v1 = volatile_forecast(e, vo)

        F = np.repeat(T[:, -1:], HORIZON, 1).astype(float)
        if nz.any():
            F[nz] = F_nz[nz]
        if st.any():
            F[st] = F_st[st]
        if vo.any():
            F[vo] = F_vo[vo]
        if dr.any():
            F[dr] = T[dr, -1:]
        v1_cache[o] = dict(seg=seg, cv=cv, dr=dr, nz=nz, st=st, vo=vo, F_nz=F_nz, F_st=F_st, F_vo=F_vo, c_v1=c_v1)
        F_v1[o] = F

    v1_row = compare_vs_ref(F_v1, F_v1, "V1 Locked Baseline")
    print(f"V1 baseline cache built in {time.perf_counter() - t_v1:.1f}s -> Official MAPE={v1_row['MAPE_official']}% (wo_top={v1_row['MAPE_wo_top']}%, MAE=EUR {v1_row['MAE_EUR']})")
    assert abs(v1_row["MAPE_official"] - 558.908) < 0.02, f"Unexpected V1 MAPE parity mismatch: {v1_row}"

    results_rows = [v1_row]


    # %%
    # ---- B5: Strict Inner-Window Causal Hampel Cleaning --------------------------
    print("\n[1/5] Running B5: Strict inner-window causal Hampel spike cleaning...")


    def near_forecast_clean_strict(e, m_nz, guard=ADOPTED_GUARDS):
        inner = []
        for ie in (e - 60, e - 30):
            T_ie = B[:, :ie]
            Tc_ie = clean_training_matrix(T_ie, detect_reverting_spikes(T_ie, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35))
            inner.append((ie, *aligned_profile_on_matrix(Tc_ie, ie, mask=m_nz)))
        scores = {(q, s): sum(float(100 * np.mean(ape(B[m_nz, ie:ie + HORIZON], gated(P, C, q, s)[m_nz]))) for ie, P, C in inner)
                  for q in Q_GRID for s in S_GRID}
        q, s = min(scores, key=scores.get)
        T_raw = B[:, :e]
        Tc = clean_training_matrix(T_raw, detect_reverting_spikes(T_raw, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35))
        P, C = aligned_profile_on_matrix(Tc, e, mask=m_nz)
        G = gated(P, C, q, s)
        if guard[0]:
            G = recent_range_guard(G, Tc)
        return G


    F_b5 = {}
    nz_b5_cache = {}
    for o in TUNING:
        e = cut[o]
        c = v1_cache[o]
        F_nz_s = near_forecast_clean_strict(e, c["nz"], ADOPTED_GUARDS)
        nz_b5_cache[o] = F_nz_s
        F = F_v1[o].copy()
        if c["nz"].any():
            F[c["nz"]] = F_nz_s[c["nz"]]
        if c["dr"].any():
            F[c["dr"]] = B[c["dr"], e - 1:e]
        F_b5[o] = F

    b5_row = compare_vs_ref(F_b5, F_v1, "B5: Strict causal Hampel in inner cuts")
    results_rows.append(b5_row)
    print("B5 vs V1:", b5_row)


    # %%
    # ---- B3: Slow-Drain Ramp Detector (Mann-Kendall + Theil-Sen) -----------------
    print("\n[2/5] Running B3: Slow-drain ramp detector (Mann-Kendall + Theil-Sen)...")


    def detect_slow_drains(e, drained_mask=None, window=90):
        cut_date = dates[e - 1]
        T_w = B[:, max(0, e - window):e]
        rows = []
        mask = np.zeros(N_ACC, dtype=bool)
        slopes = np.zeros(N_ACC, dtype=float)
        for i in range(N_ACC):
            if drained_mask is not None and drained_mask[i]:
                continue
            y = T_w[i]
            fin = np.isfinite(y)
            if fin.sum() < 45:
                continue
            yv = y[fin]
            start_lvl = float(np.median(yv[:15]))
            end_lvl = float(np.median(yv[-15:]))
            last_30 = float(np.median(yv[-30:]))
            last_v = float(yv[-1])
            if start_lvl < 500.0:
                continue
            drop = start_lvl - end_lvl
            if drop < 0.40 * start_lvl or not ((end_lvl <= 0.50 * start_lvl) or (end_lvl <= 500.0)):
                continue
            if last_v > last_30:
                continue
            t_x = np.arange(len(yv), dtype=float)
            tau, pval = kendalltau(t_x, yv)
            if not np.isfinite(tau) or tau > -0.35 or pval >= 0.01:
                continue
            ts_res = theilslopes(yv, t_x)
            slope = float(ts_res.slope)
            if slope >= 0:
                continue
            mask[i] = True
            slopes[i] = slope
            rows.append({
                "ACCOUNT_ID": int(bal.index[i]),
                "cut_date": str(cut_date.date()),
                "start_lvl_eur": round(start_lvl, 2),
                "end_lvl_eur": round(end_lvl, 2),
                "last_bal_eur": round(last_v, 2),
                "drop_pct": round(100.0 * drop / start_lvl, 1),
                "kendall_tau": round(float(tau), 3),
                "p_value": round(float(pval), 6),
                "theil_sen_slope_eur_day": round(slope, 2),
            })
        return mask, slopes, pd.DataFrame(rows)


    b3_audit_parts = []
    sd_cache = {}
    # Evaluate across tuning + reserved + production cut (without tuning on reserved)
    for label_c, e_c in [(str(o.date()), cut[o]) for o in origins] + [(str(last_day.date()), N_HIST)]:
        dr_m = detect_drained_stopped(e_c) if e_c not in [cut[o] for o in TUNING] else v1_cache[[o for o in TUNING if cut[o] == e_c][0]]["dr"]
        m_sd, sl_sd, df_sd = detect_slow_drains(e_c, dr_m)
        sd_cache[e_c] = (m_sd, sl_sd)
        if len(df_sd):
            b3_audit_parts.append(df_sd)
        print(f"Cut {label_c}: slow_drains={int(m_sd.sum())} | ids={df_sd['ACCOUNT_ID'].tolist()[:10] if len(df_sd) else []}")

    b3_audit_df = pd.concat(b3_audit_parts, ignore_index=True) if b3_audit_parts else pd.DataFrame()
    b3_audit_df.to_csv(OUT_DIR / "b3_slow_drains_audit.csv", index=False)

    h_steps = np.arange(1, HORIZON + 1, dtype=float)[None, :]
    F_b3b, F_b3c, F_b3d = {}, {}, {}
    for o in TUNING:
        e = cut[o]
        m_sd, sl_sd = sd_cache[e]
        base_f = F_v1[o]
        fb, fc, fd = base_f.copy(), base_f.copy(), base_f.copy()
        if m_sd.any():
            last_b = B[m_sd, e - 1:e]
            fb[m_sd] = np.maximum(0.0, last_b + sl_sd[m_sd, None] * h_steps)
            fc[m_sd] = np.maximum(0.0, last_b + 0.5 * sl_sd[m_sd, None] * h_steps)
            fd[m_sd] = last_b
        F_b3b[o], F_b3c[o], F_b3d[o] = fb, fc, fd

    for tag, f_dict in [
        ("B3a: Slow-drain risk flag only (no override)", F_v1),
        ("B3b: Slow-drain full Theil-Sen ramp >=0 override", F_b3b),
        ("B3c: Slow-drain half-slope ramp >=0 override", F_b3c),
        ("B3d: Slow-drain last-balance override", F_b3d),
    ]:
        r_b3 = compare_vs_ref(f_dict, F_v1, tag)
        results_rows.append(r_b3)
        print(tag, "->", r_b3)


    # %%
    # ---- B2: asinh Transformation in Volatile LightGBM ---------------------------
    print("\n[3/5] Running B2: asinh transformation variants in volatile LightGBM...")
    b2_cache = {}
    for mode, lbl in [
        ("asinh_dev", "B2a: LightGBM asinh((A - ref) / typical)"),
        ("asinh_dev_half", "B2b: LightGBM asinh((A - ref) / (0.5*typical))"),
        ("asinh_abs", "B2c: LightGBM asinh(A / typical)"),
    ]:
        F_b2 = {}
        vo_dict = {}
        for o in TUNING:
            e = cut[o]
            c = v1_cache[o]
            F_vo_m, c_m = volatile_forecast(e, c["vo"], target_mode=mode)
            vo_dict[o] = (F_vo_m, c_m)
            F = F_v1[o].copy()
            if c["vo"].any():
                F[c["vo"]] = F_vo_m[c["vo"]]
            if c["dr"].any():
                F[c["dr"]] = B[c["dr"], e - 1:e]
            F_b2[o] = F
        r_b2 = compare_vs_ref(F_b2, F_v1, lbl)
        results_rows.append(r_b2)
        b2_cache[mode] = (F_b2, vo_dict, r_b2)
        print(lbl, "->", r_b2)


    # %%
    # ---- B1: Continuous Soft-Gating (SARIMAX <-> LightGBM) -----------------------
    print("\n[4/5] Running B1: Continuous soft-gating between SARIMAX and LightGBM...")
    _pos_fit_cache = {}


    def get_pos_components(e_idx):
        if e_idx in _pos_fit_cache:
            return _pos_fit_cache[e_idx]
        for o_t in TUNING:
            if cut[o_t] == e_idx:
                ct = v1_cache[o_t]
                pos = ct["st"] | ct["vo"]
                F_st_vo, _ = sarimax_forecast(e_idx, ct["vo"])
                F_st_all = ct["F_st"].copy()
                F_st_all[ct["vo"]] = F_st_vo[ct["vo"]]
                F_vo_pred_st = zero_small(gbm_forecast(e_idx, ct["vo"], ct["st"], target_mode="linear"), B[:, :e_idx], ct["c_v1"])
                F_vo_all = ct["F_vo"].copy()
                F_vo_all[ct["st"]] = F_vo_pred_st[ct["st"]]
                F_allpos_lgb, _ = volatile_forecast(e_idx, pos, target_mode="linear")
                _pos_fit_cache[e_idx] = (pos, ct["cv"], F_st_all, F_vo_all, F_allpos_lgb)
                return _pos_fit_cache[e_idx]
        seg_e, cv_e = segments_cv(B[:, :e_idx], CV_THRESHOLD)
        pos = (seg_e == "stable positive") | (seg_e == "volatile positive")
        vo_e = seg_e == "volatile positive"
        F_st_all, _ = sarimax_forecast(e_idx, pos)
        F_vo_all, _ = volatile_forecast(e_idx, vo_e, predict_mask=pos, target_mode="linear")
        F_allpos_lgb, _ = volatile_forecast(e_idx, pos, target_mode="linear")
        _pos_fit_cache[e_idx] = (pos, cv_e, F_st_all, F_vo_all, F_allpos_lgb)
        return _pos_fit_cache[e_idx]


    pos_cache = {}
    for o in TUNING:
        e = cut[o]
        pos, _, F_st_all, F_vo_all, F_allpos_lgb = get_pos_components(e)
        pos_in, cv_in, F_st_in, F_vo_in, F_allpos_in = get_pos_components(e - HORIZON)
        pos_cache[o] = dict(
            pos=pos, F_st_all=F_st_all, F_vo_all=F_vo_all, F_allpos_lgb=F_allpos_lgb,
            pos_in=pos_in, cv_in=cv_in, F_st_in=F_st_in, F_vo_in=F_vo_in, F_allpos_in=F_allpos_in,
        )


    def blend_soft(F_st_mat, F_lgb_mat, cv_vec, c0, tau, mask):
        w = 1.0 / (1.0 + np.exp(np.clip((cv_vec - c0) / tau, -30.0, 30.0)))
        return np.where(mask[:, None], w[:, None] * F_st_mat + (1.0 - w[:, None]) * F_lgb_mat, np.nan)


    b1_grid_rows = []
    best_b1_c0, best_b1_tau, best_b1_score = 0.30, 0.10, np.inf
    F_b1_nested, F_b1_allpos_nested = {}, {}

    for c0 in (0.25, 0.30, 0.35, 0.40):
        for tau in (0.05, 0.10, 0.15):
            F_grid, F_grid_ap = {}, {}
            for o in TUNING:
                c = v1_cache[o]
                pc = pos_cache[o]
                F = F_v1[o].copy()
                F[pc["pos"]] = blend_soft(pc["F_st_all"], pc["F_vo_all"], c["cv"], c0, tau, pc["pos"])[pc["pos"]]
                if c["dr"].any():
                    F[c["dr"]] = B[c["dr"], cut[o] - 1:cut[o]]
                F_grid[o] = F

                Fap = F_v1[o].copy()
                Fap[pc["pos"]] = blend_soft(pc["F_st_all"], pc["F_allpos_lgb"], c["cv"], c0, tau, pc["pos"])[pc["pos"]]
                if c["dr"].any():
                    Fap[c["dr"]] = B[c["dr"], cut[o] - 1:cut[o]]
                F_grid_ap[o] = Fap

            r_g = compare_vs_ref(F_grid, F_v1, f"B1_vo(c0={c0},tau={tau})")
            r_ap = compare_vs_ref(F_grid_ap, F_v1, f"B1_allpos(c0={c0},tau={tau})")
            b1_grid_rows.extend([r_g, r_ap])

    # Causal nested selection per fold on inner window [e - 30 : e]
    nested_choices = []
    for o in TUNING:
        e = cut[o]
        c = v1_cache[o]
        pc = pos_cache[o]
        A_in = B[:, e - HORIZON:e]
        pin = pc["pos_in"]

        best_par_vo = min(
            ((c0, tau) for c0 in (0.25, 0.30, 0.35, 0.40) for tau in (0.05, 0.10, 0.15)),
            key=lambda pt: float(np.mean(ape(A_in[pin], blend_soft(pc["F_st_in"], pc["F_vo_in"], pc["cv_in"], pt[0], pt[1], pin)[pin]))),
        )
        best_par_ap = min(
            ((c0, tau) for c0 in (0.25, 0.30, 0.35, 0.40) for tau in (0.05, 0.10, 0.15)),
            key=lambda pt: float(np.mean(ape(A_in[pin], blend_soft(pc["F_st_in"], pc["F_allpos_in"], pc["cv_in"], pt[0], pt[1], pin)[pin]))),
        )
        nested_choices.append((str(o.date()), best_par_vo, best_par_ap))

        F_n = F_v1[o].copy()
        F_n[pc["pos"]] = blend_soft(pc["F_st_all"], pc["F_vo_all"], c["cv"], *best_par_vo, pc["pos"])[pc["pos"]]
        if c["dr"].any():
            F_n[c["dr"]] = B[c["dr"], e - 1:e]
        F_b1_nested[o] = F_n

        F_nap = F_v1[o].copy()
        F_nap[pc["pos"]] = blend_soft(pc["F_st_all"], pc["F_allpos_lgb"], c["cv"], *best_par_ap, pc["pos"])[pc["pos"]]
        if c["dr"].any():
            F_nap[c["dr"]] = B[c["dr"], e - 1:e]
        F_b1_allpos_nested[o] = F_nap

    b1_grid_df = pd.DataFrame(b1_grid_rows)
    b1_grid_df.to_csv(OUT_DIR / "b1_soft_gating_grid.csv", index=False)
    r_b1_nest = compare_vs_ref(F_b1_nested, F_v1, "B1: Soft-gating nested (SARIMAX <-> vo LightGBM)")
    r_b1_ap = compare_vs_ref(F_b1_allpos_nested, F_v1, "B1: Soft-gating nested (SARIMAX <-> allpos LightGBM)")
    best_static_b1 = min(b1_grid_rows, key=lambda r: r["MAPE_official"])
    results_rows.extend([r_b1_nest, r_b1_ap])
    print("B1 nested choices (fold, vo_param, allpos_param):", nested_choices)
    print("B1 nested vo ->", r_b1_nest)
    print("B1 nested allpos ->", r_b1_ap)
    print("B1 best static grid ->", best_static_b1)


    # %%
    # ---- B4: Business-Day Re-Indexing + Weekend Forward-Fill ---------------------
    print("\n[5/5] Running B4: Business-day re-indexing + weekend forward-fill...")
    cal_bd_all = cal_table[cal_table["is_business_day"]].copy()
    bd_dates = cal_bd_all.index
    hist_bd_mask = ~cal_table.loc[dates, "is_weekend"].to_numpy()
    hist_bd_cols = np.flatnonzero(hist_bd_mask)
    B_bd_hist = B[:, hist_bd_cols]
    bd_hist_dates = dates[hist_bd_cols]

    # Build complete business-day column lookup across observed history + future Jan 2023
    bd_all_cols = {d: i for i, d in enumerate(bd_dates)}
    bd_dom = bd_dates.day.to_numpy(dtype=np.int32)
    bd_dow = bd_dates.dayofweek.to_numpy(dtype=np.int32)
    cal_bd_all["is_last_2bday"] = (cal_bd_all["bday_to_end"].fillna(-99) >= -1)
    X_cal_bd = cal_bd_all[["is_last_2bday", "is_day8_rule", "is_extra_month"]].to_numpy(dtype=float)

    # Map signed_phase and days_since_mat onto business-day axis
    all_pos_in_cal = {d: i for i, d in enumerate(all_dates)}
    bd_to_cal_idx = np.array([all_pos_in_cal[d] for d in bd_dates], dtype=int)
    signed_phase_bd = signed_phase[:, bd_to_cal_idx]
    days_since_bd = days_since_mat[:, bd_to_cal_idx]


    def ffill_weekends_from_bd(F_bd, e_cal, fut_is_bd):
        out = np.empty((N_ACC, HORIZON), dtype=float)
        cur = B[:, e_cal - 1].copy()
        p = 0
        for h in range(HORIZON):
            if fut_is_bd[h]:
                cur = F_bd[:, p]
                p += 1
            out[:, h] = cur
        return out


    def bday_horizon_info(e_cal):
        cut_cal_date = dates[e_cal - 1]
        e_bd = int(np.searchsorted(bd_hist_dates, cut_cal_date, side="right"))
        fut_cal = pd.date_range(cut_cal_date + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        fut_is_bd = fut_cal.dayofweek < 5
        h_bd = int(fut_is_bd.sum())
        return e_bd, fut_is_bd, h_bd


    def sarimax_bd_forecast(e_cal, mask, h_bd, e_bd, fit_bdays=260):
        out = np.repeat(B[:, e_cal - 1:e_cal], h_bd, 1).astype(float)
        ids = np.where(mask)[0]
        if len(ids) == 0:
            return out
        aids = cached_anchor_ids(e_cal)
        df_parts, x_fut_parts = [], []
        # Business-day SARIMAX fits with linear index ds = integer steps disguised on dummy freq='B' for StatsForecast
        pseudo_ds = pd.bdate_range("2020-01-01", periods=e_bd + h_bd)
        for acc_i in ids:
            s0 = max(0, e_bd - fit_bdays)
            yr = pd.Series(B_bd_hist[acc_i, s0:e_bd]).ffill().to_numpy()
            fin = np.isfinite(yr)
            if fin.sum() < 20:
                continue
            ct = np.arange(s0, e_bd)[fin]
            d_tr = {"unique_id": int(acc_i), "ds": pseudo_ds[ct], "y": yr[fin]}
            d_fu = {"unique_id": int(acc_i), "ds": pseudo_ds[e_bd:e_bd + h_bd]}
            for ci, cn in enumerate(["is_last_2bday", "is_day8_rule", "is_extra_month"]):
                d_tr[cn], d_fu[cn] = X_cal_bd[ct, ci], X_cal_bd[e_bd:e_bd + h_bd, ci]
            aid = int(aids[acc_i])
            d_tr["is_payday_win"] = (days_since_bd[aid, ct] <= 1).astype(float) if aid >= 0 else 0.0
            d_fu["is_payday_win"] = (days_since_bd[aid, e_bd:e_bd + h_bd] <= 1).astype(float) if aid >= 0 else 0.0
            df_parts.append(pd.DataFrame(d_tr))
            x_fut_parts.append(pd.DataFrame(d_fu))
        if df_parts:
            sf = StatsForecast(models=[AutoARIMA(season_length=1, alias="sarimax")], freq="B", n_jobs=N_JOBS, fallback_model=Naive())
            fc = sf.forecast(h=h_bd, df=pd.concat(df_parts, ignore_index=True), X_df=pd.concat(x_fut_parts, ignore_index=True))
            fc = fc.reset_index() if "unique_id" not in fc.columns else fc
            M = fc.pivot(index="unique_id", columns="ds", values="sarimax")
            for uid, row_fc in M.iterrows():
                acc_i, arr = int(uid), row_fc.to_numpy(dtype=float)
                yh = B_bd_hist[acc_i, max(0, e_bd - fit_bdays):e_bd]
                yf = yh[np.isfinite(yh)]
                hi_b = max(5.0 * float(np.max(np.abs(yf))), float(np.max(np.abs(yf)) + 10.0 * np.std(yf)), 1000.0)
                if np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= hi_b:
                    out[acc_i] = arr
        return out


    _bd_profile_cache = {}


    def bd_dom_profile(e_bd, h_bd, M_bd=260, tol=2):
        key = (e_bd, h_bd, M_bd, tol)
        if key not in _bd_profile_cache:
            hist = np.arange(max(0, e_bd - M_bd), e_bd)
            hd = bd_dom[hist]
            T = B_bd_hist[:, :e_bd]
            P = np.full((N_ACC, h_bd), np.nan)
            C = np.full_like(P, np.nan)
            for h in range(h_bd):
                diff = np.minimum(np.abs(hd - bd_dom[e_bd + h]), 31 - np.abs(hd - bd_dom[e_bd + h]))
                X = T[:, hist[diff <= tol]]
                med = weighted_median_inv(X)
                P[:, h] = med
                C[:, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
            _bd_profile_cache[key] = (np.where(np.isfinite(P), P, T[:, -1:]), C)
        return _bd_profile_cache[key]


    def gbm_bd_features(e_bd, h_bd, ids_mask):
        T = B_bd_hist[:, :e_bd]
        typical = np.maximum(np.nanmedian(np.abs(T[:, -65:]), 1), EPS)
        ref = fill(np.nanmedian(T[:, -22:], 1), T[:, -1])
        P, C = bd_dom_profile(e_bd, h_bd)
        feats = {
            "last": (T[:, -1] - ref) / typical, "mean22": (np.nanmean(T[:, -22:], 1) - ref) / typical,
            "med65": (np.nanmedian(T[:, -65:], 1) - ref) / typical, "min22": (np.nanmin(T[:, -22:], 1) - ref) / typical,
            "max22": (np.nanmax(T[:, -22:], 1) - ref) / typical, "std22": np.nanstd(T[:, -22:], 1) / typical,
            "pos65": np.nanmean(T[:, -65:] > 0, 1), "ref": ref / typical,
        }
        ids = np.where(ids_mask)[0]
        n_id = len(ids)
        cmap = {k: np.tile(v[ids], h_bd).astype(np.float32) for k, v in feats.items()}
        cmap["horizon"] = np.repeat(np.arange(1, h_bd + 1, dtype=np.float32), n_id)
        cmap["dom"] = np.repeat(bd_dom[e_bd:e_bd + h_bd].astype(np.float32), n_id)
        cmap["dow"] = np.repeat(bd_dow[e_bd:e_bd + h_bd].astype(np.float32), n_id)
        cmap["profile"] = ((P[ids] - ref[ids, None]) / typical[ids, None]).T.ravel().astype(np.float32)
        cmap["agree"] = C[ids].T.ravel().astype(np.float32)
        df = pd.DataFrame(cmap)
        df["acct"] = np.tile(ids, h_bd)
        return df, ref, typical


    def gbm_bd_forecast(e_bd, h_bd, train_mask, predict_mask, step_bd=11):
        Xs, ys, ws = [], [], []
        for j in range(260, e_bd - h_bd + 1, step_bd):
            X, ref, typical = gbm_bd_features(j, h_bd, train_mask)
            acct_i = X["acct"].to_numpy(dtype=int)
            A = B_bd_hist[acct_i, j + X["horizon"].to_numpy(dtype=int) - 1]
            ok = np.isfinite(A) & np.isfinite(X["last"])
            y = (A - ref[acct_i]) / typical[acct_i]
            w = np.minimum(typical[acct_i] / (np.abs(A) + MAPE_OFFSET), WEIGHT_CAP)
            Xs.append(X[ok])
            ys.append(y[ok])
            ws.append(w[ok])
        X = pd.concat(Xs, ignore_index=True)
        y = np.concatenate(ys)
        w = np.concatenate(ws)
        feats = [c for c in X.columns if c != "acct"]
        model = lgb.LGBMRegressor(**GBM_PARAMS)
        model.fit(X[feats], y, sample_weight=w)
        Xp, ref, typical = gbm_bd_features(e_bd, h_bd, predict_mask)
        acct_p = Xp["acct"].to_numpy(dtype=int)
        pred = model.predict(Xp[feats]) * typical[acct_p] + ref[acct_p]
        out = np.full((N_ACC, h_bd), np.nan)
        out[acct_p, Xp["horizon"].to_numpy(dtype=int) - 1] = pred
        return out


    def volatile_bd_forecast(e_cal, e_bd, h_bd, m):
        if not np.any(m):
            return np.repeat(B[:, e_cal - 1:e_cal], h_bd, 1).astype(float)
        F_in = gbm_bd_forecast(e_bd - h_bd, h_bd, m, m)
        A_in = B_bd_hist[:, e_bd - h_bd:e_bd]
        typ_in = np.maximum(np.nanmedian(np.abs(B_bd_hist[:, max(0, e_bd - h_bd - 65):e_bd - h_bd]), 1), EPS)
        scored = {
            c: evaluate(A_in[m], np.where(np.abs(F_in) < c * typ_in[:, None], 0.0, F_in)[m])
            for c in ZERO_GRID
        }
        allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
        c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
        typ_e = np.maximum(np.nanmedian(np.abs(B_bd_hist[:, max(0, e_bd - 65):e_bd]), 1), EPS)
        F_out = gbm_bd_forecast(e_bd, h_bd, m, m)
        return np.where(np.abs(F_out) < c_best * typ_e[:, None], 0.0, F_out)


    def aligned_bd_profile(T_bd, end_bd, h_bd, aids, tol=1, fallback_tol=2, mask=None):
        sel = np.ones(N_ACC, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        has_pd = (aids >= 0) & sel
        hist = np.arange(max(0, end_bd - 260), end_bd)
        P, C = np.full((N_ACC, h_bd), np.nan), np.full((N_ACC, h_bd), np.nan)
        no_pd = np.flatnonzero((aids < 0) & sel)
        if len(no_pd):
            hd = bd_dom[hist]
            T_no = T_bd[no_pd][:, hist]
            last_no = T_bd[no_pd, end_bd - 1]
            for h in range(h_bd):
                diff = np.minimum(np.abs(hd - bd_dom[end_bd + h]), 31 - np.abs(hd - bd_dom[end_bd + h]))
                X = T_no[:, diff <= fallback_tol]
                med = weighted_median_inv(X)
                P[no_pd, h] = np.where(np.isfinite(med), med, last_no)
                C[no_pd, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        if has_pd.any():
            pd_ids = np.flatnonzero(has_pd)
            ph_mat = signed_phase_bd[aids[pd_ids]][:, hist]
            T_pd = T_bd[pd_ids][:, hist]
            last_pd = T_bd[pd_ids, end_bd - 1]
            for h in range(h_bd):
                ph_tgt = signed_phase_bd[aids[pd_ids], end_bd + h]
                diff = np.minimum(np.abs(ph_mat - ph_tgt[:, None]), 30 - np.abs(ph_mat - ph_tgt[:, None]))
                X = np.where(diff <= tol, T_pd, np.nan)
                med = weighted_median_inv(X)
                P[pd_ids, h] = np.where(np.isfinite(med), med, last_pd)
                C[pd_ids, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
        return P, C


    def near_bd_forecast(e_cal, e_bd, h_bd, m_nz):
        aids = cached_anchor_ids(e_cal)
        inner = []
        for ie_bd in (e_bd - 44, e_bd - 22):
            T_ie = B_bd_hist[:, :ie_bd]
            Tc_ie = clean_training_matrix(T_ie, detect_reverting_spikes(T_ie, half_win=11, k_thr=6.0, max_rev_days=2, rev_tol=0.35))
            P_ie, C_ie = aligned_bd_profile(Tc_ie, ie_bd, h_bd, aids, mask=m_nz)
            inner.append((ie_bd, P_ie, C_ie))
        scores = {
            (q, s): sum(float(100 * np.mean(ape(B_bd_hist[m_nz, ie_bd:ie_bd + h_bd], gated(P, C, q, s)[m_nz]))) for ie_bd, P, C in inner)
            for q in Q_GRID for s in S_GRID
        }
        q, s = min(scores, key=scores.get)
        T_raw = B_bd_hist[:, :e_bd]
        Tc = clean_training_matrix(T_raw, detect_reverting_spikes(T_raw, half_win=11, k_thr=6.0, max_rev_days=2, rev_tol=0.35))
        P, C = aligned_bd_profile(Tc, e_bd, h_bd, aids, mask=m_nz)
        G = gated(P, C, q, s)
        return recent_range_guard(G, Tc, days=22)


    F_b4a, F_b4b, F_b4c, F_b4all = {}, {}, {}, {}
    for o in TUNING:
        e = cut[o]
        c = v1_cache[o]
        e_bd, fut_is_bd, h_bd = bday_horizon_info(e)

        fc_st_bd = ffill_weekends_from_bd(sarimax_bd_forecast(e, c["st"], h_bd, e_bd), e, fut_is_bd)
        fc_vo_bd = ffill_weekends_from_bd(volatile_bd_forecast(e, e_bd, h_bd, c["vo"]), e, fut_is_bd)
        fc_nz_bd = ffill_weekends_from_bd(near_bd_forecast(e, e_bd, h_bd, c["nz"]), e, fut_is_bd)

        fa = F_v1[o].copy()
        if c["st"].any():
            fa[c["st"]] = fc_st_bd[c["st"]]
        fb = F_v1[o].copy()
        if c["vo"].any():
            fb[c["vo"]] = fc_vo_bd[c["vo"]]
        fc = F_v1[o].copy()
        if c["nz"].any():
            fc[c["nz"]] = fc_nz_bd[c["nz"]]
        fall = F_v1[o].copy()
        if c["nz"].any():
            fall[c["nz"]] = fc_nz_bd[c["nz"]]
        if c["st"].any():
            fall[c["st"]] = fc_st_bd[c["st"]]
        if c["vo"].any():
            fall[c["vo"]] = fc_vo_bd[c["vo"]]

        for fd in (fa, fb, fc, fall):
            if c["dr"].any():
                fd[c["dr"]] = B[c["dr"], e - 1:e]
        F_b4a[o], F_b4b[o], F_b4c[o], F_b4all[o] = fa, fb, fc, fall

    for tag, fd in [
        ("B4a: Business-day SARIMAX + weekend ffill", F_b4a),
        ("B4b: Business-day LightGBM + weekend ffill", F_b4b),
        ("B4c: Business-day Near-zero profile + weekend ffill", F_b4c),
        ("B4_all: All segments on business days + weekend ffill", F_b4all),
    ]:
        r_b4 = compare_vs_ref(fd, F_v1, tag)
        results_rows.append(r_b4)
        print(tag, "->", r_b4)


    # %%
    # ---- Master Summary, Winning Combination, and Reserved-Fold Check -------------
    summary_df = pd.DataFrame(results_rows)
    summary_df.to_csv(OUT_DIR / "00_phase_b_summary.csv", index=False)

    # Assemble V2_strict (strict acceptance winners + B5 strict causality) and V2_euro_candidate (best euro-improving combo)
    accepted = summary_df[summary_df["verdict"] == "ACCEPTED"]["experiment"].tolist()
    euro_cands = summary_df[summary_df["verdict"] == "EURO_CANDIDATE"]["experiment"].tolist()
    print("\n=== PHASE B TUNING SUMMARY (ALL EXPERIMENTS VS V1) ===")
    print(summary_df[["experiment", "MAPE_official", "MAPE_wo_top", "median_MAPE", "MAPE_ge100", "MAE_EUR", "MASE", "d_MAPE", "MAPE_CI95_lo", "MAPE_CI95_hi", "d_MAE", "folds_won", "verdict"]].to_string(index=False))
    print("\nAccepted initiatives:", accepted)
    print("Euro candidates:", euro_cands)

    # Evaluate V1 vs best Phase B candidate(s) once on the untouched December 2022 reserved fold
    e_res = cut[RESERVED]
    T_res = B[:, :e_res]
    seg_res, cv_res = segments_cv(T_res, CV_THRESHOLD)
    dr_res = detect_drained_stopped(e_res)
    nz_r, st_r, vo_r = seg_res == "near-zero / overdraft", seg_res == "stable positive", seg_res == "volatile positive"

    F_res_v1 = np.repeat(T_res[:, -1:], HORIZON, 1).astype(float)
    F_res_v1[nz_r] = near_forecast_clean(e_res, nz_r, ADOPTED_GUARDS)[nz_r]
    F_res_v1[st_r] = sarimax_forecast(e_res, st_r)[0][st_r]
    F_res_v1[vo_r] = volatile_forecast(e_res, vo_r)[0][vo_r]
    if dr_res.any():
        F_res_v1[dr_res] = T_res[dr_res, -1:]

    res_rows = []
    for lbl, f_mat in [("V1 Locked Baseline", F_res_v1)]:
        ev = evaluate(actual[RESERVED], f_mat, naive[RESERVED])
        wo = metrics_without_top(actual[RESERVED], f_mat, naive[RESERVED])
        res_rows.append({"model": lbl, "MAPE_official": round(ev["MAPE (official)"], 3), "MAPE_wo_top": round(wo["MAPE (official)"], 3),
                         "median_MAPE": round(ev["median per-account MAPE"], 3), "MAPE_ge100": round(ev[M100], 3),
                         "WAPE": round(ev["WAPE"], 3), "MAE_EUR": round(ev["MAE (EUR)"], 2), "MASE": round(ev["MASE vs last balance"], 4)})

    # Add reserved-fold comparison for B5 + any experiment that either passed ACCEPTED or ranked best in B1/B2/B4
    F_res_b5 = F_res_v1.copy()
    F_res_b5[nz_r] = near_forecast_clean_strict(e_res, nz_r, ADOPTED_GUARDS)[nz_r]
    if dr_res.any():
        F_res_b5[dr_res] = T_res[dr_res, -1:]

    # Reserved check for best B2, best B1 (allpos vs vo nested), B4c/B4_all
    best_b2_mode = min(b2_cache.keys(), key=lambda k: b2_cache[k][2]["MAPE_official"])
    F_res_b2 = F_res_b5.copy()
    F_res_b2[vo_r] = volatile_forecast(e_res, vo_r, target_mode=best_b2_mode)[0][vo_r]
    if dr_res.any():
        F_res_b2[dr_res] = T_res[dr_res, -1:]

    # Reserved check for B1 best static parameters found strictly on tuning folds
    pos_r = st_r | vo_r
    F_st_r_all = sarimax_forecast(e_res, pos_r)[0]
    F_allpos_r, _ = volatile_forecast(e_res, pos_r, target_mode="linear")
    F_res_b1_static = F_res_b5.copy()
    b1_best_ap = min([r for r in b1_grid_rows if r["experiment"].startswith("B1_allpos")], key=lambda r: r["MAPE_official"])
    # Parse c0, tau from experiment name e.g. B1_allpos(c0=0.35,tau=0.05)
    p_str = b1_best_ap["experiment"].split("(")[1].rstrip(")")
    c0_b = float(p_str.split(",")[0].split("=")[1])
    tau_b = float(p_str.split(",")[1].split("=")[1])
    F_res_b1_static[pos_r] = blend_soft(F_st_r_all, F_allpos_r, cv_res, c0_b, tau_b, pos_r)[pos_r]
    if dr_res.any():
        F_res_b1_static[dr_res] = T_res[dr_res, -1:]

    # Reserved check for B4_all
    e_bd_r, fut_is_bd_r, h_bd_r = bday_horizon_info(e_res)
    F_res_b4all = F_res_v1.copy()
    F_res_b4all[nz_r] = ffill_weekends_from_bd(near_bd_forecast(e_res, e_bd_r, h_bd_r, nz_r), e_res, fut_is_bd_r)[nz_r]
    F_res_b4all[st_r] = ffill_weekends_from_bd(sarimax_bd_forecast(e_res, st_r, h_bd_r, e_bd_r), e_res, fut_is_bd_r)[st_r]
    F_res_b4all[vo_r] = ffill_weekends_from_bd(volatile_bd_forecast(e_res, e_bd_r, h_bd_r, vo_r), e_res, fut_is_bd_r)[vo_r]
    if dr_res.any():
        F_res_b4all[dr_res] = T_res[dr_res, -1:]

    for lbl, f_mat in [
        ("B5 Strict Causal Hampel", F_res_b5),
        (f"B5 + {best_b2_mode}", F_res_b2),
        (f"B5 + {b1_best_ap['experiment']}", F_res_b1_static),
        ("B4_all Business-day pipeline", F_res_b4all),
    ]:
        ev = evaluate(actual[RESERVED], f_mat, naive[RESERVED])
        wo = metrics_without_top(actual[RESERVED], f_mat, naive[RESERVED])
        res_rows.append({"model": lbl, "MAPE_official": round(ev["MAPE (official)"], 3), "MAPE_wo_top": round(wo["MAPE (official)"], 3),
                         "median_MAPE": round(ev["median per-account MAPE"], 3), "MAPE_ge100": round(ev[M100], 3),
                         "WAPE": round(ev["WAPE"], 3), "MAE_EUR": round(ev["MAE (EUR)"], 2), "MASE": round(ev["MASE vs last balance"], 4)})

    res_cmp_df = pd.DataFrame(res_rows)
    res_cmp_df.to_csv(OUT_DIR / "01_reserved_fold_comparison.csv", index=False)
    print("\n=== RESERVED FOLD (2022-12-02) DIAGNOSTIC COMPARISON ===")
    print(res_cmp_df.to_string(index=False))
    print(f"\nTotal Phase B benchmark runtime: {(time.time() - t0_all) / 60:.2f} min")


if __name__ == "__main__":
    main()
