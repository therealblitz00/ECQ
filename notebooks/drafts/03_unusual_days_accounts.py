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
# # Sprint 3 draft · Unusual days and unusual accounts (T5 & T6)
#
# Draft for section 5 of notebook 03. It runs from the CSV of balances alone, like every notebook of the project,
# and tests two Phase 1 tasks: cleaning isolated reverting spikes from the training history (T5) and scoring how
# unusual each account is with Isolation Forest, LOF, and the matrix profile (T6). It is not a deliverable: its code
# and text move into notebook 03.

# %% [markdown]
# ## 0. Setup

# %%
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import lightgbm as lgb

try:
    import holidays as _holidays
except ImportError:
    _holidays = None

try:
    import stumpy as _stumpy
except ImportError:
    _stumpy = None

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (12, 4)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while we develop; medium-dataset.csv for the results
HORIZON = 30                # forecast horizon (days)
NEAR_ZERO = 100.0           # |balance| below this (EUR) counts as near zero
MAPE_OFFSET = 1.0           # EUR added to |actual| in the official MAPE denominator
EPS = 1.0                   # floor (EUR) for scaling weights
RANDOM_STATE = 42
N_BOOT = 1000               # paired account bootstrap replicates
MP_SAMPLE = 100             # sample cap for matrix profile (keeps runtime bounded on 10 000 accounts)
MP_WINDOW = 30              # 30-day window for matrix profile discords

# Parameters shared with T9-T11 (calendar & payday-aligned profile)
MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]
WEIGHT_CAP = 10.0
GBM_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)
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


def sample_accounts(index, k):
    """Fixed random sample of at most k accounts (reproducible)."""
    if len(index) <= k:
        return index
    rng_s = np.random.default_rng(RANDOM_STATE)
    return pd.Index(np.sort(rng_s.choice(index.to_numpy(), size=k, replace=False)))

# %% [markdown]
# ## 1. The data, validation folds, and scoring helpers
#
# We realign the calendar exactly as in Sprint 1, keep the four tuning windows (`2022-01-01`, `2022-09-03`,
# `2022-10-03`, `2022-11-02`) and leave the last 30-day window of 2022 (`2022-12-02`) reserved. For T5 we test cleaning
# inside the near-zero and volatile components of the current best pipeline (Sprint 1 rule without the 20% flag,
# recent-range guard only, and the payday-aligned calendar profile from section 6).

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
print(f"{N_ACC} accounts, {N_DAYS} days, {dates.min().date()} to {dates.max().date()}")


def ape(actual, forecast):
    return np.abs(actual - forecast) / (np.abs(actual) + MAPE_OFFSET)


def account_sums(A, F):
    fin = np.isfinite(A) & np.isfinite(F)
    e = np.where(fin, ape(np.where(fin, A, 0.0), np.where(fin, F, 0.0)), 0.0)
    big = fin & (np.abs(np.where(fin, A, 0.0)) >= NEAR_ZERO)
    return {"ape": e.sum(1), "n": fin.sum(1), "ape100": np.where(big, e, 0.0).sum(1), "n100": big.sum(1),
            "eur": np.abs(np.where(fin, A - F, 0.0)).sum(1)}


BOOT_METRICS = ["MAPE (official)", "MAPE (official), without top account", "median per-account MAPE",
                f"MAPE |actual|>={NEAR_ZERO:.0f}", "MAE (EUR)"]


def fold_stats(s, idx):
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
    folds = list(cand)
    masks = masks or {f: np.ones(N_ACC, bool) for f in folds}
    ids = {f: np.where(masks[f])[0] for f in folds}
    obs = np.nanmean([fold_stats(cand[f], ids[f]) - fold_stats(ref[f], ids[f]) for f in folds], 0)
    per_fold = [fold_stats(cand[f], ids[f])[0] - fold_stats(ref[f], ids[f])[0] for f in folds]
    rng_b = np.random.default_rng(seed)
    diffs = np.empty((n_boot, len(BOOT_METRICS)))
    for b in range(n_boot):
        draw = rng_b.integers(0, N_ACC, N_ACC)
        diffs[b] = np.nanmean([fold_stats(cand[f], draw[masks[f][draw]]) - fold_stats(ref[f], draw[masks[f][draw]])
                               for f in folds], 0)
    out = pd.DataFrame({"difference": obs, "ci95 low": np.nanpercentile(diffs, 2.5, 0),
                        "ci95 high": np.nanpercentile(diffs, 97.5, 0)}, index=BOOT_METRICS)
    return out, int(np.sum(np.array(per_fold) < 0)), len(folds)


def rule12(comp, wins, n_folds, use_interval=False):
    d = comp["difference"]
    ok = (d["MAPE (official)"] < 0 and d["median per-account MAPE"] <= 0
          and d[f"MAPE |actual|>={NEAR_ZERO:.0f}"] <= 0 and wins >= n_folds - 1)
    if use_interval:
        ok = ok and comp.loc["MAPE (official)", "ci95 high"] < 0
    return bool(ok)


def decide(name, cand_sums, ref_sums, masks=None):
    comp, wins, nf = compare(cand_sums, ref_sums, masks)
    return {"candidate": name, "folds won": f"{wins} of {nf}",
            **{f"{m}: difference": comp.loc[m, "difference"] for m in BOOT_METRICS},
            "official MAPE: ci95 low": comp.loc["MAPE (official)", "ci95 low"],
            "official MAPE: ci95 high": comp.loc["MAPE (official)", "ci95 high"],
            "accepted (rule 12)": rule12(comp, wins, nf),
            "accepted (rule 12 with the interval)": rule12(comp, wins, nf, use_interval=True)}

# %% [markdown]
# ## 2. Cleaning isolated reverting spikes (T5)
#
# In Sprint 1 (section 9), robust STL flagged roughly 15% of all days because irregular month lengths (28 to 31 days)
# and level shifts spill into the remainder. Real isolated spikes behave differently: a large daily move happens and
# the balance returns close to its previous level within one to three days. We build a vectorised Hampel-style filter
# on daily changes (`|dT| > k * scale`, where `scale` uses the local rolling median of nonzero daily changes floored by
# 5% of the account's typical balance and €25), combined with a reversion check (`|B[t+s] - B[t-1]| <= rev_tol * |dT[t]|`
# within `s <= R` days).
#
# First we scan window sizes, thresholds, and reversion horizons on the history up to `2022-11-01` to see how many
# days are flagged compared with robust STL, and we inspect whether real pass-through spikes such as account 328 in
# November 2022 are captured.

# %%
def detect_reverting_spikes(T, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35):
    """Vectorised Hampel detector on daily changes requiring reversion near B[t-1] within `max_rev_days`.
    Operates strictly within `T` (accounts x T_len) so no future window ever leaks."""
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


T_nov = B[:, :cut[TUNING[-1]]]
obs_days_nov = int(np.isfinite(T_nov).sum())
grid_rows = []
for hw in (15, 30):
    for k in (5.0, 6.0, 8.0, 10.0):
        for r in (1, 2, 3):
            t0 = time.perf_counter()
            flg = detect_reverting_spikes(T_nov, half_win=hw, k_thr=k, max_rev_days=r, rev_tol=0.35)
            grid_rows.append({
                "half_win": hw, "k_thr": k, "max_rev_days": r,
                "flagged_days": int(flg.sum()),
                "pct_of_observed_days": round(100 * flg.sum() / obs_days_nov, 3),
                "accounts_with_spikes": int(flg.any(1).sum()),
                "runtime_s": round(time.perf_counter() - t0, 3),
            })
grid_df = pd.DataFrame(grid_rows)
print("T5 Hampel + reversion grid up to 2022-11-01 (vs ~15% days flagged by Sprint 1 STL):")
print(grid_df.to_string(index=False))
save_result(grid_df, "03_t5_hampel_grid",
            "T5 Hampel + reversion parameter grid up to 2022-11-01: flagged days, share of days, accounts", index=False)

# Inspect flagged spikes up to 2022-12-01 (check account 328's Nov 15 pass-through)
flg_dec = detect_reverting_spikes(B[:, :cut[origins[-1]]], half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35)
if 328 in bal.index:
    i328 = bal.index.get_loc(328)
    print("Account 328 flagged days up to 2022-12-01:",
          [(str(dates[c].date()), round(float(B[i328, c]), 2)) for c in np.flatnonzero(flg_dec[i328])])

# %% [markdown]
# Requiring the balance to return near its pre-jump level within 1 to 3 days drops the share of flagged days from
# roughly 15% (Sprint 1 robust STL) to between 0.086% and 0.905%, and runs in ~0.24–0.28 seconds on 500 accounts. On
# `half_win = 15`, `k_thr = 6.0`, `max_rev_days = 2` (`rev_tol = 0.35`), 0.323% of observed days (1,654 days across
# 298 accounts) are flagged, and account 328's pass-through spike of 15 November 2022 (€235,119 between €133,357 and
# €102,821) is cleanly captured while leaving genuine level shifts untouched.
#
# Next, we test whether cleaning these flagged days from the training matrix improves forecasts on the four tuning
# folds under Rule 12. We test three variants against the uncleaned baseline of our adopted near-zero (payday-aligned
# profile `tol=1`, recent-range guard) and volatile (`LightGBM`) strategies: cleaning near-zero history only, cleaning
# LightGBM features only (leaving training targets untouched), and cleaning the full training matrix for both.
# **The 30-day forecast window is never cleaned.**

# %%
# Minimal causal payday-aligned profile & LightGBM helpers matching section 6 of notebook 03
def _build_phase():
    ext_dates = pd.date_range("2019-12-01", "2023-02-28", freq="D")
    b_ext = ext_dates[ext_dates.dayofweek < 5]
    p_ext = b_ext.to_period("M")
    b_end = pd.Series(-(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=False).to_numpy() - 1), index=b_ext)
    b_sta = pd.Series(pd.Series(np.arange(len(b_ext)), index=b_ext).groupby(p_ext).rank(ascending=True).to_numpy(), index=b_ext)
    anchor_keys = ([("bday_end", b) for b in (0, -1, -2)] + [("bday_start", b) for b in (1, 2, 3)]
                   + [("dom_next", k) for k in range(1, 31)] + [("dom_prev", k) for k in range(1, 31)])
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
    cal_idx = pd.date_range(dates.min(), "2023-01-31", freq="D")
    target_ns = cal_idx.to_numpy().astype("datetime64[D]")
    phase = np.zeros((len(anchor_keys), len(cal_idx)), dtype=np.int16)
    for ai, ak in enumerate(anchor_keys):
        pdates = np.array(sorted(set(anchor_dates[ak])), dtype="datetime64[D]")
        pos = np.searchsorted(pdates, target_ns, side="right") - 1
        ds = (target_ns - pdates[pos]).astype(np.int16)
        dt = (pdates[pos + 1] - target_ns).astype(np.int16)
        phase[ai] = np.where(ds <= 15, ds, -dt)
    return anchor_keys, anchor_dates, ext_dates.to_period("M").unique(), phase


anchor_keys, anchor_dates, ext_m_all, signed_phase = _build_phase()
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


def aligned_profile_on(T_mat, end, tol=1, fallback_tol=2, mask=None):
    aids = anchor_ids_at(end)
    sel = np.ones(N_ACC, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    has_pd = (aids >= 0) & sel
    hist = np.arange(max(0, end - 365), end)
    P = np.full((N_ACC, HORIZON), np.nan)
    C = np.full_like(P, np.nan)
    no_pd = np.flatnonzero((aids < 0) & sel)
    if len(no_pd):
        hd = dom[hist]
        T_no = T_mat[no_pd]
        last_no = T_no[:, end - 1]
        for h in range(HORIZON):
            diff = np.minimum(np.abs(hd - dom[end + h]), 31 - np.abs(hd - dom[end + h]))
            X = T_no[:, hist[diff <= fallback_tol]]
            med = weighted_median_inv(X)
            P[no_pd, h] = np.where(np.isfinite(med), med, last_no)
            C[no_pd, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
    if has_pd.any():
        for aid in np.unique(aids[has_pd]):
            ai = np.flatnonzero(has_pd & (aids == aid))
            ph = signed_phase[aid]
            ph_h = ph[hist]
            T_sub = T_mat[ai]
            last_sub = T_sub[:, end - 1]
            for h in range(HORIZON):
                diff = np.minimum(np.abs(ph_h - ph[end + h]), 30 - np.abs(ph_h - ph[end + h]))
                X = T_sub[:, hist[diff <= tol]]
                med = weighted_median_inv(X)
                P[ai, h] = np.where(np.isfinite(med), med, last_sub)
                C[ai, h] = np.nanmean(np.where(np.isnan(X), np.nan, np.sign(X) == np.sign(med)[:, None]), 1)
    return P, C


def segments_s1(T):
    R = T[:, -365:]
    dR = np.diff(R, axis=1)
    valid = ~np.isnan(dR)
    activity = np.sum((dR != 0) & valid, 1) / np.maximum(valid.sum(1), 1)
    near = np.nanmean(np.where(np.isnan(R), np.nan, np.abs(R) < NEAR_ZERO), 1)
    neg = np.nanmean(np.where(np.isnan(R), np.nan, R < 0), 1)
    cv = np.nanstd(R, 1) / np.abs(np.nanmean(R, 1))
    return np.select([activity < 0.05, (near > 0.25) | (neg > 0.25), cv < 0.5],
                     ["dormant", "near-zero / overdraft", "stable positive"], default="volatile positive").astype(object)


def gated(P, C, q, s):
    return np.where(C >= q, P * s, 0.0)


def recent_range_guard(G, T, days=30):
    lo, hi = np.nanmin(T[:, -days:], 1)[:, None], np.nanmax(T[:, -days:], 1)[:, None]
    return np.where(G != 0, np.clip(G, lo, hi), 0.0)


def near_adopted_on(T_mat, e, m_nz):
    inner = [(ie, *aligned_profile_on(T_mat[:, :ie], ie, mask=m_nz)) for ie in (e - 60, e - 30)]
    scores = {(q, s): sum(float(100 * np.mean(ape(B[m_nz, ie:ie + HORIZON], gated(P, C, q, s)[m_nz])))
                          for ie, P, C in inner) for q in Q_GRID for s in S_GRID}
    q, s = min(scores, key=scores.get)
    P, C = aligned_profile_on(T_mat, e, mask=m_nz)
    return recent_range_guard(gated(P, C, q, s), T_mat)


def fill(x, fb):
    return np.where(np.isfinite(x), x, fb)


def zero_small(F, T, c):
    typ = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    return np.where(np.abs(F) < c * typ[:, None], 0.0, F)


def gbm_features_on(T_mat, e, ids_mask, cache=None):
    key = (id(T_mat), e, id(ids_mask))
    if cache is not None and key in cache:
        return cache[key]
    T = T_mat[:, :e]
    typ = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])
    P, C = aligned_profile_on(T, e, mask=ids_mask)
    feats = {"last": (T[:, -1] - ref) / typ, "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typ,
             "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typ, "min30": (np.nanmin(T[:, -30:], 1) - ref) / typ,
             "max30": (np.nanmax(T[:, -30:], 1) - ref) / typ, "std30": np.nanstd(T[:, -30:], 1) / typ,
             "pos90": np.nanmean(T[:, -90:] > 0, 1), "ref": ref / typ}
    ids = np.where(ids_mask)[0]
    rows = []
    for h in range(HORIZON):
        d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
        d["horizon"] = h + 1; d["dom"] = dom[e + h]; d["dow"] = dates[e + h].dayofweek
        d["profile"] = (P[ids, h] - ref[ids]) / typ[ids]; d["agree"] = C[ids, h]; d["acct"] = ids
        rows.append(d)
    res = (pd.concat(rows, ignore_index=True), ref, typ)
    if cache is not None:
        cache[key] = res
    return res


def gbm_forecast_on(T_feat, T_target, e, m, step=15, cache=None):
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        X, ref, typ = gbm_features_on(T_feat, j, m, cache=cache)
        A = T_target[X["acct"].to_numpy(), j + X["horizon"].to_numpy() - 1]
        ok = np.isfinite(A) & np.isfinite(X["last"])
        ac = X["acct"].to_numpy()[ok]
        Xs.append(X[ok]); ys.append((A[ok] - ref[ac]) / typ[ac])
        ws.append(np.minimum(typ[ac] / (np.abs(A[ok]) + MAPE_OFFSET), WEIGHT_CAP))
    X = pd.concat(Xs); y = np.concatenate(ys); w = np.concatenate(ws)
    feats = [c for c in X.columns if c != "acct"]
    model = lgb.LGBMRegressor(**GBM_PARAMS).fit(X[feats], y, sample_weight=w)
    Xp, ref, typ = gbm_features_on(T_feat, e, m, cache=cache)
    pred = model.predict(Xp[feats]) * typ[Xp["acct"]] + ref[Xp["acct"]]
    out = np.full((N_ACC, HORIZON), np.nan)
    out[Xp["acct"].to_numpy(), Xp["horizon"].to_numpy() - 1] = pred
    return out


def volatile_on(T_feat, T_target, e, m, cache=None):
    Fin = gbm_forecast_on(T_feat, T_target, e - HORIZON, m, cache=cache)
    Ain = B[:, e - HORIZON:e]
    scored = {c: 100 * np.mean(ape(Ain[m], zero_small(Fin, T_feat[:, :e - HORIZON], c)[m])) for c in ZERO_GRID}
    # Keep median-account check like section 3
    med_raw = float(np.nanmedian(np.nanmean(100 * ape(Ain[m], Fin[m]), 1)))
    allowed = [c for c in ZERO_GRID if float(np.nanmedian(np.nanmean(100 * ape(Ain[m], zero_small(Fin, T_feat[:, :e - HORIZON], c)[m]), 1))) <= 1.10 * med_raw]
    c_best = min(allowed, key=lambda c: scored[c])
    return zero_small(gbm_forecast_on(T_feat, T_target, e, m, cache=cache), T_feat[:, :e], c_best)


actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
nz_masks = {o: segments_s1(B[:, :cut[o]]) == "near-zero / overdraft" for o in TUNING}
vo_masks = {o: segments_s1(B[:, :cut[o]]) == "volatile positive" for o in TUNING}

# Evaluate T5 (k=6.0, R=2, rev_tol=0.35) on near-zero and volatile components
t0 = time.perf_counter()
nz_ref_sums, nz_cln_sums = {}, {}
vo_ref_sums, vo_cln_feat_sums, vo_cln_both_sums = {}, {}, {}
for o in TUNING:
    e = cut[o]; T = B[:, :e]
    Tc = clean_training_matrix(T, detect_reverting_spikes(T, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35))
    nz_ref_sums[o] = account_sums(actual[o], near_adopted_on(T, e, nz_masks[o]))
    nz_cln_sums[o] = account_sums(actual[o], near_adopted_on(Tc, e, nz_masks[o]))
    feat_cache = {}
    vo_ref_sums[o] = account_sums(actual[o], volatile_on(T, T, e, vo_masks[o], cache=feat_cache))
    vo_cln_feat_sums[o] = account_sums(actual[o], volatile_on(Tc, T, e, vo_masks[o], cache=feat_cache))
    vo_cln_both_sums[o] = account_sums(actual[o], volatile_on(Tc, Tc, e, vo_masks[o], cache=feat_cache))
print(f"\nT5 Rule 12 evaluation across 4 tuning folds finished in {time.perf_counter() - t0:.1f}s")

t5_decisions = pd.DataFrame([
    decide("T5 near-zero (clean profile + guard)", nz_cln_sums, nz_ref_sums, nz_masks),
    decide("T5 volatile LightGBM (clean features only)", vo_cln_feat_sums, vo_ref_sums, vo_masks),
    decide("T5 volatile LightGBM (clean features + targets)", vo_cln_both_sums, vo_ref_sums, vo_masks),
]).set_index("candidate")
print("\n=== T5 Rule 12 Decisions ===")
print(t5_decisions.T.round(3).to_string())
save_result(t5_decisions, "03_t5_cleaning_decision",
            "T5 Rule 12 evaluation: Hampel + reversion cleaning on near-zero (aligned) and volatile LightGBM")

# %% [markdown]
# The Rule 12 test draws a sharp boundary. Cleaning isolated reverting spikes in the near-zero training history
# wins `4 of 4` tuning folds and lowers official MAPE inside the aligned-profile segment by `-0.261 p.p.`
# (`95% CI [-0.538, -0.067]`, passing both Rule 12 and the interval check, while slightly improving median per-account
# MAPE by `-0.005 p.p.`, `|actual| >= €100` MAPE by `-0.332 p.p.`, and MAE by `-€1.95`). By contrast, cleaning the
# volatile LightGBM history fails Rule 12 both when cleaning features only (`+0.718 p.p.`, `1 of 4` folds won) and
# when cleaning features and targets (`+3.047 p.p.`, `0 of 4` folds won). T5 therefore moves to section 8 strictly
# as a near-zero profile cleaner candidate (not for volatile LightGBM).

# %% [markdown]
# ## 3. Anomaly score per account (T6)
#
# To rank every account by how unusual its behaviour is — both across the book and relative to its own past — we
# recompute twelve D14-style time-series features inside this notebook strictly before each cut (no leakage and no
# reliance on Sprint 1 CSVs), add the account's reverting-spike rate from T5, convert to rank-based normal scores, and
# score every account with `IsolationForest` and `LocalOutlierFactor`. For a fixed sample of at most 100 accounts
# (so the computation scales to 10 000 accounts), we also compute the 30-day matrix profile discord (the single most
# unusual month of each account). We inspect the top 10 accounts at `2022-11-01` and check how `account 328` moves
# once its November 2022 pass-through spikes occur before `2022-12-01`.

# %%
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

    k = n_t // 30
    Z = (T - mean_b[:, None]) / np.where(std_b[:, None] > 0, std_b[:, None], 1.0)
    blocks = Z[:, -k * 30:].reshape(n_acc, k, 30)
    b_means = np.nanmean(blocks, 2)
    b_vars = np.nanvar(blocks, 2)
    stability = np.nanvar(b_means, 1)
    lumpiness = np.nanvar(b_vars, 1)

    max_rel_jump = np.log1p(np.clip(np.nanmax(np.abs(dT) / typ[:, None], 1), 0, 1e6))
    kurt_d = np.log1p(np.clip(stats.kurtosis(dT, axis=1, nan_policy="omit"), 0, 1e6))
    flg_s = detect_reverting_spikes(T, half_win=15, k_thr=6.0, max_rev_days=2, rev_tol=0.35)
    spike_rate = flg_s.sum(1) / np.maximum(valid_b.sum(1) / 365.0, 0.25)

    longest_flat = np.zeros(n_acc, dtype=int)
    for i in range(n_acc):
        v = dT[i][valid_d[i]]
        unch = np.r_[0, (v == 0).astype(int), 0]
        ed = np.flatnonzero(np.diff(unch))
        if len(ed):
            longest_flat[i] = int((ed[1::2] - ed[::2]).max())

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
    """30-day matrix profile discord distance and start index (uses stumpy when available)."""
    if _stumpy is not None:
        prof = _stumpy.stump(x, m=m)[:, 0].astype(float)
    else:
        n = len(x)
        n_w = n - m + 1
        wins = np.lib.stride_tricks.sliding_window_view(x, m)
        mu = wins.mean(1, keepdims=True)
        sd = wins.std(1, keepdims=True)
        zn = np.where(sd > 1e-9, (wins - mu) / sd, 0.0)
        sim = (zn @ zn.T) / m
        dist = np.sqrt(np.maximum(2.0 * m * (1.0 - np.clip(sim, -1.0, 1.0)), 0.0))
        excl = max(1, m // 4)
        idx = np.arange(n_w)
        dist[np.abs(idx[:, None] - idx[None, :]) <= excl] = np.inf
        prof = dist.min(1)
    prof[~np.isfinite(prof)] = np.nan
    return int(np.nanargmin(prof)), float(np.nanmin(prof)), int(np.nanargmax(prof)), float(np.nanmax(prof))


t0 = time.perf_counter()
t6_nov = score_accounts_t6(B[:, :cut[TUNING[-1]]])
t6_dec = score_accounts_t6(B[:, :cut[origins[-1]]])
print(f"\n=== T6 Anomaly Scores (computed in {time.perf_counter() - t0:.2f}s) ===")
top10_nov = t6_nov.sort_values("iso_score", ascending=False).head(10)
print("Top 10 anomalous accounts before 2022-11-01 (last tuning cut):")
print(top10_nov[["iso_rank", "iso_score", "lof_score", "activity", "share_negative", "log_cv", "max_rel_jump", "spike_rate_yr"]].round(3).to_string())
for acc in (152, 328):
    if acc in t6_nov.index:
        print(f"Account {acc} rank at 2022-11-01: {int(t6_nov.loc[acc, 'iso_rank'])} -> at 2022-12-01: {int(t6_dec.loc[acc, 'iso_rank'])}")

# Matrix profile on fixed sample (<= 100 accounts) up to 2022-11-01
mp_ids = sample_accounts(bal.index, MP_SAMPLE)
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
print(f"Matrix profile computed on {len(mp_df)} sampled accounts; corr(iso_score, discord_dist) = "
      f"{mp_df[['iso_score', 'discord_dist']].corr().iloc[0, 1]:.3f}")
print("Top 5 sampled accounts by discord distance:")
print(mp_df.sort_values("discord_dist", ascending=False).head(5).to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(t6_nov["iso_score"], bins=40, color="tab:blue", alpha=0.8)
if 152 in t6_nov.index:
    axes[0].axvline(t6_nov.loc[152, "iso_score"], color="red", ls="--", label=f"Account 152 (rank {int(t6_nov.loc[152, 'iso_rank'])})")
axes[0].set(title="Isolation Forest anomaly score (2022-11-01 cut)", xlabel="anomaly score (higher = more unusual)", ylabel="accounts")
if 152 in t6_nov.index:
    axes[0].legend()
axes[1].scatter(t6_nov["iso_score"], t6_nov["lof_score"], s=14, alpha=0.6, color="tab:orange")
for acc in top10_nov.index[:5]:
    axes[1].annotate(str(acc), (t6_nov.loc[acc, "iso_score"], t6_nov.loc[acc, "lof_score"]), fontsize=8)
axes[1].set(title="Isolation Forest vs LOF score", xlabel="Isolation Forest score", ylabel="LOF score")
plt.tight_layout()
save_figure(fig, "03_s5_t6_anomaly_scores")
plt.show()

save_result(t6_nov, "03_t6_anomaly_scores_last_tuning",
            "T6 causal per-account features, Isolation Forest and LOF anomaly scores at 2022-11-01")
save_result(top10_nov, "03_t6_top10_inspection",
            "T6 top 10 most anomalous accounts at 2022-11-01 for manual inspection")
save_result(mp_df, "03_t6_matrix_profile_sample",
            "T6 matrix profile motif/discord distances on fixed sample of <= 100 accounts")

# %% [markdown]
# The anomaly score surfaces genuinely erratic and drained accounts using strictly causal features (`2.23s` for all 500
# accounts on `medium-dataset.csv`). At the `2022-11-01` cut, accounts `311` (`rank 1`), `152` (which drained on the
# August calendar-switch day, `rank 2`), `221` (`rank 3`), and `307` (`rank 4`) sit at the top of `IsolationForest`
# (`LOF` agrees on the extreme cluster, scoring `311`, `221`, `152`, and `376` highly too). Account `328` sits around
# the upper-middle range (`rank 161` at `2022-11-01`, `rank 215` at `2022-12-01`) because a single isolated
# pass-through spike barely shifts 3-year cross-sectional aggregates — showing why day-level spike detection (T5) and
# account-level anomaly scoring (T6) complement each other. On the fixed sample of `100` accounts, the 30-day matrix
# profile discord correlates moderately with Isolation Forest (`r = 0.244`). Per updated guidance, T6 stays as a
# descriptive diagnostic and optional candidate rather than a mandatory pipeline step.

# %% [markdown]
# ## Index of saved results

# %%
print(pd.DataFrame(saved_files).to_string(index=False))
