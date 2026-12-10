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
# # Sprint 3 draft · Revisiting Sprint 2's three fragile conclusions (T23)
#
# Draft for notebook 03 addressing Task 23: three Sprint 2 rejections rested on thin or pre-offset evidence —
# **two-step sign+size models** for near-zero accounts (originally tested in a single configuration), **automatic
# `tsfresh` features** for volatile LightGBM (measured *before* the €1 MAPE offset), and the **`dormant` segment**
# (almost empty in the 500-account sample). Here we re-test all three on the exact Sprint 3 tuning folds (`2021-12-31`
# to `2022-11-01`), with the €1 offset and Rule 12 + paired bootstrap, keeping the `2022-12-02` block reserved.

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
from scipy import stats
import lightgbm as lgb

try:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters, settings as tsf_settings
    from tsfresh.feature_selection.relevance import calculate_relevance_table
    HAS_TSFRESH = True
except ImportError:
    HAS_TSFRESH = False

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (15, 5)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while developing; medium-dataset.csv for final results
HORIZON = 30
NEAR_ZERO = 100.0
MAPE_OFFSET = 1.0
EPS = 1.0
WEIGHT_CAP = 10.0
ZERO_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]
MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
RANDOM_STATE = 42
N_BOOT = 1000
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
TSF_WIN = 90
TSF_TOP_K = 20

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
CLF_PARAMS = dict(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=20,
    random_state=RANDOM_STATE,
    verbose=-1,
)

PROJECT_ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists())
RESULTS_DIR = PROJECT_ROOT / "data" / "sprint3"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "sprint3"
saved_files = []


def resolve_path(p):
    p = Path(p)
    for cand in (p, Path.cwd().parent / p, PROJECT_ROOT / "data" / "raw" / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Data file not found: {p}")


def save_result(obj, name, description, index=True):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = obj.to_frame() if isinstance(obj, pd.Series) else obj
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=index)
    saved_files.append({"file": f"{name}.csv", "description": description, "rows": df.shape[0], "columns": df.shape[1]})


def save_figure(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# %% [markdown]
# ## 1. Data, calendar realignment, shared helpers, and references

# %%
t_start = time.perf_counter()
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


def fill(x, fb):
    return np.where(np.isfinite(x), x, fb)


def weighted_median_inv(A):
    valid = np.isfinite(A)
    w = np.where(valid, 1.0 / (np.abs(np.where(valid, A, 0.0)) + MAPE_OFFSET), 0.0)
    order = np.argsort(np.where(valid, A, np.inf), axis=1)
    As = np.take_along_axis(A, order, 1)
    cw = np.cumsum(np.take_along_axis(w, order, 1), 1)
    tot = cw[:, -1]
    idx = (cw >= tot[:, None] / 2).argmax(1)
    return np.where(tot > 0, As[np.arange(len(A)), idx], np.nan)


# ---- Causal T10/T11 profile helpers (for near_aligned reference) -------------
def _build_phase():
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
    target_ns = dates.to_numpy().astype("datetime64[D]")
    phase = np.zeros((len(anchor_keys), len(dates)), dtype=np.int16)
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
_aid_cache, _prof_cache, _aln_cache = {}, {}, {}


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


def profile_parts(end, M=365, tol=2, mask=None):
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


seg_s1 = {o: segments(B[:, :cut[o]]) for o in TUNING}
actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in TUNING}
naive = {o: np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1) for o in TUNING}
nz_masks = {o: seg_s1[o] == "near-zero / overdraft" for o in TUNING}
vo_masks = {o: seg_s1[o] == "volatile positive" for o in TUNING}

near_ref_fc = {o: near_aligned_forecast(cut[o], nz_masks[o]) for o in TUNING}
print(f"Baseline near_aligned ready ({time.perf_counter() - t_start:.1f}s)", flush=True)


# %% [markdown]
# ## 2. Part A · Re-testing two-step models for `near-zero / overdraft` accounts
#
# In Sprint 2 (§5), the two-step sign classifier + constant size lost to zero and the guarded profile. Here we widen
# the test to six configurations: three sign-confidence margins (`m = 0.0, 0.15, 0.25`, forecasting `0` when sign
# probability lies within `0.5 ± m`) crossed with two size estimators (the 90-day inverse-weighted median of `|T|` vs
# a global `LGBMRegressor` trained on scaled `|A|`), compared directly against the current adopted `near_aligned`
# forecast under Rule 12.

# %%
def sign_features(T, j):
    X = {}
    for n in (14, 30, 90, 180):
        W = T[:, max(0, j - n):j]
        X[f"pos_{n}"] = np.nanmean(np.where(np.isnan(W), np.nan, W > 0), 1)
    W90 = T[:, max(0, j - 90):j]
    X["share_near_90"] = np.nanmean(np.where(np.isnan(W90), np.nan, np.abs(W90) < NEAR_ZERO), 1)
    typical = np.nanmedian(np.abs(W90), 1)
    last = T[:, j - 1]
    X["last_positive"] = (last > 0).astype(float)
    X["last_over_typical"] = last / np.maximum(typical, EPS)
    return pd.DataFrame(X)


def sign_prob_fold(e, mask, step=10):
    T = B[:, :e]
    Xs, ys = [], []
    for j in range(180, e - HORIZON + 1, step):
        f = sign_features(T, j)
        fut = np.nanmedian(B[:, j:j + HORIZON], 1)
        keep = mask & np.isfinite(fut) & (fut != 0)
        if keep.any():
            Xs.append(f.loc[keep])
            ys.append((fut[keep] > 0).astype(int))
    clf = lgb.LGBMClassifier(**CLF_PARAMS).fit(pd.concat(Xs, ignore_index=True), np.concatenate(ys))
    return clf.predict_proba(sign_features(T, e))[:, 1]


def abs_size_gbm_fold(e, mask, step=15):
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        T_j = B[:, :j]
        typ = np.maximum(np.nanmedian(np.abs(T_j[:, -90:]), 1), EPS)
        ref_abs = fill(np.nanmedian(np.abs(T_j[:, -30:]), 1), np.abs(T_j[:, -1]))
        P_aln, C_aln = aligned_profile_parts(j, mask=mask)
        ids = np.where(mask)[0]
        feats = {
            "abs_last": (np.abs(T_j[:, -1]) - ref_abs) / typ,
            "abs_med90": (np.nanmedian(np.abs(T_j[:, -90:]), 1) - ref_abs) / typ,
            "std30": np.nanstd(T_j[:, -30:], 1) / typ,
            "near90": np.nanmean(np.abs(T_j[:, -90:]) < NEAR_ZERO, 1),
            "ref_abs": ref_abs / typ,
        }
        for h in range(HORIZON):
            d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
            d["horizon"] = h + 1
            d["dom"] = dom[j + h]
            d["abs_profile"] = (np.abs(P_aln[ids, h]) - ref_abs[ids]) / typ[ids]
            d["agree"] = C_aln[ids, h]
            A_abs = np.abs(B[ids, j + h])
            ok = np.isfinite(A_abs) & np.isfinite(d["abs_last"].to_numpy())
            if ok.any():
                Xs.append(d.loc[ok])
                ys.append(((A_abs[ok] - ref_abs[ids[ok]]) / typ[ids[ok]]))
                ws.append(np.minimum(typ[ids[ok]] / (A_abs[ok] + MAPE_OFFSET), WEIGHT_CAP))
    feats_cols = list(Xs[0].columns)
    mod = lgb.LGBMRegressor(**GBM_PARAMS).fit(pd.concat(Xs, ignore_index=True)[feats_cols], np.concatenate(ys),
                                              sample_weight=np.concatenate(ws))
    T_e = B[:, :e]
    typ = np.maximum(np.nanmedian(np.abs(T_e[:, -90:]), 1), EPS)
    ref_abs = fill(np.nanmedian(np.abs(T_e[:, -30:]), 1), np.abs(T_e[:, -1]))
    P_aln, C_aln = aligned_profile_parts(e, mask=mask)
    ids = np.where(mask)[0]
    feats = {
        "abs_last": (np.abs(T_e[:, -1]) - ref_abs) / typ,
        "abs_med90": (np.nanmedian(np.abs(T_e[:, -90:]), 1) - ref_abs) / typ,
        "std30": np.nanstd(T_e[:, -30:], 1) / typ,
        "near90": np.nanmean(np.abs(T_e[:, -90:]) < NEAR_ZERO, 1),
        "ref_abs": ref_abs / typ,
    }
    out = np.full((N_ACC, HORIZON), np.nan)
    for h in range(HORIZON):
        d = pd.DataFrame({k: v[ids] for k, v in feats.items()})
        d["horizon"] = h + 1
        d["dom"] = dom[e + h]
        d["abs_profile"] = (np.abs(P_aln[ids, h]) - ref_abs[ids]) / typ[ids]
        d["agree"] = C_aln[ids, h]
        pred = np.maximum(mod.predict(d[feats_cols]) * typ[ids] + ref_abs[ids], 0.0)
        out[ids, h] = pred
    return out


t_p2a = time.perf_counter()
prob_by_fold = {o: sign_prob_fold(cut[o], nz_masks[o]) for o in TUNING}
wmed_size_by_fold = {o: np.repeat(fill(weighted_median_inv(np.abs(B[:, max(0, cut[o] - 90):cut[o]])),
                                       np.abs(B[:, cut[o] - 1]))[:, None], HORIZON, 1) for o in TUNING}
lgb_size_by_fold = {o: abs_size_gbm_fold(cut[o], nz_masks[o]) for o in TUNING}
print(f"Two-step classifiers and size models ready in {time.perf_counter() - t_p2a:.1f}s", flush=True)

# Non-near-zero reference (constant across Part A so cand - ref isolates near-zero)
non_nz_base = {o: naive[o].copy() for o in TUNING}


def nz_full_sums(nz_fc):
    all_s, nz_s = {}, {}
    for o in TUNING:
        m = nz_masks[o]
        F_all = np.where(m[:, None], nz_fc[o], non_nz_base[o])
        all_s[o] = account_sums(actual[o], F_all, naive[o])
        nz_s[o] = account_sums(actual[o], nz_fc[o], naive[o])
    return all_s, nz_s


ref_all_nz, ref_sub_nz = nz_full_sums(near_ref_fc)
two_step_rows = []
two_step_fcs = {}
for m_conf in (0.0, 0.15, 0.25):
    for s_name, sz_dict in (("wmed90", wmed_size_by_fold), ("lgb_size", lgb_size_by_fold)):
        label = f"two-step (margin={m_conf:.2f}, {s_name})"
        fc_dict = {}
        for o in TUNING:
            p = prob_by_fold[o]
            sg = np.where(p >= 0.5 + m_conf, 1.0, np.where(p <= 0.5 - m_conf, -1.0, 0.0))
            fc_dict[o] = sg[:, None] * sz_dict[o]
        two_step_fcs[label] = fc_dict
        c_all, c_nz = nz_full_sums(fc_dict)
        two_step_rows.append(decide(label, c_all, ref_all_nz, scope="all accounts"))
        two_step_rows.append(decide(label, c_nz, ref_sub_nz, masks=nz_masks, scope="near-zero / overdraft"))

two_step_df = pd.DataFrame(two_step_rows)
save_result(two_step_df, "03_t23_two_step_decisions",
            "T23 re-test of 6 two-step near-zero variants vs near_aligned under Rule 12", index=False)
print("\n=== T23 Part A: Two-Step Near-Zero Alternatives vs near_aligned ===")
print(two_step_df.set_index(["scope", "candidate"]).T.round(3).to_string())


# %% [markdown]
# ## 3. Part B · Re-testing `tsfresh` / automatic features with the €1 MAPE offset
#
# Next we re-test Sprint 2's §10 automatic time-series features on the `volatile positive` LightGBM under the
# current €1 offset and four tuning folds. Feature screening is strictly causal: candidate statistics are computed
# on `90`-day scaled windows at cuts whose 30-day target ends strictly before the first tuning fold (`2021-12-31`),
# selected by relevance, and then tested inside a fast `float32` origin cache with and without small-forecast zeroing.

# %%
BASE_FEATURES = [
    "last", "mean30", "med90", "min30", "max30", "std30", "pos90", "ref",
    "horizon", "dom", "dow", "profile", "agree",
]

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


def extract_auto_ts_fallback(j, ids):
    """30 causal tsfresh-style summary statistics on the trailing 90-day scaled window."""
    T90 = pd.DataFrame(B[ids, j - TSF_WIN:j]).ffill(axis=1).to_numpy()
    typical = np.maximum(np.nanmedian(np.abs(B[ids, j - 90:j]), 1), EPS)
    ref = fill(np.nanmedian(B[ids, j - 30:j], 1), B[ids, j - 1])
    Z = (T90 - ref[:, None]) / typical[:, None]
    valid_row = np.isfinite(Z).any(axis=1)
    Z_safe = np.where(valid_row[:, None], Z, 0.0)
    d1 = np.diff(Z_safe, axis=1)
    d2 = np.diff(d1, axis=1)
    sd_z = np.nanstd(Z_safe, axis=1)
    mu_z = np.nanmean(Z_safe, axis=1)
    above_m = Z_safe > mu_z[:, None]
    x_t = np.arange(TSF_WIN, dtype=float)
    x_c = x_t - x_t.mean()
    slope = np.nansum((Z_safe - mu_z[:, None]) * x_c[None, :], axis=1) / max(np.sum(x_c ** 2), 1.0)

    def _acf_lag(lag):
        a, b = Z_safe[:, lag:], Z_safe[:, :-lag]
        ma, mb = np.nanmean(a, 1, keepdims=True), np.nanmean(b, 1, keepdims=True)
        num = np.nansum((a - ma) * (b - mb), axis=1)
        den = np.sqrt(np.nansum((a - ma) ** 2, axis=1) * np.nansum((b - mb) ** 2, axis=1))
        return np.where(valid_row & (den > 1e-8), num / np.where(den > 1e-8, den, 1.0), np.nan)

    def _longest_run(cond):
        out_r = np.zeros(len(ids), dtype=float)
        for k in range(len(ids)):
            pad = np.r_[0, cond[k].astype(int), 0]
            ed = np.flatnonzero(np.diff(pad))
            if len(ed):
                out_r[k] = float((ed[1::2] - ed[::2]).max())
        return np.where(valid_row, out_r, np.nan)

    _nan_mask = lambda arr: np.where(valid_row, arr, np.nan)
    feats = {
        "q10": _nan_mask(np.nanpercentile(Z_safe, 10, axis=1)),
        "q25": _nan_mask(np.nanpercentile(Z_safe, 25, axis=1)),
        "q75": _nan_mask(np.nanpercentile(Z_safe, 75, axis=1)),
        "q90": _nan_mask(np.nanpercentile(Z_safe, 90, axis=1)),
        "iqr": _nan_mask(np.nanpercentile(Z_safe, 75, axis=1) - np.nanpercentile(Z_safe, 25, axis=1)),
        "skew": _nan_mask(stats.skew(Z_safe, axis=1, nan_policy="omit")),
        "kurt": _nan_mask(stats.kurtosis(Z_safe, axis=1, nan_policy="omit")),
        "abs_energy": _nan_mask(np.nansum(Z_safe ** 2, axis=1)),
        "cid_ce": _nan_mask(np.sqrt(np.nansum(d1 ** 2, axis=1))),
        "abs_sum_d1": _nan_mask(np.nansum(np.abs(d1), axis=1)),
        "mean_d1": _nan_mask(np.nanmean(d1, axis=1)),
        "std_d1": _nan_mask(np.nanstd(d1, axis=1)),
        "max_abs_d1": _nan_mask(np.nanmax(np.abs(d1), axis=1)),
        "std_d2": _nan_mask(np.nanstd(d2, axis=1)),
        "mean_abs_d2": _nan_mask(np.nanmean(np.abs(d2), axis=1)),
        "lin_slope": _nan_mask(slope),
        "acf1": _acf_lag(1),
        "acf2": _acf_lag(2),
        "acf7": _acf_lag(7),
        "acf14": _acf_lag(14),
        "acf30": _acf_lag(30),
        "mean_cross_rate": _nan_mask(np.mean(above_m[:, 1:] != above_m[:, :-1], axis=1)),
        "longest_above_mean": _longest_run(above_m),
        "longest_below_mean": _longest_run(~above_m),
        "frac_gt_1sd": _nan_mask(np.nanmean(np.abs(Z_safe - mu_z[:, None]) > np.maximum(sd_z[:, None], 1e-6), axis=1)),
        "argmax_rel": _nan_mask(np.nanargmax(Z_safe, axis=1) / float(TSF_WIN)),
        "argmin_rel": _nan_mask(np.nanargmin(Z_safe, axis=1) / float(TSF_WIN)),
        "mean_last7": _nan_mask(np.nanmean(Z_safe[:, -7:], axis=1)),
        "std_last14": _nan_mask(np.nanstd(Z_safe[:, -14:], axis=1)),
        "mean_last7_vs_first7": _nan_mask(np.nanmean(Z_safe[:, -7:], axis=1) - np.nanmean(Z_safe[:, :7], axis=1)),
    }
    return pd.DataFrame(feats, index=ids).replace([np.inf, -np.inf], np.nan)


t_tsf0 = time.perf_counter()
pre_fold_cuts = [j for j in range(365, min(cut[o] for o in TUNING) - HORIZON + 1, 15)]
if HAS_TSFRESH:
    def _tsf_long(j, ids):
        T90 = pd.DataFrame(B[ids, j - TSF_WIN:j]).ffill(axis=1).to_numpy()
        typ = np.maximum(np.nanmedian(np.abs(B[ids, j - 90:j]), 1), EPS)
        ref = fill(np.nanmedian(B[ids, j - 30:j], 1), B[ids, j - 1])
        Z = (T90 - ref[:, None]) / typ[:, None]
        return pd.DataFrame({"id": np.repeat(ids, TSF_WIN), "t": np.tile(np.arange(TSF_WIN), len(ids)),
                             "y": Z.ravel()}).dropna()

    sel_X, sel_y = [], []
    for j in pre_fold_cuts:
        Xj = extract_features(_tsf_long(j, vol_union_ids), column_id="id", column_sort="t", column_value="y",
                              default_fc_parameters=EfficientFCParameters(), n_jobs=N_JOBS, disable_progressbar=True)
        Xj.index = Xj.index.astype(int)
        typ = np.maximum(np.nanmedian(np.abs(B[:, j - 90:j]), 1), EPS)
        ref = fill(np.nanmedian(B[:, j - 30:j], 1), B[:, j - 1])
        yj = (np.nanmedian(B[:, j:j + HORIZON], 1) - ref) / typ
        sel_X.append(Xj.replace([np.inf, -np.inf], np.nan))
        sel_y.append(pd.Series(yj[Xj.index], index=Xj.index))
    X_sel = pd.concat(sel_X, ignore_index=True)
    y_sel = pd.concat(sel_y, ignore_index=True)
    X_sel = X_sel.loc[:, (X_sel.notna().mean() > 0.9) & (X_sel.nunique() > 1)]
    X_sel = X_sel.fillna(X_sel.median())
    rel = calculate_relevance_table(X_sel[y_sel.notna()], y_sel[y_sel.notna()], ml_task="regression")
    chosen_raw = list(rel[rel.relevant].sort_values("p_value").feature[:TSF_TOP_K])
    tsf_kind = tsf_settings.from_columns(chosen_raw)
    tsf_backend = f"tsfresh EfficientFCParameters (selected {len(chosen_raw)} of {X_sel.shape[1]})"

    def get_auto_ts(j):
        Fj = extract_features(_tsf_long(j, vol_union_ids), column_id="id", column_sort="t", column_value="y",
                              kind_to_fc_parameters=tsf_kind, n_jobs=N_JOBS, disable_progressbar=True)
        Fj.index = Fj.index.astype(int)
        return Fj.reindex(index=vol_union_ids, columns=chosen_raw).set_axis(
            [f"tsf_{k:02d}" for k in range(len(chosen_raw))], axis=1)
else:
    sel_X, sel_y = [], []
    for j in pre_fold_cuts:
        Xj = extract_auto_ts_fallback(j, vol_union_ids)
        typ = np.maximum(np.nanmedian(np.abs(B[:, j - 90:j]), 1), EPS)
        ref = fill(np.nanmedian(B[:, j - 30:j], 1), B[:, j - 1])
        yj = (np.nanmedian(B[:, j:j + HORIZON], 1) - ref) / typ
        sel_X.append(Xj)
        sel_y.append(pd.Series(yj[Xj.index], index=Xj.index))
    X_sel = pd.concat(sel_X, ignore_index=True)
    y_sel = pd.concat(sel_y, ignore_index=True)
    ok_y = y_sel.notna().to_numpy()
    pvals = {}
    for c in X_sel.columns:
        xv = pd.to_numeric(X_sel[c], errors="coerce").to_numpy()
        m_v = ok_y & np.isfinite(xv)
        if m_v.sum() >= 20 and np.std(xv[m_v]) > 0:
            _, p = stats.spearmanr(xv[m_v], y_sel.to_numpy()[m_v])
            pvals[c] = float(p) if np.isfinite(p) else 1.0
        else:
            pvals[c] = 1.0
    chosen_raw = sorted(pvals, key=pvals.get)[:TSF_TOP_K]
    tsf_backend = f"vectorized tsfresh-equivalent bank (top {len(chosen_raw)} of {X_sel.shape[1]} by pre-fold Spearman)"

    def get_auto_ts(j):
        return extract_auto_ts_fallback(j, vol_union_ids)[chosen_raw].set_axis(
            [f"tsf_{k:02d}" for k in range(len(chosen_raw))], axis=1)

TSF_COLS = [f"tsf_{k:02d}" for k in range(len(chosen_raw))]
ALL_VOL_FEATS = BASE_FEATURES + TSF_COLS
VOL_FEAT_IDX = {f: k for k, f in enumerate(ALL_VOL_FEATS)}
print(f"Auto-TS backend: {tsf_backend} (selected in {time.perf_counter() - t_tsf0:.1f}s)", flush=True)


def build_vol_origin_cache(j):
    T = B[:, :j]
    typ = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    ref = fill(np.nanmedian(T[:, -30:], 1), T[:, -1])
    P_cal, C_cal = profile_parts(j, mask=vol_union)
    auto_df = get_auto_ts(j)

    ids = vol_union_ids
    n_id = len(ids)
    static = {
        "last": (T[:, -1] - ref) / typ,
        "mean30": (np.nanmean(T[:, -30:], 1) - ref) / typ,
        "med90": (np.nanmedian(T[:, -90:], 1) - ref) / typ,
        "min30": (np.nanmin(T[:, -30:], 1) - ref) / typ,
        "max30": (np.nanmax(T[:, -30:], 1) - ref) / typ,
        "std30": np.nanstd(T[:, -30:], 1) / typ,
        "pos90": np.nanmean(T[:, -90:] > 0, 1),
        "ref": ref / typ,
    }
    cols_map = {k: np.tile(v[ids], HORIZON) for k, v in static.items()}
    cols_map["horizon"] = np.repeat(np.arange(1, HORIZON + 1, dtype=np.float32), n_id)
    cols_map["dom"] = np.repeat(dom[j:j + HORIZON].astype(np.float32), n_id)
    cols_map["dow"] = np.repeat(dates[j:j + HORIZON].dayofweek.to_numpy(dtype=np.float32), n_id)
    cols_map["profile"] = ((P_cal[ids] - ref[ids, None]) / typ[ids, None]).T.ravel()
    cols_map["agree"] = C_cal[ids].T.ravel()
    for col in TSF_COLS:
        cols_map[col] = np.tile(auto_df[col].to_numpy(dtype=np.float32), HORIZON)

    X_f32 = np.column_stack([cols_map[f] for f in ALL_VOL_FEATS]).astype(np.float32)
    acct_i32 = np.tile(ids.astype(np.int32), HORIZON)
    hor_i16 = np.repeat(np.arange(HORIZON, dtype=np.int16), n_id)
    A_target = B[acct_i32, j + hor_i16]
    y_f32 = ((A_target - ref[acct_i32]) / typ[acct_i32]).astype(np.float32)
    w_f32 = np.minimum(typ[acct_i32] / (np.abs(A_target) + MAPE_OFFSET), WEIGHT_CAP).astype(np.float32)
    valid = np.isfinite(A_target) & np.isfinite(cols_map["last"])
    return {"X": X_f32, "y": y_f32, "w": w_f32, "acct": acct_i32, "hor": hor_i16,
            "valid": valid, "ref": ref, "typ": typ}


vol_cache = {j: build_vol_origin_cache(j) for j in needed_cuts}


def zero_small(F, T, c):
    typ = np.maximum(np.nanmedian(np.abs(T[:, -90:]), 1), EPS)
    return np.where(np.abs(F) < c * typ[:, None], 0.0, F)


def gbm_vol_cached(e, mask, feature_cols, step=15):
    c_idx = [VOL_FEAT_IDX[c] for c in feature_cols]
    Xs, ys, ws = [], [], []
    for j in range(365, e - HORIZON + 1, step):
        cj = vol_cache[j]
        sel = mask[cj["acct"]] & cj["valid"]
        if sel.any():
            Xs.append(cj["X"][sel][:, c_idx])
            ys.append(cj["y"][sel])
            ws.append(cj["w"][sel])
    mod = lgb.LGBMRegressor(**GBM_PARAMS).fit(np.vstack(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    ce = vol_cache[e]
    p_sel = mask[ce["acct"]]
    ac = ce["acct"][p_sel]
    pred = mod.predict(ce["X"][p_sel][:, c_idx]) * ce["typ"][ac] + ce["ref"][ac]
    out = np.full((N_ACC, HORIZON), np.nan)
    out[ac, ce["hor"][p_sel]] = pred
    return out, mod


def eval_vol_variant(feature_cols):
    raw_fc, zero_fc = {}, {}
    last_mod = None
    for o in TUNING:
        e = cut[o]
        m = vo_masks[o]
        F_in, _ = gbm_vol_cached(e - HORIZON, m, feature_cols)
        A_in = B[:, e - HORIZON:e]
        scored = {c: evaluate(A_in[m], zero_small(F_in, B[:, :e - HORIZON], c)[m]) for c in ZERO_GRID}
        allowed = [c for c in ZERO_GRID if scored[c]["median per-account MAPE"] <= 1.10 * scored[0.0]["median per-account MAPE"]]
        c_best = min(allowed, key=lambda c: scored[c]["MAPE (official)"])
        Fe, mod = gbm_vol_cached(e, m, feature_cols)
        raw_fc[o] = Fe
        zero_fc[o] = zero_small(Fe, B[:, :e], c_best)
        if o == TUNING[-1]:
            last_mod = mod
    return raw_fc, zero_fc, last_mod


base_raw, base_zero, _ = eval_vol_variant(BASE_FEATURES)
tsf_raw, tsf_zero, tsf_last_mod = eval_vol_variant(ALL_VOL_FEATS)

splits_tsf = tsf_last_mod.booster_.feature_importance(importance_type="split")
tsf_split_share = float(splits_tsf[len(BASE_FEATURES):].sum() / max(splits_tsf.sum(), 1))
print(f"Auto-TS share of LightGBM splits (2022-11-01): {tsf_split_share:.1%}", flush=True)


def vol_sums(vo_fc):
    all_s, vo_s = {}, {}
    for o in TUNING:
        m = vo_masks[o]
        F_all = np.where(m[:, None], vo_fc[o], near_ref_fc[o])
        all_s[o] = account_sums(actual[o], F_all, naive[o])
        vo_s[o] = account_sums(actual[o], vo_fc[o], naive[o])
    return all_s, vo_s


b_raw_all, b_raw_vo = vol_sums(base_raw)
b_zer_all, b_zer_vo = vol_sums(base_zero)
t_raw_all, t_raw_vo = vol_sums(tsf_raw)
t_zer_all, t_zer_vo = vol_sums(tsf_zero)

tsf_dec_rows = [
    decide("GBM + auto_ts (raw) vs base (raw)", t_raw_all, b_raw_all, scope="all accounts"),
    decide("GBM + auto_ts (raw) vs base (raw)", t_raw_vo, b_raw_vo, masks=vo_masks, scope="volatile positive"),
    decide("GBM + auto_ts (zeroed) vs base (zeroed)", t_zer_all, b_zer_all, scope="all accounts"),
    decide("GBM + auto_ts (zeroed) vs base (zeroed)", t_zer_vo, b_zer_vo, masks=vo_masks, scope="volatile positive"),
]
tsf_dec_df = pd.DataFrame(tsf_dec_rows)
tsf_dec_df["auto_ts_split_share"] = round(tsf_split_share, 3)
save_result(tsf_dec_df, "03_t23_tsfresh_decisions",
            "T23 re-test of automatic tsfresh-style features on volatile LightGBM with EUR 1 offset", index=False)
print("\n=== T23 Part B: Auto-TS (tsfresh-style) Features vs Base LightGBM ===")
print(tsf_dec_df.set_index(["scope", "candidate"]).T.round(3).to_string())


# %% [markdown]
# ## 4. Part C · Audit of the `dormant` segment
#
# In Sprint 2, `medium-dataset.csv` had zero accounts below the `activity < 5%` cutoff over 365 days, so the rule
# "forecast last balance for dormant accounts" could not be evaluated empirically. Here we audit activity across
# thresholds `0.05, 0.10, 0.15, 0.20` over all four tuning folds and check whether sparse accounts behave differently
# from `near_aligned` once any appear.

# %%
dormant_rows = []
for thr in (0.05, 0.10, 0.15, 0.20):
    tot_acc_folds = 0
    last_list, aln_list, nv_list, act_list = [], [], [], []
    for o in TUNING:
        e = cut[o]
        R = B[:, max(0, e - 365):e]
        dR = np.diff(R, axis=1)
        valid = ~np.isnan(dR)
        activity = np.sum((dR != 0) & valid, 1) / np.maximum(valid.sum(1), 1)
        dm = activity < thr
        cnt = int(dm.sum())
        tot_acc_folds += cnt
        if cnt > 0:
            act_list.append(actual[o][dm])
            last_list.append(naive[o][dm])
            aln_list.append(near_ref_fc[o][dm])
    if tot_acc_folds > 0:
        A_d = np.vstack(act_list)
        L_d = np.vstack(last_list)
        P_d = np.vstack(aln_list)
        ev_l = evaluate(A_d, L_d, L_d)
        ev_p = evaluate(A_d, P_d, L_d)
        row = {
            "activity_threshold": thr, "account_folds": tot_acc_folds,
            "last_official_MAPE": round(ev_l["MAPE (official)"], 2),
            "aligned_profile_official_MAPE": round(ev_p["MAPE (official)"], 2),
            "last_median_MAPE": round(ev_l["median per-account MAPE"], 2),
            "aligned_profile_median_MAPE": round(ev_p["median per-account MAPE"], 2),
            "last_MAE_EUR": round(ev_l["MAE (EUR)"], 2),
            "aligned_profile_MAE_EUR": round(ev_p["MAE (EUR)"], 2),
        }
    else:
        row = {
            "activity_threshold": thr, "account_folds": 0,
            "last_official_MAPE": np.nan, "aligned_profile_official_MAPE": np.nan,
            "last_median_MAPE": np.nan, "aligned_profile_median_MAPE": np.nan,
            "last_MAE_EUR": np.nan, "aligned_profile_MAE_EUR": np.nan,
        }
    dormant_rows.append(row)

dormant_df = pd.DataFrame(dormant_rows)
save_result(dormant_df, "03_t23_dormant_audit",
            "T23 dormant segment count and last-balance vs aligned-profile accuracy by activity threshold", index=False)
print("\n=== T23 Part C: Dormant Segment Audit (4 tuning folds combined) ===")
print(dormant_df.to_string(index=False))

# %% [markdown]
# ## 5. Visual summary

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))

nz_plot = two_step_df[two_step_df["scope"] == "near-zero / overdraft"].copy()
y0 = np.arange(len(nz_plot))
d0 = nz_plot["MAPE (official): difference"].to_numpy()
lo0 = d0 - nz_plot["official MAPE: ci95 low"].to_numpy()
hi0 = nz_plot["official MAPE: ci95 high"].to_numpy() - d0
axes[0].axvline(0.0, color="black", ls="--", lw=1)
axes[0].errorbar(d0, y0, xerr=[lo0, hi0], fmt="none", ecolor="#555555", elinewidth=1.3, capsize=3)
axes[0].scatter(d0, y0, c=["#2ca02c" if a else "#d62728" for a in nz_plot["accepted (rule 12)"]], s=55, zorder=3)
axes[0].set_yticks(y0)
axes[0].set_yticklabels(nz_plot["candidate"])
axes[0].invert_yaxis()
axes[0].set(title="T23 Part A: Two-step vs near_aligned (near-zero, 95% CI)", xlabel="official MAPE diff (p.p.)")
axes[0].grid(axis="x", alpha=0.25)

y1 = np.arange(len(tsf_dec_df))
d1 = tsf_dec_df["MAPE (official): difference"].to_numpy()
lo1 = d1 - tsf_dec_df["official MAPE: ci95 low"].to_numpy()
hi1 = tsf_dec_df["official MAPE: ci95 high"].to_numpy() - d1
axes[1].axvline(0.0, color="black", ls="--", lw=1)
axes[1].errorbar(d1, y1, xerr=[lo1, hi1], fmt="none", ecolor="#555555", elinewidth=1.3, capsize=3)
axes[1].scatter(d1, y1, c=["#2ca02c" if a else "#d62728" for a in tsf_dec_df["accepted (rule 12)"]], s=55, zorder=3)
axes[1].set_yticks(y1)
axes[1].set_yticklabels([f"{r.scope}: {r.candidate}" for r in tsf_dec_df.itertuples()])
axes[1].invert_yaxis()
axes[1].set(title="T23 Part B: Auto-TS (tsfresh-style) vs base GBM (95% CI)", xlabel="official MAPE diff (p.p.)")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
save_figure(fig, "03_s7_t23_sprint2_rechecks")
plt.close(fig)

# %% [markdown]
# **Findings on `medium-dataset.csv` (`500` accounts, four tuning folds under the `€1` MAPE offset and Rule 12):**
#
# 1. **Part A — Two-step near-zero (`6` configurations vs `near_aligned`):** Every combination of sign-confidence
#    margin (`m in {0.00, 0.15, 0.25}`) and magnitude estimator (`wmed90` vs `lgb_size`) loses in `0 of 4` tuning folds
#    on official MAPE (`+1.687` to `+73.595 p.p.` overall; `+4.176` to `+184.333 p.p.` in `near-zero / overdraft`).
#    Although `wmed90` reduces MAE (`-€49.7` overall / `-€121.7` in near-zero at `m = 0.25`) and `|actual| >= €100`
#    MAPE (`-4.90 p.p.`), the Sprint 2 rejection is decisively confirmed under Rule 12.
# 2. **Part B — Automatic `tsfresh`-style features on volatile LightGBM:** Mirroring Sprint 2, automatic features take
#    `50.7%` of tree splits (`2022-11-01`), yet fail Rule 12 under the `€1` offset: with small-forecast zeroing, the
#    official MAPE difference is small and uncertain (`-0.139 p.p.` overall, `95% CI [-0.821, +0.532]`, `3/4` folds;
#    `-0.427 p.p.` volatile, `CI [-2.717, +1.615]`), while median per-account MAPE (`+0.116 p.p.` overall, `+0.986 p.p.`
#    volatile) and MAE (`+€17.26` overall, `+€51.63` volatile) both worsen. The `raw` comparison likewise fails (`2/4`
#    folds, median `+0.022 p.p.`). Hand-crafted features stay.
# 3. **Part C — `dormant` segment:** Under `activity < 5%`, `medium-dataset.csv` contains `0` dormant `(account, fold)`
#    observations across all four tuning folds (and only `3`, `4`, and `7` account-folds when relaxing to `< 10%`,
#    `< 15%`, and `< 20%`). `medium` is too sparse for statistical testing on this rule; `last balance` stays on
#    logic and should only be verified if dormant accounts appear in the 10,000-account dataset.

# %%
print(f"\nFinished in {time.perf_counter() - t_start:.1f}s. Registered outputs:")
print(pd.DataFrame(saved_files).to_string(index=False))
