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
# # Sprint 3 draft · Large discretionary purchases & suspicious-activity typologies (T7 & T8)
#
# Draft for section 5 of notebook 03. It runs from the CSV of balances alone, like every notebook of the project,
# and completes the Phase 2 descriptive anomaly diagnostics in two parts: measuring how often each account makes
# large discretionary outflows outside its predicted paydays (T10) and recurring debits (T12) (**T7**), and auditing
# which suspicious-activity typologies from the project brief are actually observable in daily closing balances before
# scanning concrete cases (**T8**). Cuts stop at `2022-11-01` and `2022-12-01` so the final 30-day block
# (`2022-12-02` onwards) remains untouched.

# %% [markdown]
# ## 0. Setup

# %%
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (14, 5)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while developing; medium-dataset.csv for final results
HORIZON = 30
NEAR_ZERO = 100.0
MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
RANDOM_STATE = 42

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
# ## 1. Data, calendar realignment, and causal T10/T12 exclusion helpers
#
# Both T7 and T8 depend on separating unexpected events from each account's normal monthly rhythm. We realign the
# calendar exactly as in Sprint 1, compute the last tuning cut (`2022-11-01`) and pre-reserved cut (`2022-12-01`), and
# rebuild the causal T10 payday detector and T12 `Seed & Recover` recurring-debit detector (plus Layer-3 outflow
# anchors) directly from the balance matrix.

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
account_ids = bal.index.to_numpy()
N_ACC, N_DAYS = B.shape
dB = np.diff(B, axis=1, prepend=np.nan)

last_day = dates.max()
origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
col_index = {d: i for i, d in enumerate(dates)}
cut = {o: col_index[o] + 1 for o in origins}
cut_nov_date = origins[-2]          # 2022-11-01
cut_dec_date = origins[-1]          # 2022-12-01 (still strictly before the 2022-12-02 reserved fold)
e_nov = cut[cut_nov_date]
e_dec = cut[cut_dec_date]
print(f"{N_ACC} accounts, {N_DAYS} days ({dates.min().date()} to {dates.max().date()}); "
      f"cuts at {cut_nov_date.date()} (col {e_nov}) and {cut_dec_date.date()} (col {e_dec})")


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


# ---- Causal T10 (payday) and T12 (Seed & Recover recurring debits) -----------
anchor_keys = (
    [("bday_end", b) for b in (0, -1, -2)]
    + [("bday_start", b) for b in (1, 2, 3)]
    + [("dom_next", k) for k in range(1, 31)]
    + [("dom_prev", k) for k in range(1, 31)]
)
all_p = dates.to_period("M")
u_months = all_p.unique()
m_to_mi = {m: mi for mi, m in enumerate(u_months)}

b_hist = dates[dates.dayofweek < 5]
p_hist = b_hist.to_period("M")
b_end_hist = pd.Series(-(pd.Series(np.arange(len(b_hist)), index=b_hist).groupby(p_hist).rank(ascending=False).to_numpy() - 1), index=b_hist)
b_sta_hist = pd.Series(pd.Series(np.arange(len(b_hist)), index=b_hist).groupby(p_hist).rank(ascending=True).to_numpy(), index=b_hist)

anchor_ts_by_month = {}
anchor_col_hist = np.full((len(anchor_keys), len(u_months)), -1, dtype=int)
for mi, m in enumerate(u_months):
    d0, d1 = m.to_timestamp(how="start"), m.to_timestamp(how="end")
    dim = d1.day
    sub_e, sub_s = b_end_hist.loc[d0:d1], b_sta_hist.loc[d0:d1]
    rec_m = {}
    for b in (0, -1, -2):
        rec_m[("bday_end", b)] = sub_e.index[sub_e == b][0]
    for b in (1, 2, 3):
        rec_m[("bday_start", b)] = sub_s.index[sub_s == b][0]
    for k in range(1, 31):
        dk = pd.Timestamp(year=m.year, month=m.month, day=min(k, dim))
        dn = dk
        while dn.dayofweek >= 5:
            dn += pd.Timedelta(days=1)
        rec_m[("dom_next", k)] = dn
        dp = dk
        while dp.dayofweek >= 5:
            dp -= pd.Timedelta(days=1)
        rec_m[("dom_prev", k)] = dp
    anchor_ts_by_month[m] = rec_m
    for ai, ak in enumerate(anchor_keys):
        anchor_col_hist[ai, mi] = col_index.get(rec_m[ak], -1)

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
for mi in range(len(u_months)):
    for ai in range(len(anchor_keys)):
        j = anchor_col_hist[ai, mi]
        if j >= 0:
            top_ex[:, ai, mi] = top_in_mask[:, j]
            top_t1[:, ai, mi] = top_in_mask[:, max(0, j - 1):min(N_DAYS, j + 2)].any(1)

tie_bonus = np.array([{"bday_end": 4, "dom_next": 3, "bday_start": 2, "dom_prev": 1}[k[0]] * 1e-6 for k in anchor_keys])


def anchor_ids_at(end_idx):
    end_ts = dates[end_idx - 1]
    cm = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
    oc = month_obs[:, cm].sum(1)
    denom = np.maximum(oc, 1)[:, None]
    s1 = top_t1[:, :, cm].sum(2) / denom
    se = top_ex[:, :, cm].sum(2) / denom
    bi = np.argmax(s1 + 1e-3 * se + tie_bonus[None, :], axis=1)
    ok = (oc >= 6) & (s1[np.arange(N_ACC), bi] >= PAYDAY_MIN_SHARE)
    return np.where(ok, bi, -1)


def _candidate_anchor_indices(dom_med, dom_std):
    if np.isnan(dom_std) or dom_std > 3.5:
        return list(range(len(anchor_keys)))
    k0 = int(np.round(dom_med))
    cands = []
    for idx_a, (at, av) in enumerate(anchor_keys):
        if at.startswith("dom_"):
            dist = min(abs(av - k0), 30 - abs(av - k0))
            if dist <= 2 or (k0 == 31 and av in (1, 2, 29, 30)):
                cands.append(idx_a)
        elif at == "bday_end" and (k0 >= 26 or k0 <= 2):
            cands.append(idx_a)
        elif at == "bday_start" and k0 <= 5:
            cands.append(idx_a)
    return cands


def detect_recurring_debits(end_date, min_seed=3, min_total=6, amt_tol=0.03, max_bg_daily=0.15, min_lift=3.0):
    """Vectorised T12 Seed & Recover detector using only data strictly <= `end_date`."""
    end_ts = pd.Timestamp(end_date)
    sel = dates <= end_ts
    D_c, dates_c = dB[:, sel], dates[sel]
    n_days_c = len(dates_c)
    complete_m = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
    m_idx_c = np.flatnonzero(complete_m)
    if len(m_idx_c) < min_total:
        return pd.DataFrame(columns=["acc_i", "ACCOUNT_ID", "amt", "anchor_id", "tot_m"])

    acols = anchor_col_hist[:, m_idx_c]
    offsets = np.array([-1, 0, 1])[None, None, :]
    win_cols = acols[:, :, None] + offsets
    win_valid = (acols[:, :, None] >= 0) & (win_cols >= 0) & (win_cols < n_days_c)
    win_cols_safe = np.where(win_valid, win_cols, 0)
    is_bday_c = dates_c.dayofweek < 5

    nz = np.isfinite(D_c) & (D_c <= -MIN_INFLOW_EUR)
    ai, ti = np.nonzero(nz)
    tx = pd.DataFrame({"acc_i": ai, "col": ti, "date": dates_c[ti], "amt": np.round(D_c[nz], 2)})
    tx["mi"] = [m_to_mi[m] for m in tx["date"].dt.to_period("M")]
    tx["dom"] = tx["date"].dt.day
    tx = tx.sort_values(["acc_i", "amt"]).reset_index(drop=True)
    new_grp = (tx["acc_i"] != tx["acc_i"].shift(1)) | ((tx["amt"] - tx["amt"].shift(1)).abs() > amt_tol)
    tx["grp"] = new_grp.cumsum()

    cand = tx.groupby(["acc_i", "grp"]).agg(
        amt_med=("amt", "median"), exact_months=("mi", "nunique"),
        last_exact=("date", "max"), dom_med=("dom", "median"), dom_std=("dom", "std"),
    ).reset_index()

    recent_exact_cut = end_ts - pd.Timedelta(days=240)
    recent_any_cut = end_ts - pd.Timedelta(days=120)
    seeds = cand[(cand.exact_months >= min_seed) & (cand.last_exact >= recent_exact_cut)]
    grp_cols = {g: arr for g, arr in tx.groupby("grp")["col"].apply(np.asarray).items()}
    grp_mis = {g: arr for g, arr in tx.groupby("grp")["mi"].apply(np.asarray).items()}

    rows = []
    mi_to_pos = {mi: pos for pos, mi in enumerate(m_idx_c)}
    for r in seeds.itertuples():
        cand_ais = _candidate_anchor_indices(r.dom_med, r.dom_std)
        if not cand_ais:
            continue
        ex_cols, ex_mis = grp_cols[r.grp], grp_mis[r.grp]
        row_D = D_c[r.acc_i]
        W_vals = row_D[win_cols_safe[cand_ais]]
        W_hit = win_valid[cand_ais] & np.isfinite(W_vals) & (W_vals <= r.amt_med + 0.05)
        mix_any_m = W_hit.any(axis=2)

        best = None
        for k_idx, idx_a in enumerate(cand_ais):
            ex_hits_pos, last_ex_col = set(), -1
            for ec, emi in zip(ex_cols, ex_mis):
                ac = anchor_col_hist[idx_a, emi]
                if ac >= 0 and abs(ec - ac) <= 1 and emi in mi_to_pos:
                    ex_hits_pos.add(mi_to_pos[emi])
                    if ec > last_ex_col:
                        last_ex_col = int(ec)
            if len(ex_hits_pos) < min_seed:
                continue
            mix_mask = mix_any_m[k_idx].copy()
            if ex_hits_pos:
                mix_mask[list(ex_hits_pos)] = False
            mix_cnt = int(mix_mask.sum())
            tot = len(ex_hits_pos) + mix_cnt
            key = (tot, len(ex_hits_pos))
            if best is None or key > best[0]:
                last_mix_col = int(win_cols_safe[idx_a, mix_mask][W_hit[k_idx, mix_mask]].max()) if mix_cnt > 0 else -1
                best = (key, idx_a, len(ex_hits_pos), mix_cnt, max(last_ex_col, last_mix_col))

        if best is None:
            continue
        _, best_ai, ex_cnt, mix_cnt, last_hc = best
        tot = ex_cnt + mix_cnt
        if tot < min_total or last_hc < 0 or dates_c[last_hc] < recent_any_cut:
            continue

        win_mask = np.zeros(n_days_c, dtype=bool)
        win_mask[win_cols_safe[best_ai][win_valid[best_ai]]] = True
        bg_mask = (~win_mask) & is_bday_c & np.isfinite(row_D)
        bg_daily = float((row_D[bg_mask] <= r.amt_med + 0.05).mean()) if bg_mask.any() else 1.0
        bg_win = 1.0 - (1.0 - bg_daily) ** 2.14
        obs_m_acc = max(int(month_obs[r.acc_i, complete_m].sum()), 1)
        anc_rate = tot / obs_m_acc
        lift = anc_rate / max(bg_win, 0.01)
        if bg_daily <= max_bg_daily and lift >= min_lift and anc_rate >= 0.45:
            rows.append({"acc_i": r.acc_i, "ACCOUNT_ID": int(account_ids[r.acc_i]),
                         "amt": round(float(r.amt_med), 2), "anchor_id": int(best_ai), "tot_m": tot})
    return pd.DataFrame(rows)


def detect_outflow_anchors(end_date, min_share=0.60, min_months=6):
    """Causal T12 Layer-3 recurring outflow anchor (largest monthly outflow <= -5 EUR & < -10% typical)."""
    end_ts = pd.Timestamp(end_date)
    sel = dates <= end_ts
    D_c, B_c, dates_c = dB[:, sel], B[:, sel], dates[sel]
    typ_c = np.maximum(np.nanmedian(np.abs(B_c), axis=1, keepdims=True), 1.0)
    rel_c = D_c / typ_c
    p_c = dates_c.to_period("M")
    complete_m = np.array([m.to_timestamp(how="end") <= end_ts for m in u_months])
    m_sel = u_months[complete_m]
    n_days_c = len(dates_c)

    top_out = np.zeros(D_c.shape, dtype=bool)
    for m in m_sel:
        cols = np.flatnonzero(p_c == m)
        sub = np.where((D_c[:, cols] <= -MIN_INFLOW_EUR) & (rel_c[:, cols] < -0.10), -D_c[:, cols], -np.inf)
        best_c = np.argmax(sub, axis=1)
        ok = np.max(sub, axis=1) > 0
        ri = np.flatnonzero(ok)
        top_out[ri, cols[best_c[ri]]] = True

    obs_cnt = month_obs[:, complete_m].sum(1)
    denom = np.maximum(obs_cnt, 1)[:, None]
    s_tol1 = np.zeros((N_ACC, len(anchor_keys)))
    s_exact = np.zeros_like(s_tol1)
    for ai in range(len(anchor_keys)):
        h1_cnt, he_cnt = np.zeros(N_ACC), np.zeros(N_ACC)
        for mi in np.flatnonzero(complete_m):
            j = anchor_col_hist[ai, mi]
            if 0 <= j < n_days_c:
                he_cnt += top_out[:, j]
                h1_cnt += top_out[:, max(0, j - 1):min(n_days_c, j + 2)].any(1)
        s_tol1[:, ai] = h1_cnt / denom[:, 0]
        s_exact[:, ai] = he_cnt / denom[:, 0]

    best_i = np.argmax(s_tol1 + 1e-3 * s_exact + tie_bonus[None, :], axis=1)
    best_s1 = s_tol1[np.arange(N_ACC), best_i]
    matched = (obs_cnt >= min_months) & (best_s1 >= min_share)
    return np.where(matched, best_i, -1)


def build_anchor_window_mask(end_idx, anchor_sets_per_acc):
    """Boolean (N_ACC x end_idx) mask True within [-1, +1] of every assigned anchor date strictly < end_idx."""
    mask = np.zeros((N_ACC, end_idx), dtype=bool)
    # Precompute 1D binary masks per anchor index for fast bitwise OR
    anc_masks = {}
    for i, anc_set in enumerate(anchor_sets_per_acc):
        for ai in anc_set:
            if ai < 0:
                continue
            if ai not in anc_masks:
                m1 = np.zeros(end_idx, dtype=bool)
                for col in anchor_col_hist[ai]:
                    if 0 <= col < end_idx:
                        m1[max(0, col - 1):min(end_idx, col + 2)] = True
                anc_masks[ai] = m1
            mask[i] |= anc_masks[ai]
    return mask


# %% [markdown]
# ## 2. Task 7: Propensity for large discretionary purchases
#
# In daily net balances, a salary or rent debit repeating on the same monthly anchor is predictable calendar
# structure, whereas an unusually large discretionary purchase arrives on an irregular date and creates unpredictable
# forecast error. Following T7 of the work plan, we examine the observed history up to `2022-11-01`, compute each
# account's 99th-percentile outflow threshold (with a materiality floor of `max(€100, 25% of typical balance)`), exclude
# all `±1 day` windows around the account's T10 payday anchor and T12 recurring debits, and measure the remaining
# annual rate alongside a 95th-percentile sensitivity check.

# %%
aids_nov = anchor_ids_at(e_nov)
rec_df_nov = detect_recurring_debits(cut_nov_date)
l3_out_nov = detect_outflow_anchors(cut_nov_date)
seg_nov = segments(B[:, :e_nov])

pd_sets_nov = [{int(aid)} if aid >= 0 else set() for aid in aids_nov]
payday_mask_nov = build_anchor_window_mask(e_nov, pd_sets_nov)

rec_sets_nov = [set() for _ in range(N_ACC)]
for r in rec_df_nov.itertuples():
    rec_sets_nov[int(r.acc_i)].add(int(r.anchor_id))
for i, ai in enumerate(l3_out_nov):
    if ai >= 0:
        rec_sets_nov[i].add(int(ai))
rec_mask_nov = build_anchor_window_mask(e_nov, rec_sets_nov)
excl_t10_t12 = payday_mask_nov | rec_mask_nov

T_nov = B[:, :e_nov]
dT_nov = dB[:, :e_nov]
typ_nov = np.maximum(np.nanmedian(np.abs(T_nov), axis=1), 1.0)
mat_floor = np.maximum(100.0, 0.25 * typ_nov)

t7_rows = []
for i in range(N_ACC):
    obs_days = int(np.isfinite(T_nov[i]).sum())
    yrs = max(obs_days / 365.0, 0.25)
    out_i = np.where(np.isfinite(dT_nov[i]) & (dT_nov[i] < 0), -dT_nov[i], np.nan)
    valid_out = out_i[np.isfinite(out_i)]
    if len(valid_out) >= 10:
        p99 = float(np.percentile(valid_out, 99))
        p95 = float(np.percentile(valid_out, 95))
    else:
        p99 = np.nan
        p95 = np.nan

    fl = mat_floor[i]
    if np.isfinite(p99):
        raw99 = np.isfinite(out_i) & (out_i > p99) & (out_i >= fl)
        disc99 = raw99 & (~excl_t10_t12[i])
        disc95 = np.isfinite(out_i) & (out_i > p95) & (out_i >= fl) & (~excl_t10_t12[i])
        n_raw99 = int(raw99.sum())
        n_disc99 = int(disc99.sum())
        n_disc95 = int(disc95.sum())
        filt_cnt = n_raw99 - n_disc99
        filt_share = float(filt_cnt / n_raw99) if n_raw99 > 0 else np.nan
        med_sz = float(np.median(out_i[disc99])) if n_disc99 > 0 else np.nan
        max_sz = float(np.max(out_i[disc99])) if n_disc99 > 0 else np.nan
    else:
        n_raw99 = n_disc99 = n_disc95 = filt_cnt = 0
        filt_share = med_sz = max_sz = np.nan

    t7_rows.append({
        "ACCOUNT_ID": int(account_ids[i]),
        "segment": seg_nov[i],
        "has_payday": bool(aids_nov[i] >= 0),
        "has_recurring_debit": bool(len(rec_sets_nov[i]) > 0),
        "obs_years": round(yrs, 3),
        "p99_outflow_thr_eur": round(p99, 2) if np.isfinite(p99) else np.nan,
        "material_floor_eur": round(float(fl), 2),
        "n_p99_raw": n_raw99,
        "n_p99_disc": n_disc99,
        "n_filtered_t10_t12": filt_cnt,
        "share_filtered_t10_t12": round(filt_share, 3) if np.isfinite(filt_share) else np.nan,
        "rate_p99_raw_yr": round(n_raw99 / yrs, 3),
        "rate_p99_disc_yr": round(n_disc99 / yrs, 3),
        "rate_p95_disc_yr": round(n_disc95 / yrs, 3),
        "median_disc_p99_eur": round(med_sz, 2) if np.isfinite(med_sz) else np.nan,
        "max_disc_p99_eur": round(max_sz, 2) if np.isfinite(max_sz) else np.nan,
    })

t7_df = pd.DataFrame(t7_rows).set_index("ACCOUNT_ID")
save_result(t7_df, "03_t7_large_purchases_per_account",
            "T7 per-account propensity for large discretionary outflows (>p99 and material floor) outside T10/T12 windows")

q_levels = [0.25, 0.50, 0.75, 0.90, 0.95]
q_rows = []
for col in ("rate_p99_raw_yr", "rate_p99_disc_yr", "rate_p95_disc_yr", "median_disc_p99_eur"):
    s_col = t7_df[col].dropna()
    row = {"metric": col, "scope": "all accounts", "n": int(len(s_col))}
    for ql in q_levels:
        row[f"p{int(ql * 100)}"] = round(float(s_col.quantile(ql)), 3) if len(s_col) else np.nan
    row["max"] = round(float(s_col.max()), 3) if len(s_col) else np.nan
    q_rows.append(row)

for seg_name, grp_df in t7_df.groupby("segment"):
    s_col = grp_df["rate_p99_disc_yr"].dropna()
    row = {"metric": "rate_p99_disc_yr", "scope": f"segment: {seg_name}", "n": int(len(s_col))}
    for ql in q_levels:
        row[f"p{int(ql * 100)}"] = round(float(s_col.quantile(ql)), 3) if len(s_col) else np.nan
    row["max"] = round(float(s_col.max()), 3) if len(s_col) else np.nan
    q_rows.append(row)

t7_summary = pd.DataFrame(q_rows)
save_result(t7_summary, "03_t7_large_purchases_summary",
            "T7 quantile summary of large discretionary purchase rates across book and by Sprint 1 segment", index=False)

print("\n=== T7 Large Discretionary Outflow Summary (cut 2022-11-01) ===")
print(t7_summary.to_string(index=False))
n_with_disc = int((t7_df["n_p99_disc"] > 0).sum())
n_filt_any = int((t7_df["n_filtered_t10_t12"] > 0).sum())
print(f"Accounts with >=1 discretionary p99 outflow: {n_with_disc}/{N_ACC} ({n_with_disc / N_ACC:.1%}) | "
      f"Accounts where T10/T12 filtered >=1 p99 outflow: {n_filt_any}/{N_ACC}")

# %% [markdown]
# ## 3. Task 8: Typology observability audit and balance-level scan
#
# ### 3.1 Which typologies can be observed from daily balances alone?
#
# Before running any rule, we audit all 14 typologies listed in the project brief and classify which signatures can
# be scanned directly in daily balances, which have only partial proxies, and which fundamentally require
# transaction-level metadata (counterparties, channels, timestamps, or customer income registries).

# %%
observability = pd.DataFrame([
    ("account draining", "Directly scannable", "Sharp multi-day drop leaving <=10% of trailing balance (or <0) followed by sustained inactivity or reduced activity (also crosses with T2)"),
    ("pass-through / money mules", "Directly scannable", "Off-payday large inflow followed within 1–5 days by an equivalent outflow returning near pre-inflow balance or draining the account"),
    ("reactivated dormant accounts", "Directly scannable", "Long flat stretch (>=90 zero-change days) followed by renewed multi-day activity or a material balance jump"),
    ("unexplained inflows", "Directly scannable (proxy)", "Large inflows outside detected T10 payday anchors and July/December bonus months (cannot confirm lawful source without origin metadata)"),
    ("weekend movements", "Directly scannable", "Non-zero balance changes on Saturdays/Sundays after Sprint 1 calendar realignment"),
    ("change of pattern", "Directly scannable", "Persistent level or variance regime break (PELT change points in section 4 / T1–T2)"),
    ("bust-out", "Partial proxy only", "Sustained deep overdraft without recovery; balances show deep negative streaks, not credit-limit abuse or external defaults"),
    ("structuring", "Partial proxy only", "Repeated off-payday inflows just under €10k (€9,000–€9,999) or round €100 multiples; multiple same-day deposits cancel in net daily balance"),
    ("fabricated amounts", "Not observable cleanly", "Benford/cent forensics in Sprint 1 D1 found natural digits; per-account fabrication requires individual transaction lines"),
    ("transfers and cycles between accounts", "Not observable cleanly", "Sprint 1 D5 permutation test showed exact daily opposite-sign matches match chance level; multi-account transfers mix in daily nets"),
    ("salami slicing", "Not observable", "Tiny fractional skimming is drowned inside ordinary daily card/ATM net noise"),
    ("funnel accounts", "Not observable", "Many small inflows followed by one wire require gross credit/debit counts and counterparty diversity, not net daily closing balance"),
    ("kiting", "Not observable", "Intra-day cheque float timing across institutions leaves zero trace in end-of-day settled balances"),
    ("pension / payroll fraud", "Not observable", "Age, employer, and beneficiary identity are absent from anonymous balance series"),
], columns=["typology", "observability", "balance_signature_and_limits"])

save_result(observability, "03_t8_typology_observability",
            "T8 audit of all 14 README typologies against what daily closing balances can observe", index=False)
print("\n=== T8 Typology Observability Audit ===")
print(observability[["typology", "observability"]].to_string(index=False))

# %% [markdown]
# ### 3.2 Scanning balance-observable typologies (at `2022-11-01` and `2022-12-01`)
#
# We run seven causal balance rules at both `2022-11-01` and `2022-12-01` (still strictly before the reserved block
# starting `2022-12-02` so November events such as Account `328` can be audited fairly) and run a threshold grid on the
# pass-through rule (`min_eur × max_days`) to check stability.

# %%
def local_daily_scale(T):
    """Per-(account x day) robust scale from rolling median of nonzero |dT|, floored at max(5% typical, €25)."""
    dT = np.diff(T, axis=1, prepend=np.nan)
    abs_d = np.where(dT == 0, np.nan, np.abs(dT))
    loc = pd.DataFrame(abs_d).T.rolling(31, center=True, min_periods=5).median().T.to_numpy()
    acc_med = np.nanmedian(abs_d, axis=1, keepdims=True)
    typ = np.maximum(np.nanmedian(np.abs(T), axis=1, keepdims=True), 1.0)
    return np.maximum(np.maximum(np.where(np.isfinite(loc), loc, acc_med), 0.05 * typ), 25.0)


def scan_passthrough_only(T, dT, typ, scale_mat, pd_mask, min_pt_eur=2500.0, max_pt_days=2, rev_tol=0.35):
    """Fast scan for off-payday pass-through / money-mule round trips inside T (accounts x end_idx)."""
    n_acc, end_idx = T.shape
    pt_episodes = np.zeros(n_acc, dtype=int)
    pt_vol = np.zeros(n_acc, dtype=float)
    pt_records = []
    for i in range(n_acc):
        thr_vec = np.maximum(min_pt_eur, np.maximum(5.0 * scale_mat[i], 0.50 * typ[i]))
        t = 1
        while t < end_idx - 1:
            inf = dT[i, t]
            b_prev = T[i, t - 1]
            if np.isfinite(inf) and np.isfinite(b_prev) and (not pd_mask[i, t]) and (inf >= thr_vec[t]):
                matched_s = None
                for s in range(1, max_pt_days + 1):
                    if t + s >= end_idx:
                        break
                    b_fut = T[i, t + s]
                    if not np.isfinite(b_fut):
                        continue
                    dropped_enough = (T[i, t] - b_fut) >= 0.65 * inf
                    reverted = abs(b_fut - b_prev) <= rev_tol * inf
                    drained_after = (b_fut <= max(0.10 * max(b_prev, 0.0), 0.0)) and (b_prev > 0 or b_fut <= 0)
                    if dropped_enough and (reverted or drained_after):
                        matched_s = s
                        break
                if matched_s is not None:
                    pt_episodes[i] += 1
                    pt_vol[i] += float(inf)
                    pt_records.append({
                        "ACCOUNT_ID": int(account_ids[i]), "typology": "pass_through",
                        "event_date": str(dates[t].date()), "pre_level_eur": round(float(b_prev), 2),
                        "peak_level_eur": round(float(T[i, t]), 2),
                        "post_level_eur": round(float(T[i, t + matched_s]), 2),
                        "inflow_eur": round(float(inf), 2),
                        "net_change_over_win_eur": round(float(T[i, t + matched_s] - b_prev), 2),
                        "days_elapsed": int(matched_s),
                    })
                    t += matched_s + 1
                    continue
            t += 1
    return pt_episodes, pt_vol, pt_records


def scan_typologies_at(end_idx, min_pt_eur=2500.0, max_pt_days=2, rev_tol=0.35):
    """Scan all balance-observable typologies strictly inside B[:, :end_idx]."""
    end_date = dates[end_idx - 1]
    T = B[:, :end_idx]
    dT = dB[:, :end_idx]
    typ = np.maximum(np.nanmedian(np.abs(T), axis=1), 1.0)
    scale_mat = local_daily_scale(T)

    aids = anchor_ids_at(end_idx)
    pd_sets = [{int(aid)} if aid >= 0 else set() for aid in aids]
    pd_mask = build_anchor_window_mask(end_idx, pd_sets)
    extra_m = np.asarray(dates[:end_idx].month.isin([7, 12]), dtype=bool)
    is_wknd = (dates[:end_idx].dayofweek >= 5)

    # 1. Drained and stopped
    drained_flag = np.zeros(N_ACC, dtype=bool)
    drained_prov = np.zeros(N_ACC, dtype=bool)
    drained_records = []
    for i in range(N_ACC):
        nz_moves = np.abs(dT[i][np.isfinite(dT[i]) & (dT[i] != 0)])
        norm_mv = float(np.median(nz_moves)) if len(nz_moves) else 10.0
        best_ev = None
        # Scan left-to-right for material 1-3 day collapses followed by reduced activity
        for t in range(30, end_idx - 3):
            b_prev_win = T[i, t - 30:t]
            if np.isfinite(b_prev_win).sum() < 15:
                continue
            pre_med = float(np.nanmedian(b_prev_win))
            if pre_med < max(500.0, 3.0 * norm_mv):
                continue
            pre_act = float(np.mean(np.abs(dT[i, max(0, t - 90):t]) > 0))
            if pre_act < 0.05:
                continue
            # Check 1-to-3 day drop landing <= 10% of pre_med (or < 0)
            for w in (1, 2, 3):
                t_end = t + w - 1
                if t_end >= end_idx - 3:
                    continue
                b_aft = T[i, t_end]
                if not np.isfinite(b_aft):
                    continue
                if b_aft <= 0.10 * pre_med or b_aft < 0:
                    post_b = T[i, t_end + 1:end_idx]
                    post_d = dT[i, t_end + 1:end_idx]
                    if np.isfinite(post_b).sum() < 3:
                        continue
                    stays_low = float(np.nanmax(post_b)) <= max(0.15 * pre_med, 100.0)
                    post_act = float(np.mean(np.isfinite(post_d) & (np.abs(post_d) > 0)))
                    if stays_low and post_act < 0.50 * pre_act:
                        is_prov = (end_idx - 1 - t_end) <= 30
                        best_ev = {
                            "ACCOUNT_ID": int(account_ids[i]), "typology": "drained_and_stopped",
                            "event_date": str(dates[t_end].date()), "pre_level_eur": round(pre_med, 2),
                            "post_level_eur": round(float(b_aft), 2), "drop_eur": round(float(b_aft - pre_med), 2),
                            "pre_activity": round(pre_act, 3), "post_activity": round(post_act, 3),
                            "provisional_last30d": bool(is_prov), "days_elapsed": int(w),
                        }
                        break
        if best_ev is not None:
            drained_flag[i] = True
            drained_prov[i] = best_ev["provisional_last30d"]
            drained_records.append(best_ev)

    # 2. Pass-through / money-mule signature (off-payday inflow -> outflow back to pre-inflow or drained within 1..max_pt_days)
    pt_episodes, pt_vol, pt_records = scan_passthrough_only(
        T, dT, typ, scale_mat, pd_mask, min_pt_eur=min_pt_eur, max_pt_days=max_pt_days, rev_tol=rev_tol
    )

    # 3. Reactivated dormant accounts (>= 90 zero-change days followed within 30d by >=3 active days or big jump)
    react_flag = np.zeros(N_ACC, dtype=bool)
    for i in range(N_ACC):
        v = np.isfinite(dT[i])
        zero_run = v & (dT[i] == 0)
        padded = np.r_[0, zero_run.astype(int), 0]
        ed = np.flatnonzero(np.diff(padded))
        starts, ends = ed[::2], ed[1::2]
        for st, en in zip(starts, ends):
            if (en - st) >= 90 and en < end_idx - 1:
                fut_d = dT[i, en:min(end_idx, en + 30)]
                act_fut = int(np.sum(np.isfinite(fut_d) & (np.abs(fut_d) > 0)))
                max_mv = float(np.nanmax(np.abs(fut_d))) if np.isfinite(fut_d).any() else 0.0
                if act_fut >= 3 or max_mv >= max(500.0, 3.0 * typ[i]):
                    react_flag[i] = True
                    break

    # 4. Off-payday unexplained large inflows (outside T10 & non-Jul/Dec)
    unexpl_cnt = np.zeros(N_ACC, dtype=int)
    for i in range(N_ACC):
        inf_vals = dT[i][np.isfinite(dT[i]) & (dT[i] > 0)]
        p99_i = float(np.percentile(inf_vals, 99)) if len(inf_vals) >= 10 else np.inf
        thr_u = np.maximum(np.maximum(1000.0, p99_i), 5.0 * scale_mat[i])
        hit_u = np.isfinite(dT[i]) & (~pd_mask[i]) & (~extra_m) & (dT[i] >= thr_u)
        unexpl_cnt[i] = int(hit_u.sum())

    # 5. Weekend movements
    wknd_days = np.sum(np.isfinite(dT[:, is_wknd]) & (dT[:, is_wknd] != 0), axis=1)

    # 6. Bust-out / sustained deep overdraft (>= 15 consecutive days < min(-500, -0.5*typ) and ending <= 0)
    bust_flag = np.zeros(N_ACC, dtype=bool)
    for i in range(N_ACC):
        deep = np.isfinite(T[i]) & (T[i] < min(-500.0, -0.5 * typ[i]))
        padded = np.r_[0, deep.astype(int), 0]
        ed = np.flatnonzero(np.diff(padded))
        max_run = int((ed[1::2] - ed[::2]).max()) if len(ed) else 0
        if max_run >= 15 and np.isfinite(T[i, -1]) and T[i, -1] <= 0:
            bust_flag[i] = True

    # 7. Structuring / round-amount proxy
    round_share = np.zeros(N_ACC, dtype=float)
    near_10k_cnt = np.zeros(N_ACC, dtype=int)
    for i in range(N_ACC):
        nz = dT[i][np.isfinite(dT[i]) & (np.abs(dT[i]) >= 10.0)]
        if len(nz) >= 10:
            cents = np.rint(np.abs(nz) * 100).astype(np.int64)
            round_share[i] = float(np.mean((cents % 10000) == 0))
        near_10k_cnt[i] = int(np.sum(np.isfinite(dT[i]) & (dT[i] >= 9000.0) & (dT[i] <= 9999.99)))
    struct_proxy = (round_share >= 0.20) | (near_10k_cnt >= 2)

    per_acc = pd.DataFrame({
        "ACCOUNT_ID": account_ids.astype(int),
        "drained_stopped": drained_flag,
        "drained_provisional": drained_prov,
        "passthrough_episodes": pt_episodes,
        "passthrough_repeated_2plus": pt_episodes >= 2,
        "passthrough_total_eur": np.round(pt_vol, 2),
        "reactivated_dormant": react_flag,
        "unexplained_inflows_cnt": unexpl_cnt,
        "unexplained_inflows_flag": unexpl_cnt >= 2,
        "weekend_moving_days": wknd_days,
        "weekend_mover": wknd_days > 0,
        "bust_out_overdraft": bust_flag,
        "round_amt_share_100": np.round(round_share, 3),
        "inflows_9k_10k_cnt": near_10k_cnt,
        "structuring_round_proxy": struct_proxy,
    }).set_index("ACCOUNT_ID")

    summary = {
        "cut_date": str(end_date.date()),
        "drained_and_stopped": int(drained_flag.sum()),
        "drained_provisional_last30d": int(drained_prov.sum()),
        "pass_through_1plus": int((pt_episodes >= 1).sum()),
        "pass_through_repeated_2plus": int((pt_episodes >= 2).sum()),
        "reactivated_dormant": int(react_flag.sum()),
        "off_payday_unexplained_inflows_2plus": int((unexpl_cnt >= 2).sum()),
        "weekend_movers": int((wknd_days > 0).sum()),
        "bust_out_overdraft": int(bust_flag.sum()),
        "structuring_round_proxy": int(struct_proxy.sum()),
    }
    cases = pd.DataFrame(drained_records + pt_records)
    return per_acc, summary, cases, (T, dT, typ, scale_mat, pd_mask)


per_nov, sum_nov, cases_nov, _ = scan_typologies_at(e_nov)
per_dec, sum_dec, cases_dec, (T_dec, dT_dec, typ_dec, scale_dec, pd_mask_dec) = scan_typologies_at(e_dec)

t8_summary = pd.DataFrame([sum_nov, sum_dec])
print("\n=== T8 Balance-Observable Typology Counts (Nov vs Dec 2022) ===")
print(t8_summary.to_string(index=False))

# Pass-through sensitivity grid at cut 2022-12-01 (reusing precomputed scale & payday mask)
idx_328 = int(bal.index.get_loc(328)) if 328 in bal.index else None
pt_sens_rows = []
for meur in (500.0, 1000.0, 2500.0, 5000.0):
    for mdays in (2, 3, 5):
        ep_s, _, _ = scan_passthrough_only(T_dec, dT_dec, typ_dec, scale_dec, pd_mask_dec, min_pt_eur=meur, max_pt_days=mdays)
        pt_sens_rows.append({
            "min_inflow_eur": meur, "max_rev_days": mdays,
            "accounts_1plus": int((ep_s >= 1).sum()),
            "accounts_2plus": int((ep_s >= 2).sum()),
            "acct_328_episodes": int(ep_s[idx_328]) if idx_328 is not None else np.nan,
        })
pt_sens_df = pd.DataFrame(pt_sens_rows)
print("\n=== T8 Pass-Through Threshold Sensitivity (cut 2022-12-01) ===")
print(pt_sens_df.to_string(index=False))

save_result(t8_summary, "03_t8_typology_summary",
            "T8 account counts per balance-observable typology at 2022-11-01 and 2022-12-01", index=False)
save_result(per_dec, "03_t8_typology_per_account",
            "T8 per-account typology flags and counts at 2022-12-01 (still strictly before reserved 2022-12-02)")
save_result(pt_sens_df, "03_t8_passthrough_sensitivity",
            "T8 pass-through detection sensitivity across min inflow (EUR) and max reversion days", index=False)

# %% [markdown]
# ### 3.3 Manual inspection of top drained-and-stopped and pass-through cases
#
# Numbers in a typology table only earn trust when concrete account trajectories match their economic description.
# We print the drained-and-stopped events and the highest-volume pass-through episodes up to `2022-12-01`, checking
# accounts `152` and `328` specifically when present.

# %%
dr_cols = ["ACCOUNT_ID", "event_date", "pre_level_eur", "post_level_eur", "drop_eur",
           "pre_activity", "post_activity", "provisional_last30d", "days_elapsed"]
pt_cols = ["ACCOUNT_ID", "event_date", "pre_level_eur", "peak_level_eur", "post_level_eur",
           "inflow_eur", "net_change_over_win_eur", "days_elapsed"]

if len(cases_dec):
    dr_sub = cases_dec[cases_dec.typology == "drained_and_stopped"]
    pt_sub = cases_dec[cases_dec.typology == "pass_through"]
    dr_top = dr_sub.sort_values("pre_level_eur", ascending=False).head(15)[dr_cols] if len(dr_sub) else pd.DataFrame()
    pt_top = pt_sub.sort_values("inflow_eur", ascending=False).head(15)[pt_cols] if len(pt_sub) else pd.DataFrame()
    top_cases = pd.concat([cases_dec[cases_dec.typology == "drained_and_stopped"].sort_values("pre_level_eur", ascending=False).head(15),
                           cases_dec[cases_dec.typology == "pass_through"].sort_values("inflow_eur", ascending=False).head(15)], ignore_index=True)
else:
    dr_top = pt_top = top_cases = pd.DataFrame()

print("\n=== T8 Top Drained-and-Stopped Cases (up to 2022-12-01) ===")
print(dr_top.to_string(index=False) if len(dr_top) else "(none)")
print("\n=== T8 Top Pass-Through Cases (up to 2022-12-01) ===")
print(pt_top.to_string(index=False) if len(pt_top) else "(none)")

for chk_id in (152, 328):
    if chk_id in per_dec.index:
        print(f"\nAccount {chk_id} summary at 2022-12-01: {per_dec.loc[chk_id, ['drained_stopped', 'drained_provisional', 'passthrough_episodes', 'passthrough_total_eur', 'unexplained_inflows_cnt']].to_dict()}")
        if len(cases_dec):
            c_dr = cases_dec[(cases_dec.ACCOUNT_ID == chk_id) & (cases_dec.typology == "drained_and_stopped")]
            c_pt = cases_dec[(cases_dec.ACCOUNT_ID == chk_id) & (cases_dec.typology == "pass_through")]
            if len(c_dr):
                print(c_dr[dr_cols].to_string(index=False))
            if len(c_pt):
                print(c_pt[pt_cols].to_string(index=False))

save_result(top_cases, "03_t8_top_cases_inspection",
            "T8 manual-inspection table of top drained-and-stopped and pass-through cases at 2022-12-01", index=False)

# %% [markdown]
# ## 4. Visual summary of T7 and T8

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

seg_order = ["dormant", "near-zero / overdraft", "stable positive", "volatile positive"]
seg_order = [s for s in seg_order if s in t7_df["segment"].unique()]
med_raw = [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_raw_yr"].median()) for s in seg_order]
p90_raw = [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_raw_yr"].quantile(0.90)) for s in seg_order]
med_disc = [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_disc_yr"].median()) for s in seg_order]
p90_disc = [float(t7_df.loc[t7_df["segment"] == s, "rate_p99_disc_yr"].quantile(0.90)) for s in seg_order]

x = np.arange(len(seg_order))
w = 0.35
axes[0].bar(x - w / 2, p90_raw, width=w, color="#aec7e8", label="Raw >p99 (p90 rate/yr)")
axes[0].bar(x + w / 2, p90_disc, width=w, color="#1f77b4", label="Excl. T10/T12 (p90 rate/yr)")
axes[0].scatter(x - w / 2, med_raw, color="#333333", s=25, zorder=3, label="Median rate/yr")
axes[0].scatter(x + w / 2, med_disc, color="#d62728", s=25, zorder=3, label="Median excl. T10/T12")
axes[0].set_xticks(x)
axes[0].set_xticklabels(seg_order, rotation=12, ha="right")
axes[0].set_ylim(0, max(p90_raw + p90_disc) * 1.32)
axes[0].set(title="T7 Large (>p99) outflow propensity by segment (2022-11-01)", ylabel="events per year")
axes[0].legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left")
axes[0].grid(axis="y", alpha=0.25)

typ_cols = [
    ("drained_and_stopped", "Drained & stopped"),
    ("pass_through_1plus", "Pass-through (>=1, >=€2.5k, <=2d)"),
    ("pass_through_repeated_2plus", "Pass-through (>=2, >=€2.5k, <=2d)"),
    ("reactivated_dormant", "Reactivated dormant (>=90d flat)"),
    ("off_payday_unexplained_inflows_2plus", "Off-payday unexplained inflows (>=2)"),
    ("bust_out_overdraft", "Sustained deep overdraft (>=15d)"),
    ("structuring_round_proxy", "Structuring / round €100 proxy"),
    ("weekend_movers", "Weekend movers"),
]
vals = [sum_dec[k] for k, _ in typ_cols][::-1]
lbls = [lbl for _, lbl in typ_cols][::-1]
axes[1].barh(lbls, vals, color="#4c72b0")
for yi, v in enumerate(vals):
    axes[1].text(v + max(max(vals) * 0.015, 0.2), yi, str(v), va="center", fontsize=9)
axes[1].set_xlim(0, max(max(vals) * 1.15, 5))
axes[1].set(title=f"T8 Balance-observable typology counts (cut {cut_dec_date.date()})", xlabel="accounts")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
save_figure(fig, "03_s5_t7_t8_typologies")
plt.close(fig)

# %% [markdown]
# **Findings on `medium-dataset.csv` (`500` accounts):**
#
# - **T7 (large discretionary outflows up to `2022-11-01`):** Excluding `±1 day` windows around each account's T10
#   payday anchor and T12 recurring debits removes at least one extreme (`> p99`) outflow for `152` accounts
#   (`30.4%`), dropping the median annual rate from `1.409/yr` to `1.057/yr` (`p90 = 1.762/yr`), with `455/500`
#   accounts (`91.0%`) recording at least one discretionary extreme outflow (median size `€1,238.75`, `p90 =
#   €10,563.09`). Rates separate cleanly by segment: `stable positive` has the lowest discretionary propensity
#   (median `0.705/yr`, `p90 = 1.409/yr`), versus `1.070/yr` (`1.762`) for `near-zero / overdraft` and `1.409/yr`
#   (`2.114`) for `volatile positive`.
# - **T8 (typology scan up to `2022-12-01`):** Out of 14 brief typologies, 6 are directly scannable in daily
#   balances, 2 have partial proxies (`bust-out`, `structuring`), and 6 cannot be observed cleanly without
#   transaction-level counterparties or metadata. Under the tightened rules:
#   - `drained_and_stopped`: `3` accounts at `2022-11-01` and `6` at `2022-12-01` (`3` provisional), led by
#     `152` (`2022-08-20`, `€4,778 -> -€7,230`) and `328` (`2022-11-28`, `€133,406 -> -€2.29`, provisional).
#   - `pass_through` (`>= €2,500`, `<= 2` days, off-payday): `70` accounts (`14.0%`) with `>= 1` episode and `17`
#     (`3.4%`) with repeated (`>= 2`) episodes, including `328` twice (`2022-11-15` and `2022-11-24`, `+€101,761.69`
#     each in `1` day), `11` (`+€110,856.34` in `2` days), `398` (`+€98,781.25` in `1` day), and `190` (`+€95,513.19`).
#   - Other balance signatures at `2022-12-01`: `reactivated_dormant` (`6`), `off_payday_unexplained_inflows` (`67`
#     with `>= 2` events), `bust_out_overdraft` (`18`), `structuring_round_proxy` (`11`), and `weekend_movers` (`0`,
#     confirming pure Monday–Friday booking).

# %%
print(f"\nFinished in {time.perf_counter() - t_start:.2f}s. Registered outputs:")
print(pd.DataFrame(saved_files).to_string(index=False))
