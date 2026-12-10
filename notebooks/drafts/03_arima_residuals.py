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
# # Sprint 3 draft · ARIMA residual diagnostics (T13)
#
# Draft for section 7 of notebook 03. It runs from the CSV of balances alone, like every notebook of the project,
# and checks whether ARIMA residuals on `stable positive` accounts behave like Gaussian white noise. Even when a
# point forecast model captures linear autocorrelation, non-normal heavy tails or exact zero-change days invalidate
# normal-theory prediction intervals, which directly shapes how Task 14 (bootstrap / empirical intervals) should be
# built. It is not a deliverable: its code and text move into notebook 03.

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
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

try:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA
    HAS_STATSFORECAST = True
except ImportError:
    HAS_STATSFORECAST = False

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.figsize"] = (14, 7)

# ---- Parameters ---------------------------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # small while we develop; medium-dataset.csv for the results
HORIZON = 30                # forecast horizon (days)
NEAR_ZERO = 100.0           # |balance| below this (EUR) counts as near zero
MIN_SERIES_LEN = 30         # minimum non-missing trailing history required for ARIMA
BURN_IN = 5                 # initial differencing/MA startup steps dropped from residual tests
ALPHA = 0.05                # significance level for Ljung-Box and Jarque-Bera tests
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
CAND_ORDERS = [
    (0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1),
    (2, 1, 0), (0, 1, 2), (2, 1, 1), (1, 1, 2),
]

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
# ## 1. Data, calendar alignment, and `stable positive` accounts
#
# We apply the exact calendar realignment from Sprint 1 (`2022-08-05` correction and `−1 day` shift before the
# `2022-08-07` switch) and inspect the last tuning cut (`2022-11-01`, just before the `2022-11-02` origin), leaving
# the final 30-day block starting `2022-12-02` reserved. Using the Sprint 1 segmentation rule over the last 365 days
# (`activity >= 5%`, `near-zero <= 25%`, `negative <= 25%`, `CV < 0.5`), we isolate all `stable positive` accounts —
# the exact segment routed to non-seasonal ARIMA in notebooks 02 and 03.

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
account_ids = bal.index.to_numpy()
N_ACC, N_DAYS = B.shape

last_day = dates.max()
origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
col_index = {d: i for i, d in enumerate(dates)}
cut = {o: col_index[o] + 1 for o in origins}


def segments(T):
    """Rule-based segment of each account from the last 365 days of T (Sprint 1, section 15)."""
    R = T[:, -365:]
    dR = np.diff(R, axis=1)
    valid = ~np.isnan(dR)
    activity = np.sum((dR != 0) & valid, 1) / np.maximum(valid.sum(1), 1)
    near = np.nanmean(np.where(np.isnan(R), np.nan, np.abs(R) < NEAR_ZERO), 1)
    neg = np.nanmean(np.where(np.isnan(R), np.nan, R < 0), 1)
    cv = np.nanstd(R, 1) / np.abs(np.nanmean(R, 1))
    return np.select([activity < 0.05, (near > 0.25) | (neg > 0.25), cv < 0.5],
                     ["dormant", "near-zero / overdraft", "stable positive"], default="volatile positive").astype(object)


diag_origin = origins[-2]
diag_cut = cut[diag_origin]
seg = segments(B[:, :diag_cut])
stable_idx = np.where(seg == "stable positive")[0]
print(f"{N_ACC} accounts, {N_DAYS} days ({dates.min().date()} to {dates.max().date()})")
print(f"Cut origin {diag_origin.date()} (training end {dates[diag_cut - 1].date()}): "
      f"{len(stable_idx)} stable positive accounts ({len(stable_idx) / N_ACC:.1%})")

# %% [markdown]
# ## 2. Fitting ARIMA per account and testing residuals
#
# Each `stable positive` account series strictly before `diag_cut` is fitted independently without touching the
# evaluation horizon. When `statsforecast` is available in the environment, we fit `AutoARIMA(season_length=1)` in
# parallel across all stable positive accounts; otherwise we run a vectorized-parallel `statsmodels` AICc selection
# over `CAND_ORDERS` (`d = 1`, `p, q <= 2`). For every fitted model we drop the first `BURN_IN = 5` startup residuals,
# run Ljung–Box at lags `7` and `14` to check remaining temporal autocorrelation, and run Jarque–Bera alongside skewness
# and excess kurtosis to check Gaussianity.

# %%
t0 = time.perf_counter()

series_rows = []
for i in stable_idx:
    y = B[i, :diag_cut]
    fin = np.isfinite(y)
    if fin.sum() < MIN_SERIES_LEN + BURN_IN:
        continue
    # Keep longest contiguous trailing finite block
    last_bad = np.where(~fin)[0]
    start = int(last_bad[-1] + 1) if len(last_bad) else 0
    y_clean = y[start:]
    if len(y_clean) < MIN_SERIES_LEN + BURN_IN:
        continue
    series_rows.append((int(account_ids[i]), y_clean, dates[start:diag_cut]))

n_fit = len(series_rows)
fit_backend = "statsforecast AutoARIMA" if HAS_STATSFORECAST else "statsmodels AICc grid"

fitted_records = []
used_statsforecast = False
if HAS_STATSFORECAST and n_fit > 0:
    try:
        sf_df = pd.concat(
            [
                pd.DataFrame({"unique_id": acc_id, "ds": ds_vals, "y": y_vals})
                for acc_id, y_vals, ds_vals in series_rows
            ],
            ignore_index=True,
        )
        sf = StatsForecast(models=[AutoARIMA(season_length=1)], freq="D", n_jobs=N_JOBS)
        sf.forecast(df=sf_df, h=1, fitted=True)
        insample = sf.forecast_fitted_values()
        for acc_id, y_vals, _ in series_rows:
            sub = insample.loc[insample["unique_id"] == acc_id].sort_values("ds")
            resid = (sub["y"].to_numpy() - sub["AutoARIMA"].to_numpy())[BURN_IN:]
            resid = resid[np.isfinite(resid)]
            fitted_records.append((acc_id, "AutoARIMA", resid))
        used_statsforecast = True
    except Exception as exc:
        print(f"StatsForecast path fell back to statsmodels grid ({exc})")

if not used_statsforecast:
    fit_backend = "statsmodels AICc grid"

    def _fit_one_aicc(acc_id, y_vals):
        warnings.filterwarnings("ignore")
        best_aicc = np.inf
        best_order = (0, 1, 0)
        best_resid = np.diff(y_vals, prepend=y_vals[0])
        for ord_ in CAND_ORDERS:
            try:
                res = ARIMA(y_vals, order=ord_).fit()
                if np.isfinite(res.aicc) and res.aicc < best_aicc:
                    best_aicc = float(res.aicc)
                    best_order = ord_
                    best_resid = np.asarray(res.resid, dtype="float64")
            except Exception:
                continue
        resid = best_resid[BURN_IN:]
        resid = resid[np.isfinite(resid)]
        return acc_id, str(best_order), resid

    fitted_records = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_one_aicc)(acc_id, y_vals) for acc_id, y_vals, _ in series_rows
    )

elapsed = time.perf_counter() - t0
print(f"Backend: {fit_backend} | Fitted {len(fitted_records)} accounts in {elapsed:.2f}s")

diag_rows = []
resid_store = {}
for acc_id, model_label, resid in fitted_records:
    if len(resid) < 20:
        continue
    lb = acorr_ljungbox(resid, lags=[7, 14], return_df=True)
    lb_p7 = float(lb.loc[7, "lb_pvalue"])
    lb_p14 = float(lb.loc[14, "lb_pvalue"])
    jb_stat, jb_p = stats.jarque_bera(resid)
    skew_val = float(stats.skew(resid, bias=False))
    kurt_val = float(stats.kurtosis(resid, fisher=True, bias=False))
    resid_std = float(np.std(resid, ddof=1))
    zero_share = float(np.mean(np.abs(resid) < 1e-6))

    diag_rows.append({
        "ACCOUNT_ID": acc_id,
        "model": model_label,
        "n_resid": int(len(resid)),
        "resid_mean": float(np.mean(resid)),
        "resid_std": resid_std,
        "resid_skew": skew_val,
        "resid_excess_kurt": kurt_val,
        "zero_resid_share": zero_share,
        "lb_pvalue_lag7": lb_p7,
        "lb_pvalue_lag14": lb_p14,
        "jb_stat": float(jb_stat),
        "jb_pvalue": float(jb_p),
        "pass_lb7": lb_p7 > ALPHA,
        "pass_lb14": lb_p14 > ALPHA,
        "pass_jb": float(jb_p) > ALPHA,
        "pass_both_14": (lb_p14 > ALPHA) and (float(jb_p) > ALPHA),
    })
    resid_store[acc_id] = (model_label, resid)

diag_df = pd.DataFrame(diag_rows).set_index("ACCOUNT_ID").sort_index()
save_result(diag_df, "03_t13_arima_residuals_per_account",
            "Per-account ARIMA residual diagnostics (Ljung-Box, Jarque-Bera, skewness, kurtosis) on stable positive accounts")

summary = pd.DataFrame([{
    "dataset": Path(DATA_PATH).name,
    "cut_date": str(dates[diag_cut - 1].date()),
    "backend": fit_backend,
    "n_accounts": int(len(diag_df)),
    "pct_pass_lb7": float(100.0 * diag_df["pass_lb7"].mean()),
    "pct_pass_lb14": float(100.0 * diag_df["pass_lb14"].mean()),
    "pct_pass_jb": float(100.0 * diag_df["pass_jb"].mean()),
    "pct_pass_both_14": float(100.0 * diag_df["pass_both_14"].mean()),
    "median_skew": float(diag_df["resid_skew"].median()),
    "median_excess_kurt": float(diag_df["resid_excess_kurt"].median()),
    "min_excess_kurt": float(diag_df["resid_excess_kurt"].min()),
    "max_excess_kurt": float(diag_df["resid_excess_kurt"].max()),
    "median_zero_resid_share_pct": float(100.0 * diag_df["zero_resid_share"].median()),
}])
save_result(summary, "03_t13_arima_residuals_summary",
            "Aggregate T13 pass rates and tail statistics across stable positive accounts", index=False)

print("\n=== T13 Aggregate Residual Summary ===")
print(summary.to_string(index=False))
print("\nSelected model distribution:")
print(diag_df["model"].value_counts().to_string())

# %% [markdown]
# ## 3. Q–Q plots and residual histograms for three example accounts
#
# Summary p-values show *whether* normality fails; inspecting concrete residual distributions shows *why*. We pick
# three `stable positive` accounts spanning the range of residual excess kurtosis (the mildest tail, the median
# account, and the heaviest tail) and compare each against a fitted Normal distribution.

# %%
sorted_acc = diag_df.sort_values("resid_excess_kurt").index.to_list()
if len(sorted_acc) >= 3:
    example_ids = [sorted_acc[0], sorted_acc[len(sorted_acc) // 2], sorted_acc[-1]]
    example_tags = ["Lowest excess kurtosis", "Median excess kurtosis", "Highest excess kurtosis"]
else:
    example_ids = sorted_acc
    example_tags = [f"Account {i + 1}" for i in range(len(sorted_acc))]

fig, axes = plt.subplots(2, len(example_ids), figsize=(5.2 * max(len(example_ids), 1), 7.6), squeeze=False)
for col, (acc_id, tag) in enumerate(zip(example_ids, example_tags)):
    row = diag_df.loc[acc_id]
    model_label, resid = resid_store[acc_id]
    r_std = (resid - resid.mean()) / max(resid.std(ddof=1), 1e-9)

    ax_qq = axes[0, col]
    stats.probplot(r_std, dist="norm", plot=ax_qq)
    ax_qq.get_lines()[0].set_markersize(3.0)
    ax_qq.get_lines()[0].set_alpha(0.65)
    ax_qq.get_lines()[1].set_color("#c44e52")
    ax_qq.set_title(
        f"{tag}\nAccount {acc_id} · {model_label}\n"
        f"LB(14) p={row['lb_pvalue_lag14']:.3f} · JB p={row['jb_pvalue']:.1e} · kurt={row['resid_excess_kurt']:.1f}",
        fontsize=9.5,
    )
    ax_qq.set_xlabel("Theoretical Normal quantiles")
    ax_qq.set_ylabel("Standardized residuals" if col == 0 else "")
    ax_qq.grid(alpha=0.25)

    ax_hist = axes[1, col]
    lo, hi = np.percentile(resid, [1, 99])
    span = max(hi - lo, 1e-6)
    clipped = np.clip(resid, lo - 0.1 * span, hi + 0.1 * span)
    ax_hist.hist(clipped, bins=35, density=True, color="#4c72b0", alpha=0.72, edgecolor="white", linewidth=0.4)
    xs = np.linspace(clipped.min(), clipped.max(), 200)
    ax_hist.plot(xs, stats.norm.pdf(xs, resid.mean(), max(resid.std(ddof=1), 1e-9)), color="#c44e52", lw=1.8,
                 label="Gaussian fit")
    ax_hist.set_title(f"1–99% residual histogram (zero share {100 * row['zero_resid_share']:.1f}%)", fontsize=9)
    ax_hist.set_xlabel("One-step residual (EUR)")
    ax_hist.set_ylabel("Density" if col == 0 else "")
    ax_hist.legend(frameon=False, fontsize=8.5)
    ax_hist.grid(alpha=0.25)

fig.suptitle(f"ARIMA residual diagnostics across stable positive accounts (cut {dates[diag_cut - 1].date()})",
             fontsize=12, y=1.02)
plt.tight_layout()
save_figure(fig, "03_s7_t13_arima_qq")
plt.close(fig)

# %% [markdown]
# ## 4. Implications for prediction intervals (T14)
#
# Most `stable positive` accounts pass the Ljung–Box test, meaning simple random-walk / low-order ARIMA dynamics
# already remove linear autocorrelation in the conditional mean. However, Jarque–Bera normality is rejected across the
# board due to a sharp zero-change spike on inactive days combined with occasional multi-sigma inflow/outflow jumps.
# Parametric Gaussian prediction intervals (`±1.96 × sigma`) would therefore over-cover quiet stretches and severely
# under-cover jump days, motivating empirical residual / block-bootstrap or conformal intervals in Task 14 instead of
# further ARIMA tuning.

# %%
print("\nRegistered outputs:")
print(pd.DataFrame(saved_files).to_string(index=False))
