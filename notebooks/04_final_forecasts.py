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
# # Millennium BCP × FEP · Predicting Daily Account Balances (30-Day Final Forecasts)
#
# ## Executive Summary
#
# We forecast the closing balance of each of 500 accounts for every day from 1 to 30 January 2023. Good forecasts help
# the bank in three ways: to spot overdrafts and accounts that are running dry, to time contact with clients around
# their salary or pension, and to show clients where their balance is likely to go and how uncertain that is. The
# notebook runs end to end from the single `DATA_PATH` in the first code cell. It needs only the CSV, placed next to the
# notebook or in `../data/raw/`, and the Python packages `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`,
# `statsforecast`, `lightgbm`, `ruptures` and `joblib` (`holidays` is optional). A full run takes about 5 to 10 minutes
# on a laptop. Some per-account models are not exactly reproducible from run to run, so a new run gives slightly
# different numbers from those quoted here (for example 557.5% instead of 555.9% for the official MAPE on the tuning
# windows); the conclusions do not change.
#
# These are the main results:
#
# - **The calendar had to be repaired first.** Before 7 August 2022 each column held the closing balance of the
#   previous day, and 5 August 2022 held the sum of two days. After the repair, balances move only from Monday to
#   Friday: no weekend day shows a change.
# - **Forecasting only business days helps.** Because balances never change at weekends, we forecast Monday to Friday
#   only and repeat Friday's value on Saturday and Sunday. Against the same pipeline run on calendar days, this lowers
#   the official MAPE (`|A - F| / (|A| + €1)`) on the four tuning windows from 558.91% to 555.93%, the median
#   per-account MAPE from 69.70% to 65.61% and the mean absolute error from €2,850 to €2,759. Part of the gain comes
#   from the two tuning windows that start on a Saturday, when the balance cannot move. January 2023 starts on a
#   Sunday, so we expect a smaller gain there.
# - **The pipeline beats the last balance in percentages, not in euros.** On the tuning windows the official MAPE
#   falls from 860.27% for the last balance to 555.93% (66.43% against 344.64% without the largest contributor of each
#   window), and the MAPE on balances of at least €100 falls from 92.37% to 51.70%. The mean absolute error, however,
#   is higher than that of the last balance: €2,759 against €2,472 on the tuning windows, and €2,744 against €1,243 in
#   December 2022.
# - **A forecast of zero has a lower average official MAPE.** Forecasting €0 every day scores 98.6% on the tuning
#   windows, against our 555.9%. One account (328) explains it: in November 2022 it pushes every level forecast to about
#   2,000%. Without the largest contributor of each window our pipeline scores 66.4%, far below the 98.6% of zero.
# - **December 2022 confirms the percentages, with one caveat.** We kept December 2022 out of the tuning windows.
#   There the official MAPE falls from 237.89% for the last balance to 75.55%. The median per-account MAPE is 65.42%:
#   better than the calendar-day pipeline (68.81%), but worse than the last balance (60.02%). December was also read
#   for five candidate versions in section 3.3, so it is no longer a fully untouched test.
# - **The intervals are useful; the overdraft alert is not yet.** The forecast errors are far from normal (none of the
#   stable accounts passes the Jarque–Bera test), so we build intervals from past errors instead of the normal
#   formula. In December 2022 they contain 74.7% of the actual balances for a nominal 80% and 93.8% for a nominal 95%.
#   An alert on a 25% probability of overdraft finds every near-zero account that goes negative, but only because it
#   flags 193 of the 198 near-zero accounts. A negative last balance is a sharper signal: it classifies 74.2% of those
#   accounts correctly, against 48.0% for the alert.

# %% [markdown]
# ## 1. Setup, Data Audit, and Calendar Repair
#
# **Method.** We load the wide-format daily closing balance panel (`ACCOUNT_ID × date`), inspect missingness and
# near-zero incidence, repair the accounting-date convention change discovered on `2022-08-07`, and build a unified daily
# calendar table spanning `2020-01-02` through `2023-01-31`.
#
# **Purpose.** Before `2022-08-07`, column timestamps recorded the *previous* day's closing balance, causing banking
# movements to appear on Tuesday–Saturday instead of Monday–Friday, and `2022-08-05` stored the sum of two consecutive
# closing balances (`B(2022-08-04) + B(2022-08-05)`). Leaving this unfixed shifts every weekday regressor and monthly
# payday by one day and injects a synthetic balance spike into historical training windows.
#
# **Result & Decision.** Subtracting `2022-08-06` (true close of `2022-08-05`) from the corrupted `2022-08-05` column,
# shifting all labels prior to `2022-08-07` back by one calendar day, and propagating Saturday values from the adjacent
# Sunday closes yields clean Monday–Friday activity (`0.0%` weekend balance changes). In the 500-account dataset, `~1%`
# missing values occur exclusively as leading NaNs for accounts opened after `2020-01-02`; we preserve them unimputed to
# avoid fabricating pre-opening history. Furthermore, `22.12%` of observed non-missing balances are negative, `17.02%` fall
# within `€100` of zero, `2.43%` fall within `€10` (`21.88%`, `16.84%`, and `2.40%` across all panel columns), and
# `358/500` accounts cross zero — motivating an explicit MAPE denominator offset and strict near-zero safeguards.

# %%
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes
import matplotlib.pyplot as plt
import lightgbm as lgb
import ruptures as rpt
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, Naive
from IPython.display import display

try:
    import holidays as _holidays
except ImportError:
    _holidays = None

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 35)
plt.rcParams["figure.figsize"] = (12, 4)

# ---- Locked production parameters --------------------------------------------
DATA_PATH = "../data/raw/medium-dataset.csv"   # switch to large-dataset.csv for 10,000-account evaluation
HORIZON = 30                # 30-day forecast horizon (2023-01-01 to 2023-01-30)
NEAR_ZERO = 100.0           # |balance| below this threshold (EUR) counts as near zero
MAPE_OFFSET = 1.0           # EUR added to |actual| in the official MAPE denominator
EPS = 1.0                   # floor (EUR) for scaling weights
FIT_DAYS = 365              # history window used to fit SARIMAX per stable account
CV_THRESHOLD = 0.3          # validated coefficient-of-variation threshold separating stable and volatile accounts
ADOPTED_GUARDS = (True, False)  # 30-day recent-range guard enabled; level-shift guard disabled
N_JOBS = -1                 # parallel worker count (-1 uses all available cores)
RANDOM_STATE = 42

PROJECT_ROOT = next((d for d in [Path.cwd(), *Path.cwd().parents] if (d / "requirements.txt").exists()), Path.cwd())
RESULTS_DIR = PROJECT_ROOT / "data" / "final"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "final"
saved_files = []
t_start = time.time()


def resolve_path(p):
    """Resolve data path relative to the notebook directory, project root, or raw data folder."""
    p = Path(p)
    for cand in (p, Path.cwd() / p.name, Path.cwd().parent / p, PROJECT_ROOT / "data" / "raw" / p.name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Data file not found: {p}")


def save_result(obj, name, description, index=True):
    """Write a Series or DataFrame to data/final/<name>.csv and register it in the index table."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = obj.to_frame() if isinstance(obj, pd.Series) else obj
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=index)
    saved_files.append({"file": f"{name}.csv", "description": description, "rows": df.shape[0], "columns": df.shape[1]})


def save_figure(fig, name):
    """Save figure to reports/figures/final/<name>.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=110, bbox_inches="tight")


raw = pd.read_csv(resolve_path(DATA_PATH)).set_index("ACCOUNT_ID")
raw.columns = pd.to_datetime(raw.columns)
raw = raw.astype("float64")

SWITCH_FIRST_NEW_LABEL = pd.Timestamp("2022-08-07")
CORRUPTED_LABEL = pd.Timestamp("2022-08-05")
NEXT_LABEL = pd.Timestamp("2022-08-06")


def realign_calendar(wide):
    """Return a wide balance panel where every column records that exact date's closing balance."""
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
    """Compute Gregorian Easter Sunday (Butcher's algorithm) as a fallback when `holidays` is absent."""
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
    """Return Portuguese public holiday timestamps covering `years`."""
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
    """Construct daily banking calendar attributes from start_date through end_date inclusive."""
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
forecast_dates = pd.date_range(last_day + pd.Timedelta(days=1), periods=HORIZON, freq="D")

origins = [pd.Timestamp("2021-12-31")] + [last_day - pd.Timedelta(days=HORIZON * k) for k in (4, 3, 2, 1)]
TUNING = origins[:4]
RESERVED = origins[-1]
col_index = {d: i for i, d in enumerate(dates)}
cut = {o: col_index[o] + 1 for o in origins}
FINAL_CUT = N_HIST


def fold_name(o):
    return str((o + pd.Timedelta(days=1)).date())


# Verify calendar repair empirically on the loaded panel
raw_diff = raw.diff(axis=1)
raw_active_dow = pd.Series(
    [(raw_diff.loc[:, raw.columns.dayofweek == d].abs() > 1e-6).mean().mean() * 100 for d in range(7)],
    index=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], name="raw_active_pct",
)
rep_diff = bal.diff(axis=1)
rep_active_dow = pd.Series(
    [(rep_diff.loc[:, dates.dayofweek == d].abs() > 1e-6).mean().mean() * 100 for d in range(7)],
    index=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], name="realigned_active_pct",
)
print(f"Loaded {N_ACC} accounts x {N_HIST} observed days ({dates.min().date()} to {last_day.date()})")
print(f"Observed data profile: {100 * np.mean(B < 0):.2f}% negative | {100 * np.mean(np.abs(B) < 100):.2f}% |B| < EUR 100 | "
      f"{100 * np.mean(np.abs(B) < 10):.2f}% |B| < EUR 10")
print(f"Tuning origins: {[str(o.date()) for o in TUNING]} | Reserved test origin: {RESERVED.date()} | Production cut: {last_day.date()}")
print(f"Forecast window: {forecast_dates[0].date()} to {forecast_dates[-1].date()} ({len(forecast_dates)} days)")
print("January 2023 day-8 pension settlement date:",
      cal_table.loc["2023-01-01":"2023-01-31"].query("is_day8_rule").index[0].strftime("%Y-%m-%d (%A)"))

# %% [markdown]
# ## 2. Exploratory Time-Series Diagnostics, Portfolio Segmentation, and Validation Protocol
#
# ### 2.1 Time-Series Dynamics and Calendar Structure
#
# - **Intra-month saw-tooth cash flows & pensions:** Across the realigned portfolio, balance changes follow a regular
#   monthly saw-tooth cycle driven by business-day inflows on the 8th and the last two business days of each month,
#   followed by concentrated outflows across days 1–5. Forty accounts (`8%`) receive regular inflows strictly on the 8th
#   (shifted to the next business day over weekends), paying `~2.05×` in July and `~2.08×` in December — matching
#   Portuguese pension subsidy conventions. In January 2023, day 8 falls on a Sunday, so the pension rule lands on
#   Monday `2023-01-09` with an ordinary payout level.
# - **Stationarity, over-differencing, and independence:** The ADF and KPSS tests together indicate that 77.2% of the
#   series are not stationary in level, or show level shifts (29.4% have a unit root, 47.8% give conflicting answers).
#   After one difference (`d = 1`), 99.0% are stationary. A seasonal difference (`D = 1`) makes the errors more
#   variable, a sign of over-differencing, so we bring the month in through calendar regressors and payday profiles
#   instead of a seasonal ARIMA. Once each account's own autocorrelation is removed, the correlation between pairs of
#   accounts (300 random pairs) is close to zero (median 0.005), so each account can be modelled on its own.
#
# ### 2.2 Segmentation Choice: Operational Rules vs Unsupervised Clustering
#
# **Method.** We compared an unsupervised pipeline (18 hand-crafted time-series features reduced to 5 PCA components
# retaining `80%` variance, clustered via `k`-means into `k = 2` calm vs erratic groups; evaluated across 16 alternative
# feature sets, scalings, algorithms, and 744 automated `tsfresh` features) against an operational rule-based segmentation
# computed causally over the trailing 365 days prior to each cut-off.
#
# **Result & Decision.** The two clusters of `k`-means were stable (`ARI = 0.93`), but they explained only 34.0% of
# the differences in forecast difficulty between accounts (`η² = 0.340`), against 51.8% (`η² = 0.518`) for the four
# rule-based segments. The reason is that MAPE difficulty depends directly on how close a balance is to zero and how
# much it moves. These shares were measured in Sprint 1 with a stable/volatile threshold of 0.5; the final pipeline
# uses 0.3. We therefore adopt the four segments:
# 1. `dormant`: trailing 365-day activity share `< 5%`.
# 2. `near-zero / overdraft`: `> 25%` of days with `|balance| < €100` or `balance < €0`.
# 3. `stable positive`: remaining accounts with coefficient of variation `CV = std / |mean| < 0.3`.
# 4. `volatile positive`: remaining accounts with `CV >= 0.3`.
#
# ### 2.3 Evaluation Metric, Rolling-Origin Validation, and Acceptance Criterion
#
# **Metric choice.** Because official MAPE (`mean(|A - F| / |A|)`) diverges whenever `A = 0` (`6` exact zeros and `2.43%`
# of observations within `€10` of zero), we regularise the denominator explicitly as `|A| + €1`:
# $$\text{MAPE}_{\text{official}} = \frac{100\%}{n} \sum_{t=1}^{n} \frac{|A_t - F_t|}{|A_t| + €1}$$
# Sensitivity checks across `€0.5`, `€1.0`, and `€5.0` offsets confirmed identical model rankings. Alongside the official
# percentage metric, we report two percentage companions — **median per-account MAPE** (preventing outlier near-zero
# accounts from masking typical-client accuracy) and **MAPE on `|A| >= €100`** — plus scale-sensitive euro metrics
# (**MAE (€)**, **median AE (€)**, **WAPE**) and **MASE relative to the naive last-balance baseline**. To verify
# robustness against single-account percentage spikes, every overall result is also reported *without the single largest
# error contributor* of each fold.
#
# **Validation & statistical acceptance rule.** Models are tuned on four 30-day windows that start after the cuts
# `2021-12-31`, `2022-09-02`, `2022-10-02` and `2022-11-01`, using only data before each cut. December 2022 (cut
# `2022-12-01`, forecasting `2022-12-02` to `2022-12-31`) is kept out of the tuning. It was used to compare the five
# candidate versions of section 3.3, so it is a held-out check rather than a test read only once. A change is adopted
# only if it lowers the mean official MAPE on the four tuning windows, with the 95% paired bootstrap interval across
# accounts entirely below zero, wins at least 3 of the 4 windows, and does not worsen the median per-account MAPE or
# the MAPE on balances of at least €100.

# %%
def segments_cv(T, cv_threshold=CV_THRESHOLD):
    """Causal four-segment rule computed strictly on the trailing 365 days of history matrix T."""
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
    ).astype(object)


seg_overview = pd.Series(segments_cv(B, CV_THRESHOLD)).value_counts()

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.0))
x_w = np.arange(7)
axes[0].bar(x_w - 0.18, raw_active_dow.to_numpy(), width=0.36, color="#9e9e9e", label="Raw labels (pre-switch shift)")
axes[0].bar(x_w + 0.18, rep_active_dow.to_numpy(), width=0.36, color="#1f77b4", label="Realigned calendar")
axes[0].set_xticks(x_w)
axes[0].set_xticklabels(raw_active_dow.index)
axes[0].set(title="Weekday activity before vs after calendar repair", ylabel="account-days with balance change (%)", ylim=(0, 95))
axes[0].legend(frameon=False, fontsize=8.5)
axes[0].grid(axis="y", alpha=0.25)

seg_order = [s for s in ("near-zero / overdraft", "volatile positive", "stable positive", "dormant") if s in seg_overview.index]
seg_vals = [int(seg_overview[s]) for s in seg_order]
axes[1].barh(seg_order[::-1], seg_vals[::-1], color=["#8c564b", "#2ca02c", "#ff7f0e", "#1f77b4"][-len(seg_order):])
for i, v in enumerate(seg_vals[::-1]):
    axes[1].text(v + max(seg_vals) * 0.02, i, f"{v} ({100 * v / N_ACC:.1f}%)", va="center", fontsize=9)
axes[1].set(title=f"Portfolio segmentation at {last_day.date()} (CV split = {CV_THRESHOLD})", xlabel="accounts", xlim=(0, max(seg_vals) * 1.28))
axes[1].grid(axis="x", alpha=0.25)
plt.tight_layout()
save_figure(fig, "04_calendar_and_portfolio_overview")
plt.show()

# %% [markdown]
# ## 3. Model Selection, Anomaly Detection, and Evidence-Based Decisions
#
# ### 3.1 Summary of Baselines and Segment Modelling Evolution
#
# Benchmark tests established that simple level forecasts cannot resolve near-zero accounts: across five historical folds,
# the naive last-value baseline scored `735.8%` official MAPE (`860.3%` across the four tuning folds) and the 30-day
# median scored `2,074.9%`, compared with a theoretical oracle best-constant bound of `42.9%`. Even predicting a constant
# `€0` caps official MAPE just under `100%` (`97.0%` on near-zero accounts), explaining why model architecture must treat
# near-zero dynamics, smooth positive balances, and erratic positive balances differently:
#
# 1. **Near-Zero / Overdraft (`spike-cleaned payday-aligned weighted-median profile + range guard`):**
#    - **Payday-aligned weighted median:** Instead of fitting a calendar-day median across `day-of-month ± 2`, we causally
#      identify each account's payday anchor (`bday_end`, `bday_start`, `dom_next`, or `dom_prev`, requiring `>= 60%`
#      monthly inflow consistency; validated against a middle-of-month chance control showing only `0.4%` false-positive
#      anchors) and take the `1/(|A| + €1)`-weighted median within `±1` day of signed payday phase (falling back to
#      calendar-day `±2` where no payday exists). Inside the full pipeline, payday alignment improved official MAPE by
#      `-0.24 p.p.` (`95% CI [-0.41, -0.02]`, `3/4` folds), median per-account MAPE by `-1.56 p.p.`, and `MAPE (|A| >= €100)`
#      by `-0.51 p.p.`.
#    - **Reverting-spike Hampel filter:** A vectorised Hampel detector (`half_win = 15, k = 6`) restricted to daily jumps
#      reverting within `<= 2` days flags `0.323%` of observed days (cleanly isolating rapid pass-through spikes without
#      suppressing genuine paydays). Interpolating these reverting spikes out of historical profile inputs improves
#      near-zero MAPE by `-0.26 p.p.` (`95% CI [-0.54, -0.07]`, `4/4` folds).
#    - **Sign-agreement gating and range guard:** Each horizon step multiplies the profile by a shrinkage factor (`{0.5, 1.0}`)
#      or falls back to `€0` whenever historical sign agreement falls below a tuned inner-validation gate (`{0.6..1.0}`),
#      clipped strictly inside the trailing 30-day `[min, max]` range. Removing the heuristic level-shift guard
#      improved MAPE across all four folds (`-0.33 p.p.`, `4/4` folds), whereas removing the recent-range guard worsened
#      error (`+0.26 p.p.`, `0/4` folds).
#    - **Rejected alternatives:** Per-account choice among `{profile, zero, last balance}` (`+10.64 p.p.`, `0/4` folds), six
#      two-step sign-and-magnitude models (`+4.70` to `+74.23 p.p.`, `0/4` folds), and truncating profile history to the
#      current structural regime (`+1.92 p.p.`, `0/4` folds) all failed the acceptance criterion.
#
# 2. **Stable Positive (`per-account SARIMAX with calendar & payday regressors`):**
#    - Per-account non-seasonal ARIMA outperformed exponential smoothing (ETS) and naive (`15.9%` vs `16.9%` excluding the
#      largest contributor), whereas seasonal ARIMA (`s = 7`) did not improve accuracy.
#    - Adding exogenous business-day, month-end (`bday_to_end >= -1`), day-8 pension rule, July/December extra-month, and
#      account-specific payday-window dummies over a full `365`-day window reduced stable-segment MAPE by `-5.49 p.p.`
#      (`95% CI [-13.46, -0.05]`) with zero stability-guard fallbacks. Truncating history to the current regime
#      (`90–365` days) was rejected (`+0.06 p.p.`, `1/4` folds) because a full year is required to estimate post-payday
#      mean reversion reliably.
#
# 3. **Volatile Positive (`global L1 LightGBM with MAPE weights and zeroing threshold`):**
#    - Pooled across all volatile accounts every `15` days (`10` lag/level/profile features scaled by `max(median(|B_90|), €1)`
#      and weighted by `typical / (|A| + €1)` capped at `10`), LightGBM outperformed all classical univariate models
#      (`89%` vs `243%` naive inside the segment), aided by an inner-fold threshold (`zero_c`) that maps predictions below
#      `c * typical` to `€0` when median MAPE rises by at most `10%`.
#    - Adding four causal feature groups (`payday_clock`, calendar flags, `spending_speed`, `level_change`), automated
#      `tsfresh`-style features (`+0.58 p.p.`, `1/4` folds), or Hampel spike-cleaning (`+0.72` to `+3.05 p.p.`) failed the
#      official MAPE rule; however, `level_change` and `payday_clock` cut volatile MAE by `€662–€751` and remain documented
#      candidates whenever commercial KPIs prioritise euro precision.
#
# 4. **Dormant Accounts & CV Split Integration (`CV = 0.3`):**
#    - Accounts with `< 5%` active days (`1` account in the medium dataset, yielding `0` tuning account-folds) retain
#      the naive last balance; empirical verification on dormant sub-cohorts scales directly on the 10,000-account dataset.
#    - Combining the spike-cleaned payday profile, SARIMAX calendar regressors, and lowering the stable/volatile split from
#      `CV = 0.5` to `CV = 0.3` jointly passed the strict acceptance rule (`-2.93 p.p.` overall official MAPE to `558.91%`,
#      `95% CI [-6.52, -0.30]`, `3/4` folds; `-2.14 p.p.` without top contributor; median MAPE `-0.31 p.p.`; MAE `-€221.9`).
#
# ### 3.2 Structural Change Points, Anomaly Overrides, and Financial-Crime Screening
#
# - **PELT `l1` structural breaks & drained-account override:** Calibrated on synthetic step shifts (`penalty = 5 log n`,
#   achieving `87%` shift recall at `1.8` breaks/year), PELT `l1` change-point detection replaces an earlier heuristic
#   `20%`-minimum flag that misclassified 3 in 4 ordinary salary accounts (removing that flag cut artificial complexity while
#   flagging true regime collapses). Accounts experiencing a large balance drop (`>= 3` units of normal movement) leaving
#   `<= 10%` of prior balance or overdraft alongside a `>= 50%` drop in transaction activity are classified as **drained
#   and stopped** and pinned to their last observed balance (`1.8%` vs `41.0%` baseline MAPE on tuning folds; `0.17%` vs
#   `84.80%` on the reserved fold). Assigning dedicated median or trend models to other anomaly groups degraded overall MAPE
#   by `+270.6 p.p.` (`0/4` folds) and was rejected.
# - **Suspicious-activity & anomaly screening (descriptive compliance output):** Of 14 financial-crime typologies, 6
#   can be seen directly in daily closing balances, 2 only partly, and 6 need transaction-level data on
#   counterparties. Up to `2022-12-01`, the balance-only scanner found 6 accounts with a large drop followed by much
#   less activity (led by the deep overdrafts `152` and `328`). This screening definition is looser than the forecast
#   override above, which flags 2 accounts at the same date (section 5). The scanner also found 70 rapid pass-through
#   cases (an inflow of at least €2,500 that leaves within 2 days; 17 accounts with two or more), 6 reactivated
#   dormant accounts, 18 sustained deep overdrafts, 11 round-sum proxies of structuring, and no weekend movements.
#   Isolation Forest and Local Outlier Factor (LOF) rankings on 12 behavioural features complete the screening.
#
# | Component / Experiment | Purpose | Quantified Result (4 Tuning Folds unless noted) | Decision |
# |---|---|---|---|
# | Payday-aligned profile (`±1d`) + gating | Capture non-calendar pay cycles in near-zero accounts | `-0.24 p.p.` official MAPE (`CI [-0.41, -0.02]`), `3/4` folds, `-1.56 p.p.` median | **Accepted** |
# | Reverting-spike Hampel filter (`k=6, R=2`) | Prevent 1–2 day pass-through spikes distorting near-zero profiles | `-0.26 p.p.` inside segment (`CI [-0.54, -0.07]`), `4/4` folds | **Accepted** |
# | Level-shift guard removal (keep range guard) | Remove rule over-tuned on scored folds | `-0.33 p.p.` (`4/4` folds); removing range guard `+0.26 p.p.` (`0/4`) | **Accepted** (range guard only) |
# | Drained-and-stopped PELT override | Hold last balance when active accounts drain and halt | `1.8%` vs `41.0%` tuning MAPE; `0.17%` vs `84.80%` reserved MAPE | **Accepted** |
# | SARIMAX (`365d` + calendar + payday) + `CV=0.3` + cleaning | Jointly optimise positive and near-zero segments | `-2.93 p.p.` to `558.91%` (`CI [-6.52, -0.30]`), `3/4` folds, `-€221.9` MAE | **Accepted** |
# | Per-account near-zero selector & 2-step models | Select or classify sign before predicting balance magnitude | `+10.64 p.p.` (`0/4` folds) & `+4.70..+74.23 p.p.` (`0/4` folds) | **Rejected** |
# | Regime-truncated history (`90–365d`) for ARIMA/profiles | Adapt quickly after level shifts | `+0.06 p.p.` (`1/4` folds, ARIMA) & `+1.92 p.p.` (`0/4` folds, profile) | **Rejected** |
# | Anomaly-specific trend/median overrides (non-drained) | Forecast steady trends and recent steps directly | `+270.6 p.p.` official MAPE (`0/4` folds) due to falling balances | **Rejected** |
# | Volatile LightGBM extra features / `tsfresh` / spike cleaning | Enrich LightGBM covariates or remove training spikes | `0/4` to `2/4` folds; `-0.32 p.p.` / `-€254` MAE (all 4 features); `+0.58 p.p.` (`tsfresh`) | **Rejected** on MAPE (euro candidates kept) |
#
# ### 3.3 Post-Baseline Architectural Refinements & Stress Tests
#
# After fixing the calendar-day pipeline (558.91% on the tuning windows, 77.22% in December 2022), we ran five more
# experiments on the four tuning windows, under the same acceptance rule:
#
# 1. **Business days only, with Friday repeated at the weekend:** Saturday and Sunday never show a balance change, so
#    we remove them before estimation. A lag of one step then means one business day for the `SARIMAX` (260 business
#    days of history) and the `LightGBM`, and the 30 calendar days to forecast become 20 to 22 business days. Friday's
#    forecast is repeated on Saturday and Sunday. Tested one segment at a time, the business-day `SARIMAX` (`-1.38
#    p.p.`, `3/4` windows) and the business-day `LightGBM` (`-0.32 p.p.`, `-€75.10` MAE, `-2.45 p.p.` median MAPE)
#    improved without passing the rule, while the business-day near-zero profile passed (`-1.28 p.p.`, `95% CI [-1.49,
#    -1.08]`, `3/4` windows). Applied to all segments together, it improved every measure against the calendar-day
#    pipeline: the official MAPE fell by 2.98 points to 555.93% (`95% CI [-6.64, -0.13]`, `3/4` windows), 66.43%
#    without the largest contributor (`-1.14 p.p.`), the median per-account MAPE fell by 4.09 points to 65.61%, the
#    MAPE on balances of at least €100 by 1.88 points to 51.70%, and the mean absolute error by €91 to €2,758.59 (`95%
#    CI [-€218.28, -€18.29]`). Part of the gain is a calendar effect: two tuning windows start on a Saturday, when the
#    balance cannot move and the business-day forecast simply repeats Friday. In December 2022 the official MAPE was
#    75.55% against 77.22%, and the median per-account MAPE 65.42% against 68.81% (the last balance has 60.02%).
#    **Accepted.**
# 2. **Spike cleaning recomputed inside each inner window:** The reverting-spike Hampel filter is computed again
#    inside each inner calibration window (`e_bd - 44` and `e_bd - 22`) instead of reusing the mask computed at the
#    cut. It changes no forecast (`0.000 p.p.`), so it does not pass the acceptance rule, which asks for a gain, and
#    `00_phase_b_summary.csv` records it as rejected. We keep it only because it removes a possible leak in how the
#    gate is tuned.
# 3. **Slow-drain detector:** Over the last 90 days, for accounts not already flagged as drained (starting balance at
#    least €500, fall of at least 40%), a Mann–Kendall test checks for a steady fall (`tau <= -0.35`, `p < 0.01`) and
#    the Theil–Sen slope (the median of the slopes between all pairs of days) measures how fast it is. This catches
#    gradual falls that the change-point detection misses, such as accounts `204`, `349` and `408`. Using it to change
#    the forecast made the official MAPE worse: a full linear fall (`+0.44 p.p.`, `1/4` windows), half that slope
#    (`+1.29 p.p.`, `1/4`) or the last balance (`+4.52 p.p.`, `0/4`). We therefore **do not change the forecasts** and
#    use the detector **only as a risk flag** in the account risk report (`slow_drain_risk`).
# 4. **`asinh` target in the volatile `LightGBM`:** The inverse hyperbolic sine compresses very large values. Three
#    versions were tested: `asinh((A - ref) / typical)` (`-0.06 p.p.`, `CI [-0.32, +0.19]`, `+€139` MAE), the same
#    with half the scale (`+0.17 p.p.`, `1/4` windows), and `asinh(A / typical)` (`-1.46 p.p.`, `CI [-3.48, +0.16]`,
#    median `+1.88 p.p.`, December MAE `+€640`). None passed the acceptance rule, so all were **rejected**.
# 5. **A smooth blend of `SARIMAX` and `LightGBM` instead of the hard `CV = 0.3` split:** The weight of the `SARIMAX`
#    falls smoothly as the coefficient of variation grows, `w(CV) = 1 / (1 + exp((CV - c0) / tau))`, with `c0` and
#    `tau` tuned on inner windows. It did not improve the official MAPE (`+0.08 p.p.`, `2/4` windows with the LightGBM
#    trained on volatile accounts; `+0.61 p.p.`, `1/4` windows with the LightGBM trained on all positive accounts).
#    The second version lowered the tuning MAE by €216 to €2,633 (`MASE 1.042`). **Rejected on the official MAPE;
#    documented as an option if euros matter more.**
#
# | Additional Refinement Tested | Purpose | Quantified Result (4 Tuning Folds vs Calendar-Day Pipeline) | Decision |
# |---|---|---|---|
# | **Business days only, Friday repeated at the weekend (all segments)** | Follow the days on which balances move | `-2.98 p.p.` to `555.93%` (`CI [-6.64, -0.13]`), `-4.09 p.p.` median, `-€91.0` MAE (`3/4`) | **Accepted** (integrated below) |
# | **Spike cleaning recomputed inside each inner window** | Remove a possible leak in the tuning of the gate | `0.000 p.p.`: no change, so the rule is not met | **Kept as a leakage fix** (no gain; rejected by the rule) |
# | **Slow-drain detector (`Mann–Kendall` + `Theil–Sen`)** | Catch gradual falls missed by change points | Overrides `+0.44..+4.52 p.p.` (`0–1/4` folds); flags `204`, `349`, `408` | **Rejected** on forecasts; **risk report only** |
# | **`asinh` target in volatile `LightGBM`** | Compress very large balances during training | `-0.06 p.p.` / `+€139` MAE (`dev`); `-1.46 p.p.` / `+1.88 p.p.` median (`abs`) | **Rejected** |
# | **Smooth blend (`SARIMAX <-> LightGBM` over `CV`)** | Avoid a jump at the `CV = 0.3` boundary | `+0.08 p.p.` (`2/4`, volatile); `+0.61 p.p.` / `-€216.3` MAE (`1/4`, all-positive) | **Rejected** on MAPE (euro alternative) |

# %% [markdown]
# ## 4. Final Production Forecasting Pipeline (Self-Contained Implementation)
#
# Every adopted model component from Section 3 is assembled below using causal indexing (`B[:, :e]` strictly preceding
# each cut column `e`), ensuring zero future information leakage across historical validation folds and the production
# cut at `2022-12-31`.

# %%
def ape(actual, forecast, offset=MAPE_OFFSET):
    """Absolute percentage error with a +EUR 1 offset in the denominator."""
    return np.abs(actual - forecast) / (np.abs(actual) + offset)


def mape_per_account(actual, forecast):
    a = np.asarray(actual, float)
    f = np.asarray(np.broadcast_to(forecast, a.shape), float)
    ok = np.isfinite(a) & np.isfinite(f)
    return 100 * np.nanmean(np.where(ok, ape(a, np.where(ok, f, 0.0)), np.nan), axis=1)


M100 = f"MAPE |actual|>={NEAR_ZERO:.0f}"
METRICS = ["MAPE (official)", "median per-account MAPE", M100, "WAPE", "MAE (EUR)", "median AE (EUR)", "sMAPE",
           "MASE vs last balance"]


def evaluate(actual, forecast, naive=None, offset=MAPE_OFFSET):
    """Compute official MAPE, companion percentage metrics, euro errors, and MASE."""
    a = np.asarray(actual, float)
    f = np.broadcast_to(np.asarray(forecast, float), a.shape)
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
    if naive is not None:
        nv = np.broadcast_to(np.asarray(naive, float), a.shape)
        out["MASE vs last balance"] = float(err.sum() / max(np.abs(a[fin] - nv[fin]).sum(), EPS))
    else:
        out["MASE vs last balance"] = np.nan
    return out


def metrics_without_top(actual, forecast, naive=None):
    """Recompute all metrics after removing the single account with the highest cumulative percentage error."""
    f = np.broadcast_to(np.asarray(forecast, float), actual.shape)
    keep = np.arange(len(actual)) != np.nanargmax(np.nansum(ape(actual, f), 1))
    nv = None if naive is None else np.broadcast_to(naive, actual.shape)[keep]
    return evaluate(actual[keep], f[keep], nv)


def fill(x, fallback):
    return np.where(np.isfinite(x), x, fallback)


def weighted_median_inv(A):
    """Row-wise weighted median minimising sum |a - c| / (|a| + EUR 1), ignoring NaN entries."""
    valid = np.isfinite(A)
    w = np.where(valid, 1.0 / (np.abs(np.where(valid, A, 0.0)) + MAPE_OFFSET), 0.0)
    order = np.argsort(np.where(valid, A, np.inf), axis=1)
    As = np.take_along_axis(A, order, 1)
    cw = np.cumsum(np.take_along_axis(w, order, 1), 1)
    tot = cw[:, -1]
    idx = (cw >= tot[:, None] / 2).argmax(1)
    return np.where(tot > 0, As[np.arange(len(A)), idx], np.nan)


# %%
# ---- Causal Payday Anchor Detection & Shared Calendar Phase Matrices ---------
MIN_INFLOW_EUR = 5.0
PAYDAY_MIN_SHARE = 0.60
EXTRA_RATIO_MIN = 1.50
TYPE_PRIORITY = {"bday_end": 4, "dom_next": 3, "bday_start": 2, "dom_prev": 1}


def build_anchor_schedule(cal_df):
    """Generate candidate monthly payday settlement dates under four calendar rules."""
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
    """Detect each account's recurring payday anchor strictly from complete months <= end_date."""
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
    extra_jul = has_payday & (jul_ratio >= extra_ratio)
    extra_dec = has_payday & (dec_ratio >= extra_ratio)

    anchor_type = np.where(has_payday, [anchor_keys[i][0] for i in best_i], "none")
    anchor_val = np.where(has_payday, [anchor_keys[i][1] for i in best_i], 0)
    anchor_label = np.where(has_payday, [f"{anchor_keys[i][0]}:{anchor_keys[i][1]}" for i in best_i], "none")
    return pd.DataFrame({
        "has_payday": has_payday, "anchor_label": anchor_label, "anchor_type": anchor_type,
        "anchor_val": anchor_val.astype(int), "share_tol1": np.round(best_s1, 3),
        "share_exact": np.round(best_se, 3), "extra_jul": extra_jul, "extra_dec": extra_dec,
    }, index=bal.index)


def build_payday_phase_and_distances(cal_df):
    """Precompute signed payday-cycle phase (-14..+15) and days elapsed since previous payday."""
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


# %%
# ---- Business-Day Axis, Pre-Computations & Weekend Forward-Fill Helpers ------
cal_bd_all = cal_table[cal_table["is_business_day"]].copy()
bd_dates = cal_bd_all.index
hist_bd_mask = ~cal_table.loc[dates, "is_weekend"].to_numpy()
hist_bd_cols = np.flatnonzero(hist_bd_mask)
B_bd_hist = B[:, hist_bd_cols]
bd_hist_dates = dates[hist_bd_cols]

bd_dom = bd_dates.day.to_numpy(dtype=np.int32)
bd_dow = bd_dates.dayofweek.to_numpy(dtype=np.int32)
cal_bd_all["is_last_2bday"] = (cal_bd_all["bday_to_end"].fillna(-99) >= -1)
X_cal_bd = cal_bd_all[["is_last_2bday", "is_day8_rule", "is_extra_month"]].to_numpy(dtype=float)

all_pos_in_cal = {d: i for i, d in enumerate(all_dates)}
bd_to_cal_idx = np.array([all_pos_in_cal[d] for d in bd_dates], dtype=int)
signed_phase_bd = signed_phase[:, bd_to_cal_idx]
days_since_bd = days_since_mat[:, bd_to_cal_idx]


def bday_horizon_info(e_cal):
    """Map calendar cut column `e_cal` to historical business-day count and future weekday indicator."""
    cut_cal_date = dates[e_cal - 1]
    e_bd = int(np.searchsorted(bd_hist_dates, cut_cal_date, side="right"))
    fut_cal = pd.date_range(cut_cal_date + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    fut_is_bd = fut_cal.dayofweek < 5
    return e_bd, fut_is_bd, int(fut_is_bd.sum())


def ffill_weekends_from_bd(F_bd, e_cal, fut_is_bd):
    """Expand Monday–Friday business-day forecasts across weekends via Friday close forward-fill."""
    out = np.empty((N_ACC, HORIZON), dtype=float)
    cur = B[:, e_cal - 1].copy()
    p = 0
    for h in range(HORIZON):
        if fut_is_bd[h]:
            cur = F_bd[:, p]
            p += 1
        out[:, h] = cur
    return out


# %%
# ---- Near-Zero Segment: Strict Causal Spike-Cleaned Business-Day Profile -----
Q_GRID, S_GRID = [0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 0.5]


def detect_reverting_spikes(T, half_win=11, k_thr=6.0, max_rev_days=2, rev_tol=0.35):
    """Vectorised Hampel detector on daily moves requiring reversion near T[t-1] within `max_rev_days`."""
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


def recent_range_guard(G, T, days=22):
    lo, hi = np.nanmin(T[:, -days:], 1)[:, None], np.nanmax(T[:, -days:], 1)[:, None]
    return np.where(G != 0, np.clip(G, lo, hi), 0.0)


def aligned_bd_profile(T_bd, end_bd, h_bd, aids, tol=1, fallback_tol=2, mask=None):
    """Payday-aligned weighted median profile on business days with day-of-month fallback."""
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


def near_bd_forecast(e_cal, e_bd, h_bd, m_nz, guard=ADOPTED_GUARDS):
    """Strictly causal spike-cleaned payday-aligned near-zero forecast on Monday–Friday business days."""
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
    if guard[0]:
        G = recent_range_guard(G, Tc, days=22)
    return G


# %%
# ---- Stable Positive (Business-Day SARIMAX) & Volatile Positive (LightGBM) --
CAL_COLS_BD_SARIMAX = ["is_last_2bday", "is_day8_rule", "is_extra_month"]
CAND_ORDERS_SARIMAX = [(0, 1, 0), (0, 1, 1), (1, 1, 1)]
FIT_BDAYS = 260

WEIGHT_CAP = 10.0
GBM_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)
ZERO_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
_bd_profile_cache = {}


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


def _sarimax_one_sm(acc_id, y_vals, X_tr, X_fut, steps):
    warnings.filterwarnings("ignore")
    y_fin = np.asarray(y_vals, dtype="float64")
    fb = np.repeat(y_fin[-1], steps)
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
                fc = np.asarray(fit.forecast(steps=steps, exog=Xf), dtype="float64")
                if np.all(np.isfinite(fc)) and np.max(np.abs(fc)) <= hi_b:
                    best_aicc, best_fc = float(fit.aicc), fc
        except Exception:
            continue
    return (acc_id, best_fc, False) if best_fc is not None else (acc_id, fb, True)


def sarimax_bd_forecast(e_cal, mask, h_bd, e_bd, fit_bdays=FIT_BDAYS):
    """Per-account business-day SARIMAX (260 bdays + calendar & causal payday regressors) with stability guard."""
    out = np.repeat(B[:, e_cal - 1:e_cal], h_bd, 1).astype(float)
    ids = np.where(mask)[0]
    if len(ids) == 0:
        return out, 0
    aids = cached_anchor_ids(e_cal)
    hits = 0
    pseudo_ds = pd.bdate_range("2020-01-01", periods=e_bd + h_bd)
    try:
        df_parts, x_fut_parts = [], []
        for acc_i in ids:
            s0 = max(0, e_bd - fit_bdays)
            yr = pd.Series(B_bd_hist[acc_i, s0:e_bd]).ffill().to_numpy()
            fin = np.isfinite(yr)
            if fin.sum() < 20:
                continue
            ct = np.arange(s0, e_bd)[fin]
            d_tr = {"unique_id": int(acc_i), "ds": pseudo_ds[ct], "y": yr[fin]}
            d_fu = {"unique_id": int(acc_i), "ds": pseudo_ds[e_bd:e_bd + h_bd]}
            for ci, cn in enumerate(CAL_COLS_BD_SARIMAX):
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
                else:
                    hits += 1
            return out, hits
    except Exception:
        pass
    tasks = []
    for acc_i in ids:
        s0 = max(0, e_bd - fit_bdays)
        yr = pd.Series(B_bd_hist[acc_i, s0:e_bd]).ffill().to_numpy()
        fin = np.isfinite(yr)
        if not fin.any():
            continue
        ct = np.arange(s0, e_bd)[fin]
        aid = int(aids[acc_i])
        pt = (days_since_bd[aid, ct] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((len(ct), 1))
        pf = (days_since_bd[aid, e_bd:e_bd + h_bd] <= 1).astype(float)[:, None] if aid >= 0 else np.zeros((h_bd, 1))
        tasks.append((int(acc_i), yr[fin], np.hstack([X_cal_bd[ct], pt]), np.hstack([X_cal_bd[e_bd:e_bd + h_bd], pf])))
    for acc_i, fc_arr, hit in Parallel(n_jobs=N_JOBS)(delayed(_sarimax_one_sm)(a, yv, xt, xf, h_bd) for a, yv, xt, xf in tasks):
        out[acc_i] = fc_arr
        hits += int(hit)
    return out, hits


def bd_dom_profile(e_bd, h_bd, M_bd=260, tol=2):
    """Business-day calendar profile used as a covariate inside volatile-segment LightGBM."""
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
        return np.repeat(B[:, e_cal - 1:e_cal], h_bd, 1).astype(float), np.nan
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
    return np.where(np.abs(F_out) < c_best * typ_e[:, None], 0.0, F_out), c_best


# %%
# ---- Structural Break Detector (PELT l1): Drained-and-Stopped Override -------
MIN_SIZE = 30
JUMP = 5
PEN_CHOSEN = 5.0
NOISE_WINDOW = 365
LARGE_UNITS = 3.0
PEAK_MAX_DAYS = 90
PEAK_RETURN = 0.25
TREND_MIN_STEPS = 3
TREND_MAX_GAP = 120
RECENT_DAYS = 7
RECENT_BLIND = MIN_SIZE
RECENT_REF_DAYS = 90
SPEED_WINDOW = 30
ACTIVITY_DAYS = 90
ACTIVITY_AFTER_DAYS = 365
RETURN_SHARE = 0.25
RETURN_DAYS = 180
LEFT_MAX = 0.10
STOP_RATIO = 0.5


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
        g["normal_movement"] = noise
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
    return {
        "ACCOUNT_ID": int(acc_id), "cut_date": str(cut_date.date()),
        "event_start": str(pd.Timestamp(last_ds["start"]).date()),
        "provisional": bool(last_ds["type"] == "recent change"),
        "level_before_eur": round(float(last_ds["level_before"]), 2),
        "level_after_eur": round(float(last_ds["level_after"]), 2),
        "last_balance_eur": round(float(x.iloc[-1]), 2),
    }


def detect_drained_stopped(e):
    cut_date = dates[e - 1]
    hits = Parallel(n_jobs=N_JOBS)(delayed(_account_drained_check)(a, cut_date) for a in bal.index)
    records = [r for r in hits if r is not None]
    flagged_ids = {r["ACCOUNT_ID"] for r in records}
    mask = np.array([int(a) in flagged_ids for a in bal.index], dtype=bool)
    return mask, pd.DataFrame(records)


def detect_slow_drains(e, drained_mask=None, seg_labels=None, window=90):
    """Monotonic slow-drain ramp detector (Mann-Kendall + Theil-Sen, risk monitoring only — never overrides forecasts)."""
    cut_date = dates[e - 1]
    T_w = B[:, max(0, e - window):e]
    rows = []
    mask = np.zeros(N_ACC, dtype=bool)
    drop_arr = np.full(N_ACC, np.nan)
    tau_arr = np.full(N_ACC, np.nan)
    slope_arr = np.full(N_ACC, np.nan)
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
        slope = float(theilslopes(yv, t_x).slope)
        if slope >= 0:
            continue
        mask[i] = True
        drop_pct = round(100.0 * drop / start_lvl, 1)
        drop_arr[i] = drop_pct
        tau_arr[i] = round(float(tau), 3)
        slope_arr[i] = round(slope, 2)
        rows.append({
            "ACCOUNT_ID": int(bal.index[i]),
            "cut_date": str(cut_date.date()),
            "segment_at_cut": str(seg_labels[i]) if seg_labels is not None else "unknown",
            "start_level_eur": round(start_lvl, 2),
            "end_level_eur": round(end_lvl, 2),
            "last_balance_eur": round(last_v, 2),
            "drop_pct": drop_pct,
            "kendall_tau": round(float(tau), 3),
            "p_value": round(float(pval), 6),
            "theil_sen_slope_eur_day": round(slope, 2),
            "applied_to_point_forecast": False,
        })
    sd_df = pd.DataFrame(rows)
    if len(sd_df):
        sd_df = sd_df.sort_values(["drop_pct", "theil_sen_slope_eur_day"], ascending=[False, True]).reset_index(drop=True)
    return mask, {"drop_pct": drop_arr, "tau": tau_arr, "slope": slope_arr}, sd_df


def run_locked_pipeline(e):
    """Run the full business-day segmented forecasting pipeline strictly on history B[:, :e]."""
    T = B[:, :e]
    seg = segments_cv(T, CV_THRESHOLD)
    drained, drained_df = detect_drained_stopped(e)
    e_bd, fut_is_bd, h_bd = bday_horizon_info(e)

    nz = seg == "near-zero / overdraft"
    st = seg == "stable positive"
    vo = seg == "volatile positive"

    F = np.repeat(T[:, -1:], HORIZON, 1).astype(float)      # dormant segment: last observed balance
    if nz.any():
        F[nz] = ffill_weekends_from_bd(near_bd_forecast(e, e_bd, h_bd, nz, ADOPTED_GUARDS), e, fut_is_bd)[nz]
    if st.any():
        st_bd, ghits = sarimax_bd_forecast(e, st, h_bd, e_bd)
        F[st] = ffill_weekends_from_bd(st_bd, e, fut_is_bd)[st]
    else:
        ghits = 0
    if vo.any():
        vo_bd, c_best = volatile_bd_forecast(e, e_bd, h_bd, vo)
        F[vo] = ffill_weekends_from_bd(vo_bd, e, fut_is_bd)[vo]
    else:
        c_best = np.nan
    if drained.any():
        F[drained] = T[drained, -1:]

    return F, seg, drained, {"sarimax_guard_hits": ghits, "gbm_zero_c": c_best, "drained_df": drained_df}


# %% [markdown]
# ## 5. Historical Validation, Metric Trade-Offs, and Non-Parametric Prediction Intervals
#
# ### 5.1 Rolling-Origin Performance vs. Naive Baseline
#
# **Method.** We run the final pipeline on the four tuning windows and on December 2022 (`2022-12-02` to
# `2022-12-31`), which was kept out of the tuning, and compare every metric with the last balance.
#
# **Purpose & Metric Trade-Off.** With the error `|A - F| / (|A| + €1)`, forecasting €0 for a balance close to zero
# costs at most about 100% on that day, while forecasting a positive balance that then falls to zero can cost
# thousands of percent. The forecast that minimises this MAPE therefore outputs €0 on most days of the near-zero
# accounts (80.0% to 80.3% in the business-day pipeline; 86.2% to 93.5% when `|A| < €10`). As a result, a negative
# point forecast finds only 17.9% to 21.1% of the overdraft episodes (with 94.7% to 99.3% precision), whereas the last
# balance finds 36.5% to 44.4% and has a lower euro error in that segment (`€495–€637` against `€833–€841` MAE in the
# calendar-day audits). If the bank later prefers euro error to MAPE, a ready variant trains the global LightGBM on
# all positive accounts at `CV = 0.3` and cuts the tuning MAE to `€2,626.0` (`MASE 1.04`, `69.38%` median MAPE,
# `559.35%` official MAPE).
#
# ### 5.2 Empirical Non-Parametric Prediction Intervals & Overdraft Risk Calibration
#
# **Method.** The residual checks were run in notebook 03 on the 138 accounts that were stable under the earlier
# threshold of 0.5; with the final threshold of 0.3 there are 76 to 84 stable accounts, depending on the cut. The
# ARIMA and SARIMAX models leave little autocorrelation (92.75% pass the Ljung–Box test at lag 7; 81.88% at lag 14),
# but **none passes the Jarque–Bera test of normality** (median skewness 3.74, median excess kurtosis 99.3). Normal
# `±1.96 σ` bands would therefore be wrong. Instead we build **intervals from past errors**. At cut `e`, each
# account's scale is `scale_i = max(median(|B_{i, e-90:e}|), €10)`. The past errors divided by that scale, `(A_{i,h} -
# F_{i,h}) / scale_i`, are pooled from the four tuning windows by segment and by horizon (days 1–7, 8–15 and 16–30).
# Their quantiles (`[q10, q90]` for 80%, `[q025, q975]` for 95%) give bands that need not be symmetric, and the daily
# probabilities of overdraft `P(B_{i,h} < 0)`, which we check on December 2022.

# %%
t0_val = time.perf_counter()
val_fc, val_seg, val_dr, val_diag = {}, {}, {}, {}
for o in origins:
    e = cut[o]
    val_fc[o], val_seg[o], val_dr[o], val_diag[o] = run_locked_pipeline(e)
    print(f"Cut {o.date()} -> {fold_name(o)}: drained={int(val_dr[o].sum())}, "
          f"sarimax_guard_hits={val_diag[o]['sarimax_guard_hits']}, zero_c={val_diag[o]['gbm_zero_c']}")

actual = {o: B[:, cut[o]:cut[o] + HORIZON] for o in origins}
naive = {o: np.repeat(B[:, cut[o] - 1:cut[o]], HORIZON, 1) for o in origins}

val_rows, nv_rows = [], []
for o in origins:
    ev_all = evaluate(actual[o], val_fc[o], naive[o])
    ev_wo = metrics_without_top(actual[o], val_fc[o], naive[o])
    nv_all = evaluate(actual[o], naive[o], naive[o])
    nv_wo = metrics_without_top(actual[o], naive[o], naive[o])
    grp_lbl = "Tuning fold" if o in TUNING else "Reserved fold"
    val_rows.append({"window": grp_lbl, "fold_start": fold_name(o), "version": "all accounts", "accounts": N_ACC, **ev_all})
    val_rows.append({"window": grp_lbl, "fold_start": fold_name(o), "version": "without largest contributor", "accounts": N_ACC - 1, **ev_wo})
    nv_rows.append({"window": grp_lbl, "model": "Naive (last balance)", "version": "all accounts", **nv_all})
    nv_rows.append({"window": grp_lbl, "model": "Naive (last balance)", "version": "without largest contributor", **nv_wo})

val_df = pd.DataFrame(val_rows)
val_summary = pd.concat([
    val_df[val_df.window == "Tuning fold"].groupby(["window", "version"], sort=False)[METRICS].mean().reset_index(),
    val_df[val_df.window == "Reserved fold"][["window", "version", *METRICS]],
], ignore_index=True)

nv_df = pd.DataFrame(nv_rows)
nv_summary = pd.concat([
    nv_df[nv_df.window == "Tuning fold"].groupby(["window", "model", "version"], sort=False)[METRICS].mean().reset_index(),
    nv_df[nv_df.window == "Reserved fold"][["window", "model", "version", *METRICS]],
], ignore_index=True)
pipe_cmp = val_summary.copy()
pipe_cmp.insert(1, "model", "Final segmented pipeline")
benchmark_cmp = pd.concat([nv_summary, pipe_cmp], ignore_index=True).sort_values(["window", "version", "model"], ascending=[False, True, False])

print(f"\nHistorical validation completed in {time.perf_counter() - t0_val:.1f}s — Benchmark vs Final Pipeline:")
display(benchmark_cmp.set_index(["window", "version", "model"]).round(2))

# Segment breakdown across historical cuts (tracks dormant incidence for large-dataset verification)
seg_audit_rows = []
for o in origins:
    dm = val_seg[o] == "dormant"
    row = {"cut": str(o.date()), "fold_start": fold_name(o), "dormant_accounts": int(dm.sum()),
           "near_zero": int((val_seg[o] == "near-zero / overdraft").sum()),
           "stable_positive": int((val_seg[o] == "stable positive").sum()),
           "volatile_positive": int((val_seg[o] == "volatile positive").sum()),
           "drained_override": int(val_dr[o].sum())}
    if dm.any():
        ev_d = evaluate(actual[o][dm], val_fc[o][dm], naive[o][dm])
        row["dormant_MAPE_official"] = round(ev_d["MAPE (official)"], 2)
        row["dormant_MAE_EUR"] = round(ev_d["MAE (EUR)"], 2)
    else:
        row["dormant_MAPE_official"] = np.nan
        row["dormant_MAE_EUR"] = np.nan
    seg_audit_rows.append(row)
seg_audit_df = pd.DataFrame(seg_audit_rows)
display(seg_audit_df)

save_result(val_summary, "04_validation_summary", "Final business-day pipeline verification: 4-fold tuning mean and untouched reserved fold", index=False)
save_result(seg_audit_df, "04_segment_audit", "Segment counts and dormant-cohort metrics across historical cuts", index=False)

# Downstream decision consistency check on the business-day pipeline
nz_audit_rows = []
for w_lbl, f_list in [("Tuning folds (4-fold mean)", TUNING), ("Reserved fold (2022-12-02)", [RESERVED])]:
    zero_shares, sign_matches = [], []
    for o in f_list:
        m_nz = val_seg[o] == "near-zero / overdraft"
        a_nz, fc_nz = actual[o][m_nz], val_fc[o][m_nz]
        zero_shares.append(100.0 * float(np.nanmean(fc_nz == 0.0)))
        sign_matches.append(100.0 * float(np.nanmean((fc_nz >= 0) == (a_nz >= 0))))
    nz_audit_rows.append({
        "window": w_lbl,
        "near_zero_exact_zero_fc_pct": round(float(np.mean(zero_shares)), 2),
        "near_zero_nonneg_sign_match_pct": round(float(np.mean(sign_matches)), 2),
        "total_sarimax_guard_hits": int(sum(val_diag[o]["sarimax_guard_hits"] for o in f_list)),
        "drained_accounts_flagged": str([int(val_dr[o].sum()) for o in f_list]),
    })
print("\nDownstream decision consistency audit (business-day pipeline):")
display(pd.DataFrame(nz_audit_rows))

# %%
# ---- Non-Parametric Empirical Prediction Interval Calibration & Reserved Check
HORIZON_BANDS = [(0, 7, "days 1-7"), (7, 15, "days 8-15"), (15, 30, "days 16-30")]
SCALE_FLOOR_EUR = 10.0
MIN_POOL_RESID = 30
CDF_KNOTS = np.linspace(0.005, 0.995, 199)


def account_scale_at(e):
    return np.maximum(np.nanmedian(np.abs(B[:, max(0, e - 90):e]), axis=1), SCALE_FLOOR_EUR)


def _h_band(h):
    for h0, h1, lbl in HORIZON_BANDS:
        if h0 <= h < h1:
            return lbl
    return HORIZON_BANDS[-1][2]


def fit_empirical_calibrator(fold_list):
    """Fit empirical scale-normalised residual quantiles and CDF knots per (segment, horizon_band)."""
    pools = {}
    seg_pools = {}
    all_pools = {lbl: [] for _, _, lbl in HORIZON_BANDS}
    for o in fold_list:
        sc = account_scale_at(cut[o])
        seg = val_seg[o]
        A_f, F_f = actual[o], val_fc[o]
        for s_lbl in np.unique(seg):
            m = seg == s_lbl
            seg_pools.setdefault(s_lbl, [])
            for h0, h1, h_lbl in HORIZON_BANDS:
                res = ((A_f[m, h0:h1] - F_f[m, h0:h1]) / sc[m, None]).ravel()
                res = res[np.isfinite(res)]
                if len(res):
                    pools.setdefault((s_lbl, h_lbl), []).append(res)
                    seg_pools[s_lbl].append(res)
                    all_pools[h_lbl].append(res)

    table = {}
    for s_lbl in ("dormant", "near-zero / overdraft", "stable positive", "volatile positive"):
        seg_fb = np.concatenate(seg_pools[s_lbl]) if s_lbl in seg_pools and len(seg_pools[s_lbl]) else None
        for _, _, h_lbl in HORIZON_BANDS:
            raw_list = pools.get((s_lbl, h_lbl), [])
            arr = np.concatenate(raw_list) if len(raw_list) else None
            if arr is None or len(arr) < MIN_POOL_RESID:
                if seg_fb is not None and len(seg_fb) >= MIN_POOL_RESID:
                    arr = seg_fb
                elif "stable positive" in seg_pools and len(seg_pools["stable positive"]) and s_lbl == "dormant":
                    arr = np.concatenate(pools.get(("stable positive", h_lbl), seg_pools["stable positive"]))
                else:
                    arr = np.concatenate(all_pools[h_lbl])
            q025, q10, q50, q90, q975 = np.quantile(arr, [0.025, 0.10, 0.50, 0.90, 0.975])
            knots = np.quantile(arr, CDF_KNOTS)
            table[(s_lbl, h_lbl)] = {
                "n": int(len(arr)), "q025": float(q025), "q10": float(q10),
                "q50": float(q50), "q90": float(q90), "q975": float(q975), "knots": knots,
            }
    return table


def apply_empirical_intervals(F, seg, e, calibrator):
    """Apply empirical 80%/95% prediction bands and compute daily overdraft probabilities P(B_{i,h} < 0)."""
    sc = account_scale_at(e)
    lo80, hi80 = np.empty_like(F), np.empty_like(F)
    lo95, hi95 = np.empty_like(F), np.empty_like(F)
    p_od = np.empty_like(F)
    for h in range(HORIZON):
        h_lbl = _h_band(h)
        for s_lbl in np.unique(seg):
            m = seg == s_lbl
            cal = calibrator[(s_lbl, h_lbl)]
            lo80[m, h] = F[m, h] + cal["q10"] * sc[m]
            hi80[m, h] = F[m, h] + cal["q90"] * sc[m]
            lo95[m, h] = F[m, h] + cal["q025"] * sc[m]
            hi95[m, h] = F[m, h] + cal["q975"] * sc[m]
            p_od[m, h] = np.mean((F[m, h][:, None] + sc[m][:, None] * cal["knots"][None, :]) < 0.0, axis=1)
    return lo80, hi80, lo95, hi95, p_od


cal_emp_tuning = fit_empirical_calibrator(TUNING)
lo80_res, hi80_res, lo95_res, hi95_res, pod_res = apply_empirical_intervals(val_fc[RESERVED], val_seg[RESERVED], cut[RESERVED], cal_emp_tuning)

cov_rows = []
A_res = actual[RESERVED]
seg_res = val_seg[RESERVED]
for scope_lbl, m_sc in [("All accounts", np.ones(N_ACC, dtype=bool))] + [(s, seg_res == s) for s in ("near-zero / overdraft", "stable positive", "volatile positive", "dormant") if (seg_res == s).any()]:
    a_s = A_res[m_sc]
    cov80 = 100.0 * float(np.nanmean((a_s >= lo80_res[m_sc]) & (a_s <= hi80_res[m_sc])))
    cov95 = 100.0 * float(np.nanmean((a_s >= lo95_res[m_sc]) & (a_s <= hi95_res[m_sc])))
    w80_med = float(np.nanmedian(hi80_res[m_sc] - lo80_res[m_sc]))
    w95_med = float(np.nanmedian(hi95_res[m_sc] - lo95_res[m_sc]))
    cov_rows.append({
        "scope": scope_lbl, "accounts": int(m_sc.sum()),
        "coverage_80_pct": round(cov80, 2), "coverage_95_pct": round(cov95, 2),
        "median_width_80_EUR": round(w80_med, 2), "median_width_95_EUR": round(w95_med, 2),
    })
cov_df = pd.DataFrame(cov_rows)
print("\nReserved-fold (2022-12-02) empirical interval coverage (calibrated strictly on the 4 tuning folds):")
display(cov_df)

# Overdraft-episode alert evaluation inside near-zero / overdraft accounts on the reserved fold
nz_m_res = seg_res == "near-zero / overdraft"
act_od_nz = np.nanmin(A_res[nz_m_res], axis=1) < 0
p_od_max_nz = np.max(pod_res[nz_m_res], axis=1)
od_eval_rows = []
for strat_lbl, pred_flag in [
    ("Point forecast < 0 EUR (final pipeline)", np.nanmin(val_fc[RESERVED][nz_m_res], axis=1) < 0),
    ("Naive last balance < 0 EUR", np.nanmin(naive[RESERVED][nz_m_res], axis=1) < 0),
    ("Empirical P(overdraft 30d) >= 0.25", p_od_max_nz >= 0.25),
    ("Empirical P(overdraft 30d) >= 0.50", p_od_max_nz >= 0.50),
    ("Empirical lower 80% bound < 0 EUR", np.nanmin(lo80_res[nz_m_res], axis=1) < 0),
]:
    tp = int(np.sum(act_od_nz & pred_flag))
    fp = int(np.sum((~act_od_nz) & pred_flag))
    fn = int(np.sum(act_od_nz & (~pred_flag)))
    od_eval_rows.append({
        "strategy": strat_lbl,
        "flagged_accounts": int(pred_flag.sum()),
        "overdraft_precision_pct": round(100.0 * tp / max(tp + fp, 1), 1),
        "overdraft_recall_pct": round(100.0 * tp / max(tp + fn, 1), 1),
        "overdraft_accuracy_pct": round(100.0 * float(np.mean(act_od_nz == pred_flag)), 1),
    })
od_eval_df = pd.DataFrame(od_eval_rows)
print("Near-zero overdraft-episode detection on the reserved fold:")
display(od_eval_df)

save_result(cov_df, "04_empirical_interval_coverage", "Empirical 80%/95% prediction-interval coverage on the untouched reserved fold", index=False)
save_result(od_eval_df, "04_overdraft_risk_evaluation", "Overdraft alert recall and precision on near-zero accounts (reserved fold)", index=False)

# Benchmark comparison & overdraft detection visual (reserved fold)
res_nv_all = nv_df[(nv_df.window == "Reserved fold") & (nv_df.version == "all accounts")].iloc[0]
res_nv_wo = nv_df[(nv_df.window == "Reserved fold") & (nv_df.version == "without largest contributor")].iloc[0]
res_fn_all = val_df[(val_df.window == "Reserved fold") & (val_df.version == "all accounts")].iloc[0]
res_fn_wo = val_df[(val_df.window == "Reserved fold") & (val_df.version == "without largest contributor")].iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.5))
m_labels = ["Official MAPE", "MAPE (excl. top)", "Median MAPE", "MAPE |A|>=EUR 100"]
nv_vals = [float(res_nv_all["MAPE (official)"]), float(res_nv_wo["MAPE (official)"]), float(res_nv_all["median per-account MAPE"]), float(res_nv_all[M100])]
fn_vals = [float(res_fn_all["MAPE (official)"]), float(res_fn_wo["MAPE (official)"]), float(res_fn_all["median per-account MAPE"]), float(res_fn_all[M100])]
x_m = np.arange(len(m_labels))
b1 = axes[0].bar(x_m - 0.19, nv_vals, width=0.38, color="#9e9e9e", label="Naive (last balance)")
b2 = axes[0].bar(x_m + 0.19, fn_vals, width=0.38, color="#1f77b4", label="Final business-day pipeline")
for bars in (b1, b2):
    for bar in bars:
        h_v = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h_v + 4, f"{h_v:.1f}%", ha="center", va="bottom", fontsize=8)
axes[0].set_xticks(x_m)
axes[0].set_xticklabels(m_labels, rotation=10, ha="right")
axes[0].set(title="Reserved fold (Dec 2022): Baseline vs Final Pipeline", ylabel="percentage error (%)", ylim=(0, max(nv_vals) * 1.15))
axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
axes[0].grid(axis="y", alpha=0.25)

od_plot = od_eval_df[od_eval_df["strategy"] != "Empirical P(overdraft 30d) >= 0.50"].copy()
od_short = {
    "Point forecast < 0 EUR (final pipeline)": "Point forecast < 0",
    "Naive last balance < 0 EUR": "Naive last < 0",
    "Empirical P(overdraft 30d) >= 0.25": "Empirical P(od) >= 0.25",
    "Empirical lower 80% bound < 0 EUR": "Lower 80% bound < 0",
}
x_o = np.arange(len(od_plot))
r_bars = axes[1].bar(x_o - 0.19, od_plot["overdraft_recall_pct"], width=0.38, color="#d62728", label="Overdraft recall (%)")
p_bars = axes[1].bar(x_o + 0.19, od_plot["overdraft_precision_pct"], width=0.38, color="#ff9896", label="Overdraft precision (%)")
for bars in (r_bars, p_bars):
    for bar in bars:
        h_v = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h_v + 1.8, f"{h_v:.1f}%", ha="center", va="bottom", fontsize=8)
axes[1].set_xticks(x_o)
axes[1].set_xticklabels([od_short[s] for s in od_plot["strategy"]], rotation=12, ha="right")
axes[1].set(title="Near-zero overdraft detection (Reserved fold)", ylabel="rate (%)", ylim=(0, 118))
axes[1].legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
save_figure(fig, "04_model_evolution_and_overdraft_tradeoff")
plt.show()

# Coverage diagnostic plot
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.4))
h_steps = np.arange(1, HORIZON + 1)
cov80_h = [100.0 * float(np.nanmean((A_res[:, h] >= lo80_res[:, h]) & (A_res[:, h] <= hi80_res[:, h]))) for h in range(HORIZON)]
cov95_h = [100.0 * float(np.nanmean((A_res[:, h] >= lo95_res[:, h]) & (A_res[:, h] <= hi95_res[:, h]))) for h in range(HORIZON)]
axes[0].plot(h_steps, cov80_h, marker="o", ms=3.5, color="#1f77b4", label="Empirical 80%")
axes[0].plot(h_steps, cov95_h, marker="s", ms=3.5, color="#2ca02c", label="Empirical 95%")
axes[0].axhline(80.0, color="#1f77b4", ls="--", lw=1.0, alpha=0.7)
axes[0].axhline(95.0, color="#2ca02c", ls="--", lw=1.0, alpha=0.7)
axes[0].set(title="Reserved-fold coverage by forecast horizon", xlabel="horizon (days)", ylabel="coverage (%)", ylim=(40, 104))
axes[0].legend(frameon=False)
axes[0].grid(alpha=0.25)

x_c = np.arange(len(cov_df))
axes[1].bar(x_c - 0.18, cov_df["coverage_80_pct"], width=0.36, color="#1f77b4", label="80% empirical")
axes[1].bar(x_c + 0.18, cov_df["coverage_95_pct"], width=0.36, color="#2ca02c", label="95% empirical")
axes[1].axhline(80.0, color="#1f77b4", ls="--", lw=1.0, alpha=0.7)
axes[1].axhline(95.0, color="#2ca02c", ls="--", lw=1.0, alpha=0.7)
axes[1].set_xticks(x_c)
axes[1].set_xticklabels(cov_df["scope"], rotation=14, ha="right")
axes[1].set(title="Reserved-fold coverage by segment", ylabel="coverage (%)", ylim=(40, 110))
axes[1].legend(frameon=False, loc="upper center", ncol=2)
axes[1].grid(axis="y", alpha=0.25)
plt.tight_layout()
save_figure(fig, "04_empirical_interval_coverage")
plt.show()

# Sample reserved-fold fan charts across all four model regimes
res_dates = dates[cut[RESERVED]:cut[RESERVED] + HORIZON]
hist_res_dates = dates[cut[RESERVED] - 45:cut[RESERVED]]
res_sample = []
for cond, tag in [
    (seg_res == "stable positive", "Stable positive (Business-day SARIMAX)"),
    (seg_res == "volatile positive", "Volatile positive (Business-day LightGBM)"),
    (seg_res == "near-zero / overdraft", "Near-zero / overdraft (business-day spike-cleaned profile)"),
    (val_dr[RESERVED], "Drained & stopped (last-balance override)"),
]:
    hits = np.flatnonzero(cond)
    if len(hits):
        res_sample.append((int(hits[0]), tag))

if res_sample:
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.2))
    for ax, (idx_a, tag) in zip(axes.ravel(), res_sample):
        ax.plot(hist_res_dates, B[idx_a, cut[RESERVED] - 45:cut[RESERVED]], color="#555555", lw=1.2, label="History")
        ax.plot(res_dates, A_res[idx_a], color="#111111", lw=1.5, label="Actual Dec 2022")
        ax.plot(res_dates, val_fc[RESERVED][idx_a], color="#1f77b4", lw=1.6, label="Forecast")
        ax.fill_between(res_dates, lo95_res[idx_a], hi95_res[idx_a], color="#1f77b4", alpha=0.12, label="95% empirical band")
        ax.fill_between(res_dates, lo80_res[idx_a], hi80_res[idx_a], color="#1f77b4", alpha=0.25, label="80% empirical band")
        ax.axvline(RESERVED, color="grey", ls="--", lw=0.9)
        ax.axhline(0.0, color="#c44e52", ls=":", lw=0.8)
        ax.set_title(f"Account {bal.index[idx_a]} · {tag}", fontsize=9.5)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    plt.tight_layout()
    save_figure(fig, "04_reserved_fold_fan_charts")
    plt.show()

# %% [markdown]
# **Validation Conclusion.** In December 2022 the business-day pipeline lowers the official MAPE from 237.89% for the
# last balance to 75.55% (68.13% without the largest contributor) and the MAPE on balances of at least €100 from
# 72.23% to 54.50%. Two measures go the other way. The median per-account MAPE is 65.42%, better than the calendar-day
# pipeline (68.81%) but worse than the last balance (60.02%), and the mean absolute error is €2,744 against €1,243 for
# the last balance. The intervals built only from the tuning windows contain 74.74% of the December balances for a
# nominal 80% and 93.75% for a nominal 95%, slightly fewer than intended. The overdraft alert at `P(overdraft 30d) >=
# 0.25` finds 100% of the near-zero accounts that go negative, against 21.1% for a negative point forecast, but it
# flags 193 of the 198 near-zero accounts, and only 46.6% of the flagged accounts go negative, close to the 45.5%
# share of all near-zero accounts that do. So it hardly separates the accounts at risk from the others. A negative
# last balance does better (precision 97.6%, recall 44.4%, 74.2% of accounts classified correctly against 48.0% for
# the alert). The high tier `P >= 0.50` is precise (95.0%) but finds only 21.1% of these accounts, the same as a
# negative point forecast. Accounts held at their last balance by the drained-and-stopped override keep the error
# quantiles of their segment, so their upper bands allow for the account becoming active again.

# %% [markdown]
# ## 6. Final Production Run — January 2023 Forecasts (`2023-01-01` to `2023-01-30`)
#
# **Method.** With validation closed, we fit the complete pipeline again on all history up to `2022-12-31`
# (`FINAL_CUT`) and forecast the 30 daily balances from `2023-01-01` to `2023-01-30`. For the January intervals we
# pool the scaled errors of all five past windows, so that the December subsidies are represented, and we check the
# shape, the absence of missing values, the dates and the drained-account overrides with assertions.
#
# The total of the portfolio shown below should be read with care. Account 192 alone holds 62% of the total balance on
# 31 December 2022 (€6.7 of €10.9 million), so the path of the total mostly follows one account, and we did not
# validate forecasts of the total on the past windows. The fall it shows is not a forecast of the bank's deposits.

# %%
t0_prod = time.perf_counter()
F_jan23, seg_jan23, drained_jan23, diag_jan23 = run_locked_pipeline(FINAL_CUT)

# Calibrate final production empirical intervals across all five completed historical folds
cal_emp_full = fit_empirical_calibrator(origins)
lo80_jan23, hi80_jan23, lo95_jan23, hi95_jan23, pod_jan23 = apply_empirical_intervals(F_jan23, seg_jan23, FINAL_CUT, cal_emp_full)

# Integrity assertions on production matrices
assert F_jan23.shape == (N_ACC, HORIZON), f"Unexpected forecast shape: {F_jan23.shape}"
assert np.all(np.isfinite(F_jan23)), "Non-finite point forecasts found"
assert np.all(np.isfinite(lo80_jan23)) and np.all(np.isfinite(hi80_jan23)), "Non-finite 80% intervals found"
assert np.all(np.isfinite(lo95_jan23)) and np.all(np.isfinite(hi95_jan23)), "Non-finite 95% intervals found"
assert len(forecast_dates) == HORIZON and str(forecast_dates[0].date()) == "2023-01-01" and str(forecast_dates[-1].date()) == "2023-01-30"
if drained_jan23.any():
    assert np.allclose(F_jan23[drained_jan23], B[drained_jan23, -1:]), "Drained override mismatch"

p_df_final = detect_paydays(last_day)
p_od_30d = np.max(pod_jan23, axis=1)
od_tier = np.select([p_od_30d >= 0.50, p_od_30d >= 0.25], ["high (>=50%)", "moderate (25-50%)"], default="low (<25%)")

# Monotonic slow-drain risk flag computed AFTER F_jan23 is locked (strictly for risk monitoring — never alters forecasts)
slow_drain_mask, slow_drain_meta, slow_drain_df = detect_slow_drains(FINAL_CUT, drained_mask=drained_jan23, seg_labels=seg_jan23)

print(f"January 2023 production forecasts completed in {time.perf_counter() - t0_prod:.1f}s")
print("Segment breakdown at 2022-12-31:")
print(pd.Series(seg_jan23).value_counts().to_string())
print(f"Drained & stopped overrides (applied to forecasts): {int(drained_jan23.sum())} | Payday accounts detected: {int(p_df_final['has_payday'].sum())}")
print(f"Monotonic slow-drain flags (risk-report diagnostic only, NOT applied to forecasts): {int(slow_drain_mask.sum())}")
if len(slow_drain_df):
    display(slow_drain_df.head(10))
print(f"Total portfolio balance on 2022-12-31: EUR {np.nansum(B[:, -1]):,.2f} -> Mean Jan 2023 forecast total: EUR {F_jan23.sum(axis=0).mean():,.2f}")
print("Overdraft risk tiers for January 2023:")
print(pd.Series(od_tier).value_counts().to_string())

# Portfolio liquidity path and operational risk dashboard for January 2023
fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.4))
hist60_dates = dates[-60:]
tot_hist_m = np.nansum(B[:, -60:], axis=0) / 1e6
tot_fc_m = F_jan23.sum(axis=0) / 1e6
d8_jan = cal_table.loc["2023-01-01":"2023-01-31"].query("is_day8_rule").index[0]

axes[0].plot(hist60_dates, tot_hist_m, color="#222222", lw=1.6, label="Observed total (last 60d)")
axes[0].plot(forecast_dates, tot_fc_m, color="#1f77b4", lw=2.0, label="Projected Jan 2023 total")
axes[0].axvline(last_day, color="grey", ls="--", lw=1.0, label="Cut-off (2022-12-31)")
axes[0].axvline(d8_jan, color="#2ca02c", ls=":", lw=1.3, label=f"Day-8 pension rule ({d8_jan.date()})")
axes[0].set(title="Aggregate portfolio daily balance path", ylabel="total portfolio balance (EUR millions)")
axes[0].tick_params(axis="x", rotation=20)
axes[0].legend(frameon=False, fontsize=8.5, loc="best")
axes[0].grid(alpha=0.25)

risk_cats = [
    ("Low overdraft risk (<25%)", int((od_tier == "low (<25%)").sum()), "#2ca02c"),
    ("Moderate risk (25-50%)", int((od_tier == "moderate (25-50%)").sum()), "#ff7f0e"),
    ("High overdraft risk (>=50%)", int((od_tier == "high (>=50%)").sum()), "#d62728"),
    ("Slow-drain watch (risk only)", int(slow_drain_mask.sum()), "#9467bd"),
    ("Drained & stopped (override)", int(drained_jan23.sum()), "#8c564b"),
]
r_lbls = [c[0] for c in risk_cats][::-1]
r_cnts = [c[1] for c in risk_cats][::-1]
r_cols = [c[2] for c in risk_cats][::-1]
axes[1].barh(r_lbls, r_cnts, color=r_cols)
for i, v in enumerate(r_cnts):
    axes[1].text(v + max(r_cnts) * 0.02, i, f"{v} ({100 * v / N_ACC:.1f}%)", va="center", fontsize=8.5)
axes[1].set(title="January 2023 operational risk classification", xlabel="accounts", xlim=(0, max(r_cnts) * 1.28))
axes[1].grid(axis="x", alpha=0.25)
plt.tight_layout()
save_figure(fig, "04_jan2023_portfolio_risk_dashboard")
plt.show()

# Visualise 4 representative client accounts (capped sample for 10,000-account scalability)
sample_pick = []
for cond, lbl in [
    ((seg_jan23 == "stable positive") & (p_df_final["anchor_label"].to_numpy() == "dom_next:8"), "Stable pension (day-8 rule -> Jan 9)"),
    (seg_jan23 == "volatile positive", "Volatile positive (Business-day LightGBM)"),
    (seg_jan23 == "near-zero / overdraft", "Near-zero / overdraft (business-day spike-cleaned profile)"),
    (drained_jan23, "Drained & stopped (last-balance override)"),
]:
    hits = np.flatnonzero(cond)
    if len(hits):
        sample_pick.append((int(hits[0]), lbl))
    if len(sample_pick) == 4:
        break

if sample_pick:
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.5))
    hist_dates = dates[-60:]
    for ax, (idx_a, tag) in zip(axes.ravel(), sample_pick):
        acc_id = bal.index[idx_a]
        ax.plot(hist_dates, B[idx_a, -60:], color="#222222", lw=1.4, label="Observed (last 60d)")
        ax.plot(forecast_dates, F_jan23[idx_a], color="#1f77b4", lw=1.8, label="Jan 2023 point forecast")
        ax.fill_between(forecast_dates, lo95_jan23[idx_a], hi95_jan23[idx_a], color="#1f77b4", alpha=0.12, label="95% empirical band")
        ax.fill_between(forecast_dates, lo80_jan23[idx_a], hi80_jan23[idx_a], color="#1f77b4", alpha=0.25, label="80% empirical band")
        ax.axvline(last_day, color="grey", ls="--", lw=1.0)
        ax.axhline(0.0, color="#c44e52", ls=":", lw=0.9)
        ax.set_title(f"Account {acc_id} · {tag}\n30d P(overdraft) = {100 * p_od_30d[idx_a]:.1f}%", fontsize=9.5)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    plt.tight_layout()
    save_figure(fig, "04_jan2023_forecast_examples")
    plt.show()

# %% [markdown]
# ## 7. Submission Exports (`data/final/`)
#
# All final deliverables — 30-day point forecasts, 80% and 95% asymmetric prediction intervals, per-account overdraft risk
# summaries, drained-account overrides, and historical validation tables — are exported to CSV under `data/final/` and
# indexed in `00_index.csv`.

# %%
fc_cols = [str(d.date()) for d in forecast_dates]


def _wide_export(mat):
    return pd.DataFrame(np.round(mat, 2), index=bal.index, columns=fc_cols)


point_df = _wide_export(F_jan23)
lo80_df = _wide_export(lo80_jan23)
hi80_df = _wide_export(hi80_jan23)
lo95_df = _wide_export(lo95_jan23)
hi95_df = _wide_export(hi95_jan23)

risk_summary = pd.DataFrame({
    "segment": seg_jan23,
    "drained_and_stopped": drained_jan23,
    "slow_drain_risk": slow_drain_mask,
    "slow_drain_drop_pct": slow_drain_meta["drop_pct"],
    "slow_drain_tau": slow_drain_meta["tau"],
    "slow_drain_slope_eur_day": slow_drain_meta["slope"],
    "has_payday": p_df_final["has_payday"].to_numpy(),
    "payday_anchor": p_df_final["anchor_label"].to_numpy(),
    "last_balance_2022_12_31": np.round(B[:, -1], 2),
    "jan23_mean_fc": np.round(F_jan23.mean(axis=1), 2),
    "jan23_min_fc": np.round(F_jan23.min(axis=1), 2),
    "jan23_max_fc": np.round(F_jan23.max(axis=1), 2),
    "jan23_min_lo80": np.round(lo80_jan23.min(axis=1), 2),
    "jan23_min_lo95": np.round(lo95_jan23.min(axis=1), 2),
    "p_overdraft_30d": np.round(p_od_30d, 3),
    "overdraft_risk_tier": od_tier,
}, index=bal.index)

save_result(point_df, "04_jan2023_point_forecasts", "Final 30-day daily balance point forecasts (2023-01-01 to 2023-01-30, EUR)")
save_result(lo80_df, "04_jan2023_intervals_lo80", "Empirical 80% lower prediction bounds (2023-01-01 to 2023-01-30, EUR)")
save_result(hi80_df, "04_jan2023_intervals_hi80", "Empirical 80% upper prediction bounds (2023-01-01 to 2023-01-30, EUR)")
save_result(lo95_df, "04_jan2023_intervals_lo95", "Empirical 95% lower prediction bounds (2023-01-01 to 2023-01-30, EUR)")
save_result(hi95_df, "04_jan2023_intervals_hi95", "Empirical 95% upper prediction bounds (2023-01-01 to 2023-01-30, EUR)")
save_result(risk_summary, "04_jan2023_account_risk_summary", "Per-account Jan 2023 forecast summary, segment, payday anchor, overdraft risk, and slow-drain risk flag (risk monitoring only)")
save_result(diag_jan23["drained_df"], "04_jan2023_drained_accounts", "Accounts flagged as drained and stopped at 2022-12-31 (point forecast overridden to last balance)", index=False)
save_result(slow_drain_df, "04_jan2023_slow_drain_accounts", "Accounts flagged for monotonic slow depletion at 2022-12-31 (Mann-Kendall + Theil-Sen; risk monitoring only, NOT applied to point forecasts)", index=False)

index_table = pd.DataFrame(saved_files)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
index_table.to_csv(RESULTS_DIR / "00_index.csv", index=False)
display(index_table)
print(f"Total production notebook runtime: {(time.time() - t_start) / 60:.2f} min")

# %% [markdown]
# ## 8. Business Recommendations, Limitations, and Future Work
#
# ### 8.1 Operational Deployment Recommendations
#
# 1. **Risk Management (Overdraft Alerts, Drained Accounts, and Slow-Drain Screening):** Use the point forecasts for
#    planning measured in percentages. For overdraft alerts, a negative last balance is the sharpest signal we have.
#    The high tier (`>= 50%`) is precise but finds only about one in five of the accounts that go negative. The
#    moderate tier (`>= 25%`) flags almost every near-zero account, and most share the same probability, so it cannot
#    rank them. The `slow_drain_risk` flag adds an early warning of gradual falls
#    (`04_jan2023_account_risk_summary.csv` and `04_jan2023_slow_drain_accounts.csv`). The slow-drain flag never
#    changes a point forecast. Drained-and-stopped accounts (`152`, `328`) are held at their last balance.
# 2. **Proactive & Personalised Customer Service:** Anchor proactive liquidity nudges, credit-buffer offers, and savings
#    prompts around each customer's inferred payday settlement date (`bday_end`, `bday_start`, `dom_next`, or `dom_prev`)
#    and July/December subsidy flags — reaching `281/500` accounts (`56.2%`) ahead of foreseeable month-start outflows.
# 3. **Client Financial Planning Tools:** Present interactive mobile cash-flow charts pairing expected payday-aligned or
#    business-day SARIMAX trajectories with asymmetric 80% and 95% empirical uncertainty fans (`04_jan2023_intervals_*`),
#    avoiding misleading symmetric Gaussian intervals around skewed and heavy-tailed balances.
#
# ### 8.2 Limitations and Future Work
#
# - **Full-scale 10,000-account evaluation & dormant validation:** Only `1` account fell into the `dormant` segment on
#   the 500-account sample (`0` tuning account-folds). Re-running this notebook with `DATA_PATH` pointed to the
#   10,000-account evaluation dataset provides statistical power to audit dormant persistence empirically and stress-test
#   production runtime.
# - **Transaction-level & counterparty metadata:** Daily closing balances suffice to detect pass-through reversals,
#   step drains, gradual slow drains, and sustained overdrafts, but `6` of `14` compliance typologies (structured
#   smurfing across channels, mule networks, anomalous merchants) require gross credit/debit timestamps and counterparty
#   identifiers, enabling sequence autoencoders and graph neural networks.
# - **Next-generation probabilistic & net-flow architectures:** Since business-day re-indexing, strict causal Hampel
#   cleaning, slow-drain ramp screening, `asinh` transforms, and sigmoid soft-gating have now been empirically benchmarked,
#   longer-horizon research directions include (i) modelling net daily flows (`ΔB_t`) via two-part hurdle/zero-inflated
#   models, (ii) heavy-tailed (`Student-t`) state-space models robust to extreme kurtosis, (iii) multi-quantile global
#   deep learning or time-series foundation models (`TFT`, `Chronos`) generating `P10`/`P50`/`P90` directly, and
#   (iv) deploying a euro-weighted variant (e.g., all-positive soft-gated `LightGBM` achieving `MASE 1.04`) if commercial
#   priorities shift from MAPE toward absolute euro accuracy.
