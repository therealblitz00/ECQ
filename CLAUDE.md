# CLAUDE.md

Master's course project (EQC, FEP × Millennium BCP): forecast each account's daily balance for the **next 30 days**, scored by **MAPE**. Full brief in `problem-description.md`; plan, dates and checklists in `README.md`.

## Hard rules
- **Everything written to the project is in English** (code, comments, markdown, plots, reports). The user chats in Portuguese — replies in chat follow the user's language.
- **Each sprint deliverable is one self-contained `.ipynb`** that runs end-to-end with only the professor's CSV: no imports from local `.py` modules, no pre-built caches. All helper functions live in the notebook. The data path is a single `DATA_PATH` parameter in the first code cell.
- **Code must scale to the large dataset** (final evaluation; not yet in the repo; ~20× the medium one, i.e. ~10 000 accounts, ~80 MB CSV; run on the group's ThinkStation PGX — ARM64 Linux, NVIDIA GB10, 128 GB). Vectorise over the accounts × days matrix; no per-account Python loops in pandas where avoidable; per-account models run in parallel; N×N or per-account plots use a fixed random sample.
- **MAPE treatment of zero/near-zero actuals is unspecified** by the organisers — any choice must be explicit and justified in the notebook.

- **Every notebook is written as storytelling**, not as an AI-style report: plain prose in first person plural ("we"), each section opens with the question it answers and ends with what we learned and why it matters for the next step; sections connect to each other. Avoid "**Findings.**" labels, walls of bullets and bold, arrows (⇒), and long em-dash chains. Tables only where they genuinely help the reader.
- **After finishing any piece of work, check `README.md` and update it**: tick/add items in the Project Plan checklists, refresh "Key findings" if results changed, keep structure/setup sections accurate. Then commit and push to the `case-study-iii` branch (data is fictitious — pushing outputs is fine).

## Notebook workflow
1. Develop as a percent-format script `notebooks/NN_name.py` (`# %%` code cells, `# %% [markdown]` text cells).
2. Run it as a script on the small dataset, then medium.
3. Build and run the notebook in one step (macOS/Linux, from the project root):
   `source .venv/bin/activate` then `jupytext --to ipynb --execute --set-kernel eqc-case-study-iii notebooks/NN_name.py`
   (on Windows: `.venv\Scripts\activate`, same `jupytext` command).
The `.py` is the source of truth; never hand-edit the `.ipynb`.
Execution needs the venv kernel `eqc-case-study-iii` (registered user kernel; the default `python3` kernel is the system Python without the deps). Notebook 03 takes about 11 minutes on the medium dataset.

## Saved results (read these instead of re-running notebooks)
Each sprint notebook writes every analysis table to `data/sprintN/` via `save_result()`:
- `00_index.csv` — list of all files with descriptions; start here.
- `00_account_features.csv` — one row per account with all per-account results (Sprint 1).
- Files are prefixed with the notebook section number (e.g. `10_stationarity_per_account.csv`).
- `*prepared_balances*.csv` is the full prepared dataset (bank data) — git-ignored.

## Data
- `data/raw/small-dataset.csv` (50 accounts) — exactly the first 50 rows of `data/raw/medium-dataset.csv` (500 accounts).
- Wide format: `ACCOUNT_ID` + one column per day, 2020-01-02 → 2022-12-31 (1095 days).
- Known issues: ~1% missing, ~22% negative balances, a few exact zeros; balances often flat for days.

## Environment
- Python 3.13 venv in `.venv` (Python 3.14 is the system default — don't use it; some TS libraries lag). Pinned deps in `requirements.txt`.
- Development on macOS (Windows also works with the commands above); final runs on Linux ARM64 — avoid OS-specific paths (use `pathlib`, relative paths).

## Course methods (use their vocabulary)
EDA for time series; stationarity (ADF/KPSS) and ACF/PACF; decomposition and smoothing (STL, exponential smoothing); AR/ARMA/ARIMA/SARIMA and forecasting with SARIMA; multivariate time series; ML for time series.

## Schedule
Sprint 1 Data Preparation — 2026-11-19 · Sprint 2 Modelling — 2026-11-26 · Sprint 3 Anomalies + Optimizations — 2026-12-10 (postponed from 2026-12-03) · Final submission — 2026-12-17.

## Related repo
Previous course projects: GitHub `therealblitz00/ECQ` (branches `Projeto-I`, `parfois`; old branches archived as `archive/*` tags — never delete those tags).
