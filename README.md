# House-Price Inflation and Construction-Cost Inflation in Türkiye: Who Follows Whom?

STAT 563 Multivariate Time Series Analysis, METU. Term project, Track A (empirical).
Team: X and Y.

**Research question.** Does house-price inflation follow construction-cost inflation in Türkiye, or the other way round, and does this link improve house-price forecasts?

The log price indices behave as I(2), so the analysis uses their monthly inflation rates. A relation between the price and cost *levels* would be an I(2) cointegration problem, which this project does not pursue.

## Folder layout

| Path | Content |
|---|---|
| `run_all.py` | Single entry point: runs steps 1–9 in order |
| `scripts/s01_…s09_*.py` | The nine analysis steps (one script each; see the mapping below) |
| `stat563/` | Shared code: data and transformations, VAR, Johansen/VECM, unit-root and break tests, forecasters, evaluation, output helpers |
| `stat563/config.py` | All settings in one place (seeds, horizons, lag limits, bootstrap sizes, Chronos-2 version) |
| `data/dataset_combined.xlsx` | The data used by the code (141 months × 4 series) |
| `data/EVDS_10-11-2026.xlsx` | The original EVDS download with the series descriptions |
| `requirements.txt` | Python package versions and the foundation model's name and revision |
| `outputs/` | Created by the code: `tables/*.csv`, `figures/*.pdf`, `run_log.txt`, `state.json` |
| `report/` | Report skeleton in the IEEE template (`STAT563_report_skeleton.docx`) and candidate references to check (`references_to_check.md`) |

## Data

Monthly, January 2015 – September 2026 (T = 141), all downloaded once on **10 November 2026**.

| Column | Series | Code | Unit | Source |
|---|---|---|---|---|
| V1 | Residential property price index (KFE) | TP.KFE.TR | index, 2023 = 100 | CBRT EVDS, https://evds3.tcmb.gov.tr |
| V2 | Interest rate on new TL housing loans | TP.KTF12 | % per year (monthly mean of weekly data) | CBRT EVDS |
| V3 | Mortgaged house sales, Türkiye | TP.AKONUTSAT2.KTRTOPLAM | dwellings | TurkStat, via CBRT EVDS |
| V4 | Construction cost index | table T2 | index, 2015 = 100 | TurkStat, https://data.tuik.gov.tr |

Because every forecast origin uses this single download (final, revised data), the forecast exercise is **pseudo-out-of-sample**.

## How to rerun the full analysis

```bash
git clone https://github.com/zynepdmir/multi_time_series_project.git
cd multi_time_series_project
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # CPU-only PyTorch: see requirements.txt
python run_all.py
```

`run_all.py` writes every table to `outputs/tables/*.csv`, every figure to `outputs/figures/*.pdf` (vector format) and the full console output to `outputs/run_log.txt`. The first run downloads Chronos-2 from Hugging Face (about 0.5 GB). To skip the foundation model, set `USE_CHRONOS = False` in `stat563/config.py`.

A single step can be rerun with `python scripts/sNN_….py`. Each step reads the decisions made by earlier steps from `outputs/state.json`: the plan, the lag orders, the rank and the LightGBM settings.

Seeds are fixed (`SEED = 563` in `stat563/config.py`). LightGBM runs deterministically on one thread, and Chronos-2 is pinned to one model revision.

## What each step does, and its outputs

| Script | Content | Tables (`outputs/tables/`) | Figures (`outputs/figures/`) |
|---|---|---|---|
| `s01_data_exploration.py` | Data, descriptive statistics, time plots, correlograms, cross-correlations, Tiao–Box symbols | `t01_*` | `fig01`–`fig07` |
| `s02_unit_roots.py` | ADF / PP / KPSS; seasonal unit roots (OCSB, Canova–Hansen); break-robust tests (one and two mean breaks with simulated critical values and power; Zivot–Andrews); I(1) decision | `t02_*` | `fig08` |
| `s03_cointegration.py` | Engle–Granger; levels-VAR lag order; Johansen (case 2, Reinsel–Ahn corrected); rank robustness; deterministic case; **Plan A / Plan B decision** | `t03_*` | – |
| `s04_vecm.py` | Plan A: β, α, LR tests on β and α (**who follows whom**), speed of adjustment, persistence profile, diagnostics, causality, Toda–Yamamoto on Z, impulse responses with bootstrap bands, long-run impact, FEVD, all 24 orderings, generalised IRFs | `t04_*` | `fig09`–`fig11` |
| `s05_var_infl.py` | Plan B: VAR in the inflation rates (VAR_infl), lag selection, residual checks, stability, CUSUM, zero restrictions, dummies | `t05_*` | `fig12`–`fig14` |
| `s06_causality.py` | Granger (F, wild bootstrap, by lag, joint, system), instantaneous causality, Toda–Yamamoto, other systems | `t06_*` | – |
| `s07_svar.py` | Recursive SVAR, over-identifying restrictions, impulse responses with bootstrap bands, FEVD, ordering sensitivity | `t07_*` | `fig15`–`fig17` |
| `s08_ml_setup.py` | LightGBM tuning (2015–2021 only); loading Chronos-2 | `t08_lgb_tuning` | – |
| `s09_forecast_evaluation.py` | Rolling-origin comparison of 12 models: accuracy (RMSE, MAE, MASE), Clark–West and Diebold–Mariano tests (HAC, h − 1 lags), pinball loss, coverage, sub-periods, sensitivity models, computing time, next-12-month forecasts | `t09_*` (main accuracy table: `t09_main_table`) | `fig18`–`fig24` |

Report figure and table numbers (Fig. 1, TABLE I, …) are assigned in the report. Fill this column in once the report is final:

| Report item | Output file |
|---|---|
| Fig. … | `outputs/figures/…pdf` |
| TABLE … | `outputs/tables/….csv` |

## Methods in brief

- **Plan A (VECM):** Z = (house-price inflation, loan rate, log sales, cost inflation); Johansen case 2 (constant restricted to the cointegrating space), centred seasonal dummies; lag order K = the smallest K ≥ 2 whose residuals pass the Edgerton–Shukur test; rank by the Reinsel–Ahn corrected trace test.
- **Plan B (VAR_infl):** a VAR in the inflation rates themselves: cost inflation, the change in the loan rate, sales growth and house-price inflation, with a constant and seasonal dummies. The rates are not differenced again. The lag order is the smallest stable p whose residuals pass the Breusch–Godfrey and Edgerton–Shukur tests.
- **Decision rule:** Plan A if no mean-break unit-root test rejects for either inflation rate, the rank is at least 1, and cointegration holds in at least half of the robustness checks. With these data Plan A is selected. The I(1) evidence is split, so both plans are estimated in full and both enter the forecast comparison.
- **Forecast comparison:**
  - Origins 2021-12 to 2026-08, step one month, with an expanding window (main) and an 84-month sliding window.
  - Horizons 1, 3, 6 and 12 months, with 57 / 55 / 52 / 46 origins.
  - Common target: the cumulative h-month log change of the KFE (×100), at identical origins for every model.
  - Every model is re-estimated at each origin, with lag orders, K and rank chosen inside the window.
  - Intervals use 9 quantiles: Gaussian for the random walk, ARIMA and AR; a bootstrap for the VAR-type models; quantile regression for LightGBM; and Chronos-2's own quantiles.
- **Models compared:** random walk with drift; Naive; MA3; ARIMA (auto-ARIMA); AR; AR_nest (AR with VAR_infl's lags); VAR_infl; VAR_dinfl (the VECM with α = 0); VECM; LightGBM; Chronos-2; Chronos-2 with covariates. Sensitivity models: the VECM with r = 1, K = 3 fixed, and VAR_infl with log sales in levels plus a trend.

## Hardware and run time

Two test runs of `python run_all.py`:
1. Linux, 2-core Intel Xeon CPU at 2.3 GHz, 8 GB RAM, no GPU, Python 3.13.
2. Windows 11, Intel CPU with 8 logical cores, no GPU, Python 3.12.

Both runs give identical results except for the ARIMA benchmark, whose errors differ in the third decimal between the two machines (for example, RMSE at h = 12 is 26.11 on run 1 and 26.15 on run 2). A run on Google Colab's free CPU took 5.3 minutes.

| | Run 1 | Run 2 |
|---|---|---|
| Full analysis (`python run_all.py`) | 2.3 minutes | 6.6 minutes |
| Rolling-origin comparison (step 9, 2 × 57 origins, 14 models) | 74 seconds | 255 seconds |
| LightGBM tuning (step 8) | 9 seconds | 36 seconds |
| Chronos-2: one-off model load (after download) | 3–30 seconds | 36 seconds |
| Per forecast origin: ARIMA | 0.27 seconds | 1.0 second |
| Per forecast origin: LightGBM (12 horizons, point + 9 quantiles at 4 horizons) | 0.16 seconds | 0.66 seconds |
| Per forecast origin: Chronos-2 (with covariates) | 0.07 (0.09) seconds | 0.15 (0.22) seconds |
| Per forecast origin: VECM / VAR models | under 0.01 seconds | about 0.01–0.02 seconds |

The exact per-model times of each run are saved in `outputs/tables/t09_cost.csv`, and the time per step in `outputs/tables/t00_runtime.csv`.
