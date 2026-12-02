# Retail Sales Forecasting Using Data Mining Techniques

Academic Data Mining and Data Warehousing case study. Phase 1 covers dataset collection, understanding, EDA, preprocessing and validation. Phase 2 implements causal features, seven-day forecasting, model training and chronological evaluation. Phase 3 completes an evidence-gap review of the trading calendar, source coverage, and cancellation-to-sale linkage; operational readiness requires further analysis.

## Dataset

[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), Chen, D. (2015), DOI:10.24432/C5BW33. License: CC BY 4.0. Historical invoice lines from a UK online gift retailer, December 2010 to December 2011. Includes dates, quantities, products and prices. No store or category fields exist; customer country is not store location.

The target for later forecasting is daily SalesQuantity: positive paid merchandise units across the retailer. SalesRevenue in GBP is a secondary outcome. These are gross recorded sales, not net sales or unconstrained demand.

The pipeline downloads the [original archive](https://archive.ics.uci.edu/static/public/352/online+retail.zip) without authentication, preserves it and the workbook in data/raw/, and records a SHA-256 manifest. Manual alternative: use UCI's Download button, extract Online Retail.xlsx into data/raw/, then run the pipeline. No synthetic data is used.

## Structure

```text
data/raw/                    Original archive, workbook and manifest
data/processed/              Cleaned lines, exclusions audit and daily target
src/data.py                  Download, profiling, cleaning, aggregation
src/eda.py                   Nine descriptive figures
scripts/run_phase1.py        Full pipeline with validation assertions
scripts/build_notebooks.py   Rebuild notebook sources (clears outputs)
scripts/verify_notebooks.py  Execute the three Phase 1 notebooks
notebooks/01_*.ipynb          Understanding
notebooks/02_*.ipynb          Preprocessing
notebooks/03_*.ipynb          EDA
reports/figures/             Nine PNG figures
reports/tables/              Samples, statistics, comparisons and conflicts
reports/phase1_report.md     Actual findings and decisions
reports/preprocessing_summary.json  Numerical results
reports/verification.json    Notebook execution results
documentation/               Earlier setup records (historical)
```

Notebooks 04, 05_model_training, 06 and 07 implement Phase 2. The pre-existing 05_model_implementation.ipynb remains an unused legacy scaffold; use 05_model_training.ipynb instead. Earlier setup documentation's Walmart plan is superseded by this README and the Phase 1 report.

## Setup and execution (Windows PowerShell)

Run from this project folder. For a fresh installation with Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The current workspace already has a local Python installation and virtual environment because Python is absent from PATH. Use the explicit executable below. For exact package versions use requirements-lock.txt instead. With uv, package installation is also supported:

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts\run_phase1.py
```

Raw inputs are preserved; derived files are regenerated. Internet is required only for the initial download. Allow several minutes for Excel loading and notebook execution.

```powershell
$env:IPYTHONDIR = Join-Path (Get-Location) '.ipython'
$env:JUPYTER_RUNTIME_DIR = Join-Path (Get-Location) '.jupyter_runtime'
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name retail-sales-forecasting --display-name 'Python (Retail Sales Forecasting)'
.\.venv\Scripts\python.exe -m jupyter notebook
```

Select Python (Retail Sales Forecasting), then run notebooks 01, 02, 03. Notebook 02 runs the complete pipeline and notebook 03 displays figures. For automated execution:

```powershell
.\.venv\Scripts\python.exe scripts\verify_notebooks.py
```

CSV files do not preserve types: reload InvoiceNo, StockCode and CustomerID as strings and parse InvoiceDate/SalesDate as datetime. Blank daily targets mean unknown, not zero.

## Preprocessing and limitations

See [the Phase 1 report](reports/phase1_report.md) for measured statistics and decisions. SourceRow maps records to their Excel row. Exact duplicate rows keep the first occurrence, with ambiguity documented. Cancellations, invalid essential keys/dates, nonpositive or nonfinite values and non-merchandise codes are saved in excluded_records.csv with overlapping reasons. Stock-code format is a documented merchandise heuristic; review it if a product master becomes available.

Missing customer IDs/descriptions remain missing. No future-based description filling occurs. Eligible sales peaks remain; IQR outlier counts are descriptive. Dates are sorted chronologically. Daily gaps remain unknown, and boundary days are flagged. December 2011 is partial. About one annual cycle cannot establish reliable yearly seasonality.

Figures cover sales distribution, daily/monthly units, products, customer countries, weekday patterns, correlations, outliers and missingness. Store/category charts are unsupported. Revenue correlations are partly mathematical because revenue equals quantity times price.

Phase 1 fits no learned transformations or models. Phase 2 fits predictor imputation and linear-regression scaling within each chronological fitting period only. Full-history EDA is descriptive, not held-out evidence. Forecasts use shifted historical features. Same-day quantity/revenue and unknown future prices never enter predictors.

## Verification and remaining tasks

Pipeline assertions check partitioning, provenance, chronology, essential values, positive finite quantities/prices, duplicate handling, cancellation exclusion, daily aggregate reconciliation and CSV reload. Notebook execution results are saved in reports/verification.json. Raw/processed files and local runtime folders are ignored by Git.

Phase 2 is now implemented below. Phase 1 reports remain unchanged as historical deliverables; Phase 1 itself makes no predictive accuracy claims.

## Phase 2: train, evaluate and forecast

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\verify_phase2_notebooks.py
```

Run from this project root using the same virtual environment. The workflow needs no new download and typically takes about a minute; notebook verification reruns it. Dependencies for scikit-learn, XGBoost, statsmodels and joblib were already present; all are declared in requirements.txt. Exact versions are in requirements-lock.txt. No API keys or external services are needed.

The pipeline reads existing Phase 1 data and reruns its cleaning/aggregation **in memory** against the original workbook. It does not overwrite any Phase 1 output. A SHA-256 inventory in reports/phase2_phase1_manifest.json verifies preservation. The old run_phase1.py still rebuilds Phase 1 outputs; do not run it when byte-for-byte preservation is required. Run run_phase2.py for a nonmutating Phase 1 regression check.

New modules: src/feature_engineering.py, src/train_models.py, src/evaluate_models.py, src/forecast.py and src/phase2_reporting.py. New outputs:

- data/processed/daily_sales_features.csv: calendar, lag and shifted rolling features, target and chronological split labels.
- models/*_train.joblib and *_test.joblib: selected candidates and their fitted preprocessing at the train and train+validation stages.
- models/best_model_final.joblib: validation-selected family refitted through the reliable cutoff.
- reports/tables/model_comparison.csv: all metrics, validation ranking, parameters and training/refit timings.
- reports/tables/phase2_*: missing-date investigation, split counts, candidate results, validation/test predictions, horizon metrics and feature importance.
- reports/tables/future_sales_forecast.csv: next seven calendar days with cutoff, model and weekday-support flags.
- reports/figures/phase2_*.png: nine new figures; original nine figures are preserved.
- reports/phase2_report.md, phase2_selection.json, phase2_verification.json and phase2_notebook_verification.json: methodology, results and execution evidence.

The Phase 2 calendar is December 2, 2010 through December 8, 2011. Both uncertain boundary days are excluded. Train: December 2–August 18 (260 calendar days, 208 observed targets, 189 training rows after 28-day warmup); validation: August 19–October 13 (56 days, 47 observed targets); test: October 14–December 8 (56 days, 48 observed targets). No rows are shuffled.

The 69 missing targets remain unknown. All 53 Saturdays lack transactions, and the remaining gaps include holiday periods. This suggests a trading schedule but does not verify closure. Missing outcomes are never imputed or scored. Models impute only missing predictors using fitting-period medians and indicators. Seven-day recursive forecasts append predictions within the horizon, never actual future sales. At the next weekly origin, completed observations become available; model parameters remain fixed during each evaluation period.

All seven requested model families trained successfully. Random Forest was selected by validation MAE (7,690.89 units), before any test scoring. Its final observed-day test MAE is 5,015.23 units, RMSE 6,497.13, R² 0.4458 and WAPE 18.30%. These are dataset-specific historical results, not guaranteed future performance. See [the Phase 2 report](reports/phase2_report.md) for the complete model table, algorithms, hyperparameters, findings, assumptions and viva explanations.

The final forecast covers December 9–15, 2011 after cutoff December 8. December 9 partial raw observations are not used. Earlier full December days are valid for daily forecasting although the month is incomplete. Forecasts are fractional expected merchandise units and are clipped nonnegative. No future actuals, future accuracy or calibrated prediction intervals are claimed. Saturday values are explicitly flagged as unsupported extrapolation because there are no observed Saturday targets. Observed-day accuracy cannot validate missing-day or all-calendar-day demand.

Notebook order: 04_feature_engineering.ipynb, 05_model_training.ipynb, 06_model_evaluation.ipynb, 07_sales_forecasting.ipynb. Notebook 05 rebuilds Phase 2; 06 independently recomputes reported test metrics; 07 reloads the final model and verifies forecast equivalence. To regenerate notebook sources, run scripts/build_phase2_notebooks.py, which clears only Phase 2 notebook outputs; then execute the verification script. It preserves notebooks 01–03.

Remaining work: verify a trading calendar and data completeness, review exceptional gross-sale/return pairs, gather longer history and known-in-advance retail inputs, and calibrate uncertainty before operational use. The Phase 3 evidence-gap review documents the unresolved calendar, coverage and return-linkage questions.

## Local browser demo

The local UI demonstrates the existing Phase 2 fitted model without retraining it or changing the source dataset or Phase 1/Phase 2 artifacts. It loads `models/best_model_final.joblib`, recomputes the seven-day forecast, checks it against `reports/tables/future_sales_forecast.csv`, and displays predictions, evaluation metrics, the seasonal-naive baseline and limitations. This is a retrospective December 2011 forecast, not a current operational forecast.

On Windows, double-click `run_demo.cmd` from the extracted project folder. It uses the bundled CPython and project packages directly, avoiding the archived `.venv` launcher and Jupyter UI. If the browser does not open, use the local URL printed in the command window. Press Ctrl+C there to stop the demo. The server listens on loopback only and requires no additional package installation.
