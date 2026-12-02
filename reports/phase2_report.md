# Phase 2: feature engineering, training and seven-day forecasting

## Objective and data audit
Predict the next seven calendar days of positive paid merchandise units for this retailer, issuing a forecast after each origin day's complete records are available.
Phase 1 was rechecked in memory using the original workbook, without rewriting raw files or Phase 1 deliverables: {'raw_rows': 541909, 'cleaned_rows': 522504, 'excluded_rows': 19405, 'units': 5561280, 'unknown_days': 69, 'raw_hash': 'matches original manifest', 'phase1_functions': 'cleaning and aggregation reproduce saved files'}.
The primary file has 374 continuous calendar dates, 305 observed targets and 69 unknown targets. Date range: 2010-12-01 to 2011-12-09.
Revenue, transaction counts and observation flags are audited but never used as contemporaneous model predictors.

## Missing-day and incomplete-period policy
Missing days by weekday (Monday=0): {0: 6, 1: 1, 2: 1, 3: 1, 4: 4, 5: 53, 6: 3}. All 53 Saturdays have no records; other gaps cluster around holidays. A trading schedule is plausible but unverified. The training prefix alone also has no observed Saturday targets; this policy does not require test outcomes.
Unknown days remain NaN, not zero. No unknown target is fitted or scored. Historical features retain calendar positions; rolling means/std use available observations and count features describe their coverage. Pipelines impute missing predictors with fitting-period medians plus missingness indicators; outcomes are never imputed.
This means reported accuracy is conditional on days with recorded sales. It does NOT validate all-calendar-day demand, closure decisions, or sales on unknown days. Saturdays have no observed targets to learn/evaluate; their forecast values are extrapolations flagged in the output. Do not use them for stock orders without a verified trading calendar.
Both uncertain boundary dates (2010-12-01 and 2011-12-09) are excluded from the Phase 2 calendar. The chosen reliable cutoff is **2011-12-08**, the last nonboundary day, assumed complete. The final raw day ends at 12:50 and is not a full-day evaluation target. All Phase 1 values are unchanged.
December 2011 is an incomplete month, but earlier complete December days remain usable for a daily objective. No monthly totals or December seasonal comparisons are inferred. The forecast for December 9 deliberately does not use its partial raw actual.

## Features and causal timing
Calendar: day of week, day of month, month, year, ISO week number, quarter, weekend indicator. They are deterministically known in advance; no learned category encoding is required. Linear calendar encoding is simple and may imperfectly represent cyclic boundaries.
Historical: calendar-day lags 1, 7, 14, 28; shifted rolling means 7/14/28; shifted sample standard deviations 7/14/28; and available-history counts 7/14/28 (ObservedCount columns). All windows are shifted by one day before aggregation. At fitting time these counts measure actual observed history; during recursive forecasting they include the generated predictions now available in history. They do not claim that future actual sales have been observed. No revenue, transaction count, current-day quantity or future actual is a predictor.
The first 28 days form a history warmup. Training rows without observed targets are excluded. Engineered CSV includes all dates, target and Split for audit, but models use only the explicit feature whitelist. Features computed with later actuals in the audit CSV are NEVER used to produce multi-step validation/test forecasts.

## Chronological split
| Split | Start | End | CalendarDays | ObservedTargets | UnknownTargets | ObservedAfterWarmup |
| --- | --- | --- | --- | --- | --- | --- |
| train | 2010-12-02 | 2011-08-18 | 260 | 208 | 52 | 189 |
| validation | 2011-08-19 | 2011-10-13 | 56 | 47 | 9 | 47 |
| test | 2011-10-14 | 2011-12-08 | 56 | 48 | 8 | 48 |

Validation and test each contain eight full seven-day blocks. Whole-week sizing approximates 70/15/15 without shuffling. The ML regressors use 189 observed supervised targets after warmup; SARIMA uses the full training calendar with missing observations, and baselines use available history without a supervised warmup. Calendar day counts and scored observations are distinguished above.
For each candidate: fit once on training, forecast seven days from the day before validation begins, then move the origin forward seven days. At each new origin only completed prior blocks' observations become available. Within each seven-day block, recursive ML forecasts append predictions, never actual outcomes. Unknown historical days remain unknown. Baselines and SARIMA use the same dates, origins and scoring mask.
Small fixed candidate grids use chronological validation instead of additional cross-validation, limiting cost and repeated reuse of a short history. Hyperparameters and the winner are frozen in phase2_selection.json before test scoring. Every successful model is then refitted on train+validation for one final rolling-origin test evaluation. Test outcomes can update history at later test origins, as in weekly operations; no test outcome updates parameters or model selection. Scores therefore describe repeated seven-day forecasts, not a single 56-day forecast.
Final deployment refits ONLY the validation-selected family/parameters on all reliable history after test reporting. This final artifact is separate from train/test-stage artifacts. Re-running reproduces the protocol; repeated runs do not constitute independent new holdouts. Phase 1 full-history EDA was already visible, so the test is untouched by algorithmic tuning here, not a prospectively blind research study.

## Algorithms and hyperparameters
| Algorithm | How it works and suitability | Advantages, limitations and key parameters |
|---|---|---|
| Naive | Repeats the latest observed quantity for all seven days; tests whether complex models add value. | Transparent and cheap; ignores weekly patterns and trend. Unknown preceding days fall back to last observed quantity. |
| Seasonal Naive | Uses the value on the same calendar weekday one week earlier. | Strong weekly baseline; cannot adapt to trend or unknown prior-week targets. Missing weekly reference falls back to latest observed quantity at origin. |
| Linear Regression | Fits an additive linear relationship between calendar/history features and next-day quantity. | Easy to explain, extrapolates trend; sensitive to large orders, correlated predictors and nonlinear behavior. Median imputation, missing indicators and scaling are fitted on the fitting period only. |
| Decision Tree | Splits features into regions and predicts training-region average sales. | Captures nonlinear rules; unstable on small samples. Depth 3/5 and leaf minimum 8/5 constrain overfitting. |
| Random Forest | Averages 120 seeded trees built on resampled training observations. | Reduces tree variance; cannot naturally extrapolate and can still overfit correlated time features. Depth 4/8 and leaf minimum 5/3 are compared. |
| XGBoost | Adds shallow trees sequentially to correct previous errors under squared loss. | Captures interactions with regularization; small noisy history limits tuning. Depth 2/3, 80/140 trees, learning rate .05, lambda 5, row/column subsampling .9. |
| SARIMA | Models autocorrelation and a seven-calendar-day seasonal component using a state-space likelihood with missing observations. | Handles temporal structure without zero-filling outcomes; weekly gaps and short history weaken identification. Compare (1,0,0)(1,0,0,7) and (1,1,0)(0,1,1,7), no deterministic trend; reject nonconverged fits. |

All stochastic models use seed 42 and one worker. Trees/XGBoost use the same train-only median imputation as other ML models; only linear regression additionally scales inputs. Quantity forecasts are clipped at zero for every model before scoring and recursion; no actual sales peak is removed. SARIMA uses a fixed division by 1000 for numeric conditioning, with forecasts converted back to units. Unknown observations are handled by state-space likelihood, not zero-filling. Convergence warnings and failed candidates are recorded: [].

## Measured model comparison
| Model | ValidationRank | Validation_MAE | Validation_RMSE | Test_MAE | Test_MSE | Test_RMSE | Test_R2 | Test_WAPE | TrainingSeconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 1 | 7690.89 | 9723.73 | 5015.23 | 42212758.99 | 6497.13 | 0.45 | 18.30 | 0.11 |
| Linear Regression | 2 | 7720.72 | 9845.97 | 5977.15 | 58090045.56 | 7621.68 | 0.24 | 21.81 | 0.02 |
| Seasonal Naive | 3 | 8241.64 | 10577.64 | 6545.04 | 69382471.25 | 8329.61 | 0.09 | 23.89 | 0.00 |
| SARIMA | 4 | 8272.16 | 10912.77 | 6691.08 | 70558025.29 | 8399.88 | 0.07 | 24.42 | 0.05 |
| XGBoost | 5 | 8320.86 | 11001.95 | 5549.33 | 50511665.51 | 7107.16 | 0.34 | 20.25 | 1.35 |
| Decision Tree | 6 | 9162.84 | 11766.20 | 7185.14 | 78612410.22 | 8866.36 | -0.03 | 26.22 | 0.01 |
| Naive | 7 | 10841.26 | 13086.81 | 9086.56 | 126983859.40 | 11268.71 | -0.67 | 33.16 | 0.00 |

The CSV contains all validation and test MAE, MSE, RMSE, R², WAPE, scored counts, parameters, candidate fit time and refit time. Rank is based ONLY on validation MAE. Timing varies with hardware; TrainingSeconds is fitting time for the selected candidate trained on train only, not evaluation or the entire search.
MAE is average absolute unit error and the primary decision metric. MSE squares errors; RMSE restores unit scale and penalizes sales spikes. R² compares to the evaluated observations' mean and can be negative. WAPE = 100 × sum(abs(actual-predicted))/sum(abs(actual)); it is computed only for known targets with a positive denominator. No MAPE is used. Missing actuals are never replaced by zero. Horizon/weekday support is uneven because unknown dates are omitted; horizon tables include sample counts, and no accuracy is assigned where N=0.
**Selected model: Random Forest**, validation MAE 7,690.89 units. Its final test MAE is 5,015.23, RMSE 6,497.13, R² 0.4458, and WAPE 18.30%. No model was required to beat a baseline. All-model test results are reporting diagnostics and did not change the frozen selection.
The validation advantage over the runner-up is just 29.83 units of MAE: this small difference does not establish a statistically reliable ordering. On test, the chosen model's MAE is 23.37% lower than seasonal naive. The selected model's mean test residual (actual minus predicted) is 1,464.31 units and median absolute error is 4,030.40; positive mean residual indicates average underprediction. Average observed test sales are 27,401.52 units. Validation R² is negative for the selected model: it did not beat a constant set to the validation period's own mean, although that mean is unavailable in advance. Better test results after refitting do not erase this weakness or establish future reliability.

## Seven-day future forecast
| SalesDate | PredictedSalesQuantity | Horizon | WeekdayHasObservedHistory |
| --- | --- | --- | --- |
| 2011-12-09 00:00:00 | 31172.83 | 1 | True |
| 2011-12-10 00:00:00 | 21263.05 | 2 | False |
| 2011-12-11 00:00:00 | 19543.99 | 3 | True |
| 2011-12-12 00:00:00 | 31069.94 | 4 | True |
| 2011-12-13 00:00:00 | 33723.41 | 5 | True |
| 2011-12-14 00:00:00 | 33458.99 | 6 | True |
| 2011-12-15 00:00:00 | 33987.82 | 7 | True |

These are computed nonnegative point forecasts for 2011-12-09 through 2011-12-15, using data through 2011-12-08. They are historical-cutoff forecasts, not forecasts for today's date. Fractional values are expected quantities, not fabricated actual counts. There are no future actual values, future accuracy metrics, or calibrated prediction intervals. WeekdayHasObservedHistory=False marks unsupported weekday extrapolation.

## Results, business use and limitations
The validation-selected model provides a reproducible seven-day planning baseline, not a production inventory policy. Compare test errors against average sales and investigate large residuals before stock decisions. Weekly origins reflect an operational order cycle. Gross transactions can include later-cancelled exceptional orders; gross sales are not net demand, lost sales, or returns-adjusted quantities.
There is one retailer, about one annual cycle, few observed training days, unknown closure/coverage, no promotions/stockouts/weather inputs, and no categories or store IDs. Annual seasonality is not reliably identifiable; SARIMA uses only weekly seasonality. Time trends and product/customer mix may change. Tree impurity/gain feature importances are descriptive, can favor correlated/high-variation predictors, and do not prove causality. No model uncertainty interval is calibrated. Observed-day evaluation cannot establish accuracy for the missing-day population.

## Artifacts, execution and verification
Run `.venv/Scripts/python.exe scripts/run_phase2.py` from the project root. It preserves all original Phase 1 outputs and rebuilds Phase 2 engineered data, model artifacts, tables, figures and this report. Use requirements-lock.txt to recreate exact package versions. Joblib files should be loaded only from trusted project artifacts.
Source modules: feature_engineering.py, train_models.py, evaluate_models.py, forecast.py; reporting helpers in phase2_reporting.py. Notebooks 04_feature_engineering, 05_model_training, 06_model_evaluation and 07_sales_forecasting demonstrate the workflow. The pre-existing 05_model_implementation.ipynb is retained as a legacy scaffold; use 05_model_training.ipynb for Phase 2.
Saved model stages: *_train.joblib (train-only selected candidates), *_test.joblib (train+validation fits), best_model_final.joblib (selected model refit through reliable cutoff). Each bundle records family, parameters, cutoff and its fitted preprocessing/model. Baseline bundles store their rule rather than learned parameters; callers supply history.
New figures: phase2_01_periods.png, phase2_02_actual_vs_predicted.png, phase2_03_model_comparison.png, phase2_04_error_distribution.png, phase2_05_residual_analysis.png, phase2_06_feature_importance.png, phase2_07_horizon_performance.png, phase2_08_best_model_test.png, phase2_09_future_forecast.png. No original nine figure files were overwritten.
Verification: 37 Phase 1 files remain byte-identical; original-workbook cleaning and daily aggregation reproduce saved outputs; leakage perturbation, calendar lag, shifted window, split partition, train-only imputer, recursive feedback, equal scoring mask, nonnegative finite predictions, horizon length and saved-model reload checks passed. Six regression test groups cover these behaviors and independently reproduce metrics from saved predictions; logs are in phase2_tests.txt and phase2_test_verification.json. See phase2_verification.json and phase2_notebook_verification.json for pipeline/notebook execution details.
The recorded full pipeline runtime is 46.94 seconds. Versions: {'pandas': '2.3.3', 'numpy': '2.5.5', 'scikit-learn': '1.9.1', 'xgboost': '3.4.1', 'statsmodels': '0.14.6', 'joblib': '1.6.0'}.

## Technical references
- [Scikit-learn time-series evaluation](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split): chronological evaluation avoids training on future observations.
- [Scikit-learn lagged forecasting example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
- [Statsmodels SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html) and [missing-data state-space example](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_sarimax_internet.html).

## Remaining work
Verify the trading calendar and full-day coverage, review exceptional gross-sale/return pairs, collect longer history and known-in-advance operational inputs, and design robust uncertainty estimates before operational adoption. No frontend was created. Phase 3 requires explicit approval.
