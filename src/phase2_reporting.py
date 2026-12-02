"""Plots and academic explanations derived from computed results."""
import os
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
from src.feature_engineering import ROOT
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ALGORITHMS = '''| Algorithm | How it works and suitability | Advantages, limitations and key parameters |
|---|---|---|
| Naive | Repeats the latest observed quantity for all seven days; tests whether complex models add value. | Transparent and cheap; ignores weekly patterns and trend. Unknown preceding days fall back to last observed quantity. |
| Seasonal Naive | Uses the value on the same calendar weekday one week earlier. | Strong weekly baseline; cannot adapt to trend or unknown prior-week targets. Missing weekly reference falls back to latest observed quantity at origin. |
| Linear Regression | Fits an additive linear relationship between calendar/history features and next-day quantity. | Easy to explain, extrapolates trend; sensitive to large orders, correlated predictors and nonlinear behavior. Median imputation, missing indicators and scaling are fitted on the fitting period only. |
| Decision Tree | Splits features into regions and predicts training-region average sales. | Captures nonlinear rules; unstable on small samples. Depth 3/5 and leaf minimum 8/5 constrain overfitting. |
| Random Forest | Averages 120 seeded trees built on resampled training observations. | Reduces tree variance; cannot naturally extrapolate and can still overfit correlated time features. Depth 4/8 and leaf minimum 5/3 are compared. |
| XGBoost | Adds shallow trees sequentially to correct previous errors under squared loss. | Captures interactions with regularization; small noisy history limits tuning. Depth 2/3, 80/140 trees, learning rate .05, lambda 5, row/column subsampling .9. |
| SARIMA | Models autocorrelation and a seven-calendar-day seasonal component using a state-space likelihood with missing observations. | Handles temporal structure without zero-filling outcomes; weekly gaps and short history weaken identification. Compare (1,0,0)(1,0,0,7) and (1,1,0)(0,1,1,7), no deterministic trend; reject nonconverged fits. |
'''

def markdown_table(frame, decimals=2):
    # Avoid requiring tabulate for a simple portable Markdown report.
    columns = list(frame.columns)
    rows = ['| ' + ' | '.join(map(str, columns)) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |']
    for values in frame.itertuples(index=False, name=None):
        rows.append('| ' + ' | '.join(f'{value:.{decimals}f}' if isinstance(value, (float, np.floating)) else str(value) for value in values) + ' |')
    return '\n'.join(rows)

def figures(series, splits, comparison, predictions, forecasts, winner, final_bundle):
    output = ROOT / 'reports/figures'
    output.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid')
    names = []
    def save(stem, title, ylabel='Merchandise units'):
        figure = plt.gcf()
        if len(figure.axes) > 1:
            figure.suptitle(textwrap.fill(title, width=95), fontsize=13)
            figure.tight_layout(rect=[0, 0, 1, .91])
        else:
            plt.title(textwrap.fill(title, width=95))
            plt.ylabel(ylabel)
            plt.tight_layout()
        path = output / f'phase2_{stem}.png'
        plt.savefig(path, dpi=140)
        plt.close()
        names.append(path.name)
    plt.figure(figsize=(12, 4))
    plt.plot(series.index, series, color='black', linewidth=.9, label='Observed quantity; gaps unknown')
    for split, color in [('train', '#4477aa'), ('validation', '#ddaa33'), ('test', '#aa3377')]:
        plt.axvspan(splits[split].min(), splits[split].max(), alpha=.16, color=color, label=split)
    plt.legend(ncol=2)
    save('01_periods', 'Chronological periods: seven-day rolling forecast evaluation')
    test = predictions.loc[predictions.Split == 'test']
    fig, axes = plt.subplots(4, 2, figsize=(14, 13), sharex=True)
    for ax, (name, part) in zip(axes.ravel(), test.groupby('Model')):
        ax.plot(part.SalesDate, part.Actual, label='Actual (observed only)', color='black', linewidth=1)
        ax.plot(part.SalesDate, part.Predicted, label='Predicted', linewidth=1)
        ax.set_title(name)
        ax.tick_params(axis='x', rotation=30)
    for ax in axes.ravel()[test.Model.nunique():]:
        ax.set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Seven-day block forecasts on final test period', y=1.0)
    save('02_actual_vs_predicted', 'Common test dates; unknown actuals remain gaps')
    plt.figure(figsize=(11, 5))
    comparison.set_index('Model')[['Validation_MAE', 'Test_MAE']].plot.bar(ax=plt.gca())
    plt.xticks(rotation=25, ha='right')
    save('03_model_comparison', 'Ranking uses validation MAE only; test is final reporting', 'MAE (units)')
    best = test.loc[test.Model == winner].copy()
    observed = best.dropna(subset=['Actual']).copy()
    observed['Residual'] = observed.Actual-observed.Predicted
    plt.figure(figsize=(9, 4))
    sns.histplot(observed.Residual, bins=16, kde=False)
    plt.axvline(0, color='black', linestyle='--')
    save('04_error_distribution', f'{winner}: test residual distribution', 'Count of observed days')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(observed.Predicted, observed.Residual, s=25)
    axes[0].axhline(0, color='black', linestyle='--')
    axes[0].set_xlabel('Predicted quantity')
    axes[0].set_ylabel('Actual minus predicted')
    axes[1].plot(observed.SalesDate, observed.Residual, marker='.', linewidth=.8)
    axes[1].axhline(0, color='black', linestyle='--')
    axes[1].tick_params(axis='x', rotation=30)
    save('05_residual_analysis', f'{winner}: residual checks (observed targets only)', 'Residual units')
    # Importance is descriptive and comes from a supported selected-per-family model.
    importance_rows = []
    for name in ['Decision Tree', 'Random Forest', 'XGBoost']:
        path = ROOT / 'models' / f'{name.lower().replace(" ", "_")}_test.joblib'
        if not path.exists():
            continue
        import joblib
        pipeline = joblib.load(path)['estimator']
        feature_names = pipeline[:-1].get_feature_names_out()
        values = pipeline.named_steps['model'].feature_importances_
        importance_rows.extend({'Model': name, 'Feature': feature, 'Importance': value} for feature, value in zip(feature_names, values))
    importance = pd.DataFrame(importance_rows)
    importance.to_csv(ROOT / 'reports/tables/phase2_feature_importance.csv', index=False)
    if len(importance):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (name, part) in zip(axes, importance.groupby('Model')):
            top = part.nlargest(10, 'Importance').sort_values('Importance')
            ax.barh(top.Feature, top.Importance)
            ax.set_title(name)
        save('06_feature_importance', 'Tree impurity/gain importance: predictive association, not causality', 'Feature')
    plt.figure(figsize=(10, 5))
    for name, part in test.groupby('Model'):
        scores = part.dropna(subset=['Actual']).assign(Error=lambda frame: abs(frame.Actual-frame.Predicted)).groupby('Horizon').Error.mean()
        plt.plot(scores.index, scores, marker='o', label=name)
    plt.legend(fontsize=8, ncol=2)
    plt.xlabel('Days ahead from fixed weekly origin')
    save('07_horizon_performance', 'Test MAE by forecast horizon; unknown targets omitted', 'MAE (units)')
    plt.figure(figsize=(12, 4))
    plt.plot(best.SalesDate, best.Actual, color='black', label='Actual: observed days')
    plt.plot(best.SalesDate, best.Predicted, color='#4477aa', label='Seven-day forecasts')
    for origin in best.Origin.unique():
        plt.axvline(origin, alpha=.12, color='grey')
    plt.legend()
    save('08_best_model_test', f'Validation-selected model: {winner}; test results')
    plt.figure(figsize=(12, 4))
    tail = series.iloc[-35:]
    plt.plot(tail.index, tail, color='black', label='Historical actuals (unknown days are gaps)')
    plt.plot(forecasts.SalesDate, forecasts.PredictedSalesQuantity, '--o', color='#aa3377', label=f'{winner}: future forecast')
    unsupported = forecasts.loc[~forecasts.WeekdayHasObservedHistory]
    plt.scatter(unsupported.SalesDate, unsupported.PredictedSalesQuantity, marker='x', s=100, color='red', label='Weekday without observed training targets')
    plt.axvline(series.index.max(), color='grey', linestyle=':', label='Reliable cutoff')
    plt.legend(fontsize=8)
    save('09_future_forecast', 'Next seven calendar days; no future actuals or accuracy claims')
    return names

def write_report(series, daily, splits, comparison, forecasts, selection, verification):
    winner = comparison.loc[comparison.SelectedByValidation].iloc[0]
    gap_counts = daily.loc[daily.SalesQuantity.isna()].groupby('DayOfWeek').size().to_dict()
    columns = ['Model', 'ValidationRank', 'Validation_MAE', 'Validation_RMSE', 'Test_MAE', 'Test_MSE', 'Test_RMSE', 'Test_R2', 'Test_WAPE', 'TrainingSeconds']
    predictions = pd.read_csv(ROOT / 'reports/tables/phase2_test_predictions.csv')
    best_observed = predictions.loc[(predictions.Model == winner.Model) & predictions.Actual.notna()]
    residual = best_observed.Actual - best_observed.Predicted
    margin = comparison.iloc[1].Validation_MAE - winner.Validation_MAE if len(comparison) > 1 else np.nan
    seasonal = comparison.loc[comparison.Model == 'Seasonal Naive']
    baseline_improvement = 100*(1-winner.Test_MAE/seasonal.iloc[0].Test_MAE) if len(seasonal) else np.nan
    report = f'''# Phase 2: feature engineering, training and seven-day forecasting

## Objective and data audit
Predict the next seven calendar days of positive paid merchandise units for this retailer, issuing a forecast after each origin day's complete records are available.
Phase 1 was rechecked in memory using the original workbook, without rewriting raw files or Phase 1 deliverables: {verification['phase1_recheck']}.
The primary file has {len(daily)} continuous calendar dates, {daily.SalesQuantity.notna().sum()} observed targets and {daily.SalesQuantity.isna().sum()} unknown targets. Date range: {daily.SalesDate.min().date()} to {daily.SalesDate.max().date()}.
Revenue, transaction counts and observation flags are audited but never used as contemporaneous model predictors.

## Missing-day and incomplete-period policy
Missing days by weekday (Monday=0): {gap_counts}. All 53 Saturdays have no records; other gaps cluster around holidays. A trading schedule is plausible but unverified. The training prefix alone also has no observed Saturday targets; this policy does not require test outcomes.
Unknown days remain NaN, not zero. No unknown target is fitted or scored. Historical features retain calendar positions; rolling means/std use available observations and count features describe their coverage. Pipelines impute missing predictors with fitting-period medians plus missingness indicators; outcomes are never imputed.
This means reported accuracy is conditional on days with recorded sales. It does NOT validate all-calendar-day demand, closure decisions, or sales on unknown days. Saturdays have no observed targets to learn/evaluate; their forecast values are extrapolations flagged in the output. Do not use them for stock orders without a verified trading calendar.
Both uncertain boundary dates (2010-12-01 and 2011-12-09) are excluded from the Phase 2 calendar. The chosen reliable cutoff is **{series.index.max().date()}**, the last nonboundary day, assumed complete. The final raw day ends at 12:50 and is not a full-day evaluation target. All Phase 1 values are unchanged.
December 2011 is an incomplete month, but earlier complete December days remain usable for a daily objective. No monthly totals or December seasonal comparisons are inferred. The forecast for December 9 deliberately does not use its partial raw actual.

## Features and causal timing
Calendar: day of week, day of month, month, year, ISO week number, quarter, weekend indicator. They are deterministically known in advance; no learned category encoding is required. Linear calendar encoding is simple and may imperfectly represent cyclic boundaries.
Historical: calendar-day lags 1, 7, 14, 28; shifted rolling means 7/14/28; shifted sample standard deviations 7/14/28; and available-history counts 7/14/28 (ObservedCount columns). All windows are shifted by one day before aggregation. At fitting time these counts measure actual observed history; during recursive forecasting they include the generated predictions now available in history. They do not claim that future actual sales have been observed. No revenue, transaction count, current-day quantity or future actual is a predictor.
The first 28 days form a history warmup. Training rows without observed targets are excluded. Engineered CSV includes all dates, target and Split for audit, but models use only the explicit feature whitelist. Features computed with later actuals in the audit CSV are NEVER used to produce multi-step validation/test forecasts.

## Chronological split
{markdown_table(splits)}

Validation and test each contain eight full seven-day blocks. Whole-week sizing approximates 70/15/15 without shuffling. The ML regressors use {splits.loc[splits.Split == 'train', 'ObservedAfterWarmup'].iloc[0]} observed supervised targets after warmup; SARIMA uses the full training calendar with missing observations, and baselines use available history without a supervised warmup. Calendar day counts and scored observations are distinguished above.
For each candidate: fit once on training, forecast seven days from the day before validation begins, then move the origin forward seven days. At each new origin only completed prior blocks' observations become available. Within each seven-day block, recursive ML forecasts append predictions, never actual outcomes. Unknown historical days remain unknown. Baselines and SARIMA use the same dates, origins and scoring mask.
Small fixed candidate grids use chronological validation instead of additional cross-validation, limiting cost and repeated reuse of a short history. Hyperparameters and the winner are frozen in phase2_selection.json before test scoring. Every successful model is then refitted on train+validation for one final rolling-origin test evaluation. Test outcomes can update history at later test origins, as in weekly operations; no test outcome updates parameters or model selection. Scores therefore describe repeated seven-day forecasts, not a single 56-day forecast.
Final deployment refits ONLY the validation-selected family/parameters on all reliable history after test reporting. This final artifact is separate from train/test-stage artifacts. Re-running reproduces the protocol; repeated runs do not constitute independent new holdouts. Phase 1 full-history EDA was already visible, so the test is untouched by algorithmic tuning here, not a prospectively blind research study.

## Algorithms and hyperparameters
{ALGORITHMS}
All stochastic models use seed 42 and one worker. Trees/XGBoost use the same train-only median imputation as other ML models; only linear regression additionally scales inputs. Quantity forecasts are clipped at zero for every model before scoring and recursion; no actual sales peak is removed. SARIMA uses a fixed division by 1000 for numeric conditioning, with forecasts converted back to units. Unknown observations are handled by state-space likelihood, not zero-filling. Convergence warnings and failed candidates are recorded: {verification['failures']}.

## Measured model comparison
{markdown_table(comparison[columns])}

The CSV contains all validation and test MAE, MSE, RMSE, R², WAPE, scored counts, parameters, candidate fit time and refit time. Rank is based ONLY on validation MAE. Timing varies with hardware; TrainingSeconds is fitting time for the selected candidate trained on train only, not evaluation or the entire search.
MAE is average absolute unit error and the primary decision metric. MSE squares errors; RMSE restores unit scale and penalizes sales spikes. R² compares to the evaluated observations' mean and can be negative. WAPE = 100 × sum(abs(actual-predicted))/sum(abs(actual)); it is computed only for known targets with a positive denominator. No MAPE is used. Missing actuals are never replaced by zero. Horizon/weekday support is uneven because unknown dates are omitted; horizon tables include sample counts, and no accuracy is assigned where N=0.
**Selected model: {winner.Model}**, validation MAE {winner.Validation_MAE:,.2f} units. Its final test MAE is {winner.Test_MAE:,.2f}, RMSE {winner.Test_RMSE:,.2f}, R² {winner.Test_R2:.4f}, and WAPE {winner.Test_WAPE:.2f}%. No model was required to beat a baseline. All-model test results are reporting diagnostics and did not change the frozen selection.
The validation advantage over the runner-up is just {margin:.2f} units of MAE: this small difference does not establish a statistically reliable ordering. On test, the chosen model's MAE is {baseline_improvement:.2f}% lower than seasonal naive. The selected model's mean test residual (actual minus predicted) is {residual.mean():,.2f} units and median absolute error is {residual.abs().median():,.2f}; positive mean residual indicates average underprediction. Average observed test sales are {best_observed.Actual.mean():,.2f} units. Validation R² is negative for the selected model: it did not beat a constant set to the validation period's own mean, although that mean is unavailable in advance. Better test results after refitting do not erase this weakness or establish future reliability.

## Seven-day future forecast
{markdown_table(forecasts[['SalesDate', 'PredictedSalesQuantity', 'Horizon', 'WeekdayHasObservedHistory']])}

These are computed nonnegative point forecasts for {forecasts.SalesDate.min().date()} through {forecasts.SalesDate.max().date()}, using data through {series.index.max().date()}. They are historical-cutoff forecasts, not forecasts for today's date. Fractional values are expected quantities, not fabricated actual counts. There are no future actual values, future accuracy metrics, or calibrated prediction intervals. WeekdayHasObservedHistory=False marks unsupported weekday extrapolation.

## Results, business use and limitations
The validation-selected model provides a reproducible seven-day planning baseline, not a production inventory policy. Compare test errors against average sales and investigate large residuals before stock decisions. Weekly origins reflect an operational order cycle. Gross transactions can include later-cancelled exceptional orders; gross sales are not net demand, lost sales, or returns-adjusted quantities.
There is one retailer, about one annual cycle, few observed training days, unknown closure/coverage, no promotions/stockouts/weather inputs, and no categories or store IDs. Annual seasonality is not reliably identifiable; SARIMA uses only weekly seasonality. Time trends and product/customer mix may change. Tree impurity/gain feature importances are descriptive, can favor correlated/high-variation predictors, and do not prove causality. No model uncertainty interval is calibrated. Observed-day evaluation cannot establish accuracy for the missing-day population.

## Artifacts, execution and verification
Run `.venv/Scripts/python.exe scripts/run_phase2.py` from the project root. It preserves all original Phase 1 outputs and rebuilds Phase 2 engineered data, model artifacts, tables, figures and this report. Use requirements-lock.txt to recreate exact package versions. Joblib files should be loaded only from trusted project artifacts.
Source modules: feature_engineering.py, train_models.py, evaluate_models.py, forecast.py; reporting helpers in phase2_reporting.py. Notebooks 04_feature_engineering, 05_model_training, 06_model_evaluation and 07_sales_forecasting demonstrate the workflow. The pre-existing 05_model_implementation.ipynb is retained as a legacy scaffold; use 05_model_training.ipynb for Phase 2.
Saved model stages: *_train.joblib (train-only selected candidates), *_test.joblib (train+validation fits), best_model_final.joblib (selected model refit through reliable cutoff). Each bundle records family, parameters, cutoff and its fitted preprocessing/model. Baseline bundles store their rule rather than learned parameters; callers supply history.
New figures: {', '.join(verification['figures'])}. No original nine figure files were overwritten.
Verification: {verification['phase1_files_unchanged']} Phase 1 files remain byte-identical; original-workbook cleaning and daily aggregation reproduce saved outputs; leakage perturbation, calendar lag, shifted window, split partition, train-only imputer, recursive feedback, equal scoring mask, nonnegative finite predictions, horizon length and saved-model reload checks passed. Six regression test groups cover these behaviors and independently reproduce metrics from saved predictions; logs are in phase2_tests.txt and phase2_test_verification.json. See phase2_verification.json and phase2_notebook_verification.json for pipeline/notebook execution details.
The recorded full pipeline runtime is {verification['elapsed_seconds']:.2f} seconds. Versions: {verification['versions']}.

## Technical references
- [Scikit-learn time-series evaluation](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split): chronological evaluation avoids training on future observations.
- [Scikit-learn lagged forecasting example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).
- [Statsmodels SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html) and [missing-data state-space example](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_sarimax_internet.html).

## Remaining work
Verify the trading calendar and full-day coverage, review exceptional gross-sale/return pairs, collect longer history and known-in-advance operational inputs, and design robust uncertainty estimates before operational adoption. No frontend was created. Phase 3 requires explicit approval.
'''
    (ROOT / 'reports/phase2_report.md').write_text(report, encoding='utf-8')
