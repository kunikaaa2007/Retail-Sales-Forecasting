"""Build only Phase 2 notebooks. Executing this script clears their outputs."""
from pathlib import Path
import nbformat as nbf
ROOT = Path(__file__).resolve().parents[1]
setup = '''from pathlib import Path
import sys, json
import pandas as pd
from IPython.display import display, Markdown, Image
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src.feature_engineering import load_daily, prepare_series, engineer, split_dates, split_summary
daily = load_daily()
series = prepare_series(daily)
splits = split_dates(series)
'''
notebooks = {
    '04_feature_engineering.ipynb': [
        ('markdown', '# Phase 2: forecasting preparation and causal features\nSeven calendar days ahead. Unknown days are not zero sales. Both boundary dates are excluded; complete December days are retained. Features use calendar-day lags and shifted windows. See the Phase 2 report for assumptions.'),
        ('code', setup),
        ('code', "display(daily.head())\nprint('Raw calendar:', daily.shape, daily.SalesDate.min(), daily.SalesDate.max())\ndisplay(daily.isna().sum())\ndisplay(daily.groupby('DayOfWeek').SalesQuantity.agg(['size','count']))\ndisplay(daily.loc[daily.SalesQuantity.isna(), ['SalesDate','DayOfWeek']])"),
        ('code', "features = engineer(series)\nfeatures['SalesQuantity'] = series\ndisplay(features.head(35))\ndisplay(split_summary(series, splits))\nfrom scripts.run_phase2 import verify_features\ndisplay(verify_features(series, splits))"),
        ('markdown', 'Lag1 at date t is the quantity at t−1 calendar day, including an unknown value when that date is missing. Rolling windows are shifted before aggregation; unknown outcomes stay missing. Learned predictor imputation is fitted inside each model pipeline. The audit CSV contains actual-history features, but multi-step evaluation reconstructs features recursively from origin history instead of reading future rows from that CSV.')],
    '05_model_training.ipynb': [
        ('markdown', '# Phase 2: model training and selection\nRuns the complete reusable pipeline. Small fixed grids are selected by eight weekly validation forecasts and MAE. Selection is frozen before any test scoring. No random shuffling or test-based tuning.'),
        ('code', setup),
        ('code', "from scripts.run_phase2 import run\ncomparison, future_forecast = run()\ndisplay(comparison)"),
        ('code', "display(pd.read_csv(ROOT / 'reports/tables/phase2_validation_candidates.csv'))\ndisplay(json.loads((ROOT / 'reports/phase2_selection.json').read_text()))\ndisplay(json.loads((ROOT / 'reports/phase2_verification.json').read_text())['failures'])"),
        ('code', "from src.phase2_reporting import ALGORITHMS\ndisplay(Markdown(ALGORITHMS))"),
        ('markdown', 'Training-stage artifacts fit training only. Test-stage artifacts refit the chosen-per-family parameters on train+validation. The final model refits the validation-selected family on all reliable history only after test reporting. Model files include preprocessing and cutoff metadata. The old 05_model_implementation notebook remains a legacy scaffold.')],
    '06_model_evaluation.ipynb': [
        ('markdown', '# Phase 2: seven-day evaluation\nScores refer only to observed outcomes. Unknown days never become zero labels. Each weekly origin predicts seven days without access to within-week actuals. Later origins may use already completed weeks.'),
        ('code', setup),
        ('code', "comparison = pd.read_csv(ROOT / 'reports/tables/model_comparison.csv')\npredictions = pd.read_csv(ROOT / 'reports/tables/phase2_test_predictions.csv', parse_dates=['Origin','SalesDate','FitCutoff'])\ndisplay(comparison)\nfrom src.evaluate_models import metrics\nimport numpy as np\nfor name, part in predictions.groupby('Model'):\n    result = metrics(part.Actual, part.Predicted)\n    recorded = comparison.set_index('Model').loc[name]\n    for metric, value in result.items():\n        assert np.isclose(value, recorded['Test_' + metric], equal_nan=True)\nprint('All test metrics independently reproduced from prediction table.')"),
        ('code', "display(pd.read_csv(ROOT / 'reports/tables/phase2_horizon_metrics.csv'))\nfor figure in sorted((ROOT / 'reports/figures').glob('phase2_0[1-8]*.png')):\n    display(Image(filename=str(figure)))"),
        ('code', "display(Markdown((ROOT / 'reports/phase2_report.md').read_text(encoding='utf-8')))"),
        ('markdown', 'MAE drives validation selection. RMSE highlights large mistakes; R² may be negative. WAPE uses an aggregate positive denominator and omits unknown targets. Saturday forecasts are unsupported extrapolations, so observed-day accuracy does not validate Saturday planning.')],
    '07_sales_forecasting.ipynb': [
        ('markdown', '# Phase 2: next seven calendar days\nHistorical-cutoff forecasts, not forecasts for the current date. Final model is refitted through December 8, 2011; December 9 raw records are incomplete and excluded. Future actuals and future accuracy are unavailable.'),
        ('code', setup),
        ('code', "import joblib, numpy as np\nfrom src.train_models import predict_bundle\nbundle = joblib.load(ROOT / 'models/best_model_final.joblib')\nforecast = pd.read_csv(ROOT / 'reports/tables/future_sales_forecast.csv', parse_dates=['SalesDate','Cutoff'])\nassert bundle['cutoff'] == series.index.max()\nassert np.allclose(predict_bundle(bundle, series), forecast.PredictedSalesQuantity)\nassert forecast.PredictedSalesQuantity.ge(0).all()\ndisplay(forecast)\nprint('Saved model reproduces seven nonnegative forecasts.')"),
        ('code', "display(Image(filename=str(ROOT / 'reports/figures/phase2_09_future_forecast.png')))"),
        ('markdown', 'WeekdayHasObservedHistory=False marks unsupported weekday extrapolation. Fractional quantities are expected units; do not present them as realized sales. No calibrated intervals are supplied. Verify closure and coverage before using these point forecasts operationally. Phase 3 remains pending explicit approval.')],
}
for name, cells in notebooks.items():
    notebook = nbf.v4.new_notebook(cells=[nbf.v4.new_code_cell(text) if kind == 'code' else nbf.v4.new_markdown_cell(text) for kind, text in cells])
    notebook.metadata.kernelspec = {'display_name': 'Python (Retail Sales Forecasting)', 'language': 'python', 'name': 'retail-sales-forecasting'}
    nbf.write(notebook, ROOT / 'notebooks' / name)
print('Built four Phase 2 notebooks; Phase 1 notebooks preserved.')
