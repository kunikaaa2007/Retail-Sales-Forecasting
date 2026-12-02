"""Meaningful regression checks on the actual project data and model artifacts."""
import json
from pathlib import Path
import sys
import unittest
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_engineering import load_daily, prepare_series, engineer, split_dates, training_data
from src.train_models import predict_bundle
from src.evaluate_models import metrics
from scripts.run_phase2 import preserve_phase1, verify_recursive

class ForecastingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily = load_daily()
        cls.series = prepare_series(cls.daily)
        cls.splits = split_dates(cls.series)

    def test_phase1_integrity(self):
        self.assertGreater(len(preserve_phase1()), 20)

    def test_causal_features_and_calendar_gaps(self):
        original = engineer(self.series)
        cutoff = self.series.index[140]
        altered = self.series.copy()
        altered.loc[cutoff:] = altered.loc[cutoff:].fillna(0) + 999999
        assert_frame_equal(original.loc[:cutoff], engineer(altered).loc[:cutoff])
        for lag in [1, 7, 14, 28]:
            np.testing.assert_allclose(original[f'Lag{lag}'], self.series.shift(lag), equal_nan=True)
        for window in [7, 14, 28]:
            np.testing.assert_allclose(original[f'RollingMean{window}'], self.series.shift(1).rolling(window, min_periods=1).mean(), equal_nan=True)

    def test_missing_targets_not_zero_and_ordered_splits(self):
        self.assertEqual(int(self.daily.SalesQuantity.isna().sum()), 69)
        self.assertEqual(int(self.series.isna().sum()), 69)
        self.assertTrue(self.series.dropna().gt(0).all())
        self.assertLess(self.splits['train'].max(), self.splits['validation'].min())
        self.assertLess(self.splits['validation'].max(), self.splits['test'].min())
        self.assertEqual(len(self.splits['validation']) % 7, 0)
        self.assertEqual(len(self.splits['test']) % 7, 0)

    def test_saved_models_and_training_only_imputation(self):
        train = self.series.loc[:self.splits['train'].max()]
        trainval = self.series.loc[:self.splits['validation'].max()]
        for stage, history in [('train', train), ('test', trainval)]:
            for path in (ROOT / 'models').glob(f'*_{stage}.joblib'):
                with self.subTest(model=path.name):
                    bundle = joblib.load(path)
                    self.assertEqual(bundle['cutoff'], history.index.max())
                    prediction = predict_bundle(bundle, history)
                    self.assertEqual(len(prediction), 7)
                    self.assertTrue(np.isfinite(prediction).all() and (prediction >= 0).all())
                    verify_recursive(bundle, history)
                    if bundle['name'] not in ['Naive', 'Seasonal Naive', 'SARIMA']:
                        X, y = training_data(history)
                        self.assertTrue(y.notna().all())
                        np.testing.assert_allclose(bundle['estimator'].named_steps['imputer'].statistics_, X.median().fillna(0))

    def test_metrics_and_common_scoring_dates(self):
        table = pd.read_csv(ROOT / 'reports/tables/model_comparison.csv').set_index('Model')
        for split in ['validation', 'test']:
            predictions = pd.read_csv(ROOT / f'reports/tables/phase2_{split}_predictions.csv', parse_dates=['SalesDate', 'Origin', 'FitCutoff'])
            masks = []
            for name, part in predictions.groupby('Model'):
                result = metrics(part.Actual, part.Predicted)
                for metric, value in result.items():
                    self.assertTrue(np.isclose(value, table.loc[name, f'{split.title()}_{metric}'], equal_nan=True))
                np.testing.assert_allclose(part.Actual, self.series.loc[pd.DatetimeIndex(part.SalesDate)], equal_nan=True)
                self.assertTrue((part.Origin < part.SalesDate).all())
                self.assertTrue((part.FitCutoff <= part.Origin).all())
                self.assertTrue(part.groupby('Origin').size().eq(7).all())
                masks.append(tuple(part.loc[part.Actual.notna(), 'SalesDate']))
            self.assertEqual(len(set(masks)), 1)
        selection = json.loads((ROOT / 'reports/phase2_selection.json').read_text())
        self.assertEqual(selection['best_model'], table.Validation_MAE.idxmin())
        self.assertFalse(selection['test_used_for_selection'])

    def test_future_reloaded_predictions_and_unknown_accuracy(self):
        forecast = pd.read_csv(ROOT / 'reports/tables/future_sales_forecast.csv', parse_dates=['SalesDate'])
        self.assertEqual(list(forecast.SalesDate), list(pd.date_range(self.series.index.max()+pd.DateOffset(days=1), periods=7)))
        prediction = predict_bundle(joblib.load(ROOT / 'models/best_model_final.joblib'), self.series)
        np.testing.assert_allclose(prediction, forecast.PredictedSalesQuantity)
        self.assertNotIn('Actual', forecast.columns)
        self.assertFalse(forecast.loc[forecast.SalesDate.dt.dayofweek == 5, 'WeekdayHasObservedHistory'].any())
        self.assertTrue(np.isnan(metrics([np.nan], [123.])['MAE']))
        self.assertTrue(np.isnan(metrics([0.], [0.])['WAPE']))

if __name__ == '__main__':
    unittest.main(verbosity=2)
