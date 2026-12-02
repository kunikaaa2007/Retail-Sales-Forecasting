"""Reproducible Phase 2 driver. Run from project root with the .venv Python."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import importlib.metadata
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from src.feature_engineering import (load_daily, prepare_series, engineer, split_dates,
    split_summary, training_data, FEATURES)
from src.train_models import candidate_specs, fit_model, predict_bundle
from src.evaluate_models import backtest, metrics
from src.forecast import make_future_forecast
from src.phase2_reporting import figures, write_report

REPORTS = ROOT / 'reports'
TABLES = REPORTS / 'tables'
MODELS = ROOT / 'models'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def preserve_phase1():
    manifest_path = REPORTS / 'phase2_phase1_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        files = list((ROOT / 'data/raw').glob('*'))
        files += [ROOT / 'data/processed' / name for name in ['daily_sales.csv', 'retail_sales_cleaned.csv', 'excluded_records.csv']]
        files += list((ROOT / 'notebooks').glob('0[1-3]*.ipynb'))
        files += list((ROOT / 'src').glob('*.py'))  # Restrict below to pre-existing Phase 1 code.
        files = [p for p in files if p.is_file() and (p.parent.name != 'src' or p.name in ['__init__.py', 'data.py', 'eda.py'])]
        files += [p for p in REPORTS.rglob('*') if p.is_file() and 'phase2' not in p.name]
        files += [ROOT / 'scripts' / name for name in ['run_phase1.py', 'build_notebooks.py', 'verify_notebooks.py']]
        manifest = {str(p.relative_to(ROOT)): digest(p) for p in files}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for name, expected in manifest.items():
        assert digest(ROOT / name) == expected, f'Phase 1 changed: {name}'
    return manifest

def verify_phase1(daily):
    """Rerun the original cleaning/aggregation in memory without touching outputs."""
    from src.data import clean, aggregate_daily, RAW
    raw = pd.read_excel(RAW, engine='openpyxl')
    clean_frame, excluded, _ = clean(raw)
    stored = pd.read_csv(ROOT / 'data/processed/retail_sales_cleaned.csv',
        dtype={'InvoiceNo': 'string', 'StockCode': 'string', 'CustomerID': 'string', 'Description': 'string', 'Country': 'string'},
        parse_dates=['InvoiceDate', 'SalesDate'])
    stored_audit = pd.read_csv(ROOT / 'data/processed/excluded_records.csv',
        dtype={'InvoiceNo': 'string', 'StockCode': 'string', 'CustomerID': 'string', 'Description': 'string', 'Country': 'string'},
        parse_dates=['InvoiceDate'])
    assert_frame_equal(clean_frame, stored, check_dtype=False, check_exact=False, rtol=1e-10)
    assert_frame_equal(excluded.reset_index(drop=True), stored_audit, check_dtype=False, check_exact=False, rtol=1e-10)
    assert_frame_equal(aggregate_daily(clean_frame, raw), daily, check_dtype=False, check_exact=False, rtol=1e-10)
    manifest = json.loads((ROOT / 'data/raw/source_manifest.json').read_text())
    assert digest(RAW) == manifest['workbook_sha256']
    return {'raw_rows': len(raw), 'cleaned_rows': len(stored), 'excluded_rows': len(excluded),
        'units': int(stored.Quantity.sum()), 'unknown_days': int(daily.SalesQuantity.isna().sum()),
        'raw_hash': 'matches original manifest', 'phase1_functions': 'cleaning and aggregation reproduce saved files'}

def verify_features(series, splits):
    X = engineer(series)
    date = series.index[100]
    changed = series.copy()
    changed.loc[date:] = changed.loc[date:].fillna(0) + 1000000
    assert_frame_equal(X.loc[:date], engineer(changed).loc[:date])
    assert np.allclose(X.Lag7, series.shift(7), equal_nan=True)
    expected = series.shift(1).rolling(7, min_periods=1).mean()
    assert np.allclose(X.RollingMean7, expected, equal_nan=True)
    assert not any(word in feature for feature in FEATURES for word in ['Revenue', 'Transaction', 'SalesQuantity'])
    assert set(splits['train']).isdisjoint(splits['validation'])
    assert set(splits['train']).isdisjoint(splits['test'])
    assert set(splits['validation']).isdisjoint(splits['test'])
    assert len(splits['train']) + len(splits['validation']) + len(splits['test']) == len(series)
    return ['future and current target perturbation leaves earlier/current features unchanged',
            'Lag7 matches calendar-day shift including gaps', 'rolling mean is shifted before aggregation',
            'disjoint ordered splits cover reliable calendar', 'forbidden contemporaneous predictors absent']

def verify_recursive(bundle, history):
    if bundle['name'] in ['Naive', 'Seasonal Naive', 'SARIMA']:
        return
    class RecordingModel:
        def __init__(self, estimator):
            self.estimator, self.rows, self.predictions = estimator, [], []
        def predict(self, row):
            self.rows.append(row.copy())
            value = self.estimator.predict(row)
            self.predictions.append(max(0., float(value[0])))
            return value
    from src.feature_engineering import recursive_forecast
    recorder = RecordingModel(bundle['estimator'])
    recursive_forecast(recorder, history)
    for index in range(1, 7):
        assert np.isclose(recorder.rows[index].Lag1.iloc[0], recorder.predictions[index-1])

def run():
    started = perf_counter()
    for folder in [REPORTS, TABLES, MODELS]:
        folder.mkdir(parents=True, exist_ok=True)
    preserved = preserve_phase1()
    print('Verifying Phase 1 in memory; preserving files...', flush=True)
    daily = load_daily()
    phase1 = verify_phase1(daily)
    series = prepare_series(daily)
    splits = split_dates(series)
    split_table = split_summary(series, splits)
    split_table.to_csv(TABLES / 'phase2_split_summary.csv', index=False)
    missing = daily.loc[daily.SalesQuantity.isna(), ['SalesDate', 'DayOfWeek']].copy()
    missing['Weekday'] = missing.SalesDate.dt.day_name()
    missing['Policy'] = 'Unknown outcome: not zero-filled; excluded from target fitting/scoring'
    missing.to_csv(TABLES / 'phase2_missing_days.csv', index=False)
    daily.groupby('DayOfWeek').SalesQuantity.agg(['size', 'count']).to_csv(TABLES / 'phase2_missing_by_weekday.csv')
    feature_frame = engineer(series)
    feature_frame['SalesQuantity'] = series
    feature_frame['Split'] = ['train' if date in splits['train'] else 'validation' if date in splits['validation'] else 'test' for date in series.index]
    feature_frame.index.name = 'SalesDate'
    feature_frame.to_csv(ROOT / 'data/processed/daily_sales_features.csv')
    checks = verify_features(series, splits)
    train = series.loc[:splits['train'].max()]
    train_validation = series.loc[:splits['validation'].max()]
    candidates, validation_frames, chosen, failures = [], [], {}, []
    for name, specifications in candidate_specs().items():
        print(f'Validating {name}...', flush=True)
        successful = []
        for index, parameters in enumerate(specifications):
            try:
                bundle = fit_model(name, parameters, train)
                predictions = backtest(bundle, series, splits['validation'], 'validation')
                score = metrics(predictions.Actual, predictions.Predicted)
                candidates.append({'Model': name, 'Candidate': index, 'Parameters': json.dumps(parameters),
                    **score, 'TrainingSeconds': bundle['training_seconds'], 'Warnings': ' | '.join(bundle['warnings'])})
                successful.append((score['MAE'], index, bundle, predictions))
            except Exception as error:
                failures.append({'Model': name, 'Candidate': index, 'Parameters': parameters, 'Error': str(error)})
        if successful:
            _, index, bundle, predictions = min(successful, key=lambda item: (item[0], item[1]))
            chosen[name] = bundle
            validation_frames.append(predictions)
            joblib.dump(bundle, MODELS / f'{name.lower().replace(" ", "_")}_train.joblib')
    assert chosen, 'No models successfully validated'
    candidate_table = pd.DataFrame(candidates)
    candidate_table.to_csv(TABLES / 'phase2_validation_candidates.csv', index=False)
    validation_predictions = pd.concat(validation_frames, ignore_index=True)
    validation_predictions.to_csv(TABLES / 'phase2_validation_predictions.csv', index=False)
    # Freeze all hyperparameters and winner BEFORE any test performance is computed.
    winner = min(chosen, key=lambda name: metrics(
        validation_predictions.loc[validation_predictions.Model == name, 'Actual'],
        validation_predictions.loc[validation_predictions.Model == name, 'Predicted'])['MAE'])
    selection = {'selection_metric': 'validation MAE', 'best_model': winner,
        'chosen_parameters': {name: bundle['parameters'] for name, bundle in chosen.items()},
        'test_used_for_selection': False, 'strategy': 'recursive seven calendar days; weekly rolling origins',
        'seed': 42, 'cutoff': str(series.index.max().date())}
    (REPORTS / 'phase2_selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print(f'Winner locked by validation MAE: {winner}. Now evaluating test.', flush=True)
    test_frames, comparison_rows, reload_checks = [], [], []
    for name, bundle in chosen.items():
        v = validation_predictions.loc[validation_predictions.Model == name]
        refit = fit_model(name, bundle['parameters'], train_validation)
        path = MODELS / f'{name.lower().replace(" ", "_")}_test.joblib'
        joblib.dump(refit, path)
        loaded = joblib.load(path)
        assert np.allclose(predict_bundle(refit, train_validation), predict_bundle(loaded, train_validation))
        verify_recursive(loaded, train_validation)
        if name not in ['Naive', 'Seasonal Naive', 'SARIMA']:
            X, y = training_data(train_validation)
            imputer = loaded['estimator'].named_steps['imputer']
            expected_medians = X.median().fillna(0).to_numpy()
            assert np.allclose(imputer.statistics_, expected_medians)
            # Initial model was fitted only to train, not validation or test.
            X_train, _ = training_data(train)
            assert np.allclose(bundle['estimator'].named_steps['imputer'].statistics_, X_train.median().fillna(0))
        reload_checks.append(name)
        predictions = backtest(loaded, series, splits['test'], 'test')
        test_frames.append(predictions)
        row = {'Model': name, 'Parameters': json.dumps(bundle['parameters']),
            'TrainingSeconds': bundle['training_seconds'], 'RefitSeconds': refit['training_seconds'],
            'CandidateFitSeconds': float(candidate_table.loc[candidate_table.Model == name, 'TrainingSeconds'].sum()),
            'SelectedByValidation': name == winner}
        row.update({f'Validation_{key}': value for key, value in metrics(v.Actual, v.Predicted).items()})
        row.update({f'Test_{key}': value for key, value in metrics(predictions.Actual, predictions.Predicted).items()})
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows).sort_values(['Validation_MAE', 'Model']).reset_index(drop=True)
    comparison.insert(1, 'ValidationRank', np.arange(1, len(comparison)+1))
    comparison.to_csv(TABLES / 'model_comparison.csv', index=False)
    test_predictions = pd.concat(test_frames, ignore_index=True)
    test_predictions.to_csv(TABLES / 'phase2_test_predictions.csv', index=False)
    all_predictions = pd.concat([validation_predictions, test_predictions], ignore_index=True)
    horizon_rows = []
    for (name, split, horizon), part in all_predictions.groupby(['Model', 'Split', 'Horizon']):
        horizon_rows.append({'Model': name, 'Split': split, 'Horizon': horizon, **metrics(part.Actual, part.Predicted)})
    horizon_table = pd.DataFrame(horizon_rows)
    horizon_table.to_csv(TABLES / 'phase2_horizon_metrics.csv', index=False)
    forecasts, final_bundle = make_future_forecast(winner, chosen[winner]['parameters'], series, MODELS / 'best_model_final.joblib')
    assert len(forecasts) == 7 and forecasts.PredictedSalesQuantity.ge(0).all()
    assert forecasts.SalesDate.min() > series.index.max()
    assert np.allclose(forecasts.PredictedSalesQuantity, predict_bundle(joblib.load(MODELS / 'best_model_final.joblib'), series))
    forecasts.to_csv(TABLES / 'future_sales_forecast.csv', index=False)
    assert all_predictions.groupby(['Model', 'Split']).size().eq(56).all()
    assert all_predictions.Predicted.ge(0).all() and np.isfinite(all_predictions.Predicted).all()
    assert (pd.to_datetime(all_predictions.Origin) < pd.to_datetime(all_predictions.SalesDate)).all()
    assert (pd.to_datetime(all_predictions.FitCutoff) <= pd.to_datetime(all_predictions.Origin)).all()
    figure_names = figures(series, splits, comparison, all_predictions, forecasts, winner, final_bundle)
    for name, expected in preserved.items():
        assert digest(ROOT / name) == expected, f'Phase 1 output overwritten: {name}'
    verification = {'phase1_recheck': phase1, 'phase1_files_unchanged': len(preserved),
        'feature_and_split_checks': checks,
        'recursive_checks': 'next-step Lag1 equals previous prediction, never future actual',
        'imputer_checks': 'medians match each fitting period only',
        'reloaded_models_prediction_equivalence': reload_checks + ['best_model_final'],
        'prediction_checks': 'finite, nonnegative, seven-day blocks, same observation mask, cutoff precedes origin',
        'figures': figure_names, 'failures': failures, 'elapsed_seconds': perf_counter()-started,
        'versions': {package: importlib.metadata.version(package) for package in ['pandas', 'numpy', 'scikit-learn', 'xgboost', 'statsmodels', 'joblib']}}
    (REPORTS / 'phase2_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    write_report(series, daily, split_table, comparison, forecasts, selection, verification)
    print(comparison[['Model', 'ValidationRank', 'Validation_MAE', 'Test_MAE', 'Test_RMSE', 'Test_R2', 'Test_WAPE']].to_string(index=False), flush=True)
    print(forecasts.to_string(index=False), flush=True)
    print('Phase 2 pipeline and checks completed.', flush=True)
    return comparison, forecasts

if __name__ == '__main__':
    run()
