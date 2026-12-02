"""Seven-day rolling-origin evaluation. All models share dates and masks."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.train_models import predict_bundle

def metrics(actual, predicted):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    mask = np.isfinite(y)
    y, p = y[mask], p[mask]
    if not len(y):
        return {key: np.nan for key in ['MAE', 'MSE', 'RMSE', 'R2', 'WAPE'] } | {'N': 0}
    assert np.isfinite(p).all()
    mse = mean_squared_error(y, p)
    return {'MAE': mean_absolute_error(y, p), 'MSE': mse, 'RMSE': np.sqrt(mse),
        'R2': r2_score(y, p) if len(y) > 1 and np.var(y) > 0 else np.nan,
        'WAPE': 100 * np.abs(y-p).sum()/np.abs(y).sum() if np.abs(y).sum() > 0 else np.nan, 'N': len(y)}

def backtest(bundle, series, dates, split):
    assert len(dates) % 7 == 0
    rows = []
    for start in range(0, len(dates), 7):
        targets = dates[start:start+7]
        origin = targets[0] - pd.DateOffset(days=1)
        history = series.loc[:origin].copy()
        # No actual target values are passed to the forecasting function.
        predictions = predict_bundle(bundle, history, 7)
        for step, (date, value) in enumerate(zip(targets, predictions), 1):
            rows.append({'Model': bundle['name'], 'Split': split, 'Origin': origin,
                'SalesDate': date, 'Horizon': step, 'Actual': series.loc[date], 'Predicted': value,
                'Observed': pd.notna(series.loc[date]), 'FitCutoff': bundle['cutoff']})
    return pd.DataFrame(rows)

def summarize_predictions(predictions):
    rows = []
    for (name, split), frame in predictions.groupby(['Model', 'Split']):
        rows.append({'Model': name, 'Split': split, **metrics(frame.Actual, frame.Predicted)})
    return pd.DataFrame(rows)
