"""Calendar-day features and explicit observation policy for seven-day forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 7
WARMUP = 28
CALENDAR = ['DayOfWeek', 'DayOfMonth', 'Month', 'Year', 'WeekOfYear', 'Quarter', 'Weekend']
HISTORY = ['Lag1', 'Lag7', 'Lag14', 'Lag28', 'RollingMean7', 'RollingMean14',
           'RollingMean28', 'RollingStd7', 'RollingStd14', 'RollingStd28',
           'ObservedCount7', 'ObservedCount14', 'ObservedCount28']
FEATURES = CALENDAR + HISTORY

def load_daily():
    daily = pd.read_csv(ROOT / 'data/processed/daily_sales.csv', parse_dates=['SalesDate'])
    assert daily.SalesDate.is_monotonic_increasing and daily.SalesDate.is_unique
    assert daily.SalesDate.equals(pd.Series(pd.date_range(daily.SalesDate.min(), daily.SalesDate.max()), name='SalesDate'))
    assert daily.SalesQuantity.dropna().ge(0).all()
    return daily

def prepare_series(daily):
    """Exclude both uncertain boundary days; do not impute unknown outcomes."""
    series = daily.set_index('SalesDate').SalesQuantity.astype(float).asfreq('D')
    return series.iloc[1:-1].copy()

def engineer(series):
    """Shift before every window: the target at t never appears in X(t)."""
    assert series.index.equals(pd.date_range(series.index.min(), series.index.max(), freq='D'))
    dates = series.index
    features = pd.DataFrame(index=dates)
    features['DayOfWeek'] = dates.dayofweek
    features['DayOfMonth'] = dates.day
    features['Month'] = dates.month
    features['Year'] = dates.year
    features['WeekOfYear'] = dates.isocalendar().week.to_numpy(dtype=int)
    features['Quarter'] = dates.quarter
    features['Weekend'] = (dates.dayofweek >= 5).astype(int)
    for lag in [1, 7, 14, 28]:
        features[f'Lag{lag}'] = series.shift(lag)
    history = series.shift(1)
    for window in [7, 14, 28]:
        rolling = history.rolling(window, min_periods=1)
        features[f'RollingMean{window}'] = rolling.mean()
        features[f'RollingStd{window}'] = history.rolling(window, min_periods=2).std(ddof=1)
        features[f'ObservedCount{window}'] = rolling.count()
    return features[FEATURES]

def split_dates(series):
    # Whole seven-day blocks in validation/test; remaining ~70% is training.
    block = max(HORIZON, round(len(series) * .15 / HORIZON) * HORIZON)
    train = series.index[:-2*block]
    validation = series.index[-2*block:-block]
    test = series.index[-block:]
    assert train.max() < validation.min() <= validation.max() < test.min()
    return {'train': train, 'validation': validation, 'test': test}

def training_data(series):
    features = engineer(series)
    eligible = (series.index >= series.index.min() + pd.DateOffset(days=WARMUP)) & series.notna()
    return features.loc[eligible], series.loc[eligible]

def recursive_forecast(model, history, horizon=HORIZON):
    """Append predictions, never future actuals, during the forecast horizon."""
    values = history.copy()
    predictions = []
    for _ in range(horizon):
        date = values.index[-1] + pd.DateOffset(days=1)
        extended = pd.concat([values, pd.Series([np.nan], index=[date])])
        row = engineer(extended).iloc[[-1]]
        predicted = float(np.asarray(model.predict(row)).ravel()[0])
        if not np.isfinite(predicted):
            raise ValueError('Nonfinite model forecast')
        predicted = max(0., predicted)
        predictions.append(predicted)
        values.loc[date] = predicted
    return np.asarray(predictions)

def split_summary(series, splits):
    rows = []
    for name, dates in splits.items():
        part = series.loc[dates]
        after_warmup = part.index >= series.index.min() + pd.DateOffset(days=WARMUP)
        rows.append({'Split': name, 'Start': str(dates.min().date()), 'End': str(dates.max().date()),
            'CalendarDays': len(part), 'ObservedTargets': int(part.notna().sum()),
            'UnknownTargets': int(part.isna().sum()),
            'ObservedAfterWarmup': int((part.notna() & after_warmup).sum())})
    return pd.DataFrame(rows)
