"""Final refit through reliable cutoff; no future actuals or accuracy claims."""
import joblib
import pandas as pd
from src.train_models import fit_model, predict_bundle

def make_future_forecast(name, parameters, series, model_path):
    bundle = fit_model(name, parameters, series)
    joblib.dump(bundle, model_path)
    reloaded = joblib.load(model_path)
    dates = pd.date_range(series.index.max() + pd.DateOffset(days=1), periods=7)
    supported = set(series.dropna().index.dayofweek)
    forecast = pd.DataFrame({'SalesDate': dates, 'PredictedSalesQuantity': predict_bundle(reloaded, series),
        'Horizon': range(1, 8), 'Cutoff': series.index.max(), 'Model': name,
        'WeekdayHasObservedHistory': [date.dayofweek in supported for date in dates]})
    return forecast, bundle
