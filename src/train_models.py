"""Small reproducible candidate grids; seven-day validation selects parameters."""
from time import perf_counter
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.feature_engineering import training_data, recursive_forecast

SEED = 42

def candidate_specs():
    return {
        'Naive': [{}], 'Seasonal Naive': [{}], 'Linear Regression': [{}],
        'Decision Tree': [{'max_depth': 3, 'min_samples_leaf': 8}, {'max_depth': 5, 'min_samples_leaf': 5}],
        'Random Forest': [{'max_depth': 4, 'min_samples_leaf': 5}, {'max_depth': 8, 'min_samples_leaf': 3}],
        'XGBoost': [{'max_depth': 2, 'n_estimators': 80}, {'max_depth': 3, 'n_estimators': 140}],
        'SARIMA': [{'order': (1, 0, 0), 'seasonal_order': (1, 0, 0, 7)},
                   {'order': (1, 1, 0), 'seasonal_order': (0, 1, 1, 7)}],
    }

def fit_model(name, parameters, history):
    started = perf_counter()
    captured = []
    bundle = {'name': name, 'parameters': parameters, 'cutoff': history.index.max()}
    if name in ['Naive', 'Seasonal Naive']:
        bundle['estimator'] = None
    elif name == 'SARIMA':
        # Scale by a fixed units conversion, not a statistic learned from test data.
        # State-space likelihood can handle missing endogenous observations.
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter('always')
            # Explicit one-column data avoids deprecated NumPy shape assignment
            # in statsmodels while retaining the daily datetime index.
            result = SARIMAX((history / 1000.).to_frame(), **parameters, trend='n',
                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=120)
        captured = list(dict.fromkeys(str(item.message) for item in messages))
        if not result.mle_retvals.get('converged', False):
            raise RuntimeError('SARIMA optimizer did not converge; candidate excluded')
        bundle['estimator'] = result
    else:
        estimators = {
            'Linear Regression': lambda: LinearRegression(),
            'Decision Tree': lambda: DecisionTreeRegressor(random_state=SEED, **parameters),
            'Random Forest': lambda: RandomForestRegressor(n_estimators=120, random_state=SEED, n_jobs=1, **parameters),
            'XGBoost': lambda: XGBRegressor(objective='reg:squarederror', learning_rate=.05,
                reg_lambda=5., subsample=.9, colsample_bytree=.9, random_state=SEED, n_jobs=1, **parameters),
        }
        steps = [('imputer', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))]
        if name == 'Linear Regression':
            steps.append(('scaler', StandardScaler()))
        steps.append(('model', estimators[name]()))
        estimator = Pipeline(steps)
        X, y = training_data(history)
        estimator.fit(X, y)
        bundle['estimator'] = estimator
    bundle['training_seconds'] = perf_counter() - started
    bundle['warnings'] = captured
    return bundle

def predict_bundle(bundle, history, horizon=7):
    name = bundle['name']
    if name == 'Naive':
        prediction = np.repeat(history.dropna().iloc[-1], horizon)
    elif name == 'Seasonal Naive':
        prediction = []
        fallback = float(history.dropna().iloc[-1])
        for date in pd.date_range(history.index.max() + pd.DateOffset(days=1), periods=horizon):
            previous_week = history.get(date - pd.DateOffset(days=7), np.nan)
            prediction.append(fallback if np.isnan(previous_week) else previous_week)
        prediction = np.asarray(prediction)
    elif name == 'SARIMA':
        # Update latent state with data known at this origin, holding parameters fixed.
        result = bundle['estimator'].apply((history / 1000.).to_frame(), refit=False)
        prediction = np.asarray(result.forecast(horizon)) * 1000.
    else:
        prediction = recursive_forecast(bundle['estimator'], history, horizon)
    prediction = np.maximum(0., prediction)
    if not np.isfinite(prediction).all():
        raise ValueError(f'{name}: invalid predictions')
    return prediction
