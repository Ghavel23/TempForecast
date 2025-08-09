import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.statespace.sarimax import SARIMAX

def fit_ridge(X_train, y_train, alpha=2.0):
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    return model

def ridge_forecast_recursive(model, X_all, y_all, steps=7, feature_maker=None):
    """Recursive 1-step forecasting using the trained Ridge model."""
    preds = []
    X_current = X_all.copy()
    y_series = y_all.copy()
    for _ in range(steps):
        yhat = model.predict(X_current.tail(1))[0]
        preds.append(yhat)
        # append pseudo-observation to update lags/rolls
        next_idx = X_current.index[-1] + pd.Timedelta(days=1)
        y_series.loc[next_idx] = yhat
        # rebuild features only for the next day
        df_tmp = pd.DataFrame({"temp": y_series})
        X_next, _ = feature_maker(df_tmp)
        X_current = X_next
    idx = pd.date_range(X_all.index[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
    return pd.Series(preds, index=idx, name="forecast")

def fit_sarimax(y_train):
    # simple yearly seasonality (365) daily data; keep light
    model = SARIMAX(y_train, order=(2,0,2), seasonal_order=(1,1,1,7), trend="n", enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    return res

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
