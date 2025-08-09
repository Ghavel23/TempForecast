import numpy as np
import pandas as pd

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.maximum(1e-6, np.abs(y_true))))) * 100

def rolling_origin_backtest(y, make_features_fn, fit_fn, forecast_fn, horizon=7, n_splits=5, min_train_days=365*2):
    """
    Expanding-window backtest. Returns DataFrame of forecasts and metrics.
    """
    records = []
    start_idx = y.index[min_train_days] if len(y) > min_train_days else y.index[int(len(y)*0.7)]
    split_points = pd.date_range(start_idx, y.index[-horizon-1], periods=n_splits)
    for sp in split_points:
        train_end = sp
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=horizon-1)

        y_train = y.loc[:train_end].dropna()
        y_test  = y.loc[test_start:test_end].dropna()
        if len(y_test) < horizon: 
            continue

        X_train, y_train_feat = make_features_fn(pd.DataFrame({"temp": y_train}))
        model = fit_fn(X_train, y_train_feat)

        # build full features up to train_end
        X_full, y_full = make_features_fn(pd.DataFrame({"temp": y.loc[:train_end]}))
        fcst = forecast_fn(model, X_full, y.loc[:train_end], steps=horizon, feature_maker=lambda df: make_features_fn(df))

        metric = mape(y_test.values, fcst.values)
        records.append({"cutoff": train_end.date(), "MAPE_%": metric})
    return pd.DataFrame(records)
