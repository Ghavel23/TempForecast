import numpy as np
import pandas as pd

def add_calendar_features(df):
    X = pd.DataFrame(index=df.index)
    X["dow"] = df.index.dayofweek
    X["doy"] = df.index.dayofyear
    X["week"] = df.index.isocalendar().week.astype(int)
    # cyclic encoding
    X["doy_sin"] = np.sin(2*np.pi*X["doy"]/365)
    X["doy_cos"] = np.cos(2*np.pi*X["doy"]/365)
    X["dow_sin"] = np.sin(2*np.pi*X["dow"]/7)
    X["dow_cos"] = np.cos(2*np.pi*X["dow"]/7)
    return X

def add_lag_features(y, lags=(1,2,3,7,14,28), rolls=(7,14)):
    X = pd.DataFrame(index=y.index)
    for l in lags:
        X[f"lag_{l}"] = y.shift(l)
    for r in rolls:
        X[f"rollmean_{r}"] = y.rolling(r).mean().shift(1)
        X[f"rollstd_{r}"]  = y.rolling(r).std().shift(1)
    return X

def make_features(df):
    y = df["temp"].copy()
    Xc = add_calendar_features(df)
    Xl = add_lag_features(y)
    X = pd.concat([Xc, Xl], axis=1).dropna()
    y = y.loc[X.index]
    return X, y
