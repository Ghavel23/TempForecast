import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from .data import get_data
from .features import make_features
from .models import fit_ridge, ridge_forecast_recursive, fit_sarimax, save_model, load_model
from .backtest import rolling_origin_backtest

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="Berlin")
    ap.add_argument("--use_local", action="store_true", help="Use data/temperature_daily.csv if present")
    ap.add_argument("--model", choices=["ridge","sarimax"], default="ridge")
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    df = get_data(prefer_local=args.use_local, city=args.city, start="2015-01-01")
    df = df.rename(columns={"temp":"temp"}).dropna()

    # Train/test split (last 60 days for evaluation/visualization)
    train = df.iloc[:-60]
    test  = df.iloc[-60:]

    # Train
    if args.model == "ridge":
        X_train, y_train = make_features(train)
        model = fit_ridge(X_train, y_train, alpha=2.0)
        Path("outputs/models").mkdir(parents=True, exist_ok=True)
        save_model(model, "outputs/models/ridge.joblib")
        # Forecast next args.horizon days from end of full data
        X_full, _ = make_features(df)
        forecast = ridge_forecast_recursive(model, X_full, df["temp"].loc[X_full.index], steps=args.horizon, feature_maker=make_features)
    else:
        model = fit_sarimax(train["temp"])
        Path("outputs/models").mkdir(parents=True, exist_ok=True)
        model.save("outputs/models/sarimax.pkl")
        forecast = model.get_forecast(steps=args.horizon).predicted_mean
        forecast.name = "forecast"

    # Backtest metrics
    bt = rolling_origin_backtest(df["temp"], make_features, 
                                 (lambda X,y: fit_ridge(X,y,alpha=2.0)) if args.model=="ridge" else (lambda X,y: fit_sarimax(y)),
                                 (lambda m, Xf, yf, steps, feature_maker: ridge_forecast_recursive(m, Xf, yf, steps, feature_maker)) if args.model=="ridge" else
                                 (lambda m, Xf, yf, steps, feature_maker: m.get_forecast(steps=steps).predicted_mean),
                                 horizon=args.horizon, n_splits=5)
    bt.to_csv("outputs/backtest_metrics.csv", index=False)

    # Save forecast
    forecast.to_frame().to_csv("outputs/forecast.csv")

    # Plot
    if args.plot:
        last = 120
        ax = df["temp"].iloc[-last:].plot(label="history", figsize=(10,5))
        forecast.plot(ax=ax, label="forecast")
        plt.title(f"{args.city} — 7-day temperature forecast ({args.model})")
        plt.legend()
        Path("outputs/figures").mkdir(parents=True, exist_ok=True)
        plt.savefig("outputs/figures/forecast.png", bbox_inches="tight")
        plt.show()

    print("Saved: outputs/forecast.csv, outputs/backtest_metrics.csv, outputs/models/*")

if __name__ == "__main__":
    main()
