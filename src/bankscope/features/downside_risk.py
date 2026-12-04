
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_trend_momentum.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_downside_risk.csv"
)

TRADING_DAYS = 252
DRAWDOWN_WINDOW = 252
DOWNSIDE_WINDOWS = [20, 60]


def calculate_max_drawdown(prices):
    running_peak = np.maximum.accumulate(prices)
    drawdowns = prices / running_peak - 1

    return np.min(drawdowns)


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    grouped_prices = df.groupby("Ticker")["Adj Close"]
    grouped_returns = df.groupby("Ticker")["Daily Return"]

    # 1. Drawdown from historical running peak
    df["Running_Peak"] = grouped_prices.transform(
        lambda prices: prices.cummax()
    )

    df["Drawdown_From_Peak"] = (
        df["Adj Close"] / df["Running_Peak"] - 1
    )

    # 2. Drawdown from trailing 252-day high
    df["Rolling_252D_High"] = grouped_prices.transform(
        lambda prices: prices.rolling(
            window=DRAWDOWN_WINDOW,
            min_periods=DRAWDOWN_WINDOW
        ).max()
    )

    df["Drawdown_From_252D_High"] = (
        df["Adj Close"] / df["Rolling_252D_High"] - 1
    )

    # 3. Maximum peak-to-trough drawdown within trailing 252 days
    df["Max_Drawdown_252D"] = grouped_prices.transform(
        lambda prices: prices.rolling(
            window=DRAWDOWN_WINDOW,
            min_periods=DRAWDOWN_WINDOW
        ).apply(
            calculate_max_drawdown,
            raw=True
        )
    )

    # 4. Annualized downside deviation
    for window in DOWNSIDE_WINDOWS:
        column = f"Downside_Deviation_{window}D"

        df[column] = grouped_returns.transform(
            lambda returns: (
                np.sqrt(
                    returns.clip(upper=0)
                    .pow(2)
                    .rolling(
                        window=window,
                        min_periods=window
                    )
                    .mean()
                )
                * np.sqrt(TRADING_DAYS)
            )
        )

    df.to_csv(OUTPUT_PATH, index=False)

    feature_columns = [
        "Drawdown_From_Peak",
        "Drawdown_From_252D_High",
        "Max_Drawdown_252D",
        "Downside_Deviation_20D",
        "Downside_Deviation_60D",
    ]

    print("Downside risk feature generation completed.")
    print(f"Output: {OUTPUT_PATH}")

    print("\nFeature summary:")
    print(
        df.groupby("Ticker")[feature_columns]
        .agg(["mean", "min", "max"])
        .round(4)
    )

    print("\nMissing values:")
    print(df[feature_columns].isna().sum())

    print("\nInfinite values:")
    print(
        np.isinf(df[feature_columns].to_numpy()).sum()
    )


if __name__ == "__main__":
    main()
