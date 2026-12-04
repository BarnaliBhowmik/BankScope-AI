
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_volatility.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_trend_momentum.csv"
)

SMA_WINDOWS = [20, 50, 200]
MOMENTUM_WINDOWS = [20, 60]


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    grouped = df.groupby("Ticker")["Adj Close"]

    # Simple moving averages
    for window in SMA_WINDOWS:
        sma_column = f"SMA_{window}D"

        df[sma_column] = grouped.transform(
            lambda prices: prices.rolling(
                window=window,
                min_periods=window
            ).mean()
        )

        # Percentage distance from moving average
        df[f"Price_vs_SMA_{window}D"] = (
            df["Adj Close"] / df[sma_column] - 1
        )

    # Historical momentum
    for window in MOMENTUM_WINDOWS:
        momentum_column = f"Momentum_{window}D"

        df[momentum_column] = grouped.transform(
            lambda prices: prices.pct_change(
                periods=window,
                fill_method=None
            )
        )

    # Save engineered dataset
    df.to_csv(OUTPUT_PATH, index=False)

    print("Trend and momentum feature generation completed.")
    print(f"Output: {OUTPUT_PATH}")

    feature_columns = [
        "SMA_20D",
        "SMA_50D",
        "SMA_200D",
        "Price_vs_SMA_20D",
        "Price_vs_SMA_50D",
        "Price_vs_SMA_200D",
        "Momentum_20D",
        "Momentum_60D",
    ]

    print("\nFeature summary:")
    print(
        df.groupby("Ticker")[feature_columns]
        .mean()
        .round(4)
    )

    print("\nMissing values:")
    print(df[feature_columns].isna().sum())

    print("\nInfinite values:")
    print(
        pd.Series(
            np.isinf(df[feature_columns].to_numpy()).sum(axis=0),
            index=feature_columns
        )
    )


if __name__ == "__main__":
    main()
