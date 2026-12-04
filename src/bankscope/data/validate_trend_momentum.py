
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

SMA_WINDOWS = [20, 50, 200]
MOMENTUM_WINDOWS = [20, 60]


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    assert len(df) == 42096, "Unexpected row count."
    assert df["Ticker"].nunique() == 8, "Unexpected ticker count."
    assert not df.duplicated(["Ticker", "Date"]).any(), (
        "Duplicate ticker-date records found."
    )

    # Check expected missing values for each indicator.
    for window in SMA_WINDOWS:
        column = f"SMA_{window}D"
        expected_missing = window - 1

        missing_per_ticker = (
            df.groupby("Ticker")[column].apply(lambda x: x.isna().sum())
        )

        assert (missing_per_ticker == expected_missing).all(), (
            f"Unexpected missing values in {column}"
        )

    for window in MOMENTUM_WINDOWS:
        column = f"Momentum_{window}D"
        expected_missing = window

        missing_per_ticker = (
            df.groupby("Ticker")[column].apply(lambda x: x.isna().sum())
        )

        assert (missing_per_ticker == expected_missing).all(), (
            f"Unexpected missing values in {column}"
        )

    # Check all feature values are finite when present.
    feature_columns = [
        "SMA_20D", "SMA_50D", "SMA_200D",
        "Price_vs_SMA_20D",
        "Price_vs_SMA_50D",
        "Price_vs_SMA_200D",
        "Momentum_20D", "Momentum_60D",
    ]

    for column in feature_columns:
        values = df[column].dropna().to_numpy()
        assert np.isfinite(values).all(), (
            f"Non-finite values found in {column}"
        )

    # Independently verify selected SMA and momentum calculations.
    for ticker, group in df.groupby("Ticker"):
        group = group.sort_values("Date")

        prices = group["Adj Close"]

        expected_sma = prices.rolling(20, min_periods=20).mean()
        expected_momentum = prices.pct_change(
            periods=20,
            fill_method=None
        )

        np.testing.assert_allclose(
            group["SMA_20D"].to_numpy(),
            expected_sma.to_numpy(),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-9,
        )

        np.testing.assert_allclose(
            group["Momentum_20D"].to_numpy(),
            expected_momentum.to_numpy(),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-9,
        )

    print("All trend and momentum validation checks passed.")
    print(f"Rows: {len(df)}")
    print(f"Tickers: {df['Ticker'].nunique()}")
    print("\nMissing values:")
    print(df[feature_columns].isna().sum())


if __name__ == "__main__":
    main()
