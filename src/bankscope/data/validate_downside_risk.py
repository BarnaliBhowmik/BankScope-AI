
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_downside_risk.csv"
)

TRADING_DAYS = 252


def calculate_max_drawdown(prices):
    running_peak = np.maximum.accumulate(prices)
    drawdowns = prices / running_peak - 1
    return np.min(drawdowns)


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    assert len(df) == 42096
    assert df["Ticker"].nunique() == 8
    assert not df.duplicated(["Ticker", "Date"]).any()

    feature_columns = [
        "Drawdown_From_Peak",
        "Drawdown_From_252D_High",
        "Max_Drawdown_252D",
        "Downside_Deviation_20D",
        "Downside_Deviation_60D",
    ]

    # Check missing-value counts.
    expected_missing = {
        "Drawdown_From_Peak": 0,
        "Drawdown_From_252D_High": 251 * 8,
        "Max_Drawdown_252D": 251 * 8,
        "Downside_Deviation_20D": 20 * 8,
        "Downside_Deviation_60D": 60 * 8,
    }

    for column, expected in expected_missing.items():
        actual = df[column].isna().sum()

        assert actual == expected, (
            f"{column}: expected {expected} missing, got {actual}"
        )

    # All feature values must be finite when present.
    for column in feature_columns:
        values = df[column].dropna().to_numpy()

        assert np.isfinite(values).all(), (
            f"Non-finite values in {column}"
        )

    # Drawdowns must never be positive.
    drawdown_columns = [
        "Drawdown_From_Peak",
        "Drawdown_From_252D_High",
        "Max_Drawdown_252D",
    ]

    for column in drawdown_columns:
        assert (df[column].dropna() <= 1e-10).all(), (
            f"Positive drawdown found in {column}"
        )

    # Downside deviations cannot be negative.
    for column in [
        "Downside_Deviation_20D",
        "Downside_Deviation_60D",
    ]:
        assert (df[column].dropna() >= 0).all()

    # Independently verify selected calculations.
    for ticker, group in df.groupby("Ticker"):
        group = group.sort_values("Date")

        prices = group["Adj Close"]
        returns = group["Daily Return"]

        # Verify historical peak drawdown.
        expected_running_peak = prices.cummax()
        expected_drawdown = (
            prices / expected_running_peak - 1
        )

        np.testing.assert_allclose(
            group["Drawdown_From_Peak"].to_numpy(),
            expected_drawdown.to_numpy(),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-9,
        )

        # Verify rolling maximum drawdown.
        expected_max_drawdown = prices.rolling(
            252,
            min_periods=252
        ).apply(calculate_max_drawdown, raw=True)

        np.testing.assert_allclose(
            group["Max_Drawdown_252D"].to_numpy(),
            expected_max_drawdown.to_numpy(),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-9,
        )

        # Verify 20-day downside deviation.
        expected_downside = (
            np.sqrt(
                returns.clip(upper=0)
                .pow(2)
                .rolling(20, min_periods=20)
                .mean()
            )
            * np.sqrt(TRADING_DAYS)
        )

        np.testing.assert_allclose(
            group["Downside_Deviation_20D"].to_numpy(),
            expected_downside.to_numpy(),
            equal_nan=True,
            rtol=1e-9,
            atol=1e-9,
        )

    print("All downside risk validation checks passed.")
    print(f"Rows: {len(df)}")
    print(f"Tickers: {df['Ticker'].nunique()}")

    print("\nMissing values:")
    print(df[feature_columns].isna().sum())


if __name__ == "__main__":
    main()
