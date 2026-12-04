from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_stock_prices.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_returns.csv"
)


def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple and logarithmic daily returns per ticker."""

    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    if (df["Adj Close"] <= 0).any():
        raise ValueError("Non-positive adjusted closing prices detected.")

    previous_adjusted_close = (
        df.groupby("Ticker")["Adj Close"].shift(1)
    )

    df["Daily Return"] = (
        df["Adj Close"] / previous_adjusted_close
    ) - 1

    df["Log Return"] = np.log(
        df["Adj Close"] / previous_adjusted_close
    )

    return df


def validate_returns(df: pd.DataFrame):
    """Validate the calculated return features."""

    for ticker, group in df.groupby("Ticker"):

        group = group.sort_values("Date")

        # First observation has no previous trading-day price.
        assert pd.isna(group["Daily Return"].iloc[0])
        assert pd.isna(group["Log Return"].iloc[0])

        # Remaining observations must have valid returns.
        assert group["Daily Return"].iloc[1:].notna().all()
        assert group["Log Return"].iloc[1:].notna().all()

        assert np.isfinite(
            group["Daily Return"].iloc[1:]
        ).all()

        assert np.isfinite(
            group["Log Return"].iloc[1:]
        ).all()

    print("All return validation checks passed.")


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    print("========== CALCULATING RETURNS ==========")

    result = calculate_returns(df)

    validate_returns(result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\n========== RETURN SUMMARY ==========")

    summary = result.groupby("Ticker").agg(
        Mean_Daily_Return=("Daily Return", "mean"),
        Daily_Return_Std=("Daily Return", "std"),
        Minimum_Return=("Daily Return", "min"),
        Maximum_Return=("Daily Return", "max"),
        Valid_Return_Observations=("Daily Return", "count"),
    )

    print(summary.to_string())

    print(f"\nTotal records: {len(result)}")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
