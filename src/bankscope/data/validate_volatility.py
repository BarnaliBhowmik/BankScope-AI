
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "data" / "processed" / "bankscope_volatility.csv"


def main():
    df = pd.read_csv(INPUT, parse_dates=["Date"])

    assert len(df) == 42096, "Unexpected row count"
    assert df["Ticker"].nunique() == 8, "Unexpected ticker count"

    for ticker, group in df.groupby("Ticker"):
        group = group.sort_values("Date")

        for window in [20, 60]:
            column = f"Volatility_{window}D"

            expected_missing = window
            actual_missing = group[column].isna().sum()

            assert actual_missing == expected_missing, (
                f"{ticker}: unexpected missing values in {column}"
            )

            valid = group[column].dropna()

            assert np.isfinite(valid).all(), (
                f"{ticker}: non-finite values in {column}"
            )

            assert (valid >= 0).all(), (
                f"{ticker}: negative volatility in {column}"
            )

            # Independently recompute the final observation.
            expected = (
                group["Daily Return"]
                .tail(window)
                .std(ddof=1)
                * np.sqrt(252)
            )

            actual = group[column].iloc[-1]

            assert np.isclose(actual, expected, rtol=1e-9), (
                f"{ticker}: calculation mismatch in {column}"
            )

    print("All volatility validation checks passed.")
    print("Rows:", len(df))
    print("Tickers:", df["Ticker"].nunique())
    print("20-day missing values:", df["Volatility_20D"].isna().sum())
    print("60-day missing values:", df["Volatility_60D"].isna().sum())


if __name__ == "__main__":
    main()
