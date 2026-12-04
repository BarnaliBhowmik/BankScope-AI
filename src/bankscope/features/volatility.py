
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "bankscope_returns.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "bankscope_volatility.csv"

TRADING_DAYS = 252
WINDOWS = [20, 60]


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    for window in WINDOWS:
        column = f"Volatility_{window}D"

        df[column] = (
            df.groupby("Ticker")["Daily Return"]
            .transform(
                lambda returns: (
                    returns.rolling(
                        window=window,
                        min_periods=window
                    ).std(ddof=1)
                    * np.sqrt(TRADING_DAYS)
                )
            )
        )

    df.to_csv(OUTPUT_PATH, index=False)

    print("Volatility feature generation completed.")
    print(f"Output: {OUTPUT_PATH}")

    for column in ["Volatility_20D", "Volatility_60D"]:
        print(f"\n{column}")
        print(
            df.groupby("Ticker")[column]
            .agg(["mean", "std", "min", "max", "count"])
            .round(4)
        )

    print("\nMissing values:")
    print(df[["Volatility_20D", "Volatility_60D"]].isna().sum())


if __name__ == "__main__":
    main()
