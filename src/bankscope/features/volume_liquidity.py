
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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_volume_liquidity.csv"
)

WINDOWS = [20, 60]


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    grouped = df.groupby("Ticker", sort=False)

    # 1. Rolling average trading volume
    for window in WINDOWS:
        column = f"Average_Volume_{window}D"

        df[column] = grouped["Volume"].transform(
            lambda volume: volume.rolling(
                window=window,
                min_periods=window
            ).mean()
        )

    # 2. Volume ratio relative to 20-day average
    df["Volume_Ratio_20D"] = (
        df["Volume"] / df["Average_Volume_20D"]
    )

    # 3. Approximate daily dollar volume
    df["Dollar_Volume"] = df["Close"] * df["Volume"]

    # 4. Average dollar volume over 20 trading days
    df["Average_Dollar_Volume_20D"] = (
        grouped["Dollar_Volume"].transform(
            lambda values: values.rolling(
                window=20,
                min_periods=20
            ).mean()
        )
    )

    # 5. Rolling standard deviation of trading volume
    df["Volume_Std_20D"] = grouped["Volume"].transform(
        lambda volume: volume.rolling(
            window=20,
            min_periods=20
        ).std(ddof=1)
    )

    # 6. Volume coefficient of variation
    df["Volume_Volatility_20D"] = (
        df["Volume_Std_20D"] / df["Average_Volume_20D"]
    )

    df.to_csv(OUTPUT_PATH, index=False)

    feature_columns = [
        "Average_Volume_20D",
        "Average_Volume_60D",
        "Volume_Ratio_20D",
        "Dollar_Volume",
        "Average_Dollar_Volume_20D",
        "Volume_Std_20D",
        "Volume_Volatility_20D",
    ]

    print("Volume and liquidity feature generation completed.")
    print(f"Output: {OUTPUT_PATH}")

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
        np.isinf(df[feature_columns].to_numpy()).sum()
    )


if __name__ == "__main__":
    main()
