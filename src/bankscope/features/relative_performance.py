
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_volume_liquidity.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bankscope_relative_performance.csv"
)

BENCHMARKS = ["SPY", "XLF"]
WINDOWS = [20, 60]


def add_benchmark_features(df, benchmark):
    benchmark_returns = (
        df.loc[
            df["Ticker"] == benchmark,
            ["Date", "Daily Return"]
        ]
        .rename(
            columns={
                "Daily Return": f"{benchmark}_Benchmark_Return"
            }
        )
    )

    benchmark_column = f"{benchmark}_Benchmark_Return"

    df = df.merge(
        benchmark_returns,
        on="Date",
        how="left",
        validate="many_to_one"
    )

    df[f"Relative_Return_vs_{benchmark}"] = (
        df["Daily Return"] - df[benchmark_column]
    )

    for window in WINDOWS:
        correlation_column = (
            f"Rolling_Correlation_{window}D_vs_{benchmark}"
        )

        beta_column = (
            f"Rolling_Beta_{window}D_vs_{benchmark}"
        )

        for _, group in df.groupby("Ticker", sort=False):
            asset_returns = group["Daily Return"]
            benchmark_series = group[benchmark_column]

            correlation = asset_returns.rolling(
                window=window,
                min_periods=window
            ).corr(benchmark_series)

            covariance = asset_returns.rolling(
                window=window,
                min_periods=window
            ).cov(benchmark_series)

            benchmark_variance = benchmark_series.rolling(
                window=window,
                min_periods=window
            ).var(ddof=1)

            beta = covariance / benchmark_variance

            df.loc[
                group.index, correlation_column
            ] = correlation.to_numpy()

            df.loc[
                group.index, beta_column
            ] = beta.to_numpy()

    df = df.drop(columns=[benchmark_column])

    return df


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    for benchmark in BENCHMARKS:
        df = add_benchmark_features(df, benchmark)

    feature_columns = [
        "Relative_Return_vs_SPY",
        "Relative_Return_vs_XLF",
        "Rolling_Correlation_20D_vs_SPY",
        "Rolling_Correlation_60D_vs_SPY",
        "Rolling_Beta_20D_vs_SPY",
        "Rolling_Beta_60D_vs_SPY",
        "Rolling_Correlation_20D_vs_XLF",
        "Rolling_Correlation_60D_vs_XLF",
        "Rolling_Beta_20D_vs_XLF",
        "Rolling_Beta_60D_vs_XLF",
    ]

    df.to_csv(OUTPUT_PATH, index=False)

    print("Relative performance feature generation completed.")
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
