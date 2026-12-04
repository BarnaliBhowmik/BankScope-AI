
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

df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
df = df.sort_values(["Ticker", "Date"]).copy()

FEATURES = [
    "Average_Volume_20D",
    "Average_Volume_60D",
    "Volume_Ratio_20D",
    "Dollar_Volume",
    "Average_Dollar_Volume_20D",
    "Volume_Std_20D",
    "Volume_Volatility_20D",
]

EXPECTED_MISSING = {
    "Average_Volume_20D": 152,
    "Average_Volume_60D": 472,
    "Volume_Ratio_20D": 152,
    "Dollar_Volume": 0,
    "Average_Dollar_Volume_20D": 152,
    "Volume_Std_20D": 152,
    "Volume_Volatility_20D": 152,
}


def validate_structure():
    assert len(df) == 42096
    assert df["Ticker"].nunique() == 8
    assert not df.duplicated(["Ticker", "Date"]).any()

    print("Structure validation: PASSED")


def validate_missing_values():
    actual = df[FEATURES].isna().sum().to_dict()

    assert actual == EXPECTED_MISSING, (
        f"Unexpected missing values:\n{actual}"
    )

    print("Missing-value validation: PASSED")


def validate_numeric_values():
    values = df[FEATURES].to_numpy(dtype=float)

    assert np.isfinite(values[~np.isnan(values)]).all()

    non_negative = [
        "Average_Volume_20D",
        "Average_Volume_60D",
        "Volume_Ratio_20D",
        "Dollar_Volume",
        "Average_Dollar_Volume_20D",
        "Volume_Std_20D",
        "Volume_Volatility_20D",
    ]

    for column in non_negative:
        assert (df[column].dropna() >= 0).all()

    print("Numeric and range validation: PASSED")


def validate_calculations():
    grouped = df.groupby("Ticker", sort=False)

    expected_20d = grouped["Volume"].transform(
        lambda x: x.rolling(20, min_periods=20).mean()
    )

    expected_60d = grouped["Volume"].transform(
        lambda x: x.rolling(60, min_periods=60).mean()
    )

    expected_dollar_volume = df["Close"] * df["Volume"]

    expected_avg_dollar_volume = (
        df.assign(Expected_Dollar_Volume=expected_dollar_volume)
        .groupby("Ticker", sort=False)["Expected_Dollar_Volume"]
        .transform(lambda x: x.rolling(20, min_periods=20).mean())
    )

    expected_volume_std = grouped["Volume"].transform(
        lambda x: x.rolling(20, min_periods=20).std(ddof=1)
    )

    expected_ratio = df["Volume"] / expected_20d
    expected_cv = expected_volume_std / expected_20d

    checks = {
        "Average_Volume_20D": expected_20d,
        "Average_Volume_60D": expected_60d,
        "Volume_Ratio_20D": expected_ratio,
        "Dollar_Volume": expected_dollar_volume,
        "Average_Dollar_Volume_20D": expected_avg_dollar_volume,
        "Volume_Std_20D": expected_volume_std,
        "Volume_Volatility_20D": expected_cv,
    }

    for column, expected in checks.items():
        np.testing.assert_allclose(
            df[column].to_numpy(dtype=float),
            expected.to_numpy(dtype=float),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )

    print("Independent calculation validation: PASSED")


def main():
    print("========== VOLUME & LIQUIDITY VALIDATION ==========\n")

    validate_structure()
    validate_missing_values()
    validate_numeric_values()
    validate_calculations()

    print("\nALL VOLUME AND LIQUIDITY VALIDATIONS PASSED.")


if __name__ == "__main__":
    main()
