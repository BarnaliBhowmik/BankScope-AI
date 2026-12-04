
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "stock_prices"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]

PRICE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
]


# ============================================================
# DATA QUALITY ASSESSMENT
# ============================================================

def assess_data_quality(file_path: Path) -> dict:

    df = pd.read_csv(file_path)

    ticker = file_path.stem

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "Ticker": ticker,
            "Rows": len(df),
            "Missing Columns": ", ".join(missing_columns),
            "Status": "SCHEMA ERROR",
        }

    # Parse dates.
    dates = pd.to_datetime(df["Date"], errors="coerce")

    # Convert numeric columns safely.
    numeric = df[PRICE_COLUMNS + ["Volume"]].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Missing values.
    missing_values = numeric.isna().sum().sum()

    missing_adjusted_prices = numeric["Adj Close"].isna().sum()

    invalid_dates = dates.isna().sum()

    # Duplicate dates.
    duplicate_dates = dates.duplicated().sum()

    # Invalid or non-positive prices.
    invalid_price_rows = (
        numeric[PRICE_COLUMNS].isna().any(axis=1)
        | (numeric[PRICE_COLUMNS] <= 0).any(axis=1)
    )

    # OHLC consistency.
    high = numeric["High"]
    low = numeric["Low"]
    open_price = numeric["Open"]
    close = numeric["Close"]

    invalid_ohlc = (
        (high < low)
        | (high < open_price)
        | (high < close)
        | (low > open_price)
        | (low > close)
    ).fillna(False)

    # Volume checks.
    negative_volume = (numeric["Volume"] < 0).sum()

    zero_volume = (numeric["Volume"] == 0).sum()

    # Check chronological ordering.
    chronological = dates.is_monotonic_increasing

    # Corporate actions.
    dividends = (
        pd.to_numeric(df["Dividends"], errors="coerce")
        if "Dividends" in df.columns
        else pd.Series(dtype=float)
    )

    splits = (
        pd.to_numeric(df["Stock Splits"], errors="coerce")
        if "Stock Splits" in df.columns
        else pd.Series(dtype=float)
    )

    return {
        "Ticker": ticker,
        "Rows": len(df),
        "Start Date": dates.min(),
        "End Date": dates.max(),
        "Missing Numeric Values": int(missing_values),
        "Missing Adjusted Prices": int(missing_adjusted_prices),
        "Invalid Dates": int(invalid_dates),
        "Duplicate Dates": int(duplicate_dates),
        "Invalid Price Rows": int(invalid_price_rows.sum()),
        "OHLC Inconsistencies": int(invalid_ohlc.sum()),
        "Negative Volume": int(negative_volume),
        "Zero Volume": int(zero_volume),
        "Chronologically Sorted": chronological,
        "Dividend Events": int((dividends.fillna(0) != 0).sum()),
        "Stock Split Events": int((splits.fillna(0) != 0).sum()),
        "Status": "REVIEW REQUIRED",
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {RAW_DATA_DIR}"
        )

    reports = []

    for file_path in files:

        print(f"Checking {file_path.stem}...")

        report = assess_data_quality(file_path)

        reports.append(report)

    report_df = pd.DataFrame(reports)

    output_path = (
        PROCESSED_DIR / "data_quality_report.csv"
    )

    report_df.to_csv(output_path, index=False)

    print("\n========== DATA QUALITY REPORT ==========")

    print(report_df.to_string(index=False))

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
