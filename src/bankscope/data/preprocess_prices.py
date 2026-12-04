from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "stock_prices"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROCESSED_DIR / "stock_prices"

TICKERS = ["BAC", "C", "GS", "JPM", "MS", "WFC", "SPY", "XLF"]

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

NUMERIC_COLUMNS = PRICE_COLUMNS + ["Volume"]


def load_and_validate(ticker: str):
    """Load a raw dataset and remove invalid essential price records."""

    file_path = RAW_DATA_DIR / f"{ticker}.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing dataset: {file_path}")

    df = pd.read_csv(file_path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{ticker}: Missing required columns: {missing_columns}"
        )

    if "Ticker" in df.columns:
        unexpected = df["Ticker"].dropna().unique().tolist()
        if unexpected != [ticker]:
            raise ValueError(
                f"{ticker}: Unexpected ticker values: {unexpected}"
            )
    else:
        df["Ticker"] = ticker

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    if df["Date"].isna().any():
        raise ValueError(f"{ticker}: Invalid dates found.")

    if df["Date"].duplicated().any():
        raise ValueError(f"{ticker}: Duplicate dates found.")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    original_rows = len(df)

    # Reject records with missing or non-positive price values.
    valid_prices = (
        df[PRICE_COLUMNS].notna().all(axis=1)
        & (df[PRICE_COLUMNS] > 0).all(axis=1)
    )

    # Volume must be present and non-negative.
    valid_volume = (
        df["Volume"].notna()
        & (df["Volume"] >= 0)
    )

    invalid_mask = ~(valid_prices & valid_volume)

    removed_rows = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].copy()

    # Check OHLC relationships before accepting records.
    inconsistent = (
        (df["High"] < df["Low"])
        | (df["High"] < df["Open"])
        | (df["High"] < df["Close"])
        | (df["Low"] > df["Open"])
        | (df["Low"] > df["Close"])
    )

    if inconsistent.any():
        raise ValueError(
            f"{ticker}: {inconsistent.sum()} OHLC inconsistencies found."
        )

    df = df.sort_values("Date").reset_index(drop=True)

    return df, {
        "Ticker": ticker,
        "Original Rows": original_rows,
        "Invalid Rows Removed": removed_rows,
        "Valid Rows Before Alignment": len(df),
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {}
    reports = []

    print("========== LOADING RAW DATA ==========")

    for ticker in TICKERS:
        df, report = load_and_validate(ticker)

        datasets[ticker] = df
        reports.append(report)

        print(
            f"{ticker}: {len(df)} valid rows | "
            f"{report['Invalid Rows Removed']} invalid rows removed"
        )

    # Use dates present in every ticker dataset.
    common_dates = set(datasets[TICKERS[0]]["Date"])

    for ticker in TICKERS[1:]:
        common_dates.intersection_update(datasets[ticker]["Date"])

    if not common_dates:
        raise ValueError("No common trading dates across all tickers.")

    common_dates = sorted(common_dates)

    aligned_datasets = []

    print("\n========== ALIGNING TRADING DATES ==========")

    for ticker in TICKERS:
        df = datasets[ticker]

        aligned = (
            df[df["Date"].isin(common_dates)]
            .sort_values("Date")
            .reset_index(drop=True)
        )

        reports[TICKERS.index(ticker)][
            "Rows After Alignment"
        ] = len(aligned)

        reports[TICKERS.index(ticker)][
            "Rows Removed During Alignment"
        ] = len(df) - len(aligned)

        output_path = CLEANED_DIR / f"{ticker}.csv"
        aligned.to_csv(output_path, index=False)

        aligned_datasets.append(aligned)

        print(
            f"{ticker}: {len(aligned)} aligned rows | "
            f"Saved: {output_path.name}"
        )

    # Combine all tickers into one dataset.
    combined = pd.concat(aligned_datasets, ignore_index=True)

    combined = combined.sort_values(
        ["Date", "Ticker"]
    ).reset_index(drop=True)

    combined_path = PROCESSED_DIR / "bankscope_stock_prices.csv"
    combined.to_csv(combined_path, index=False)

    # Save preprocessing report.
    report_df = pd.DataFrame(reports)

    report_df["Common Trading Dates"] = len(common_dates)
    report_df["Common Start Date"] = common_dates[0]
    report_df["Common End Date"] = common_dates[-1]

    report_path = PROCESSED_DIR / "preprocessing_report.csv"
    report_df.to_csv(report_path, index=False)

    print("\n========== PREPROCESSING SUMMARY ==========")
    print(report_df.to_string(index=False))

    print("\nCombined dataset:")
    print(f"Rows: {len(combined)}")
    print(f"Tickers: {combined['Ticker'].nunique()}")
    print(f"Trading dates: {combined['Date'].nunique()}")
    print(f"Date range: {common_dates[0]} to {common_dates[-1]}")

    print(f"\nCombined dataset saved: {combined_path}")
    print(f"Preprocessing report saved: {report_path}")
    print(f"Individual datasets saved: {CLEANED_DIR}")


if __name__ == "__main__":
    main()
