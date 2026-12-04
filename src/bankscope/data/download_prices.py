
from pathlib import Path
import logging

import pandas as pd
import yfinance as yf


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "stock_prices"

TICKERS = [
    "BAC",
    "C",
    "GS",
    "JPM",
    "MS",
    "WFC",
    "SPY",
    "XLF",
]

START_DATE = "2006-01-01"

# Yahoo Finance treats the end date as exclusive.
# This includes observations available through December 4, 2026.
END_DATE = "2026-12-05"


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# DATA COLLECTION
# ============================================================

def download_stock_data(ticker: str) -> pd.DataFrame:
    """
    Download historical OHLCV data and corporate actions
    for a given stock ticker.
    """

    logger.info("Downloading data for %s", ticker)

    stock = yf.Ticker(ticker)

    data = stock.history(
        start=START_DATE,
        end=END_DATE,
        auto_adjust=False,
        actions=True,
    )

    if data.empty:
        raise ValueError(f"No historical data returned for {ticker}")

    # Standardize the date index.
    data.index = pd.to_datetime(data.index)

    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)

    data.index.name = "Date"

    data = data.reset_index()

    # Validate essential market-data columns.
    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{ticker}: Missing columns {missing_columns}"
        )

    # Ensure corporate action columns exist.
    for column in ["Dividends", "Stock Splits"]:
        if column not in data.columns:
            data[column] = 0.0

    data["Ticker"] = ticker

    data = data.sort_values("Date").reset_index(drop=True)

    # Data-quality checks.
    if data["Date"].duplicated().any():
        raise ValueError(f"Duplicate dates found for {ticker}")

    if data["Adj Close"].isna().all():
        raise ValueError(f"Adjusted prices missing for {ticker}")

    if (data["Volume"] < 0).any():
        raise ValueError(f"Negative trading volume found for {ticker}")

    return data


# ============================================================
# SAVE RAW DATA
# ============================================================

def save_stock_data(data: pd.DataFrame, ticker: str) -> Path:
    """
    Save downloaded stock data as a CSV file.
    """

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / f"{ticker}.csv"

    data.to_csv(output_path, index=False)

    logger.info("Saved %s to %s", ticker, output_path)

    return output_path


# ============================================================
# PIPELINE EXECUTION
# ============================================================

def main():

    successful_downloads = []
    failed_downloads = []

    for ticker in TICKERS:

        try:
            data = download_stock_data(ticker)

            save_stock_data(data, ticker)

            successful_downloads.append(ticker)

            logger.info(
                "%s | Rows: %d | Start: %s | End: %s",
                ticker,
                len(data),
                data["Date"].min().date(),
                data["Date"].max().date(),
            )

        except Exception as error:
            failed_downloads.append(ticker)

            logger.exception(
                "Failed to download %s: %s",
                ticker,
                error,
            )

    # Final report.
    print("\n========== DOWNLOAD SUMMARY ==========")

    print("Successful:", successful_downloads)
    print("Failed:", failed_downloads)

    print(
        f"Total successful downloads: "
        f"{len(successful_downloads)}/{len(TICKERS)}"
    )

    if failed_downloads:
        raise SystemExit(
            "Data collection incomplete. "
            "Resolve failed tickers before proceeding."
        )


if __name__ == "__main__":
    main()
