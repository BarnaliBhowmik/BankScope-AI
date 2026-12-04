from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DATA_PATH = PROCESSED_DIR / "bankscope_stock_prices.csv"

EXPECTED_TICKERS = {
    "BAC", "C", "GS", "JPM", "MS", "WFC", "SPY", "XLF"
}

PRICE_COLUMNS = [
    "Open", "High", "Low", "Close", "Adj Close", "Volume"
]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])

    print("========== DATASET VALIDATION ==========")

    # 1. Dataset dimensions
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    # 2. Ticker validation
    actual_tickers = set(df["Ticker"].unique())
    print(f"Tickers found: {sorted(actual_tickers)}")

    assert actual_tickers == EXPECTED_TICKERS, (
        f"Unexpected ticker set: {actual_tickers}"
    )

    # 3. Missing values
    missing = df[PRICE_COLUMNS].isna().sum()
    print("\nMissing numeric values:")
    print(missing.to_string())

    assert missing.sum() == 0, "Missing numeric values detected."

    # 4. Duplicate ticker-date combinations
    duplicates = df.duplicated(
        subset=["Date", "Ticker"]
    ).sum()

    print(f"\nDuplicate ticker-date records: {duplicates}")
    assert duplicates == 0

    # 5. Trading-date alignment
    dates_per_ticker = df.groupby("Ticker")["Date"].nunique()

    print("\nTrading dates per ticker:")
    print(dates_per_ticker.to_string())

    assert dates_per_ticker.nunique() == 1

    # 6. Expected record count
    expected_rows = (
        len(EXPECTED_TICKERS) * dates_per_ticker.iloc[0]
    )

    assert len(df) == expected_rows

    # 7. Date range
    print(f"\nDate range: {df['Date'].min()} to {df['Date'].max()}")

    # 8. Final result
    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
