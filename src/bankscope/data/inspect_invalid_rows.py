from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "stock_prices"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

NUMERIC_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]


def inspect_file(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    missing_mask = df[NUMERIC_COLUMNS].isna().any(axis=1)

    invalid_price_mask = (
        df[["Open", "High", "Low", "Close", "Adj Close"]]
        .le(0)
        .any(axis=1)
    )

    problem_rows = df[missing_mask | invalid_price_mask].copy()

    if not problem_rows.empty:
        problem_rows["Issue"] = "Missing or non-positive numeric value"
        problem_rows["Source File"] = file_path.name

    return problem_rows


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError("No stock CSV files found.")

    results = []

    for file_path in files:
        problem_rows = inspect_file(file_path)

        if not problem_rows.empty:
            results.append(problem_rows)

    if results:
        report = pd.concat(results, ignore_index=True)

        output_path = PROCESSED_DIR / "invalid_stock_rows.csv"
        report.to_csv(output_path, index=False)

        print("\n========== INVALID RECORDS ==========")
        print(report.to_string(index=False))
        print(f"\nSaved detailed report to: {output_path}")
    else:
        print("No missing or non-positive numeric records found.")


if __name__ == "__main__":
    main()