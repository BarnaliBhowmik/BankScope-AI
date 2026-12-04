from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bankscope_returns.csv"
)

COLUMNS = [
    "Date",
    "Ticker",
    "Close",
    "Adj Close",
    "Volume",
    "Daily Return",
    "Log Return",
    "Dividends",
    "Stock Splits",
]


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])

    available_columns = [
        column for column in COLUMNS if column in df.columns
    ]

    valid = df.dropna(subset=["Daily Return"]).copy()

    valid["Absolute Return"] = valid["Daily Return"].abs()

    extremes = valid.nlargest(20, "Absolute Return")

    print("========== 20 LARGEST ABSOLUTE DAILY RETURNS ==========")
    print(
        extremes[available_columns + ["Absolute Return"]]
        .to_string(index=False)
    )

    print("\n========== EXTREME RETURNS BY TICKER ==========")

    for ticker in sorted(df["Ticker"].unique()):
        ticker_data = valid[valid["Ticker"] == ticker]

        largest = ticker_data.loc[
            ticker_data["Absolute Return"].idxmax()
        ]

        print(
            f"{ticker}: {largest['Date'].date()} | "
            f"Return: {largest['Daily Return']:.2%}"
        )


if __name__ == "__main__":
    main()
