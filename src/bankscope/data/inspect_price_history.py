
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "bankscope_returns.csv"

EVENTS = [
    ("MS", "2008-10-13"),
    ("C", "2008-11-24"),
    ("C", "2009-02-27"),
    ("BAC", "2009-04-09"),
]


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values(["Ticker", "Date"]).copy()

    # Calculate returns using unadjusted closing prices.
    df["Close Return"] = (
        df.groupby("Ticker")["Close"].pct_change()
    )

    # Compare adjusted and unadjusted price levels.
    df["Adjustment Factor"] = df["Adj Close"] / df["Close"]

    for ticker, event_date in EVENTS:
        event_date = pd.Timestamp(event_date)

        subset = df[
            (df["Ticker"] == ticker)
            & df["Date"].between(
                event_date - pd.Timedelta(days=5),
                event_date + pd.Timedelta(days=5),
            )
        ].copy()

        print(f"\n========== {ticker}: {event_date.date()} ==========")

        print(
            subset[
                [
                    "Date",
                    "Close",
                    "Adj Close",
                    "Close Return",
                    "Daily Return",
                    "Adjustment Factor",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
