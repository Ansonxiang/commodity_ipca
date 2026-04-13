"""R52WH: Ratio of current price to 52-week (252 trading day) high."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "R52WH"


def compute_r52wh(dm: DataManager) -> pd.DataFrame:
    daily = dm.get_daily_returns()[["date", "symbol", "settle"]].copy()
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    # 252-day rolling max of settle
    daily["max_252"] = (
        daily.groupby("symbol")["settle"]
        .rolling(252, min_periods=200).max()
        .reset_index(level=0, drop=True)
    )
    daily[FACTOR_NAME] = daily["settle"] / daily["max_252"]

    # Take end-of-month values
    daily["year_month"] = daily["date"].dt.to_period("M")
    eom = daily.dropna(subset=[FACTOR_NAME]).groupby(["year_month", "symbol"]).last().reset_index()

    result = eom[["year_month", "symbol", FACTOR_NAME]].reset_index(drop=True)
    return result


if __name__ == "__main__":
    dm = DataManager()
    print("Computing R52WH...")
    df = compute_r52wh(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
