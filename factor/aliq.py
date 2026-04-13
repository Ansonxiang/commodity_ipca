"""ALIQ: Amihud illiquidity — average of |daily return| / daily volume over the past 12 months."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "ALIQ"
MIN_OBS = 120


def compute_aliq(dm: DataManager) -> pd.DataFrame:
    daily = dm.get_daily_returns()[["date", "symbol", "ret", "volume"]].copy()
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Filter out zero volume to avoid division by zero
    daily = daily[daily["volume"] > 0].copy()
    daily["illiq"] = daily["ret"].abs() / daily["volume"]

    daily["year_month"] = daily["date"].dt.to_period("M")

    # Rolling 252-day mean of illiquidity ratio
    daily[FACTOR_NAME] = (
        daily.groupby("symbol")["illiq"]
        .rolling(252, min_periods=MIN_OBS).mean()
        .reset_index(level=0, drop=True)
    )

    eom = daily.dropna(subset=[FACTOR_NAME]).groupby(["year_month", "symbol"]).last().reset_index()
    result = eom[["year_month", "symbol", FACTOR_NAME]].reset_index(drop=True)
    return result


if __name__ == "__main__":
    dm = DataManager()
    print("Computing ALIQ...")
    df = compute_aliq(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
