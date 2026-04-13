"""MAX: Maximum daily return in the past month."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "MAX"


def compute_max_ret(dm: DataManager) -> pd.DataFrame:
    daily = dm.get_daily_returns()[["date", "symbol", "ret"]].copy()
    daily["year_month"] = daily["date"].dt.to_period("M")

    result = (
        daily.groupby(["year_month", "symbol"])["ret"]
        .max()
        .reset_index()
        .rename(columns={"ret": FACTOR_NAME})
    )
    return result.reset_index(drop=True)


if __name__ == "__main__":
    dm = DataManager()
    print("Computing MAX...")
    df = compute_max_ret(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
