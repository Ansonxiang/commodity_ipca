"""MOM12: Cumulative return from month t-12 to t-2 (skip most recent month)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "MOM12"


def compute_mom12(dm: DataManager) -> pd.DataFrame:
    monthly = dm.get_monthly_returns()[["year_month", "symbol", "ret"]].copy()
    monthly = monthly.sort_values(["symbol", "year_month"]).reset_index(drop=True)

    monthly["1+ret"] = 1 + monthly["ret"]

    # Cumulative return over 11 months [t-12, ..., t-2]
    # = product of (1+ret) for 11 months, shifted by 2 (skip t-1)
    # First compute rolling 11-month product, then shift by 2
    monthly["cum11"] = (
        monthly.groupby("symbol")["1+ret"]
        .rolling(11, min_periods=11).apply(np.prod, raw=True)
        .reset_index(level=0, drop=True)
    )
    monthly["cum11"] = monthly["cum11"] - 1
    # Shift by 2: the 11-month window ending at row gives months ending at that row,
    # we need it to end at t-2, so shift by 2 from current month t
    monthly[FACTOR_NAME] = monthly.groupby("symbol")["cum11"].shift(2)

    result = monthly[["year_month", "symbol", FACTOR_NAME]].dropna(subset=[FACTOR_NAME])
    return result.reset_index(drop=True)


if __name__ == "__main__":
    dm = DataManager()
    print("Computing MOM12...")
    df = compute_mom12(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
