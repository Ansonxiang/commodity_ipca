"""MOM3: Cumulative return from month t-3 to t-1."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "MOM3"


def compute_mom3(dm: DataManager) -> pd.DataFrame:
    monthly = dm.get_monthly_returns()[["year_month", "symbol", "ret"]].copy()
    monthly = monthly.sort_values(["symbol", "year_month"]).reset_index(drop=True)

    # Cumulative return over [t-3, t-2, t-1]
    monthly["1+ret"] = 1 + monthly["ret"]
    monthly["cum3"] = (
        monthly.groupby("symbol")["1+ret"]
        .rolling(3, min_periods=3).apply(np.prod, raw=True)
        .reset_index(level=0, drop=True)
    )
    monthly[FACTOR_NAME] = monthly["cum3"] - 1

    # Shift so that for month t we use returns from t-3 to t-1
    monthly[FACTOR_NAME] = monthly.groupby("symbol")[FACTOR_NAME].shift(1)

    result = monthly[["year_month", "symbol", FACTOR_NAME]].dropna(subset=[FACTOR_NAME])
    return result.reset_index(drop=True)


if __name__ == "__main__":
    dm = DataManager()
    print("Computing MOM3...")
    df = compute_mom3(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
