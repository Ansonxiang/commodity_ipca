"""VOLM: Volume momentum — log(avg volume past 1 month / avg volume past 12 months)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "VOLM"


def compute_volm(dm: DataManager) -> pd.DataFrame:
    daily = dm.get_daily_returns()[["date", "symbol", "volume"]].copy()
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
    daily = daily[daily["volume"] > 0]

    daily["year_month"] = daily["date"].dt.to_period("M")

    # Monthly average volume
    monthly_vol = (
        daily.groupby(["year_month", "symbol"])["volume"]
        .mean()
        .reset_index()
        .rename(columns={"volume": "vol_1m"})
    )
    monthly_vol = monthly_vol.sort_values(["symbol", "year_month"]).reset_index(drop=True)

    # 12-month rolling average volume
    monthly_vol["vol_12m"] = (
        monthly_vol.groupby("symbol")["vol_1m"]
        .rolling(12, min_periods=12).mean()
        .reset_index(level=0, drop=True)
    )

    monthly_vol = monthly_vol.dropna(subset=["vol_12m"])
    monthly_vol = monthly_vol[monthly_vol["vol_12m"] > 0]
    monthly_vol[FACTOR_NAME] = np.log(monthly_vol["vol_1m"] / monthly_vol["vol_12m"])

    result = monthly_vol[["year_month", "symbol", FACTOR_NAME]].reset_index(drop=True)
    return result


if __name__ == "__main__":
    dm = DataManager()
    print("Computing VOLM...")
    df = compute_volm(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
