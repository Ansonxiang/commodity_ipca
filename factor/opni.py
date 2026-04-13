"""OPNI: Open interest change — percentage change in open interest over the past month."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "OPNI"


def compute_opni(dm: DataManager) -> pd.DataFrame:
    # Use aggregate OI across ALL real contracts (FSTYPE=2) per symbol per day
    # to avoid rollover jumps in continuous/main contract OI
    raw = dm._load_daily_quotes()
    real = raw[raw["FSTYPE"] == config.FSTYPE_REAL][["date", "SYMBOL", "OPEN_INTEREST"]].copy()
    real = real.rename(columns={"SYMBOL": "symbol", "OPEN_INTEREST": "open_interest"})
    real = real.dropna(subset=["open_interest"])

    # Sum OI across all delivery months for each symbol-day
    agg_oi = real.groupby(["date", "symbol"])["open_interest"].sum().reset_index()
    agg_oi = agg_oi.sort_values(["symbol", "date"])
    agg_oi["year_month"] = agg_oi["date"].dt.to_period("M")

    # End-of-month aggregate open interest
    eom_oi = (
        agg_oi.sort_values(["symbol", "date"])
        .groupby(["year_month", "symbol"])["open_interest"]
        .last()
        .reset_index()
        .rename(columns={"open_interest": "oi"})
    )
    eom_oi = eom_oi.sort_values(["symbol", "year_month"]).reset_index(drop=True)

    eom_oi["oi_prev"] = eom_oi.groupby("symbol")["oi"].shift(1)
    eom_oi = eom_oi.dropna(subset=["oi_prev"])
    eom_oi = eom_oi[eom_oi["oi_prev"] > 0]
    eom_oi[FACTOR_NAME] = (eom_oi["oi"] - eom_oi["oi_prev"]) / eom_oi["oi_prev"]

    # Clip extreme values from newly-listed commodities with very low initial OI
    eom_oi[FACTOR_NAME] = eom_oi[FACTOR_NAME].clip(-1, 5)

    result = eom_oi[["year_month", "symbol", FACTOR_NAME]].reset_index(drop=True)
    return result


if __name__ == "__main__":
    dm = DataManager()
    print("Computing OPNI...")
    df = compute_opni(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
