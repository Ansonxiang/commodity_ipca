"""IVOL: Idiosyncratic volatility — std of residuals from regressing daily excess returns
on the equal-weighted commodity market return over the past 12 months."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "IVOL"
MIN_OBS = 120


def compute_ivol(dm: DataManager) -> pd.DataFrame:
    daily = dm.get_daily_returns()[["date", "symbol", "excess_ret"]].copy()
    daily = daily.sort_values(["symbol", "date"])

    # Equal-weighted commodity market return
    mkt = daily.groupby("date")["excess_ret"].mean().rename("mkt_ret")
    daily = daily.merge(mkt, on="date", how="left")
    daily["year_month"] = daily["date"].dt.to_period("M")

    results = []
    for symbol, sdf in daily.groupby("symbol"):
        sdf = sdf.sort_values("date").reset_index(drop=True)
        y_arr = sdf["excess_ret"].values
        x_arr = sdf["mkt_ret"].values
        ym_arr = sdf["year_month"].values

        # Find the last index of each month
        month_end_idx = sdf.groupby("year_month").apply(
            lambda g: g.index[-1], include_groups=False)

        for ym, end_i in month_end_idx.items():
            start_i = max(0, end_i - 251)
            n = end_i - start_i + 1
            if n < MIN_OBS:
                continue
            y = y_arr[start_i:end_i + 1]
            x = x_arr[start_i:end_i + 1]
            X = np.column_stack([np.ones(n), x])
            try:
                beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                resid = y - X @ beta
                results.append({"year_month": ym, "symbol": symbol,
                                FACTOR_NAME: resid.std(ddof=1)})
            except Exception:
                continue

    return pd.DataFrame(results).reset_index(drop=True)


if __name__ == "__main__":
    dm = DataManager()
    print("Computing IVOL...")
    df = compute_ivol(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
