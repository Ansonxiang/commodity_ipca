"""ES: Expected Shortfall — mean of the worst 5% of daily returns over the past 12 months."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "ES"
MIN_OBS = 120


def compute_es(dm: DataManager) -> pd.DataFrame:
    daily = dm.get_daily_returns()[["date", "symbol", "ret"]].copy()
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
    daily["year_month"] = daily["date"].dt.to_period("M")

    results = []
    for symbol, sdf in daily.groupby("symbol"):
        sdf = sdf.sort_values("date").reset_index(drop=True)
        ret_arr = sdf["ret"].values
        month_end_idx = sdf.groupby("year_month").apply(
            lambda g: g.index[-1], include_groups=False)

        for ym, end_i in month_end_idx.items():
            start_i = max(0, end_i - 251)
            n = end_i - start_i + 1
            if n < MIN_OBS:
                continue
            rets = np.sort(ret_arr[start_i:end_i + 1])
            n5 = max(1, int(n * 0.05))
            results.append({"year_month": ym, "symbol": symbol,
                            FACTOR_NAME: rets[:n5].mean()})

    return pd.DataFrame(results).reset_index(drop=True)


if __name__ == "__main__":
    dm = DataManager()
    print("Computing ES...")
    df = compute_es(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
