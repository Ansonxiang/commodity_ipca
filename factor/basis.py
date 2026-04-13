"""BASIS: Term structure slope — (second nearby / first nearby) - 1."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config

FACTOR_NAME = "BASIS"


def compute_basis(dm: DataManager) -> pd.DataFrame:
    near0 = dm.get_continuous_quotes(nearby=0)[["date", "symbol", "settle"]].rename(
        columns={"settle": "settle0"}
    )
    near1 = dm.get_continuous_quotes(nearby=1)[["date", "symbol", "settle"]].rename(
        columns={"settle": "settle1"}
    )

    merged = near0.merge(near1, on=["date", "symbol"], how="inner")
    merged = merged.dropna(subset=["settle0", "settle1"])
    merged = merged[merged["settle0"] > 0]

    merged[FACTOR_NAME] = (merged["settle1"] / merged["settle0"]) - 1

    # Filter extreme outliers caused by data errors (e.g., FB second nearby spike)
    merged = merged[merged[FACTOR_NAME].abs() <= 0.5]

    # Take end-of-month value
    merged["year_month"] = merged["date"].dt.to_period("M")
    eom = merged.sort_values(["symbol", "date"]).groupby(["year_month", "symbol"]).last().reset_index()

    result = eom[["year_month", "symbol", FACTOR_NAME]].reset_index(drop=True)
    return result


if __name__ == "__main__":
    dm = DataManager()
    print("Computing BASIS...")
    df = compute_basis(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
