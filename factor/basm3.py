"""BASM3: Basis momentum 3-month — change in basis over the past 3 months."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from data_utils import DataManager
import config
from factor.basis import compute_basis

FACTOR_NAME = "BASM3"


def compute_basm3(dm: DataManager) -> pd.DataFrame:
    basis_df = compute_basis(dm)
    basis_df = basis_df.sort_values(["symbol", "year_month"]).reset_index(drop=True)

    basis_df["basis_lag3"] = basis_df.groupby("symbol")["BASIS"].shift(3)
    basis_df[FACTOR_NAME] = basis_df["BASIS"] - basis_df["basis_lag3"]

    result = basis_df[["year_month", "symbol", FACTOR_NAME]].dropna(subset=[FACTOR_NAME])
    return result.reset_index(drop=True)


if __name__ == "__main__":
    dm = DataManager()
    print("Computing BASM3...")
    df = compute_basm3(dm)
    out = os.path.join(config.FACTOR_OUTPUT_DIR, f"{FACTOR_NAME}.parquet")
    df.to_parquet(out, index=False)
    print(f"Saved to {out}")
    print(f"Shape: {df.shape}, Date range: {df['year_month'].min()} to {df['year_month'].max()}")
    print(df.describe())
