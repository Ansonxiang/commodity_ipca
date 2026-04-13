"""Compute all 16 characteristics at daily frequency.

Each factor outputs [date, symbol, FACTOR_NAME] and is saved as a parquet
file in output/factors/daily/.

Daily equivalents of monthly factors (21 trading days ≈ 1 month):
  MOM3:     63-day cumulative return
  MOM12:    231-day cumulative return, skip most recent 22 days
  CTR18:    378-day cumulative return
  CTR36:    756-day cumulative return
  R52WH:    price / 252-day rolling high
  IVOL:     252-day rolling regression residual std
  SKEWNESS: 252-day rolling skewness
  MAX:      22-day rolling max return
  ES:       252-day rolling expected shortfall (worst 5%)
  BASIS:    daily near/far contract price ratio
  BASM3:    63-day change in daily BASIS
  BASM12:   252-day change in daily BASIS
  BETACMKT: 252-day rolling market beta
  VOLM:     log(22-day avg volume / 252-day avg volume)
  OPNI:     22-day aggregate OI change
  ALIQ:     252-day rolling Amihud illiquidity

Usage:
    python factor/compute_all_daily.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from data_utils import DataManager
import config

DAILY_FACTOR_DIR = config.DAILY_FACTOR_OUTPUT_DIR
os.makedirs(DAILY_FACTOR_DIR, exist_ok=True)

W_12M = 252  # ~12 months in trading days
W_1M = 22    # ~1 month
MIN_OBS = 120


def save(df, name):
    """Save daily factor to parquet and print summary."""
    path = os.path.join(DAILY_FACTOR_DIR, f"{name}.parquet")
    df.to_parquet(path, index=False)
    print(f"  {name}: {df.shape[0]:,} rows, "
          f"{df['date'].min().date()} to {df['date'].max().date()}")


def _rolling_es(ret_arr, window=252, min_obs=120, pct=0.05):
    """Rolling expected shortfall (mean of worst pct%) for a single symbol."""
    n = len(ret_arr)
    result = np.full(n, np.nan)
    for i in range(min_obs - 1, n):
        start = max(0, i - window + 1)
        w = ret_arr[start:i + 1]
        nw = len(w)
        if nw >= min_obs:
            n5 = max(1, int(nw * pct))
            part = np.partition(w, n5)
            result[i] = part[:n5].mean()
    return result


# ═══════════════════════════════════════════════════════════════
# Factor computation functions
# ═══════════════════════════════════════════════════════════════

def compute_momentum_factors(daily):
    """MOM3, MOM12, CTR18, CTR36 from daily returns."""
    df = daily[["date", "symbol", "ret"]].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["log1r"] = np.log1p(df["ret"])

    specs = [
        # (name, window, shift, min_periods)
        # MOM3: 3-month cumret (no skip)
        ("MOM3", 63, 0, 50),
        # MOM12: ~11-month cumret, skip most recent 1 month (economic choice)
        ("MOM12", 231, 22, 200),
        # CTR18: 18-month cumret
        ("CTR18", 378, 0, 300),
        # CTR36: 36-month cumret
        ("CTR36", 756, 0, 600),
    ]

    for name, window, shift, min_p in specs:
        t0 = time.time()
        cum = (df.groupby("symbol")["log1r"]
               .rolling(window, min_periods=min_p).sum()
               .reset_index(level=0, drop=True))
        factor_vals = np.expm1(cum)
        if shift > 0:
            factor_vals = (df.assign(tmp=factor_vals)
                           .groupby("symbol")["tmp"]
                           .shift(shift))
        fdf = df.assign(**{name: factor_vals}).dropna(subset=[name])
        save(fdf[["date", "symbol", name]], name)
        print(f"    ({time.time() - t0:.1f}s)")


def compute_r52wh(daily):
    """R52WH: price / 252-day high."""
    df = daily[["date", "symbol", "settle"]].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    max252 = (df.groupby("symbol")["settle"]
              .rolling(W_12M, min_periods=200).max()
              .reset_index(level=0, drop=True))
    df["R52WH"] = df["settle"] / max252
    fdf = df.dropna(subset=["R52WH"])
    save(fdf[["date", "symbol", "R52WH"]], "R52WH")


def compute_skewness(daily):
    """SKEWNESS: 252-day rolling skewness."""
    df = daily[["date", "symbol", "ret"]].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["SKEWNESS"] = (df.groupby("symbol")["ret"]
                       .rolling(W_12M, min_periods=MIN_OBS).skew()
                       .reset_index(level=0, drop=True))
    fdf = df.dropna(subset=["SKEWNESS"])
    save(fdf[["date", "symbol", "SKEWNESS"]], "SKEWNESS")


def compute_max(daily):
    """MAX: rolling 22-day max return."""
    df = daily[["date", "symbol", "ret"]].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["MAX"] = (df.groupby("symbol")["ret"]
                  .rolling(W_1M, min_periods=15).max()
                  .reset_index(level=0, drop=True))
    fdf = df.dropna(subset=["MAX"])
    save(fdf[["date", "symbol", "MAX"]], "MAX")


def compute_aliq(daily):
    """ALIQ: rolling 252-day mean of |ret|/volume."""
    df = daily[["date", "symbol", "ret", "volume"]].copy()
    df = df[df["volume"] > 0].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    df["illiq"] = df["ret"].abs() / df["volume"]
    df["ALIQ"] = (df.groupby("symbol")["illiq"]
                   .rolling(W_12M, min_periods=MIN_OBS).mean()
                   .reset_index(level=0, drop=True))
    fdf = df.dropna(subset=["ALIQ"])
    save(fdf[["date", "symbol", "ALIQ"]], "ALIQ")


def compute_ivol_betacmkt(daily):
    """IVOL and BETACMKT via vectorized rolling regression.

    Uses rolling sums to compute OLS statistics without explicit loops:
        beta = cov(y,x) / var(x)
        IVOL = sqrt(n/(n-2) * (var(y) - cov(x,y)^2/var(x)))
    """
    df = daily[["date", "symbol", "excess_ret"]].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Equal-weighted commodity market return
    mkt = df.groupby("date")["excess_ret"].mean().rename("mkt_ret")
    df = df.merge(mkt, on="date", how="left")

    # Intermediate products
    df["xy"] = df["excess_ret"] * df["mkt_ret"]
    df["xx"] = df["mkt_ret"] ** 2
    df["yy"] = df["excess_ret"] ** 2

    # Rolling sums per symbol
    for src, dst in [("excess_ret", "sy"), ("mkt_ret", "sx"),
                     ("xy", "sxy"), ("xx", "sxx"), ("yy", "syy")]:
        df[dst] = (df.groupby("symbol")[src]
                    .rolling(W_12M, min_periods=MIN_OBS).sum()
                    .reset_index(level=0, drop=True))

    n = (df.groupby("symbol")["excess_ret"]
          .rolling(W_12M, min_periods=MIN_OBS).count()
          .reset_index(level=0, drop=True))

    mean_x = df["sx"] / n
    mean_y = df["sy"] / n
    var_x = df["sxx"] / n - mean_x ** 2
    var_y = df["syy"] / n - mean_y ** 2
    cov_xy = df["sxy"] / n - mean_x * mean_y

    valid = (var_x > 1e-12) & (n >= MIN_OBS)

    df["BETACMKT"] = np.where(valid, cov_xy / var_x, np.nan)

    resid_var = np.where(valid, var_y - cov_xy ** 2 / var_x, np.nan)
    resid_var = np.maximum(resid_var, 0)  # numerical guard
    df["IVOL"] = np.where(valid & (n > 2),
                           np.sqrt(n / (n - 2) * resid_var), np.nan)

    for name in ["IVOL", "BETACMKT"]:
        fdf = df.dropna(subset=[name])
        save(fdf[["date", "symbol", name]], name)


def compute_es(daily):
    """ES: rolling 252-day expected shortfall (mean of worst 5%)."""
    results = []
    for symbol, sdf in daily.groupby("symbol"):
        sdf = sdf.sort_values("date").reset_index(drop=True)
        ret_arr = sdf["ret"].values
        dates = sdf["date"].values
        es_vals = _rolling_es(ret_arr, window=W_12M, min_obs=MIN_OBS)
        valid = ~np.isnan(es_vals)
        if valid.any():
            results.append(pd.DataFrame({
                "date": dates[valid],
                "symbol": symbol,
                "ES": es_vals[valid],
            }))
    if results:
        df = pd.concat(results, ignore_index=True)
        save(df, "ES")


def compute_basis_basm(dm):
    """BASIS, BASM3, BASM12 from continuous contract prices."""
    near0 = dm.get_continuous_quotes(nearby=0)[["date", "symbol", "settle"]].rename(
        columns={"settle": "s0"})
    near1 = dm.get_continuous_quotes(nearby=1)[["date", "symbol", "settle"]].rename(
        columns={"settle": "s1"})

    df = near0.merge(near1, on=["date", "symbol"], how="inner")
    df = df.dropna(subset=["s0", "s1"])
    df = df[df["s0"] > 0].copy()
    df["BASIS"] = (df["s1"] / df["s0"]) - 1
    df = df[df["BASIS"].abs() <= 0.5]
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    save(df[["date", "symbol", "BASIS"]], "BASIS")

    # BASM3: 63-day change in basis
    df["BASM3"] = df["BASIS"] - df.groupby("symbol")["BASIS"].shift(63)
    fdf = df.dropna(subset=["BASM3"])
    save(fdf[["date", "symbol", "BASM3"]], "BASM3")

    # BASM12: 252-day change in basis
    df["BASM12"] = df["BASIS"] - df.groupby("symbol")["BASIS"].shift(252)
    fdf = df.dropna(subset=["BASM12"])
    save(fdf[["date", "symbol", "BASM12"]], "BASM12")


def compute_volm(daily):
    """VOLM: log(22-day avg volume / 252-day avg volume)."""
    df = daily[["date", "symbol", "volume"]].copy()
    df = df[df["volume"] > 0].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    df["vol_22"] = (df.groupby("symbol")["volume"]
                     .rolling(W_1M, min_periods=15).mean()
                     .reset_index(level=0, drop=True))
    df["vol_252"] = (df.groupby("symbol")["volume"]
                      .rolling(W_12M, min_periods=200).mean()
                      .reset_index(level=0, drop=True))

    df = df.dropna(subset=["vol_22", "vol_252"])
    df = df[df["vol_252"] > 0].copy()
    df["VOLM"] = np.log(df["vol_22"] / df["vol_252"])

    save(df[["date", "symbol", "VOLM"]], "VOLM")


def compute_opni(dm):
    """OPNI: 22-day aggregate OI change (sum across all real contracts)."""
    raw = dm._load_daily_quotes()
    real = raw[raw["FSTYPE"] == config.FSTYPE_REAL][
        ["date", "SYMBOL", "OPEN_INTEREST"]].copy()
    real = real.rename(columns={"SYMBOL": "symbol", "OPEN_INTEREST": "open_interest"})
    real = real.dropna(subset=["open_interest"])

    agg_oi = real.groupby(["date", "symbol"])["open_interest"].sum().reset_index()
    agg_oi = agg_oi.sort_values(["symbol", "date"]).reset_index(drop=True)

    agg_oi["oi_lag22"] = agg_oi.groupby("symbol")["open_interest"].shift(W_1M)
    agg_oi = agg_oi.dropna(subset=["oi_lag22"])
    agg_oi = agg_oi[agg_oi["oi_lag22"] > 0].copy()
    agg_oi["OPNI"] = ((agg_oi["open_interest"] - agg_oi["oi_lag22"])
                       / agg_oi["oi_lag22"])
    agg_oi["OPNI"] = agg_oi["OPNI"].clip(-1, 5)

    save(agg_oi[["date", "symbol", "OPNI"]], "OPNI")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Computing all 16 daily characteristics")
    print("=" * 60)

    dm = DataManager()
    daily = dm.get_daily_returns()[
        ["date", "symbol", "ret", "excess_ret", "settle", "volume"]].copy()
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    print(f"Base panel: {daily.shape[0]:,} rows, "
          f"{daily['symbol'].nunique()} symbols, "
          f"{daily['date'].nunique()} trading days")
    print(f"Date range: {daily['date'].min().date()} to {daily['date'].max().date()}")

    total_t0 = time.time()

    steps = [
        ("[1/8] Momentum & cumulative return", lambda: compute_momentum_factors(daily)),
        ("[2/8] R52WH", lambda: compute_r52wh(daily)),
        ("[3/8] SKEWNESS, MAX, ALIQ", lambda: [compute_skewness(daily),
                                                 compute_max(daily),
                                                 compute_aliq(daily)]),
        ("[4/8] IVOL & BETACMKT", lambda: compute_ivol_betacmkt(daily)),
        ("[5/8] ES (expected shortfall)", lambda: compute_es(daily)),
        ("[6/8] BASIS, BASM3, BASM12", lambda: compute_basis_basm(dm)),
        ("[7/8] VOLM", lambda: compute_volm(daily)),
        ("[8/8] OPNI", lambda: compute_opni(dm)),
    ]

    for label, func in steps:
        print(f"\n{label}...")
        t0 = time.time()
        try:
            func()
            print(f"  Done ({time.time() - t0:.1f}s)")
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_t0
    print(f"\n{'=' * 60}")
    print(f"ALL 16 DAILY FACTORS COMPLETE — {total_elapsed:.1f}s")
    print(f"Output: {DAILY_FACTOR_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
