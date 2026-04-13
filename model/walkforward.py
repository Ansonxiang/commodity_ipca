"""
Walk-forward (expanding window) validation for IPCA.

For each month t starting after a minimum training window:
  1. Train IPCA on all data from [start, t-1]  (expanding window)
  2. Fix Gamma_beta; estimate f_t via cross-sectional OLS on month t
  3. Predict r_t; record residual

Aggregate all out-of-sample residuals to compute walk-forward R².
This avoids any information leakage from future data into Gamma_beta.

Usage:
    python -m model.walkforward
    python -m model.walkforward --step 1      # retrain every month (slow)
    python -m model.walkforward --step 12     # retrain every year (fast, default)
    python -m model.walkforward --min-train 60
"""

import os
import sys
import argparse
import pickle
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import DataManager
from model.ipca import IPCA


# ──────────────────────────────────────────────────────────────
# Core walk-forward loop
# ──────────────────────────────────────────────────────────────

def run_walkforward(
    panel: pd.DataFrame,
    char_cols: list,
    n_factors: int = 3,
    min_train_months: int = 60,
    step: int = 12,
    ridge: float = 1e-8,
    verbose: bool = True,
):
    """
    Expanding-window walk-forward IPCA estimation.

    Parameters
    ----------
    panel : DataFrame
        Preprocessed monthly panel with [year_month, symbol, excess_ret, *chars].
    char_cols : list[str]
        Characteristic columns to use.
    n_factors : int
        Number of latent factors K.
    min_train_months : int
        Minimum months of training data before first prediction.
    step : int
        How often to re-estimate Gamma_beta (months). Between refit dates,
        the same Gamma_beta is used (only f_t is re-estimated each month).
        step=1 → retrain every month (most rigorous, slowest).
        step=12 → retrain once per year (practical default).
    ridge : float
        Ridge regularization for all OLS solves.
    verbose : bool
        Print progress.

    Returns
    -------
    results : DataFrame
        [year_month, n_obs, actual_mean, pred_mean, ss_res, ss_tot_total,
         ss_tot_pred] per month.
    gamma_history : list of dict
        Each entry: {'year_month': t, 'gamma_beta': array}.
    """
    # Sort unique months
    all_months = np.sort(panel["year_month"].unique())
    T = len(all_months)

    if T <= min_train_months:
        raise ValueError(
            f"Not enough months ({T}) for min_train_months={min_train_months}."
        )

    records = []
    gamma_history = []
    current_gamma_beta = None
    last_refit_idx = -1

    for t_idx in range(min_train_months, T):
        t = all_months[t_idx]

        # ── Decide whether to refit Gamma_beta ──
        should_refit = (
            current_gamma_beta is None
            or (t_idx - last_refit_idx) >= step
        )

        if should_refit:
            train_months = all_months[:t_idx]  # [0, t_idx-1] inclusive
            train_df = panel[panel["year_month"].isin(train_months)]
            train_df = train_df.dropna(
                subset=["excess_ret"] + char_cols
            ).reset_index(drop=True)

            if len(train_df) == 0 or train_df["year_month"].nunique() < n_factors:
                if verbose:
                    print(f"  {t}: skipping refit (insufficient training data)")
            else:
                t0 = time.time()
                model = IPCA(
                    n_factors=n_factors,
                    restricted=True,
                    max_iter=1000,
                    tol=1e-6,
                    ridge=ridge,
                    verbose=False,
                )
                r_train = train_df["excess_ret"].values
                z_train = train_df[char_cols].values
                time_train = train_df["year_month"].values
                entity_train = train_df["symbol"].values

                model.fit(r_train, z_train, time_train, entity_train)
                current_gamma_beta = model.get_gamma_beta()
                last_refit_idx = t_idx

                elapsed = time.time() - t0
                train_r2 = model.r_squared(r_train, z_train, time_train, entity_train)
                gamma_history.append({
                    "year_month": str(t),
                    "train_end": str(all_months[t_idx - 1]),
                    "n_train_months": t_idx,
                    "gamma_beta": current_gamma_beta.copy(),
                    "train_r2": train_r2["total_r2"],
                    "elapsed_s": elapsed,
                })

                if verbose:
                    pct = (t_idx / T) * 100
                    print(
                        f"  [{pct:5.1f}%] Refit at {t} | "
                        f"train window={t_idx}mo | "
                        f"train R²={train_r2['total_r2']:.4f} | "
                        f"{elapsed:.1f}s"
                    )

        if current_gamma_beta is None:
            continue

        # ── Predict month t ──
        test_month = panel[panel["year_month"] == t].copy()
        test_month = test_month.dropna(
            subset=["excess_ret"] + char_cols
        ).reset_index(drop=True)

        N_t = len(test_month)
        if N_t < n_factors:
            continue

        Z_t = test_month[char_cols].values
        r_t = test_month["excess_ret"].values
        G = current_gamma_beta  # (L, K)
        K = G.shape[1]

        # Cross-sectional OLS to estimate f_t
        managed_Z = Z_t @ G  # (N_t, K)
        A = managed_Z.T @ managed_Z + ridge * np.eye(K)
        b = managed_Z.T @ r_t
        f_t = np.linalg.solve(A, b)

        # Predict
        r_hat_t = managed_Z @ f_t  # (N_t,)

        ss_res_t = np.sum((r_t - r_hat_t) ** 2)
        ss_tot_total_t = np.sum((r_t - np.mean(r_t)) ** 2)  # predictive denom
        grand_mean_contrib = r_t  # kept for pooled total R²

        records.append({
            "year_month": str(t),
            "n_obs": N_t,
            "r_actual": r_t,
            "r_pred": r_hat_t,
            "ss_res": ss_res_t,
            "ss_tot_pred": ss_tot_total_t,
        })

    return records, gamma_history


def aggregate_results(records):
    """
    Compute walk-forward R² metrics from per-month records.

    Total R²:      pool all obs, single global mean
    Predictive R²: pool all obs, per-period mean removed
    """
    all_actual = np.concatenate([r["r_actual"] for r in records])
    all_pred = np.concatenate([r["r_pred"] for r in records])

    # Total R² (global mean)
    ss_res = np.sum((all_actual - all_pred) ** 2)
    ss_tot = np.sum((all_actual - np.mean(all_actual)) ** 2)
    total_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Predictive R² (per-period mean)
    ss_res_p = sum(r["ss_res"] for r in records)
    ss_tot_p = sum(r["ss_tot_pred"] for r in records)
    pred_r2 = 1 - ss_res_p / ss_tot_p if ss_tot_p > 0 else np.nan

    return {
        "total_r2": total_r2,
        "predictive_r2": pred_r2,
        "n_months": len(records),
        "n_obs": len(all_actual),
    }


def monthly_r2_series(records):
    """Per-month predictive R² time series."""
    rows = []
    for r in records:
        ra = r["r_actual"]
        rp = r["r_pred"]
        ss_res = np.sum((ra - rp) ** 2)
        ss_tot = np.sum((ra - np.mean(ra)) ** 2)
        rows.append({
            "year_month": r["year_month"],
            "n_obs": r["n_obs"],
            "predictive_r2": (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
            "ss_res": ss_res,
            "ss_tot": ss_tot,
        })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Walk-forward IPCA validation")
    parser.add_argument("--step", type=int, default=12,
                        help="Refit Gamma_beta every N months (default=12)")
    parser.add_argument("--min-train", type=int, default=60,
                        help="Minimum training months before first prediction (default=60)")
    parser.add_argument("--k", type=int, default=3,
                        help="Number of latent factors (default=3)")
    parser.add_argument("--chars", nargs="+", default=None,
                        help="Characteristic names (default: BASELINE_CHARS)")
    args = parser.parse_args()

    char_cols = args.chars or config.BASELINE_CHARS
    n_factors = args.k
    min_train = args.min_train
    step = args.step

    print("=" * 65)
    print("IPCA Walk-Forward Validation")
    print("=" * 65)
    print(f"  Characteristics : {char_cols}")
    print(f"  K               : {n_factors}")
    print(f"  Min train months: {min_train}")
    print(f"  Refit every     : {step} month(s)")
    print()

    dm = DataManager()

    # Load and preprocess full panel
    print("[1/3] Loading panel...")
    panel = dm.get_monthly_panel(chars=char_cols)
    char_cols_avail = [c for c in char_cols if c in panel.columns]
    panel = dm.preprocess_characteristics(panel, char_cols_avail)
    panel = panel.dropna(
        subset=["excess_ret"] + char_cols_avail
    ).reset_index(drop=True)
    panel["year_month"] = panel["year_month"].astype(str)

    print(f"  Panel: {panel.shape[0]} obs, "
          f"{panel['symbol'].nunique()} symbols, "
          f"{panel['year_month'].nunique()} months")
    print(f"  Date range: {panel['year_month'].min()} – {panel['year_month'].max()}")

    # Run walk-forward
    print(f"\n[2/3] Running walk-forward (step={step}, min_train={min_train})...")
    t_start = time.time()
    records, gamma_history = run_walkforward(
        panel,
        char_cols_avail,
        n_factors=n_factors,
        min_train_months=min_train,
        step=step,
        verbose=True,
    )
    elapsed_total = time.time() - t_start
    print(f"\n  Walk-forward complete in {elapsed_total:.1f}s")

    # Aggregate
    print("\n[3/3] Computing R² metrics...")
    agg = aggregate_results(records)
    monthly_df = monthly_r2_series(records)

    print()
    print("=" * 65)
    print("WALK-FORWARD RESULTS")
    print("=" * 65)
    print(f"  Prediction months : {agg['n_months']}")
    print(f"  Total observations: {agg['n_obs']}")
    print(f"  WF Total R²       : {agg['total_r2']:.6f}")
    print(f"  WF Predictive R²  : {agg['predictive_r2']:.6f}")

    # Compare with single-split OOS (if saved)
    single_split_path = os.path.join(config.MODEL_OUTPUT_DIR, "validation_results.pkl")
    if os.path.exists(single_split_path):
        with open(single_split_path, "rb") as f:
            prev = pickle.load(f)
        print()
        print("  Comparison with single train<2020 / test≥2020 split:")
        oos = prev.get("oos_r2", {})
        print(f"    Single-split Total R²     : {oos.get('total_r2', 'N/A'):.6f}")
        print(f"    Single-split Predictive R²: {oos.get('predictive_r2', 'N/A'):.6f}")
        print(f"    Walk-forward Total R²     : {agg['total_r2']:.6f}")
        print(f"    Walk-forward Predictive R²: {agg['predictive_r2']:.6f}")

    # Gamma_beta stability over time
    if gamma_history:
        print(f"\n  Gamma_beta refit points: {len(gamma_history)}")
        train_r2_series = [g["train_r2"] for g in gamma_history]
        print(f"  In-sample R² range across windows: "
              f"{min(train_r2_series):.4f} – {max(train_r2_series):.4f}")

    # Save
    os.makedirs(config.MODEL_OUTPUT_DIR, exist_ok=True)
    out = {
        "char_cols": char_cols_avail,
        "n_factors": n_factors,
        "min_train_months": min_train,
        "step": step,
        "aggregate": agg,
        "monthly_r2": monthly_df,
        "gamma_history": [
            {k: v for k, v in g.items() if k != "gamma_beta"}
            for g in gamma_history
        ],
    }
    out_path = os.path.join(config.MODEL_OUTPUT_DIR, "walkforward_results.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(out, f)

    monthly_df.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "walkforward_monthly_r2.csv"),
        index=False,
    )

    gamma_df = pd.DataFrame([
        {k: v for k, v in g.items() if k != "gamma_beta"}
        for g in gamma_history
    ])
    gamma_df.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "walkforward_gamma_history.csv"),
        index=False,
    )

    print(f"\n  Results saved to: {config.MODEL_OUTPUT_DIR}")
    print(f"    walkforward_results.pkl")
    print(f"    walkforward_monthly_r2.csv")
    print(f"    walkforward_gamma_history.csv")
    print("=" * 65)


if __name__ == "__main__":
    main()
