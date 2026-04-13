"""
Walk-forward validation for daily IPCA.

Expanding-window approach:
- Characteristics can be daily or monthly (forward-filled), lagged appropriately
- Gamma_beta re-estimated every `step_months` months on [start, t-1]
- Latent factor f_d re-estimated each trading day via cross-sectional OLS

Usage:
    python -m model.walkforward_daily
    python -m model.walkforward_daily --step 6 --min-train 60
    python -m model.walkforward_daily --char-freq monthly  # legacy
"""

import os
import sys
import pickle
import argparse
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import DataManager
from model.ipca import IPCA

warnings.filterwarnings("ignore", category=RuntimeWarning)


def run_walkforward_daily(dm, char_cols, K=3, step_months=12, min_train_months=60,
                          char_freq="daily"):
    """
    Walk-forward on daily data.

    Parameters
    ----------
    step_months : int
        Re-estimate Gamma_beta every N months.
    min_train_months : int
        Minimum training window in months before first prediction.
    char_freq : str
        'daily' or 'monthly' (forward-fill).
    """
    panel = dm.get_daily_panel(chars=char_cols, char_freq=char_freq)
    char_cols_avail = [c for c in char_cols if c in panel.columns]

    panel = panel.sort_values(["date"]).reset_index(drop=True)

    # Unique months present in the panel
    panel["ym"] = panel["date"].dt.to_period("M").astype(str)
    months = sorted(panel["ym"].unique())

    print(f"  Panel: {panel.shape[0]:,} obs, {panel['date'].nunique():,} days, "
          f"{len(months)} months")
    print(f"  Date range: {panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"  Params: K={K}, step={step_months}m, min_train={min_train_months}m")

    if len(months) < min_train_months + 1:
        raise ValueError("Not enough data for walk-forward validation")

    # Identify refit points and prediction windows
    # After min_train_months, refit Gamma_beta every step_months
    all_preds = []
    all_actuals = []
    gamma_history = []
    monthly_r2 = []
    current_gamma = None
    months_since_refit = step_months  # Force refit on first eligible month

    for m_idx in range(min_train_months, len(months)):
        pred_month = months[m_idx]
        months_since_refit += 1

        # Check if we need to refit Gamma_beta
        if months_since_refit >= step_months or current_gamma is None:
            # Train on all data before this month
            train_months_set = set(months[:m_idx])
            train_mask = panel["ym"].isin(train_months_set)
            train = panel[train_mask]

            ret_tr = train["excess_ret"].values
            chars_tr = train[char_cols_avail].values
            time_tr = train["date"].dt.strftime("%Y-%m-%d").values
            ent_tr = train["symbol"].values

            model = IPCA(n_factors=K, restricted=True, verbose=False)
            model.fit(ret_tr, chars_tr, time_tr, ent_tr)
            current_gamma = model.get_gamma_beta()
            is_r2 = model.r_squared(ret_tr, chars_tr, time_tr, ent_tr)

            gamma_history.append({
                "refit_before_month": pred_month,
                "train_months": m_idx,
                "train_days": train["date"].nunique(),
                "train_obs": len(ret_tr),
                "is_total_r2": is_r2["total_r2"],
            })
            months_since_refit = 0

            print(f"  Refit at {pred_month}: train {m_idx} months, "
                  f"{train['date'].nunique()} days, "
                  f"IS R²={is_r2['total_r2']:.4f}")

        # Predict all days in pred_month
        pred_mask = panel["ym"] == pred_month
        pred_data = panel[pred_mask]
        pred_dates = sorted(pred_data["date"].unique())

        month_preds = []
        month_actuals = []
        for d in pred_dates:
            sub = pred_data[pred_data["date"] == d]
            Z = sub[char_cols_avail].values
            r = sub["excess_ret"].values
            if len(r) < K:
                continue
            B = Z @ current_gamma
            A = B.T @ B + 1e-8 * np.eye(K)
            f_d = np.linalg.solve(A, B.T @ r)
            month_preds.extend((B @ f_d).tolist())
            month_actuals.extend(r.tolist())

        all_preds.extend(month_preds)
        all_actuals.extend(month_actuals)

        # Monthly R² (predictive)
        if len(month_actuals) > 0:
            ma = np.array(month_actuals)
            mp = np.array(month_preds)
            ss_res = np.sum((ma - mp) ** 2)
            ss_tot = np.sum(ma ** 2)
            mr2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            monthly_r2.append({
                "year_month": pred_month,
                "n_obs": len(ma),
                "n_days": len(pred_dates),
                "pred_r2": mr2,
            })

    # Aggregate
    preds = np.array(all_preds)
    actuals = np.array(all_actuals)
    ss_res = np.sum((actuals - preds) ** 2)
    ss_tot_total = np.sum((actuals - actuals.mean()) ** 2)
    ss_tot_pred = np.sum(actuals ** 2)

    return {
        "wf_total_r2": 1 - ss_res / ss_tot_total,
        "wf_pred_r2": 1 - ss_res / ss_tot_pred,
        "n_pred_months": len(monthly_r2),
        "n_pred_obs": len(actuals),
        "n_pred_days": sum(m["n_days"] for m in monthly_r2),
        "gamma_history": pd.DataFrame(gamma_history),
        "monthly_r2": pd.DataFrame(monthly_r2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=12,
                        help="Gamma_beta refit frequency in months (default: 12)")
    parser.add_argument("--min-train", type=int, default=60,
                        help="Minimum training months (default: 60)")
    parser.add_argument("--k", type=int, default=3,
                        help="Number of latent factors (default: 3)")
    parser.add_argument("--chars", default="baseline",
                        choices=["baseline", "extended", "all"])
    parser.add_argument("--char-freq", default="daily",
                        choices=["daily", "monthly"],
                        help="Characteristic frequency (default: daily)")
    args = parser.parse_args()

    char_map = {
        "baseline": config.BASELINE_CHARS,
        "extended": config.EXTENDED_CHARS,
        "all": config.ALL_CHARS,
    }
    char_cols = char_map[args.chars]

    print("=" * 65)
    print("Daily Walk-Forward IPCA Validation")
    print(f"  K={args.k}, step={args.step}m, min_train={args.min_train}m")
    print(f"  Characteristics: {args.chars}, freq: {args.char_freq}")
    print("=" * 65)

    dm = DataManager()
    results = run_walkforward_daily(
        dm, char_cols, K=args.k,
        step_months=args.step,
        min_train_months=args.min_train,
        char_freq=args.char_freq,
    )

    # Save
    out_dir = os.path.join(config.MODEL_OUTPUT_DIR, "daily")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "walkforward_results.pkl"), "wb") as f:
        pickle.dump(results, f)
    results["monthly_r2"].to_csv(
        os.path.join(out_dir, "walkforward_monthly_r2.csv"), index=False)
    results["gamma_history"].to_csv(
        os.path.join(out_dir, "walkforward_gamma_history.csv"), index=False)

    print(f"\n{'='*65}")
    print(f"  Prediction months : {results['n_pred_months']}")
    print(f"  Prediction days   : {results['n_pred_days']}")
    print(f"  Total observations: {results['n_pred_obs']:,}")
    print(f"  WF Total R²       : {results['wf_total_r2']:.6f}")
    print(f"  WF Predictive R²  : {results['wf_pred_r2']:.6f}")
    print(f"\n  Gamma_beta refit points: {len(results['gamma_history'])}")
    is_r2_vals = results["gamma_history"]["is_total_r2"]
    print(f"  In-sample R² range: {is_r2_vals.min():.4f} – {is_r2_vals.max():.4f}")
    print(f"\n  Results saved to: {out_dir}")
    print("=" * 65)


if __name__ == "__main__":
    main()
