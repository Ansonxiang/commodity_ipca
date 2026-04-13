"""
Daily IPCA training with daily or monthly characteristics + daily returns.

Supports two characteristic frequencies:
  --char-freq daily    (default) True daily characteristics from output/factors/daily/
  --char-freq monthly  Forward-filled monthly characteristics (legacy)

Usage:
    python -m model.train_daily
    python -m model.train_daily --chars extended
    python -m model.train_daily --char-freq monthly  # legacy forward-fill
"""

import os
import sys
import pickle
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import DataManager
from model.ipca import IPCA


def prepare_daily_panel(dm, char_cols, char_freq="daily"):
    """Load and prepare the daily panel."""
    freq_label = "daily" if char_freq == "daily" else "monthly (forward-filled)"
    print(f"  Loading daily panel ({freq_label} chars + daily returns)...")
    panel = dm.get_daily_panel(chars=char_cols, char_freq=char_freq)
    char_cols_available = [c for c in char_cols if c in panel.columns]

    print(f"  Panel shape: {panel.shape}")
    print(f"  Trading days: {panel['date'].nunique()}, "
          f"Symbols: {panel['symbol'].nunique()}")
    print(f"  Date range: {panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"  Characteristics: {char_cols_available}")
    return panel, char_cols_available


def panel_to_arrays(panel, char_cols):
    """Convert daily panel to numpy arrays for IPCA."""
    returns = panel["excess_ret"].values
    characteristics = panel[char_cols].values
    # Use date strings as time_ids for daily frequency
    time_ids = panel["date"].dt.strftime("%Y-%m-%d").values
    entity_ids = panel["symbol"].values
    return returns, characteristics, time_ids, entity_ids


def train_daily(returns, characteristics, time_ids, entity_ids,
                n_factors=3, restricted=True, label=""):
    """Train a single daily IPCA model."""
    print(f"\n{'='*60}")
    print(f"Training Daily IPCA: K={n_factors}, "
          f"{'restricted' if restricted else 'unrestricted'} {label}")
    print(f"  Observations: {len(returns):,}, "
          f"Days: {len(np.unique(time_ids)):,}")
    print(f"{'='*60}")

    model = IPCA(
        n_factors=n_factors,
        max_iter=1000,
        tol=1e-6,
        restricted=restricted,
        verbose=True,
    )
    model.fit(returns, characteristics, time_ids, entity_ids)

    r2 = model.r_squared(returns, characteristics, time_ids, entity_ids)
    print(f"  Total R²:      {r2['total_r2']:.6f}")
    print(f"  Predictive R²: {r2['predictive_r2']:.6f}")

    return {
        "model": model,
        "n_factors": n_factors,
        "restricted": restricted,
        "total_r2": r2["total_r2"],
        "predictive_r2": r2["predictive_r2"],
        "gamma_beta": model.get_gamma_beta(),
        "gamma_alpha": model.get_gamma_alpha(),
        "factors": model.get_factors(),
        "factor_dates": model.get_factor_dates(),
        "converged": model._converged,
        "n_iter": model._n_iter,
    }


def oos_daily(panel, char_cols, train_cutoff="2020-01-01", K=3):
    """
    Out-of-sample evaluation on daily data with a single split.

    Train on dates < train_cutoff, test on dates >= train_cutoff.
    Gamma_beta fixed from training set; f_d re-estimated each day via OLS.
    """
    print(f"\n{'='*60}")
    print(f"Daily OOS Evaluation (train < {train_cutoff})")
    print(f"{'='*60}")

    panel = panel.copy()
    date_str = panel["date"].dt.strftime("%Y-%m-%d")
    train_mask = date_str < train_cutoff
    test_mask = ~train_mask

    train = panel[train_mask]
    test = panel[test_mask]
    print(f"  Train: {train.shape[0]:,} obs, "
          f"{train['date'].nunique():,} days")
    print(f"  Test:  {test.shape[0]:,} obs, "
          f"{test['date'].nunique():,} days")

    # Train IPCA on train set
    ret_tr = train["excess_ret"].values
    chars_tr = train[char_cols].values
    time_tr = train["date"].dt.strftime("%Y-%m-%d").values
    ent_tr = train["symbol"].values

    model = IPCA(n_factors=K, restricted=True, verbose=False)
    model.fit(ret_tr, chars_tr, time_tr, ent_tr)

    is_r2 = model.r_squared(ret_tr, chars_tr, time_tr, ent_tr)
    print(f"  In-sample R²: {is_r2['total_r2']:.6f}")

    gamma_beta = model.get_gamma_beta()

    # OOS: re-estimate f_d each day
    test_dates = sorted(test["date"].unique())
    preds, actuals = [], []
    for d in test_dates:
        sub = test[test["date"] == d]
        Z = sub[char_cols].values
        r = sub["excess_ret"].values
        if len(r) < K:
            continue
        B = Z @ gamma_beta
        A = B.T @ B + 1e-8 * np.eye(K)
        f_d = np.linalg.solve(A, B.T @ r)
        preds.extend((B @ f_d).tolist())
        actuals.extend(r.tolist())

    preds = np.array(preds)
    actuals = np.array(actuals)

    ss_res = np.sum((actuals - preds) ** 2)
    ss_tot_total = np.sum((actuals - actuals.mean()) ** 2)
    ss_tot_pred = np.sum(actuals ** 2)

    oos_total_r2 = 1 - ss_res / ss_tot_total
    oos_pred_r2 = 1 - ss_res / ss_tot_pred

    print(f"  OOS Total R²:      {oos_total_r2:.6f}")
    print(f"  OOS Predictive R²: {oos_pred_r2:.6f}")

    return {
        "is_total_r2": is_r2["total_r2"],
        "oos_total_r2": oos_total_r2,
        "oos_pred_r2": oos_pred_r2,
        "n_test_days": len(test_dates),
        "n_test_obs": len(actuals),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chars", default="baseline",
                        choices=["baseline", "extended", "all"])
    parser.add_argument("--char-freq", default="daily",
                        choices=["daily", "monthly"],
                        help="Characteristic frequency (default: daily)")
    parser.add_argument("--k", type=int, default=None,
                        help="Train a single K (default: train K=1,2,3)")
    args = parser.parse_args()

    char_map = {
        "baseline": config.BASELINE_CHARS,
        "extended": config.EXTENDED_CHARS,
        "all": config.ALL_CHARS,
    }
    char_cols = char_map[args.chars]

    print("=" * 60)
    print("Daily IPCA Training — Commodity Futures")
    print(f"  Characteristic set: {args.chars} ({len(char_cols)} chars)")
    print(f"  Characteristic freq: {args.char_freq}")
    print("=" * 60)

    dm = DataManager()

    # ── Step 1: Prepare daily panel ──
    print("\n[Step 1] Loading daily panel...")
    panel, char_cols_available = prepare_daily_panel(dm, char_cols,
                                                      char_freq=args.char_freq)

    returns, characteristics, time_ids, entity_ids = panel_to_arrays(
        panel, char_cols_available
    )

    # ── Step 2: Train models ──
    print("\n[Step 2] Training daily IPCA models...")
    k_values = [args.k] if args.k else config.LATENT_FACTORS_K
    results_by_config = {}
    for K in k_values:
        for restricted in [True, False]:
            res = train_daily(
                returns, characteristics, time_ids, entity_ids,
                n_factors=K, restricted=restricted,
            )
            results_by_config[(K, restricted)] = res

    # ── Step 3: OOS evaluation (K=3, restricted) ──
    print("\n[Step 3] Out-of-sample evaluation...")
    oos_results = oos_daily(panel, char_cols_available, K=config.DEFAULT_K)

    # ── Step 4: Save results ──
    print("\n[Step 4] Saving results...")
    out_dir = os.path.join(config.MODEL_OUTPUT_DIR, "daily")
    os.makedirs(out_dir, exist_ok=True)

    # Summary table
    summary_rows = []
    for (K, restricted), res in results_by_config.items():
        summary_rows.append({
            "K": K,
            "restricted": restricted,
            "total_r2": res["total_r2"],
            "predictive_r2": res["predictive_r2"],
            "converged": res["converged"],
            "n_iter": res["n_iter"],
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "training_summary.csv"), index=False)

    # Selected model
    sel_key = (config.DEFAULT_K, True)
    if sel_key in results_by_config:
        sel = results_by_config[sel_key]
        selected = {
            "gamma_beta": sel["gamma_beta"],
            "gamma_alpha": sel["gamma_alpha"],
            "factors": sel["factors"],
            "factor_dates": sel["factor_dates"],
            "total_r2": sel["total_r2"],
            "predictive_r2": sel["predictive_r2"],
            "char_cols": char_cols_available,
            "n_factors": config.DEFAULT_K,
            "restricted": True,
            "frequency": "daily",
        }
        with open(os.path.join(out_dir, "ipca_daily_selected.pkl"), "wb") as f:
            pickle.dump(selected, f)

    # OOS results
    with open(os.path.join(out_dir, "oos_results.pkl"), "wb") as f:
        pickle.dump(oos_results, f)

    # Full results
    serializable = {}
    for (K, restricted), res in results_by_config.items():
        key_str = f"K{K}_{'r' if restricted else 'u'}"
        serializable[key_str] = {k: v for k, v in res.items() if k != "model"}
    serializable["oos"] = oos_results
    with open(os.path.join(out_dir, "all_results.pkl"), "wb") as f:
        pickle.dump(serializable, f)

    print(f"\n{'='*60}")
    print(f"Daily training complete. Results → {out_dir}")
    print(f"{'='*60}")

    print("\n--- Training Summary (Daily) ---")
    print(summary_df.to_string(index=False))

    print(f"\n--- OOS Results (Daily, K={config.DEFAULT_K}) ---")
    for k, v in oos_results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
