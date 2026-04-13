"""
IPCA training script for commodity futures.

Steps:
1. Load monthly panel via DataManager
2. Preprocess characteristics (winsorize + cross-sectional rank)
3. Train IPCA with K=1,2,3 (restricted and unrestricted)
4. Compute in-sample R² for each configuration
5. Test Gamma_alpha = 0 (compare restricted vs unrestricted R²)
6. Test individual characteristic significance (leave-one-out R² drop)
7. Save results to config.MODEL_OUTPUT_DIR

Usage:
    python -m model.train
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import DataManager
from model.ipca import IPCA


def prepare_panel(dm, char_cols):
    """
    Load and preprocess the monthly panel.

    Returns
    -------
    panel : DataFrame
        Clean panel with [year_month, symbol, excess_ret, <chars>...]
    char_cols_available : list[str]
        Subset of char_cols that are actually present in the data.
    """
    panel = dm.get_monthly_panel(chars=char_cols)
    char_cols_available = [c for c in char_cols if c in panel.columns]

    if not char_cols_available:
        raise ValueError("No characteristics found in the panel. "
                         "Run factor computation first (factor/compute_all.py).")

    # Preprocess: winsorize + cross-sectional rank
    panel = dm.preprocess_characteristics(panel, char_cols_available)

    # Drop rows with any NaN in returns or characteristics
    required_cols = ["excess_ret"] + char_cols_available
    panel = panel.dropna(subset=required_cols).reset_index(drop=True)

    print(f"  Panel shape after cleaning: {panel.shape}")
    print(f"  Months: {panel['year_month'].nunique()}, "
          f"Symbols: {panel['symbol'].nunique()}")
    print(f"  Characteristics: {char_cols_available}")
    return panel, char_cols_available


def panel_to_arrays(panel, char_cols):
    """Convert panel DataFrame to numpy arrays for IPCA."""
    returns = panel["excess_ret"].values
    characteristics = panel[char_cols].values
    time_ids = panel["year_month"].values
    entity_ids = panel["symbol"].values
    return returns, characteristics, time_ids, entity_ids


def train_single(returns, characteristics, time_ids, entity_ids,
                 n_factors, restricted, label=""):
    """
    Train a single IPCA model and return results dict.
    """
    print(f"\n{'='*60}")
    print(f"Training: K={n_factors}, "
          f"{'restricted' if restricted else 'unrestricted'} {label}")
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


def test_gamma_alpha(results_by_config):
    """
    Test H0: Gamma_alpha = 0.

    Compare restricted vs unrestricted R² for each K.
    A large R² gap suggests alpha channel exists (reject H0).
    """
    print(f"\n{'='*60}")
    print("Gamma_alpha = 0 Test (R² comparison)")
    print(f"{'='*60}")

    report = []
    for K in config.LATENT_FACTORS_K:
        key_r = (K, True)
        key_u = (K, False)
        if key_r not in results_by_config or key_u not in results_by_config:
            continue
        r2_restricted = results_by_config[key_r]["total_r2"]
        r2_unrestricted = results_by_config[key_u]["total_r2"]
        delta = r2_unrestricted - r2_restricted

        # Heuristic: if delta < 0.01, we fail to reject H0
        reject = delta > 0.01
        status = "REJECT H0" if reject else "FAIL TO REJECT H0"

        print(f"  K={K}: R²(restricted)={r2_restricted:.6f}, "
              f"R²(unrestricted)={r2_unrestricted:.6f}, "
              f"ΔR²={delta:.6f} → {status}")

        report.append({
            "K": K,
            "r2_restricted": r2_restricted,
            "r2_unrestricted": r2_unrestricted,
            "delta_r2": delta,
            "reject_h0": reject,
        })

    return pd.DataFrame(report)


def test_characteristic_significance(returns, characteristics, time_ids,
                                     entity_ids, char_cols, n_factors=3):
    """
    Test individual characteristic significance via leave-one-out R² drop.

    For each characteristic, train IPCA without it and compare R² to full model.
    """
    print(f"\n{'='*60}")
    print(f"Characteristic Significance Test (K={n_factors}, restricted)")
    print(f"{'='*60}")

    # Full model
    full_model = IPCA(n_factors=n_factors, restricted=True, verbose=False)
    full_model.fit(returns, characteristics, time_ids, entity_ids)
    full_r2 = full_model.r_squared(
        returns, characteristics, time_ids, entity_ids
    )["total_r2"]
    print(f"  Full model R²: {full_r2:.6f}")

    results = []
    L = characteristics.shape[1]
    for j, char_name in enumerate(char_cols):
        # Exclude characteristic j
        mask = np.ones(L, dtype=bool)
        mask[j] = False
        chars_reduced = characteristics[:, mask]

        # Need at least n_factors characteristics
        if chars_reduced.shape[1] < n_factors:
            print(f"  {char_name}: SKIPPED (too few remaining chars)")
            continue

        model_reduced = IPCA(
            n_factors=n_factors, restricted=True, verbose=False,
        )
        model_reduced.fit(returns, chars_reduced, time_ids, entity_ids)
        r2_reduced = model_reduced.r_squared(
            returns, chars_reduced, time_ids, entity_ids
        )["total_r2"]

        drop = full_r2 - r2_reduced
        significant = drop > 0.005  # heuristic threshold

        print(f"  {char_name:12s}: R²={r2_reduced:.6f}, "
              f"ΔR²={drop:+.6f} {'***' if significant else ''}")

        results.append({
            "characteristic": char_name,
            "r2_without": r2_reduced,
            "r2_drop": drop,
            "significant": significant,
        })

    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("IPCA Model Training — Commodity Futures")
    print("=" * 60)

    dm = DataManager()

    # ── Step 1: Prepare panel ──
    print("\n[Step 1] Loading and preprocessing panel...")
    char_cols = config.BASELINE_CHARS
    panel, char_cols_available = prepare_panel(dm, char_cols)
    returns, characteristics, time_ids, entity_ids = panel_to_arrays(
        panel, char_cols_available
    )

    # ── Step 2: Train models for K=1,2,3 (restricted + unrestricted) ──
    print("\n[Step 2] Training IPCA models...")
    results_by_config = {}
    for K in config.LATENT_FACTORS_K:
        for restricted in [True, False]:
            res = train_single(
                returns, characteristics, time_ids, entity_ids,
                n_factors=K, restricted=restricted,
            )
            results_by_config[(K, restricted)] = res

    # ── Step 3: Gamma_alpha test ──
    print("\n[Step 3] Testing Gamma_alpha = 0...")
    alpha_test = test_gamma_alpha(results_by_config)

    # ── Step 4: Characteristic significance (K=3, restricted) ──
    print("\n[Step 4] Testing characteristic significance...")
    char_signif = test_characteristic_significance(
        returns, characteristics, time_ids, entity_ids,
        char_cols_available, n_factors=config.DEFAULT_K,
    )

    # ── Step 5: Save results ──
    print("\n[Step 5] Saving results...")
    os.makedirs(config.MODEL_OUTPUT_DIR, exist_ok=True)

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
    summary_df.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "training_summary.csv"),
        index=False,
    )

    # Selected model (K=3, restricted)
    selected_key = (config.DEFAULT_K, True)
    if selected_key in results_by_config:
        sel = results_by_config[selected_key]
        selected_output = {
            "gamma_beta": sel["gamma_beta"],
            "gamma_alpha": sel["gamma_alpha"],
            "factors": sel["factors"],
            "factor_dates": sel["factor_dates"],
            "total_r2": sel["total_r2"],
            "predictive_r2": sel["predictive_r2"],
            "char_cols": char_cols_available,
            "n_factors": config.DEFAULT_K,
            "restricted": True,
        }
        with open(os.path.join(config.MODEL_OUTPUT_DIR, "ipca_selected.pkl"), "wb") as f:
            pickle.dump(selected_output, f)

    # Alpha test and char significance
    alpha_test.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "alpha_test.csv"), index=False,
    )
    char_signif.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "char_significance.csv"), index=False,
    )

    # Full results dict
    serializable = {}
    for (K, restricted), res in results_by_config.items():
        key_str = f"K{K}_{'r' if restricted else 'u'}"
        serializable[key_str] = {
            k: v for k, v in res.items() if k != "model"
        }
    with open(os.path.join(config.MODEL_OUTPUT_DIR, "all_results.pkl"), "wb") as f:
        pickle.dump(serializable, f)

    print(f"\n{'='*60}")
    print("Training complete. Results saved to:", config.MODEL_OUTPUT_DIR)
    print(f"{'='*60}")

    # Print summary
    print("\n--- Training Summary ---")
    print(summary_df.to_string(index=False))
    print("\n--- Alpha Test ---")
    print(alpha_test.to_string(index=False))
    print("\n--- Characteristic Significance ---")
    print(char_signif.to_string(index=False))


if __name__ == "__main__":
    main()
