"""
IPCA validation script for commodity futures.

Steps:
1. Load trained model results (ipca_selected.pkl)
2. Compute out-of-sample R² on held-out test set
3. Construct observable factor benchmarks (CMKT, CMOM12, CBASIS, CIVOL)
4. Compare IPCA latent factors with observable factors
5. Compute Sharpe ratios of factor portfolios
6. Save validation results

Usage:
    python -m model.validate
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data_utils import DataManager
from model.ipca import IPCA


# ──────────────────── Observable factor construction ────────────────────

def compute_cmkt(panel):
    """
    CMKT: Equal-weighted commodity market portfolio return.
    Each month, average excess return across all commodities.
    """
    cmkt = panel.groupby("year_month")["excess_ret"].mean().reset_index()
    cmkt.columns = ["year_month", "CMKT"]
    return cmkt


def build_long_short_portfolio(panel, sort_char, name):
    """
    Construct a long-short portfolio sorted on a characteristic.

    Each month:
    - Sort commodities by `sort_char`
    - Long top tercile, short bottom tercile
    - Equal-weighted within each leg
    - Monthly rebalancing

    Returns DataFrame [year_month, <name>].
    """
    results = []
    for ym, grp in panel.groupby("year_month"):
        sub = grp.dropna(subset=[sort_char, "excess_ret"])
        n = len(sub)
        if n < 3:
            continue

        sorted_sub = sub.sort_values(sort_char)
        tercile = max(n // 3, 1)

        bottom = sorted_sub.iloc[:tercile]
        top = sorted_sub.iloc[-tercile:]

        port_ret = top["excess_ret"].mean() - bottom["excess_ret"].mean()
        results.append({"year_month": ym, name: port_ret})

    return pd.DataFrame(results)


def construct_observable_factors(panel, char_cols_available):
    """
    Construct observable factor benchmarks.

    CMKT:   equal-weighted market
    CMOM12: long-short on MOM12
    CBASIS: long-short on BASIS
    CIVOL:  long-short on IVOL (low minus high, since high IVOL → low return)
    """
    factors = compute_cmkt(panel)

    factor_specs = [
        ("MOM12", "CMOM12"),
        ("BASIS", "CBASIS"),
        ("IVOL", "CIVOL"),
    ]

    for char_name, factor_name in factor_specs:
        if char_name in char_cols_available:
            ls = build_long_short_portfolio(panel, char_name, factor_name)
            factors = factors.merge(ls, on="year_month", how="outer")

    factors = factors.sort_values("year_month").reset_index(drop=True)
    return factors


# ──────────────────── Factor comparison ────────────────────

def compare_factors(ipca_factors, ipca_dates, obs_factors):
    """
    Compare IPCA latent factors with observable factors via correlations.

    Returns correlation matrix.
    """
    K = ipca_factors.shape[1]
    latent_df = pd.DataFrame(
        ipca_factors,
        columns=[f"IPCA_F{k+1}" for k in range(K)],
    )
    latent_df["year_month"] = ipca_dates

    # Ensure matching types for merge
    latent_df["year_month"] = latent_df["year_month"].astype(str)
    obs_factors["year_month"] = obs_factors["year_month"].astype(str)

    merged = latent_df.merge(obs_factors, on="year_month", how="inner")
    merged = merged.drop(columns=["year_month"])

    # Drop columns that are all NaN
    merged = merged.dropna(axis=1, how="all")
    merged = merged.dropna(axis=0, how="any")

    return merged.corr()


def compute_sharpe_ratios(obs_factors):
    """
    Compute annualized Sharpe ratios for each observable factor.
    """
    factor_cols = [c for c in obs_factors.columns if c != "year_month"]
    results = {}
    for col in factor_cols:
        series = obs_factors[col].dropna()
        if len(series) < 12:
            results[col] = np.nan
            continue
        mean_ret = series.mean()
        std_ret = series.std()
        # Annualize (monthly data)
        sharpe = (mean_ret / std_ret) * np.sqrt(12) if std_ret > 0 else np.nan
        results[col] = sharpe
    return results


def compute_latent_sharpe(ipca_factors):
    """Compute annualized Sharpe ratios for IPCA latent factors."""
    K = ipca_factors.shape[1]
    results = {}
    for k in range(K):
        series = ipca_factors[:, k]
        mean_ret = np.mean(series)
        std_ret = np.std(series, ddof=1)
        sharpe = (mean_ret / std_ret) * np.sqrt(12) if std_ret > 0 else np.nan
        results[f"IPCA_F{k+1}"] = sharpe
    return results


# ──────────────────── Main validation ────────────────────

def main():
    print("=" * 60)
    print("IPCA Model Validation — Commodity Futures")
    print("=" * 60)

    dm = DataManager()

    # ── Step 1: Load trained model ──
    print("\n[Step 1] Loading trained model...")
    model_path = os.path.join(config.MODEL_OUTPUT_DIR, "ipca_selected.pkl")
    if not os.path.exists(model_path):
        print(f"ERROR: Trained model not found at {model_path}")
        print("Run `python -m model.train` first.")
        sys.exit(1)

    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    char_cols = model_data["char_cols"]
    n_factors = model_data["n_factors"]
    print(f"  Model: K={n_factors}, restricted={model_data['restricted']}")
    print(f"  Characteristics: {char_cols}")
    print(f"  In-sample R²: {model_data['total_r2']:.6f}")

    # Reconstruct IPCA model for predictions
    model = IPCA(
        n_factors=n_factors,
        restricted=model_data["restricted"],
        verbose=False,
    )
    model._gamma_beta = model_data["gamma_beta"]
    model._gamma_alpha = model_data["gamma_alpha"]
    from collections import OrderedDict
    model._factors = OrderedDict(
        zip(model_data["factor_dates"], model_data["factors"])
    )
    model._time_ids_order = model_data["factor_dates"]

    # ── Step 2: Out-of-sample R² ──
    print("\n[Step 2] Computing out-of-sample R²...")
    train_df, test_df = dm.train_test_split(
        test_start="2020-01", chars=char_cols,
    )

    # Preprocess test set
    test_df = dm.preprocess_characteristics(test_df, char_cols)
    test_df = test_df.dropna(
        subset=["excess_ret"] + char_cols
    ).reset_index(drop=True)

    if len(test_df) == 0:
        print("  WARNING: No test observations after cleaning.")
        oos_r2 = {"total_r2": np.nan, "predictive_r2": np.nan}
    else:
        # For OOS, we need to re-estimate factors on test data
        # using the fitted Gamma_beta
        test_returns = test_df["excess_ret"].values
        test_chars = test_df[char_cols].values
        test_times = test_df["year_month"].values
        test_entities = test_df["symbol"].values

        # Re-estimate factors for test periods using trained Gamma_beta
        gamma_beta = model_data["gamma_beta"]
        gamma_alpha = model_data["gamma_alpha"]
        K = gamma_beta.shape[1]

        unique_test_times = np.unique(test_times)
        unique_test_times.sort()
        oos_factors = OrderedDict()

        for t in unique_test_times:
            idx = np.where(test_times == t)[0]
            Z_t = test_chars[idx]
            r_t = test_returns[idx]
            managed_Z = Z_t @ gamma_beta
            A = managed_Z.T @ managed_Z + 1e-8 * np.eye(K)
            b = managed_Z.T @ r_t
            oos_factors[t] = np.linalg.solve(A, b)

        # Predict with OOS factors
        y_pred = np.full(len(test_returns), np.nan)
        for t in unique_test_times:
            idx = np.where(test_times == t)[0]
            Z_t = test_chars[idx]
            f_t = oos_factors[t]
            y_pred[idx] = (Z_t @ gamma_beta) @ f_t
            if gamma_alpha is not None:
                y_pred[idx] += Z_t @ gamma_alpha

        valid = ~np.isnan(y_pred)
        r = test_returns[valid]
        p = y_pred[valid]
        ss_res = np.sum((r - p) ** 2)
        ss_tot = np.sum((r - np.mean(r)) ** 2)
        oos_r2 = {
            "total_r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        }

        # Predictive R² (per-period)
        tt_valid = test_times[valid]
        ss_res_p, ss_tot_p = 0.0, 0.0
        for t in np.unique(tt_valid):
            m = tt_valid == t
            ss_res_p += np.sum((r[m] - p[m]) ** 2)
            ss_tot_p += np.sum((r[m] - np.mean(r[m])) ** 2)
        oos_r2["predictive_r2"] = (
            1 - ss_res_p / ss_tot_p if ss_tot_p > 0 else np.nan
        )

        print(f"  OOS Total R²:      {oos_r2['total_r2']:.6f}")
        print(f"  OOS Predictive R²: {oos_r2['predictive_r2']:.6f}")

    # ── Step 3: Construct observable factor benchmarks ──
    print("\n[Step 3] Constructing observable factor benchmarks...")
    # Use all available chars for factor construction (not just baseline)
    all_chars = config.ALL_CHARS
    full_panel = dm.get_monthly_panel(chars=all_chars)
    full_panel = dm.preprocess_characteristics(
        full_panel, [c for c in all_chars if c in full_panel.columns],
    )

    available_chars = [c for c in all_chars if c in full_panel.columns]
    obs_factors = construct_observable_factors(full_panel, available_chars)

    print(f"  Observable factors constructed: "
          f"{[c for c in obs_factors.columns if c != 'year_month']}")
    print(f"  Months: {len(obs_factors)}")

    # ── Step 4: Compare IPCA factors with observable factors ──
    print("\n[Step 4] Comparing IPCA vs. observable factors...")
    ipca_factors = model_data["factors"]
    ipca_dates = model_data["factor_dates"]

    corr_matrix = compare_factors(ipca_factors, ipca_dates, obs_factors)
    print("  Correlation matrix:")
    print(corr_matrix.to_string())

    # ── Step 5: Sharpe ratios ──
    print("\n[Step 5] Computing Sharpe ratios...")
    obs_sharpe = compute_sharpe_ratios(obs_factors)
    latent_sharpe = compute_latent_sharpe(ipca_factors)

    print("  Observable factor Sharpe ratios (annualized):")
    for name, sr in obs_sharpe.items():
        print(f"    {name:12s}: {sr:+.4f}" if not np.isnan(sr) else
              f"    {name:12s}: N/A")

    print("  IPCA latent factor Sharpe ratios (annualized):")
    for name, sr in latent_sharpe.items():
        print(f"    {name:12s}: {sr:+.4f}" if not np.isnan(sr) else
              f"    {name:12s}: N/A")

    # ── Step 6: Save validation results ──
    print("\n[Step 6] Saving validation results...")
    os.makedirs(config.MODEL_OUTPUT_DIR, exist_ok=True)

    validation_output = {
        "oos_r2": oos_r2,
        "observable_factors": obs_factors,
        "correlation_matrix": corr_matrix,
        "obs_sharpe_ratios": obs_sharpe,
        "latent_sharpe_ratios": latent_sharpe,
    }
    with open(os.path.join(config.MODEL_OUTPUT_DIR, "validation_results.pkl"), "wb") as f:
        pickle.dump(validation_output, f)

    obs_factors.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "observable_factors.csv"),
        index=False,
    )
    corr_matrix.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "factor_correlations.csv"),
    )

    sharpe_df = pd.DataFrame([
        {"factor": k, "sharpe": v, "type": "observable"}
        for k, v in obs_sharpe.items()
    ] + [
        {"factor": k, "sharpe": v, "type": "latent"}
        for k, v in latent_sharpe.items()
    ])
    sharpe_df.to_csv(
        os.path.join(config.MODEL_OUTPUT_DIR, "sharpe_ratios.csv"),
        index=False,
    )

    print(f"\n{'='*60}")
    print("Validation complete. Results saved to:", config.MODEL_OUTPUT_DIR)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
