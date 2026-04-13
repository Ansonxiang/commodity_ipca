"""
IPCA (Instrumented Principal Component Analysis) core implementation.

Model:
    r_{i,t+1} = alpha_{i,t} + beta_{i,t}' f_{t+1} + epsilon_{i,t+1}
    alpha_{i,t} = z_{i,t}' Gamma_alpha
    beta_{i,t}  = z_{i,t}' Gamma_beta

Estimated via ALS (Alternating Least Squares).

Reference:
    Kelly, Pruitt & Su (2017/2019) — Instrumented Principal Component Analysis
    Yiyi et al. — Commodity Futures Characteristics and Asset Pricing Models
"""

import numpy as np
from collections import OrderedDict


class IPCA:
    """
    IPCA estimator for latent factor models with characteristic-driven loadings.

    Parameters
    ----------
    n_factors : int
        Number of latent factors K.
    max_iter : int
        Maximum ALS iterations.
    tol : float
        Convergence tolerance on total R² change.
    restricted : bool
        If True, enforce Gamma_alpha = 0 (no intercept / mispricing term).
    ridge : float
        Small ridge penalty for numerical stability in least-squares solves.
    verbose : bool
        Print convergence diagnostics.
    """

    def __init__(self, n_factors=3, max_iter=1000, tol=1e-6,
                 restricted=True, ridge=1e-8, verbose=True):
        self.n_factors = n_factors
        self.max_iter = max_iter
        self.tol = tol
        self.restricted = restricted
        self.ridge = ridge
        self.verbose = verbose

        # Estimated quantities
        self._gamma_beta = None   # (L, K)
        self._gamma_alpha = None  # (L,) or None
        self._factors = None      # OrderedDict: time_id → (K,) array
        self._r_sq_total = None
        self._converged = False
        self._n_iter = 0
        self._time_ids_order = None  # ordered unique time ids

    # ──────────────────── Public API ────────────────────

    def fit(self, returns, characteristics, time_ids, entity_ids):
        """
        Fit the IPCA model via ALS.

        Parameters
        ----------
        returns : ndarray, shape (N_total,)
            Excess returns for each observation.
        characteristics : ndarray, shape (N_total, L)
            Characteristic matrix; each row corresponds to one (entity, time) observation.
        time_ids : ndarray, shape (N_total,)
            Time period identifier for each observation.
        entity_ids : ndarray, shape (N_total,)
            Entity identifier for each observation.

        Returns
        -------
        self
        """
        returns = np.asarray(returns, dtype=np.float64)
        characteristics = np.asarray(characteristics, dtype=np.float64)
        time_ids = np.asarray(time_ids)
        entity_ids = np.asarray(entity_ids)

        N_total, L = characteristics.shape
        K = self.n_factors

        # Build per-period index mapping
        unique_times = np.unique(time_ids)
        unique_times.sort()
        self._time_ids_order = unique_times
        time_to_idx = {t: np.where(time_ids == t)[0] for t in unique_times}
        T = len(unique_times)

        # ── Initialization via PCA on managed portfolios ──
        gamma_beta = self._initialize_gamma(characteristics, returns,
                                            time_to_idx, unique_times, L, K)

        gamma_alpha = np.zeros(L) if not self.restricted else None

        prev_r_sq = -np.inf

        for iteration in range(self.max_iter):
            # ── Step 1: Given Gamma_beta (and Gamma_alpha), estimate factors ──
            factors = self._estimate_factors(
                returns, characteristics, time_to_idx, unique_times,
                gamma_beta, gamma_alpha,
            )

            # ── Step 2: Given factors, estimate Gamma_beta (and Gamma_alpha) ──
            gamma_beta, gamma_alpha = self._estimate_gamma(
                returns, characteristics, time_to_idx, unique_times,
                factors, L, K,
            )

            # ── Normalize for identification ──
            gamma_beta, factors = self._normalize(
                gamma_beta, factors, unique_times,
            )

            # ── Convergence check ──
            r_sq = self._compute_r_squared(
                returns, characteristics, time_to_idx, unique_times,
                gamma_beta, gamma_alpha, factors,
            )

            if self.verbose and (iteration % 50 == 0 or iteration < 5):
                print(f"  iter {iteration:4d}  R² = {r_sq:.8f}")

            if abs(r_sq - prev_r_sq) < self.tol:
                self._converged = True
                self._n_iter = iteration + 1
                if self.verbose:
                    print(f"  Converged at iter {iteration} with R² = {r_sq:.8f}")
                break

            prev_r_sq = r_sq

        else:
            self._n_iter = self.max_iter
            if self.verbose:
                print(f"  Did not converge after {self.max_iter} iters. "
                      f"Final R² = {r_sq:.8f}")

        # Store results
        self._gamma_beta = gamma_beta
        self._gamma_alpha = gamma_alpha
        self._factors = OrderedDict(
            (t, factors[i]) for i, t in enumerate(unique_times)
        )
        self._r_sq_total = r_sq

        return self

    def get_factors(self):
        """Return estimated latent factors as (T, K) array, ordered by time."""
        if self._factors is None:
            raise RuntimeError("Model not fitted yet.")
        return np.array(list(self._factors.values()))

    def get_factor_dates(self):
        """Return ordered time ids corresponding to factor rows."""
        if self._time_ids_order is None:
            raise RuntimeError("Model not fitted yet.")
        return self._time_ids_order.copy()

    def get_gamma_beta(self):
        """Return Gamma_beta (L, K)."""
        if self._gamma_beta is None:
            raise RuntimeError("Model not fitted yet.")
        return self._gamma_beta.copy()

    def get_gamma_alpha(self):
        """Return Gamma_alpha (L,) or None if restricted model."""
        if self.restricted:
            return None
        if self._gamma_alpha is None:
            raise RuntimeError("Model not fitted yet.")
        return self._gamma_alpha.copy()

    def predict(self, characteristics, time_ids, entity_ids):
        """
        Predict returns using fitted model.

        For time periods present during training, uses estimated factors.
        Returns NaN for unknown time periods.
        """
        characteristics = np.asarray(characteristics, dtype=np.float64)
        time_ids = np.asarray(time_ids)
        N = len(time_ids)
        y_pred = np.full(N, np.nan)

        for t in np.unique(time_ids):
            if t not in self._factors:
                continue
            idx = np.where(time_ids == t)[0]
            Z_t = characteristics[idx]
            f_t = self._factors[t]
            managed_Z = Z_t @ self._gamma_beta  # (N_t, K)
            pred = managed_Z @ f_t              # (N_t,)
            if not self.restricted and self._gamma_alpha is not None:
                pred += Z_t @ self._gamma_alpha
            y_pred[idx] = pred

        return y_pred

    def r_squared(self, returns, characteristics, time_ids, entity_ids):
        """
        Compute total R² and predictive R².

        Returns
        -------
        dict with keys 'total_r2' and 'predictive_r2'.
        """
        returns = np.asarray(returns, dtype=np.float64)
        y_pred = self.predict(characteristics, time_ids, entity_ids)
        valid = ~np.isnan(y_pred)
        r = returns[valid]
        p = y_pred[valid]

        ss_res = np.sum((r - p) ** 2)
        ss_tot = np.sum((r - np.mean(r)) ** 2)
        total_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        # Predictive R² (per-period demeaned)
        time_ids_valid = np.asarray(time_ids)[valid]
        ss_res_pred = 0.0
        ss_tot_pred = 0.0
        for t in np.unique(time_ids_valid):
            mask = time_ids_valid == t
            r_t = r[mask]
            p_t = p[mask]
            ss_res_pred += np.sum((r_t - p_t) ** 2)
            ss_tot_pred += np.sum((r_t - np.mean(r_t)) ** 2)

        pred_r2 = 1 - ss_res_pred / ss_tot_pred if ss_tot_pred > 0 else np.nan

        return {"total_r2": total_r2, "predictive_r2": pred_r2}

    # ──────────────────── Internal methods ────────────────────

    def _initialize_gamma(self, chars, returns, time_to_idx, unique_times, L, K):
        """
        Initialize Gamma_beta via eigendecomposition of managed-portfolio
        second-moment matrix.
        """
        T = len(unique_times)
        # Build managed-portfolio returns: for each time, Z_t' r_t → (L,)
        S = np.zeros((L, L))
        count = 0
        for t in unique_times:
            idx = time_to_idx[t]
            Z_t = chars[idx]
            r_t = returns[idx]
            mp = Z_t.T @ r_t  # (L,)
            S += np.outer(mp, mp)
            count += 1
        S /= max(count, 1)

        # Top-K eigenvectors of managed-portfolio second moment
        eigvals, eigvecs = np.linalg.eigh(S)
        # eigh returns ascending order; take last K
        gamma_beta = eigvecs[:, -K:][:, ::-1]  # (L, K), largest first
        return gamma_beta

    def _estimate_factors(self, returns, chars, time_to_idx, unique_times,
                          gamma_beta, gamma_alpha):
        """
        Step 1 of ALS: given Gamma_beta (and Gamma_alpha), estimate f_t
        for each time period via cross-sectional OLS.
        """
        K = gamma_beta.shape[1]
        T = len(unique_times)
        factors = np.zeros((T, K))

        for i, t in enumerate(unique_times):
            idx = time_to_idx[t]
            Z_t = chars[idx]
            r_t = returns[idx]
            N_t = len(idx)

            if N_t < K:
                # Too few observations; set factors to zero
                factors[i] = 0.0
                continue

            managed_Z = Z_t @ gamma_beta  # (N_t, K)

            if not self.restricted and gamma_alpha is not None:
                # Subtract the alpha component: r_t - Z_t @ gamma_alpha
                r_adj = r_t - Z_t @ gamma_alpha
            else:
                r_adj = r_t

            # OLS: f_t = (managed_Z' managed_Z)^{-1} managed_Z' r_adj
            A = managed_Z.T @ managed_Z + self.ridge * np.eye(K)
            b = managed_Z.T @ r_adj
            factors[i] = np.linalg.solve(A, b)

        return factors

    def _estimate_gamma(self, returns, chars, time_to_idx, unique_times,
                        factors, L, K):
        """
        Step 2 of ALS: given factors, estimate Gamma_beta (and Gamma_alpha)
        via pooled OLS over the full panel.

        For each observation (i,t):
            r_{i,t} = z_{i,t}' Gamma_alpha  +  (z_{i,t} ⊗ f_t)' vec(Gamma_beta)  + eps

        We stack and solve the normal equation.
        """
        if self.restricted:
            n_params = L * K
        else:
            n_params = L + L * K  # Gamma_alpha (L) + Gamma_beta (L*K)

        XtX = np.zeros((n_params, n_params))
        Xtr = np.zeros(n_params)

        for i, t in enumerate(unique_times):
            idx = time_to_idx[t]
            Z_t = chars[idx]       # (N_t, L)
            r_t = returns[idx]     # (N_t,)
            f_t = factors[i]       # (K,)
            N_t = len(idx)

            # Kronecker: each row of X_beta is z_{i,t} ⊗ f_t = (L*K,)
            # Efficiently: X_beta = Z_t ⊗ f_t[None,:] reshaped
            # z_i ⊗ f = vec(f @ z_i') → but we want (L*K,) per observation
            # np.kron(z_i, f) has shape (L*K,) for each i
            # Vectorized: X_beta[n, :] = np.kron(Z_t[n], f_t)
            # = Z_t[:, :, None] * f_t[None, None, :] → reshape (N_t, L*K)
            X_beta = (Z_t[:, :, np.newaxis] * f_t[np.newaxis, np.newaxis, :]).reshape(N_t, L * K)

            if self.restricted:
                X = X_beta  # (N_t, L*K)
            else:
                X = np.hstack([Z_t, X_beta])  # (N_t, L + L*K)

            XtX += X.T @ X
            Xtr += X.T @ r_t

        # Ridge regularization
        XtX += self.ridge * np.eye(n_params)
        params = np.linalg.solve(XtX, Xtr)

        if self.restricted:
            gamma_beta = params.reshape(L, K)
            gamma_alpha = None
        else:
            gamma_alpha = params[:L]
            gamma_beta = params[L:].reshape(L, K)

        return gamma_beta, gamma_alpha

    def _normalize(self, gamma_beta, factors, unique_times):
        """
        Normalize for identification:
        1. Orthogonalize factors via QR
        2. Scale so factors have unit variance
        """
        T = len(unique_times)
        K = gamma_beta.shape[1]

        if T <= K:
            return gamma_beta, factors

        # QR on factors: F = Q @ R  where F is (T, K)
        # Then new factors = Q * sqrt(T), new Gamma = Gamma @ R / sqrt(T)
        # Actually, use SVD for cleaner normalization
        F = factors  # (T, K)
        U, S, Vt = np.linalg.svd(F, full_matrices=False)  # U(T,K), S(K,), Vt(K,K)

        # Rotation: new_factors = U * S (keep the scale), Gamma_new = Gamma @ Vt.T
        # Then rescale so factors have unit variance
        new_factors = U * S[np.newaxis, :]  # (T, K)
        new_gamma = gamma_beta @ Vt.T       # (L, K)

        # Rescale each factor column to unit variance
        factor_std = np.std(new_factors, axis=0)
        factor_std[factor_std < 1e-12] = 1.0

        new_factors = new_factors / factor_std[np.newaxis, :]
        new_gamma = new_gamma * factor_std[np.newaxis, :]

        return new_gamma, new_factors

    def _compute_r_squared(self, returns, chars, time_to_idx, unique_times,
                           gamma_beta, gamma_alpha, factors):
        """Compute total R² for convergence monitoring."""
        ss_res = 0.0
        ss_tot = 0.0
        mean_r = np.mean(returns)

        for i, t in enumerate(unique_times):
            idx = time_to_idx[t]
            Z_t = chars[idx]
            r_t = returns[idx]
            f_t = factors[i]

            pred = (Z_t @ gamma_beta) @ f_t
            if not self.restricted and gamma_alpha is not None:
                pred += Z_t @ gamma_alpha

            ss_res += np.sum((r_t - pred) ** 2)
            ss_tot += np.sum((r_t - mean_r) ** 2)

        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
