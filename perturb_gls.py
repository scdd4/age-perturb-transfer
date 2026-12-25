#!/usr/bin/env python3
"""PerturbGLS: Response-Metric Nuisance-Invariant Factor Consensus (V14 core library).

Implements:
  - Theorem 2 (C-Oblique): C-metric oblique projection eliminating perturbation-score
    linear correlation with nuisance bases V_nuis (exact zero correlation at eps=0).
  - Theorem 3 (PerturbGLS): C-metric unit-norm cross-platform standardization +
    unsupervised MINRES single-factor loading/noise estimation purely from training
    Gram matrix G = W_tilde C W_tilde^T + finite-K damped BLUP precision weights
    (auto-degenerating to exact 1/K equal weights at K=2).

Strict zero-leakage guarantee: every function operates exclusively on training
signatures and the unlabeled perturbation covariance matrix C.
"""
from __future__ import annotations

import numpy as np


def row_center_matrix(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    return A - A.mean(axis=1, keepdims=True)


def compute_response_cov(A: np.ndarray, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Return (C_raw, C_reg) where C_raw = cov(A_tilde) in R^{p x p}."""
    At = row_center_matrix(A)
    Atc = At - At.mean(axis=0, keepdims=True)
    n, p = Atc.shape
    C_raw = (Atc.T @ Atc) / max(n - 1, 1)
    C_raw = 0.5 * (C_raw + C_raw.T)
    if eps > 0.0:
        tr_mean = float(np.trace(C_raw)) / p
        C_reg = C_raw + (eps * tr_mean) * np.eye(p, dtype=np.float64)
    else:
        C_reg = C_raw.copy()
    return C_raw, C_reg


def gene_center_rows(W: np.ndarray) -> np.ndarray:
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return W - W.mean(axis=1, keepdims=True)


def euclidean_residualize(W: np.ndarray, V_nuis: np.ndarray) -> np.ndarray:
    """Standard Euclidean orthogonal projection removing column span of centered V_nuis (p x m)."""
    Wc = gene_center_rows(W)
    V = np.asarray(V_nuis, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    Vc = V - V.mean(axis=0, keepdims=True)
    Q, R = np.linalg.qr(Vc, mode="reduced")
    keep = np.abs(np.diag(R)) > 1e-10
    Q = Q[:, keep]
    if Q.shape[1] == 0:
        return Wc
    W_out = Wc - (Wc @ Q) @ Q.T
    return gene_center_rows(W_out)


def c_oblique_project(W: np.ndarray, C: np.ndarray, V_nuis: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Theorem 2: C-metric oblique projection w^{perp_C} = Hw - V (V^T C_eps V)^{-1} V^T C_eps (Hw).

    When eps=0 and C = cov(A_tilde), guarantees exact zero linear correlation in perturbation
    score space: Corr(A_tilde w^{perp_C}, A_tilde v_j) == 0 for every column v_j of V_nuis.
    """
    Wc = gene_center_rows(W)
    V = np.asarray(V_nuis, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    Vc = V - V.mean(axis=0, keepdims=True)
    p = C.shape[0]
    if eps > 0.0:
        C_use = C + (eps * float(np.trace(C)) / p) * np.eye(p, dtype=np.float64)
    else:
        C_use = C
    CV = C_use @ Vc  # p x m
    M = Vc.T @ CV    # m x m
    # Stabilize only rank-deficient nuisance bases via pinv
    M_inv = np.linalg.pinv(M, rcond=1e-12)
    coef = (Wc @ CV) @ M_inv  # K x m
    W_out = Wc - coef @ Vc.T
    return gene_center_rows(W_out)


def c_normalize_rows(W: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale each centered signature row to unit C-norm: w_tilde = w / sqrt(w^T C w)."""
    Wc = gene_center_rows(W)
    WC = Wc @ C
    norms = np.sqrt(np.maximum(np.sum(WC * Wc, axis=1), 1e-18))
    return Wc / norms[:, None], norms


def minres_single_factor(G: np.ndarray, max_iter: int = 200, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised MINRES single-factor fit min_{theta in [0,0.99]^K} sum_{i!=j} (G_ij - theta_i theta_j)^2.

    Deterministic monotone coordinate descent initialized from positive mean off-diagonal correlation.
    Returns (theta_hat, psi_hat) where psi_hat = max(1 - theta_hat^2, 0.02).
    """
    K = G.shape[0]
    if K <= 2:
        r = float(G[0, 1]) if K == 2 else 1.0
        th_val = float(np.clip(np.sqrt(max(r, 0.0)), 0.0, 0.99))
        th = np.full(K, th_val, dtype=np.float64)
        psi = np.maximum(1.0 - th ** 2, 0.02)
        return th, psi

    # Deterministic positive init from off-diagonal means (clipped to [0.05, 0.95])
    off_sum = G.sum(axis=1) - np.diag(G)
    mean_off = off_sum / (K - 1)
    # Also check top eigenvector sign-aligned with positive mean
    eigvals, eigvecs = np.linalg.eigh(G)
    v1 = eigvecs[:, -1]
    if v1.sum() < 0:
        v1 = -v1
    th_init = np.clip(v1 * np.sqrt(max(float(eigvals[-1]), 0.0)), 0.05, 0.95)
    if np.all(th_init <= 0.051):
        th_init = np.clip(np.sqrt(np.maximum(mean_off, 0.0)), 0.05, 0.95)

    th = th_init.copy()
    for _ in range(max_iter):
        th_prev = th.copy()
        for k in range(K):
            mask = np.ones(K, dtype=bool)
            mask[k] = False
            denom = float(np.dot(th[mask], th[mask]))
            if denom < 1e-12:
                th[k] = 0.0
            else:
                num = float(np.dot(G[k, mask], th[mask]))
                th[k] = float(np.clip(num / denom, 0.0, 0.99))
        if float(np.max(np.abs(th - th_prev))) < tol:
            break
    psi = np.maximum(1.0 - th ** 2, 0.02)
    return th, psi


def weights_from_theta_psi(theta: np.ndarray, psi: np.ndarray, gamma: float) -> np.ndarray:
    K = len(theta)
    if K <= 2 or not np.isfinite(gamma) or gamma > 1e6:
        return np.full(K, 1.0 / K, dtype=np.float64)
    raw = theta / np.maximum(psi + gamma, 1e-6)
    s = float(raw.sum())
    if s <= 1e-12:
        return np.full(K, 1.0 / K, dtype=np.float64)
    return raw / s


def select_gamma_loocv_gram(G: np.ndarray, grid=(0.0, 0.05, 0.15, 0.35, 0.75, 1.5, 4.0, 1e9)) -> tuple[float, dict]:
    """Zero-leakage internal leave-one-training-cohort-out CV purely on training Gram matrix G.

    For K <= 3, LOOCV has too few cohorts (K-1 <= 2), so falls back to analytic damping 1/(K-1) (or inf at K=2).
    """
    K = G.shape[0]
    if K <= 2:
        return float("inf"), {"fallback": "K<=2_equal"}
    if K == 3:
        return 1.0 / (K - 1), {"fallback": "K=3_analytic"}

    # Pre-fit MINRES on each K-1 leave-one-out sub-Gram
    loo_fits = []
    for j in range(K):
        idx = [i for i in range(K) if i != j]
        G_sub = G[np.ix_(idx, idx)]
        th_sub, psi_sub = minres_single_factor(G_sub)
        loo_fits.append((j, idx, G_sub, th_sub, psi_sub))

    scores = {}
    best_g, best_sc = float(grid[0]), -1e9
    for g in grid:
        vals = []
        for j, idx, G_sub, th_sub, psi_sub in loo_fits:
            al = weights_from_theta_psi(th_sub, psi_sub, float(g))
            num = float(np.dot(al, G[idx, j]))
            den = float(np.sqrt(max(float(al @ G_sub @ al), 1e-12)))
            vals.append(num / den)
        sc = float(np.mean(vals))
        scores[str(g)] = round(sc, 6)
        if sc > best_sc + 1e-12:
            best_sc = sc
            best_g = float(g)
    return best_g, scores


def fit_perturbgls(
    W_train: np.ndarray,
    C: np.ndarray,
    mode: str = "closed",
    V_nuis: np.ndarray | None = None,
    eps_oblique: float = 1e-4,
    soft_shrink: float = 0.0,
) -> dict:
    """Fit PerturbGLS consensus signature purely from training W_train (K x p) and unlabeled C (p x p).

    Modes:
      - 'closed' : analytic finite-K damping gamma(K) = 1/(K-1) for K>=3, inf for K=2 (0 hyperparameters)
      - 'fa'     : sharper MINRES-BLUP damping gamma(K) = 0.5/max(K-2, 0.5) for K>=3, inf for K=2
      - 'cv'     : zero-leakage internal LOO-CV on training Gram matrix G
      - 'soft'   : PerturbGLS_Closed consensus blended with C-metric top-factor shrinkage
    """
    if V_nuis is not None:
        W_p = c_oblique_project(W_train, C, V_nuis, eps=eps_oblique)
    else:
        W_p = gene_center_rows(W_train)

    W_tilde, c_norms = c_normalize_rows(W_p, C)
    G = (W_tilde @ C) @ W_tilde.T
    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 1.0)
    K = G.shape[0]

    theta, psi = minres_single_factor(G)

    cv_info = None
    if K <= 2:
        gamma = float("inf")
    elif mode == "closed":
        gamma = 1.0 / (K - 1)
    elif mode == "fa":
        gamma = 0.5 / max(K - 2, 0.5)
    elif mode == "cv":
        gamma, cv_info = select_gamma_loocv_gram(G)
    elif mode == "soft":
        gamma = 1.0 / (K - 1)
    else:
        raise ValueError(f"Unknown PerturbGLS mode: {mode}")

    alpha = weights_from_theta_psi(theta, psi, gamma)
    w_cons = alpha @ W_tilde

    if mode == "soft" or soft_shrink > 0.0:
        # C-metric empirical-Bayes shrinkage toward the precision-weighted consensus:
        # for consensus vector itself, blend precision-weighted C-norm consensus with
        # reliability-weighted top-eigenmode in G (strictly inside span(W_tilde), zero leakage)
        eigvals, eigvecs = np.linalg.eigh(G)
        v1 = eigvecs[:, -1]
        if float(np.dot(v1, alpha)) < 0:
            v1 = -v1
        v1 = np.maximum(v1, 0.0)
        if v1.sum() > 1e-12:
            v1 = v1 / v1.sum()
            lam = soft_shrink if soft_shrink > 0.0 else 0.35
            w_cons = (1.0 - lam) * w_cons + lam * (v1 @ W_tilde)

    # Normalize output to unit C-norm (and unit L2 version for convenience)
    wc_c = w_cons - w_cons.mean()
    c_nrm = float(np.sqrt(max(float(wc_c @ C @ wc_c), 1e-18)))
    w_out_C = wc_c / c_nrm
    w_out_L2 = wc_c / max(float(np.linalg.norm(wc_c)), 1e-12)

    return {
        "w_C": w_out_C,
        "w_L2": w_out_L2,
        "alpha": alpha,
        "theta": theta,
        "psi": psi,
        "gamma": gamma,
        "G": G,
        "c_norms": c_norms,
        "cv_info": cv_info,
    }


def _self_test():
    rng = np.random.default_rng(42)
    n, p, K = 300, 120, 6
    # Correlated perturbation matrix A
    F = rng.standard_normal((n, 10))
    B = rng.standard_normal((10, p))
    A = F @ B + 0.5 * rng.standard_normal((n, p)) + rng.standard_normal((n, 1)) * 0.8
    C_raw, C_reg = compute_response_cov(A, eps=1e-4)
    At = row_center_matrix(A)

    # 1) Theorem 2 exact zero score correlation test (eps=0)
    V = rng.standard_normal((p, 3))
    W = rng.standard_normal((K, p))
    W_euc = euclidean_residualize(W, V)
    W_cob = c_oblique_project(W, C_raw, V, eps=0.0)
    S_nuis = At @ (V - V.mean(0, keepdims=True))
    S_euc = At @ W_euc.T
    S_cob = At @ W_cob.T
    max_euc = max(abs(np.corrcoef(S_euc[:, i], S_nuis[:, j])[0, 1]) for i in range(K) for j in range(3))
    max_cob = max(abs(np.corrcoef(S_cob[:, i], S_nuis[:, j])[0, 1]) for i in range(K) for j in range(3))
    assert max_cob < 1e-10, f"Theorem 2 failed: max_cob={max_cob}"
    assert max_euc > 0.05, f"Expected non-zero Euclidean residual score corr, got {max_euc}"

    # 2) Theorem 3 K=2 exact equal-weight degeneration
    fit2 = fit_perturbgls(W[:2], C_reg, mode="closed")
    assert np.max(np.abs(fit2["alpha"] - 0.5)) < 1e-12, f"K=2 not equal: {fit2['alpha']}"

    # 3) Scale invariance under arbitrary per-cohort positive rescaling
    scales = np.array([0.01, 5.0, 200.0, 0.3, 17.0, 1.0])
    fit_a = fit_perturbgls(W, C_reg, mode="closed")
    fit_b = fit_perturbgls(W * scales[:, None], C_reg, mode="closed")
    assert np.max(np.abs(fit_a["alpha"] - fit_b["alpha"])) < 1e-10
    assert abs(float(np.corrcoef(At @ fit_a["w_C"], At @ fit_b["w_C"])[0, 1]) - 1.0) < 1e-10

    # 4) Synthetic recovery: 5 signal cohorts + 1 pure-noise cohort -> noisy cohort auto-downweighted
    true_w = rng.standard_normal(p); true_w -= true_w.mean()
    W_syn = np.vstack([true_w + 0.5 * rng.standard_normal(p) for _ in range(5)] + [rng.standard_normal(p) * 3.0])
    fit_s = fit_perturbgls(W_syn, C_reg, mode="fa")
    assert fit_s["alpha"][-1] < 0.05 and fit_s["theta"][-1] < 0.25, f"Noise cohort not downweighted: {fit_s['alpha']} {fit_s['theta']}"

    print(f"PERTURBGLS SELF-TEST PASS | Thm2: max_euc={max_euc:.4f} vs max_c_oblique={max_cob:.2e} | "
          f"K=2 equal=OK | scale_inv=OK | noise_wt={fit_s['alpha'][-1]:.4f} (theta={fit_s['theta'][-1]:.3f})")


if __name__ == "__main__":
    _self_test()
