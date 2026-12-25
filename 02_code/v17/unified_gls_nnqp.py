#!/usr/bin/env python3
"""Exact Strictly Convex Non-Negative Ridge-BLUP (Unified-PerturbGLS, Exact NNQP).

Theorem 1 exact solver:
  alpha*_lam(theta_hat) = argmin_{alpha in R_+^K} { 0.5 * alpha^T (G + lam I_K) alpha - alpha^T theta_hat }
  alpha_tilde*_lam = alpha*_lam / sum_k alpha*_{lam,k}   (fallback 1/K if max theta_hat <= 1e-12 or sum <= 1e-12)

Solved to machine precision (~1e-15) via Cholesky factorization G + lam I_K = L L^T (R = L^T),
y = L^{-1} theta_hat, and Lawson-Hanson finite-step exact active-set NNLS:
  alpha*_lam = argmin_{alpha >= 0} || R alpha - y ||_2.

Internal LOO-CV on training K x K Gram matrix G is strictly zero-leakage:
  for each fold h in {0..K-1}, theta_hat^{(-h)} is recomputed strictly on G_{-h,-h},
  alpha^{(-h)}_lam is solved via Exact NNQP on (G_{-h,-h}, theta_hat^{(-h)}), and
  held-out training cosine (alpha^{(-h)}_lam)^T G_{-h,h} / sqrt((alpha^{(-h)})^T G_{-h,-h} alpha^{(-h)})
  selects lam from LAMBDA_GRID = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 1e6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

LAMBDA_GRID = (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 1e6)


def hb_project_matrix(A: np.ndarray, expr_axis: np.ndarray, n_bins: int = 25) -> np.ndarray:
    """Apply B-bin expression-stratified shift-invariance projector H_B to perturbation matrix A."""
    A = np.asarray(A, dtype=np.float64)
    if n_bins <= 1:
        return A - A.mean(axis=1, keepdims=True)
    bins = pd.qcut(pd.Series(expr_axis).rank(method="first"), n_bins, labels=False).to_numpy()
    A_out = A.copy()
    for b in range(n_bins):
        m = bins == b
        if np.any(m):
            A_out[:, m] -= A[:, m].mean(axis=1, keepdims=True)
    return A_out


def hb_project_weights(W: np.ndarray, expr_axis: np.ndarray, n_bins: int = 25) -> np.ndarray:
    """Apply H_B to signature rows W (K x p): subtract per-bin mean within each cohort signature."""
    W = np.atleast_2d(np.asarray(W, dtype=np.float64)).copy()
    if n_bins <= 1:
        return W - W.mean(axis=1, keepdims=True)
    bins = pd.qcut(pd.Series(expr_axis).rank(method="first"), n_bins, labels=False).to_numpy()
    for b in range(n_bins):
        m = bins == b
        if np.any(m):
            W[:, m] -= W[:, m].mean(axis=1, keepdims=True)
    return W


def compute_cov_from_projected(A_proj: np.ndarray, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Column-centered perturbation response covariance C = Cov(A_proj) and ridge-stabilized C_eps."""
    Ac = A_proj - A_proj.mean(axis=0, keepdims=True)
    n = Ac.shape[0]
    C = (Ac.T @ Ac) / max(n - 1, 1)
    C = 0.5 * (C + C.T)
    p = C.shape[0]
    tr_avg = float(np.trace(C)) / max(p, 1)
    C_reg = C + (eps * tr_avg) * np.eye(p, dtype=np.float64)
    return C, C_reg


def theta_offdiag(G: np.ndarray) -> np.ndarray:
    """Parameter-free mean off-diagonal reliability: theta_k = max(0, mean_{j!=k} G_{kj})."""
    K = G.shape[0]
    if K <= 1:
        return np.ones(K, dtype=np.float64)
    off = (G.sum(axis=1) - np.diag(G)) / float(K - 1)
    return np.maximum(0.0, off)


def theta_comm(G: np.ndarray) -> np.ndarray:
    """Multi-factor communality reliability via Kaiser eigenmodes (lam_j > 1):
    h_k^2 = sum_{j: lam_j > 1} (lam_j - 1) v_{kj}^2, theta_k = sqrt(max(0, h_k^2))."""
    K = G.shape[0]
    if K <= 1:
        return np.ones(K, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (G + G.T))
    excess = np.maximum(0.0, evals - 1.0)
    h2 = (evecs ** 2) @ excess
    return np.sqrt(np.maximum(0.0, h2))


def compute_theta(G: np.ndarray, mode: str = "offdiag") -> np.ndarray:
    if mode == "offdiag":
        return theta_offdiag(G)
    if mode == "comm":
        return theta_comm(G)
    raise ValueError(f"Unknown theta mode: {mode}")


def solve_nnqp_exact(G: np.ndarray, theta: np.ndarray, lam: float) -> tuple[np.ndarray, dict]:
    """Solve the strictly convex NNQP:
        argmin_{alpha >= 0} 0.5 * alpha^T (G + lam I) alpha - alpha^T theta
    via Cholesky + Lawson-Hanson exact active-set NNLS.

    Returns (alpha_raw, kkt_metrics).
    """
    G_sym = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    K = G_sym.shape[0]
    lam_f = float(lam)
    if lam_f <= 0.0:
        raise ValueError(f"lam must be > 0 for strict convexity, got {lam_f}")
    M = G_sym + lam_f * np.eye(K, dtype=np.float64)
    # Cholesky M = L L^T => R = L^T satisfies R^T R = M
    try:
        L = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        # Guard against tiny numerical negative eigenvalue (~ -1e-15) in empirical Gram
        evals, evecs = np.linalg.eigh(G_sym)
        G_psd = (evecs * np.maximum(evals, 0.0)) @ evecs.T
        M = 0.5 * (G_psd + G_psd.T) + lam_f * np.eye(K, dtype=np.float64)
        L = np.linalg.cholesky(M)
    R = L.T
    y = solve_triangular(L, th, lower=True)
    alpha_raw, _ = nnls(R, y)
    # Exact KKT verification
    grad = M @ alpha_raw - th
    primal_viol = float(max(0.0, -np.min(alpha_raw)))
    dual_viol = float(max(0.0, -np.min(grad)))
    comp_slack = float(np.max(np.abs(alpha_raw * grad)))
    kkt = {
        "primal_viol": primal_viol,
        "dual_viol": dual_viol,
        "comp_slack": comp_slack,
    }
    return alpha_raw, kkt


def nnqp_weights_and_kkt(G: np.ndarray, lam: float, mode: str = "offdiag") -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute normalized Exact NNQP weights alpha_tilde, unnormalized alpha_raw, and KKT metrics."""
    K = G.shape[0]
    if K <= 2:
        eq = np.ones(K, dtype=np.float64) / max(K, 1)
        return eq, eq, {"primal_viol": 0.0, "dual_viol": 0.0, "comp_slack": 0.0}
    th = compute_theta(G, mode=mode)
    if float(np.max(th)) <= 1e-12:
        eq = np.ones(K, dtype=np.float64) / K
        return eq, np.zeros(K, dtype=np.float64), {"primal_viol": 0.0, "dual_viol": 0.0, "comp_slack": 0.0}
    alpha_raw, kkt = solve_nnqp_exact(G, th, lam)
    s = float(alpha_raw.sum())
    if s <= 1e-12:
        eq = np.ones(K, dtype=np.float64) / K
        return eq, alpha_raw, kkt
    return alpha_raw / s, alpha_raw, kkt


def blup_weights_fixed_lambda(G: np.ndarray, lam: float, mode: str = "offdiag") -> np.ndarray:
    """Normalized Exact NNQP weights at fixed lambda (drop-in API compatible with v0.5.0)."""
    w, _, _ = nnqp_weights_and_kkt(G, lam, mode=mode)
    return w


def select_lambda_loocv_gram(G: np.ndarray, mode: str = "offdiag",
                             lam_grid: tuple[float, ...] = LAMBDA_GRID) -> tuple[float, np.ndarray, dict]:
    """Strictly zero-leakage internal analytic LOO-CV on training K x K Gram matrix G.

    For each held-out training cohort h in {0..K-1}:
      1. Extract G_{-h, -h} (never seeing h).
      2. Recompute theta_hat^{(-h)} strictly on G_{-h, -h}.
      3. Solve Exact NNQP for alpha^{(-h)}_lam strictly on (G_{-h, -h}, theta_hat^{(-h)}).
      4. Evaluate held-out training cosine:
           r^{(-h)} = (alpha^T G_{-h, h}) / sqrt(alpha^T G_{-h, -h} alpha).
    Selects lam maximizing mean_h r^{(-h)}.
    At K <= 2, returns equal weights 1/K. At K == 3, internal folds have size 2 (equal),
    so returns lam = 1.0 with Exact NNQP weights on G.
    """
    K = G.shape[0]
    if K <= 2:
        eq = np.ones(K, dtype=np.float64) / max(K, 1)
        return float("inf"), eq, {
            "reason": "K<=2_equal",
            "kkt_primal_viol": 0.0, "kkt_dual_viol": 0.0, "kkt_comp_slack": 0.0,
        }
    if K == 3:
        w, _, kkt = nnqp_weights_and_kkt(G, 1.0, mode=mode)
        return 1.0, w, {
            "reason": "K==3_default_lam1",
            "kkt_primal_viol": kkt["primal_viol"],
            "kkt_dual_viol": kkt["dual_viol"],
            "kkt_comp_slack": kkt["comp_slack"],
        }

    scores = {}
    best_lam = lam_grid[0]
    best_score = -1e9
    max_dual_all = 0.0
    max_comp_all = 0.0
    for lam in lam_grid:
        rs = []
        for h in range(K):
            idx = [i for i in range(K) if i != h]
            G_in = G[np.ix_(idx, idx)]
            g_col = G[idx, h]
            al, _, kkt_h = nnqp_weights_and_kkt(G_in, lam, mode=mode)
            max_dual_all = max(max_dual_all, kkt_h["dual_viol"])
            max_comp_all = max(max_comp_all, kkt_h["comp_slack"])
            num = float(al @ g_col)
            den = float(np.sqrt(max(float(al @ G_in @ al), 1e-15)))
            rs.append(num / den)
        sc = float(np.mean(rs))
        scores[str(lam)] = round(sc, 6)
        if sc > best_score + 1e-12:
            best_score = sc
            best_lam = lam
    w_full, _, kkt_full = nnqp_weights_and_kkt(G, best_lam, mode=mode)
    return float(best_lam), w_full, {
        "loocv_scores": scores,
        "best_loocv_r": round(best_score, 6),
        "kkt_primal_viol": kkt_full["primal_viol"],
        "kkt_dual_viol": max(max_dual_all, kkt_full["dual_viol"]),
        "kkt_comp_slack": max(max_comp_all, kkt_full["comp_slack"]),
    }


def fit_unified_gls(W_tr: np.ndarray, C_reg: np.ndarray, mode: str = "offdiag",
                    lam_grid: tuple[float, ...] = LAMBDA_GRID) -> dict:
    """Fit Unified-PerturbGLS (Exact NNQP) strictly from training weights W_tr
    (already H_B- or H_1-projected) and unlabeled perturbation covariance C_reg."""
    W = np.atleast_2d(np.asarray(W_tr, dtype=np.float64))
    CW = C_reg @ W.T
    cn = np.sqrt(np.maximum(np.sum(W.T * CW, axis=0), 1e-18))
    W_c = W / cn[:, None]
    G = (W_c @ C_reg) @ W_c.T
    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 1.0)
    th = compute_theta(G, mode=mode)
    best_lam, alpha, cv_info = select_lambda_loocv_gram(G, mode=mode, lam_grid=lam_grid)
    w_cons = alpha @ W_c
    return {
        "w_cons": w_cons,
        "alpha": alpha,
        "theta": th,
        "best_lambda": best_lam,
        "G": G,
        "W_c": W_c,
        "c_norms": cn,
        "cv_info": cv_info,
        "kkt_max_dual_viol": cv_info["kkt_dual_viol"],
        "kkt_max_comp_slack": cv_info["kkt_comp_slack"],
    }


def blup_weights_clipped_v16(G: np.ndarray, lam: float, mode: str = "offdiag") -> np.ndarray:
    """Historical V16 post-hoc clipped heuristic max(0, (G + lam I)^{-1} theta) for exact comparison."""
    K = G.shape[0]
    if K <= 2:
        return np.ones(K, dtype=np.float64) / max(K, 1)
    th = compute_theta(G, mode=mode)
    if float(np.max(th)) <= 1e-12:
        return np.ones(K, dtype=np.float64) / K
    A_sys = 0.5 * (G + G.T) + float(lam) * np.eye(K, dtype=np.float64)
    w = np.maximum(0.0, np.linalg.solve(A_sys, th))
    s = float(w.sum())
    return (w / s) if s > 1e-12 else (np.ones(K, dtype=np.float64) / K)
