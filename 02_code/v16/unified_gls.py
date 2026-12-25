#!/usr/bin/env python3
"""Unified Multi-Factor Response-Metric BLUP (Unified-PerturbGLS).

Single closed-form consensus estimator unifying:
  1) B-bin expression-stratified shift-invariance projection H_B (B=25; B=1 recovers H_1)
  2) Response-metric unit-norm cross-platform standardization w_tilde = w_B / ||w_B||_C
  3) Training response Gram matrix G = W_tilde C W_tilde^T
  4) Unified Cauchy-Schwarz / ridge-BLUP optimal weights (zero eta* switch!):
       alpha*_lambda propto max(0, (G + lambda I_K)^{-1} theta_hat)
     with lambda selected strictly via internal analytic LOO-CV on training G
     over {0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 1e6}.

Two strictly unsupervised reliability vectors theta_hat (computed purely from training G):
  - UGLS_OffDiag: theta_k = max(0, (1/(K-1)) sum_{j!=k} G_{kj})
  - UGLS_Comm:    theta_k = sqrt(max(0, sum_{j: lam_j > 1} (lam_j - 1) v_{kj}^2))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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


def blup_weights_fixed_lambda(G: np.ndarray, lam: float, mode: str = "offdiag",
                              zero_gate_theta: bool = False) -> np.ndarray:
    """Single closed-form Cauchy-Schwarz / ridge-BLUP weights:
       alpha*_lam propto max(0, (G + lam I)^{-1} theta_hat)."""
    K = G.shape[0]
    if K <= 2:
        return np.ones(K, dtype=np.float64) / max(K, 1)
    th = compute_theta(G, mode=mode)
    if float(np.max(th)) <= 1e-12:
        return np.ones(K, dtype=np.float64) / K
    A_sys = 0.5 * (G + G.T) + float(lam) * np.eye(K, dtype=np.float64)
    raw = np.linalg.solve(A_sys, th)
    w = np.maximum(0.0, raw)
    if zero_gate_theta:
        w = np.where(th > 0.0, w, 0.0)
    s = float(w.sum())
    if s <= 1e-12:
        return np.ones(K, dtype=np.float64) / K
    return w / s


def select_lambda_loocv_gram(G: np.ndarray, mode: str = "offdiag",
                             lam_grid: tuple[float, ...] = LAMBDA_GRID,
                             zero_gate_theta: bool = False) -> tuple[float, np.ndarray, dict]:
    """Strictly zero-leakage analytic LOO-CV on training K x K Gram matrix G.

    For each held-out training cohort h in {0..K-1}:
      1. Fit alpha^{(-h)}_lam strictly on G_{-h, -h} (never seeing h).
      2. Compute exact C-metric cosine correlation between consensus sum_{i!=h} alpha_i w_i
         and held-out training cohort w_h:
           r^{(-h)} = (alpha^T G_{-h, h}) / sqrt(alpha^T G_{-h, -h} alpha).
    Choose lam maximizing mean_h r^{(-h)}. At K <= 2, analytically returns equal weights.
    At K == 3, internal folds have size 2 (all equal by symmetry), so returns lam = 1.0.
    """
    K = G.shape[0]
    if K <= 2:
        return float("inf"), np.ones(K, dtype=np.float64) / max(K, 1), {"reason": "K<=2_equal"}
    if K == 3:
        w = blup_weights_fixed_lambda(G, 1.0, mode=mode, zero_gate_theta=zero_gate_theta)
        return 1.0, w, {"reason": "K==3_default_lam1"}

    scores = {}
    best_lam = lam_grid[0]
    best_score = -1e9
    for lam in lam_grid:
        rs = []
        for h in range(K):
            idx = [i for i in range(K) if i != h]
            G_in = G[np.ix_(idx, idx)]
            g_col = G[idx, h]
            al = blup_weights_fixed_lambda(G_in, lam, mode=mode, zero_gate_theta=zero_gate_theta)
            num = float(al @ g_col)
            den = float(np.sqrt(max(float(al @ G_in @ al), 1e-15)))
            rs.append(num / den)
        sc = float(np.mean(rs))
        scores[str(lam)] = round(sc, 6)
        if sc > best_score + 1e-12:
            best_score = sc
            best_lam = lam
    w_full = blup_weights_fixed_lambda(G, best_lam, mode=mode, zero_gate_theta=zero_gate_theta)
    return float(best_lam), w_full, {"loocv_scores": scores, "best_loocv_r": round(best_score, 6)}


def fit_unified_gls(W_tr: np.ndarray, C_reg: np.ndarray, mode: str = "offdiag",
                    lam_grid: tuple[float, ...] = LAMBDA_GRID,
                    zero_gate_theta: bool = False) -> dict:
    """Fit Unified-PerturbGLS strictly from training weights W_tr (already H_B- or H_1-projected)
    and unlabeled perturbation covariance C_reg."""
    W = np.atleast_2d(np.asarray(W_tr, dtype=np.float64))
    CW = C_reg @ W.T
    cn = np.sqrt(np.maximum(np.sum(W.T * CW, axis=0), 1e-18))
    W_c = W / cn[:, None]
    G = (W_c @ C_reg) @ W_c.T
    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 1.0)
    th = compute_theta(G, mode=mode)
    best_lam, alpha, cv_info = select_lambda_loocv_gram(
        G, mode=mode, lam_grid=lam_grid, zero_gate_theta=zero_gate_theta
    )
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
    }
