#!/usr/bin/env python3
"""Shared helpers for ProB v12 experiments (reads only v12 outputs + v11 frozen assets)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v11"))
import v11_common as C

V12 = ROOT / "04_results/tables/v12"
SIG_NPZ = V12 / "v12_signatures.npz"
AUDIT_JSON = V12 / "v12_signatures_audit.json"
SEED = 20261223

PLATFORM_GROUP = {
    "Zhu_OneK1K": "scRNA-seq", "GSE78840": "microarray", "SoundLife": "scRNA-seq",
    "CIMA_CD4": "scRNA-seq", "AIDA": "scRNA-seq", "Lupus_HC": "scRNA-seq",
    "GSE56033": "microarray", "GSE56580": "microarray", "GSE131407": "microarray",
    "ImmuNexUT": "bulk RNA-seq", "GSE214546": "scRNA-seq", "GSE78840_unif": "microarray",
}
ANCESTRY = {
    "Zhu_OneK1K": "European", "GSE78840": "European", "SoundLife": "Mixed",
    "CIMA_CD4": "Asian", "AIDA": "Asian", "Lupus_HC": "European",
    "GSE56033": "Mixed", "GSE56580": "Mixed", "GSE131407": "European",
    "ImmuNexUT": "Asian", "GSE214546": "Mixed", "GSE78840_unif": "European",
}
PLATFORM_LABEL = {
    "Zhu_OneK1K": "published (scRNA)", "GSE78840": "microarray",
    "SoundLife": "published (scRNA)", "CIMA_CD4": "published (scRNA)",
    "AIDA": "scRNA-seq", "Lupus_HC": "scRNA-seq", "GSE56033": "microarray",
    "GSE56580": "microarray", "GSE131407": "microarray",
    "ImmuNexUT": "bulk RNA-seq", "GSE214546": "scRNA-seq",
    "GSE78840_unif": "microarray",
}


def load_v12():
    z = np.load(SIG_NPZ, allow_pickle=True)
    audit = json.loads(AUDIT_JSON.read_text())
    return z, audit


def get_weights(z, variant):
    """Return (order, W0, W1, Wbeta0, Wbeta1) for variant 'unif' or 'mix'."""
    if variant == "unif":
        order = [str(x) for x in z["unif_order"]] if "unif_order" in z else None
    else:
        order = None
    # order stored in audit; pass separately
    W0 = np.asarray(z[f"W_{variant}_C0"], float)
    W1 = np.asarray(z[f"W_{variant}_C1"], float)
    Wb0 = np.asarray(z[f"W_{variant}_beta_C0"], float)
    Wb1 = np.asarray(z[f"W_{variant}_beta_C1"], float)
    return W0, W1, Wb0, Wb1


def unit_rows(W):
    W = np.atleast_2d(np.asarray(W, float))
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def zscore(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / max(v.std(), 1e-12)


def rho_mat(S):
    S = np.asarray(S, float)
    R = np.stack([rankdata(S[:, j]) for j in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def pair_indices(K):
    iu = np.triu_indices(K, 1)
    return list(zip(iu[0].tolist(), iu[1].tolist()))


def arcsin_pred(Cov, W):
    WCW = W @ Cov @ W.T
    d = np.sqrt(np.diag(WCW))
    P = np.clip(WCW / np.outer(d, d), -1.0, 1.0)
    return (6.0 / np.pi) * np.arcsin(P / 2.0)


def rank_std(S):
    S = np.asarray(S, float)
    n = S.shape[0]
    Z = np.empty_like(S)
    sd = np.sqrt((n ** 2 - 1) / 12.0)
    for j in range(S.shape[1]):
        Z[:, j] = (rankdata(S[:, j]) - (n + 1) / 2.0) / sd
    return Z


def gtheory_mom(Z):
    """One-way random-effects G-theory for K cohorts (columns) x targets (rows).
    Returns sigma2_T, sigma2_TC (=sigma2_cohort x target + residual), sigma2_E=0 for one signature/cohort."""
    Z = np.asarray(Z, float)
    n, K = Z.shape
    ybar_t = Z.mean(1)
    grand = Z.mean()
    SS_T = K * np.sum((ybar_t - grand) ** 2)
    MS_T = SS_T / max(n - 1, 1)
    SS_TC = np.sum((Z - ybar_t[:, None]) ** 2)
    MS_TC = SS_TC / max(n * (K - 1), 1)
    s2_TC = max(MS_TC, 0.0)
    s2_T = max((MS_T - MS_TC) / K, 0.0)
    return float(s2_T), float(s2_TC), 0.0


def dstudy(s2T, s2TC, s2E, k):
    if s2T <= 0:
        return 0.0
    return float(s2T / (s2T + (s2TC + s2E) / max(k, 1)))


def kstar(s2T, s2TC, s2E, target):
    if s2T <= 0:
        return None
    c = s2TC + s2E
    return int(np.ceil(c * (target / (1 - target)) / s2T - 1e-9))


def q_from_basis(B):
    B = np.atleast_2d(np.asarray(B, float))
    Bc = B - B.mean(axis=1, keepdims=True)
    Q, _ = np.linalg.qr(Bc.T)
    return Q.T


def multi_basis_from_signatures(W, topn=200):
    sets = []
    for w in np.atleast_2d(W):
        up = np.argsort(-w)[:topn]
        dn = np.argsort(w)[:topn]
        sets.append(set(up.tolist())); sets.append(set(dn.tolist()))
    return C.make_basis(sets, W.shape[1])


def shrink_vec(w, Q, alpha):
    w = np.asarray(w, float)
    p = Q.T @ (Q @ w)
    v = (1.0 - alpha) * w + alpha * p
    return v / max(np.linalg.norm(v), 1e-12)


def soft_multimod_weights(W_train, alpha):
    B = multi_basis_from_signatures(W_train, 200)
    Q = q_from_basis(B)
    w = np.mean(W_train, 0); w = w / max(np.linalg.norm(w), 1e-12)
    return shrink_vec(w, Q, alpha), Q


def auto_alpha(W_train, A, W_all_for_truth=None):
    """Nested leave-one-train-cohort-out CV over alpha for soft multimodule shrink."""
    K = len(W_train)
    alphas = [0.3, 0.5, 0.7, 1.0]
    curves = {a: [] for a in alphas}
    if K < 2:
        return 0.5, curves
    for h in range(K):
        inner = np.delete(W_train, h, axis=0)
        w_in = np.mean(inner, 0); w_in = w_in / max(np.linalg.norm(w_in), 1e-12)
        B = multi_basis_from_signatures(inner, 200)
        Q = q_from_basis(B)
        base = A @ w_in
        truth = A @ W_train[h]
        for a in alphas:
            pred = (1 - a) * base + a * (A @ (Q.T @ (Q @ w_in)))
            curves[a].append(float(spearmanr(pred, truth).statistic))
    stats = {a: float(np.mean(curves[a])) for a in alphas}
    best = max(alphas, key=lambda a: (stats[a], -abs(a - 0.5)))
    return best, {str(a): round(float(v), 4) for a, v in stats.items()}


def ridge_operator(W_train, mode="tail", A=None, r_grid=None):
    """Fit SVD soft-ridge operator on W_train (K x G), return params and apply(W_new)."""
    M = unit_rows(W_train)
    K = M.shape[0]
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    s2 = s ** 2
    cv_scores = {}
    if mode == "gd":
        m, n = M.shape
        beta = min(m, n) / max(m, n)
        omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
        tau = float(omega * np.median(s))
        r = int(np.sum(s > tau))
        r = max(1, min(r, K))
        sigma_noise2 = tau ** 2
        lam = np.maximum(0.0, 1.0 - (tau ** 2) / np.maximum(s2[:r], 1e-18))
        Vdir = Vt[:r]
    else:
        tail = max(1, int(np.ceil(0.25 * len(s))))
        sigma_noise2 = float(np.mean(s2[-tail:]))
        if r_grid is None:
            r_grid = list(range(1, max(2, K)))
        if A is not None and K >= 3:
            scores = {}
            for r in r_grid:
                r = min(r, K - 1)
                vals = []
                for h in range(K):
                    inner = np.delete(M, h, axis=0)
                    Ui, si, Vti = np.linalg.svd(inner, full_matrices=False)
                    rr = min(r, len(si))
                    Vd = Vti[:rr]
                    lam_i = np.maximum(0.0, 1.0 - sigma_noise2 / np.maximum(si[:rr] ** 2, 1e-18))
                    tws = []
                    for w in inner:
                        u = Vd @ w
                        tws.append((Vd.T @ (lam_i * u)) / max(np.linalg.norm(Vd.T @ (lam_i * u)), 1e-12))
                    wc = unit_rows(np.mean(tws, axis=0)[None, :])[0]
                    vals.append(float(spearmanr(A @ wc, A @ M[h]).statistic))
                scores[r] = float(np.mean(vals))
            r = max(scores, key=scores.get)
            r = max(1, min(r, K))
            cv_scores = {str(k): round(v, 4) for k, v in scores.items()}
        else:
            r = max(1, min(K - 1, int(np.sum(s2 > 2 * sigma_noise2))))
            cv_scores = {}
        lam = np.maximum(0.0, 1.0 - sigma_noise2 / np.maximum(s2[:r], 1e-18))
        Vdir = Vt[:r]

    def apply(W_new):
        W_new = np.atleast_2d(np.asarray(W_new, float))
        out = []
        for w in W_new:
            u = Vdir @ w
            tw = Vdir.T @ (lam * u)
            out.append(tw / max(np.linalg.norm(tw), 1e-12))
        return np.stack(out)

    params = dict(mode=mode, r=int(r), sigma_noise2=round(float(sigma_noise2), 6),
                  lam=[round(float(x), 4) for x in lam],
                  singular_values=[round(float(x), 4) for x in s],
                  cv_scores=cv_scores)
    return apply, params


def load_reliability(audit, order):
    vals = []
    for k in order:
        a = audit["cohorts"].get(k, {})
        rh = a.get("r_donor_half")
        if isinstance(rh, dict) and rh.get("spearman_mean") is not None:
            vals.append(float(rh["spearman_mean"]))
        else:
            vals.append(None)
    arr = np.array([np.nan if v is None else v for v in vals], float)
    med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.2
    fill = np.where(np.isfinite(arr), arr, med)
    return fill, med, vals


def cohort_score_matrix(A, W):
    return A @ W.T


def consensus_scores(A, W, method="c1", rel=None):
    """Return consensus score vector (n targets) for a set of signature rows."""
    W = np.atleast_2d(np.asarray(W, float))
    S = A @ W.T
    if method == "c0":
        return zscore(S).mean(1)
    if method == "c1":
        return zscore(S).mean(1)
    if method == "rel":
        w = np.maximum(np.asarray(rel, float), 0.01)
        w = w / w.sum()
        Z = np.stack([zscore(S[:, j]) for j in range(S.shape[1])], 1)
        return Z @ w
    raise ValueError(method)


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))
