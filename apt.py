#!/usr/bin/env python3
"""apt - age-program perturbation-transfer toolkit (v0.6.0).

Reference implementation of the response-metric projection and consensus framework described in
"Unified response-metric factor consensus and oblique deconfounding for cross-cohort T-cell
age-program perturbation scoring" (ISMB/ECCB 2027).

Subcommands (plain .npy/.npz/.csv files; see README):

  fit-ols      build a donor-level OLS age-effect signature (age10 + sex [+ batch]) from expression + metadata
  ctrl-bin     B-bin expression-stratified shift-invariance projection (H_B; B=1 is 1-DoF C1, B=25 default)
  c-oblique    FWL response-metric oblique deconfounding (exact zero score-space nuisance correlation vs Euclidean)
  perturb-gls  Theorem 1 Unified-PerturbGLS (Exact strictly convex NNQP ridge-BLUP, offdiag / comm, zero switch)
  matrix       per-source Spearman matrix between signed effect matrices (targets x genes)
  null         gene-permutation null for the cross-source mean Spearman
  arcsin       covariance -> Spearman prediction  E[rho] ~ (6/pi) arcsin(r/2),  r = w_i'Cw_j / sqrt(...)
  module       module-basis projection of signatures and its predicted/observed agreement
  audit        per-signature diagnostics (sum w, positive share, u1 energy, row-mean rho),
               raw (C0) vs gene-centred (C1) agreement, N_eff, weight effective rank;
               with --modules: strict P vs zero-mean P_perp and a gene-permutation projection null
  eb           empirical-Bayes consensus weights across sources with source-noise variance
               estimators (split-half target instability, leave-one-cohort-out residual, gene subsampling)
  reliability  fold-mean target-sampling reliability (arithmetic fold mean + outer Fisher-z)
  envelope     simulation of the design envelope (observed vs true agreement)
  selftest     built-in toy check (no external data needed)

Centering (--center {none,weights,rows}, default none) is available for matrix, null, arcsin,
module, reliability and eb:
  none     use the inputs as given
  weights  subtract each weight vector's gene mean and L2-normalise (C1)
  rows     subtract each target row's gene mean from the effect matrix

Python >= 3.9; dependencies: numpy>=1.22, scipy>=1.8, pandas>=1.5.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import perturb_gls as pg
import unified_gls_nnqp as ug

__version__ = "0.6.0"
ARCS = 6.0 / np.pi
USAGE = __doc__


def load_matrix(path, gene_ids=None, target_ids=None):
    """Load an effect matrix (targets x genes). Accepts .npy, .npz (key E or first array), .csv/.tsv."""
    p = str(path).lower()
    if p.endswith(".npy"):
        E = np.load(path).astype(float)
    elif p.endswith(".npz"):
        z = np.load(path, allow_pickle=True)
        key = "E" if "E" in z.files else z.files[0]
        E = np.asarray(z[key], dtype=float)
        if gene_ids is None and "genes" in z.files:
            gene_ids = [str(x) for x in z["genes"]]
        if target_ids is None and "targets" in z.files:
            target_ids = [str(x) for x in z["targets"]]
    else:
        import pandas as pd
        d = pd.read_csv(path, sep=None, engine="python", index_col=0)
        E = d.to_numpy(float)
        if gene_ids is None:
            gene_ids = [str(x) for x in d.columns]
        if target_ids is None:
            target_ids = [str(x) for x in d.index]
    return E, gene_ids, target_ids


def load_weights(path, gene_ids):
    """Load a (sources x genes) weight matrix; aligns columns to gene_ids when gene names are stored."""
    p = str(path).lower()
    if p.endswith(".npz"):
        z = np.load(path, allow_pickle=True)
        keys = [k for k in z.files if k not in ("genes", "names")]
        W = np.column_stack([np.asarray(z[k], dtype=float) for k in keys])
        names = [str(x) for x in z["names"]] if "names" in z.files else list(keys)
        if gene_ids is not None and "genes" in z.files:
            gi = {g: i for i, g in enumerate([str(x) for x in z["genes"]])}
            idx = np.array([gi.get(g, -1) for g in gene_ids])
            W2 = np.zeros((len(gene_ids), W.shape[1]))
            ok = idx >= 0
            W2[ok] = W[idx[ok]]
            W = W2
        return W.T, names
    if p.endswith(".npy"):
        W = np.load(path).astype(float)
        if W.shape[0] == len(gene_ids):
            W = W.T
        return W, [f"source{i}" for i in range(W.shape[0])]
    import pandas as pd
    d = pd.read_csv(path, sep=None, engine="python", index_col=0)
    if gene_ids is not None:
        d = d.reindex(index=gene_ids).fillna(0.0)
    return d.to_numpy(float).T, [str(x) for x in d.columns]


def unit_rows(W):
    W = np.atleast_2d(np.asarray(W, dtype=float))
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def center_weights(W):
    W = np.atleast_2d(np.asarray(W, dtype=float))
    return W - W.mean(axis=1, keepdims=True)


def apply_center(E, W, center="none"):
    """Apply the --center option; returns (E, W)."""
    E = np.asarray(E, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    if center == "weights":
        W = unit_rows(center_weights(W))
    elif center == "rows":
        E = E - E.mean(axis=1, keepdims=True)
    elif center != "none":
        raise ValueError(center)
    return E, W


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def upper_mean(M):
    iu = np.triu_indices(M.shape[0], 1)
    return float(M[iu].mean())


def module_basis(genes, path, module_col="module", gene_col="gene"):
    import pandas as pd
    md = pd.read_csv(path)
    gi = {g: i for i, g in enumerate(genes)}
    mods = sorted(md[module_col].astype(str).unique())
    B = np.zeros((len(mods), len(genes)))
    for i, mn in enumerate(mods):
        ii = sorted({gi[x] for x in md.loc[md[module_col].astype(str) == mn, gene_col].astype(str) if x in gi})
        if ii:
            B[i, ii] = 1.0 / np.sqrt(len(ii))
    return B, mods


def strict_proj_apply(B, W):
    """Apply the orthogonal module projection to weight rows: returns W @ P with
    P = B^T (B B^T)^+ B.

    Module indicator rows may overlap, so B^T B is a non-orthogonal frame operator;
    the orthogonal projection uses the pseudo-inverse of the module Gram matrix and
    equals Q Q^T for an orthonormal QR basis of B^T.
    """
    B = np.asarray(B, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def perp_basis(B):
    """B_perp = B (I - u1 u1^T): rows of B with the all-ones direction removed."""
    B = np.asarray(B, dtype=float)
    n = B.shape[1]
    u1 = np.ones(n) / np.sqrt(n)
    return B - np.outer(B @ u1, u1)


def strict_proj_apply_perp(B, W):
    """Orthogonal projection onto row(B_perp); satisfies P_perp^2 = P_perp and P_perp 1 = 0."""
    return strict_proj_apply(perp_basis(B), W)


def covariance_params(E):
    """Centre the response matrix A (targets x genes); return A and C = cov(A)."""
    A = E - E.mean(0)
    return A, (A.T @ A) / max(A.shape[0] - 1, 1)


def predicted(W, C):
    """(6/pi) arcsin(r/2) for every ordered pair; r = w_i'Cw_j / sqrt((w_i'Cw_i)(w_j'Cw_j))."""
    WCW = W @ C @ W.T
    d = np.sqrt(np.outer(np.diag(WCW), np.diag(WCW)))
    r = WCW / np.maximum(d, 1e-30)
    return ARCS * np.arcsin(np.clip(r / 2, -1, 1)), r


def ridge_svd(W, r=None):
    """Leakage-free spectral ridge shrinkage of a source weight matrix (sources x genes).

    Forms the SVD of the training-cohort source matrix W = U diag(s) V^T, takes the
    smallest squared singular value as the noise floor sigma2_noise, and shrinks the
    retained components with lambda_k = max(0, 1 - sigma2_noise / s_k^2).  Only the
    training sources enter the SVD; no external label or held-out cohort is used.
    r defaults to all components.  Returns a dict with singular_values, sigma_noise2,
    lam, r, lam_perp (0 by construction) and W_shrunk (sources x genes).
    """
    W = np.atleast_2d(np.asarray(W, dtype=float))
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    s2 = s ** 2
    sigma_noise2 = float(s2[-1]) if s2.size else 0.0
    r = len(s) if r is None else int(max(0, min(int(r), len(s))))
    lam = np.maximum(0.0, 1.0 - sigma_noise2 / np.maximum(s2[:r], 1e-300))
    W_shrunk = (U[:, :r] * (lam * s[:r])) @ Vt[:r]
    return {"singular_values": s.tolist(), "sigma_noise2": sigma_noise2,
            "lam": lam.tolist(), "r": r, "lam_perp": 0.0, "W_shrunk": W_shrunk}


def zscore_cols(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


def neff_from_corr(R):
    ev = np.linalg.eigvalsh(R)[::-1]
    ev = np.maximum(ev, 0)
    p = ev / ev.sum()
    return float(1.0 / np.sum(p ** 2)), float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))


def erank(sv):
    s2 = np.asarray(sv, dtype=float) ** 2
    p = s2 / s2.sum()
    pr = float(1.0 / np.sum(p ** 2))
    ent = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    return pr, ent


def cmd_matrix(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    S = E @ W.T
    R = rho_mat(S)
    iu = np.triu_indices(len(names), 1)
    out = {"sources": names, "center": a.center, "n_targets": int(E.shape[0]), "n_genes": int(E.shape[1]),
           "raw_mean": round(upper_mean(R), 4), "raw_min": round(float(R[iu].min()), 4),
           "raw_max": round(float(R[iu].max()), 4), "raw_matrix": np.round(R, 4).tolist()}
    if a.modules:
        B, mods = module_basis(genes, a.modules, a.module_col, a.gene_col)
        Rm = rho_mat(E @ strict_proj_apply(B, W).T)
        out.update({"n_modules": len(mods), "mod_mean": round(upper_mean(Rm), 4), "mod_matrix": np.round(Rm, 4).tolist()})
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("matrix")}, indent=1))


def cmd_null(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    obs = upper_mean(rho_mat(E @ W.T))
    nG = E.shape[1]
    rng = np.random.default_rng(a.seed)
    nul = np.empty(a.n)
    for i in range(a.n):
        pg = rng.permutation(nG)
        nul[i] = upper_mean(rho_mat(E @ W[:, pg].T))
    p = (1 + (nul >= obs).sum()) / (a.n + 1)
    out = {"center": a.center, "observed": round(obs, 4), "null_mean": round(float(nul.mean()), 4),
           "null_sd": round(float(nul.std()), 4), "null_q95": round(float(np.quantile(nul, 0.95)), 4),
           "p_gene_perm": round(float(p), 4), "n_perm": int(a.n)}
    print(json.dumps(out, indent=1))


def cmd_arcsin(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    _, C = covariance_params(E)
    P, r = predicted(W, C)
    k = len(names)
    P = P[:k, :k]
    obs = rho_mat(E @ W.T)
    iu = np.triu_indices(k, 1)
    out = {"sources": names, "center": a.center, "predicted_mean": round(float(P[iu].mean()), 4),
           "observed_mean": round(float(obs[iu].mean()), 4),
           "pair_r": round(float(np.corrcoef(obs[iu], P[iu])[0, 1]), 4),
           "rmse": round(float(np.sqrt(np.mean((obs[iu] - P[iu]) ** 2))), 4),
           "predicted_matrix": np.round(P, 4).tolist(), "r_matrix": np.round(r[:k, :k], 4).tolist()}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k2: v for k2, v in out.items() if not k2.endswith("matrix")}, indent=1))


def cmd_module(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    B, mods = module_basis(genes, a.modules, a.module_col, a.gene_col)
    Wm = strict_proj_apply(B, W)
    Wp = strict_proj_apply_perp(B, W)
    k = len(names)
    obs = rho_mat(E @ W.T); obsm = rho_mat(E @ Wm.T); obsp = rho_mat(E @ Wp.T)
    _, C = covariance_params(E)
    Pr, _ = predicted(W, C); Pm, _ = predicted(Wm, C); Pp, _ = predicted(Wp, C)
    out = {"sources": names, "center": a.center, "n_modules": len(mods),
           "raw_mean": round(upper_mean(obs[:k, :k]), 4),
           "module_mean": round(upper_mean(obsm[:k, :k]), 4),
           "module_perp_mean": round(upper_mean(obsp[:k, :k]), 4),
           "pred_raw": round(upper_mean(Pr[:k, :k]), 4), "pred_module": round(upper_mean(Pm[:k, :k]), 4),
           "pred_module_perp": round(upper_mean(Pp[:k, :k]), 4),
           "module_matrix": np.round(obsm[:k, :k], 4).tolist(),
           "module_perp_matrix": np.round(obsp[:k, :k], 4).tolist()}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k2: v for k2, v in out.items() if not k2.endswith("matrix")}, indent=1))


def audit_core(E, W, names, modules=None, module_col="module", gene_col="gene", genes=None,
               n_perm=50, seed=1):
    """Core diagnostics for the audit subcommand (also used by tests)."""
    E = np.asarray(E, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    k, G = W.shape
    W0 = unit_rows(W)
    W1 = unit_rows(center_weights(W))
    A = E - E.mean(0)
    rowmean = A.mean(1)
    S0 = E @ W0.T
    S1 = E @ W1.T
    R0 = rho_mat(S0); R1 = rho_mat(S1)
    per = {}
    for i, nm in enumerate(names):
        w = W0[i]
        u1e = float((w.sum() ** 2) / (G * max(float(w @ w), 1e-30)))
        per[nm] = dict(sum_w=round(float(w.sum()), 4), pos_share=round(float((w > 0).mean()), 4),
                       u1_energy_share=round(u1e, 4),
                       rho_rowmean=round(float(spearmanr(S0[:, i], rowmean).statistic), 4),
                       norm=round(float(np.linalg.norm(W[i])), 4))
    n0 = neff_from_corr(R0); n1 = neff_from_corr(R1)
    e0 = erank(np.linalg.svd(W0, compute_uv=False)); e1 = erank(np.linalg.svd(W1, compute_uv=False))
    out = {"sources": list(names), "n_targets": int(E.shape[0]), "n_genes": int(G),
           "per_signature": per,
           "C0": dict(mean15=round(upper_mean(R0), 4), neff_pr=round(n0[0], 3), neff_ent=round(n0[1], 3),
                      weight_erank_pr=round(e0[0], 3), weight_erank_ent=round(e0[1], 3)),
           "C1": dict(mean15=round(upper_mean(R1), 4), neff_pr=round(n1[0], 3), neff_ent=round(n1[1], 3),
                      weight_erank_pr=round(e1[0], 3), weight_erank_ent=round(e1[1], 3)),
           "delta_mean15_C1_minus_C0": round(upper_mean(R1) - upper_mean(R0), 4)}
    if modules is not None:
        B, mods = module_basis(genes, modules, module_col, gene_col)
        Wp = strict_proj_apply(B, W1)
        Wpp = strict_proj_apply_perp(B, W1)
        mp = upper_mean(rho_mat(E @ Wp.T)); mpp = upper_mean(rho_mat(E @ Wpp.T))
        Bpp = perp_basis(B)
        Ppinv = B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B
        Pper = Bpp.T @ np.linalg.pinv(Bpp @ Bpp.T, hermitian=True) @ Bpp
        rng = np.random.default_rng(seed)
        nul = np.empty(n_perm)
        for i in range(n_perm):
            pg = rng.permutation(G)
            nul[i] = upper_mean(rho_mat(E @ strict_proj_apply_perp(B, W1[:, pg]).T))
        out["modules"] = dict(n_modules=len(mods), mean_P=round(mp, 4), mean_Pperp=round(mpp, 4),
                              P_idempotency_err=float(np.abs(Ppinv @ Ppinv - Ppinv).max()),
                              Pperp_idempotency_err=float(np.abs(Pper @ Pper - Pper).max()),
                              Pperp_ones_maxabs=float(np.abs(Pper @ np.ones(G)).max()),
                              perm_null_mean_Pperp=round(float(nul.mean()), 4),
                              perm_null_sd_Pperp=round(float(nul.std()), 4),
                              p_gene_perm=round(float((1 + (nul >= mpp).sum()) / (n_perm + 1)), 4),
                              n_perm=int(n_perm))
    return out


def cmd_audit(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    out = audit_core(E, W, names, modules=a.modules, module_col=a.module_col, gene_col=a.gene_col,
                     genes=genes, n_perm=a.n_perm, seed=a.seed)
    out["center"] = a.center
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


def eb_weights(Z, se2, lam):
    """Empirical-Bayes consensus: linear weights on z-scored source scores.
    g_i = (1 - lam_i) e_i + lam_i * mean_j e_j ;  lam_i = min(lam * se2_i / mean(se2), 1)."""
    k = Z.shape[1]
    li = np.minimum(lam * np.asarray(se2) / np.mean(se2), 1.0)
    G = (1 - li)[:, None] * np.eye(k) + (li / k)[:, None] * np.ones((1, k))
    return Z @ G.T, G


def _consensus_other(Z, i, cohort=None):
    k = Z.shape[1]
    if cohort is None:
        oth = [j for j in range(k) if j != i]
    else:
        ci = cohort[i]
        oth = [j for j in range(k) if cohort[j] != ci]
        if not oth:
            oth = [j for j in range(k) if j != i]
    return Z[:, oth].mean(1)


def se2_split(S, n_splits=100, seed=1):
    """Split-half target instability: 0.5 * mean over splits of (rho_half1 - rho_half2)^2,
    where rho_half is the Spearman of source i with the z-consensus of the other sources."""
    n, k = S.shape
    Z = zscore_cols(S)
    rng = np.random.default_rng(seed)
    acc = np.zeros(k)
    for _ in range(n_splits):
        p = rng.permutation(n)
        h1, h2 = p[: n // 2], p[n // 2:]
        for i in range(k):
            c = _consensus_other(Z, i)
            r1 = spearmanr(S[h1, i], c[h1]).statistic
            r2 = spearmanr(S[h2, i], c[h2]).statistic
            acc[i] += 0.5 * (r1 - r2) ** 2
    return acc / n_splits


def se2_loo(S, cohort=None):
    """Leave-one-cohort-out residual variance in z-score space."""
    Z = zscore_cols(S)
    k = S.shape[1]
    out = np.zeros(k)
    for i in range(k):
        c = _consensus_other(Z, i, cohort)
        out[i] = float(np.mean((Z[:, i] - c) ** 2))
    return out


def se2_gene(E, W, n_sub=200, frac=0.8, seed=1):
    """Gene-subsampling instability: mean over 200 subsamples of 1 - Spearman(subscore, full score)."""
    rng = np.random.default_rng(seed)
    G = E.shape[1]
    m = max(int(frac * G), 2)
    S = E @ W.T
    k = W.shape[0]
    out = np.zeros(k)
    for _ in range(n_sub):
        ix = rng.choice(G, size=m, replace=False)
        Ss = E[:, ix] @ W[:, ix].T
        for i in range(k):
            out[i] += 1.0 - spearmanr(Ss[:, i], S[:, i]).statistic
    return out / n_sub


def cmd_eb(a):
    E, genes, targets = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    S = E @ W.T
    Z = zscore_cols(S)
    cohort = [x.strip() for x in a.cohorts.split(",")] if a.cohorts else None
    if cohort is not None and len(cohort) != len(names):
        raise SystemExit("--cohorts must have one label per source")
    est = {"split": se2_split(S, a.n_splits, a.seed), "loo": se2_loo(S, cohort),
           "gene": se2_gene(E, W, a.n_sub, 0.8, a.seed)}
    se2 = est[a.se2_method]
    ai = coef = None
    if a.anchor:
        import pandas as pd
        ad = pd.read_csv(a.anchor, sep=None, engine="python", index_col=0)
        if targets is None:
            raise SystemExit("anchor needs target ids in the effects file")
        ti = {g: i for i, g in enumerate(targets)}
        col = ad[a.anchor_col].astype(float)
        common = [g for g in col.index.astype(str) if g in ti]
        ai = np.array([ti[g] for g in common]); coef = col.loc[common].to_numpy(float)
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows = []
    for lam in grid:
        sc, G = eb_weights(Z, se2, lam)
        row = {"lam": lam, "weight_matrix": np.round(G, 4).tolist(),
               "cons_vs_sources": [round(float(spearmanr(sc.mean(1), S[:, j]).statistic), 4) for j in range(len(names))]}
        if coef is not None and len(common) >= 5:
            row["anchor_single"] = [round(float(spearmanr(sc[ai, j], coef).statistic), 4) for j in range(len(names))]
            row["anchor_cons"] = round(float(spearmanr(sc.mean(1)[ai], coef).statistic), 4)
        rows.append(row)
    out = {"center": a.center, "se2_method": a.se2_method,
           "se2": {k2: [round(float(x), 6) for x in v] for k2, v in est.items()},
           "se2_used": [round(float(x), 6) for x in se2], "grid": rows}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"se2": out["se2"], "grid": [{k2: v for k2, v in r.items() if k2 != "weight_matrix"} for r in rows]}, indent=1))


def cmd_reliability(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    E, W = apply_center(E, W, a.center)
    S = E @ W.T
    rng = np.random.default_rng(a.seed)
    n = S.shape[0]
    folds = np.array_split(rng.permutation(n), a.splits)
    fold_mean = np.array([upper_mean(rho_mat(S[f])) for f in folds])
    J_bar = float(fold_mean.mean())
    se = float(fold_mean.std(ddof=1) / np.sqrt(a.splits))
    zf = np.arctanh(np.clip(fold_mean, -0.999, 0.999))
    J_outer = float(np.tanh(zf.mean()))
    se_outer = float(se * (1 - J_outer ** 2))
    boot = np.array([upper_mean(rho_mat(S[rng.integers(0, n, n)])) for _ in range(a.n_boot)])
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    out = {"center": a.center, "splits": int(a.splits), "obs_mean": round(upper_mean(rho_mat(S)), 4),
           "J_bar": round(J_bar, 4), "se_bar": round(se, 4), "J_outer_fisher": round(J_outer, 4),
           "se_outer_fisher": round(se_outer, 4), "fold_sd": round(float(fold_mean.std(ddof=1)), 4),
           "boot_ci95": [round(x, 4) for x in ci], "n_boot": int(a.n_boot),
           "mean_in_ci": bool(ci[0] <= J_bar <= ci[1])}
    print(json.dumps(out, indent=1))


def envelope_core(ev, tau, align, rng, ksim=300):
    """Covariance-spectrum simulation: 6 sources with quality tau and shared-direction fraction align; returns noiseless J, population J, and correlation with the latent truth for the raw sum vs the inverse-noise-variance (oracle) combination."""
    evk = np.zeros(ksim)
    m = min(len(ev), ksim)
    evk[:m] = np.maximum(np.asarray(ev)[:m], 0)
    h = rng.normal(0, 1, ksim) * np.sqrt(align)
    Gt = h[None, :] + np.sqrt(1 - align) * rng.normal(0, 1, (6, ksim))
    U = rng.normal(0, 1, (6, ksim))
    Wt = tau[:, None] * Gt + np.sqrt(1 - tau ** 2)[:, None] * U
    iu = np.triu_indices(6, 1)
    vt = (evk[None, :] * Wt ** 2).sum(1)
    r_pop = ((Wt * evk[None, :]) @ Wt.T) / np.sqrt(np.outer(vt, vt))
    J_pop = float((ARCS * np.arcsin(np.clip(r_pop / 2, -1, 1)))[iu].mean())
    at = (evk[None, :] * Gt ** 2).sum(1)
    r_true = ((Gt * evk[None, :]) @ Gt.T) / np.sqrt(np.outer(at, at))
    J_true = float((ARCS * np.arcsin(np.clip(r_true / 2, -1, 1)))[iu].mean())
    th = (Gt * (1.0 / at)[:, None]).sum(0); vt_h = (evk * th ** 2).sum()

    def corr_theta(g):
        return float((g * evk * th).sum() / np.sqrt((evk * g ** 2).sum() * vt_h))
    nvar = (1 - tau ** 2) * at
    w_or = 1.0 / np.maximum(nvar / nvar.mean(), 1e-12)
    return {"J_true": J_true, "J_pop": J_pop, "corr_truth_raw": corr_theta(Gt.sum(0)),
            "corr_truth_oracle": corr_theta((Gt * w_or[:, None]).sum(0))}


def cmd_envelope(a):
    ev = np.load(a.spectrum).astype(float)
    rng = np.random.default_rng(a.seed)
    g = collections.defaultdict(list)
    for tau0 in [0.30, 0.50, 0.70, 0.85]:
        for align in [0.0, 0.6, 1.0]:
            for _ in range(a.n_rep):
                tau = np.full(6, tau0)
                r = envelope_core(ev, tau, align, rng)
                r.update({"tau0": tau0, "align": align})
                g[(tau0, align)].append(r)
    keys = ["J_true", "J_pop", "corr_truth_raw", "corr_truth_oracle"]
    agg = {f"tau{tau0}_align{align}": {k: round(float(np.mean([x[k] for x in rr])), 4) for k in keys} for (tau0, align), rr in g.items()}
    print(json.dumps(agg, indent=1))


def fit_ols_signature(expr_mat, ages, sex=None, batch=None, is_counts=False):
    """Donor-level OLS aging signature: Y ~ 1 + age10 (+ sex + batch), returning age10 t-statistics."""
    Y = np.asarray(expr_mat, dtype=np.float64)
    if is_counts:
        lib = np.maximum(Y.sum(axis=1, keepdims=True), 1.0)
        Y = np.log2(Y / lib * 1e6 + 1.0)
    ages = np.asarray(ages, dtype=np.float64)
    keep = np.isfinite(ages)
    Y = Y[keep]
    age10 = (ages[keep] - ages[keep].mean()) / 10.0
    n, G = Y.shape
    fin = np.isfinite(Y)
    good_g = (fin.mean(axis=0) >= 0.80) & (np.nanstd(Y, axis=0) > 1e-8)
    col_med = np.nanmedian(Y, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    inds = np.where(~fin)
    if len(inds[0]) > 0:
        Y = Y.copy()
        Y[inds] = np.take(col_med, inds[1])
    cols = [np.ones(n), age10]
    covs_used = ["age10"]
    if sex is not None:
        sx = pd.Categorical(pd.Series(np.asarray(sex)[keep]).astype(str)).codes.astype(float)
        if np.std(sx) > 1e-8:
            cols.append((sx - sx.mean()) / sx.std())
            covs_used.append("sex")
    if batch is not None:
        b = pd.Series(np.asarray(batch)[keep]).astype(str)
        if 2 <= b.nunique() <= max(2, n // 4):
            dum = pd.get_dummies(b, drop_first=True, dtype=float)
            cols.extend([dum[c].to_numpy(float) for c in dum.columns])
            covs_used.append(f"batch({b.nunique()})")
    X = np.column_stack(cols)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        X = np.column_stack([np.ones(n), age10])
        covs_used = ["age10"]
    df = max(n - np.linalg.matrix_rank(X), 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ (X.T @ Y)
    resid = Y - X @ B
    s2 = np.sum(resid ** 2, axis=0) / df
    se = np.sqrt(np.maximum(s2 * XtX_inv[1, 1], 1e-30))
    tstat = np.where(good_g & (s2 > 1e-30), B[1] / se, 0.0)
    tstat = np.where(np.isfinite(tstat), tstat, 0.0)
    c0 = tstat / max(float(np.linalg.norm(tstat)), 1e-12)
    tc = tstat - tstat.mean()
    c1 = tc / max(float(np.linalg.norm(tc)), 1e-12)
    return {
        "tstat": tstat, "w_c0": c0, "w_c1": c1, "n_donors": int(n),
        "n_genes": int(G), "n_good_genes": int(good_g.sum()),
        "sum_w_c0": round(float(c0.sum()), 4), "covariates": covs_used,
    }


def ctrl_bin_matrix(E, expr_axis=None, n_bins=25):
    """B-bin expression-stratified shift-invariance projection H_B (B=1 equals 1-DoF C1)."""
    E = np.asarray(E, dtype=np.float64)
    n_t, G = E.shape
    B = int(max(1, min(n_bins, G)))
    if B == 1:
        return E - E.mean(axis=1, keepdims=True)
    if expr_axis is None:
        expr_axis = np.mean(np.abs(E), axis=0)
    expr_axis = np.asarray(expr_axis, dtype=np.float64)
    bins = pd.qcut(pd.Series(expr_axis).rank(method="first"), B, labels=False).to_numpy()
    E_out = E.copy()
    for b in range(B):
        m = bins == b
        if np.any(m):
            E_out[:, m] -= E[:, m].mean(axis=1, keepdims=True)
    return E_out


def perturb_gls_decorr_weights(G, lam=1.0, gate=0.05):
    """Noise-gated decorrelating GLS weights (G + lam I)^{-1} 1 for multi-factor panels."""
    K = G.shape[0]
    if K <= 2:
        return np.full(K, 1.0 / K, dtype=np.float64)
    mo = (G.sum(axis=1) - 1.0) / (K - 1.0)
    act = mo > gate
    if act.sum() < 2:
        return np.full(K, 1.0 / K, dtype=np.float64)
    Gs = G[np.ix_(act, act)]
    ws = np.linalg.solve(Gs + lam * np.eye(Gs.shape[0]), np.ones(Gs.shape[0]))
    ws = np.maximum(ws, 0.0)
    w = np.zeros(K, dtype=np.float64)
    w[act] = ws
    return w / w.sum() if w.sum() > 1e-12 else np.full(K, 1.0 / K, dtype=np.float64)


def cmd_fit_ols(a):
    df_e = pd.read_csv(a.expression, index_col=0)
    df_m = pd.read_csv(a.metadata)
    if a.id_col in df_m.columns:
        df_m = df_m.set_index(df_m[a.id_col].astype(str))
    else:
        df_m = df_m.set_index(df_m.iloc[:, 0].astype(str))
    common = [str(i) for i in df_e.index if str(i) in df_m.index]
    if len(common) < 4:
        raise SystemExit(f"Too few matched donors between expression and metadata: {len(common)}")
    df_e.index = df_e.index.astype(str)
    X_mat = df_e.loc[common].to_numpy(dtype=np.float64)
    sub_m = df_m.loc[common]
    ages = pd.to_numeric(sub_m[a.age_col], errors="coerce").to_numpy(dtype=np.float64)
    sex = sub_m[a.sex_col].to_numpy() if (a.sex_col and a.sex_col in sub_m.columns) else None
    batch = sub_m[a.batch_col].to_numpy() if (a.batch_col and a.batch_col in sub_m.columns) else None
    res = fit_ols_signature(X_mat, ages, sex=sex, batch=batch, is_counts=a.counts)
    genes = np.array([str(g) for g in df_e.columns])
    if a.out:
        if a.out.endswith(".npz"):
            np.savez_compressed(a.out, W=res["w_c0"][:, None], W_c1=res["w_c1"][:, None],
                                tstat=res["tstat"][:, None], genes=genes, names=np.array([a.name]))
        else:
            pd.DataFrame({"gene": genes, a.name: res["tstat"]}).to_csv(a.out, index=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tstat", "w_c0", "w_c1")}, indent=1))


def cmd_ctrl_bin(a):
    E, genes, targets = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    W1 = center_weights(W)
    expr_axis = None
    if a.expr_axis:
        df_ax = pd.read_csv(a.expr_axis)
        gcol, vcol = df_ax.columns[0], df_ax.columns[1]
        mp = dict(zip(df_ax[gcol].astype(str), pd.to_numeric(df_ax[vcol], errors="coerce")))
        vals = np.array([mp.get(str(g), np.nan) for g in genes], dtype=np.float64)
        med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
        expr_axis = np.where(np.isfinite(vals), vals, med)
    E_b = ctrl_bin_matrix(E, expr_axis=expr_axis, n_bins=a.n_bins)
    S_raw = E @ unit_rows(W).T
    S_c1 = (E - E.mean(axis=1, keepdims=True)) @ W1.T
    S_hb = E_b @ W1.T
    s_cons = zscore_cols(S_hb).mean(axis=1)
    out = {
        "n_bins": int(a.n_bins),
        "n_targets": int(E.shape[0]),
        "n_genes": int(E.shape[1]),
        "mean_rho_C0": round(float(upper_mean(rho_mat(S_raw))), 4),
        "mean_rho_C1": round(float(upper_mean(rho_mat(S_c1))), 4),
        "mean_rho_H_B": round(float(upper_mean(rho_mat(S_hb))), 4),
    }
    if a.out:
        np.savez_compressed(a.out, scores=S_hb, consensus=s_cons, targets=targets, names=names)
    print(json.dumps(out, indent=1))


def cmd_c_oblique(a):
    E, genes, targets = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    V_mat, v_names = load_weights(a.nuisance, genes)
    V_cols = V_mat.T  # p x m
    At = pg.row_center_matrix(E)
    C_raw, C_reg = pg.compute_response_cov(E, eps=a.eps)
    W1 = pg.gene_center_rows(W)
    W_euc = pg.euclidean_residualize(W1, V_cols)
    W_c0 = pg.c_oblique_project(W1, C_raw, V_cols, eps=0.0)
    W_creg = pg.c_oblique_project(W1, C_reg, V_cols, eps=0.0)
    S_v = zscore_cols(At @ (V_cols - V_cols.mean(axis=0, keepdims=True)))
    def max_corr(Wm):
        Sw = zscore_cols(At @ Wm.T)
        return float(np.max(np.abs((Sw.T @ S_v) / At.shape[0])))
    out = {
        "n_nuisance": int(V_cols.shape[1]),
        "nuisance_names": [str(x) for x in v_names],
        "eps": float(a.eps),
        "max_abs_score_corr_unresidualized": round(max_corr(W1), 6),
        "max_abs_score_corr_euclidean": round(max_corr(W_euc), 6),
        "max_abs_score_corr_c_oblique_exact": float(f"{max_corr(W_c0):.3e}"),
        "max_abs_score_corr_c_oblique_reg": round(max_corr(W_creg), 6),
        "mean_rho_euclidean": round(float(upper_mean(rho_mat(At @ W_euc.T))), 4),
        "mean_rho_c_oblique": round(float(upper_mean(rho_mat(At @ W_creg.T))), 4),
    }
    if a.out:
        np.savez_compressed(a.out, W=W_creg.T, W_exact=W_c0.T, genes=genes, names=names)
    print(json.dumps(out, indent=1))


def cmd_perturb_gls(a):
    """Theorem 1 Unified-PerturbGLS (Exact strictly convex NNQP ridge-BLUP).
    Applies optional B-bin H_B shift-invariance projection and optional C-Oblique deconfounding,
    then solves argmin_{alpha >= 0} 0.5 alpha^T (G + lam I) alpha - alpha^T theta_hat via
    Cholesky + Lawson-Hanson NNLS with lambda selected by zero-leakage internal LOO-CV on G."""
    E, genes, targets = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    expr_axis = None
    if a.expr_axis:
        ex_df = pd.read_csv(a.expr_axis)
        gcol = ex_df.columns[0]
        vcol = ex_df.columns[1]
        emap = dict(zip(ex_df[gcol].astype(str), pd.to_numeric(ex_df[vcol], errors="coerce")))
        vals = np.array([emap.get(str(g), np.nan) for g in genes], dtype=np.float64)
        med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
        expr_axis = np.where(np.isfinite(vals), vals, med)
    elif a.bins > 1:
        expr_axis = np.mean(np.abs(E), axis=0)

    n_bins = int(a.bins)
    A_proj = ug.hb_project_matrix(E, expr_axis, n_bins=n_bins) if n_bins > 1 else pg.row_center_matrix(E)
    W_proj = ug.hb_project_weights(W, expr_axis, n_bins=n_bins) if n_bins > 1 else pg.gene_center_rows(W)
    _, C_reg = ug.compute_cov_from_projected(A_proj, eps=a.eps)

    V_cols = None
    if a.nuisance:
        V_mat, _ = load_weights(a.nuisance, genes)
        V_cols = V_mat.T
        W_use = pg.c_oblique_project(W_proj, C_reg, V_cols, eps=0.0)
    else:
        W_use = W_proj

    kkt_dual = None
    kkt_comp = None
    if a.mode in ("offdiag", "comm"):
        fit = ug.fit_unified_gls(W_use, C_reg, mode=a.mode)
        alpha = fit["alpha"]
        theta = fit["theta"]
        w_cons = fit["w_cons"]
        best_lam = fit["best_lambda"]
        G = fit["G"]
        kkt_dual = float(fit["kkt_max_dual_viol"])
        kkt_comp = float(fit["kkt_max_comp_slack"])
    else:
        fit = pg.fit_perturbgls(W_use, C_reg, mode=a.mode)
        alpha, theta, w_cons, G = fit["alpha"], fit["theta"], fit["w_C"], fit["G"]
        best_lam = None

    ev = np.linalg.eigvalsh(G)[::-1]
    eta = float(ev[1] / max(ev[0], 1e-12)) if len(ev) >= 2 else 0.0
    scores = A_proj @ w_cons
    out = {
        "version": __version__,
        "solver": "exact_nnqp_cholesky_nnls" if a.mode in ("offdiag", "comm") else a.mode,
        "mode": a.mode,
        "n_bins": n_bins,
        "K": int(W.shape[0]),
        "best_lambda_loocv": best_lam,
        "kkt_max_dual_viol": kkt_dual,
        "kkt_max_comp_slack": kkt_comp,
        "top3_eigenvalues": [round(float(x), 4) for x in ev[:3]],
        "lambda2_over_lambda1": round(eta, 4),
        "theta_reliability": {str(n): round(float(v), 4) for n, v in zip(names, theta)},
        "alpha_weights": {str(n): round(float(v), 4) for n, v in zip(names, alpha)},
    }
    if a.out:
        np.savez_compressed(a.out, consensus=scores, w_C=w_cons, alpha=alpha, theta=theta, targets=targets, genes=genes)
    print(json.dumps(out, indent=1))


def cmd_selftest(a):
    """Toy check: genes in latent factors with a few dominant directions; six noisy signatures."""
    rng = np.random.default_rng(0)
    G, T = 1200, 600
    F = rng.normal(0, 1, (40, G)); F[:5] *= 4.0
    load = rng.normal(0, 1, (T, 40))
    A = load @ F + 0.5 * rng.normal(0, 1, (T, G))
    Wtrue = (rng.normal(0, 1, (6, 40)) * np.r_[np.ones(5) * 3.0, np.ones(35)]) @ F
    W = Wtrue + 0.4 * rng.normal(0, 1, (6, G))
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    _, C = covariance_params(A)
    P, _ = predicted(W, C)
    obs = rho_mat(A @ W.T)
    iu = np.triu_indices(6, 1)
    B = np.zeros((12, G))
    for i in range(12):
        B[i, i * (G // 12):(i + 1) * (G // 12)] = 1.0 / np.sqrt(G // 12)
    Wm = strict_proj_apply(B, W)
    Wp = strict_proj_apply_perp(B, W)
    out = {"obs_mean": round(float(obs[iu].mean()), 4), "pred_mean": round(float(P[iu].mean()), 4),
           "pair_r": round(float(np.corrcoef(obs[iu], P[iu])[0, 1]), 4),
           "mod_mean": round(float(upper_mean(rho_mat(A @ Wm.T))), 4),
           "pred_mod_mean": round(float(upper_mean(predicted(Wm, C)[0])), 4),
           "mod_perp_mean": round(float(upper_mean(rho_mat(A @ Wp.T))), 4),
           "ok": bool(np.corrcoef(obs[iu], P[iu])[0, 1] > 0.9)}
    print(json.dumps(out, indent=1))
    if not out["ok"]:
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="apt", description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cen = dict(choices=["none", "weights", "rows"], default="none",
               help="centering: none (default), weights (C1: subtract gene mean per weight, unit norm), rows (subtract gene mean per target row)")
    p = sub.add_parser("matrix"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--modules"); p.add_argument("--module-col", default="module"); p.add_argument("--gene-col", default="gene"); p.add_argument("--center", **cen); p.add_argument("--out"); p.set_defaults(f=cmd_matrix)
    p = sub.add_parser("null"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--n", type=int, default=200); p.add_argument("--seed", type=int, default=1); p.add_argument("--center", **cen); p.set_defaults(f=cmd_null)
    p = sub.add_parser("arcsin"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--center", **cen); p.add_argument("--out"); p.set_defaults(f=cmd_arcsin)
    p = sub.add_parser("module"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("modules"); p.add_argument("--module-col", default="module"); p.add_argument("--gene-col", default="gene"); p.add_argument("--center", **cen); p.add_argument("--out"); p.set_defaults(f=cmd_module)
    p = sub.add_parser("audit"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--modules"); p.add_argument("--module-col", default="module"); p.add_argument("--gene-col", default="gene"); p.add_argument("--n-perm", type=int, default=50); p.add_argument("--seed", type=int, default=1); p.add_argument("--center", **cen); p.add_argument("--out"); p.set_defaults(f=cmd_audit)
    p = sub.add_parser("eb"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--anchor"); p.add_argument("--anchor-col", default="coef"); p.add_argument("--se2-method", choices=["split", "loo", "gene"], default="split"); p.add_argument("--cohorts", help="comma-separated cohort label per source (for --se2-method loo)"); p.add_argument("--n-splits", type=int, default=100); p.add_argument("--n-sub", type=int, default=200); p.add_argument("--seed", type=int, default=1); p.add_argument("--center", **cen); p.add_argument("--out"); p.set_defaults(f=cmd_eb)
    p = sub.add_parser("reliability"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--splits", type=int, default=24); p.add_argument("--n-boot", type=int, default=1000); p.add_argument("--seed", type=int, default=1); p.add_argument("--center", **cen); p.set_defaults(f=cmd_reliability)
    p = sub.add_parser("envelope"); p.add_argument("spectrum"); p.add_argument("--n-rep", type=int, default=10); p.add_argument("--seed", type=int, default=1); p.set_defaults(f=cmd_envelope)
    p = sub.add_parser("fit-ols"); p.add_argument("expression"); p.add_argument("metadata"); p.add_argument("--id-col", default="donor_id"); p.add_argument("--age-col", default="age"); p.add_argument("--sex-col", default="sex"); p.add_argument("--batch-col"); p.add_argument("--counts", action="store_true"); p.add_argument("--name", default="cohort"); p.add_argument("--out"); p.set_defaults(f=cmd_fit_ols)
    p = sub.add_parser("ctrl-bin"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--expr-axis"); p.add_argument("--n-bins", type=int, default=25); p.add_argument("--out"); p.set_defaults(f=cmd_ctrl_bin)
    p = sub.add_parser("c-oblique"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("nuisance"); p.add_argument("--eps", type=float, default=1e-4); p.add_argument("--out"); p.set_defaults(f=cmd_c_oblique)
    p = sub.add_parser("perturb-gls"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--mode", choices=["offdiag", "comm", "fa", "closed", "cv", "soft"], default="offdiag"); p.add_argument("--bins", type=int, default=25); p.add_argument("--expr-axis"); p.add_argument("--nuisance"); p.add_argument("--eps", type=float, default=1e-4); p.add_argument("--out"); p.set_defaults(f=cmd_perturb_gls)
    p = sub.add_parser("selftest"); p.set_defaults(f=cmd_selftest)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
