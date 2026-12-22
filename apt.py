#!/usr/bin/env python3
"""apt - age-program perturbation-transfer toolkit.

Reference implementation of the evaluation protocol described in the companion paper
"Reproducibility and transferability of age-program perturbation scores across molecular
signatures and experimental platforms".

Subcommands (plain .npy/.npz/.csv files; see README):

  matrix       per-source Spearman matrix between signed effect matrices (targets x genes)
  null         gene-permutation null for the cross-source mean Spearman
  arcsin       covariance -> Spearman prediction  E[rho] ~ (6/pi) arcsin(r/2),  r = w_i'Cw_j / sqrt(...)
  module       module-basis projection of signatures and its predicted/observed agreement
  eb           empirical-Bayes consensus weights across sources (shrinkage toward the plain z-mean)
  reliability  Wald / Fisher-z target-sampling reliability of the cross-source mean
  envelope     simulation of the design envelope (observed vs true agreement)
  selftest     built-in toy check (no external data needed)

Python >= 3.9; numpy, scipy.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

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


def cmd_matrix(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    S = E @ W.T
    R = rho_mat(S)
    iu = np.triu_indices(len(names), 1)
    out = {"sources": names, "n_targets": int(E.shape[0]), "n_genes": int(E.shape[1]),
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
    obs = upper_mean(rho_mat(E @ W.T))
    nG = E.shape[1]
    rng = np.random.default_rng(a.seed)
    nul = np.empty(a.n)
    for i in range(a.n):
        pg = rng.permutation(nG)
        nul[i] = upper_mean(rho_mat(E @ W[:, pg].T))
    p = (1 + (nul >= obs).sum()) / (a.n + 1)
    out = {"observed": round(obs, 4), "null_mean": round(float(nul.mean()), 4), "null_sd": round(float(nul.std()), 4),
           "null_q95": round(float(np.quantile(nul, 0.95)), 4), "p_gene_perm": round(float(p), 4), "n_perm": int(a.n)}
    print(json.dumps(out, indent=1))


def cmd_arcsin(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    _, C = covariance_params(E)
    P, r = predicted(W, C)
    k = len(names)
    P = P[:k, :k]
    obs = rho_mat(E @ W.T)
    iu = np.triu_indices(k, 1)
    out = {"sources": names, "predicted_mean": round(float(P[iu].mean()), 4), "observed_mean": round(float(obs[iu].mean()), 4),
           "pair_r": round(float(np.corrcoef(obs[iu], P[iu])[0, 1]), 4),
           "rmse": round(float(np.sqrt(np.mean((obs[iu] - P[iu]) ** 2))), 4),
           "predicted_matrix": np.round(P, 4).tolist(), "r_matrix": np.round(r[:k, :k], 4).tolist()}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k2: v for k2, v in out.items() if not k2.endswith("matrix")}, indent=1))


def cmd_module(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    B, mods = module_basis(genes, a.modules, a.module_col, a.gene_col)
    Wm = strict_proj_apply(B, W)
    k = len(names)
    obs = rho_mat(E @ W.T); obsm = rho_mat(E @ Wm.T)
    _, C = covariance_params(E)
    Pr, _ = predicted(W, C); Pm, _ = predicted(Wm, C)
    out = {"sources": names, "n_modules": len(mods), "raw_mean": round(upper_mean(obs[:k, :k]), 4),
           "module_mean": round(upper_mean(obsm[:k, :k]), 4),
           "pred_raw": round(upper_mean(Pr[:k, :k]), 4), "pred_module": round(upper_mean(Pm[:k, :k]), 4),
           "module_matrix": np.round(obsm[:k, :k], 4).tolist()}
    print(json.dumps(out, indent=1))


def eb_weights(Z, se2, lam):
    """Empirical-Bayes consensus: linear weights on z-scored source scores.
    g_i = (1 - lam_i) e_i + lam_i * mean_j e_j ;  lam_i = min(lam * se2_i / mean(se2), 1)."""
    k = Z.shape[1]
    li = np.minimum(lam * np.asarray(se2) / np.mean(se2), 1.0)
    G = (1 - li)[:, None] * np.eye(k) + (li / k)[:, None] * np.ones((1, k))
    return Z @ G.T, G


def cmd_eb(a):
    E, genes, targets = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    S = E @ W.T
    Z = (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)
    rng = np.random.default_rng(a.seed)
    n = E.shape[0]
    bm = np.stack([S[rng.integers(0, n, n)].mean(0) for _ in range(a.n_boot)])
    se2 = bm.var(0)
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
               "cons_vs_sources": [round(float(spearmanr(sc.mean(1), S[:, j])[0]), 4) for j in range(len(names))]}
        if coef is not None and len(common) >= 5:
            row["anchor_single"] = [round(float(spearmanr(sc[ai, j], coef)[0]), 4) for j in range(len(names))]
            row["anchor_cons"] = round(float(spearmanr(sc.mean(1)[ai], coef)[0]), 4)
        rows.append(row)
    out = {"se2_bootstrap": [round(float(x), 6) for x in se2], "grid": rows}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps([{k: v for k, v in r.items() if k != "weight_matrix"} for r in rows], indent=1))


def cmd_reliability(a):
    E, genes, _ = load_matrix(a.effects)
    W, names = load_weights(a.weights, genes)
    S = E @ W.T
    rng = np.random.default_rng(a.seed)
    n = S.shape[0]
    iu = np.triu_indices(len(names), 1)
    folds = np.array_split(rng.permutation(n), a.splits)
    zf = np.stack([np.arctanh(np.clip(rho_mat(S[f]), -0.999, 0.999))[iu] for f in folds])
    Jf = zf.mean(1)
    se = Jf.std(ddof=1) / np.sqrt(a.splits)
    out = {"splits": int(a.splits), "J_fisher_hat": round(float(np.tanh(Jf.mean())), 4), "se_fisher": round(float(se), 4),
           "z": round(float(Jf.mean() / max(se, 1e-12)), 2), "fold_sd": round(float(Jf.std(ddof=1)), 4)}
    print(json.dumps(out, indent=1))


def envelope_core(ev, tau, align, rng, ksim=300):
    """Covariance-spectrum simulation: 6 sources with quality tau and shared-direction fraction align; returns noiseless J, population J, and correlation with the latent truth for the raw sum vs the inverse-noise-variance (oracle) combination."""
    evk = np.maximum(np.asarray(ev)[:ksim], 0)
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
    out = {"obs_mean": round(float(obs[iu].mean()), 4), "pred_mean": round(float(P[iu].mean()), 4),
           "pair_r": round(float(np.corrcoef(obs[iu], P[iu])[0, 1]), 4),
           "mod_mean": round(float(upper_mean(rho_mat(A @ Wm.T))), 4),
           "pred_mod_mean": round(float(upper_mean(predicted(Wm, C)[0])), 4),
           "ok": bool(np.corrcoef(obs[iu], P[iu])[0, 1] > 0.9)}
    print(json.dumps(out, indent=1))
    if not out["ok"]:
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="apt", description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("matrix"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--modules"); p.add_argument("--module-col", default="module"); p.add_argument("--gene-col", default="gene"); p.add_argument("--out"); p.set_defaults(f=cmd_matrix)
    p = sub.add_parser("null"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--n", type=int, default=200); p.add_argument("--seed", type=int, default=1); p.set_defaults(f=cmd_null)
    p = sub.add_parser("arcsin"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--out"); p.set_defaults(f=cmd_arcsin)
    p = sub.add_parser("module"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("modules"); p.add_argument("--module-col", default="module"); p.add_argument("--gene-col", default="gene"); p.set_defaults(f=cmd_module)
    p = sub.add_parser("eb"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--anchor"); p.add_argument("--anchor-col", default="coef"); p.add_argument("--n-boot", type=int, default=500); p.add_argument("--seed", type=int, default=1); p.add_argument("--out"); p.set_defaults(f=cmd_eb)
    p = sub.add_parser("reliability"); p.add_argument("effects"); p.add_argument("weights"); p.add_argument("--splits", type=int, default=24); p.add_argument("--seed", type=int, default=1); p.set_defaults(f=cmd_reliability)
    p = sub.add_parser("envelope"); p.add_argument("spectrum"); p.add_argument("--n-rep", type=int, default=10); p.add_argument("--seed", type=int, default=1); p.set_defaults(f=cmd_envelope)
    p = sub.add_parser("selftest"); p.set_defaults(f=cmd_selftest)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
