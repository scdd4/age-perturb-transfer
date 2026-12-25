"""B1 (T10): empirical-Bayes reliability reweighting with corrected unreliability estimators (H10).

Three internal (anchor-free) unreliability estimators per signature, computed on the 6 signature scores:
  split : target split-half instability  sigma2_split_i = mean_over_draws (r_half1 - r_half2)^2 / 4,
          r_half = Spearman(S_i, mean z of the other five sources) within each half (100 draws)
  loo   : cohort-balanced leave-one-source-out residual variance in z-score space
          sigma2_loo_i = Var( z_i - mean_{c != c(i)} centroid_c )
  gene  : 80% gene-subsample rank instability  sigma2_gene_i = mean_over_draws (1 - Spearman(S_i, S_i^(sub)))
          (200 draws)
Shrinkage: lam_i = min(lam * sigma2_i / mean(sigma2), 1); EB weights
  raw : G_i = 6 (1-lam_i) W_i / std_i + lam_i * sum_j W_j / std_j
  mod : Gm_i = 6 (1-lam_i) Wm_i / stdm_i + lam_i * sum_j Wm_j / stdm_j   (Wm = P W)
so that lam = 0 reproduces the baseline z-consensus exactly (assert < 1e-9).
Runs C0 and C1 x raw/module x 3 conditions. Synthetic unit test (1 noisy + 5 clean).
Output: 04_results/tables/v11/B/screen_v11_B_eb.json
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
NDRAW_SPLIT = 100
NDRAW_GENE = 200

sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
b609 = C.load_gse179609(sym)
X, M = C.load_screen()


def rel_estimators(S, A, W, cohorts=None):
    """Return sigma2 dict with split / loo / gene (scores S n x 6; A effect matrix; W weights 6 x G)."""
    n = S.shape[0]
    Z = C.zscore(S)
    # --- split-half instability vs consensus of the other five
    var_split = np.zeros(6)
    for i in range(6):
        others = [j for j in range(6) if j != i]
        cons = Z[:, others].mean(1)
        vals = []
        for _ in range(NDRAW_SPLIT):
            perm = rng.permutation(n)
            h1, h2 = perm[: n // 2], perm[n // 2:]
            r1 = spearmanr(S[h1, i], cons[h1]).statistic
            r2 = spearmanr(S[h2, i], cons[h2]).statistic
            vals.append((r1 - r2) ** 2 / 4.0)
        var_split[i] = float(np.mean(vals))
    # --- LOO residual variance with cohort-balanced other-centroid
    if cohorts is None:
        cohorts = C.COHORT_ID
    var_loo = np.zeros(6)
    cents = {c: Z[:, np.flatnonzero(cohorts == c)].mean(1) for c in np.unique(cohorts)}
    for i in range(6):
        other_c = [c for c in np.unique(cohorts) if c != cohorts[i]]
        pred = np.mean([cents[c] for c in other_c], axis=0)
        var_loo[i] = float(np.var(Z[:, i] - pred))
    # --- gene subsample instability
    var_gene = np.zeros(6)
    Sfull_rank = np.stack([rankdata(S[:, i]) for i in range(6)], 1)
    g = G
    for _ in range(NDRAW_GENE):
        sub = rng.choice(g, size=int(0.8 * g), replace=False)
        Ws = W[:, sub]
        Ws = Ws / np.maximum(np.linalg.norm(Ws, axis=1, keepdims=True), 1e-12)
        Ss = A[:, sub] @ Ws.T
        for i in range(6):
            var_gene[i] += 1.0 - spearmanr(Sfull_rank[:, i], Ss[:, i]).statistic
    var_gene /= NDRAW_GENE
    return dict(split=var_split, loo=var_loo, gene=var_gene)


def eb_weights(W, Wm, inv_std, inv_stdm, var, lam):
    li = np.minimum(lam * var / np.mean(var), 1.0)
    v0 = (W * inv_std[:, None]).sum(0)
    v0m = (Wm * inv_stdm[:, None]).sum(0)
    Gr = 6.0 * (1 - li)[:, None] * (W * inv_std[:, None]) + li[:, None] * v0[None, :]
    Gm = 6.0 * (1 - li)[:, None] * (Wm * inv_stdm[:, None]) + li[:, None] * v0m[None, :]
    return li, Gr, Gm


def anchor_scores(S, tnames, coef, ai, cv):
    return float(spearmanr(S[:, ai].mean(1) if S.ndim == 2 else S[ai], cv).statistic)


# ---------------- synthetic unit test
def synthetic_test():
    n = 3000
    g = rng.standard_normal(n)
    rho = np.array([0.1, 0.8, 0.8, 0.8, 0.8, 0.8])
    S = np.stack([np.sqrt(r) * g + np.sqrt(1 - r) * rng.standard_normal(n) for r in rho], 1)
    # fake A/W not needed for score-level estimators: emulate via A = identity embedding? use split+loo only
    Z = C.zscore(S)
    var_split = np.zeros(6)
    for i in range(6):
        others = [j for j in range(6) if j != i]
        cons = Z[:, others].mean(1)
        vals = []
        for _ in range(50):
            perm = rng.permutation(n)
            h1, h2 = perm[: n // 2], perm[n // 2:]
            r1 = spearmanr(S[h1, i], cons[h1]).statistic
            r2 = spearmanr(S[h2, i], cons[h2]).statistic
            vals.append((r1 - r2) ** 2 / 4.0)
        var_split[i] = float(np.mean(vals))
    var_loo = np.array([float(np.var(Z[:, i] - Z[:, [j for j in range(6) if j != i]].mean(1))) for i in range(6)])
    out = {}
    for nm, v in [("split", var_split), ("loo", var_loo)]:
        li = np.minimum(1.0 * v / v.mean(), 1.0)
        own = 1 - li
        out[nm] = dict(var=[round(float(x), 5) for x in v], lam_i=[round(float(x), 4) for x in li],
                       own_weight=[round(float(x), 4) for x in own],
                       noisy_highest=bool(np.argmax(v) == 0),
                       noisy_above_median=bool(v[0] > np.median(v[1:])),
                       noisy_own_weight_lt_1_6=bool(own[0] < 1 / 6))
    return out


syn = synthetic_test()
syn_pass = all(v["noisy_highest"] and v["noisy_above_median"] and v["noisy_own_weight_lt_1_6"] for v in syn.values())

out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    coef, crank = C.anchor_regulator(cn)
    ti = {g_: i for i, g_ in enumerate(tnames)}
    common = [g_ for g_ in coef.index if g_ in ti]
    ai = np.array([ti[g_] for g_ in common]); cv = coef.loc[common].to_numpy(float)
    okT = np.array([t in sym2ix for t in tnames])
    giT = np.array([sym2ix[t] for t in tnames[okT]])
    entry = {}
    for clab, W in [("C0", W0), ("C1", W1)]:
        S = A @ W.T
        Wm = C.strict_proj_apply(Bv2, W)
        Sm = A @ Wm.T
        var = rel_estimators(S, A, W)
        inv_std = 1.0 / np.maximum(S.std(0), 1e-12)
        inv_stdm = 1.0 / np.maximum(Sm.std(0), 1e-12)
        base = dict(raw_anchor=round(float(spearmanr(C.zscore(S).mean(1)[ai], cv).statistic), 6),
                    mod_anchor=round(float(spearmanr(C.zscore(Sm).mean(1)[ai], cv).statistic), 6),
                    raw_metrics=C.metrics(C.rho_mat(S)), mod_metrics=C.metrics(C.rho_mat(Sm)),
                    raw_gse179609=round(C.gse179609_anchor(S, tnames, sym2ix, b609)[0], 4),
                    mod_gse179609=round(C.gse179609_anchor(Sm, tnames, sym2ix, b609)[0], 4))
        lam_res = {}
        for est in ["split", "loo", "gene"]:
            lam_res[est] = {}
            for lam in LAMS:
                li, Gr, Gm = eb_weights(W, Wm, inv_std, inv_stdm, var[est], lam)
                sr = A @ Gr.T
                sm = A @ Gm.T
                d = dict(lam_i=[round(float(x), 4) for x in li],
                         raw_anchor_single=[round(float(spearmanr(sr[:, j][ai], cv).statistic), 4) for j in range(6)],
                         raw_anchor_cons=round(float(spearmanr(sr.mean(1)[ai], cv).statistic), 6),
                         mod_anchor_cons=round(float(spearmanr(sm.mean(1)[ai], cv).statistic), 6),
                         raw_metrics=C.metrics(C.rho_mat(sr)), mod_metrics=C.metrics(C.rho_mat(sm)),
                         raw_gse179609=round(C.gse179609_anchor(sr, tnames, sym2ix, b609)[0], 4),
                         mod_gse179609=round(C.gse179609_anchor(sm, tnames, sym2ix, b609)[0], 4))
                lam_res[est][str(lam)] = d
        # lam=0 consistency assert
        a0_raw = lam_res["split"]["0.0"]["raw_anchor_cons"]
        a0_mod = lam_res["split"]["0.0"]["mod_anchor_cons"]
        d0_raw = abs(a0_raw - base["raw_anchor"]); d0_mod = abs(a0_mod - base["mod_anchor"])
        # also score equality
        li0, Gr0, Gm0 = eb_weights(W, Wm, inv_std, inv_stdm, var["split"], 0.0)
        eq_raw = float(np.abs((A @ Gr0.T).mean(1) - C.zscore(S).mean(1)).max())
        eq_mod = float(np.abs((A @ Gm0.T).mean(1) - C.zscore(Sm).mean(1)).max())
        # H10: best lambda > 0 improvement in raw anchor consensus (and module)
        def best_imp(key):
            b = max([l for l in LAMS if l > 0], key=lambda l: lam_res["split"][str(l)][key])
            return b, lam_res["split"][str(b)][key] - lam_res["split"]["0.0"][key]
        br, ir = best_imp("raw_anchor_cons")
        bm, im = best_imp("mod_anchor_cons")
        entry[clab] = dict(baseline=base, var={k: [round(float(x), 6) for x in v] for k, v in var.items()},
                           lam=lam_res, consistency=dict(lam0_raw_anchor_diff=d0_raw, lam0_mod_anchor_diff=d0_mod,
                                                         lam0_raw_score_maxabs=eq_raw, lam0_mod_score_maxabs=eq_mod,
                                                         pass_raw=bool(d0_raw < 1e-9 and eq_raw < 1e-6),
                                                         pass_mod=bool(d0_mod < 1e-9 and eq_mod < 1e-6)),
                           best_raw=dict(lam=br, improvement=round(float(ir), 4)),
                           best_mod=dict(lam=bm, improvement=round(float(im), 4)))
        print(cn, clab, "base anchors", base["raw_anchor"], base["mod_anchor"], "var split", np.round(var["split"], 4),
              "loo", np.round(var["loo"], 4), "gene", np.round(var["gene"], 4),
              "best raw", br, round(ir, 4), "best mod", bm, round(im, 4), flush=True)
    out["conditions"][cn] = entry


def verdict_from(impr_by_cond):
    n_ge = sum(1 for v in impr_by_cond.values() if v >= 0.02)
    n_mid = sum(1 for v in impr_by_cond.values() if 0.005 <= v < 0.02)
    if n_ge >= 2:
        return "SUPPORTED"
    if n_ge + n_mid >= 1:
        return "PARTIAL"
    return "NOT SUPPORTED"


# H10 judged on C1 raw EB consensus anchor improvement (primary) and module (secondary), per estimator (split primary)
h10 = {}
for est in ["split", "loo", "gene"]:
    for clab in ["C0", "C1"]:
        for kind in ["raw", "mod"]:
            imps = {}
            for cn in C.CONDS:
                lr = out["conditions"][cn][clab]["lam"][est]
                key = "raw_anchor_cons" if kind == "raw" else "mod_anchor_cons"
                b = max([l for l in LAMS if l > 0], key=lambda l: lr[str(l)][key])
                imps[cn] = round(float(lr[str(b)][key] - lr["0.0"][key]), 4)
            h10[f"{est}|{clab}|{kind}"] = dict(best_improvement=imps, verdict=verdict_from(imps))
out["H10"] = h10
out["H10_primary"] = h10["split|C1|raw"]
res = dict(meta=C.meta_block("02_code/scripts/v11/B/01_eb_fixed.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv",
                              C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz", C.EXT / "gse179609" / "cd4_meta_clean.tsv"],
                             SEED, t0, note="B1 fixed EB; ndraw_split=%d ndraw_gene=%d" % (NDRAW_SPLIT, NDRAW_GENE)),
           synthetic_test=syn, synthetic_pass=bool(syn_pass), conditions=out["conditions"], H10=h10, H10_primary=out["H10_primary"])
C.save_json(C.OUT11 / "B" / "screen_v11_B_eb.json", res)
print("synthetic pass", syn_pass, "H10 primary", out["H10_primary"])
print("done", time.time() - t0)
