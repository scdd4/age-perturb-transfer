#!/usr/bin/env python3
"""V17-1: Exact NNQP Unified-PerturbGLS deterministic benchmark + V17-1 paired uncertainty,
oracle 4-concordant CD8+ fair comparison, Minimax cross-regime table, exact per-split 2v2 donor
deltas, and Exact NNQP vs V16 Clipped audit.

Output: 03_results/v17_closure/v17_1_nnqp_benchmark.json
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v13"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
sys.path.insert(0, str(ROOT / "02_code/v16"))
sys.path.insert(0, str(ROOT / "02_code/v17"))
import v12_common as V
import phase2_signatures as P2
import perturb_gls as PG
import v13_5_external_generalization as V135
import v14_2_cmetric_oblique as V142
import unified_gls as UG16
import unified_gls_nnqp as UG17

OUT_DIR = ROOT / "03_results/v17_closure"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v17_1_nnqp_benchmark.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
BYD = Path("/home/sine/oa35/02_data/cache/by_donors_cache.npz")
SEED = 20261225
NPERM = 2000


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def build_fixed_splits(K=11, max_splits=100, seed=SEED):
    """Exact same deterministic split table as V16 (K=2..10)."""
    rng = np.random.default_rng(seed)
    splits = {}
    for k in range(2, K):
        all_c = list(itertools.combinations(range(K), k))
        if len(all_c) <= max_splits:
            splits[k] = all_c
        else:
            ix = rng.choice(len(all_c), size=max_splits, replace=False)
            splits[k] = [all_c[i] for i in sorted(ix.tolist())]
    return splits


def paired_ci_and_jk(diffs, rng, n_boot=5000):
    """Paired mean, 95% bootstrap CI, and leave-one-out jackknife SE over a 1D array of paired diffs."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mu = float(np.mean(d))
    if n <= 1:
        return {"mean": round(mu, 4), "ci95": [round(mu, 4), round(mu, 4)], "jk_se": 0.0, "n": n, "n_pos": int(np.sum(d > 0))}
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    jk = np.array([(d.sum() - d[i]) / (n - 1) for i in range(n)])
    jk_se = float(np.sqrt(((n - 1.0) / n) * np.sum((jk - jk.mean()) ** 2)))
    return {
        "mean": round(mu, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "jk_se": round(jk_se, 4),
        "n": int(n),
        "n_pos": int(np.sum(d > 0)),
    }


def dersimonian_laird_meta(B_mat, SE_mat):
    K, G = B_mat.shape
    v = np.maximum(SE_mat ** 2, 1e-12)
    w_fe = 1.0 / v
    sw = w_fe.sum(axis=0)
    b_fe = (w_fe * B_mat).sum(axis=0) / np.maximum(sw, 1e-18)
    Q = (w_fe * ((B_mat - b_fe[None, :]) ** 2)).sum(axis=0)
    C_dl = sw - (w_fe ** 2).sum(axis=0) / np.maximum(sw, 1e-18)
    tau2 = np.maximum(0.0, (Q - max(K - 1, 1)) / np.maximum(C_dl, 1e-18))
    w_re = 1.0 / (v + tau2[None, :])
    sw_re = w_re.sum(axis=0)
    b_re = (w_re * B_mat).sum(axis=0) / np.maximum(sw_re, 1e-18)
    se_re = 1.0 / np.sqrt(np.maximum(sw_re, 1e-18))
    z_re = np.nan_to_num(b_re / se_re, nan=0.0, posinf=0.0, neginf=0.0)
    zc = z_re - z_re.mean()
    return zc / max(np.linalg.norm(zc), 1e-12)


def precompute_pack(A, expr_axis, W0_full, W1_full):
    K = W0_full.shape[0]
    A_h1 = UG17.hb_project_matrix(A, expr_axis, n_bins=1)
    A_hb = UG17.hb_project_matrix(A, expr_axis, n_bins=25)
    _, C_h1 = UG17.compute_cov_from_projected(A_h1, eps=1e-4)
    _, C_hb = UG17.compute_cov_from_projected(A_hb, eps=1e-4)

    A_rowz = A_h1 / np.maximum(A_h1.std(axis=1, keepdims=True), 1e-12)
    A_rk = np.apply_along_axis(rankdata, 1, A)

    W_h1 = UG17.hb_project_weights(W1_full, expr_axis, n_bins=1)
    W_hb = UG17.hb_project_weights(W1_full, expr_axis, n_bins=25)

    S_c0 = np.column_stack([zscore(A @ W0_full[k]) for k in range(K)])
    S_h1 = np.column_stack([zscore(A_h1 @ W_h1[k]) for k in range(K)])
    S_hb = np.column_stack([zscore(A_hb @ W_hb[k]) for k in range(K)])
    S_rowz = np.column_stack([zscore(A_rowz @ W_h1[k]) for k in range(K)])

    rk_cols = []
    for k in range(K):
        rkw = rankdata(W_h1[k]); rkw = rkw - rkw.mean()
        rk_cols.append(zscore(A_rk @ rkw))
    S_cmap = np.column_stack(rk_cols)

    S_at_h1 = A_h1 @ W_h1.T
    E_h1 = W_h1 @ W_h1.T

    CW1 = C_h1 @ W_h1.T
    cn1 = np.sqrt(np.maximum(np.sum(W_h1.T * CW1, axis=0), 1e-18))
    Wc1 = W_h1 / cn1[:, None]
    G_h1 = (Wc1 @ C_h1) @ Wc1.T
    G_h1 = 0.5 * (G_h1 + G_h1.T); np.fill_diagonal(G_h1, 1.0)
    Sc_h1 = A_h1 @ Wc1.T

    CWB = C_hb @ W_hb.T
    cnB = np.sqrt(np.maximum(np.sum(W_hb.T * CWB, axis=0), 1e-18))
    WcB = W_hb / cnB[:, None]
    G_hb = (WcB @ C_hb) @ WcB.T
    G_hb = 0.5 * (G_hb + G_hb.T); np.fill_diagonal(G_hb, 1.0)
    Sc_hb = A_hb @ WcB.T

    return {
        "A": A, "A_h1": A_h1, "A_hb": A_hb,
        "S_c0": S_c0, "S_h1": S_h1, "S_hb": S_hb, "S_rowz": S_rowz, "S_cmap": S_cmap,
        "S_at_h1": S_at_h1, "E_h1": E_h1,
        "Sc_h1": Sc_h1, "G_h1": G_h1, "Sc_hb": Sc_hb, "G_hb": G_hb,
        "W_h1": W_h1, "W_hb": W_hb,
    }


def score_v17_train(pack, tr, n_donors_full, kkt_tracker=None, clip_diff_tracker=None):
    idx = np.asarray(tr, dtype=int)
    K = len(idx)
    n_arr = np.asarray([n_donors_full[i] for i in idx], dtype=np.float64)
    wt_sq = np.sqrt(np.maximum(n_arr, 1.0)); wt_sq /= wt_sq.sum()

    E_tr = pack["E_h1"][np.ix_(idx, idx)]
    ev, U = np.linalg.eigh(E_tr)
    ord_e = np.argsort(ev)[::-1]
    ev = np.maximum(ev[ord_e], 0.0); U = U[:, ord_e]
    r_soft = min(max(1, K - 1), 3)
    M_soft = 0.5 * np.eye(K) + 0.5 * (U[:, :r_soft] @ U[:, :r_soft].T)
    nrm_soft = np.sqrt(np.maximum(np.diag(M_soft @ E_tr @ M_soft.T), 1e-12))
    c_soft = (M_soft / nrm_soft[:, None]).mean(axis=0)

    G1_tr = pack["G_h1"][np.ix_(idx, idx)]
    if K <= 2:
        al_fa = np.ones(K) / K
    else:
        th, ps = PG.minres_single_factor(G1_tr)
        al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(K - 2.0, 0.5))

    GB_tr = pack["G_hb"][np.ix_(idx, idx)]
    lam_b_off, al_b_off, cv_b_off = UG17.select_lambda_loocv_gram(GB_tr, mode="offdiag")
    lam_b_com, al_b_com, cv_b_com = UG17.select_lambda_loocv_gram(GB_tr, mode="comm")
    lam_1_off, al_1_off, cv_1_off = UG17.select_lambda_loocv_gram(G1_tr, mode="offdiag")
    lam_1_com, al_1_com, cv_1_com = UG17.select_lambda_loocv_gram(G1_tr, mode="comm")
    al_b_off_l1 = UG17.blup_weights_fixed_lambda(GB_tr, 1.0, mode="offdiag")

    if kkt_tracker is not None:
        for cv in (cv_b_off, cv_b_com, cv_1_off, cv_1_com):
            kkt_tracker["max_primal"] = max(kkt_tracker["max_primal"], float(cv["kkt_primal_viol"]))
            kkt_tracker["max_dual"] = max(kkt_tracker["max_dual"], float(cv["kkt_dual_viol"]))
            kkt_tracker["max_comp"] = max(kkt_tracker["max_comp"], float(cv["kkt_comp_slack"]))

    if clip_diff_tracker is not None and K >= 3:
        _, al16_off, _ = UG16.select_lambda_loocv_gram(GB_tr, mode="offdiag")
        _, al16_com, _ = UG16.select_lambda_loocv_gram(GB_tr, mode="comm")
        clip_diff_tracker["max_alpha_diff_offdiag"] = max(
            clip_diff_tracker["max_alpha_diff_offdiag"], float(np.max(np.abs(al_b_off - al16_off)))
        )
        clip_diff_tracker["max_alpha_diff_comm"] = max(
            clip_diff_tracker["max_alpha_diff_comm"], float(np.max(np.abs(al_b_com - al16_com)))
        )

    Sc1 = pack["Sc_h1"][:, idx]
    ScB = pack["Sc_hb"][:, idx]
    return {
        "Raw_C0": pack["S_c0"][:, idx].mean(axis=1),
        "H1_Equal": pack["S_h1"][:, idx].mean(axis=1),
        "HB_Equal": pack["S_hb"][:, idx].mean(axis=1),
        "IVW_sqrtN": pack["S_at_h1"][:, idx] @ wt_sq,
        "RowZ_Pearson": pack["S_rowz"][:, idx].mean(axis=1),
        "Rank_CMap": pack["S_cmap"][:, idx].mean(axis=1),
        "Soft_Multi": pack["S_at_h1"][:, idx] @ c_soft,
        "PG_FA_1fac": Sc1 @ al_fa,
        "UGLS_OffDiag_H1": Sc1 @ al_1_off,
        "UGLS_Comm_H1": Sc1 @ al_1_com,
        "UGLS_OffDiag_HB": ScB @ al_b_off,
        "UGLS_Comm_HB": ScB @ al_b_com,
        "UGLS_OffDiag_HB_lam1": ScB @ al_b_off_l1,
    }, {
        "lam_HB_offdiag": lam_b_off, "lam_HB_comm": lam_b_com,
        "alpha_HB_offdiag": al_b_off, "alpha_HB_comm": al_b_com,
        "alpha_H1_offdiag": al_1_off,
    }


def synthetic_nnqp_theorem_sim(rng, kkt_tracker):
    """Exact NNQP synthetic multi-factor + noisy theorem simulation (15 eta grid points x 200 reps)."""
    eta_grid = np.linspace(0.05, 0.75, 15)
    n_rep = 200
    n_eff = 250
    out_sim = {}
    for K, n_noisy in [(5, 1), (8, 1), (11, 2)]:
        rows = []
        m_clean = K - n_noisy
        r_clean = 0.65
        for eta_t in eta_grid:
            num = eta_t * (1.0 - r_clean + m_clean * r_clean) - (1.0 - r_clean)
            den = m_clean * r_clean * (1.0 + eta_t)
            s2 = float(np.clip(num / max(den, 1e-12), 0.0, 0.49))
            c1, c2 = np.sqrt(1.0 - s2), np.sqrt(s2)

            acc_bal = {m: [] for m in ["Equal", "Pure_GLS", "PG_FA_1fac", "UGLS_OffDiag", "UGLS_Comm"]}
            acc_min = {m: [] for m in acc_bal}
            emp_etas = []
            for _ in range(n_rep):
                Z = rng.standard_normal((n_eff, 2 + K))
                Z = Z / np.linalg.norm(Z, axis=0, keepdims=True)
                e1, e2 = Z[:, 0], Z[:, 1]
                e2 = e2 - np.dot(e1, e2) * e1
                e2 /= np.linalg.norm(e2)
                W = np.zeros((K, n_eff))
                n_a = (m_clean + 1) // 2
                r_vec = np.linspace(0.55, 0.75, m_clean)
                rng.shuffle(r_vec)
                for i in range(m_clean):
                    sgn = +1.0 if i < n_a else -1.0
                    ri = r_vec[i]
                    noi = Z[:, 2 + i]
                    noi = noi - np.dot(e1, noi) * e1 - np.dot(e2, noi) * e2
                    noi /= np.linalg.norm(noi)
                    w = np.sqrt(ri) * (c1 * e1 + sgn * c2 * e2) + np.sqrt(1.0 - ri) * noi
                    W[i] = w / np.linalg.norm(w)
                for j in range(n_noisy):
                    ix = m_clean + j
                    noi = Z[:, 2 + ix]
                    noi = noi - np.dot(e1, noi) * e1 - np.dot(e2, noi) * e2
                    noi /= np.linalg.norm(noi)
                    w = 0.08 * e1 + np.sqrt(1.0 - 0.08 ** 2) * noi
                    W[ix] = w / np.linalg.norm(w)
                G = W @ W.T
                G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
                ev = np.sort(np.linalg.eigvalsh(G))[::-1]
                emp_etas.append(float(ev[1] / max(ev[0], 1e-12)))

                al_eq = np.ones(K) / K
                a_gls, _ = UG17.solve_nnqp_exact(G, np.ones(K), 1e-3)
                al_gls = a_gls / max(a_gls.sum(), 1e-12)
                th, ps = PG.minres_single_factor(G)
                al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(K - 2.0, 0.5))
                _, al_off, cv_off = UG17.select_lambda_loocv_gram(G, mode="offdiag")
                _, al_com, cv_com = UG17.select_lambda_loocv_gram(G, mode="comm")
                kkt_tracker["max_dual"] = max(kkt_tracker["max_dual"], cv_off["kkt_dual_viol"], cv_com["kkt_dual_viol"])
                kkt_tracker["max_comp"] = max(kkt_tracker["max_comp"], cv_off["kkt_comp_slack"], cv_com["kkt_comp_slack"])

                pA = c1 * e1 + c2 * e2
                pB = c1 * e1 - c2 * e2
                for nm, al in [("Equal", al_eq), ("Pure_GLS", al_gls), ("PG_FA_1fac", al_fa),
                               ("UGLS_OffDiag", al_off), ("UGLS_Comm", al_com)]:
                    wh = al @ W
                    wh /= max(np.linalg.norm(wh), 1e-12)
                    cA, cB = float(np.dot(wh, pA)) * np.sqrt(r_clean), float(np.dot(wh, pB)) * np.sqrt(r_clean)
                    acc_bal[nm].append(0.5 * (cA + cB))
                    acc_min[nm].append(min(cA, cB))
            rows.append({
                "eta_emp": round(float(np.mean(emp_etas)), 3),
                "balanced": {m: round(float(np.mean(acc_bal[m])), 4) for m in acc_bal},
                "worst_cluster": {m: round(float(np.mean(acc_min[m])), 4) for m in acc_min},
            })
        out_sim[f"K{K}_n{n_noisy}"] = {
            "grid": rows,
            "mean_across_eta_balanced": {m: round(float(np.mean([r["balanced"][m] for r in rows])), 4)
                                         for m in rows[0]["balanced"]},
            "mean_across_eta_worst_cluster": {m: round(float(np.mean([r["worst_cluster"][m] for r in rows])), 4)
                                              for m in rows[0]["worst_cluster"]},
            "low_eta_lt030_balanced": {m: round(float(np.mean([r["balanced"][m] for r in rows if r["eta_emp"] < 0.35])), 4)
                                       for m in rows[0]["balanced"]},
            "high_eta_ge045_worst_cluster": {m: round(float(np.mean([r["worst_cluster"][m] for r in rows if r["eta_emp"] >= 0.45])), 4)
                                             for m in rows[0]["worst_cluster"]},
        }
    return out_sim


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud12 = V.load_v12()
    sym2, z_axis = V.C.load_axis()
    ens2 = [str(x).split(".")[0] for x in z_axis["ens2"]]
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)

    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    W0_8, W1_8, _, _ = V.get_weights(z12, "unif")
    ord_11 = [str(x) for x in aud12["mix_order"]]
    ord_8 = [str(x) for x in aud12["unif_order"]]
    man12 = json.loads((ROOT / "04_results/tables/v12/FROZEN_v12_cohorts_manifest.json").read_text())
    cmap_n = {c["cohort_id"]: int(c["n_donors"]) for c in man12["cohorts"]}
    nd_11 = [cmap_n.get(c, cmap_n.get(c.replace("_unif", ""), 200)) for c in ord_11]
    nd_8 = [cmap_n.get(c, cmap_n.get(c.replace("_unif", ""), 200)) for c in ord_8]

    X, M = V.C.load_screen()
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    print("=== Preloading 8 W_unif OLS beta & SE for DL_Meta ===", flush=True)
    B_unif_list, SE_unif_list = [], []
    unif_id_to_idx = {}
    for ui, (cid, cpath, is_cnt, plat) in enumerate(P2.UNIF_COHORTS):
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, _, _, _, _, _ = P2.build_design(meta)
        t_m, b_m = P2.fit_t(Y, X_des)
        t_a = t_m[:, 1].astype(np.float64)
        b_a = b_m[:, 1].astype(np.float64)
        se_a = np.where(np.abs(t_a) > 1e-12, np.abs(b_a / t_a), 1e6)
        B_unif_list.append(b_a); SE_unif_list.append(se_a)
        unif_id_to_idx[cid] = ui
    ord_8_ix = [unif_id_to_idx.get(c, unif_id_to_idx.get(c + "_unif", unif_id_to_idx.get("GSE78840_unif"))) for c in ord_8]
    B_unif_8 = np.vstack([B_unif_list[i] for i in ord_8_ix])
    SE_unif_8 = np.vstack([SE_unif_list[i] for i in ord_8_ix])

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = V142.read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", react.get("TCR signaling", [])))
    pd1_genes = set(react.get("PD-1 Signaling", react.get("PD-1 signaling", [])))

    splits_11 = build_fixed_splits(11, max_splits=100, seed=SEED)
    METH_LIST = ["Raw_C0", "H1_Equal", "HB_Equal", "IVW_sqrtN", "RowZ_Pearson", "Rank_CMap",
                 "Soft_Multi", "PG_FA_1fac", "UGLS_OffDiag_H1", "UGLS_Comm_H1",
                 "UGLS_OffDiag_HB", "UGLS_Comm_HB", "UGLS_OffDiag_HB_lam1"]

    kkt_tracker = {"max_primal": 0.0, "max_dual": 0.0, "max_comp": 0.0}
    clip_diff_tracker = {"max_alpha_diff_offdiag": 0.0, "max_alpha_diff_comm": 0.0}

    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "solver": "exact_nnqp_cholesky_nnls",
                 "lambda_grid": list(UG17.LAMBDA_GRID),
                 "cd4_11_order": [str(x) for x in ord_11], "cd4_8_order": [str(x) for x in ord_8]},
        "part1_cd4_11c_continuous_K": {ev: {cn: {} for cn in V.C.CONDS} for ev in ["eval_H1", "eval_C0", "eval_HB"]},
        "part1_cd4_11c_mean3": {ev: {} for ev in ["eval_H1", "eval_C0", "eval_HB"]},
        "part1b_paired_uncertainty": {},
        "part2_cd4_8c_unif_loco": {},
        "part3_cd8_unfiltered_5c": {},
        "part3b_cd8_oracle_4concordant": {},
        "part3c_minimax_cross_regime": {},
        "part4_song2025_loco": {},
        "part5_external_gold_11c": {},
        "part6_zhu_2v2_donor_reliability": {},
        "part7_synthetic_unified_theorem": {},
        "part8_nnqp_vs_v16_clipped_audit": {},
    }

    # Per-split raw arrays for paired CI/jackknife (K=5 and K=10 LOCO, averaged over 3 conditions per split!)
    raw_k5 = {ev: {m: np.zeros((3, len(splits_11[5]))) for m in METH_LIST} for ev in ["eval_H1", "eval_C0", "eval_HB"]}
    raw_k10 = {ev: {m: np.zeros((3, 11)) for m in METH_LIST} for ev in ["eval_H1", "eval_C0", "eval_HB"]}
    raw_unif8 = {ev: {m: np.zeros((3, 8)) for m in METH_LIST + ["DL_Meta_H1", "DL_Meta_HB"]} for ev in ["eval_H1", "eval_C0", "eval_HB"]}

    print("=== 1) Zhu 2026 11c K=2..10 & 8c W_unif LOCO (Exact NNQP) ===", flush=True)
    zhu_A = {}
    gold_by_cond = {}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        zhu_A[cn] = (A, tn)
        pack11 = precompute_pack(A, expr_axis, W0_11, W1_11)
        pack8 = precompute_pack(A, expr_axis, W0_8, W1_8)

        eval_mats = {"eval_C0": pack11["S_c0"], "eval_H1": pack11["S_h1"], "eval_HB": pack11["S_hb"]}
        for k in range(2, 11):
            acc = {ev: {m: [] for m in METH_LIST} for ev in eval_mats}
            for s_i, tr in enumerate(splits_11[k]):
                te = [i for i in range(11) if i not in tr]
                sc_map, _ = score_v17_train(pack11, tr, nd_11, kkt_tracker, clip_diff_tracker)
                for ev_name, S_ref in eval_mats.items():
                    ref_te = S_ref[:, te].mean(axis=1)
                    for m in METH_LIST:
                        val = float(spearmanr(sc_map[m], ref_te).statistic)
                        acc[ev_name][m].append(val)
                        if k == 5:
                            raw_k5[ev_name][m][ci, s_i] = val
                        elif k == 10:
                            raw_k10[ev_name][m][ci, s_i] = val
            for ev_name in eval_mats:
                out["part1_cd4_11c_continuous_K"][ev_name][cn][str(k)] = {
                    m: round(float(np.mean(acc[ev_name][m])), 4) for m in METH_LIST
                }

        # 8c W_unif LOCO + DL_Meta
        acc8 = {ev: {m: [] for m in METH_LIST + ["DL_Meta_H1", "DL_Meta_HB"]} for ev in ["eval_C0", "eval_H1", "eval_HB"]}
        eval_mats8 = {"eval_C0": pack8["S_c0"], "eval_H1": pack8["S_h1"], "eval_HB": pack8["S_hb"]}
        for h in range(8):
            tr = [i for i in range(8) if i != h]
            sc_map, _ = score_v17_train(pack8, tr, nd_8, kkt_tracker, clip_diff_tracker)
            w_dl = dersimonian_laird_meta(B_unif_8[tr], SE_unif_8[tr])
            sc_map["DL_Meta_H1"] = pack8["A_h1"] @ w_dl
            sc_map["DL_Meta_HB"] = pack8["A_hb"] @ UG17.hb_project_weights(w_dl, expr_axis, 25)[0]
            for ev_name, S_ref in eval_mats8.items():
                for m, sv in sc_map.items():
                    val = float(spearmanr(sv, S_ref[:, h]).statistic)
                    acc8[ev_name][m].append(val)
                    raw_unif8[ev_name][m][ci, h] = val
        out["part2_cd4_8c_unif_loco"][cn] = {
            ev: {m: round(float(np.mean(acc8[ev][m])), 4) for m in acc8[ev]} for ev in acc8
        }

        # External gold on full 11 cohorts
        full_scores, full_meta = score_v17_train(pack11, list(range(11)), nd_11, kkt_tracker, clip_diff_tracker)
        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        strata = (pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy() * 5
                  + pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy())
        gold_defs = [
            ("Driver_30g", drv_genes, "neg"),
            ("Arce_108g", arce_genes, "abs"),
            ("Reactome_TCR_65g", tcr_genes, "abs"),
            ("Reactome_PD1_20g", pd1_genes, "abs"),
        ]
        gold_by_cond[cn] = {
            "full_weights_HB_offdiag": [round(float(x), 4) for x in full_meta["alpha_HB_offdiag"]],
            "full_lambda_HB_offdiag": full_meta["lam_HB_offdiag"],
            "full_weights_HB_comm": [round(float(x), 4) for x in full_meta["alpha_HB_comm"]],
            "full_lambda_HB_comm": full_meta["lam_HB_comm"],
        }
        for gname, gset, mode in gold_defs:
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            draws = V142.stratified_draws(strata, y, rng, NPERM)
            gold_by_cond[cn][gname] = {}
            for m in METH_LIST:
                stat = -full_scores[m] if mode == "neg" else np.abs(full_scores[m])
                r = rankdata(stat)
                auc = V142.auc_rank(r, y)
                p = float((1 + np.sum([V142.auc_rank(r, yb) >= auc for yb in draws])) / (1 + NPERM))
                gold_by_cond[cn][gname][m] = {"auroc": round(auc, 4), "p_dual": round(p, 5)}

    for ev in ["eval_H1", "eval_C0", "eval_HB"]:
        for k in range(2, 11):
            ks = str(k)
            out["part1_cd4_11c_mean3"][ev][ks] = {
                m: round(float(np.mean([out["part1_cd4_11c_continuous_K"][ev][c][ks][m] for c in V.C.CONDS])), 4)
                for m in METH_LIST
            }
    out["part2_cd4_8c_unif_loco"]["mean3"] = {
        ev: {m: round(float(np.mean([out["part2_cd4_8c_unif_loco"][c][ev][m] for c in V.C.CONDS])), 4)
             for m in METH_LIST + ["DL_Meta_H1", "DL_Meta_HB"]}
        for ev in ["eval_C0", "eval_H1", "eval_HB"]
    }
    out["part5_external_gold_11c"]["by_cond"] = gold_by_cond
    out["part5_external_gold_11c"]["mean3"] = {
        gname: {
            m: {
                "auroc_mean3": round(float(np.mean([gold_by_cond[c][gname][m]["auroc"] for c in V.C.CONDS])), 4),
                "n_sig": int(sum(gold_by_cond[c][gname][m]["p_dual"] < 0.05 for c in V.C.CONDS)),
            } for m in METH_LIST
        } for gname in ["Driver_30g", "Arce_108g", "Reactome_TCR_65g", "Reactome_PD1_20g"]
    }

    # Paired uncertainty (K=5 100 splits, LOCO 11 folds across eval_H1/C0/HB, 8c unif LOCO)
    pairs_11 = [
        ("UGLS_OffDiag_HB_minus_HB_Equal", "UGLS_OffDiag_HB", "HB_Equal"),
        ("UGLS_OffDiag_HB_minus_H1_Equal", "UGLS_OffDiag_HB", "H1_Equal"),
        ("UGLS_OffDiag_HB_minus_Raw_C0", "UGLS_OffDiag_HB", "Raw_C0"),
        ("UGLS_OffDiag_HB_minus_PG_FA_1fac", "UGLS_OffDiag_HB", "PG_FA_1fac"),
        ("UGLS_Comm_HB_minus_HB_Equal", "UGLS_Comm_HB", "HB_Equal"),
        ("UGLS_Comm_HB_minus_H1_Equal", "UGLS_Comm_HB", "H1_Equal"),
    ]
    out["part1b_paired_uncertainty"] = {"K5_100splits": {}, "LOCO_11folds": {}, "Unif_8folds": {}}
    for ev in ["eval_H1", "eval_C0", "eval_HB"]:
        out["part1b_paired_uncertainty"]["K5_100splits"][ev] = {}
        out["part1b_paired_uncertainty"]["LOCO_11folds"][ev] = {}
        for pname, ma, mb in pairs_11:
            d5 = raw_k5[ev][ma].mean(axis=0) - raw_k5[ev][mb].mean(axis=0)
            d10 = raw_k10[ev][ma].mean(axis=0) - raw_k10[ev][mb].mean(axis=0)
            out["part1b_paired_uncertainty"]["K5_100splits"][ev][pname] = paired_ci_and_jk(d5, rng)
            out["part1b_paired_uncertainty"]["LOCO_11folds"][ev][pname] = paired_ci_and_jk(d10, rng)
    for ev in ["eval_H1", "eval_C0", "eval_HB"]:
        out["part1b_paired_uncertainty"]["Unif_8folds"][ev] = {}
        for pname, ma, mb in [
            ("UGLS_OffDiag_HB_minus_HB_Equal", "UGLS_OffDiag_HB", "HB_Equal"),
            ("UGLS_OffDiag_HB_minus_H1_Equal", "UGLS_OffDiag_HB", "H1_Equal"),
            ("UGLS_OffDiag_HB_minus_DL_Meta_H1", "UGLS_OffDiag_HB", "DL_Meta_H1"),
            ("UGLS_OffDiag_HB_minus_DL_Meta_HB", "UGLS_OffDiag_HB", "DL_Meta_HB"),
        ]:
            d8 = raw_unif8[ev][ma].mean(axis=0) - raw_unif8[ev][mb].mean(axis=0)
            out["part1b_paired_uncertainty"]["Unif_8folds"][ev][pname] = paired_ci_and_jk(d8, rng)

    print("  K5 eval_H1 UGLS_OffDiag_HB:", out["part1_cd4_11c_mean3"]["eval_H1"]["5"]["UGLS_OffDiag_HB"],
          "vs HB_Equal:", out["part1_cd4_11c_mean3"]["eval_H1"]["5"]["HB_Equal"],
          "| diff:", out["part1b_paired_uncertainty"]["K5_100splits"]["eval_H1"]["UGLS_OffDiag_HB_minus_HB_Equal"], flush=True)
    print("  LOCO eval_H1 diff vs HB:", out["part1b_paired_uncertainty"]["LOCO_11folds"]["eval_H1"]["UGLS_OffDiag_HB_minus_HB_Equal"],
          "| vs H1:", out["part1b_paired_uncertainty"]["LOCO_11folds"]["eval_H1"]["UGLS_OffDiag_HB_minus_H1_Equal"], flush=True)

    # ========================================================== 3) Unfiltered 5c CD8+ & Oracle 4-concordant CD8+
    print("=== 3) Unfiltered 5c CD8+ vs Oracle 4-concordant CD8+ (Exact NNQP) ===", flush=True)
    z_cd8 = np.load(ROOT / "04_results/tables/v13/v13_5_cd8_signatures.npz", allow_pickle=True)
    v13_5 = json.loads((ROOT / "04_results/tables/v13/v13_5_external_generalization.json").read_text())
    cd8_ord = [str(x) for x in z_cd8["order"]]
    W0_cd8, W1_cd8 = z_cd8["W0"].astype(np.float64), z_cd8["W1"].astype(np.float64)
    nd_cd8 = [int(v13_5["cd8_cohorts_inventory"][c]["n_donors"]) for c in cd8_ord]
    idx_4rna = [i for i, c in enumerate(cd8_ord) if c != "Kasela_GSE78840_CD8"]
    k_ix = cd8_ord.index("Kasela_GSE78840_CD8")
    A_mcc, _ = V135.load_mccutcheon_cd8(sym2)

    cd8_screens = {
        "McCutcheon2023_CD8_CRISPRi": A_mcc,
        "Zhu2026_Rest": zhu_A["Rest"][0],
        "Zhu2026_Stim8hr": zhu_A["Stim8hr"][0],
        "Zhu2026_Stim48hr": zhu_A["Stim48hr"][0],
    }
    for sname, A_s in cd8_screens.items():
        pack5 = precompute_pack(A_s, expr_axis, W0_cd8, W1_cd8)
        _, meta5 = score_v17_train(pack5, list(range(5)), nd_cd8, kkt_tracker, clip_diff_tracker)
        eval5 = {"eval_H1": pack5["S_h1"], "eval_C0": pack5["S_c0"], "eval_HB": pack5["S_hb"]}
        loco4 = {ev: {m: [] for m in METH_LIST} for ev in eval5}
        oracle4 = {ev: {m: [] for m in ["H1_4conc", "HB_4conc", "IVW_4conc", "UGLS_OffDiag_HB_4conc"]} for ev in eval5}
        for h in idx_4rna:
            tr5 = [i for i in range(5) if i != h]  # retains Kasela_CD8!
            sc5, _ = score_v17_train(pack5, tr5, nd_cd8, kkt_tracker, clip_diff_tracker)
            tr4 = [i for i in idx_4rna if i != h]  # ORACLE manual removal of Kasela_CD8!
            sc4, _ = score_v17_train(pack5, tr4, nd_cd8, kkt_tracker, clip_diff_tracker)
            for ev, Sr in eval5.items():
                for m in METH_LIST:
                    loco4[ev][m].append(float(spearmanr(sc5[m], Sr[:, h]).statistic))
                oracle4[ev]["H1_4conc"].append(float(spearmanr(sc4["H1_Equal"], Sr[:, h]).statistic))
                oracle4[ev]["HB_4conc"].append(float(spearmanr(sc4["HB_Equal"], Sr[:, h]).statistic))
                oracle4[ev]["IVW_4conc"].append(float(spearmanr(sc4["IVW_sqrtN"], Sr[:, h]).statistic))
                oracle4[ev]["UGLS_OffDiag_HB_4conc"].append(float(spearmanr(sc4["UGLS_OffDiag_HB"], Sr[:, h]).statistic))
        out["part3_cd8_unfiltered_5c"][sname] = {
            "cohorts": cd8_ord,
            "kasela_alpha_HB_offdiag": round(float(meta5["alpha_HB_offdiag"][k_ix]), 4),
            "kasela_alpha_H1_offdiag": round(float(meta5["alpha_H1_offdiag"][k_ix]), 4),
            "kasela_alpha_HB_comm": round(float(meta5["alpha_HB_comm"][k_ix]), 4),
            "full_alpha_HB_offdiag": [round(float(x), 4) for x in meta5["alpha_HB_offdiag"]],
            "full_lambda_HB_offdiag": meta5["lam_HB_offdiag"],
            "loco_4concordant_with_Kasela_in_train": {
                ev: {m: round(float(np.mean(loco4[ev][m])), 4) for m in METH_LIST} for ev in eval5
            },
        }
        out["part3b_cd8_oracle_4concordant"][sname] = {
            ev: {m: round(float(np.mean(oracle4[ev][m])), 4) for m in oracle4[ev]} for ev in eval5
        }
        r4 = out["part3_cd8_unfiltered_5c"][sname]["loco_4concordant_with_Kasela_in_train"]["eval_H1"]
        o4 = out["part3b_cd8_oracle_4concordant"][sname]["eval_H1"]
        print(f"  CD8 {sname:26s}: Kas_a={meta5['alpha_HB_offdiag'][k_ix]:.4f} | "
              f"5c(H1={r4['H1_Equal']:.4f}, HB={r4['HB_Equal']:.4f}, IVW={r4['IVW_sqrtN']:.4f}, UGLS={r4['UGLS_OffDiag_HB']:.4f}) | "
              f"4c-oracle(H1={o4['H1_4conc']:.4f}, HB={o4['HB_4conc']:.4f}, IVW={o4['IVW_4conc']:.4f})", flush=True)

    # Compute oracle 4c Zhu mean3
    out["part3b_cd8_oracle_4concordant"]["Zhu2026_mean3"] = {
        ev: {
            m: round(float(np.mean([out["part3b_cd8_oracle_4concordant"][f"Zhu2026_{c}"][ev][m] for c in V.C.CONDS])), 4)
            for m in ["H1_4conc", "HB_4conc", "IVW_4conc", "UGLS_OffDiag_HB_4conc"]
        } for ev in ["eval_H1", "eval_C0", "eval_HB"]
    }

    # Minimax cross-regime comparison across the 4 core settings:
    # (1) CD4+ 11c K=5, (2) CD4+ 11c LOCO (eval_H1), (3) Unfiltered 5c CD8+ McCutcheon, (4) Unfiltered 5c CD8+ Zhu mean3
    minimax_methods = ["H1_Equal", "HB_Equal", "IVW_sqrtN", "RowZ_Pearson", "Rank_CMap",
                       "Soft_Multi", "PG_FA_1fac", "UGLS_OffDiag_HB", "UGLS_Comm_HB"]
    mm_rows = {}
    for m in minimax_methods:
        v_k5 = out["part1_cd4_11c_mean3"]["eval_H1"]["5"][m]
        v_loco = out["part1_cd4_11c_mean3"]["eval_H1"]["10"][m]
        v_mcc = out["part3_cd8_unfiltered_5c"]["McCutcheon2023_CD8_CRISPRi"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][m]
        v_zhu = round(float(np.mean([
            out["part3_cd8_unfiltered_5c"][f"Zhu2026_{c}"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][m]
            for c in V.C.CONDS
        ])), 4)
        vals = [v_k5, v_loco, v_mcc, v_zhu]
        mm_rows[m] = {
            "cd4_K5": v_k5, "cd4_LOCO": v_loco, "cd8_McC": v_mcc, "cd8_Zhu_mean3": v_zhu,
            "mean4": round(float(np.mean(vals)), 4),
            "min4": round(float(np.min(vals)), 4),
        }
    # Regret relative to column-wise best among these 9 fixed operators!
    col_best = {ck: max(mm_rows[m][ck] for m in minimax_methods)
                for ck in ["cd4_K5", "cd4_LOCO", "cd8_McC", "cd8_Zhu_mean3"]}
    for m in minimax_methods:
        regrets = {ck: round(col_best[ck] - mm_rows[m][ck], 4) for ck in col_best}
        mm_rows[m]["regrets"] = regrets
        mm_rows[m]["max_regret"] = round(max(regrets.values()), 4)
        mm_rows[m]["mean_regret"] = round(float(np.mean(list(regrets.values()))), 4)
    out["part3c_minimax_cross_regime"] = {"col_best": col_best, "methods": mm_rows}
    print("  Minimax max_regret:", {m: mm_rows[m]["max_regret"] for m in minimax_methods}, flush=True)

    # ========================================================== 4) Song 2025 LOCO
    print("=== 4) Song 2025 (5,083 targets) LOCO ===", flush=True)
    S6 = np.load(V.C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    for var, W0_v, W1_v, nd_v, Kv in [("mix", W0_11, W1_11, nd_11, 11), ("unif", W0_8, W1_8, nd_8, 8)]:
        out["part4_song2025_loco"][var] = {}
        for cl, key in [("Untreated", "A_scm_untreated"), ("Activated", "A_scm_activated")]:
            pk = precompute_pack(S6[key].astype(np.float64), expr_axis, W0_v, W1_v)
            acc_s = {m: [] for m in METH_LIST}
            for h in range(Kv):
                tr = [i for i in range(Kv) if i != h]
                sc, _ = score_v17_train(pk, tr, nd_v, kkt_tracker, clip_diff_tracker)
                for m in METH_LIST:
                    acc_s[m].append(float(spearmanr(sc[m], pk["S_h1"][:, h]).statistic))
            out["part4_song2025_loco"][var][cl] = {m: round(float(np.mean(acc_s[m])), 4) for m in METH_LIST}
        out["part4_song2025_loco"][var]["mean2"] = {
            m: round(0.5 * (out["part4_song2025_loco"][var]["Untreated"][m] + out["part4_song2025_loco"][var]["Activated"][m]), 4)
            for m in METH_LIST
        }

    # ========================================================== 6) Zhu 3 disjoint 2-vs-2 donor splits (6 pairs)
    print("=== 6) Zhu 3 disjoint 2v2 donor splits (exact per-split deltas) ===", flush=True)
    zb = np.load(BYD, allow_pickle=True)
    PAIRS = ["CE0006864_CE0008162", "CE0006864_CE0008678", "CE0006864_CE0010866",
             "CE0008162_CE0008678", "CE0008162_CE0010866", "CE0008678_CE0010866"]
    SPLITS = [("CE0006864_CE0008162", "CE0008678_CE0010866"),
              ("CE0006864_CE0008678", "CE0008162_CE0010866"),
              ("CE0006864_CE0010866", "CE0008162_CE0008678")]
    d_methods = ["Raw_C0", "H1_Equal", "HB_Equal", "PG_FA_1fac", "UGLS_OffDiag_H1", "UGLS_OffDiag_HB", "UGLS_Comm_HB"]
    pair_scores = {cn: {} for cn in V.C.CONDS}
    for p in PAIRS:
        lf = zb[p + "__log_fc"]
        tc_arr = np.array([str(x) for x in zb[p + "__target_contrast"]])
        cc_arr = np.array([str(x) for x in zb[p + "__culture_condition"]])
        gid = np.array([str(x) for x in zb[p + "__var_gene_ids"]])
        gmap = {g: i for i, g in enumerate(gid)}
        gcol = np.array([gmap.get(e, -1) for e in ens2])
        okg = gcol >= 0
        for cn in V.C.CONDS:
            m = cc_arr == cn
            tg = tc_arr[m]
            E = np.zeros((len(tg), G_dim), dtype=np.float64)
            E[:, okg] = lf[m][:, gcol[okg]].astype(np.float64)
            pk_p = precompute_pack(E, expr_axis, W0_11, W1_11)
            sc_p, _ = score_v17_train(pk_p, list(range(11)), nd_11, kkt_tracker, clip_diff_tracker)
            pair_scores[cn][p] = (tg, {dm: sc_p[dm] for dm in d_methods})
        del lf
    for cn in V.C.CONDS:
        out["part6_zhu_2v2_donor_reliability"][cn] = {}
        per_split_map = {}
        for dm in d_methods:
            rhos = []
            for pA, pB in SPLITS:
                tA, cA = pair_scores[cn][pA]; tB, cB = pair_scores[cn][pB]
                common = np.intersect1d(tA, tB)
                da = {t: i for i, t in enumerate(tA)}; db = {t: i for i, t in enumerate(tB)}
                ia = np.array([da[t] for t in common]); ib = np.array([db[t] for t in common])
                rhos.append(float(spearmanr(cA[dm][ia], cB[dm][ib]).statistic))
            per_split_map[dm] = rhos
            rm = float(np.mean(rhos))
            out["part6_zhu_2v2_donor_reliability"][cn][dm] = {
                "per_split_3": [round(x, 4) for x in rhos],
                "split_half_mean": round(rm, 4),
                "sb4": round(float(2 * rm / (1 + rm)), 4),
            }
        # Exact per-split deltas UGLS_OffDiag_HB minus H1_Equal and minus HB_Equal
        dh1 = [per_split_map["UGLS_OffDiag_HB"][i] - per_split_map["H1_Equal"][i] for i in range(3)]
        dhb = [per_split_map["UGLS_OffDiag_HB"][i] - per_split_map["HB_Equal"][i] for i in range(3)]
        out["part6_zhu_2v2_donor_reliability"][cn]["delta_UGLS_OffDiag_HB_minus_H1"] = {
            "per_split_3": [round(x, 4) for x in dh1], "mean": round(float(np.mean(dh1)), 4), "n_pos_of_3": int(sum(x > 0 for x in dh1))
        }
        out["part6_zhu_2v2_donor_reliability"][cn]["delta_UGLS_OffDiag_HB_minus_HB"] = {
            "per_split_3": [round(x, 4) for x in dhb], "mean": round(float(np.mean(dhb)), 4), "n_pos_of_3": int(sum(x > 0 for x in dhb))
        }

    # ========================================================== 7) Exact NNQP Synthetic Theorem Simulation
    print("=== 7) Exact NNQP Synthetic multi-factor + noisy theorem simulation ===", flush=True)
    out["part7_synthetic_unified_theorem"] = synthetic_nnqp_theorem_sim(rng, kkt_tracker)

    # ========================================================== 8) Exact NNQP vs V16 Clipped audit
    v16_1 = json.loads((ROOT / "04_results/tables/v16/v16_1_unified_gls.json").read_text())
    metric_diffs = {}
    for label, v17_val, v16_val in [
        ("cd4_K5_UGLS_OffDiag_HB", out["part1_cd4_11c_mean3"]["eval_H1"]["5"]["UGLS_OffDiag_HB"], v16_1["part1_cd4_11c_mean3"]["eval_H1"]["5"]["UGLS_OffDiag_HB"]),
        ("cd4_K5_UGLS_Comm_HB", out["part1_cd4_11c_mean3"]["eval_H1"]["5"]["UGLS_Comm_HB"], v16_1["part1_cd4_11c_mean3"]["eval_H1"]["5"]["UGLS_Comm_HB"]),
        ("cd4_LOCO_H1_UGLS_OffDiag_HB", out["part1_cd4_11c_mean3"]["eval_H1"]["10"]["UGLS_OffDiag_HB"], v16_1["part1_cd4_11c_mean3"]["eval_H1"]["10"]["UGLS_OffDiag_HB"]),
        ("cd4_LOCO_C0_UGLS_OffDiag_HB", out["part1_cd4_11c_mean3"]["eval_C0"]["10"]["UGLS_OffDiag_HB"], v16_1["part1_cd4_11c_mean3"]["eval_C0"]["10"]["UGLS_OffDiag_HB"]),
        ("unif8_LOCO_UGLS_OffDiag_HB", out["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]["UGLS_OffDiag_HB"], v16_1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]["UGLS_OffDiag_HB"]),
        ("cd8_McC_UGLS_OffDiag_HB", out["part3_cd8_unfiltered_5c"]["McCutcheon2023_CD8_CRISPRi"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"]["UGLS_OffDiag_HB"], v16_1["part3_cd8_unfiltered_5c"]["McCutcheon2023_CD8_CRISPRi"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"]["UGLS_OffDiag_HB"]),
        ("gold_Drv30_UGLS_OffDiag_HB", out["part5_external_gold_11c"]["mean3"]["Driver_30g"]["UGLS_OffDiag_HB"]["auroc_mean3"], v16_1["part5_external_gold_11c"]["mean3"]["Driver_30g"]["UGLS_OffDiag_HB"]["auroc_mean3"]),
        ("gold_Arce108_UGLS_OffDiag_HB", out["part5_external_gold_11c"]["mean3"]["Arce_108g"]["UGLS_OffDiag_HB"]["auroc_mean3"], v16_1["part5_external_gold_11c"]["mean3"]["Arce_108g"]["UGLS_OffDiag_HB"]["auroc_mean3"]),
    ]:
        metric_diffs[label] = {"v17_nnqp": v17_val, "v16_clipped": v16_val, "delta": round(v17_val - v16_val, 4)}
    out["part8_nnqp_vs_v16_clipped_audit"] = {
        "kkt_max_primal_viol": kkt_tracker["max_primal"],
        "kkt_max_dual_viol": kkt_tracker["max_dual"],
        "kkt_max_comp_slack": kkt_tracker["max_comp"],
        "kkt_all_lt_1e12": bool(max(kkt_tracker.values()) < 1e-12),
        "max_alpha_diff_offdiag_vs_v16": round(clip_diff_tracker["max_alpha_diff_offdiag"], 6),
        "max_alpha_diff_comm_vs_v16": round(clip_diff_tracker["max_alpha_diff_comm"], 6),
        "metric_comparison": metric_diffs,
        "max_abs_metric_delta": round(max(abs(v["delta"]) for v in metric_diffs.values()), 4),
    }
    assert out["part8_nnqp_vs_v16_clipped_audit"]["kkt_all_lt_1e12"], kkt_tracker

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V17-1 DONE", out["meta"]["elapsed_sec"], "s | KKT:", kkt_tracker, "| max_abs_delta_vs_v16:", out["part8_nnqp_vs_v16_clipped_audit"]["max_abs_metric_delta"], flush=True)


if __name__ == "__main__":
    main()
