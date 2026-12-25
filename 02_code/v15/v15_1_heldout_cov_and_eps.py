#!/usr/bin/env python3
"""V15-1: Strict held-out target covariance C^(-S) verification (excluding all 30 T-cell
regulators + all 108 Arce 2025 CRISPR hits before estimating C) and unrounded epsilon
sensitivity sweep (eps in {0, 1e-5, 1e-4, 1e-3, 1e-2}).

Output: 04_results/tables/v15/v15_1_heldout_cov_and_eps.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG
import v14_2_cmetric_oblique as V142

OUT_DIR = ROOT / "04_results/tables/v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v15_1_heldout_cov_and_eps.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
GMT_DIR = Path("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS")
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 2000

SEN_MTOR_GENES = {"MTOR", "RPTOR", "EZH2", "CDKN2A", "TP53", "NFKB1", "RELA", "CDKN1A", "CDKN2B"}


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    w = np.asarray(w, dtype=np.float64)
    wc = w - w.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return float((ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k)))


def eval_vec(vec, y, mode, draws):
    stat = -vec if mode == "neg" else (np.abs(vec) if mode == "abs" else vec)
    r = rankdata(stat)
    auc = auc_rank(r, y)
    p = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws])) / (1 + len(draws)))
    return {"auroc": round(auc, 4), "perm_p_dual": round(p, 5)}


def fit_consensus_with_cov(At, C_use, W1, V_nuis=None):
    """Fit C-Oblique (if V_nuis given) + Equal / PerturbGLS_Closed / PerturbGLS_FA / PerturbGLS_Soft
    strictly using C_use (never touching any target labels)."""
    if V_nuis is not None:
        W_work = PG.c_oblique_project(W1, C_use, V_nuis)
    else:
        W_work = W1.copy()
    K = W_work.shape[0]
    S_eq_cols = np.column_stack([zscore(At @ W_work[k]) for k in range(K)])
    s_eq = S_eq_cols.mean(axis=1)

    CW = C_use @ W_work.T
    cn = np.sqrt(np.maximum(np.sum(W_work.T * CW, axis=0), 1e-12))
    Wc = W_work / cn[:, None]
    G = (Wc @ C_use) @ Wc.T
    G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
    Sc = At @ Wc.T

    th, ps = PG.minres_single_factor(G)
    al_cl = PG.weights_from_theta_psi(th, ps, gamma=1.0 / (K - 1.0))
    al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(K - 2.0, 0.5))
    # PerturbGLS_Soft: blend PerturbGLS_Closed (0.5) with leading positive eigenvector of G (0.5)
    evals, evecs = np.linalg.eigh(G)
    v1 = evecs[:, -1]
    if v1.sum() < 0:
        v1 = -v1
    v1 = np.maximum(v1, 0.0)
    v1 = v1 / max(v1.sum(), 1e-12)
    al_soft = 0.5 * al_cl + 0.5 * v1
    al_soft = al_soft / al_soft.sum()

    return W_work, {
        "Equal": s_eq,
        "PerturbGLS_Closed": Sc @ al_cl,
        "PerturbGLS_FA": Sc @ al_fa,
        "PerturbGLS_Soft": Sc @ al_soft,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, _ = V.load_v12()
    sym2, ens2 = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)
    _, W1_11, _, _ = V.get_weights(z12, "mix")
    X, M = V.C.load_screen()

    # Load 30-gene T-cell regulators + 108-gene Arce hits
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    tc_all = set(tc.gene.tolist())
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    eval_union = tc_all | arce_genes

    # Build Expanded6 nuisance basis (exact match to V14-2 / V14-4)
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G_dim, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w
    v_nm_dense = c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"])
    v_nm_mark = c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"])
    v_act_il2 = c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"])
    v_act_tnf = c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"])
    v_treg, _ = V142.build_treg_vs_conv_gse179609(sym2, ens2)
    gobp = V142.read_gmt("GO_Biological_Process_2023.gmt")
    cyto_genes = set()
    for term in ["T Cell Mediated Cytotoxicity (GO:0001913)",
                 "Natural Killer Cell Mediated Cytotoxicity (GO:0042267)",
                 "Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912)"]:
        cyto_genes.update(gobp.get(term, []))
    v_cyto = c1_unit(np.array([1.0 if g in cyto_genes else 0.0 for g in sym2], dtype=np.float64))
    V_exp6 = np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf, v_treg, v_cyto])
    V_base4 = np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf])

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "n_tc_all_genes": len(tc_all), "n_arce_genes": len(arce_genes),
                 "n_union_excluded_symbols": len(eval_union)},
        "part1_heldout_covariance_C_minus_S": {},
        "part2_epsilon_sensitivity": {},
    }

    eps_grid = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        At = PG.row_center_matrix(A)
        n_tot = len(tn)
        excl_mask = np.array([t in eval_union for t in tn], dtype=bool)
        keep_mask = ~excl_mask

        y_drv = np.array([1 if t in drv_genes else 0 for t in tn], dtype=int)
        y_sen = np.array([1 if t in SEN_MTOR_GENES else 0 for t in tn], dtype=int)
        y_arce = np.array([1 if t in arce_genes else 0 for t in tn], dtype=int)

        # 25-bin dual strata (5 expr x 5 ||a_t||_2)
        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        b_ex = pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy()
        b_l2 = pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy()
        strata = b_ex * 5 + b_l2
        draws_drv = V142.stratified_draws(strata, y_drv, rng, NPERM)
        draws_sen = V142.stratified_draws(strata, y_sen, rng, NPERM)
        draws_arce = V142.stratified_draws(strata, y_arce, rng, NPERM)

        # Full C vs Held-out C^(-S)
        C_full_raw, C_full_reg = PG.compute_response_cov(A, eps=1e-4)
        C_ho_raw, C_ho_reg = PG.compute_response_cov(A[keep_mask], eps=1e-4)

        _, cons_full_base = fit_consensus_with_cov(At, C_full_reg, W1_11, V_nuis=None)
        _, cons_ho_base = fit_consensus_with_cov(At, C_ho_reg, W1_11, V_nuis=None)
        W_full_c6, cons_full_c6 = fit_consensus_with_cov(At, C_full_reg, W1_11, V_nuis=V_exp6)
        W_ho_c6, cons_ho_c6 = fit_consensus_with_cov(At, C_ho_reg, W1_11, V_nuis=V_exp6)

        rec = {
            "n_total_targets": n_tot,
            "n_excluded_targets": int(excl_mask.sum()),
            "n_kept_for_C_minus_S": int(keep_mask.sum()),
            "n_drv_onscreen": int(y_drv.sum()),
            "n_sen_onscreen": int(y_sen.sum()),
            "n_arce_onscreen": int(y_arce.sum()),
            "score_spearman_full_vs_heldout": {
                "PerturbGLS_FA": round(float(spearmanr(cons_full_base["PerturbGLS_FA"], cons_ho_base["PerturbGLS_FA"]).statistic), 6),
                "PerturbGLS_Soft": round(float(spearmanr(cons_full_base["PerturbGLS_Soft"], cons_ho_base["PerturbGLS_Soft"]).statistic), 6),
                "CObl6_Equal": round(float(spearmanr(cons_full_c6["Equal"], cons_ho_c6["Equal"]).statistic), 6),
                "CObl6_PG_FA": round(float(spearmanr(cons_full_c6["PerturbGLS_FA"], cons_ho_c6["PerturbGLS_FA"]).statistic), 6),
            },
            "heldout_score_space_leakage_on_all_targets": {
                "CObl6_C_full_eps1e4": V142.score_space_corr_stats(At, W_full_c6, V_exp6),
                "CObl6_C_minus_S_eps1e4": V142.score_space_corr_stats(At, W_ho_c6, V_exp6),
            },
            "benchmarks": {
                "Driver_30g": {
                    "PG_FA_full": eval_vec(cons_full_base["PerturbGLS_FA"], y_drv, "neg", draws_drv),
                    "PG_FA_heldout": eval_vec(cons_ho_base["PerturbGLS_FA"], y_drv, "neg", draws_drv),
                    "CObl6_Eq_full": eval_vec(cons_full_c6["Equal"], y_drv, "neg", draws_drv),
                    "CObl6_Eq_heldout": eval_vec(cons_ho_c6["Equal"], y_drv, "neg", draws_drv),
                    "CObl6_PG_FA_full": eval_vec(cons_full_c6["PerturbGLS_FA"], y_drv, "neg", draws_drv),
                    "CObl6_PG_FA_heldout": eval_vec(cons_ho_c6["PerturbGLS_FA"], y_drv, "neg", draws_drv),
                },
                "Sen_mTOR_subgroup": {
                    "CObl6_Eq_full": eval_vec(cons_full_c6["Equal"], y_sen, "neg", draws_sen),
                    "CObl6_Eq_heldout": eval_vec(cons_ho_c6["Equal"], y_sen, "neg", draws_sen),
                    "CObl6_PG_FA_full": eval_vec(cons_full_c6["PerturbGLS_FA"], y_sen, "neg", draws_sen),
                    "CObl6_PG_FA_heldout": eval_vec(cons_ho_c6["PerturbGLS_FA"], y_sen, "neg", draws_sen),
                },
                "Arce_108g": {
                    "PG_Soft_full": eval_vec(cons_full_base["PerturbGLS_Soft"], y_arce, "abs", draws_arce),
                    "PG_Soft_heldout": eval_vec(cons_ho_base["PerturbGLS_Soft"], y_arce, "abs", draws_arce),
                    "PG_Closed_full": eval_vec(cons_full_base["PerturbGLS_Closed"], y_arce, "abs", draws_arce),
                    "PG_Closed_heldout": eval_vec(cons_ho_base["PerturbGLS_Closed"], y_arce, "abs", draws_arce),
                    "CObl6_PG_FA_full": eval_vec(cons_full_c6["PerturbGLS_FA"], y_arce, "abs", draws_arce),
                    "CObl6_PG_FA_heldout": eval_vec(cons_ho_c6["PerturbGLS_FA"], y_arce, "abs", draws_arce),
                },
            },
        }
        # Compute max absolute AUROC delta across all comparisons in this condition
        deltas = []
        for bk, bmap in rec["benchmarks"].items():
            for mk in bmap:
                if mk.endswith("_full"):
                    hmk = mk[:-5] + "_heldout"
                    deltas.append(abs(bmap[mk]["auroc"] - bmap[hmk]["auroc"]))
        rec["max_abs_auroc_delta_full_vs_heldout"] = round(float(max(deltas)), 4)
        out["part1_heldout_covariance_C_minus_S"][cn] = rec

        # Part 2: Unrounded epsilon sensitivity sweep on Expanded6
        eps_recs = {}
        tr_avg = float(np.trace(C_full_raw) / C_full_raw.shape[0])
        for eps in eps_grid:
            C_e = C_full_raw if eps == 0.0 else (C_full_raw + eps * tr_avg * np.eye(C_full_raw.shape[0]))
            W_e, cons_e = fit_consensus_with_cov(At, C_e, W1_11, V_nuis=V_exp6)
            lk = V142.score_space_corr_stats(At, W_e, V_exp6)
            S_p = np.column_stack([zscore(At @ W_e[k]) for k in range(W_e.shape[0])])
            R = V.rho_mat(S_p)
            iu = np.triu_indices(W_e.shape[0], 1)
            eps_key = f"{eps:.0e}" if eps > 0 else "0"
            eps_recs[eps_key] = {
                "eps": eps,
                "max_abs_cohort_corr_exact": lk["max_abs_cohort_corr"],
                "mean_abs_cohort_corr_exact": lk["mean_abs_cohort_corr"],
                "max_abs_consensus_corr_exact": lk["max_abs_consensus_corr"],
                "mean55": round(float(R[iu].mean()), 4),
                "driver_CObl6_PG_FA": eval_vec(cons_e["PerturbGLS_FA"], y_drv, "neg", draws_drv),
                "sen_CObl6_PG_FA": eval_vec(cons_e["PerturbGLS_FA"], y_sen, "neg", draws_sen),
                "arce_CObl6_PG_FA": eval_vec(cons_e["PerturbGLS_FA"], y_arce, "abs", draws_arce),
            }
        out["part2_epsilon_sensitivity"][cn] = eps_recs

    # Summary across 3 conditions
    out["summary"] = {
        "max_abs_auroc_delta_across_all_conds": max(
            out["part1_heldout_covariance_C_minus_S"][cn]["max_abs_auroc_delta_full_vs_heldout"] for cn in V.C.CONDS
        ),
        "eps1e4_max_abs_cohort_corr_by_cond": {
            cn: out["part2_epsilon_sensitivity"][cn]["1e-04"]["max_abs_cohort_corr_exact"] for cn in V.C.CONDS
        },
        "eps1e4_max_abs_cohort_corr_max3": max(
            out["part2_epsilon_sensitivity"][cn]["1e-04"]["max_abs_cohort_corr_exact"] for cn in V.C.CONDS
        ),
        "eps0_max_abs_cohort_corr_max3": max(
            out["part2_epsilon_sensitivity"][cn]["0"]["max_abs_cohort_corr_exact"] for cn in V.C.CONDS
        ),
        "heldout_C_minus_S_max_abs_cohort_corr_max3": max(
            out["part1_heldout_covariance_C_minus_S"][cn]["heldout_score_space_leakage_on_all_targets"]["CObl6_C_minus_S_eps1e4"]["max_abs_cohort_corr"]
            for cn in V.C.CONDS
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    V.save_json(OUT, out)
    print("V15-1 DONE", out["summary"], flush=True)


if __name__ == "__main__":
    main()
