#!/usr/bin/env python3
"""V14-2: Theorem 2 empirical proof — C-metric oblique deconfounding vs Euclidean residualization
across an expanded multi-state CD4+ nuisance basis, plus Perturb-seq target-side confounding audit.

Output: 04_results/tables/v14/v14_2_cmetric_oblique.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG

OUT_DIR = ROOT / "04_results/tables/v14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v14_2_cmetric_oblique.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
GMT_DIR = Path("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS")
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 1000


def read_gmt(fn):
    out = {}
    for line in open(GMT_DIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = [g.strip() for g in fs[2:] if g.strip()]
    return out


def c1_unit(w):
    w = np.asarray(w, dtype=np.float64)
    wc = w - w.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return float((ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k)))


def stratified_draws(strata, y, rng, nperm):
    uniq = np.unique(strata)
    bins = {u: np.flatnonzero(strata == u) for u in uniq}
    k_bin = {u: int(np.sum((strata == u) & (y == 1))) for u in uniq}
    n = len(y)
    draws = []
    for _ in range(nperm):
        samp = np.concatenate([rng.choice(bins[u], size=k_bin[u], replace=False)
                               for u in uniq if k_bin[u] > 0])
        yb = np.zeros(n, dtype=int); yb[samp] = 1
        draws.append(yb)
    return draws


def eval_gold(vec, y, mode, draws_dual, Xd_l2, Xd_states=None):
    stat = -vec if mode == "neg" else (np.abs(vec) if mode == "abs" else vec)
    r = rankdata(stat)
    auc = auc_rank(r, y)
    p_du = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws_dual])) / (1 + len(draws_dual)))
    resid_l2 = r - Xd_l2 @ np.linalg.lstsq(Xd_l2, r, rcond=None)[0]
    auc_l2 = float(roc_auc_score(y, resid_l2))
    res = {"auroc": round(auc, 4), "perm_p_dual": round(p_du, 5), "auroc_partial_l2": round(auc_l2, 4)}
    if Xd_states is not None:
        resid_st = r - Xd_states @ np.linalg.lstsq(Xd_states, r, rcond=None)[0]
        res["auroc_partial_l2_and_states"] = round(float(roc_auc_score(y, resid_st)), 4)
    return res


def build_treg_vs_conv_gse179609(sym2, ens2):
    """Independent dense Treg vs Conventional CD4+ contrast from GSE179609 bulk RNA-seq."""
    gdir = ROOT / "01_data/raw_ext/gse179609"
    meta = pd.read_csv(gdir / "cd4_meta_clean.tsv", sep="\t")
    expr = pd.read_csv(gdir / "GSE179609_CD4bulk_log2bc.csv.gz")
    treg_s = [s for s in meta[meta["cell subset"] == "CD4_Treg"]["title"].astype(str) if s in expr.columns]
    conv_s = [s for s in meta[meta["cell subset"].isin(["CD4_BulkNaive", "CD4_BulkNonNaive"])]["title"].astype(str)
              if s in expr.columns]
    # Map by Ensembl ID first, fallback to geneSymbol
    ens_map = {e: i for i, e in enumerate(ens2)}
    sym_map = {s: i for i, s in enumerate(sym2)}
    ids = expr["id"].astype(str).str.split(".").str[0].tolist()
    syms = expr["geneSymbol"].astype(str).tolist()
    X_tr = expr[treg_s].to_numpy(dtype=np.float64)
    X_cv = expr[conv_s].to_numpy(dtype=np.float64)
    m1, m0 = X_tr.mean(axis=1), X_cv.mean(axis=1)
    v1, v0 = X_tr.var(axis=1, ddof=1), X_cv.var(axis=1, ddof=1)
    se = np.sqrt(np.maximum(v1 / len(treg_s) + v0 / len(conv_s), 1e-12))
    tstat = (m1 - m0) / se
    w = np.zeros(len(sym2), dtype=np.float64)
    seen = np.zeros(len(sym2), dtype=bool)
    for row_i, (eid, gs) in enumerate(zip(ids, syms)):
        ix = ens_map.get(eid, sym_map.get(gs, -1))
        if ix >= 0 and not seen[ix] and np.isfinite(tstat[row_i]):
            w[ix] = float(tstat[row_i])
            seen[ix] = True
    return c1_unit(w), {"n_treg": len(treg_s), "n_conv": len(conv_s), "n_mapped": int(seen.sum())}


def score_space_corr_stats(At, W, V_nuis):
    """Return max & mean |Pearson corr(At @ w_k, At @ v_j)| across all cohorts k and nuisances j,
    plus consensus score vs each nuisance score."""
    S_w = At @ W.T         # n x K
    S_v = At @ V_nuis      # n x m
    S_w_z = (S_w - S_w.mean(0, keepdims=True)) / np.maximum(S_w.std(0, keepdims=True), 1e-12)
    S_v_z = (S_v - S_v.mean(0, keepdims=True)) / np.maximum(S_v.std(0, keepdims=True), 1e-12)
    C_mat = (S_w_z.T @ S_v_z) / At.shape[0]  # K x m
    s_cons = S_w_z.mean(axis=1)
    s_cons_z = zscore(s_cons)
    c_cons = (s_cons_z @ S_v_z) / At.shape[0]
    return {
        "max_abs_cohort_corr": float(np.max(np.abs(C_mat))),
        "mean_abs_cohort_corr": float(np.mean(np.abs(C_mat))),
        "max_abs_consensus_corr": float(np.max(np.abs(c_cons))),
        "per_nuisance_consensus_corr": [round(float(x), 6) for x in c_cons],
    }


def eval_panel_loco_and_agree(At, C_reg, W_proj, S1_unres):
    """Compute 11-cohort mean55 pairwise Spearman, 11-fold LOCO (both vs unresidualized S1 and vs
    projected S_proj) for Equal-C1 and PerturbGLS_Closed / PerturbGLS_FA."""
    K = W_proj.shape[0]
    S_p = np.column_stack([zscore(At @ W_proj[k]) for k in range(K)])
    R = V.rho_mat(S_p)
    iu = np.triu_indices(K, 1)
    mean55 = float(R[iu].mean())

    # Precompute C-unit normalized W_proj and full Gram
    CW = C_reg @ W_proj.T
    cn = np.sqrt(np.maximum(np.sum(W_proj.T * CW, axis=0), 1e-12))
    Wc = W_proj / cn[:, None]
    G = (Wc @ C_reg) @ Wc.T
    G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
    S_c = (At @ Wc.T)

    loco_vs_proj = {"Equal": [], "PerturbGLS_Closed": [], "PerturbGLS_FA": []}
    loco_vs_unres = {"Equal": [], "PerturbGLS_Closed": [], "PerturbGLS_FA": []}
    for h in range(K):
        tr = [i for i in range(K) if i != h]
        G_tr = G[np.ix_(tr, tr)]
        th, ps = PG.minres_single_factor(G_tr)
        al_cl = PG.weights_from_theta_psi(th, ps, gamma=1.0 / (len(tr) - 1.0))
        al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(len(tr) - 2.0, 0.5))
        s_eq = S_p[:, tr].mean(axis=1)
        s_cl = S_c[:, tr] @ al_cl
        s_fa = S_c[:, tr] @ al_fa
        for nm, sv in [("Equal", s_eq), ("PerturbGLS_Closed", s_cl), ("PerturbGLS_FA", s_fa)]:
            loco_vs_proj[nm].append(float(spearmanr(sv, S_p[:, h]).statistic))
            loco_vs_unres[nm].append(float(spearmanr(sv, S1_unres[:, h]).statistic))
    # Full 11-cohort consensus vectors
    th_all, ps_all = PG.minres_single_factor(G)
    al_cl_all = PG.weights_from_theta_psi(th_all, ps_all, gamma=1.0 / (K - 1.0))
    al_fa_all = PG.weights_from_theta_psi(th_all, ps_all, gamma=0.5 / max(K - 2.0, 0.5))
    cons = {
        "Equal": S_p.mean(axis=1),
        "PerturbGLS_Closed": S_c @ al_cl_all,
        "PerturbGLS_FA": S_c @ al_fa_all,
    }
    return {
        "mean55_pairwise_spearman": round(mean55, 4),
        "loco_vs_projected_heldout": {k: round(float(np.mean(v)), 4) for k, v in loco_vs_proj.items()},
        "loco_vs_unresidualized_heldout": {k: round(float(np.mean(v)), 4) for k, v in loco_vs_unres.items()},
    }, cons


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud12 = V.load_v12()
    sym2, ens2 = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G = len(sym2)
    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    order11 = aud12["mix_order"]

    # Build independent nuisance vectors (ZERO overlap with Zhu 2026 or 11 aging cohorts!)
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w

    v_nm_dense = c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"])
    v_nm_mark = c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"])
    v_act_il2 = c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"])
    v_act_tnf = c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"])
    v_treg, treg_meta = build_treg_vs_conv_gse179609(sym2, ens2)

    gobp = read_gmt("GO_Biological_Process_2023.gmt")
    cyto_genes = set()
    for term in ["T Cell Mediated Cytotoxicity (GO:0001913)",
                 "Natural Killer Cell Mediated Cytotoxicity (GO:0042267)",
                 "Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912)"]:
        cyto_genes.update(gobp.get(term, []))
    w_cyto = np.array([1.0 if g in cyto_genes else 0.0 for g in sym2], dtype=np.float64)
    v_cyto = c1_unit(w_cyto)

    v_ifn = c1_unit(c1_unit(progs["IFN"]["Hallmark_IFN_alpha"]) + c1_unit(progs["IFN"]["Hallmark_IFN_gamma"]))

    V_bases = {
        "Base4_NM_Act": (["NM_dense", "NM_markers", "Act_IL2", "Act_TNF"],
                         np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf])),
        "Expanded6_NM_Act_Treg_Cyto": (
            ["NM_dense", "NM_markers", "Act_IL2", "Act_TNF", "Treg_vs_Conv", "GO_Cytotoxicity"],
            np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf, v_treg, v_cyto])
        ),
        "Expanded7_PlusIFN": (
            ["NM_dense", "NM_markers", "Act_IL2", "Act_TNF", "Treg_vs_Conv", "GO_Cytotoxicity", "IFN_Hallmark"],
            np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf, v_treg, v_cyto, v_ifn])
        ),
    }

    # Gold standards & expression axis
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", []))
    pd1_genes = set(react.get("PD-1 Signaling", []))
    gold_sets = {
        "Suite4_Driver_30g": (drv_genes, "neg"),
        "Arce2025_CRISPR_108g": (arce_genes, "abs"),
        "Reactome_TCR_65g": (tcr_genes, "abs"),
        "Reactome_PD1_20g": (pd1_genes, "abs"),
    }

    X, M = V.C.load_screen()
    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "treg_gse179609_meta": treg_meta,
                 "n_cyto_genes_on_axis": int(w_cyto.sum())},
        "theorem2_exact_orthogonality_assertion": {},
        "deconfounding_comparison": {},
        "target_side_state_confounding": {},
    }

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        n = len(tn)
        At = PG.row_center_matrix(A)
        C_raw, C_reg = PG.compute_response_cov(A, eps=1e-4)
        S1_unres = np.column_stack([zscore(At @ W1_11[k]) for k in range(W1_11.shape[0])])

        # Dual stratification & target-side state covariates
        l2 = np.linalg.norm(A, axis=1)
        rl2 = rankdata(l2).astype(float)
        Xd_l2 = np.column_stack([np.ones(n), rl2])
        s_nm_t = zscore(At @ v_nm_dense)
        s_act_t = zscore(At @ c1_unit(v_act_il2 + v_act_tnf))
        s_treg_t = zscore(At @ v_treg)
        Xd_states = np.column_stack([
            np.ones(n), rl2,
            rankdata(s_nm_t), rankdata(np.abs(s_nm_t)),
            rankdata(s_act_t), rankdata(np.abs(s_act_t)),
            rankdata(s_treg_t), rankdata(np.abs(s_treg_t)),
        ])
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        st_dual = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy() * 5 + \
                  pd.qcut(pd.Series(l2).rank(method="first"), 5, labels=False).to_numpy()

        draws_map = {}
        y_map = {}
        for gname, (gset, _) in gold_sets.items():
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            y_map[gname] = y
            draws_map[gname] = stratified_draws(st_dual, y, rng, NPERM)

        out["theorem2_exact_orthogonality_assertion"][cn] = {}
        out["deconfounding_comparison"][cn] = {}

        # Unresidualized baseline first
        m_unres, cons_unres = eval_panel_loco_and_agree(At, C_reg, W1_11, S1_unres)
        gold_unres = {
            gn: {cm: eval_gold(cons_unres[cm], y_map[gn], gold_sets[gn][1], draws_map[gn], Xd_l2, Xd_states)
                 for cm in ["Equal", "PerturbGLS_Closed", "PerturbGLS_FA"]}
            for gn in gold_sets
        }
        out["deconfounding_comparison"][cn]["Unresidualized"] = {
            "agreement_and_loco": m_unres, "external_gold": gold_unres
        }

        for bname, (vnames, V_mat) in V_bases.items():
            W_euc = PG.euclidean_residualize(W1_11, V_mat)
            W_c0 = PG.c_oblique_project(W1_11, C_raw, V_mat, eps=0.0)   # exact eps=0
            W_creg = PG.c_oblique_project(W1_11, C_reg, V_mat, eps=0.0) # already regularized C_reg

            st_unres = score_space_corr_stats(At, W1_11, V_mat)
            st_euc = score_space_corr_stats(At, W_euc, V_mat)
            st_c0 = score_space_corr_stats(At, W_c0, V_mat)
            st_creg = score_space_corr_stats(At, W_creg, V_mat)

            # Theorem 2 exact assertion!
            assert st_c0["max_abs_cohort_corr"] < 1e-10, \
                f"Theorem 2 violation on {cn}/{bname}: max_abs={st_c0['max_abs_cohort_corr']}"

            # Score-space variance removed (1 - Var(At w_proj)/Var(At w_raw))
            var_raw = np.var(At @ W1_11.T, axis=0)
            var_euc_rem = float(np.mean(1.0 - np.var(At @ W_euc.T, axis=0) / np.maximum(var_raw, 1e-12)))
            var_c_rem = float(np.mean(1.0 - np.var(At @ W_creg.T, axis=0) / np.maximum(var_raw, 1e-12)))

            out["theorem2_exact_orthogonality_assertion"][cn][bname] = {
                "nuisance_names": vnames,
                "unresidualized": st_unres,
                "euclidean_proj": st_euc,
                "c_oblique_exact_eps0": st_c0,
                "c_oblique_reg_1e4": st_creg,
                "assertion_exact_lt_1e10": bool(st_c0["max_abs_cohort_corr"] < 1e-10),
                "mean_score_var_removed_euc": round(var_euc_rem, 4),
                "mean_score_var_removed_coblique": round(var_c_rem, 4),
            }

            m_euc, cons_euc = eval_panel_loco_and_agree(At, C_reg, W_euc, S1_unres)
            m_cob, cons_cob = eval_panel_loco_and_agree(At, C_reg, W_creg, S1_unres)
            gold_euc = {
                gn: {cm: eval_gold(cons_euc[cm], y_map[gn], gold_sets[gn][1], draws_map[gn], Xd_l2, Xd_states)
                     for cm in ["Equal", "PerturbGLS_Closed", "PerturbGLS_FA"]}
                for gn in gold_sets
            }
            gold_cob = {
                gn: {cm: eval_gold(cons_cob[cm], y_map[gn], gold_sets[gn][1], draws_map[gn], Xd_l2, Xd_states)
                     for cm in ["Equal", "PerturbGLS_Closed", "PerturbGLS_FA"]}
                for gn in gold_sets
            }
            out["deconfounding_comparison"][cn][bname] = {
                "Euclidean": {"agreement_and_loco": m_euc, "external_gold": gold_euc},
                "C_Oblique": {"agreement_and_loco": m_cob, "external_gold": gold_cob},
            }
            print(f"  [{cn:8s} | {bname:26s}] score-corr max: unres={st_unres['max_abs_cohort_corr']:.3f} "
                  f"Euc={st_euc['max_abs_cohort_corr']:.3f} C-Obl(0)={st_c0['max_abs_cohort_corr']:.2e} "
                  f"C-Obl(reg)={st_creg['max_abs_cohort_corr']:.4f} | "
                  f"S4(PG_FA): Euc={gold_euc['Suite4_Driver_30g']['PerturbGLS_FA']['auroc']:.4f} "
                  f"C-Obl={gold_cob['Suite4_Driver_30g']['PerturbGLS_FA']['auroc']:.4f} | "
                  f"Arce(PG_FA): Euc={gold_euc['Arce2025_CRISPR_108g']['PerturbGLS_FA']['auroc']:.4f} "
                  f"C-Obl={gold_cob['Arce2025_CRISPR_108g']['PerturbGLS_FA']['auroc']:.4f}", flush=True)

        # ---- Target-side filtering: drop top 10% and top 20% strongest NM/Activation shift targets
        state_mag = np.maximum(np.abs(s_nm_t), np.abs(s_act_t))
        out["target_side_state_confounding"][cn] = {}
        _, cons_cob6 = eval_panel_loco_and_agree(
            At, C_reg, PG.c_oblique_project(W1_11, C_reg, V_bases["Expanded6_NM_Act_Treg_Cyto"][1], eps=0.0), S1_unres
        )
        vecs_check = {
            "C1_Unres": cons_unres["Equal"],
            "PerturbGLS_FA_Unres": cons_unres["PerturbGLS_FA"],
            "C_Oblique6_C1": cons_cob6["Equal"],
            "C_Oblique6_PerturbGLS_FA": cons_cob6["PerturbGLS_FA"],
        }
        for drop_pct in [0, 10, 20]:
            keep = np.ones(n, dtype=bool) if drop_pct == 0 else (state_mag <= np.quantile(state_mag, 1.0 - drop_pct / 100.0))
            sub_res = {"n_targets": int(keep.sum())}
            st_sub = pd.qcut(pd.Series(tg_expr[keep]).rank(method="first"), 5, labels=False).to_numpy() * 5 + \
                     pd.qcut(pd.Series(l2[keep]).rank(method="first"), 5, labels=False).to_numpy()
            Xd_sub = np.column_stack([np.ones(int(keep.sum())), rankdata(l2[keep])])
            for gn in ["Suite4_Driver_30g", "Arce2025_CRISPR_108g"]:
                y_sub = y_map[gn][keep]
                dr_sub = stratified_draws(st_sub, y_sub, rng, NPERM)
                sub_res[gn] = {
                    "n_pos": int(y_sub.sum()),
                    "methods": {vn: eval_gold(v[keep], y_sub, gold_sets[gn][1], dr_sub, Xd_sub)
                                for vn, v in vecs_check.items()},
                }
            out["target_side_state_confounding"][cn][f"drop_top{drop_pct}pct_NM_Act_targets"] = sub_res

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V14-2 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
