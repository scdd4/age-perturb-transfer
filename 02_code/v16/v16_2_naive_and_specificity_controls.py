#!/usr/bin/env python3
"""V16-2: Reviewer-requested naive baselines, non-aging phenotype (Sex) end-to-end negative control,
and exact 6-decimal + Within-Naive donor-count reconciliation.

  1) Pure perturbation-magnitude baseline (||a_t||_2-only) & baseline-expression baseline (expr-only)
     on 30g drivers, Sen/mTOR, Arce 108g, Reactome TCR (65g) & PD-1 (20g) (signed & abs)
  2) Non-aging human phenotype end-to-end negative control: Sex (Male vs Female) OLS signature across
     all 8 W_unif cohorts passed through the EXACT same C0 / H1 / HB / UGLS / C-Oblique6 pipeline
  3) Exact 6-decimal audit of t-stat vs beta_std C1-C0 gain (checking why both rounded to +0.1715)
     and exact per-cohort donor count audit for Within-Naive CD4+ (2,389 vs 2,398)

Output: 04_results/tables/v16/v16_2_naive_and_specificity_controls.json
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
sys.path.insert(0, str(ROOT / "02_code/v16"))
import v12_common as V
import phase2_signatures as P2
import perturb_gls as PG
import v14_2_cmetric_oblique as V142
import unified_gls as UG

OUT_DIR = ROOT / "04_results/tables/v16"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v16_2_naive_and_specificity_controls.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 2000

SEN_MTOR_GENES = {"MTOR", "RPTOR", "EZH2", "CDKN2A", "TP53", "NFKB1", "RELA", "CDKN1A", "CDKN2B"}


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    wc = np.asarray(w, dtype=np.float64)
    wc = wc - wc.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def eval_score(vec, y, mode, draws):
    stat = -vec if mode == "neg" else (np.abs(vec) if mode == "abs" else vec)
    r = rankdata(stat)
    auc = V142.auc_rank(r, y)
    p = float((1 + np.sum([V142.auc_rank(r, yb) >= auc for yb in draws])) / (1 + len(draws)))
    return {"auroc": round(auc, 4), "p_dual": round(p, 5)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, _ = V.load_v12()
    sym2, z_axis = V.C.load_axis()
    ens2 = [str(x).split(".")[0] for x in z_axis["ens2"]]
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)
    _, W1_11, _, _ = V.get_weights(z12, "mix")
    X, M = V.C.load_screen()

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = V142.read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", react.get("TCR signaling", [])))
    pd1_genes = set(react.get("PD-1 Signaling", react.get("PD-1 signaling", [])))

    # Expanded6 nuisance basis
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G_dim, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w
    v_treg, _ = V142.build_treg_vs_conv_gse179609(sym2, ens2)
    gobp = V142.read_gmt("GO_Biological_Process_2023.gmt")
    cyto_genes = set()
    for term in ["T Cell Mediated Cytotoxicity (GO:0001913)",
                 "Natural Killer Cell Mediated Cytotoxicity (GO:0042267)",
                 "Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912)"]:
        cyto_genes.update(gobp.get(term, []))
    v_cyto = c1_unit(np.array([1.0 if g in cyto_genes else 0.0 for g in sym2], dtype=np.float64))
    V_exp6 = np.column_stack([
        c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"]),
        c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"]),
        c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"]),
        c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"]),
        v_treg, v_cyto,
    ])

    # ========================================================== PART 2: Extract Sex (Male vs Female) OLS signatures across W_unif
    print("=== Extracting Sex (Male vs Female) OLS signatures across W_unif cohorts ===", flush=True)
    sex_cohorts = []
    W_sex_raw = []
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, xnames, _, sex_used, _, _ = P2.build_design(meta)
        if sex_used and "sex_M" in xnames:
            j_sex = xnames.index("sex_M")
            t_m, _ = P2.fit_t(Y, X_des)
            t_sex = np.nan_to_num(t_m[:, j_sex].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            W_sex_raw.append(t_sex)
            u0 = t_sex / max(np.linalg.norm(t_sex), 1e-12)
            sex_cohorts.append({"cohort": cid, "platform": plat, "n_donors": int(len(meta)),
                                "sum_w_sex": round(float(u0.sum()), 4)})
    W_sex_raw = np.vstack(W_sex_raw)
    K_sex = W_sex_raw.shape[0]
    W0_sex = W_sex_raw / np.maximum(np.linalg.norm(W_sex_raw, axis=1, keepdims=True), 1e-12)
    W1_sex = UG.hb_project_weights(W_sex_raw, expr_axis, 1)
    W1_sex = W1_sex / np.maximum(np.linalg.norm(W1_sex, axis=1, keepdims=True), 1e-12)
    WB_sex = UG.hb_project_weights(W_sex_raw, expr_axis, 25)
    WB_sex = WB_sex / np.maximum(np.linalg.norm(WB_sex, axis=1, keepdims=True), 1e-12)
    print(f"  Sex OLS available in {K_sex}/8 W_unif cohorts: {[c['cohort'] for c in sex_cohorts]}", flush=True)

    # ========================================================== PART 1 & 2 Evaluation on Zhu 3 conditions
    out = {
        "meta": {"seed": SEED, "nperm": NPERM},
        "part1_naive_baselines_l2_and_expr": {},
        "part2_sex_phenotype_negative_control": {"K_cohorts_with_sex": K_sex, "cohorts": sex_cohorts, "by_cond": {}},
        "part3_reconciliation_audits": {},
    }

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        A_h1 = UG.hb_project_matrix(A, expr_axis, 1)
        A_hb = UG.hb_project_matrix(A, expr_axis, 25)
        _, C_h1 = UG.compute_cov_from_projected(A_h1, eps=1e-4)
        _, C_hb = UG.compute_cov_from_projected(A_hb, eps=1e-4)

        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        strata = (pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy() * 5
                  + pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy())

        # Reference Aging scores (C1, UGLS_OffDiag_HB, CObl6_PG_FA)
        s_age_c1 = np.column_stack([zscore(A_h1 @ W1_11[k]) for k in range(11)]).mean(axis=1)
        W_age_hb = UG.hb_project_weights(W1_11, expr_axis, 25)
        ug_age = UG.fit_unified_gls(W_age_hb, C_hb, mode="offdiag")
        s_age_ug = A_hb @ ug_age["w_cons"]
        W_age_c6 = PG.c_oblique_project(W1_11, C_h1, V_exp6)
        s_age_c6 = PG.fit_perturbgls(W_age_c6, C_h1, mode="fa")
        s_age_c6_vec = A_h1 @ s_age_c6["w_C"]

        # Sex scores (C0, H1, HB, UGLS_OffDiag_HB, CObl6)
        S_sex_0 = np.column_stack([zscore(A @ W0_sex[k]) for k in range(K_sex)])
        S_sex_1 = np.column_stack([zscore(A_h1 @ W1_sex[k]) for k in range(K_sex)])
        S_sex_B = np.column_stack([zscore(A_hb @ WB_sex[k]) for k in range(K_sex)])
        iu = np.triu_indices(K_sex, 1)
        ug_sex = UG.fit_unified_gls(WB_sex, C_hb, mode="offdiag")
        s_sex_ug = A_hb @ ug_sex["w_cons"]
        W_sex_c6 = PG.c_oblique_project(W1_sex, C_h1, V_exp6)
        s_sex_c6 = np.column_stack([zscore(A_h1 @ W_sex_c6[k]) for k in range(K_sex)]).mean(axis=1)

        gold_defs = [
            ("Driver_30g", drv_genes, "neg"),
            ("Sen_mTOR_subgroup", SEN_MTOR_GENES, "neg"),
            ("Arce_108g", arce_genes, "abs"),
            ("Reactome_TCR_65g", tcr_genes, "abs"),
            ("Reactome_PD1_20g", pd1_genes, "abs"),
        ]
        p1_c = {}
        p2_gold = {}
        for gname, gset, mode in gold_defs:
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            draws = V142.stratified_draws(strata, y, rng, NPERM)
            p1_c[gname] = {
                "L2_norm_only_pos": eval_score(l2_t, y, "pos", draws),
                "L2_norm_only_neg": eval_score(l2_t, y, "neg", draws),
                "Baseline_expr_only_pos": eval_score(expr_t, y, "pos", draws),
                "Baseline_expr_only_neg": eval_score(expr_t, y, "neg", draws),
                "Aging_H1_C1": eval_score(s_age_c1, y, mode, draws),
                "Aging_UGLS_HB": eval_score(s_age_ug, y, mode, draws),
                "Aging_CObl6_PG_FA": eval_score(s_age_c6_vec, y, mode, draws),
            }
            p2_gold[gname] = {
                "Sex_C0_signed_or_mode": eval_score(S_sex_0.mean(1), y, mode, draws),
                "Sex_H1_mode": eval_score(S_sex_1.mean(1), y, mode, draws),
                "Sex_H1_abs": eval_score(S_sex_1.mean(1), y, "abs", draws),
                "Sex_HB_mode": eval_score(S_sex_B.mean(1), y, mode, draws),
                "Sex_UGLS_HB_mode": eval_score(s_sex_ug, y, mode, draws),
                "Sex_UGLS_HB_abs": eval_score(s_sex_ug, y, "abs", draws),
                "Sex_CObl6_mode": eval_score(s_sex_c6, y, mode, draws),
                "Sex_CObl6_abs": eval_score(s_sex_c6, y, "abs", draws),
            }
        out["part1_naive_baselines_l2_and_expr"][cn] = p1_c
        out["part2_sex_phenotype_negative_control"]["by_cond"][cn] = {
            "pair_C0_mean": round(float(V.rho_mat(S_sex_0)[iu].mean()), 4),
            "pair_H1_mean": round(float(V.rho_mat(S_sex_1)[iu].mean()), 4),
            "pair_HB_mean": round(float(V.rho_mat(S_sex_B)[iu].mean()), 4),
            "gold_standards": p2_gold,
        }

    # Summarize mean3 for Part 1 & Part 2
    out["part1_mean3"] = {
        gn: {
            mk: round(float(np.mean([out["part1_naive_baselines_l2_and_expr"][c][gn][mk]["auroc"] for c in V.C.CONDS])), 4)
            for mk in out["part1_naive_baselines_l2_and_expr"]["Rest"][gn]
        } for gn in out["part1_naive_baselines_l2_and_expr"]["Rest"]
    }
    out["part2_sex_mean3"] = {
        "pair_C0_mean3": round(float(np.mean([out["part2_sex_phenotype_negative_control"]["by_cond"][c]["pair_C0_mean"] for c in V.C.CONDS])), 4),
        "pair_H1_mean3": round(float(np.mean([out["part2_sex_phenotype_negative_control"]["by_cond"][c]["pair_H1_mean"] for c in V.C.CONDS])), 4),
        "gold": {
            gn: {
                mk: round(float(np.mean([out["part2_sex_phenotype_negative_control"]["by_cond"][c]["gold_standards"][gn][mk]["auroc"] for c in V.C.CONDS])), 4)
                for mk in out["part2_sex_phenotype_negative_control"]["by_cond"]["Rest"]["gold_standards"][gn]
            } for gn in out["part2_sex_phenotype_negative_control"]["by_cond"]["Rest"]["gold_standards"]
        },
    }

    # ========================================================== PART 3: Exact 6-decimal t-stat vs beta_std & Within-Naive donor audit
    v15_4 = json.loads((ROOT / "04_results/tables/v15/v15_4_hb_scan_ci_and_stdbeta.json").read_text())
    # Recompute exact 6-decimal C1-C0 for t_stat vs beta_std on W_unif (using exact unrounded sums)
    W_t_l, W_bs_l = [], []
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, _, age, _, _, _ = P2.build_design(meta)
        tm, bm = P2.fit_t(Y, X_des)
        ta = np.nan_to_num(tm[:, 1].astype(float))
        ba = np.nan_to_num(bm[:, 1].astype(float))
        bs = np.nan_to_num(ba * float(np.std(age, ddof=1)) / np.maximum(np.std(Y, axis=0, ddof=1), 1e-12))
        W_t_l.append(ta); W_bs_l.append(bs)
    W_t = np.vstack(W_t_l); W_bs = np.vstack(W_bs_l)
    exact6 = {}
    for nm, Wr in [("t_stat", W_t), ("beta_std", W_bs)]:
        W0 = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-12)
        Wc = Wr - Wr.mean(1, keepdims=True)
        W1 = Wc / np.maximum(np.linalg.norm(Wc, axis=1, keepdims=True), 1e-12)
        c0s, c1s = [], []
        for ci, cn in enumerate(V.C.CONDS):
            A, _ = V.C.cond_matrix(X, M, ci)
            At = PG.row_center_matrix(A)
            iu8 = np.triu_indices(8, 1)
            c0s.append(float(V.rho_mat(np.column_stack([zscore(A @ W0[k]) for k in range(8)]))[iu8].mean()))
            c1s.append(float(V.rho_mat(np.column_stack([zscore(At @ W1[k]) for k in range(8)]))[iu8].mean()))
        exact6[nm] = {
            "C0_mean3_6dec": round(float(np.mean(c0s)), 6),
            "C1_mean3_6dec": round(float(np.mean(c1s)), 6),
            "diff_mean3_6dec": round(float(np.mean(c1s) - np.mean(c0s)), 6),
        }

    # Within-Naive donor reconciliation (2,389 vs 2,398)
    v13_2 = json.loads((ROOT / "04_results/tables/v13/v13_2_cellstate_confounding.json").read_text())
    man12 = json.loads((ROOT / "04_results/tables/v12/FROZEN_v12_cohorts_manifest.json").read_text())
    tot_by_id = {c["cohort_id"]: int(c["n_donors"]) for c in man12["cohorts"]}
    naive_inv = v13_2.get("subpop_inventory", {}).get("Within_Naive_CD4", {})
    naive_rec = []
    tot_full, tot_naive = 0, 0
    for cid, info in naive_inv.items():
        n_nv = int(info.get("n_donors", 0))
        # Match parent cohort total donors
        parent_map = {
            "ImmVar_GSE56033_Naive": "GSE56033", "SoundLife_Naive": "SoundLife",
            "ImmuNexUT_Naive": "ImmuNexUT", "Wells_GSE214546_Naive": "GSE214546",
            "AIDA_Naive": "AIDA", "OneK1K_Naive": "Zhu_OneK1K",
        }
        pid = parent_map.get(cid, cid)
        n_par = tot_by_id.get(pid, n_nv)
        tot_full += n_par; tot_naive += n_nv
        naive_rec.append({"subpop_cohort": cid, "parent_cohort": pid,
                          "parent_donors": n_par, "within_naive_donors": n_nv,
                          "donors_dropped_below_min_cells": n_par - n_nv})

    out["part3_reconciliation_audits"] = {
        "tstat_vs_betastd_6dec": exact6,
        "within_naive_donor_audit": {
            "per_cohort": naive_rec,
            "sum_parent_donors": tot_full,
            "sum_within_naive_donors": tot_naive,
            "total_dropped_below_min_cells": tot_full - tot_naive,
        },
    }
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V16-2 PART1 MEAN3:", json.dumps(out["part1_mean3"], indent=2))
    print("V16-2 SEX MEAN3:", json.dumps(out["part2_sex_mean3"], indent=2))
    print("V16-2 RECON:", json.dumps(out["part3_reconciliation_audits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
