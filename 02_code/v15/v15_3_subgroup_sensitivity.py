#!/usr/bin/env python3
"""V15-3: Deep sensitivity audit for the Senescence/Cell-Cycle/mTOR-NFkB subgroup:
  1) Within-Naive CD4+ (K=6) 3-subgroup evaluation (C1, PG_FA, CObl6_Eq, CObl6_PG_FA)
  2) Drop MTOR + RPTOR sensitivity & Leave-One-Gene-Out (LOGO) across all 9 Sen/mTOR genes
  3) Nuisance-basis sensitivity (Unresidualized vs Base4 vs Expanded6 vs Expanded7)
  4) 9-test BH FDR correction (3 subgroups x 3 conditions) & exact on-screen gene inventory

Output: 04_results/tables/v15/v15_3_subgroup_sensitivity.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG
import v14_2_cmetric_oblique as V142
import v14_4_power_and_subgroups as V144

OUT_DIR = ROOT / "04_results/tables/v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v15_3_subgroup_sensitivity.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
SUBPOP_NPZ = ROOT / "04_results/tables/v13/v13_2_subpop_signatures.npz"
SEED = 20261225
NPERM = 2000

SUBGROUPS = V144.SUBGROUPS


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, p[idx] * m / (rank_rev + 1.0))
        q[idx] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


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


def eval_subgroup(vec, y, sign, draws, rng):
    stat = -vec if sign == -1 else vec
    r = rankdata(stat)
    auc = auc_rank(r, y)
    p_dual = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws])) / (1 + len(draws)))
    ci95, se = V144.stratified_target_boot_ci(stat, y, rng, nboot=2000)
    return {"n_pos": int(y.sum()), "auroc": round(auc, 4), "p_dual": round(p_dual, 5),
            "boot_ci95": ci95, "boot_se": se}


def fit_cons(At, C_reg, W1, V_nuis=None):
    W_use = PG.c_oblique_project(W1, C_reg, V_nuis) if V_nuis is not None else W1.copy()
    K = W_use.shape[0]
    S_eq = np.column_stack([zscore(At @ W_use[k]) for k in range(K)]).mean(axis=1)
    CW = C_reg @ W_use.T
    cn = np.sqrt(np.maximum(np.sum(W_use.T * CW, axis=0), 1e-12))
    Wc = W_use / cn[:, None]
    G = (Wc @ C_reg) @ Wc.T
    G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
    th, ps = PG.minres_single_factor(G)
    al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(K - 2.0, 0.5))
    S_fa = (At @ Wc.T) @ al_fa
    return S_eq, S_fa


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, _ = V.load_v12()
    sym2, ens2 = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)
    _, W1_11, _, _ = V.get_weights(z12, "mix")
    zsub = np.load(SUBPOP_NPZ, allow_pickle=True)
    W1_naive = zsub["W1_naive"].astype(np.float64)
    naive_names = [str(x) for x in zsub["naive_order"]]
    X, M = V.C.load_screen()

    # Build Base4, Expanded6, Expanded7 nuisance bases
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
    v_ifn = c1_unit(c1_unit(progs["IFN"]["Hallmark_IFN_alpha"]) + c1_unit(progs["IFN"]["Hallmark_IFN_gamma"]))

    V_base4 = np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf])
    V_exp6 = np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf, v_treg, v_cyto])
    V_exp7 = np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf, v_treg, v_cyto, v_ifn])

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "naive_cohorts": naive_names},
        "part0_onscreen_gene_inventory": {},
        "part1_within_naive_subgroups": {},
        "part2_drop_mtor_rptor_and_logo": {},
        "part3_nuisance_basis_sensitivity": {},
        "part4_nine_test_bh_fdr": {},
    }

    # Track 9-test p-values across 3 subgroups x 3 conditions for 4 main methods
    bh_collect = {m: [] for m in ["C1_11c", "PG_FA_11c", "CObl6_Eq_11c", "CObl6_PG_FA_11c",
                                  "CObl4_PG_FA_11c", "CObl7_PG_FA_11c", "Naive_C1", "Naive_CObl6_Eq"]}

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        tn_set = set(tn)
        At = PG.row_center_matrix(A)
        _, C_reg = PG.compute_response_cov(A, eps=1e-4)

        # Dual 25-bin strata
        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        b_ex = pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy()
        b_l2 = pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy()
        strata = b_ex * 5 + b_l2

        # Part 0: Exact inventory
        inv = {}
        for sgn, (gs, sgn_dir) in SUBGROUPS.items():
            pres = [g for g in gs if g in tn_set]
            miss = [g for g in gs if g not in tn_set]
            inv[sgn] = {"total": len(gs), "present": len(pres), "present_genes": pres, "missing_genes": miss}
        inv["total_present"] = sum(v["present"] for v in inv.values())
        inv["all_missing"] = [g for v in inv.values() if isinstance(v, dict) for g in v["missing_genes"]]
        out["part0_onscreen_gene_inventory"][cn] = inv

        # Fit 11c and Within-Naive scores
        s_c1_11, s_pg_11 = fit_cons(At, C_reg, W1_11, None)
        s_c4_eq, s_c4_pg = fit_cons(At, C_reg, W1_11, V_base4)
        s_c6_eq, s_c6_pg = fit_cons(At, C_reg, W1_11, V_exp6)
        s_c7_eq, s_c7_pg = fit_cons(At, C_reg, W1_11, V_exp7)
        s_nv_c1, s_nv_pg = fit_cons(At, C_reg, W1_naive, None)
        s_nv_c6_eq, s_nv_c6_pg = fit_cons(At, C_reg, W1_naive, V_exp6)

        # Evaluate 3 subgroups across all methods
        out["part1_within_naive_subgroups"][cn] = {}
        out["part3_nuisance_basis_sensitivity"][cn] = {}
        for sgn, (gs, sgn_dir) in SUBGROUPS.items():
            gset = set(gs)
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            draws = V142.stratified_draws(strata, y, rng, NPERM)

            nv_res = {
                "Naive_C1": eval_subgroup(s_nv_c1, y, sgn_dir, draws, rng),
                "Naive_PG_FA": eval_subgroup(s_nv_pg, y, sgn_dir, draws, rng),
                "Naive_CObl6_Eq": eval_subgroup(s_nv_c6_eq, y, sgn_dir, draws, rng),
                "Naive_CObl6_PG_FA": eval_subgroup(s_nv_c6_pg, y, sgn_dir, draws, rng),
            }
            out["part1_within_naive_subgroups"][cn][sgn] = nv_res

            bs_res = {
                "Unres_C1": eval_subgroup(s_c1_11, y, sgn_dir, draws, rng),
                "Unres_PG_FA": eval_subgroup(s_pg_11, y, sgn_dir, draws, rng),
                "Base4_Eq": eval_subgroup(s_c4_eq, y, sgn_dir, draws, rng),
                "Base4_PG_FA": eval_subgroup(s_c4_pg, y, sgn_dir, draws, rng),
                "Exp6_Eq": eval_subgroup(s_c6_eq, y, sgn_dir, draws, rng),
                "Exp6_PG_FA": eval_subgroup(s_c6_pg, y, sgn_dir, draws, rng),
                "Exp7_Eq": eval_subgroup(s_c7_eq, y, sgn_dir, draws, rng),
                "Exp7_PG_FA": eval_subgroup(s_c7_pg, y, sgn_dir, draws, rng),
            }
            out["part3_nuisance_basis_sensitivity"][cn][sgn] = bs_res

            bh_collect["C1_11c"].append((cn, sgn, bs_res["Unres_C1"]["auroc"], bs_res["Unres_C1"]["p_dual"]))
            bh_collect["PG_FA_11c"].append((cn, sgn, bs_res["Unres_PG_FA"]["auroc"], bs_res["Unres_PG_FA"]["p_dual"]))
            bh_collect["CObl6_Eq_11c"].append((cn, sgn, bs_res["Exp6_Eq"]["auroc"], bs_res["Exp6_Eq"]["p_dual"]))
            bh_collect["CObl6_PG_FA_11c"].append((cn, sgn, bs_res["Exp6_PG_FA"]["auroc"], bs_res["Exp6_PG_FA"]["p_dual"]))
            bh_collect["CObl4_PG_FA_11c"].append((cn, sgn, bs_res["Base4_PG_FA"]["auroc"], bs_res["Base4_PG_FA"]["p_dual"]))
            bh_collect["CObl7_PG_FA_11c"].append((cn, sgn, bs_res["Exp7_PG_FA"]["auroc"], bs_res["Exp7_PG_FA"]["p_dual"]))
            bh_collect["Naive_C1"].append((cn, sgn, nv_res["Naive_C1"]["auroc"], nv_res["Naive_C1"]["p_dual"]))
            bh_collect["Naive_CObl6_Eq"].append((cn, sgn, nv_res["Naive_CObl6_Eq"]["auroc"], nv_res["Naive_CObl6_Eq"]["p_dual"]))

        # Part 2: Drop MTOR + RPTOR and full Leave-One-Gene-Out for Sen/mTOR
        sen_genes = SUBGROUPS["Senescence_CellCycle_mTOR_NFkB"][0]
        sen_pres = [g for g in sen_genes if g in tn_set]
        no_mtor = [g for g in sen_pres if g not in {"MTOR", "RPTOR"}]
        y_nomtor = np.array([1 if t in set(no_mtor) else 0 for t in tn], dtype=int)
        draws_nm = V142.stratified_draws(strata, y_nomtor, rng, NPERM)
        p2_rec = {
            "present_genes": sen_pres,
            "drop_MTOR_RPTOR_genes": no_mtor,
            "drop_MTOR_RPTOR": {
                "C1": eval_subgroup(s_c1_11, y_nomtor, -1, draws_nm, rng),
                "CObl6_Eq": eval_subgroup(s_c6_eq, y_nomtor, -1, draws_nm, rng),
                "CObl6_PG_FA": eval_subgroup(s_c6_pg, y_nomtor, -1, draws_nm, rng),
                "Naive_C1": eval_subgroup(s_nv_c1, y_nomtor, -1, draws_nm, rng),
            },
            "leave_one_gene_out": {},
        }
        for drop_g in sen_pres:
            sub_g = [g for g in sen_pres if g != drop_g]
            y_lo = np.array([1 if t in set(sub_g) else 0 for t in tn], dtype=int)
            draws_lo = V142.stratified_draws(strata, y_lo, rng, NPERM)
            p2_rec["leave_one_gene_out"][f"drop_{drop_g}"] = {
                "CObl6_PG_FA": eval_subgroup(s_c6_pg, y_lo, -1, draws_lo, rng),
                "CObl6_Eq": eval_subgroup(s_c6_eq, y_lo, -1, draws_lo, rng),
            }
        # Also per-gene percentile ranks under CObl6_PG_FA (expected sign -1 => higher pct = more rejuvenating/lower score)
        r_c6 = rankdata(-s_c6_pg) / len(s_c6_pg)
        t2i = {t: i for i, t in enumerate(tn)}
        p2_rec["per_gene_pct_CObl6_PG_FA"] = {g: round(float(r_c6[t2i[g]]), 4) for g in sen_pres}
        out["part2_drop_mtor_rptor_and_logo"][cn] = p2_rec

    # Part 4: Compute 9-test BH FDR for each method
    for m, rows in bh_collect.items():
        qs = bh_adjust([r[3] for r in rows])
        out["part4_nine_test_bh_fdr"][m] = [
            {"cond": r[0], "subgroup": r[1], "auroc": r[2], "p_dual": r[3], "q_bh9": round(float(q), 5)}
            for r, q in zip(rows, qs)
        ]

    out["summary"] = {
        "CObl6_PG_FA_Sen_mTOR_bh9_q": {
            r["cond"]: r["q_bh9"] for r in out["part4_nine_test_bh_fdr"]["CObl6_PG_FA_11c"]
            if r["subgroup"] == "Senescence_CellCycle_mTOR_NFkB"
        },
        "drop_MTOR_RPTOR_CObl6_PG_FA": {
            cn: out["part2_drop_mtor_rptor_and_logo"][cn]["drop_MTOR_RPTOR"]["CObl6_PG_FA"] for cn in V.C.CONDS
        },
        "within_naive_Sen_mTOR_C1": {
            cn: out["part1_within_naive_subgroups"][cn]["Senescence_CellCycle_mTOR_NFkB"]["Naive_C1"] for cn in V.C.CONDS
        },
        "within_naive_Sen_mTOR_CObl6_Eq": {
            cn: out["part1_within_naive_subgroups"][cn]["Senescence_CellCycle_mTOR_NFkB"]["Naive_CObl6_Eq"] for cn in V.C.CONDS
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    V.save_json(OUT, out)
    print("V15-3 DONE", json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
