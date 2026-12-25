#!/usr/bin/env python3
"""V16-3: Confounder-vs-mediator decomposition, EZH2 direction sensitivity, full Bootstrap 95% CIs,
and joint 27-test Westfall-Young max-T global permutation correction.

  1) Confounder vs mediator split on 3 subgroups (Eff/Exh, Sen/mTOR, Stem) & Arce 108g:
       (a) NM_only (2 Naive/Memory vectors; retains Activation/Cytotoxicity as potential mediators)
       (b) Base4 (NM + Activation)
       (c) Expanded6 (NM + Activation + Treg + Cytotoxicity)
     Evaluated under Equal_C1, UGLS_OffDiag, and PG_FA baselines, ALL with target Bootstrap 95% CI!
  2) EZH2 direction sensitivity (original vs drop EZH2 vs invert EZH2 sign)
  3) Joint 27-test Westfall-Young max-T global permutation correction (3 subgroups x 3 conditions x
     3 nuisance bases = 27 tests sharing exact permutation draws)

Output: 04_results/tables/v16/v16_3_mediator_and_subgroup_audit.json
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
sys.path.insert(0, str(ROOT / "02_code/v16"))
import v12_common as V
import perturb_gls as PG
import v14_2_cmetric_oblique as V142
import v14_4_power_and_subgroups as V144
import unified_gls as UG

OUT_DIR = ROOT / "04_results/tables/v16"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v16_3_mediator_and_subgroup_audit.json"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 2000
NBOOT = 2000

SUBGROUPS = V144.SUBGROUPS


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    wc = np.asarray(w, dtype=np.float64)
    wc = wc - wc.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def eval_full(vec, y, mode_or_sign, draws, rng):
    if mode_or_sign == -1 or mode_or_sign == "neg":
        stat = -vec
    elif mode_or_sign == "abs":
        stat = np.abs(vec)
    else:
        stat = vec
    r = rankdata(stat)
    auc = V142.auc_rank(r, y)
    null_aucs = np.array([V142.auc_rank(r, yb) for yb in draws], dtype=np.float64)
    p_dual = float((1 + np.sum(null_aucs >= auc)) / (1 + len(draws)))
    ci95, se = V144.stratified_target_boot_ci(stat, y, rng, nboot=NBOOT)
    return {
        "n_pos": int(y.sum()),
        "auroc": round(auc, 4),
        "boot_ci95": ci95,
        "boot_se": se,
        "p_dual": round(p_dual, 5),
    }, null_aucs


def fit_three_baselines(At, C_reg, W1, V_nuis=None):
    """Return Equal_C1, UGLS_OffDiag, and PG_FA scores (strictly from W1 and C_reg)."""
    W_u = PG.c_oblique_project(W1, C_reg, V_nuis) if V_nuis is not None else W1.copy()
    K = W_u.shape[0]
    s_eq = np.column_stack([zscore(At @ W_u[k]) for k in range(K)]).mean(axis=1)
    ug = UG.fit_unified_gls(W_u, C_reg, mode="offdiag")
    s_ug = At @ ug["w_cons"]
    pg = PG.fit_perturbgls(W_u, C_reg, mode="fa")
    s_pg = At @ pg["w_C"]
    return {"Equal_C1": s_eq, "UGLS_OffDiag": s_ug, "PG_FA": s_pg}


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

    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    # Build NM_only (2), Base4 (4), Expanded6 (6) nuisance bases
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G_dim, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w
    v_nm1 = c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"])
    v_nm2 = c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"])
    v_ac1 = c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"])
    v_ac2 = c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"])
    v_treg, _ = V142.build_treg_vs_conv_gse179609(sym2, ens2)
    gobp = V142.read_gmt("GO_Biological_Process_2023.gmt")
    cyto_genes = set()
    for term in ["T Cell Mediated Cytotoxicity (GO:0001913)",
                 "Natural Killer Cell Mediated Cytotoxicity (GO:0042267)",
                 "Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912)"]:
        cyto_genes.update(gobp.get(term, []))
    v_cyto = c1_unit(np.array([1.0 if g in cyto_genes else 0.0 for g in sym2], dtype=np.float64))

    BASES = {
        "Unresidualized": None,
        "NM_only_2vec": np.column_stack([v_nm1, v_nm2]),
        "Base4_NM_Act": np.column_stack([v_nm1, v_nm2, v_ac1, v_ac2]),
        "Expanded6_All": np.column_stack([v_nm1, v_nm2, v_ac1, v_ac2, v_treg, v_cyto]),
    }

    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "nboot": NBOOT},
        "part1_confounder_vs_mediator": {},
        "part2_ezh2_direction_sensitivity": {},
        "part3_global_maxT_27tests": {},
    }

    # Store null AUROC matrices for 27-test Westfall-Young max-T correction:
    # 3 subgroups x 3 conditions x 3 deconfounding bases (NM_only_2vec, Base4_NM_Act, Expanded6_All)
    # AND also 3 subgroups x 3 conditions x 3 bases (Unres, Base4, Expanded6) for each baseline!
    null_bank_deconf = {bname: {} for bname in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]}
    obs_bank_deconf = {bname: {} for bname in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]}

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        At = PG.row_center_matrix(A)
        _, C_reg = PG.compute_response_cov(A, eps=1e-4)

        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        strata = (pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy() * 5
                  + pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy())

        # Fit all 4 bases x 3 baselines
        scores_by_basis = {bn: fit_three_baselines(At, C_reg, W1_11, Vm) for bn, Vm in BASES.items()}

        # Shared permutation draws per target set (exact joint correlation across bases/baselines!)
        y_sgs = {sgn: np.array([1 if t in set(gs) else 0 for t in tn], dtype=int) for sgn, (gs, _) in SUBGROUPS.items()}
        draws_sgs = {sgn: V142.stratified_draws(strata, y_sgs[sgn], rng, NPERM) for sgn in SUBGROUPS}
        y_arce = np.array([1 if t in arce_genes else 0 for t in tn], dtype=int)
        draws_arce = V142.stratified_draws(strata, y_arce, rng, NPERM)

        p1_c = {}
        for bn in BASES:
            p1_c[bn] = {}
            for sgn, (gs, sgn_dir) in SUBGROUPS.items():
                p1_c[bn][sgn] = {}
                for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
                    res, nulls = eval_full(scores_by_basis[bn][bl], y_sgs[sgn], sgn_dir, draws_sgs[sgn], rng)
                    p1_c[bn][sgn][bl] = res
                    if bn in ("NM_only_2vec", "Base4_NM_Act", "Expanded6_All"):
                        key27 = f"{cn}|{bn}|{sgn}"
                        null_bank_deconf[bl][key27] = nulls
                        obs_bank_deconf[bl][key27] = res["auroc"]
            p1_c[bn]["Arce_108g"] = {}
            for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
                res_a, _ = eval_full(scores_by_basis[bn][bl], y_arce, "abs", draws_arce, rng)
                p1_c[bn]["Arce_108g"][bl] = res_a
        out["part1_confounder_vs_mediator"][cn] = p1_c

        # Part 2: EZH2 direction sensitivity under Expanded6_All (and Unresidualized)
        sen_genes = SUBGROUPS["Senescence_CellCycle_mTOR_NFkB"][0]
        sen_no_ezh2 = [g for g in sen_genes if g != "EZH2"]
        y_no_ez = np.array([1 if t in set(sen_no_ezh2) else 0 for t in tn], dtype=int)
        draws_no_ez = V142.stratified_draws(strata, y_no_ez, rng, NPERM)
        ez_idx = [i for i, t in enumerate(tn) if t == "EZH2"]
        p2_c = {}
        for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
            vec = scores_by_basis["Expanded6_All"][bl]
            # Original (EZH2 as driver, expected sign -1)
            r_orig = p1_c["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"][bl]
            # Drop EZH2
            r_drop, _ = eval_full(vec, y_no_ez, -1, draws_no_ez, rng)
            # Invert EZH2 sign: negate score for EZH2 target only (equivalently expected sign +1 for EZH2, -1 for others)
            vec_inv = vec.copy()
            if ez_idx:
                vec_inv[ez_idx[0]] = -vec_inv[ez_idx[0]]
            r_inv, _ = eval_full(vec_inv, y_sgs["Senescence_CellCycle_mTOR_NFkB"], -1, draws_sgs["Senescence_CellCycle_mTOR_NFkB"], rng)
            p2_c[bl] = {
                "original_with_EZH2": r_orig,
                "drop_EZH2": r_drop,
                "invert_EZH2_sign": r_inv,
                "EZH2_percentile_as_driver": round(float(rankdata(-vec)[ez_idx[0]] / len(vec)), 4) if ez_idx else None,
            }
        out["part2_ezh2_direction_sensitivity"][cn] = p2_c

    # Part 3: Joint 27-test Westfall-Young max-T global permutation correction
    for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
        keys27 = sorted(null_bank_deconf[bl].keys())
        assert len(keys27) == 27
        # Raw max-AUROC across all 27 tests at each permutation draw b
        M_null = np.vstack([null_bank_deconf[bl][k] for k in keys27])  # 27 x NPERM
        # Also standardized Z-max (since n_pos differs slightly between 7, 8, 9, 10!)
        mu_k = M_null.mean(axis=1, keepdims=True)
        sd_k = np.maximum(M_null.std(axis=1, keepdims=True), 1e-12)
        Z_null = (M_null - mu_k) / sd_k
        max_auc_null = M_null.max(axis=0)
        max_z_null = Z_null.max(axis=0)

        rows27 = []
        for idx_k, k in enumerate(keys27):
            obs_a = obs_bank_deconf[bl][k]
            obs_z = float((obs_a - mu_k[idx_k, 0]) / sd_k[idx_k, 0])
            p_max_auc = float((1 + np.sum(max_auc_null >= obs_a)) / (1 + NPERM))
            p_max_z = float((1 + np.sum(max_z_null >= obs_z)) / (1 + NPERM))
            rows27.append({
                "test": k,
                "auroc": obs_a,
                "z_stat": round(obs_z, 3),
                "p_global_maxAUC_27": round(p_max_auc, 5),
                "p_global_maxZ_27": round(p_max_z, 5),
            })
        sen_rows = [r for r in rows27 if "Senescence" in r["test"] and "Expanded6" in r["test"]]
        out["part3_global_maxT_27tests"][bl] = {
            "n_tests": 27,
            "null_max_auroc_q95": round(float(np.quantile(max_auc_null, 0.95)), 4),
            "null_max_z_q95": round(float(np.quantile(max_z_null, 0.95)), 3),
            "sen_exp6_global_p": sen_rows,
            "all_27_tests": rows27,
        }

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("=== V16-3 SUMMARY ===")
    for cn in V.C.CONDS:
        s_nm = out["part1_confounder_vs_mediator"][cn]["NM_only_2vec"]["Senescence_CellCycle_mTOR_NFkB"]["UGLS_OffDiag"]
        s_b4 = out["part1_confounder_vs_mediator"][cn]["Base4_NM_Act"]["Senescence_CellCycle_mTOR_NFkB"]["UGLS_OffDiag"]
        s_e6 = out["part1_confounder_vs_mediator"][cn]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]["UGLS_OffDiag"]
        s_e6p = out["part1_confounder_vs_mediator"][cn]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]["PG_FA"]
        ez = out["part2_ezh2_direction_sensitivity"][cn]["PG_FA"]
        print(f"  {cn:8s} Sen/mTOR UGLS: NM={s_nm['auroc']} {s_nm['boot_ci95']} | B4={s_b4['auroc']} | "
              f"E6={s_e6['auroc']} {s_e6['boot_ci95']} (p={s_e6['p_dual']}) | PG_FA E6={s_e6p['auroc']} {s_e6p['boot_ci95']} | "
              f"dropEZH2={ez['drop_EZH2']['auroc']} invEZH2={ez['invert_EZH2_sign']['auroc']}", flush=True)
    for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
        print(f"  27-test global max-T ({bl}):", out["part3_global_maxT_27tests"][bl]["sen_exp6_global_p"], flush=True)


if __name__ == "__main__":
    main()
