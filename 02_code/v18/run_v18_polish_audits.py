#!/usr/bin/env python3
"""V18 Final Camera-Ready Polish — 4 Zero-Download Local Audits:
  - V18-1: Self-column masking (A_{t, g=t} = 0) across Zhu Rest/Stim8hr/Stim48hr
  - V18-2: Cross-panel candidate replication in local external screens
           (Weinstock 84 KOs, Freimer 22, McCutcheon 24, Arce 4x28, Song 2025 5,083)
  - V18-3: 8-state C-Oblique (+Hallmark G2M & E2F) + NM-only vs 6-state paired CI,
           11-cohort CD4+ W_mix exact weights (incl. Kasela),
           Exact NNQP UGLS_OffDiag (H_B) across all 7 Tier C systemic aging libraries,
           5-regime & 6-regime Minimax (incl. Song Jurkat), and t vs beta_std per-cohort audit
  - V18-4: 50-round age-label permutation empirical null / FDR for Top-15 candidates
           + exact hypergeometric baseline annotation expectation (GenAge / CellAge / Arce / 30g)

Output: 03_results/v18_polish/v18_1_polish_audits.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, pearsonr, rankdata, spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v11"))
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
sys.path.insert(0, str(ROOT / "02_code/v17"))
import panel_loaders as PL
import v12_common as V
import phase2_signatures as P2
import perturb_gls as PG
import v14_2_cmetric_oblique as V142
import v14_4_power_and_subgroups as V144
import unified_gls_nnqp as UG17

OUT_DIR = ROOT / "03_results/v18_polish"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v18_1_polish_audits.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 2000


def zscore(v):
    v = np.asarray(v, dtype=np.float64)
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    wc = np.asarray(w, dtype=np.float64)
    wc = wc - wc.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def boot_auroc_ci(stat, y, rng, n_boot=2000):
    s = np.asarray(stat, dtype=np.float64)
    yb = np.asarray(y, dtype=int)
    pos, neg = s[yb == 1], s[yb == 0]
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return [0.5, 0.5]
    n = n_p + n_n
    aucs = np.empty(n_boot, dtype=np.float64)
    p_prob = n_p / n
    for b in range(n_boot):
        kp = int(rng.binomial(n, p_prob))
        if kp <= 0 or kp >= n:
            kp = n_p
        kn = n - kp
        ps = pos[rng.integers(0, n_p, size=kp)]
        ns = np.sort(neg[rng.integers(0, n_n, size=kn)])
        lo_i = np.searchsorted(ns, ps, side="left")
        hi_i = np.searchsorted(ns, ps, side="right")
        aucs[b] = float(np.sum(0.5 * (lo_i + hi_i))) / (kp * kn)
    lo, hi = np.quantile(aucs, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def paired_auroc_diff_ci(stat_a, stat_b, y, rng, n_boot=2000):
    """Paired target bootstrap 95% CI for AUROC(stat_a) - AUROC(stat_b)."""
    sa = np.asarray(stat_a, dtype=np.float64)
    sb = np.asarray(stat_b, dtype=np.float64)
    yb = np.asarray(y, dtype=int)
    ip = np.flatnonzero(yb == 1)
    in_ = np.flatnonzero(yb == 0)
    n_p, n_n = len(ip), len(in_)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bp = ip[rng.integers(0, n_p, size=n_p)]
        bn = in_[rng.integers(0, n_n, size=n_n)]
        for idx_arr, out_s in ((bp, None),):
            pass
        nsa = np.sort(sa[bn]); psa = sa[bp]
        auc_a = float(np.sum(0.5 * (np.searchsorted(nsa, psa, "left") + np.searchsorted(nsa, psa, "right")))) / (n_p * n_n)
        nsb = np.sort(sb[bn]); psb = sb[bp]
        auc_b = float(np.sum(0.5 * (np.searchsorted(nsb, psb, "left") + np.searchsorted(nsb, psb, "right")))) / (n_p * n_n)
        diffs[b] = auc_a - auc_b
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "mean_diff": round(float(np.mean(diffs)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "ci_includes_zero": bool(lo <= 0.0 <= hi),
    }


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for r_i in range(n - 1, -1, -1):
        idx = order[r_i]
        val = min(prev, p[idx] * n / (r_i + 1))
        q[idx] = val
        prev = val
    return np.clip(q, 0.0, 1.0)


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
    X, M = V.C.load_screen()

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    # Gold sets (Tier B + Tier C)
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    sen_sub = set(V144.SUBGROUPS["Senescence_CellCycle_mTOR_NFkB"][0])
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = V142.read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", react.get("TCR signaling", [])))
    pd1_genes = set(react.get("PD-1 Signaling", react.get("PD-1 signaling", [])))
    sen_react_genes = set(react.get("Cellular Senescence", []))
    gh_genes = set(pd.read_csv(FRZ / "FROZEN_genage_human.csv").gene.tolist())
    gm_df = pd.read_csv(FRZ / "FROZEN_genage_models_human.csv")
    gm_genes = set(gm_df[~gm_df.conflict.astype(bool)].human_symbol.dropna().astype(str).tolist())
    ca_genes = set(pd.read_csv(FRZ / "FROZEN_cellage.csv").gene.tolist())
    sm_genes = set(pd.read_csv(FRZ / "FROZEN_senmayo.csv").gene.tolist())
    gw_genes = set(pd.read_csv(FRZ / "FROZEN_longevity_gwas_union.csv").gene.tolist())
    dg_df = pd.read_csv(FRZ / "FROZEN_drug_targets.csv")
    dg_genes = set(dg_df.drop_duplicates("target")["target"].dropna().astype(str).tolist())

    # Nuisance bases (NM2, Exp6, Exp8 = Exp6 + Hallmark G2M + Hallmark E2F)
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

    hallmark = V142.read_gmt("MSigDB_Hallmark_2020.gmt")
    g2m_genes = set(hallmark["G2-M Checkpoint"])
    e2f_genes = set(hallmark["E2F Targets"])
    v_g2m = c1_unit(np.array([1.0 if g in g2m_genes else 0.0 for g in sym2], dtype=np.float64))
    v_e2f = c1_unit(np.array([1.0 if g in e2f_genes else 0.0 for g in sym2], dtype=np.float64))
    n_g2m_axis = int(sum(g in g2m_genes for g in sym2))
    n_e2f_axis = int(sum(g in e2f_genes for g in sym2))

    V_nm2 = np.column_stack([
        c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"]),
        c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"]),
    ])
    V_exp6 = np.column_stack([
        V_nm2,
        c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"]),
        c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"]),
        v_treg, v_cyto,
    ])
    V_exp8 = np.column_stack([V_exp6, v_g2m, v_e2f])

    v17_1 = json.loads((ROOT / "03_results/v17_closure/v17_1_nnqp_benchmark.json").read_text())
    v17_2 = json.loads((ROOT / "03_results/v17_closure/v17_2_audits_and_candidates.json").read_text())
    named_11 = ["SMARCE1", "STAT5B", "BHLHE40", "CREBBP", "KLF2", "SMARCB1", "AKT1S1", "IFNAR1", "UBA2", "ZAP70", "RB1CC1"]
    top15_y_ug = [r["gene"] for r in v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_younger_like"][:15]]
    top15_y_c6 = [r["gene"] for r in v17_2["part5_candidates_nnqp"]["UGLS_CObl6_top20_younger_like"][:15]]
    top15_o_ug = [r["gene"] for r in v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_older_like"][:15]]

    # Precompute Zhu 3 conditions (unmasked + masked + strata + weights + Tier C + 8-state)
    print("=== V18-1 & V18-3: Self-column masking, 8-state C-Oblique, 11c weights & Tier C ===", flush=True)
    W_hb_11 = UG17.hb_project_weights(W1_11, expr_axis, 25)
    zhu_cache = {}
    self_mask_out = {}
    state8_out = {}
    nm_vs_e6_ci = {}
    weights_11c_out = {"cohorts": ord_11, "by_cond": {}}
    tierC_defs = [
        ("GenAge_Human|abs", gh_genes, "abs"),
        ("GenAge_Models|abs", gm_genes, "abs"),
        ("CellAge|abs", ca_genes, "abs"),
        ("SenMayo|abs", sm_genes, "abs"),
        ("Longevity_GWAS_union|abs", gw_genes, "abs"),
        ("Drug_Targets|dir_neg", dg_genes, "neg"),
        ("Reactome_Cellular_Senescence|abs", sen_react_genes, "abs"),
    ]
    tierC_by_cond = {}
    tierB_c6_by_cond = {}
    tierB_defs = [
        ("Driver_30g", drv_genes, "neg"),
        ("Sen_mTOR_subgroup", sen_sub, "neg"),
        ("Arce_108g", arce_genes, "abs"),
        ("Reactome_TCR_65g", tcr_genes, "abs"),
        ("Reactome_PD1_20g", pd1_genes, "abs"),
    ]
    unmasked_scores = {}
    masked_scores = {}
    zhu_fits_ug = {}
    zhu_fits_c6 = {}

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        tn_list = [str(x) for x in tn]
        A_h1 = UG17.hb_project_matrix(A, expr_axis, 1)
        A_hb = UG17.hb_project_matrix(A, expr_axis, 25)
        _, C_h1 = UG17.compute_cov_from_projected(A_h1, eps=1e-4)
        _, C_hb = UG17.compute_cov_from_projected(A_hb, eps=1e-4)

        fit_ug = UG17.fit_unified_gls(W_hb_11, C_hb, mode="offdiag")
        fit_ug_com = UG17.fit_unified_gls(W_hb_11, C_hb, mode="comm")
        s_ug = zscore(A_hb @ fit_ug["w_cons"])

        W_nm2 = PG.c_oblique_project(W1_11, C_h1, V_nm2)
        fit_nm2 = UG17.fit_unified_gls(W_nm2, C_h1, mode="offdiag")
        s_nm2 = zscore(A_h1 @ fit_nm2["w_cons"])

        W_c6 = PG.c_oblique_project(W1_11, C_h1, V_exp6)
        fit_c6 = UG17.fit_unified_gls(W_c6, C_h1, mode="offdiag")
        s_c6_raw = A_h1 @ fit_c6["w_cons"]
        s_c6 = zscore(s_c6_raw)
        tierB_c6_by_cond[cn] = {}
        for _gn, _gs, _gm in tierB_defs:
            _yv = np.array([1 if t in _gs else 0 for t in tn_list], dtype=int)
            _st = -s_c6_raw if _gm == "neg" else np.abs(s_c6_raw)
            tierB_c6_by_cond[cn][_gn] = round(float(V142.auc_rank(rankdata(_st), _yv)), 4)

        W_c8 = PG.c_oblique_project(W1_11, C_h1, V_exp8)
        fit_c8 = UG17.fit_unified_gls(W_c8, C_h1, mode="offdiag")
        s_c8 = zscore(A_h1 @ fit_c8["w_cons"])

        zhu_fits_ug[cn] = fit_ug["w_cons"]
        zhu_fits_c6[cn] = fit_c6["w_cons"]
        zhu_cache[cn] = (A, tn_list, A_h1, A_hb, C_h1, C_hb)

        # Store 11-cohort weights
        weights_11c_out["by_cond"][cn] = {
            "UGLS_OffDiag_HB": {
                "best_lambda": fit_ug["best_lambda"],
                "theta": {ord_11[k]: round(float(fit_ug["theta"][k]), 4) for k in range(11)},
                "alpha": {ord_11[k]: round(float(fit_ug["alpha"][k]), 4) for k in range(11)},
            },
            "UGLS_Comm_HB": {
                "best_lambda": fit_ug_com["best_lambda"],
                "theta": {ord_11[k]: round(float(fit_ug_com["theta"][k]), 4) for k in range(11)},
                "alpha": {ord_11[k]: round(float(fit_ug_com["alpha"][k]), 4) for k in range(11)},
            },
        }

        # Self-column masking: set A_{t, g=t} = 0 for every target on the 5,116-gene axis
        A_mask = A.copy()
        n_masked = 0
        for r_i, tg in enumerate(tn_list):
            if tg in sym2ix:
                A_mask[r_i, sym2ix[tg]] = 0.0
                n_masked += 1
        Am_h1 = UG17.hb_project_matrix(A_mask, expr_axis, 1)
        Am_hb = UG17.hb_project_matrix(A_mask, expr_axis, 25)
        _, Cm_h1 = UG17.compute_cov_from_projected(Am_h1, eps=1e-4)
        _, Cm_hb = UG17.compute_cov_from_projected(Am_hb, eps=1e-4)
        fit_ug_m = UG17.fit_unified_gls(W_hb_11, Cm_hb, mode="offdiag")
        s_ug_m = zscore(Am_hb @ fit_ug_m["w_cons"])
        Wm_c6 = PG.c_oblique_project(W1_11, Cm_h1, V_exp6)
        fit_c6_m = UG17.fit_unified_gls(Wm_c6, Cm_h1, mode="offdiag")
        s_c6_m = zscore(Am_h1 @ fit_c6_m["w_cons"])

        unmasked_scores[cn] = {"tn": tn_list, "t2i": {t: i for i, t in enumerate(tn_list)}, "s_ug": s_ug, "s_c6": s_c6}
        masked_scores[cn] = {"tn": tn_list, "t2i": {t: i for i, t in enumerate(tn_list)}, "s_ug": s_ug_m, "s_c6": s_c6_m}

        y_drv = np.array([1 if t in drv_genes else 0 for t in tn_list], dtype=int)
        y_arce = np.array([1 if t in arce_genes else 0 for t in tn_list], dtype=int)
        y_sen = np.array([1 if t in sen_sub else 0 for t in tn_list], dtype=int)

        def _auc(sv, yv, mode):
            st = -sv if mode == "neg" else np.abs(sv)
            return V142.auc_rank(rankdata(st), yv)

        au_u_drv, au_m_drv = _auc(s_ug, y_drv, "neg"), _auc(s_ug_m, y_drv, "neg")
        au_u_arce, au_m_arce = _auc(s_ug, y_arce, "abs"), _auc(s_ug_m, y_arce, "abs")
        au_u_sen, au_m_sen = _auc(s_c6, y_sen, "neg"), _auc(s_c6_m, y_sen, "neg")
        deltas = [abs(au_m_drv - au_u_drv), abs(au_m_arce - au_u_arce), abs(au_m_sen - au_u_sen)]
        self_mask_out[cn] = {
            "n_targets": len(tn_list),
            "n_targets_on_axis_masked": n_masked,
            "spearman_UGLS_OffDiag_HB": round(float(spearmanr(s_ug, s_ug_m).statistic), 6),
            "spearman_CObl6": round(float(spearmanr(s_c6, s_c6_m).statistic), 6),
            "Driver_30g_UGLS": {"unmasked": round(au_u_drv, 4), "masked": round(au_m_drv, 4), "delta": round(au_m_drv - au_u_drv, 4)},
            "Arce_108g_UGLS": {"unmasked": round(au_u_arce, 4), "masked": round(au_m_arce, 4), "delta": round(au_m_arce - au_u_arce, 4)},
            "Sen_mTOR_CObl6": {"unmasked": round(au_u_sen, 4), "masked": round(au_m_sen, 4), "delta": round(au_m_sen - au_u_sen, 4)},
            "max_abs_delta_auroc": round(float(max(deltas)), 4),
        }

        # 8-state C-Oblique Sen/mTOR + NM-only vs 6-state paired bootstrap CI
        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn_list])
        l2_t = np.linalg.norm(A, axis=1)
        strata = (pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy() * 5
                  + pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy())
        draws_sen = V142.stratified_draws(strata, y_sen, rng, NPERM)
        r_c8 = rankdata(-s_c8)
        auc_c8 = V142.auc_rank(r_c8, y_sen)
        p_c8 = float((1 + np.sum([V142.auc_rank(r_c8, yb) >= auc_c8 for yb in draws_sen])) / (1 + NPERM))
        ci_c8 = boot_auroc_ci(-s_c8, y_sen, rng, n_boot=2000)
        # Residual nuisance correlation on V_exp8
        S_v8 = (A_h1 @ V_exp8)
        S_v8z = (S_v8 - S_v8.mean(0, keepdims=True)) / np.maximum(S_v8.std(0, keepdims=True), 1e-12)
        c8_leak = float(np.max(np.abs((s_c8 @ S_v8z) / len(s_c8))))
        state8_out[cn] = {
            "n_g2m_on_axis": n_g2m_axis, "n_e2f_on_axis": n_e2f_axis,
            "Sen_mTOR_CObl8_auroc": round(auc_c8, 4),
            "Sen_mTOR_CObl8_boot_ci95": ci_c8,
            "Sen_mTOR_CObl8_p_dual": round(p_c8, 5),
            "Arce_108g_CObl8_auroc": round(_auc(s_c8, y_arce, "abs"), 4),
            "max_abs_consensus_nuisance_corr": float(f"{c8_leak:.3e}"),
        }
        nm_vs_e6_ci[cn] = paired_auroc_diff_ci(-s_c6, -s_nm2, y_sen, rng, n_boot=2000)

        # Tier C under Exact NNQP UGLS_OffDiag (H_B)
        tierC_by_cond[cn] = {}
        for tname, gset, mode in tierC_defs:
            yt = np.array([1 if t in gset else 0 for t in tn_list], dtype=int)
            tierC_by_cond[cn][tname] = {"n_pos": int(yt.sum()), "auroc": round(_auc(s_ug, yt, mode), 4)}

    # Aggregate 11-cohort mean weights across 3 conditions
    weights_11c_out["mean3_alpha_UGLS_OffDiag_HB"] = {
        c: round(float(np.mean([weights_11c_out["by_cond"][cn]["UGLS_OffDiag_HB"]["alpha"][c] for cn in V.C.CONDS])), 4)
        for c in ord_11
    }
    weights_11c_out["mean3_alpha_UGLS_Comm_HB"] = {
        c: round(float(np.mean([weights_11c_out["by_cond"][cn]["UGLS_Comm_HB"]["alpha"][c] for cn in V.C.CONDS])), 4)
        for c in ord_11
    }
    weights_11c_out["mean3_theta_UGLS_OffDiag_HB"] = {
        c: round(float(np.mean([weights_11c_out["by_cond"][cn]["UGLS_OffDiag_HB"]["theta"][c] for cn in V.C.CONDS])), 4)
        for c in ord_11
    }

    # Tier C mean3 summary
    tierC_mean3 = {
        tname: {
            "n_pos_Rest": tierC_by_cond["Rest"][tname]["n_pos"],
            "UGLS_OffDiag_HB_mean3": round(float(np.mean([tierC_by_cond[cn][tname]["auroc"] for cn in V.C.CONDS])), 4),
            "by_cond": {cn: tierC_by_cond[cn][tname]["auroc"] for cn in V.C.CONDS},
        } for tname, _, _ in tierC_defs
    }

    # Self-column masking Top-15 overlap & per-gene rank deltas
    common_t = sorted(set(unmasked_scores["Rest"]["tn"]) & set(unmasked_scores["Stim8hr"]["tn"]) & set(unmasked_scores["Stim48hr"]["tn"]))
    def _rank_list(sc_dict, key, sign=+1):
        # sign=+1: lower score = rank 1 (younger-like); sign=-1: higher score = rank 1 (older-like)
        rks_by_c = {}
        for cn in V.C.CONDS:
            sv = sc_dict[cn][key]
            rks_by_c[cn] = rankdata(sv if sign > 0 else -sv)
        out_r = []
        for g in common_t:
            pcts, rks = [], []
            for cn in V.C.CONDS:
                ix = sc_dict[cn]["t2i"][g]
                rk = float(rks_by_c[cn][ix])
                rks.append(rk); pcts.append(rk / len(sc_dict[cn]["tn"]))
            rp = float(np.exp(np.mean(np.log(np.maximum(pcts, 1e-9)))))
            out_r.append((rp, g, float(np.mean(rks))))
        out_r.sort(key=lambda x: x[0])
        return {g: (i + 1, round(mr, 1)) for i, (_, g, mr) in enumerate(out_r)}, [g for _, g, _ in out_r[:15]]

    ru_y_ug, t15u_y_ug = _rank_list(unmasked_scores, "s_ug", +1)
    rm_y_ug, t15m_y_ug = _rank_list(masked_scores, "s_ug", +1)
    ru_o_ug, t15u_o_ug = _rank_list(unmasked_scores, "s_ug", -1)
    rm_o_ug, t15m_o_ug = _rank_list(masked_scores, "s_ug", -1)
    ru_y_c6, t15u_y_c6 = _rank_list(unmasked_scores, "s_c6", +1)
    rm_y_c6, t15m_y_c6 = _rank_list(masked_scores, "s_c6", +1)

    self_mask_summary = {
        "by_cond": self_mask_out,
        "max_abs_delta_auroc_overall": round(max(v["max_abs_delta_auroc"] for v in self_mask_out.values()), 4),
        "min_spearman_UGLS": round(min(v["spearman_UGLS_OffDiag_HB"] for v in self_mask_out.values()), 6),
        "min_spearman_CObl6": round(min(v["spearman_CObl6"] for v in self_mask_out.values()), 6),
        "top15_overlap_younger_UGLS": len(set(t15u_y_ug) & set(t15m_y_ug)),
        "top15_overlap_older_UGLS": len(set(t15u_o_ug) & set(t15m_o_ug)),
        "top15_overlap_younger_CObl6": len(set(t15u_y_c6) & set(t15m_y_c6)),
        "named_11_rank_comparison": {
            g: {
                "unmasked_rank": (ru_y_c6[g][0] if g in ("AKT1S1", "IFNAR1") else (ru_o_ug[g][0] if g in ("UBA2", "ZAP70", "RB1CC1") else ru_y_ug[g][0])),
                "masked_rank": (rm_y_c6[g][0] if g in ("AKT1S1", "IFNAR1") else (rm_o_ug[g][0] if g in ("UBA2", "ZAP70", "RB1CC1") else rm_y_ug[g][0])),
                "on_5116_axis": bool(g in sym2ix),
            } for g in named_11
        },
    }
    print("  Self-masking min rho (UGLS/CObl6):", self_mask_summary["min_spearman_UGLS"], self_mask_summary["min_spearman_CObl6"],
          "| max|dAUC|:", self_mask_summary["max_abs_delta_auroc_overall"],
          "| Top15 overlap (yUG/oUG/yC6):", self_mask_summary["top15_overlap_younger_UGLS"],
          self_mask_summary["top15_overlap_older_UGLS"], self_mask_summary["top15_overlap_younger_CObl6"], flush=True)
    print("  8-state C-Oblique Sen/mTOR:", {c: (state8_out[c]["Sen_mTOR_CObl8_auroc"], state8_out[c]["Sen_mTOR_CObl8_p_dual"]) for c in V.C.CONDS}, flush=True)
    print("  NM-only vs 6-state paired CI:", nm_vs_e6_ci, flush=True)
    print("  Kasela CD4 W_mix alpha (OffDiag/Comm):", weights_11c_out["mean3_alpha_UGLS_OffDiag_HB"]["GSE78840"],
          weights_11c_out["mean3_alpha_UGLS_Comm_HB"]["GSE78840"], flush=True)
    print("  Tier C UGLS_OffDiag_HB mean3:", {k: v["UGLS_OffDiag_HB_mean3"] for k, v in tierC_mean3.items()}, flush=True)

    # ========================================================== V18-2: Cross-panel candidate replication (zero download!)
    print("=== V18-2: Cross-panel candidate replication in local external panels ===", flush=True)
    # Build Zhu 3-cond averaged consensus weight vectors for zero-refit cross-panel transfer
    w_ug_zhu3 = np.mean([zhu_fits_ug[c] / max(np.linalg.norm(zhu_fits_ug[c]), 1e-12) for c in V.C.CONDS], axis=0)
    w_c6_zhu3 = np.mean([zhu_fits_c6[c] / max(np.linalg.norm(zhu_fits_c6[c]), 1e-12) for c in V.C.CONDS], axis=0)
    # Zhu expected directions for candidate sets
    cand_dir_ug = {g: "younger" for g in top15_y_ug}
    for g in top15_o_ug:
        cand_dir_ug[g] = "older"
    cand_dir_c6 = {g: "younger" for g in top15_y_c6}

    small_panels = PL.load_all_small(sym2, z_axis)
    # Load Song 2025 Jurkat (5,083 targets)
    S6, J5 = PL.load_jurkat()
    # Find target gene symbols in S6 or J5
    song_targets = None
    for zobj in (S6, J5):
        for k in ("targets", "target_genes", "genes_t", "t_names", "pert_genes", "target_names", "tgts"):
            if k in zobj.files:
                song_targets = [str(x) for x in zobj[k]]
                break
        if song_targets is not None:
            break
    if song_targets is None:
        # Check any 1D string array matching A_scm_untreated rows
        n_s = S6["A_scm_untreated"].shape[0]
        for zobj in (S6, J5):
            for k in zobj.files:
                arr = zobj[k]
                if arr.ndim == 1 and len(arr) == n_s and arr.dtype.kind in ("U", "S", "O"):
                    song_targets = [str(x) for x in arr]
                    break
            if song_targets is not None:
                break

    ext_panels = {}
    for pname, pkey in [
        ("Weinstock_84", "GSE271788 bulk KO"),
        ("Freimer_22", "Freimer 22-target"),
        ("McCutcheon_24", "GSE218985 CD8 CRISPRi"),
    ]:
        if pkey in small_panels and small_panels[pkey]["targets"] is not None:
            ext_panels[pname] = (small_panels[pkey]["E"], [str(x) for x in small_panels[pkey]["targets"]])
    # Arce 4 states pooled (mean across states sharing each target)
    arce_states = [k for k in small_panels if k.startswith("GSE278572 ")]
    if arce_states:
        common_arce_t = sorted(set.intersection(*[set(str(x) for x in small_panels[k]["targets"]) for k in arce_states]))
        E_arce_pool = np.mean([
            small_panels[k]["E"][[list(small_panels[k]["targets"]).index(g) for g in common_arce_t]]
            for k in arce_states
        ], axis=0)
        ext_panels["Arce_28_pooled4"] = (E_arce_pool, common_arce_t)
    if song_targets is not None:
        ext_panels["Song2025_Untreated_5083"] = (S6["A_scm_untreated"].astype(np.float64), song_targets)
        ext_panels["Song2025_Activated_5083"] = (S6["A_scm_activated"].astype(np.float64), song_targets)

    cross_panel_out = {}
    all_conc_ug, all_conc_c6 = [], []
    named_hits = []
    for pname, (Ep, tp) in ext_panels.items():
        Ep_hb = UG17.hb_project_matrix(Ep, expr_axis, 25)
        Ep_h1 = UG17.hb_project_matrix(Ep, expr_axis, 1)
        # Zero-refit Zhu-trained consensus projection
        z_ug = zscore(Ep_hb @ w_ug_zhu3)
        z_c6 = zscore(Ep_h1 @ w_c6_zhu3)
        # On large Song 5,083 screen, also fit panel-native Exact NNQP for comparison!
        z_ug_native = None
        if len(tp) >= 500:
            _, C_nat = UG17.compute_cov_from_projected(Ep_hb, eps=1e-4)
            z_ug_native = zscore(Ep_hb @ UG17.fit_unified_gls(W_hb_11, C_nat, mode="offdiag")["w_cons"])
        rk_y_ug = rankdata(z_ug) / len(tp) * 100.0
        rk_o_ug = rankdata(-z_ug) / len(tp) * 100.0
        rk_y_c6 = rankdata(z_c6) / len(tp) * 100.0
        t2i = {t: i for i, t in enumerate(tp)}

        hits_ug, hits_c6 = [], []
        for g, ddir in cand_dir_ug.items():
            if g in t2i:
                ix = t2i[g]
                zv = float(z_ug[ix])
                same_dir = (zv < 0) if ddir == "younger" else (zv > 0)
                pct = float(rk_y_ug[ix] if ddir == "younger" else rk_o_ug[ix])
                rec = {
                    "gene": g, "zhu_dir": ddir, "z_score": round(zv, 3),
                    "tail_percentile": round(pct, 1), "direction_concordant": bool(same_dir),
                    "is_named11": bool(g in named_11),
                }
                if z_ug_native is not None:
                    zv_n = float(z_ug_native[ix])
                    rec["z_score_panel_native"] = round(zv_n, 3)
                    rec["direction_concordant_native"] = bool((zv_n < 0) if ddir == "younger" else (zv_n > 0))
                hits_ug.append(rec)
                all_conc_ug.append(same_dir)
                if g in named_11:
                    named_hits.append({"panel": pname, "model": "UGLS_OffDiag_HB", **rec})
        for g, ddir in cand_dir_c6.items():
            if g in t2i:
                ix = t2i[g]
                zv = float(z_c6[ix])
                same_dir = (zv < 0)
                rec = {
                    "gene": g, "zhu_dir": ddir, "z_score": round(zv, 3),
                    "tail_percentile": round(float(rk_y_c6[ix]), 1), "direction_concordant": bool(same_dir),
                    "is_named11": bool(g in named_11),
                }
                hits_c6.append(rec)
                all_conc_c6.append(same_dir)
                if g in ("AKT1S1", "IFNAR1"):
                    named_hits.append({"panel": pname, "model": "CObl6", **rec})
        cross_panel_out[pname] = {
            "n_targets": len(tp),
            "n_top30_UGLS_present": len(hits_ug),
            "UGLS_concordant": int(sum(r["direction_concordant"] for r in hits_ug)),
            "UGLS_concordance_rate": round(float(np.mean([r["direction_concordant"] for r in hits_ug])), 3) if hits_ug else None,
            "n_top15_CObl6_present": len(hits_c6),
            "CObl6_concordant": int(sum(r["direction_concordant"] for r in hits_c6)),
            "CObl6_concordance_rate": round(float(np.mean([r["direction_concordant"] for r in hits_c6])), 3) if hits_c6 else None,
            "UGLS_hits": hits_ug,
            "CObl6_hits": hits_c6,
        }
        print(f"  Ext {pname:24s} (n={len(tp):4d}): UGLS {cross_panel_out[pname]['UGLS_concordant']}/{len(hits_ug)} | CObl6 {cross_panel_out[pname]['CObl6_concordant']}/{len(hits_c6)}", flush=True)

    # ========================================================== V18-3d: 5-regime & 6-regime Minimax + t vs beta_std audit
    print("=== V18-3d: 5/6-regime Minimax (incl. Song Jurkat) & t vs beta_std per-cohort audit ===", flush=True)
    mm_methods = ["H1_Equal", "HB_Equal", "IVW_sqrtN", "RowZ_Pearson", "Rank_CMap",
                  "Soft_Multi", "PG_FA_1fac", "UGLS_OffDiag_HB", "UGLS_Comm_HB"]
    p4_mix = v17_1["part4_song2025_loco"]["mix"]["mean2"]
    p4_unif = v17_1["part4_song2025_loco"]["unif"]["mean2"]
    mm4 = v17_1["part3c_minimax_cross_regime"]["methods"]

    def build_minimax(extra_cols):
        rows_m = {}
        cols = ["cd4_K5", "cd4_LOCO", "cd8_McC", "cd8_Zhu_mean3"] + list(extra_cols.keys())
        for m in mm_methods:
            d = {ck: mm4[m][ck] for ck in ["cd4_K5", "cd4_LOCO", "cd8_McC", "cd8_Zhu_mean3"]}
            for ek, emap in extra_cols.items():
                d[ek] = emap[m]
            rows_m[m] = d
        best = {ck: max(rows_m[m][ck] for m in mm_methods) for ck in cols}
        out_m = {}
        for m in mm_methods:
            regs = {ck: round(best[ck] - rows_m[m][ck], 4) for ck in cols}
            vals = [rows_m[m][ck] for ck in cols]
            out_m[m] = {
                **rows_m[m],
                "mean_all": round(float(np.mean(vals)), 4),
                "max_regret": round(max(regs.values()), 4),
                "mean_regret": round(float(np.mean(list(regs.values()))), 4),
            }
        return {"col_best": best, "methods": out_m}

    minimax_5 = build_minimax({"song_mix": p4_mix})
    minimax_6 = build_minimax({"song_mix": p4_mix, "song_unif": p4_unif})
    print("  5-regime (+Song mix) max_regret:", {m: minimax_5["methods"][m]["max_regret"] for m in mm_methods}, flush=True)
    print("  6-regime (+Song mix/unif) max_regret:", {m: minimax_6["methods"][m]["max_regret"] for m in mm_methods}, flush=True)

    # Per-cohort t vs beta_std numerical diagnostic across all 8 W_unif cohorts
    t_vs_bstd = {}
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, _, age, _, _, _ = P2.build_design(meta)
        t_m, b_m = P2.fit_t(Y, X_des)
        t_a = np.nan_to_num(t_m[:, 1].astype(np.float64), 0.0, 0.0, 0.0)
        b_a = np.nan_to_num(b_m[:, 1].astype(np.float64), 0.0, 0.0, 0.0)
        sd_y = np.maximum(np.std(Y, axis=0, ddof=1), 1e-12)
        sd_age = float(np.std(age, ddof=1))
        b_std = np.nan_to_num(b_a * (sd_age / sd_y), 0.0, 0.0, 0.0)
        df = int(X_des.shape[0] - X_des.shape[1])
        t_vs_bstd[cid] = {
            "n_donors": int(X_des.shape[0]), "df": df,
            "spearman_t_vs_betastd": round(float(spearmanr(t_a, b_std).statistic), 6),
            "pearson_t_vs_betastd": round(float(pearsonr(t_a, b_std).statistic), 6),
            "max_abs_t": round(float(np.max(np.abs(t_a))), 3),
            "max_t2_over_df": round(float(np.max(t_a ** 2) / max(df, 1)), 4),
            "exact_diff_l2_unit": round(float(np.linalg.norm(c1_unit(t_a) - c1_unit(b_std))), 6),
        }
    print("  t vs beta_std min Pearson:", min(v["pearson_t_vs_betastd"] for v in t_vs_bstd.values()),
          "min unit L2 diff:", min(v["exact_diff_l2_unit"] for v in t_vs_bstd.values()), flush=True)

    # ========================================================== V18-4: 50-round age-label permutation FDR for Top-15
    print("=== V18-4: 50-round age-label permutation empirical null / FDR for Top-15 candidates ===", flush=True)
    # Preload normalized Y and base design for all 8 W_unif cohorts
    unif_cache = []
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, _, age, _, _, _ = P2.build_design(meta)
        unif_cache.append((cid, Y, X_des, age))

    # Observed 8-cohort W_unif scores for apples-to-apples null comparison + 11-cohort W_mix scores
    W_hb_8 = UG17.hb_project_weights(W1_8, expr_axis, 25)
    obs_8_ug = {}; obs_8_c6 = {}
    for cn in V.C.CONDS:
        _, tn_list, A_h1, A_hb, C_h1, C_hb = zhu_cache[cn]
        obs_8_ug[cn] = zscore(A_hb @ UG17.fit_unified_gls(W_hb_8, C_hb, mode="offdiag")["w_cons"])
        obs_8_c6[cn] = zscore(A_h1 @ UG17.fit_unified_gls(PG.c_oblique_project(W1_8, C_h1, V_exp6), C_h1, mode="offdiag")["w_cons"])

    # Precompute common-target index arrays per condition
    c_ix = {cn: np.array([unmasked_scores[cn]["t2i"][g] for g in common_t], dtype=int) for cn in V.C.CONDS}
    n_common = len(common_t)
    g2c = {g: i for i, g in enumerate(common_t)}

    def _meanz_and_rp(sc_by_c, direction):
        zs = np.column_stack([sc_by_c[cn][c_ix[cn]] for cn in V.C.CONDS])  # n_common x 3
        mz = zs.mean(axis=1)
        pcts = np.column_stack([
            rankdata(zs[:, i] if direction == "younger" else -zs[:, i]) / n_common for i in range(3)
        ])
        rp = np.exp(np.mean(np.log(np.maximum(pcts, 1e-9)), axis=1))
        return mz, rp

    obs11_y_ug_z, obs11_y_ug_rp = _meanz_and_rp({c: unmasked_scores[c]["s_ug"] for c in V.C.CONDS}, "younger")
    obs11_o_ug_z, obs11_o_ug_rp = _meanz_and_rp({c: unmasked_scores[c]["s_ug"] for c in V.C.CONDS}, "older")
    obs11_y_c6_z, obs11_y_c6_rp = _meanz_and_rp({c: unmasked_scores[c]["s_c6"] for c in V.C.CONDS}, "younger")
    obs8_y_ug_z, obs8_y_ug_rp = _meanz_and_rp(obs_8_ug, "younger")
    obs8_o_ug_z, obs8_o_ug_rp = _meanz_and_rp(obs_8_ug, "older")
    obs8_y_c6_z, obs8_y_c6_rp = _meanz_and_rp(obs_8_c6, "younger")

    # Run 50 age-label permutations (using dedicated deterministic RNG matching V14-3!)
    rng_perm = np.random.default_rng(SEED)
    N_AGE_PERM = 50
    null_ug_mz = np.empty((N_AGE_PERM, n_common), dtype=np.float32)
    null_c6_mz = np.empty((N_AGE_PERM, n_common), dtype=np.float32)
    null_ug_rp_y = np.empty((N_AGE_PERM, n_common), dtype=np.float32)
    null_ug_rp_o = np.empty((N_AGE_PERM, n_common), dtype=np.float32)
    null_c6_rp_y = np.empty((N_AGE_PERM, n_common), dtype=np.float32)

    for r_p in range(N_AGE_PERM):
        W1_p = np.zeros((8, G_dim), dtype=np.float64)
        for ci_u, (cid, Y, X_des, age) in enumerate(unif_cache):
            Xp = X_des.copy()
            Xp[:, 1] = rng_perm.permutation(age)
            t_m, _ = P2.fit_t(Y, Xp)
            t_v = np.nan_to_num(t_m[:, 1].astype(np.float64), 0.0, 0.0, 0.0)
            W1_p[ci_u] = c1_unit(t_v)
        W_hb_p = UG17.hb_project_weights(W1_p, expr_axis, 25)
        sc_ug_p, sc_c6_p = {}, {}
        for cn in V.C.CONDS:
            _, _, A_h1, A_hb, C_h1, C_hb = zhu_cache[cn]
            sc_ug_p[cn] = zscore(A_hb @ UG17.fit_unified_gls(W_hb_p, C_hb, mode="offdiag")["w_cons"])
            sc_c6_p[cn] = zscore(A_h1 @ UG17.fit_unified_gls(PG.c_oblique_project(W1_p, C_h1, V_exp6), C_h1, mode="offdiag")["w_cons"])
        mz_u, rp_uy = _meanz_and_rp(sc_ug_p, "younger")
        _, rp_uo = _meanz_and_rp(sc_ug_p, "older")
        mz_6, rp_6y = _meanz_and_rp(sc_c6_p, "younger")
        null_ug_mz[r_p] = mz_u
        null_c6_mz[r_p] = mz_6
        null_ug_rp_y[r_p] = rp_uy
        null_ug_rp_o[r_p] = rp_uo
        null_c6_rp_y[r_p] = rp_6y

    # Genome-wide empirical null tail distribution of |mean_z| (50 x 11,086 = 554,300 null target-rounds)
    # Plus per-gene empirical p across 50 rounds (and empirical FDR: expected # null targets >= |obs_z| / observed # targets >= |obs_z|)
    abs_null_ug = np.sort(np.abs(null_ug_mz).ravel())
    abs_null_c6 = np.sort(np.abs(null_c6_mz).ravel())
    abs_obs11_ug = np.abs(obs11_y_ug_z)
    abs_obs8_ug = np.abs(obs8_y_ug_z)
    abs_obs11_c6 = np.abs(obs11_y_c6_z)
    abs_obs8_c6 = np.abs(obs8_y_c6_z)

    def summarize_cand_fdr(gene_list, obs11_z, obs8_z, obs11_rp, obs8_rp, null_mz, null_rp, abs_null_sorted, abs_obs11_all, abs_obs8_all, direction):
        recs = []
        p_pooled_11, p_pooled_8 = [], []
        n_null_tot = len(abs_null_sorted)
        for rk_i, g in enumerate(gene_list, 1):
            gi = g2c[g]
            z11 = float(obs11_z[gi]); z8 = float(obs8_z[gi])
            rp11 = float(obs11_rp[gi]); rp8 = float(obs8_rp[gi])
            # Per-gene 50-round empirical p on signed mean-z and on rank-product
            if direction == "younger":
                p_gene_z11 = float((1 + np.sum(null_mz[:, gi] <= z11)) / (1 + N_AGE_PERM))
                p_gene_z8 = float((1 + np.sum(null_mz[:, gi] <= z8)) / (1 + N_AGE_PERM))
            else:
                p_gene_z11 = float((1 + np.sum(null_mz[:, gi] >= z11)) / (1 + N_AGE_PERM))
                p_gene_z8 = float((1 + np.sum(null_mz[:, gi] >= z8)) / (1 + N_AGE_PERM))
            p_gene_rp11 = float((1 + np.sum(null_rp[:, gi] <= rp11)) / (1 + N_AGE_PERM))
            # Genome-wide pooled tail p and empirical FDR at threshold |z|
            idx11 = np.searchsorted(abs_null_sorted, abs(z11), side="left")
            idx8 = np.searchsorted(abs_null_sorted, abs(z8), side="left")
            n_ge_null11 = n_null_tot - idx11
            n_ge_null8 = n_null_tot - idx8
            p_pool11 = float((1 + n_ge_null11) / (1 + n_null_tot))
            p_pool8 = float((1 + n_ge_null8) / (1 + n_null_tot))
            exp_fp11 = float(n_ge_null11) / N_AGE_PERM
            obs_disc11 = max(int(np.sum(abs_obs11_all >= abs(z11))), 1)
            efdr11 = min(1.0, exp_fp11 / obs_disc11)
            exp_fp8 = float(n_ge_null8) / N_AGE_PERM
            obs_disc8 = max(int(np.sum(abs_obs8_all >= abs(z8))), 1)
            efdr8 = min(1.0, exp_fp8 / obs_disc8)
            p_pooled_11.append(p_pool11); p_pooled_8.append(p_pool8)
            recs.append({
                "top_rank": rk_i, "gene": g,
                "mean_z_11c": round(z11, 3), "mean_z_8c": round(z8, 3),
                "p_gene50_z11": round(p_gene_z11, 4), "p_gene50_z8": round(p_gene_z8, 4),
                "p_gene50_rp11": round(p_gene_rp11, 4),
                "p_pooled_absz_11c": float(f"{p_pool11:.2e}"),
                "emp_fdr_11c": round(efdr11, 4),
                "emp_fdr_8c": round(efdr8, 4),
            })
        return recs

    fdr_y_ug = summarize_cand_fdr(top15_y_ug, obs11_y_ug_z, obs8_y_ug_z, obs11_y_ug_rp, obs8_y_ug_rp,
                                  null_ug_mz, null_ug_rp_y, abs_null_ug, abs_obs11_ug, abs_obs8_ug, "younger")
    fdr_o_ug = summarize_cand_fdr(top15_o_ug, obs11_o_ug_z, obs8_o_ug_z, obs11_o_ug_rp, obs8_o_ug_rp,
                                  null_ug_mz, null_ug_rp_o, abs_null_ug, abs_obs11_ug, abs_obs8_ug, "older")
    fdr_y_c6 = summarize_cand_fdr(top15_y_c6, obs11_y_c6_z, obs8_y_c6_z, obs11_y_c6_rp, obs8_y_c6_rp,
                                  null_c6_mz, null_c6_rp_y, abs_null_c6, abs_obs11_c6, abs_obs8_c6, "younger")

    # Baseline expected annotation rate in random Top-15 targets (hypergeometric exact!)
    common_set = set(common_t)
    ann_baseline = {}
    for aname, aset in [("GenAge_Human", gh_genes), ("CellAge", ca_genes), ("Arce2025", arce_genes), ("Tcell_30g", set(tc.gene.tolist()))]:
        K_in = len(aset & common_set)
        k_obs_y = sum(g in aset for g in top15_y_ug)
        k_obs_o = sum(g in aset for g in top15_o_ug)
        k_obs_c6 = sum(g in aset for g in top15_y_c6)
        exp15 = 15.0 * K_in / n_common
        p_y = float(hypergeom.sf(k_obs_y - 1, n_common, K_in, 15)) if k_obs_y > 0 else 1.0
        ann_baseline[aname] = {
            "n_in_11086_universe": K_in,
            "base_rate_pct": round(100.0 * K_in / n_common, 2),
            "expected_in_random_top15": round(exp15, 2),
            "observed_top15_younger_UGLS": k_obs_y,
            "observed_top15_older_UGLS": k_obs_o,
            "observed_top15_younger_CObl6": k_obs_c6,
            "hypergeom_p_younger_UGLS": round(p_y, 4),
        }
    print("  Top-15 younger UGLS emp_fdr_11c <= 0.10:", sum(r["emp_fdr_11c"] <= 0.10 for r in fdr_y_ug), "/15 | <=0.20:", sum(r["emp_fdr_11c"] <= 0.20 for r in fdr_y_ug),
          "| 8c <=0.20:", sum(r["emp_fdr_8c"] <= 0.20 for r in fdr_y_ug), flush=True)
    print("  Top-15 younger UGLS p_gene50_z11 == 0.0196 (0/50 null exceeds):", sum(r["p_gene50_z11"] <= 0.02 for r in fdr_y_ug), "/15", flush=True)
    print("  Top-15 younger CObl6 emp_fdr_11c <= 0.20:", sum(r["emp_fdr_11c"] <= 0.20 for r in fdr_y_c6), "/15 | p_gene50<=0.05:", sum(r["p_gene50_z11"] <= 0.05 for r in fdr_y_c6), "/15", flush=True)
    print("  Random Top-15 baseline annotations:", ann_baseline, flush=True)

    out = {
        "meta": {"seed": SEED, "n_perm_strat": NPERM, "n_age_perm": N_AGE_PERM,
                 "n_common_3cond_targets": n_common, "elapsed_sec": round(time.time() - t0, 1)},
        "v18_1_self_column_masking": self_mask_summary,
        "v18_2_cross_panel_replication": {
            "overall_UGLS_concordant": int(sum(all_conc_ug)),
            "overall_UGLS_total": len(all_conc_ug),
            "overall_UGLS_rate": round(float(np.mean(all_conc_ug)), 3) if all_conc_ug else None,
            "overall_CObl6_concordant": int(sum(all_conc_c6)),
            "overall_CObl6_total": len(all_conc_c6),
            "overall_CObl6_rate": round(float(np.mean(all_conc_c6)), 3) if all_conc_c6 else None,
            "by_panel": cross_panel_out,
            "named11_external_hits": named_hits,
        },
        "v18_3_cellcycle_weights_tierC_minimax_betastd": {
            "c_oblique_8state_hallmark_g2m_e2f": state8_out,
            "nm_only_vs_6state_paired_ci": nm_vs_e6_ci,
            "cd4_11c_Wmix_weights": weights_11c_out,
            "tierB_CObl6_UGLS_OffDiag_NNQP": {
                "mean3": {gn: round(float(np.mean([tierB_c6_by_cond[c][gn] for c in V.C.CONDS])), 4) for gn, _, _ in tierB_defs},
                "by_cond": tierB_c6_by_cond,
            },
            "tierC_UGLS_OffDiag_HB": {"mean3": tierC_mean3, "by_cond": tierC_by_cond},
            "minimax_5regime_with_Song_mix": minimax_5,
            "minimax_6regime_with_Song_mix_unif": minimax_6,
            "t_vs_betastd_per_cohort_audit": t_vs_bstd,
        },
        "v18_4_top15_age_perm_fdr": {
            "null_summary": {
                "n_age_perm": N_AGE_PERM,
                "null_UGLS_abs_meanz_q95": round(float(np.quantile(abs_null_ug, 0.95)), 3),
                "null_UGLS_abs_meanz_q99": round(float(np.quantile(abs_null_ug, 0.99)), 3),
                "null_CObl6_abs_meanz_q95": round(float(np.quantile(abs_null_c6, 0.95)), 3),
                "null_CObl6_abs_meanz_q99": round(float(np.quantile(abs_null_c6, 0.99)), 3),
                "top15_younger_UGLS_n_emp_fdr11_le010": int(sum(r["emp_fdr_11c"] <= 0.10 for r in fdr_y_ug)),
                "top15_younger_UGLS_n_emp_fdr11_le020": int(sum(r["emp_fdr_11c"] <= 0.20 for r in fdr_y_ug)),
                "top15_older_UGLS_n_emp_fdr11_le010": int(sum(r["emp_fdr_11c"] <= 0.10 for r in fdr_o_ug)),
                "top15_younger_CObl6_n_emp_fdr11_le010": int(sum(r["emp_fdr_11c"] <= 0.10 for r in fdr_y_c6)),
                "top15_younger_UGLS_n_pgene50_le005": int(sum(r["p_gene50_z11"] <= 0.05 for r in fdr_y_ug)),
                "top15_older_UGLS_n_pgene50_le005": int(sum(r["p_gene50_z11"] <= 0.05 for r in fdr_o_ug)),
                "top15_younger_CObl6_n_pgene50_le005": int(sum(r["p_gene50_z11"] <= 0.05 for r in fdr_y_c6)),
            },
            "top15_younger_UGLS": fdr_y_ug,
            "top15_older_UGLS": fdr_o_ug,
            "top15_younger_CObl6": fdr_y_c6,
            "random_top15_annotation_baseline": ann_baseline,
        },
    }
    V.save_json(OUT, out)
    print("V18 POLISH AUDITS DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
