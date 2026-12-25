#!/usr/bin/env python3
"""V14-4: Tier C exact statistical power analysis (Bootstrap 95% CI, Hanley-McNeil SE,
AUROC_min at 80% power), Suite 4 30-gene 3-subgroup functional decomposition & per-gene rank/sign
audit, exact 2^K sign-flip permutation verification, and 4 minor V13 housekeeping checks.

Output: 04_results/tables/v14/v14_4_power_and_subgroups.json
"""
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG
import v14_2_cmetric_oblique as V142

OUT_DIR = ROOT / "04_results/tables/v14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v14_4_power_and_subgroups.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
GMT_DIR = Path("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS")
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
SEED = 20261225
NBOOT = 2000
NPERM = 2000

SUBGROUPS = {
    "Stemness_NaiveCM": (["TCF7", "LEF1", "FOXO1", "MYB", "BACH2", "KLF2", "SATB1", "ID3", "IL7R", "CCR7"], +1),
    "Effector_Exhaustion_TFs": (["TOX", "PRDM1", "BATF", "IRF4", "BHLHE40", "ZEB2", "EOMES", "TBX21", "NR4A1", "NR4A2", "NR4A3"], -1),
    "Senescence_CellCycle_mTOR_NFkB": (["MTOR", "RPTOR", "EZH2", "CDKN2A", "TP53", "NFKB1", "RELA", "CDKN1A", "CDKN2B"], -1),
}


def read_gmt(fn):
    out = {}
    for line in open(GMT_DIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = [g.strip() for g in fs[2:] if g.strip()]
    return out


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    wc = np.asarray(w, dtype=np.float64)
    wc = wc - wc.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return float((ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k)))


def hanley_mcneil_se(auc, n1, n0):
    a = float(np.clip(auc, 1e-6, 1.0 - 1e-6))
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var = (a * (1.0 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)
    return float(np.sqrt(max(var, 1e-18)))


def min_detectable_auroc(n1, n0, alpha=0.05, power=0.80):
    """Solve numerically for A > 0.5 such that (A - 0.5) / SE_HM(A) = z_{1-alpha/2} + z_power."""
    z_req = float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))
    lo, hi = 0.5, 0.9999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (mid - 0.5) / hanley_mcneil_se(mid, n1, n0) >= z_req:
            hi = mid
        else:
            lo = mid
    return float(hi)


def stratified_target_boot_ci(stat, y, rng, nboot=NBOOT):
    """Exact stratified target bootstrap 95% CI using O((n0+n1) log n0) searchsorted Mann-Whitney U (~3000x faster)."""
    pos_ix = np.flatnonzero(y == 1)
    neg_ix = np.flatnonzero(y == 0)
    n1, n0 = len(pos_ix), len(neg_ix)
    sp = stat[pos_ix]; sn = stat[neg_ix]
    aucs = np.empty(nboot, dtype=np.float64)
    for b in range(nboot):
        bp = sp[rng.integers(0, n1, n1)]
        bn = np.sort(sn[rng.integers(0, n0, n0)])
        lo = np.searchsorted(bn, bp, side="left")
        hi = np.searchsorted(bn, bp, side="right")
        aucs[b] = 0.5 * (lo.sum() + hi.sum()) / (n1 * n0)
    return [round(float(np.quantile(aucs, 0.025)), 4), round(float(np.quantile(aucs, 0.975)), 4)], round(float(aucs.std(ddof=1)), 4)


def stratified_draws(strata, y, rng, nperm):
    uniq = np.unique(strata)
    bins = {u: np.flatnonzero(strata == u) for u in uniq}
    k_bin = {u: int(np.sum((strata == u) & (y == 1))) for u in uniq}
    n = len(y)
    draws = []
    for _ in range(nperm):
        samp = np.concatenate([rng.choice(bins[u], size=k_bin[u], replace=False) for u in uniq if k_bin[u] > 0])
        yb = np.zeros(n, dtype=int); yb[samp] = 1
        draws.append(yb)
    return draws


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud12 = V.load_v12()
    sym2, ens2 = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G = len(sym2)
    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    X, M = V.C.load_screen()

    # Load frozen Suite 2, 3, 4 + Reactome Cellular Senescence
    zh = pd.read_csv(FRZ / "FROZEN_genage_human.csv")
    gm = pd.read_csv(FRZ / "FROZEN_genage_models_human.csv")
    ca = pd.read_csv(FRZ / "FROZEN_cellage.csv")
    sm = pd.read_csv(FRZ / "FROZEN_senmayo.csv")
    gw = pd.read_csv(FRZ / "FROZEN_longevity_gwas_union.csv")
    dr = pd.read_csv(FRZ / "FROZEN_drug_targets.csv")
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    react = read_gmt("Reactome_Pathways_2024.gmt")

    # Verify exact 30-gene partition against FROZEN_tcell_regulators.csv
    tc_set = set(tc.gene.tolist())
    sg_union = set(g for gs, _ in SUBGROUPS.values() for g in gs)
    assert tc_set == sg_union, f"Subgroup mismatch! diff={tc_set ^ sg_union}"

    # Build Expanded6 nuisance basis for C-Oblique evaluation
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
    v_treg, _ = V142.build_treg_vs_conv_gse179609(sym2, ens2)
    gobp = read_gmt("GO_Biological_Process_2023.gmt")
    cyto_genes = set()
    for term in ["T Cell Mediated Cytotoxicity (GO:0001913)",
                 "Natural Killer Cell Mediated Cytotoxicity (GO:0042267)",
                 "Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912)"]:
        cyto_genes.update(gobp.get(term, []))
    v_cyto = c1_unit(np.array([1.0 if g in cyto_genes else 0.0 for g in sym2], dtype=np.float64))
    V_exp6 = np.column_stack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf, v_treg, v_cyto])

    # Baseline expression axis
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    gmn = gm[~gm.conflict.astype(bool)]
    tierc_defs = [
        ("GenAge_Human|abs", set(zh.gene.tolist()), "abs"),
        ("GenAge_Models|abs", set(gmn.human_symbol.tolist()), "abs"),
        ("CellAge|abs", set(ca.gene.tolist()), "abs"),
        ("SenMayo|abs", set(sm.gene.tolist()), "abs"),
        ("Longevity_GWAS_union|abs", set(gw.gene.tolist()), "abs"),
        ("Drug_Targets|dir_neg", set(dr.drop_duplicates("target").target.tolist()), "neg"),
        ("Drug_Targets|abs", set(dr.drop_duplicates("target").target.tolist()), "abs"),
        ("Reactome_Cellular_Senescence|abs", set(react.get("Cellular Senescence", [])), "abs"),
    ]

    out = {
        "meta": {"seed": SEED, "nboot": NBOOT, "nperm": NPERM},
        "part1_tierC_power_analysis": {},
        "part2_suite4_subgroup_decomposition": {},
        "part2_suite4_per_gene_table": {},
        "part3_exact_signflip_and_v13_housekeeping": {},
    }

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        n = len(tn)
        At = PG.row_center_matrix(A)
        _, C_reg = PG.compute_response_cov(A, eps=1e-4)

        # Build consensus vectors: C0, C1, PerturbGLS_Closed, PerturbGLS_FA, C_Oblique6_C1, C_Oblique6_PerturbGLS_FA
        s_c0 = np.mean([zscore(A @ W0_11[k]) for k in range(W0_11.shape[0])], axis=0)
        s_c1 = np.mean([zscore(At @ W1_11[k]) for k in range(W1_11.shape[0])], axis=0)
        pg_cl = PG.fit_perturbgls(W1_11, C_reg, mode="closed")
        pg_fa = PG.fit_perturbgls(W1_11, C_reg, mode="fa")
        W_cob6 = PG.c_oblique_project(W1_11, C_reg, V_exp6, eps=0.0)
        s_cob6_c1 = np.mean([zscore(At @ W_cob6[k]) for k in range(W_cob6.shape[0])], axis=0)
        pg_cob6_fa = PG.fit_perturbgls(W_cob6, C_reg, mode="fa")

        cons = {
            "C0": zscore(s_c0),
            "C1": zscore(s_c1),
            "PerturbGLS_Closed": zscore(At @ pg_cl["w_C"]),
            "PerturbGLS_FA": zscore(At @ pg_fa["w_C"]),
            "C_Oblique6_C1": zscore(s_cob6_c1),
            "C_Oblique6_PerturbGLS_FA": zscore(At @ pg_cob6_fa["w_C"]),
        }

        # Dual strata
        l2 = np.linalg.norm(A, axis=1)
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        st_dual = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy() * 5 + \
                  pd.qcut(pd.Series(l2).rank(method="first"), 5, labels=False).to_numpy()

        # ---- PART 1: Tier C Power Analysis
        out["part1_tierC_power_analysis"][cn] = {}
        for tname, gset, mode in tierc_defs:
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            n1 = int(y.sum()); n0 = int(n - n1)
            se0 = float(np.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0)))
            m_a05 = min_detectable_auroc(n1, n0, alpha=0.05, power=0.80)
            m_abh = min_detectable_auroc(n1, n0, alpha=0.05 / 21.0, power=0.80)
            rec = {
                "n_pos": n1, "n_neg": n0,
                "null_SE_A05": round(se0, 4),
                "min_detectable_AUROC_80pct_alpha05": round(m_a05, 4),
                "min_detectable_AUROC_80pct_familyBH": round(m_abh, 4),
                "methods": {},
            }
            for mk in ["C1", "PerturbGLS_Closed", "PerturbGLS_FA"]:
                v = cons[mk]
                stat = -v if mode == "neg" else (np.abs(v) if mode == "abs" else v)
                auc = float(roc_auc_score(y, stat))
                ci95, bse = stratified_target_boot_ci(stat, y, rng, NBOOT)
                hm_se = hanley_mcneil_se(auc, n1, n0)
                rec["methods"][mk] = {
                    "auroc": round(auc, 4), "boot_ci95": ci95, "boot_se": bse, "hanley_mcneil_se": round(hm_se, 4)
                }
            out["part1_tierC_power_analysis"][cn][tname] = rec

        # ---- PART 2: Suite 4 3-subgroup decomposition & per-gene table
        out["part2_suite4_subgroup_decomposition"][cn] = {}
        for sg_name, (genes_list, exp_sign) in SUBGROUPS.items():
            gset = set(genes_list)
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            n1 = int(y.sum()); n0 = int(n - n1)
            draws_d = stratified_draws(st_dual, y, rng, NPERM)
            sg_rec = {"n_pos": n1, "expected_sign": exp_sign, "genes_present": [g for g in genes_list if g in set(tn)], "methods": {}}
            for mk, v in cons.items():
                stat_dir = v if exp_sign == +1 else -v
                stat_abs = np.abs(v)
                r_dir = rankdata(stat_dir); r_abs = rankdata(stat_abs)
                auc_d = auc_rank(r_dir, y); auc_a = auc_rank(r_abs, y)
                p_d = float((1 + np.sum([auc_rank(r_dir, yb) >= auc_d for yb in draws_d])) / (1 + len(draws_d)))
                p_a = float((1 + np.sum([auc_rank(r_abs, yb) >= auc_a for yb in draws_d])) / (1 + len(draws_d)))
                ci_d, _ = stratified_target_boot_ci(stat_dir, y, rng, NBOOT)
                ci_a, _ = stratified_target_boot_ci(stat_abs, y, rng, NBOOT)
                sg_rec["methods"][mk] = {
                    "signed_auroc": round(auc_d, 4), "signed_ci95": ci_d, "signed_p_dual": round(p_d, 5),
                    "abs_auroc": round(auc_a, 4), "abs_ci95": ci_a, "abs_p_dual": round(p_a, 5),
                }
            out["part2_suite4_subgroup_decomposition"][cn][sg_name] = sg_rec

        # Per-gene percentile rank & sign table for all 30 Suite 4 genes
        t2ix = {t: i for i, t in enumerate(tn)}
        pct_c1 = rankdata(cons["C1"]) / n * 100.0
        pct_pg = rankdata(cons["PerturbGLS_FA"]) / n * 100.0
        rows = []
        for sg_name, (genes_list, exp_sign) in SUBGROUPS.items():
            for g in genes_list:
                if g in t2ix:
                    ix = t2ix[g]
                    z_c1 = float(cons["C1"][ix]); z_pg = float(cons["PerturbGLS_FA"][ix])
                    rows.append({
                        "gene": g, "subgroup": sg_name, "expected_sign": exp_sign, "present": True,
                        "C1_zscore": round(z_c1, 3), "C1_percentile": round(float(pct_c1[ix]), 1),
                        "C1_sign_match": bool((z_c1 > 0) == (exp_sign > 0)),
                        "PerturbGLS_FA_zscore": round(z_pg, 3), "PerturbGLS_FA_percentile": round(float(pct_pg[ix]), 1),
                        "PerturbGLS_FA_sign_match": bool((z_pg > 0) == (exp_sign > 0)),
                        "target_L2_norm": round(float(l2[ix]), 3),
                    })
                else:
                    rows.append({"gene": g, "subgroup": sg_name, "expected_sign": exp_sign, "present": False})
        out["part2_suite4_per_gene_table"][cn] = rows

        print(f"  [{cn:8s}] Subgroups signed AUROC (PerturbGLS_FA): "
              f"Stem={out['part2_suite4_subgroup_decomposition'][cn]['Stemness_NaiveCM']['methods']['PerturbGLS_FA']['signed_auroc']:.4f} "
              f"(p={out['part2_suite4_subgroup_decomposition'][cn]['Stemness_NaiveCM']['methods']['PerturbGLS_FA']['signed_p_dual']:.4f}) | "
              f"EffExh={out['part2_suite4_subgroup_decomposition'][cn]['Effector_Exhaustion_TFs']['methods']['PerturbGLS_FA']['signed_auroc']:.4f} "
              f"(p={out['part2_suite4_subgroup_decomposition'][cn]['Effector_Exhaustion_TFs']['methods']['PerturbGLS_FA']['signed_p_dual']:.4f}) | "
              f"SenCycle={out['part2_suite4_subgroup_decomposition'][cn]['Senescence_CellCycle_mTOR_NFkB']['methods']['PerturbGLS_FA']['signed_auroc']:.4f} "
              f"(p={out['part2_suite4_subgroup_decomposition'][cn]['Senescence_CellCycle_mTOR_NFkB']['methods']['PerturbGLS_FA']['signed_p_dual']:.4f})", flush=True)

    # Mean3 summary for Tier C & Subgroups
    out["part1_tierC_power_analysis"]["mean3_summary"] = {}
    for tname, _, _ in tierc_defs:
        out["part1_tierC_power_analysis"]["mean3_summary"][tname] = {
            "n_pos_Rest": out["part1_tierC_power_analysis"]["Rest"][tname]["n_pos"],
            "min_detectable_AUROC_80pct_alpha05": out["part1_tierC_power_analysis"]["Rest"][tname]["min_detectable_AUROC_80pct_alpha05"],
            "min_detectable_AUROC_80pct_familyBH": out["part1_tierC_power_analysis"]["Rest"][tname]["min_detectable_AUROC_80pct_familyBH"],
            "C1_auroc_mean3": round(float(np.mean([out["part1_tierC_power_analysis"][c][tname]["methods"]["C1"]["auroc"] for c in V.C.CONDS])), 4),
            "PerturbGLS_FA_auroc_mean3": round(float(np.mean([out["part1_tierC_power_analysis"][c][tname]["methods"]["PerturbGLS_FA"]["auroc"] for c in V.C.CONDS])), 4),
        }

    # ---- PART 3: Exact 2^K sign-flip permutation formal verification & 4 minor V13 housekeeping items
    v12_1 = json.loads((ROOT / "04_results/tables/v12/v12_1_universality.json").read_text())
    v12_4 = json.loads((ROOT / "04_results/tables/v12/v12_4_gold_suites.json").read_text())
    v13_4 = json.loads((ROOT / "04_results/tables/v13/v13_4_stats_robustness.json").read_text())

    # Formal exact 2^K sign-flip permutation on per-cohort paired delta d_k = mean_{j!=k}(R1_kj - R0_kj)
    signflip_audit = {}
    v12_vars = v12_1["variants"]
    for var in ["mix", "unif"]:
        vc = v12_vars[var]["conditions"] if "conditions" in v12_vars[var] else v12_vars[var]
        # Mean across 3 conditions of R1 - R0
        D_mats = [np.array(vc[c]["R1_matrix"]) - np.array(vc[c]["R0_matrix"]) for c in V.C.CONDS]
        D_mean = np.mean(D_mats, axis=0)
        K = D_mean.shape[0]
        # Per-cohort marginal paired gain d_k = mean_{j != k} (R1_{kj} - R0_{kj}); note mean(d_k) == mean_{i<j}(R1_ij - R0_ij)!
        d_k = np.array([D_mean[k, [j for j in range(K) if j != k]].mean() for k in range(K)])
        obs_T = float(d_k.mean())
        # Exact enumeration over all 2^K sign vectors s in {-1, +1}^K
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=K)))
        null_T = (signs @ d_k) / K
        p_one = float(np.mean(null_T >= obs_T - 1e-12))
        p_two = float(np.mean(np.abs(null_T) >= abs(obs_T) - 1e-12))
        # Also verify exact Jackknife SE & 95% t-CI on leave-one-cohort-out means
        jk_vals = np.array([D_mean[np.ix_([i for i in range(K) if i != h], [i for i in range(K) if i != h])][
            np.triu_indices(K - 1, 1)].mean() for h in range(K)])
        jk_se = float(np.sqrt((K - 1) / K * np.sum((jk_vals - jk_vals.mean()) ** 2)))
        signflip_audit[var] = {
            "K": K, "n_exact_sign_vectors": int(2 ** K),
            "null_hypothesis": "H0: paired per-cohort marginal gain d_k = mean_{j!=k}(rho_C1(k,j) - rho_C0(k,j)) is symmetric about 0 under independent sign flips s_k in {-1,+1}",
            "test_statistic": "T = mean_k(d_k) == exact mean pairwise delta(C1 - C0)",
            "obs_delta_mean3": round(obs_T, 4),
            "per_cohort_d_k": [round(float(x), 4) for x in d_k],
            "n_cohorts_positive_d_k": int(np.sum(d_k > 0)),
            "exact_p_onesided": round(p_one, 6),
            "exact_p_twosided": round(p_two, 6),
            "jackknife_se": round(jk_se, 4),
            "v13_4_recorded_signflip": v13_4.get("part4_stats_calibration", {}).get("bootstrap_jackknife_signperm_comparison", {}).get(var),
        }

    # Audit the 4 minor v13 housekeeping items
    s3_qs = []
    bh_s3 = v12_4.get("bh", {}).get("S3", [])
    if isinstance(bh_s3, list):
        for rec in bh_s3:
            if isinstance(rec, dict) and "q_bh" in rec:
                s3_qs.append((rec.get("cond", ""), rec.get("test", ""), rec.get("method", ""), float(rec["q_bh"])))
    elif isinstance(bh_s3, dict):
        for k, val in bh_s3.items():
            if isinstance(val, dict) and "q_bh" in val:
                s3_qs.append(("", str(k), "", float(val["q_bh"])))
    if not s3_qs and "bh_summary" in v12_4 and "S3" in v12_4["bh_summary"]:
        s3_sum = v12_4["bh_summary"]["S3"]
        if isinstance(s3_sum, dict) and "min_q" in s3_sum:
            s3_qs.append(("all", "S3_summary", "all", float(s3_sum["min_q"])))
    min_s3 = min(s3_qs, key=lambda x: x[3]) if s3_qs else None
    vc_mix = v12_1["variants"]["mix"]["conditions"] if "conditions" in v12_1["variants"]["mix"] else v12_1["variants"]["mix"]
    R0_48 = np.array(vc_mix["Stim48hr"]["R0_matrix"]); R1_48 = np.array(vc_mix["Stim48hr"]["R1_matrix"])
    iu11 = np.triu_indices(11, 1)
    n_neg0_48 = int(np.sum(R0_48[iu11] < 0)); n_neg1_48 = int(np.sum(R1_48[iu11] < 0))
    # Check local mentions of Kared / Lo Tartaro / Shetty in 01_data
    kls_hits = {}
    for kw in ["kared", "tartaro", "shetty"]:
        hits = [str(p.relative_to(ROOT)) for p in (ROOT / "01_data").rglob("*") if kw in p.name.lower()]
        kls_hits[kw] = hits[:10]

    out["part3_exact_signflip_and_v13_housekeeping"] = {
        "exact_signflip_audit": signflip_audit,
        "housekeeping_4items": {
            "item1_Kared_LoTartaro_Shetty_in_01_data": kls_hits,
            "item2_Suite3_min_q_exact": {
                "cond": min_s3[0], "test": min_s3[1], "method": min_s3[2],
                "exact_q": round(min_s3[3], 6), "rounded_3dp": round(min_s3[3], 3), "rounded_4dp": round(min_s3[3], 4)
            } if min_s3 else None,
            "item3_Stim48hr_mix_neg_pairs": {
                "C0_neg_count": f"{n_neg0_48}/55", "C0_neg_pct_exact": round(100.0 * n_neg0_48 / 55.0, 2),
                "C1_neg_count": f"{n_neg1_48}/55", "C1_neg_pct_exact": round(100.0 * n_neg1_48 / 55.0, 2),
            },
            "item4_Zhu_OneK1K_naming_provenance": (
                "Cohort ID 'Zhu_OneK1K' in frozen manifests refers to the OneK1K population PBMC cohort "
                "(Yazar et al., Science 2022; n=981 healthy donors), originally pre-aligned to the Zhu 2026 "
                "Perturb-seq 5,116-gene axis in our v10/v11 preprocessing; in the manuscript it is labeled "
                "'OneK1K' (Yazar et al. 2022) to avoid confusion with the Zhu 2026 Perturb-seq screen."
            ),
        },
    }

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V14-4 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
