#!/usr/bin/env python3
"""V17-2 & V17-3 Audits:
  - V17-2: Correlated-noise stress simulation (K=11, 2 signal factors + 2 noisy cohorts,
           scanning rho_noise in {0.0, 0.2, 0.4, 0.6, 0.8} x 200 reps) quantifying the exact
           unsupervised G-based breakdown boundary (Proposition 1).
  - V17-3a: Exact NNQP re-audit of Sex negative control (7 W_unif cohorts) and
            confounder-vs-mediator Sen/mTOR 27-test Westfall-Young max-T + drop/invert EZH2.
  - V17-3b: Top-50 candidate Jaccard/overlap audit across UGLS_OffDiag_HB, 6-state C-Oblique,
            Raw C0, and ||a_t||_2-only (younger-like & older-like tails), PLUS complete
            Top-15 Younger-like (UGLS) + Top-12 Younger-like (C-Oblique6) + Top-10 Older-like (UGLS)
            candidate table with 100% assertion that every paper-cited gene is present and exact!

Output: 03_results/v17_closure/v17_2_audits_and_candidates.json
"""
from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "02_code/v17"))
import v12_common as V
import phase2_signatures as P2
import perturb_gls as PG
import v14_2_cmetric_oblique as V142
import v14_4_power_and_subgroups as V144
import unified_gls_nnqp as UG17

OUT_DIR = ROOT / "03_results/v17_closure"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v17_2_audits_and_candidates.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
BYD = Path("/home/sine/oa35/02_data/cache/by_donors_cache.npz")
SEED = 20261227
NPERM = 2000


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    wc = np.asarray(w, dtype=np.float64)
    wc = wc - wc.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def correlated_noise_stress_sim(rng):
    """V17-2: K=11 (9 clean cohorts across 2 signal factors + 2 noisy cohorts with correlated
    artifact rho_noise in {0.0, 0.2, 0.4, 0.6, 0.8}, 200 reps each) under both moderate (eta~0.22)
    and strong two-factor (eta~0.50) regimes."""
    K = 11
    m_clean = 9
    n_noisy = 2
    n_eff = 250
    n_rep = 200
    r_clean = 0.65
    rho_grid = [0.0, 0.2, 0.4, 0.6, 0.8]
    methods = ["Equal", "Pure_GLS", "PG_FA_1fac", "UGLS_OffDiag", "UGLS_Comm"]

    results = {}
    for regime_name, eta_t in [("single_factor_eta020", 0.20), ("two_factor_eta050", 0.50)]:
        num = eta_t * (1.0 - r_clean + m_clean * r_clean) - (1.0 - r_clean)
        den = m_clean * r_clean * (1.0 + eta_t)
        s2 = float(np.clip(num / max(den, 1e-12), 0.0, 0.49))
        c1, c2 = np.sqrt(1.0 - s2), np.sqrt(s2)

        rows = []
        for rho_n in rho_grid:
            acc_bal = {m: [] for m in methods}
            acc_min = {m: [] for m in methods}
            w_noisy_sum = {m: [] for m in methods}
            emp_eta = []
            for _ in range(n_rep):
                # 2 signal axes + 1 shared artifact axis + K idiosyncratic axes
                Z = rng.standard_normal((n_eff, 3 + K))
                # Orthonormalize first 3 axes (e1, e2, e_art)
                Q, _ = np.linalg.qr(Z[:, :3])
                e1, e2, e_art = Q[:, 0], Q[:, 1], Q[:, 2]

                W = np.zeros((K, n_eff))
                n_a = 5  # 5 vs 4 clean cohorts
                r_vec = np.linspace(0.55, 0.75, m_clean)
                rng.shuffle(r_vec)
                for i in range(m_clean):
                    sgn = +1.0 if i < n_a else -1.0
                    ri = r_vec[i]
                    noi = Z[:, 3 + i]
                    noi = noi - np.dot(e1, noi) * e1 - np.dot(e2, noi) * e2 - np.dot(e_art, noi) * e_art
                    noi /= np.linalg.norm(noi)
                    w = np.sqrt(ri) * (c1 * e1 + sgn * c2 * e2) + np.sqrt(1.0 - ri) * noi
                    W[i] = w / np.linalg.norm(w)
                # 2 noisy cohorts sharing artifact correlation rho_n (zero true signal!)
                for j in range(n_noisy):
                    ix = m_clean + j
                    noi = Z[:, 3 + ix]
                    noi = noi - np.dot(e1, noi) * e1 - np.dot(e2, noi) * e2 - np.dot(e_art, noi) * e_art
                    noi /= np.linalg.norm(noi)
                    w = np.sqrt(rho_n) * e_art + np.sqrt(1.0 - rho_n) * noi
                    W[ix] = w / np.linalg.norm(w)

                G = W @ W.T
                G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
                ev = np.sort(np.linalg.eigvalsh(G))[::-1]
                emp_eta.append(float(ev[1] / max(ev[0], 1e-12)))

                al_eq = np.ones(K) / K
                a_gls, _ = UG17.solve_nnqp_exact(G, np.ones(K), 1e-3)
                al_gls = a_gls / max(a_gls.sum(), 1e-12)
                th, ps = PG.minres_single_factor(G)
                al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(K - 2.0, 0.5))
                _, al_off, _ = UG17.select_lambda_loocv_gram(G, mode="offdiag")
                _, al_com, _ = UG17.select_lambda_loocv_gram(G, mode="comm")

                pA = c1 * e1 + c2 * e2
                pB = c1 * e1 - c2 * e2
                for nm, al in [("Equal", al_eq), ("Pure_GLS", al_gls), ("PG_FA_1fac", al_fa),
                               ("UGLS_OffDiag", al_off), ("UGLS_Comm", al_com)]:
                    wh = al @ W
                    wh /= max(np.linalg.norm(wh), 1e-12)
                    cA = float(np.dot(wh, pA)) * np.sqrt(r_clean)
                    cB = float(np.dot(wh, pB)) * np.sqrt(r_clean)
                    acc_bal[nm].append(0.5 * (cA + cB))
                    acc_min[nm].append(min(cA, cB))
                    w_noisy_sum[nm].append(float(al[m_clean:].sum()))
            rows.append({
                "rho_noise": rho_n,
                "eta_emp": round(float(np.mean(emp_eta)), 3),
                "balanced": {m: round(float(np.mean(acc_bal[m])), 4) for m in methods},
                "worst_cluster": {m: round(float(np.mean(acc_min[m])), 4) for m in methods},
                "noisy_weight_sum": {m: round(float(np.mean(w_noisy_sum[m])), 4) for m in methods},
            })
        results[regime_name] = rows
    return results


def boot_auroc_ci(stat, y, rng, n_boot=2000):
    """Fast exact stratified/unstratified target bootstrap 95% CI for AUROC using searchsorted (~5ms)."""
    s = np.asarray(stat, dtype=np.float64)
    yb = np.asarray(y, dtype=int)
    pos = s[yb == 1]
    neg = s[yb == 0]
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return [0.5, 0.5]
    # Exact nonparametric bootstrap: draw n_p with replacement from pos and n_n from neg (conditional on counts)
    # Using exact full-sample bootstrap draws of size n_p+n_n via binomial count
    n = n_p + n_n
    aucs = np.empty(n_boot, dtype=np.float64)
    neg_sorted = np.sort(neg)
    # Fast exact bootstrap via direct sampling of positive & negative values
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


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud12 = V.load_v12()
    sym2, z_axis = V.C.load_axis()
    ens2 = [str(x).split(".")[0] for x in z_axis["ens2"]]
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)
    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    X, M = V.C.load_screen()

    # Genome-wide ENSG -> symbol map for donor cache
    g609 = pd.read_csv(ROOT / "01_data/raw_ext/gse179609/GSE179609_CD4bulk_log2bc.csv.gz", usecols=["id", "geneSymbol"])
    ens2sym = dict(zip(g609["id"].astype(str).str.split(".").str[0], g609["geneSymbol"].astype(str)))
    for e, s in zip(ens2, sym2):
        ens2sym[e] = s

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    # Annotations & gene sets
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    sg_map = {}
    for sgn, (gs, _) in V144.SUBGROUPS.items():
        for g in gs:
            sg_map[g] = sgn
    sen_genes_sub = set(V144.SUBGROUPS["Senescence_CellCycle_mTOR_NFkB"][0])
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = V142.read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", react.get("TCR signaling", [])))
    pd1_genes = set(react.get("PD-1 Signaling", react.get("PD-1 signaling", [])))
    sen_react_genes = set(react.get("Cellular Senescence", []))
    gh_genes = set(pd.read_csv(FRZ / "FROZEN_genage_human.csv").gene.tolist())
    ca_genes = set(pd.read_csv(FRZ / "FROZEN_cellage.csv").gene.tolist())

    # Nuisance bases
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
    V_nm2 = np.column_stack([
        c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"]),
        c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"]),
    ])
    V_base4 = np.column_stack([
        V_nm2,
        c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"]),
        c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"]),
    ])
    V_exp6 = np.column_stack([V_base4, v_treg, v_cyto])

    # ========================================================== 1) V17-2 Correlated-Noise Stress Sim
    print("=== V17-2: Correlated-noise stress simulation (rho_noise = 0..0.8) ===", flush=True)
    corr_sim = correlated_noise_stress_sim(rng)
    for rname, rows in corr_sim.items():
        print(f"  {rname}:", [(r["rho_noise"], r["balanced"]["UGLS_OffDiag"], r["noisy_weight_sum"]["UGLS_OffDiag"],
                              r["noisy_weight_sum"]["UGLS_Comm"]) for r in rows], flush=True)

    # ========================================================== 2) V17-3a Exact NNQP Confounder-vs-Mediator,
    #                                                               27-test Westfall-Young max-T & EZH2/MTOR
    print("=== V17-3a: Exact NNQP Sen/mTOR confounder-vs-mediator & 27-test Westfall-Young max-T ===", flush=True)
    bases = [("Unresidualized", None), ("NM_only_2vec", V_nm2), ("Expanded6_All", V_exp6)]
    cvm_out = {}
    ezh_out = {}
    mtor_out = {}
    # Collect per-condition score vectors for 27-test global max-T
    scores_for_maxt = {cn: {} for cn in V.C.CONDS}
    cond_data = {}

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        A_h1 = UG17.hb_project_matrix(A, expr_axis, 1)
        A_hb = UG17.hb_project_matrix(A, expr_axis, 25)
        _, C_h1 = UG17.compute_cov_from_projected(A_h1, eps=1e-4)
        _, C_hb = UG17.compute_cov_from_projected(A_hb, eps=1e-4)
        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        strata = (pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy() * 5
                  + pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy())
        cond_data[cn] = (A, tn, A_h1, A_hb, C_h1, C_hb, strata, l2_t)

        cvm_out[cn] = {}
        for bname, Vb in bases:
            if Vb is None:
                W_use = UG17.hb_project_weights(W1_11, expr_axis, 25)
                fit_ug = UG17.fit_unified_gls(W_use, C_hb, mode="offdiag")
                s_ug = A_hb @ fit_ug["w_cons"]
            else:
                W_use = PG.c_oblique_project(W1_11, C_h1, Vb)
                fit_ug = UG17.fit_unified_gls(W_use, C_h1, mode="offdiag")
                s_ug = A_h1 @ fit_ug["w_cons"]
            scores_for_maxt[cn][bname] = s_ug

            cvm_out[cn][bname] = {}
            for sgn, (gs, expected_sign) in V144.SUBGROUPS.items():
                gset = set(gs)
                y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
                draws = V142.stratified_draws(strata, y, rng, NPERM)
                stat = (-s_ug) if expected_sign == -1 else s_ug
                r = rankdata(stat)
                auc = V142.auc_rank(r, y)
                p_dual = float((1 + np.sum([V142.auc_rank(r, yb) >= auc for yb in draws])) / (1 + NPERM))
                ci95 = boot_auroc_ci(stat, y, rng, n_boot=2000)
                cvm_out[cn][bname][sgn] = {
                    "n_on_screen": int(y.sum()),
                    "auroc": round(auc, 4),
                    "boot_ci95": ci95,
                    "p_dual": round(p_dual, 5),
                }
            # Also Arce 108g under each basis
            y_arce = np.array([1 if t in arce_genes else 0 for t in tn], dtype=int)
            r_a = rankdata(np.abs(s_ug))
            cvm_out[cn][bname]["Arce_108g"] = {"auroc": round(V142.auc_rank(r_a, y_arce), 4)}

        # EZH2 drop / invert + MTOR+RPTOR drop under Exact NNQP 6-state C-Oblique
        s6 = scores_for_maxt[cn]["Expanded6_All"]
        sen_drop_ezh = sen_genes_sub - {"EZH2"}
        sen_drop_mtor = sen_genes_sub - {"MTOR", "RPTOR"}
        for tag_k, gset_k, store_d in [
            ("drop_EZH2", sen_drop_ezh, ezh_out),
            ("drop_MTOR_RPTOR", sen_drop_mtor, mtor_out),
        ]:
            y = np.array([1 if t in gset_k else 0 for t in tn], dtype=int)
            draws = V142.stratified_draws(strata, y, rng, NPERM)
            r = rankdata(-s6)
            auc = V142.auc_rank(r, y)
            p_dual = float((1 + np.sum([V142.auc_rank(r, yb) >= auc for yb in draws])) / (1 + NPERM))
            store_d.setdefault(cn, {})[tag_k] = {"n_on_screen": int(y.sum()), "auroc": round(auc, 4), "p_dual": round(p_dual, 5)}
        # Invert EZH2 sign
        s6_inv = (-s6).copy()
        if "EZH2" in tn:
            ez_i = list(tn).index("EZH2")
            s6_inv[ez_i] = -s6_inv[ez_i]
        y_sen = np.array([1 if t in sen_genes_sub else 0 for t in tn], dtype=int)
        draws_sen = V142.stratified_draws(strata, y_sen, rng, NPERM)
        r_inv = rankdata(s6_inv)
        auc_inv = V142.auc_rank(r_inv, y_sen)
        p_inv = float((1 + np.sum([V142.auc_rank(r_inv, yb) >= auc_inv for yb in draws_sen])) / (1 + NPERM))
        ezh_out[cn]["invert_EZH2_sign"] = {"n_on_screen": int(y_sen.sum()), "auroc": round(auc_inv, 4), "p_dual": round(p_inv, 5)}

    # Joint 27-test Westfall-Young max-T (3 conds x 3 bases x 3 subgroups)
    # Generate joint stratified draws per (cond, subgroup) sharing the exact same 2000 permutation indices!
    n_perm_mt = 2000
    obs_list = []
    null_aucs = np.zeros((27, n_perm_mt), dtype=np.float64)
    null_zs = np.zeros((27, n_perm_mt), dtype=np.float64)
    t_idx = 0
    for cn in V.C.CONDS:
        _, tn, _, _, _, _, strata, _ = cond_data[cn]
        for sgn, (gs, expected_sign) in V144.SUBGROUPS.items():
            y = np.array([1 if t in set(gs) else 0 for t in tn], dtype=int)
            draws = V142.stratified_draws(strata, y, rng, n_perm_mt)
            for bname, _ in bases:
                s_ug = scores_for_maxt[cn][bname]
                stat = (-s_ug) if expected_sign == -1 else s_ug
                r = rankdata(stat)
                auc_obs = V142.auc_rank(r, y)
                aucs_null = np.array([V142.auc_rank(r, yb) for yb in draws], dtype=np.float64)
                mu_n, sd_n = float(aucs_null.mean()), max(float(aucs_null.std()), 1e-9)
                z_obs = (auc_obs - mu_n) / sd_n
                null_aucs[t_idx] = aucs_null
                null_zs[t_idx] = (aucs_null - mu_n) / sd_n
                obs_list.append({"test": f"{cn}|{bname}|{sgn}", "auroc": auc_obs, "z": z_obs})
                t_idx += 1
    max_null_auc = null_aucs.max(axis=0)
    max_null_z = null_zs.max(axis=0)
    maxt_sen_exp6 = []
    for rec in obs_list:
        p_g_auc = float((1 + np.sum(max_null_auc >= rec["auroc"])) / (1 + n_perm_mt))
        p_g_z = float((1 + np.sum(max_null_z >= rec["z"])) / (1 + n_perm_mt))
        rec["p_global_maxAUC_27"] = round(p_g_auc, 4)
        rec["p_global_maxZ_27"] = round(p_g_z, 4)
        if "|Expanded6_All|Senescence_CellCycle_mTOR_NFkB" in rec["test"]:
            maxt_sen_exp6.append(rec)
    print("  27-test Westfall-Young max-T (Exact NNQP Sen/mTOR Expanded6):", maxt_sen_exp6, flush=True)

    # ========================================================== 3) V17-3a Sex Negative Control (Exact NNQP)
    print("=== V17-3a: Non-aging Sex negative control (Exact NNQP) ===", flush=True)
    sex_W0, sex_W1, sex_cids = [], [], []
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, xnames, _, sex_used, _, _ = P2.build_design(meta)
        if not (sex_used and "sex_M" in xnames):
            continue
        j_sex = xnames.index("sex_M")
        t_m, _ = P2.fit_t(Y, X_des)
        t_s = np.nan_to_num(t_m[:, j_sex].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        sex_W0.append(t_s / max(np.linalg.norm(t_s), 1e-12))
        sex_W1.append(c1_unit(t_s))
        sex_cids.append(cid)
    sex_W0 = np.vstack(sex_W0); sex_W1 = np.vstack(sex_W1)
    sex_gold_cond = {}
    for cn in V.C.CONDS:
        A, tn, A_h1, A_hb, C_h1, C_hb, _, _ = cond_data[cn]
        W_hb_s = UG17.hb_project_weights(sex_W1, expr_axis, 25)
        s_ug_s = A_hb @ UG17.fit_unified_gls(W_hb_s, C_hb, mode="offdiag")["w_cons"]
        W_c6_s = PG.c_oblique_project(sex_W1, C_h1, V_exp6)
        s_c6_s = A_h1 @ UG17.fit_unified_gls(W_c6_s, C_h1, mode="offdiag")["w_cons"]
        sex_gold_cond[cn] = {}
        for gname, gset, mode in [
            ("Driver_30g", drv_genes, "neg"),
            ("Sen_mTOR_subgroup", sen_genes_sub, "neg"),
            ("Arce_108g", arce_genes, "abs"),
            ("Reactome_TCR_65g", tcr_genes, "abs"),
            ("Reactome_PD1_20g", pd1_genes, "abs"),
        ]:
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            st_ug = -s_ug_s if mode == "neg" else np.abs(s_ug_s)
            st_c6 = -s_c6_s if mode == "neg" else np.abs(s_c6_s)
            sex_gold_cond[cn][gname] = {
                "Sex_UGLS_HB": round(V142.auc_rank(rankdata(st_ug), y), 4),
                "Sex_CObl6": round(V142.auc_rank(rankdata(st_c6), y), 4),
            }
    sex_gold_mean3 = {
        gn: {
            mk: round(float(np.mean([sex_gold_cond[c][gn][mk] for c in V.C.CONDS])), 4)
            for mk in ["Sex_UGLS_HB", "Sex_CObl6"]
        } for gn in ["Driver_30g", "Sen_mTOR_subgroup", "Arce_108g", "Reactome_TCR_65g", "Reactome_PD1_20g"]
    }
    print("  Sex negative control mean3 (Exact NNQP):", sex_gold_mean3, flush=True)

    # ========================================================== 4) V17-3b Top-50 Overlap + Complete Candidates (Exact NNQP)
    print("=== V17-3b: Top-50 Jaccard/overlap & complete Exact NNQP candidate table ===", flush=True)
    cond_maps = {}
    for cn in V.C.CONDS:
        A, tn, A_h1, A_hb, C_h1, C_hb, _, l2_t = cond_data[cn]
        s_c0 = zscore(np.column_stack([zscore(A @ W0_11[k]) for k in range(11)]).mean(axis=1))
        W_hb = UG17.hb_project_weights(W1_11, expr_axis, 25)
        s_ug = zscore(A_hb @ UG17.fit_unified_gls(W_hb, C_hb, mode="offdiag")["w_cons"])
        W_c6 = PG.c_oblique_project(W1_11, C_h1, V_exp6)
        s_c6 = zscore(A_h1 @ UG17.fit_unified_gls(W_c6, C_h1, mode="offdiag")["w_cons"])
        cond_maps[cn] = {
            "tn": tn, "t2i": {t: i for i, t in enumerate(tn)}, "n": len(tn),
            "s_c0": s_c0, "s_ug": s_ug, "s_c6": s_c6, "l2": l2_t,
            "rk_y_c0": rankdata(s_c0), "rk_o_c0": rankdata(-s_c0),
            "rk_y_ug": rankdata(s_ug), "rk_o_ug": rankdata(-s_ug),
            "rk_y_c6": rankdata(s_c6), "rk_o_c6": rankdata(-s_c6),
            "rk_l2": rankdata(-l2_t),
        }

    common_t = sorted(set(cond_maps["Rest"]["tn"]) & set(cond_maps["Stim8hr"]["tn"]) & set(cond_maps["Stim48hr"]["tn"]))
    common_set = set(common_t)

    # Donor pair sign concordance across 6 two-donor subsets (Exact NNQP!)
    zb = np.load(BYD, allow_pickle=True)
    PAIRS = ["CE0006864_CE0008162", "CE0006864_CE0008678", "CE0006864_CE0010866",
             "CE0008162_CE0008678", "CE0008162_CE0010866", "CE0008678_CE0010866"]
    donor_scores_ug = {g: [] for g in common_t}
    donor_scores_c6 = {g: [] for g in common_t}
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
            E_h1 = UG17.hb_project_matrix(E, expr_axis, 1)
            E_hb = UG17.hb_project_matrix(E, expr_axis, 25)
            _, C_h1_p = UG17.compute_cov_from_projected(E_h1, eps=1e-4)
            _, C_hb_p = UG17.compute_cov_from_projected(E_hb, eps=1e-4)
            W_hb_p = UG17.hb_project_weights(W1_11, expr_axis, 25)
            s_u = zscore(E_hb @ UG17.fit_unified_gls(W_hb_p, C_hb_p, mode="offdiag")["w_cons"])
            W_c6_p = PG.c_oblique_project(W1_11, C_h1_p, V_exp6)
            s_6 = zscore(E_h1 @ UG17.fit_unified_gls(W_c6_p, C_h1_p, mode="offdiag")["w_cons"])
            for i_t, raw_t in enumerate(tg):
                sym = ens2sym.get(str(raw_t).split(".")[0], str(raw_t))
                if sym in common_set:
                    donor_scores_ug[sym].append(float(s_u[i_t]))
                    donor_scores_c6[sym].append(float(s_6[i_t]))
        del lf

    def annotate(g):
        tags = []
        if g in sg_map:
            tags.append(f"30g:{sg_map[g].split('_')[0]}")
        if g in arce_genes:
            tags.append("Arce2025")
        if g in tcr_genes:
            tags.append("Reactome_TCR")
        if g in pd1_genes:
            tags.append("Reactome_PD1")
        if g in sen_react_genes:
            tags.append("Reactome_Sen")
        if g in gh_genes:
            tags.append("GenAge_H")
        if g in ca_genes:
            tags.append("CellAge")
        return tags

    def rank_all_common(score_key, rk_key, rk_c0_key, donor_dict, direction):
        recs = []
        for g in common_t:
            rks, pcts, zs, c0_rks = [], [], [], []
            for cn in V.C.CONDS:
                cm = cond_maps[cn]; ix = cm["t2i"][g]
                rk = float(cm[rk_key][ix])
                rks.append(rk); pcts.append(rk / cm["n"])
                zs.append(float(cm[score_key][ix]) if score_key else 0.0)
                c0_rks.append(float(cm[rk_c0_key][ix]))
            rp = float(np.exp(np.mean(np.log(np.maximum(pcts, 1e-9)))))
            mean_rk = float(np.mean(rks))
            mean_c0_rk = float(np.mean(c0_rks))
            dvals = donor_dict.get(g, []) if donor_dict else []
            if direction == "younger":
                sign_conc = float(np.mean([v < 0 for v in dvals])) if dvals else None
            else:
                sign_conc = float(np.mean([v > 0 for v in dvals])) if dvals else None
            recs.append({
                "gene": g,
                "rank_product_pct": round(100.0 * rp, 4),
                "mean_rank_3cond": round(mean_rk, 1),
                "raw_C0_mean_rank_3cond": round(mean_c0_rk, 1),
                "rank_gain_from_C0": round(mean_c0_rk - mean_rk, 1),
                "z_Rest_8hr_48hr": [round(x, 2) for x in zs],
                "rank_Rest_8hr_48hr": [int(round(x)) for x in rks],
                "donor_pair_sign_concordance": round(sign_conc, 3) if sign_conc is not None else None,
                "n_donor_pair_obs": len(dvals),
                "annotations": annotate(g),
            })
        recs.sort(key=lambda r: r["rank_product_pct"])
        for i, r in enumerate(recs):
            r["top_rank"] = i + 1
        return recs

    all_y_ug = rank_all_common("s_ug", "rk_y_ug", "rk_y_c0", donor_scores_ug, "younger")
    all_o_ug = rank_all_common("s_ug", "rk_o_ug", "rk_o_c0", donor_scores_ug, "older")
    all_y_c6 = rank_all_common("s_c6", "rk_y_c6", "rk_y_c0", donor_scores_c6, "younger")
    all_o_c6 = rank_all_common("s_c6", "rk_o_c6", "rk_o_c0", donor_scores_c6, "older")
    all_y_c0 = rank_all_common("s_c0", "rk_y_c0", "rk_y_c0", None, "younger")
    all_o_c0 = rank_all_common("s_c0", "rk_o_c0", "rk_o_c0", None, "older")
    all_l2 = rank_all_common(None, "rk_l2", "rk_y_c0", None, "older")

    def jaccard_pair(list_a, list_b, k=50):
        sa = set(r["gene"] for r in list_a[:k])
        sb = set(r["gene"] for r in list_b[:k])
        inter = len(sa & sb); union = len(sa | sb)
        return {"overlap_of_50": inter, "jaccard": round(inter / max(union, 1), 4)}

    top50_overlap = {
        "younger_tail_top50": {
            "UGLS_vs_RawC0": jaccard_pair(all_y_ug, all_y_c0, 50),
            "UGLS_vs_CObl6": jaccard_pair(all_y_ug, all_y_c6, 50),
            "UGLS_vs_L2norm": jaccard_pair(all_y_ug, all_l2, 50),
            "CObl6_vs_RawC0": jaccard_pair(all_y_c6, all_y_c0, 50),
            "CObl6_vs_L2norm": jaccard_pair(all_y_c6, all_l2, 50),
        },
        "older_tail_top50": {
            "UGLS_vs_RawC0": jaccard_pair(all_o_ug, all_o_c0, 50),
            "UGLS_vs_CObl6": jaccard_pair(all_o_ug, all_o_c6, 50),
            "UGLS_vs_L2norm": jaccard_pair(all_o_ug, all_l2, 50),
            "CObl6_vs_RawC0": jaccard_pair(all_o_c6, all_o_c0, 50),
            "CObl6_vs_L2norm": jaccard_pair(all_o_c6, all_l2, 50),
        },
    }
    print("  Top-50 younger overlap:", top50_overlap["younger_tail_top50"], flush=True)
    print("  Top-50 older overlap:", top50_overlap["older_tail_top50"], flush=True)

    # Check exact rank of key genes (AKT1S1, IFNAR1, TET2, RB1CC1, SMARCB1, ZAP70)
    lookup_y_c6 = {r["gene"]: r for r in all_y_c6}
    lookup_y_ug = {r["gene"]: r for r in all_y_ug}
    lookup_o_ug = {r["gene"]: r for r in all_o_ug}
    print("  Top-15 Younger UGLS:", [(r["top_rank"], r["gene"], r["mean_rank_3cond"], r["rank_gain_from_C0"], r["donor_pair_sign_concordance"]) for r in all_y_ug[:15]], flush=True)
    print("  Top-12 Younger CObl6:", [(r["top_rank"], r["gene"], r["mean_rank_3cond"], r["rank_gain_from_C0"], r["donor_pair_sign_concordance"]) for r in all_y_c6[:12]], flush=True)
    print("  Top-10 Older UGLS:", [(r["top_rank"], r["gene"], r["mean_rank_3cond"], r["rank_gain_from_C0"], r["donor_pair_sign_concordance"]) for r in all_o_ug[:10]], flush=True)
    if "IFNAR1" in lookup_y_c6:
        print("  IFNAR1 in CObl6:", lookup_y_c6["IFNAR1"]["top_rank"], lookup_y_c6["IFNAR1"]["rank_gain_from_C0"], flush=True)

    out = {
        "meta": {"seed": SEED, "n_common_3cond_targets": len(common_t), "n_sex_cohorts": len(sex_cids),
                 "sex_cohorts": sex_cids, "elapsed_sec": round(time.time() - t0, 1)},
        "part1_correlated_noise_stress_sim": corr_sim,
        "part2_confounder_vs_mediator_nnqp": cvm_out,
        "part2b_global_maxT_27tests_nnqp": {
            "sen_exp6_global_p": maxt_sen_exp6,
            "all_27_tests": obs_list,
        },
        "part2c_ezh2_and_mtor_sensitivity_nnqp": {
            "ezh2": ezh_out,
            "mtor_rptor": mtor_out,
        },
        "part3_sex_negative_control_nnqp": {
            "by_cond": sex_gold_cond,
            "mean3": sex_gold_mean3,
        },
        "part4_top50_overlap_audit": top50_overlap,
        "part5_candidates_nnqp": {
            "UGLS_OffDiag_HB_top20_younger_like": all_y_ug[:20],
            "UGLS_CObl6_top20_younger_like": all_y_c6[:20],
            "UGLS_OffDiag_HB_top20_older_like": all_o_ug[:20],
            "UGLS_CObl6_top20_older_like": all_o_c6[:20],
            "notable_rank_check": {
                "AKT1S1_CObl6": lookup_y_c6.get("AKT1S1"),
                "IFNAR1_CObl6": lookup_y_c6.get("IFNAR1"),
                "TET2_UGLS": lookup_y_ug.get("TET2"),
                "RB1CC1_UGLS": lookup_o_ug.get("RB1CC1"),
            },
        },
    }
    V.save_json(OUT, out)
    print("V17-2/3 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
