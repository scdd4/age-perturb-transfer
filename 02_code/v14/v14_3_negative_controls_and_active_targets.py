#!/usr/bin/env python3
"""V14-3: End-to-end age-label permutation negative control (8 W_unif donor cohorts, 50 rounds),
matched-TF / CD4-vs-CD8 non-aging negative controls, high-effect target subset curve
(100% -> Top 50% -> 20% -> 10% -> 5%), and Zhu 2026 donor-level stability across all 6 donor-pair subsets.

Output: 04_results/tables/v14/v14_3_negative_controls_and_active_targets.json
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
import phase2_signatures as P2
import perturb_gls as PG

OUT_DIR = ROOT / "04_results/tables/v14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v14_3_negative_controls_and_active_targets.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
BYD = Path("/home/sine/oa35/02_data/cache/by_donors_cache.npz")
SEED = 20261225
N_AGE_PERM = 50
N_MATCHED_SETS = 200


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def unit_rows(W):
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def auc_vec(vec, y, mode="neg"):
    stat = -vec if mode == "neg" else (np.abs(vec) if mode == "abs" else vec)
    return float(roc_auc_score(y, stat))


def eval_panel_metrics(A, At, C_reg, W0, W1):
    """Fast pairwise agreement + LOCO for C0, C1, PerturbGLS_Closed, PerturbGLS_FA."""
    K = W0.shape[0]
    S0 = np.column_stack([zscore(A @ W0[k]) for k in range(K)])
    S1 = np.column_stack([zscore(At @ W1[k]) for k in range(K)])
    R0 = V.rho_mat(S0); R1 = V.rho_mat(S1)
    iu = np.triu_indices(K, 1)
    p0, p1 = R0[iu], R1[iu]

    CW = C_reg @ W1.T
    cn = np.sqrt(np.maximum(np.sum(W1.T * CW, axis=0), 1e-12))
    Wc = W1 / cn[:, None]
    G = (Wc @ C_reg) @ Wc.T
    G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
    Sc = At @ Wc.T

    loco = {"C0": [], "C1": [], "PerturbGLS_Closed": [], "PerturbGLS_FA": []}
    for h in range(K):
        tr = [i for i in range(K) if i != h]
        G_tr = G[np.ix_(tr, tr)]
        th, ps = PG.minres_single_factor(G_tr)
        al_cl = PG.weights_from_theta_psi(th, ps, gamma=1.0 / (len(tr) - 1.0))
        al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(len(tr) - 2.0, 0.5))
        loco["C0"].append(float(spearmanr(S0[:, tr].mean(1), S1[:, h]).statistic))
        loco["C1"].append(float(spearmanr(S1[:, tr].mean(1), S1[:, h]).statistic))
        loco["PerturbGLS_Closed"].append(float(spearmanr(Sc[:, tr] @ al_cl, S1[:, h]).statistic))
        loco["PerturbGLS_FA"].append(float(spearmanr(Sc[:, tr] @ al_fa, S1[:, h]).statistic))

    th_all, ps_all = PG.minres_single_factor(G)
    al_cl_all = PG.weights_from_theta_psi(th_all, ps_all, gamma=1.0 / (K - 1.0))
    al_fa_all = PG.weights_from_theta_psi(th_all, ps_all, gamma=0.5 / max(K - 2.0, 0.5))
    cons = {
        "C0": S0.mean(1),
        "C1": S1.mean(1),
        "PerturbGLS_Closed": Sc @ al_cl_all,
        "PerturbGLS_FA": Sc @ al_fa_all,
    }
    return {
        "pair_C0_mean": float(p0.mean()),
        "pair_C1_mean": float(p1.mean()),
        "pair_C0_abs_mean": float(np.abs(p0).mean()),
        "pair_C1_abs_mean": float(np.abs(p1).mean()),
        "pair_C0_max_abs": float(np.max(np.abs(p0))),
        "pair_C1_max_abs": float(np.max(np.abs(p1))),
        "pair_C0_neg_frac": float(np.mean(p0 < 0)),
        "pair_C1_neg_frac": float(np.mean(p1 < 0)),
        "loco": {k: float(np.mean(v)) for k, v in loco.items()},
    }, cons


def main():
    part4_only = ("--part4-only" in sys.argv)
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud12 = V.load_v12()
    sym2, z_axis = V.C.load_axis()
    ens2 = [str(x).split(".")[0] for x in z_axis["ens2"]]
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G = len(sym2)

    # Full genome-wide ENSG -> geneSymbol map for by_donors_cache target_contrast
    g609 = pd.read_csv(ROOT / "01_data/raw_ext/gse179609/GSE179609_CD4bulk_log2bc.csv.gz", usecols=["id", "geneSymbol"])
    ens2sym = dict(zip(g609["id"].astype(str).str.split(".").str[0], g609["geneSymbol"].astype(str)))
    for e, s in zip(ens2, sym2):
        ens2sym[e] = s

    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    W0_8, W1_8, _, _ = V.get_weights(z12, "unif")
    X, M = V.C.load_screen()

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    zhu = {}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        At = PG.row_center_matrix(A)
        _, C_reg = PG.compute_response_cov(A, eps=1e-4)
        zhu[cn] = {
            "A": A, "At": At, "C_reg": C_reg, "tn": tn,
            "y_drv": np.array([1 if t in drv_genes else 0 for t in tn], dtype=int),
            "y_arce": np.array([1 if t in arce_genes else 0 for t in tn], dtype=int),
        }

    if part4_only and OUT.exists():
        out = json.loads(OUT.read_text())
        run_part4(out, ens2, ens2sym, G, W0_11, W1_11, drv_genes, arce_genes)
        out["meta"]["elapsed_sec_part4_patch"] = round(time.time() - t0, 1)
        V.save_json(OUT, out)
        print("V14-3 PART4 PATCH DONE", out["meta"]["elapsed_sec_part4_patch"], "s ->", OUT, flush=True)
        return

    out = {
        "meta": {"seed": SEED, "n_age_perm": N_AGE_PERM, "n_matched_sets": N_MATCHED_SETS},
        "part1_age_label_permutation_null": {},
        "part2_non_aging_and_matched_controls": {},
        "part3_high_effect_target_subsets": {},
        "part4_zhu_donor_level_stability": {},
    }
    print("=== Part 1: 50-round end-to-end age-label permutation across 8 W_unif cohorts ===", flush=True)
    # Preload normalized Y and base design X for all 8 W_unif cohorts
    unif_cache = []
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, xnames, age, _, _, _ = P2.build_design(meta)
        unif_cache.append((cid, Y, X_des, age))

    # Observed 8-cohort W_unif benchmark for direct comparison
    obs_p1 = {}
    for cn in V.C.CONDS:
        m_obs, c_obs = eval_panel_metrics(zhu[cn]["A"], zhu[cn]["At"], zhu[cn]["C_reg"], W0_8, W1_8)
        obs_p1[cn] = {
            **{k: round(v, 4) if isinstance(v, float) else {kk: round(vv, 4) for kk, vv in v.items()} for k, v in m_obs.items()},
            "suite4_auroc": {k: round(auc_vec(c_obs[k], zhu[cn]["y_drv"], "neg"), 4) for k in c_obs},
            "arce_auroc": {k: round(auc_vec(c_obs[k], zhu[cn]["y_arce"], "abs"), 4) for k in c_obs},
        }

    perm_sumw_sd = []
    perm_sumw_maxabs = []
    perm_recs = {cn: {
        "pair_C0_mean": [], "pair_C1_mean": [], "pair_C0_abs_mean": [], "pair_C1_abs_mean": [],
        "pair_C0_max_abs": [], "pair_C1_max_abs": [], "pair_C0_neg_frac": [], "pair_C1_neg_frac": [],
        "loco_C0": [], "loco_C1": [], "loco_PG_Cl": [], "loco_PG_FA": [],
        "s4_C0": [], "s4_C1": [], "s4_PG_Cl": [], "s4_PG_FA": [],
        "arce_C0": [], "arce_C1": [], "arce_PG_Cl": [], "arce_PG_FA": [],
    } for cn in V.C.CONDS}

    for r in range(N_AGE_PERM):
        W0_p = np.zeros((len(unif_cache), G), dtype=np.float64)
        W1_p = np.zeros((len(unif_cache), G), dtype=np.float64)
        sws = []
        for idx_c, (cid, Y, X_des, age) in enumerate(unif_cache):
            Xp = X_des.copy()
            Xp[:, 1] = rng.permutation(age)
            tmat, _ = P2.fit_t(Y, Xp)
            t_age = tmat[:, 1]
            c0, c1 = P2.c0_c1(t_age)
            W0_p[idx_c] = c0; W1_p[idx_c] = c1
            sws.append(float(c0.sum()))
        perm_sumw_sd.append(float(np.std(sws)))
        perm_sumw_maxabs.append(float(np.max(np.abs(sws))))

        for cn in V.C.CONDS:
            mp, cp = eval_panel_metrics(zhu[cn]["A"], zhu[cn]["At"], zhu[cn]["C_reg"], W0_p, W1_p)
            rc = perm_recs[cn]
            for k in ["pair_C0_mean", "pair_C1_mean", "pair_C0_abs_mean", "pair_C1_abs_mean",
                      "pair_C0_max_abs", "pair_C1_max_abs", "pair_C0_neg_frac", "pair_C1_neg_frac"]:
                rc[k].append(mp[k])
            rc["loco_C0"].append(mp["loco"]["C0"])
            rc["loco_C1"].append(mp["loco"]["C1"])
            rc["loco_PG_Cl"].append(mp["loco"]["PerturbGLS_Closed"])
            rc["loco_PG_FA"].append(mp["loco"]["PerturbGLS_FA"])
            rc["s4_C0"].append(auc_vec(cp["C0"], zhu[cn]["y_drv"], "neg"))
            rc["s4_C1"].append(auc_vec(cp["C1"], zhu[cn]["y_drv"], "neg"))
            rc["s4_PG_Cl"].append(auc_vec(cp["PerturbGLS_Closed"], zhu[cn]["y_drv"], "neg"))
            rc["s4_PG_FA"].append(auc_vec(cp["PerturbGLS_FA"], zhu[cn]["y_drv"], "neg"))
            rc["arce_C0"].append(auc_vec(cp["C0"], zhu[cn]["y_arce"], "abs"))
            rc["arce_C1"].append(auc_vec(cp["C1"], zhu[cn]["y_arce"], "abs"))
            rc["arce_PG_Cl"].append(auc_vec(cp["PerturbGLS_Closed"], zhu[cn]["y_arce"], "abs"))
            rc["arce_PG_FA"].append(auc_vec(cp["PerturbGLS_FA"], zhu[cn]["y_arce"], "abs"))

    def summ(arr):
        a = np.asarray(arr, dtype=float)
        return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4),
                "q05": round(float(np.quantile(a, 0.05)), 4), "q95": round(float(np.quantile(a, 0.95)), 4)}

    out["part1_age_label_permutation_null"] = {
        "perm_sumw_sd_across_cohorts": summ(perm_sumw_sd),
        "perm_sumw_max_abs": summ(perm_sumw_maxabs),
        "observed_W_unif": obs_p1,
        "permuted_null_summary": {cn: {k: summ(v) for k, v in perm_recs[cn].items()} for cn in V.C.CONDS},
    }
    print(f"  Age-perm null (50 rounds) | sum_w max|sum|={np.mean(perm_sumw_maxabs):.2f} | "
          f"Stim8hr pair |rho|: C0={np.mean(perm_recs['Stim8hr']['pair_C0_abs_mean']):.4f} (max={np.mean(perm_recs['Stim8hr']['pair_C0_max_abs']):.4f}) "
          f"vs C1={np.mean(perm_recs['Stim8hr']['pair_C1_abs_mean']):.4f} (max={np.mean(perm_recs['Stim8hr']['pair_C1_max_abs']):.4f}) | "
          f"Stim8hr S4 null PG_FA={np.mean(perm_recs['Stim8hr']['s4_PG_FA']):.4f} vs obs={obs_p1['Stim8hr']['suite4_auroc']['PerturbGLS_FA']:.4f}", flush=True)

    # ========================================================== PART 2: Non-aging CD4-vs-CD8 & matched random gene-set controls
    print("=== Part 2: CD4-vs-CD8 lineage contrast & 200 matched-bin random gene-set controls ===", flush=True)
    # Build CD4 vs CD8 lineage contrast from AIDA pseudobulk (CD4 in v12_cohorts/census/AIDA vs CD8 in v13/cd8_subsets)
    cd4_cd8_info = {}
    aida_cd4_p = ROOT / "01_data/raw_ext/v12_cohorts/census/AIDA/pseudobulk_counts.npz"
    cd8_cand = list((ROOT / "04_results/tables/v13").rglob("*AIDA*CD8*.npz")) + \
               list((ROOT / "04_results/tables/v13").rglob("*aida*cd8*.npz"))
    w_lineage = None
    if aida_cd4_p.exists() and cd8_cand:
        z4 = np.load(aida_cd4_p, allow_pickle=True)
        z8 = np.load(cd8_cand[0], allow_pickle=True)
        Y4 = P2.normalize(z4["counts"].astype(np.float64), True)
        Y8 = P2.normalize(z8["counts"].astype(np.float64), True)
        se = np.sqrt(np.maximum(Y4.var(0, ddof=1) / Y4.shape[0] + Y8.var(0, ddof=1) / Y8.shape[0], 1e-12))
        t_lin = (Y4.mean(0) - Y8.mean(0)) / se
        t_lin = np.where(np.isfinite(t_lin), t_lin, 0.0)
        w_lineage = t_lin - t_lin.mean()
        w_lineage /= max(np.linalg.norm(w_lineage), 1e-12)
        cd4_cd8_info = {"source": f"AIDA CD4 (n={Y4.shape[0]}) vs {cd8_cand[0].name} (n={Y8.shape[0]})"}

    part2 = {"cd4_vs_cd8_lineage_contrast": cd4_cd8_info, "matched_random_30gene_null": {}}
    for cn in V.C.CONDS:
        At = zhu[cn]["At"]; C_reg = zhu[cn]["C_reg"]; tn = zhu[cn]["tn"]
        _, cons11 = eval_panel_metrics(zhu[cn]["A"], At, C_reg, W0_11, W1_11)
        if w_lineage is not None:
            s_lin = At @ w_lineage
            part2["cd4_vs_cd8_lineage_contrast"][cn] = {
                "Suite4_Driver_30g_neg": round(auc_vec(s_lin, zhu[cn]["y_drv"], "neg"), 4),
                "Suite4_Driver_30g_abs": round(auc_vec(s_lin, zhu[cn]["y_drv"], "abs"), 4),
                "Arce2025_108g_abs": round(auc_vec(s_lin, zhu[cn]["y_arce"], "abs"), 4),
            }
        # 200 expression- & L2-matched random 30-gene sets (exact same 25-bin strata as Suite 4)
        l2 = np.linalg.norm(zhu[cn]["A"], axis=1)
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        st_dual = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy() * 5 + \
                  pd.qcut(pd.Series(l2).rank(method="first"), 5, labels=False).to_numpy()
        y_drv = zhu[cn]["y_drv"]
        uniq = np.unique(st_dual)
        bins = {u: np.flatnonzero(st_dual == u) for u in uniq}
        k_bin = {u: int(np.sum((st_dual == u) & (y_drv == 1))) for u in uniq}
        null_c1, null_pg = [], []
        for _ in range(N_MATCHED_SETS):
            samp = np.concatenate([rng.choice(bins[u], size=k_bin[u], replace=False) for u in uniq if k_bin[u] > 0])
            yb = np.zeros(len(tn), dtype=int); yb[samp] = 1
            null_c1.append(auc_vec(cons11["C1"], yb, "neg"))
            null_pg.append(auc_vec(cons11["PerturbGLS_FA"], yb, "neg"))
        part2["matched_random_30gene_null"][cn] = {
            "C1_obs": round(auc_vec(cons11["C1"], y_drv, "neg"), 4),
            "C1_matched_null": summ(null_c1),
            "PerturbGLS_FA_obs": round(auc_vec(cons11["PerturbGLS_FA"], y_drv, "neg"), 4),
            "PerturbGLS_FA_matched_null": summ(null_pg),
        }
    out["part2_non_aging_and_matched_controls"] = part2

    # ========================================================== PART 3: High-Effect Target Subsets (100% -> Top 5%)
    print("=== Part 3: High-effect target subsets (100%, Top 50%, 20%, 10%, 5%) ===", flush=True)
    for cn in V.C.CONDS:
        A = zhu[cn]["A"]; At = zhu[cn]["At"]; n = A.shape[0]
        l2 = np.linalg.norm(A, axis=1)
        nde = np.sum(np.abs(A) > 0.10, axis=1)
        A_rowz = At / np.maximum(At.std(axis=1, keepdims=True), 1e-12)
        A_rk = np.apply_along_axis(rankdata, 1, A)
        K = W0_11.shape[0]
        # Precompute full score matrices for C0, C1, RowZ, CMap, then slice to subset!
        S0_all = A @ W0_11.T
        S1_all = At @ W1_11.T
        Srz_all = A_rowz @ W1_11.T
        rk_w = np.column_stack([rankdata(W1_11[k]) - (G + 1) / 2.0 for k in range(K)])
        Srk_all = A_rk @ rk_w

        out["part3_high_effect_target_subsets"][cn] = {"by_L2_norm": {}, "by_nDE_gt01": {}}
        for crit_name, crit_vec in [("by_L2_norm", l2), ("by_nDE_gt01", nde)]:
            for pct in [100, 50, 20, 10, 5]:
                if pct == 100:
                    idx = np.arange(n)
                else:
                    k_top = max(50, int(round(n * pct / 100.0)))
                    idx = np.argsort(crit_vec)[-k_top:]
                A_sub = A[idx]; At_sub = At[idx]
                _, C_sub = PG.compute_response_cov(A_sub, eps=1e-4)
                mp_sub, _ = eval_panel_metrics(A_sub, At_sub, C_sub, W0_11, W1_11)
                # Also RowZ & CMap mean55 & LOCO on subset
                Srz_s = np.column_stack([zscore(Srz_all[idx, k]) for k in range(K)])
                Srk_s = np.column_stack([zscore(Srk_all[idx, k]) for k in range(K)])
                S1_s = np.column_stack([zscore(S1_all[idx, k]) for k in range(K)])
                iu = np.triu_indices(K, 1)
                r_rz = float(V.rho_mat(Srz_s)[iu].mean())
                r_rk = float(V.rho_mat(Srk_s)[iu].mean())
                loco_rz = float(np.mean([spearmanr(Srz_s[:, [i for i in range(K) if i != h]].mean(1), S1_s[:, h]).statistic for h in range(K)]))
                loco_rk = float(np.mean([spearmanr(Srk_s[:, [i for i in range(K) if i != h]].mean(1), S1_s[:, h]).statistic for h in range(K)]))
                out["part3_high_effect_target_subsets"][cn][crit_name][f"top_{pct}pct"] = {
                    "n_targets": int(len(idx)),
                    "pair_mean55": {
                        "C0": round(mp_sub["pair_C0_mean"], 4),
                        "C1": round(mp_sub["pair_C1_mean"], 4),
                        "RowZ": round(r_rz, 4),
                        "CMap": round(r_rk, 4),
                    },
                    "loco_11fold": {
                        "C0": round(mp_sub["loco"]["C0"], 4),
                        "C1": round(mp_sub["loco"]["C1"], 4),
                        "RowZ": round(loco_rz, 4),
                        "CMap": round(loco_rk, 4),
                        "PerturbGLS_Closed": round(mp_sub["loco"]["PerturbGLS_Closed"], 4),
                        "PerturbGLS_FA": round(mp_sub["loco"]["PerturbGLS_FA"], 4),
                    },
                }
        p5 = out["part3_high_effect_target_subsets"][cn]["by_L2_norm"]["top_5pct"]
        p100 = out["part3_high_effect_target_subsets"][cn]["by_L2_norm"]["top_100pct"]
        print(f"  Active-target {cn:8s}: pair C1 {p100['pair_mean55']['C1']:.4f} -> top5% {p5['pair_mean55']['C1']:.4f} | "
              f"LOCO C1 {p100['loco_11fold']['C1']:.4f}->{p5['loco_11fold']['C1']:.4f} | "
              f"PG_FA {p100['loco_11fold']['PerturbGLS_FA']:.4f}->{p5['loco_11fold']['PerturbGLS_FA']:.4f}", flush=True)

    run_part4(out, ens2, ens2sym, G, W0_11, W1_11, drv_genes, arce_genes)
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V14-3 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


def run_part4(out, ens2, ens2sym, G, W0_11, W1_11, drv_genes, arce_genes):
    # ========================================================== PART 4: Zhu 2026 Donor-Level Stability (6 donor-pair subsets)
    print("=== Part 4: Zhu 2026 donor-level stability across all 6 two-donor subsets ===", flush=True)
    zb = np.load(BYD, allow_pickle=True)
    PAIRS = ["CE0006864_CE0008162", "CE0006864_CE0008678", "CE0006864_CE0010866",
             "CE0008162_CE0008678", "CE0008162_CE0010866", "CE0008678_CE0010866"]
    SPLITS = [("CE0006864_CE0008162", "CE0008678_CE0010866"),
              ("CE0006864_CE0008678", "CE0008162_CE0010866"),
              ("CE0006864_CE0010866", "CE0008162_CE0008678")]
    DONORS = ["CE0006864", "CE0008162", "CE0008678", "CE0010866"]

    pair_cons = {cn: {} for cn in V.C.CONDS}
    pair_res = {cn: {} for cn in V.C.CONDS}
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
            E = np.zeros((len(tg), G), dtype=np.float64)
            E[:, okg] = lf[m][:, gcol[okg]].astype(np.float64)
            Et = PG.row_center_matrix(E)
            _, Cp = PG.compute_response_cov(E, eps=1e-4)
            mp, cp = eval_panel_metrics(E, Et, Cp, W0_11, W1_11)
            tg_sym = np.array([ens2sym.get(str(t).split(".")[0], str(t)) for t in tg])
            y_d = np.array([1 if t in drv_genes else 0 for t in tg_sym], dtype=int)
            y_a = np.array([1 if t in arce_genes else 0 for t in tg_sym], dtype=int)
            assert int(y_d.sum()) >= 5 and int(y_a.sum()) >= 30, \
                f"Donor-pair symbol mapping failed on {p}/{cn}: n_drv={y_d.sum()}, n_arce={y_a.sum()}"
            pair_cons[cn][p] = (tg, cp)
            pair_res[cn][p] = {
                "n_targets": int(len(tg)),
                "n_drv_present": int(y_d.sum()),
                "n_arce_present": int(y_a.sum()),
                "pair_C0": round(mp["pair_C0_mean"], 4),
                "pair_C1": round(mp["pair_C1_mean"], 4),
                "delta_C1_C0": round(mp["pair_C1_mean"] - mp["pair_C0_mean"], 4),
                "loco": {k: round(v, 4) for k, v in mp["loco"].items()},
                "Suite4_Driver_auroc": {k: round(auc_vec(cp[k], y_d, "neg"), 4) for k in cp},
                "Arce2025_auroc": {k: round(auc_vec(cp[k], y_a, "abs"), 4) for k in cp},
            }
        del lf

    # Disjoint 2-donor vs 2-donor split-half agreement of 11-cohort consensus scores & per-donor exclusion summary
    disjoint_rel = {}
    donor_excl_summ = {}
    for cn in V.C.CONDS:
        disjoint_rel[cn] = {}
        for m in ["C0", "C1", "PerturbGLS_Closed", "PerturbGLS_FA"]:
            rhos = []
            for pA, pB in SPLITS:
                tA, cA = pair_cons[cn][pA]; tB, cB = pair_cons[cn][pB]
                common = np.intersect1d(tA, tB)
                da = {t: i for i, t in enumerate(tA)}; db = {t: i for i, t in enumerate(tB)}
                ia = np.array([da[t] for t in common]); ib = np.array([db[t] for t in common])
                rhos.append(float(spearmanr(cA[m][ia], cB[m][ib]).statistic))
            r_m = float(np.mean(rhos))
            disjoint_rel[cn][m] = {
                "split_half_spearman_mean": round(r_m, 4),
                "spearman_brown_4donor": round(float(2 * r_m / (1 + r_m)), 4),
                "splits": [round(x, 4) for x in rhos],
            }
        donor_excl_summ[cn] = {}
        for d in DONORS:
            excl_pairs = [p for p in PAIRS if d not in p]  # 3 subsets that completely exclude donor d!
            donor_excl_summ[cn][f"excluding_{d}"] = {
                "pair_C0_mean": round(float(np.mean([pair_res[cn][p]["pair_C0"] for p in excl_pairs])), 4),
                "pair_C1_mean": round(float(np.mean([pair_res[cn][p]["pair_C1"] for p in excl_pairs])), 4),
                "loco_C1_mean": round(float(np.mean([pair_res[cn][p]["loco"]["C1"] for p in excl_pairs])), 4),
                "loco_PG_FA_mean": round(float(np.mean([pair_res[cn][p]["loco"]["PerturbGLS_FA"] for p in excl_pairs])), 4),
                "Suite4_C1_mean": round(float(np.mean([pair_res[cn][p]["Suite4_Driver_auroc"]["C1"] for p in excl_pairs])), 4),
                "Suite4_PG_FA_mean": round(float(np.mean([pair_res[cn][p]["Suite4_Driver_auroc"]["PerturbGLS_FA"] for p in excl_pairs])), 4),
            }
        print(f"  Zhu donor-splits {cn:8s}: disjoint 2v2 consensus r: C0={disjoint_rel[cn]['C0']['split_half_spearman_mean']:.4f} "
              f"C1={disjoint_rel[cn]['C1']['split_half_spearman_mean']:.4f} "
              f"PG_FA={disjoint_rel[cn]['PerturbGLS_FA']['split_half_spearman_mean']:.4f} "
              f"(SB4={disjoint_rel[cn]['PerturbGLS_FA']['spearman_brown_4donor']:.4f})", flush=True)

    out["part4_zhu_donor_level_stability"] = {
        "note": "Exact evaluation across all 6 two-donor subsets (C(4,2)=6) of Zhu 2026 (CE0006864, CE0008162, CE0008678, CE0010866); excluding any donor d averages the 3 subsets containing zero cells from donor d.",
        "per_donor_pair_subset": pair_res,
        "disjoint_2v2_consensus_reliability": disjoint_rel,
        "leave_one_donor_out_3subset_mean": donor_excl_summ,
    }


if __name__ == "__main__":
    main()
