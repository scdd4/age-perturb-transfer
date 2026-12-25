#!/usr/bin/env python3
"""V13-2: Cell-state composition confounding (Naive vs Memory CD4+) dissection & Suite 4 specificity.

Three complementary tests:
  1) Pure subpopulation aging signatures:
     - Within-Naive CD4+ (up to 6 independent cohorts: ImmVar/GSE56033, SoundLife, ImmuNexUT,
       Wells/GSE214546, AIDA, OneK1K)
     - Within-Memory CD4+ (up to 5 independent cohorts: SoundLife, ImmuNexUT, Wells/GSE214546,
       AIDA, OneK1K)
     Evaluates DC-offset sum_w, C0 vs C1 (and B1_Systema, B5_RowZ), Suite 4 driver AUROC & p,
     and correlation with total 11-cohort CD4 aging consensus.
  2) Orthogonal residualization of the 11-cohort W_mix C1 signatures removing independent
     Naive/Memory (dense GSE179609 transcriptome-wide & marker-combined) and Activation
     (MSigDB Hallmark IL2-STAT5 + TNFA-NFKB) vectors.
  3) Positive-control specificity benchmark in Suite 4 (tcell|driver_vs_bg & tcell|stem_vs_bg)
     comparing IFN, Th2/Th1, Naive/Memory, Activation side-by-side with CD4 aging C1,
     Within-Naive C1, Within-Memory C1, and Residualized C1.

Output: 04_results/tables/v13/v13_2_cellstate_confounding.json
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
import v12_common as V

OUT_DIR = ROOT / "04_results/tables/v13"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v13_2_cellstate_confounding.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
CENSUS_SUB = OUT_DIR / "census_subsets"
G214_SUB = OUT_DIR / "gse214546_subsets"
SEED = 20261225
NBOOT = 5000
NPERM = 1000


def draw_boot_idxs(K, rng, nboot=NBOOT):
    idxs = np.empty((nboot, K), dtype=np.int64)
    for b in range(nboot):
        while True:
            idx = rng.integers(0, K, K)
            if np.any(idx != idx[0]):
                idxs[b] = idx
                break
    return idxs


def boot_distinct_vals(R, boot_idxs):
    vals = np.empty(boot_idxs.shape[0], dtype=np.float64)
    for b in range(boot_idxs.shape[0]):
        idx = boot_idxs[b]
        mask = idx[:, None] != idx[None, :]
        vals[b] = R[np.ix_(idx, idx)][mask].mean()
    return vals


def ols_age_tstat(mat, ages, sex=None, is_counts=True):
    mat = np.asarray(mat, dtype=np.float64)
    if is_counts:
        lib = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        Y = np.log2(mat / lib * 1e6 + 1.0)
    else:
        Y = mat.copy()
    ages = np.asarray(ages, dtype=np.float64)
    keep_d = np.isfinite(ages)
    Y = Y[keep_d]; ages = ages[keep_d]
    if sex is not None:
        sex = np.asarray(sex)[keep_d]
    n, G = Y.shape
    fin = np.isfinite(Y)
    good_g = (fin.mean(axis=0) >= 0.80) & (np.nanstd(Y, axis=0) > 1e-8)
    col_med = np.nanmedian(Y, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    inds = np.where(~fin)
    Y[inds] = np.take(col_med, inds[1])
    age10 = (ages - ages.mean()) / 10.0
    cols = [np.ones(n), age10]
    if sex is not None:
        sx = pd.Categorical(pd.Series(sex).astype(str)).codes.astype(float)
        if np.std(sx) > 1e-6:
            cols.append((sx - sx.mean()) / sx.std())
    X = np.column_stack(cols)
    df = n - X.shape[1]
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ (X.T @ Y)
    res = Y - X @ B
    s2 = np.sum(res ** 2, axis=0) / max(df, 1)
    se = np.sqrt(np.maximum(s2 * XtX_inv[1, 1], 1e-18))
    t = np.where(good_g, B[1] / se, 0.0)
    t = np.where(np.isfinite(t), t, 0.0)
    return t, int(n), int(good_g.sum())


def load_immunexut_single_subset(fn, ens2):
    RAW = ROOT / "01_data/raw_ext/v12_cohorts/immunexut"
    clin = pd.read_csv(RAW / "clinical_diagnosis_age_sex_v2.txt", sep="\t")
    hc = clin[clin.disease.astype(str).str.upper() == "HC"].copy()
    hc["age"] = pd.to_numeric(hc["age"], errors="coerce")
    hc = hc.dropna(subset=["age"])
    hc_ids = hc["id"].astype(str).tolist()
    ens_to_axis = {e: i for i, e in enumerate(ens2)}
    df = pd.read_csv(RAW / "counts" / fn, sep="\t")
    present = [d for d in hc_ids if d in df.columns]
    gid = df["Gene_id"].astype(str).str.split(".").str[0].to_numpy()
    ax = np.array([ens_to_axis.get(g, -1) for g in gid], dtype=np.int32)
    keep = ax >= 0
    pb = np.zeros((len(present), len(ens2)), dtype=np.float64)
    vals = df.loc[keep, present].to_numpy(dtype=np.float64)
    for j in range(len(present)):
        np.add.at(pb[j], ax[keep], vals[:, j])
    sub_hc = hc.set_index("id").loc[present].reset_index()
    t, n, n_good = ols_age_tstat(pb, sub_hc["age"].to_numpy(float), sub_hc["sex"].to_numpy(), is_counts=True)
    return t, {"n_donors": n, "age_min": float(sub_hc["age"].min()), "age_max": float(sub_hc["age"].max()),
               "platform": "bulk RNA-seq", "ancestry": "Asian", "n_good_genes": n_good}


def load_npz_subset(npz_path, platform, ancestry):
    z = np.load(npz_path, allow_pickle=True)
    t, n, n_good = ols_age_tstat(z["counts"], z["ages"], z["sex"] if "sex" in z else None, is_counts=True)
    ages = z["ages"].astype(float)
    nc = int(z["n_cells"].sum()) if "n_cells" in z else None
    return t, {"n_donors": n, "age_min": float(np.nanmin(ages)), "age_max": float(np.nanmax(ages)),
               "total_cells": nc, "platform": platform, "ancestry": ancestry, "n_good_genes": n_good}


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


def eval_suite4_vec(vec, y, sign, draws_expr, draws_dual, Xd_l2):
    stat = sign * vec
    r = rankdata(stat)
    auc = auc_rank(r, y)
    p_ex = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws_expr])) / (1 + len(draws_expr)))
    p_du = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws_dual])) / (1 + len(draws_dual)))
    resid_l2 = r - Xd_l2 @ np.linalg.lstsq(Xd_l2, r, rcond=None)[0]
    auc_l2 = float(roc_auc_score(y, resid_l2))
    return {
        "auroc": round(auc, 4),
        "perm_p_expr": round(p_ex, 5),
        "perm_p_dual_expr_l2": round(p_du, 5),
        "auroc_partial_l2": round(auc_l2, 4),
    }


def residualize_weights(W1, V_basis):
    """Orthonormalize V_basis (rows, already gene-centered) and project out of W1, then re-center & unit-norm."""
    B = np.atleast_2d(np.asarray(V_basis, dtype=np.float64))
    Bc = B - B.mean(axis=1, keepdims=True)
    Q, _ = np.linalg.qr(Bc.T)  # p x r
    # Keep non-degenerate columns
    W_out = np.empty_like(W1)
    var_removed = []
    for j in range(W1.shape[0]):
        w = W1[j]
        proj = Q @ (Q.T @ w)
        var_removed.append(float(np.dot(proj, proj) / max(np.dot(w, w), 1e-12)))
        wr = w - proj
        wr = wr - wr.mean()
        W_out[j] = wr / max(np.linalg.norm(wr), 1e-12)
    return W_out, var_removed


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, audit12 = V.load_v12()
    order11 = audit12["mix_order"]; K11 = len(order11)
    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    sym2, z_arr = V.C.load_axis()
    ens2 = [str(x) for x in z_arr["ens2"]]
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G = len(sym2)

    # ---- 1) Build Within-Naive CD4+ and Within-Memory CD4+ cohort panels
    print("=== 1) Building pure Within-Naive CD4+ and Within-Memory CD4+ panels ===", flush=True)
    naive_raw, naive_info = {}, {}
    mem_raw, mem_info = {}, {}

    # 1a) GSE56033 (ImmVar, pure FACS Naive CD4+, n=487)
    ix_56 = order11.index("GSE56033")
    naive_raw["ImmVar_GSE56033_Naive"] = W0_11[ix_56]
    naive_info["ImmVar_GSE56033_Naive"] = {"n_donors": 487, "platform": "microarray", "ancestry": "Mixed", "source": "v12 GSE56033 pure FACS Naive CD4+"}

    # 1b) SoundLife Discovery (CD4_Naive & CD4_Memory, n=211)
    df_sl = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    for grp, target_raw, target_info, label in [
        ("CD4_Naive", naive_raw, naive_info, "SoundLife_Naive"),
        ("CD4_Memory", mem_raw, mem_info, "SoundLife_Memory"),
    ]:
        sub = df_sl[(df_sl.group == grp) & (df_sl.model == "age10+sex+cmv+batch")].drop_duplicates("gene").set_index("gene")
        target_raw[label] = sub["t"].reindex(sym2).fillna(0.0).to_numpy(float)
        target_info[label] = {"n_donors": int(sub["n_donors"].median()), "platform": "scRNA-seq", "ancestry": "Mixed",
                              "source": f"CD4_AGE_EFFECTS.parquet ({grp})"}

    # 1c) ImmuNexUT (pure FACS Naive_CD4 & Mem_CD4, n=79)
    t_in, i_in = load_immunexut_single_subset("Naive_CD4_count.txt", ens2)
    naive_raw["ImmuNexUT_Naive"] = t_in; naive_info["ImmuNexUT_Naive"] = i_in
    t_im, i_im = load_immunexut_single_subset("Mem_CD4_count.txt", ens2)
    mem_raw["ImmuNexUT_Memory"] = t_im; mem_info["ImmuNexUT_Memory"] = i_im

    # 1d) Wells / GSE214546 (from cached h5 subset pseudobulks, n=48)
    t_wn, i_wn = load_npz_subset(G214_SUB / "Naive_CD4_pb.npz", "scRNA-seq", "Mixed")
    naive_raw["Wells_GSE214546_Naive"] = t_wn; naive_info["Wells_GSE214546_Naive"] = i_wn
    t_wm, i_wm = load_npz_subset(G214_SUB / "Memory_CD4_pb.npz", "scRNA-seq", "Mixed")
    mem_raw["Wells_GSE214546_Memory"] = t_wm; mem_info["Wells_GSE214546_Memory"] = i_wm

    # 1e) AIDA & OneK1K from Census subset extraction (if ready!)
    for cname, anc in [("AIDA", "Asian"), ("OneK1K", "European")]:
        pn = CENSUS_SUB / cname / "Naive_CD4_pb.npz"
        pm = CENSUS_SUB / cname / "Memory_CD4_pb.npz"
        if pn.exists():
            tn_, in_ = load_npz_subset(pn, "scRNA-seq", anc)
            naive_raw[f"{cname}_Naive"] = tn_; naive_info[f"{cname}_Naive"] = in_
        if pm.exists():
            tm_, im_ = load_npz_subset(pm, "scRNA-seq", anc)
            mem_raw[f"{cname}_Memory"] = tm_; mem_info[f"{cname}_Memory"] = im_

    print(f"Loaded Within-Naive K={len(naive_raw)}: {list(naive_raw.keys())}", flush=True)
    print(f"Loaded Within-Memory K={len(mem_raw)}: {list(mem_raw.keys())}", flush=True)

    # Normalize & compute sum_w for both panels
    def pack_panel(raw_dict, info_dict):
        ord_k = list(raw_dict.keys())
        W0 = V.unit_rows(np.stack([raw_dict[k] for k in ord_k], axis=0))
        W1 = V.unit_rows(W0 - W0.mean(axis=1, keepdims=True))
        sw = W0.sum(axis=1)
        for i, k in enumerate(ord_k):
            info_dict[k]["sum_w_C0"] = round(float(sw[i]), 3)
            info_dict[k]["pos_share_C0"] = round(float((W0[i] > 0).mean()), 4)
        return ord_k, W0, W1

    naive_ord, W0_naive, W1_naive = pack_panel(naive_raw, naive_info)
    mem_ord, W0_mem, W1_mem = pack_panel(mem_raw, mem_info)

    # Save subpopulation signatures
    np.savez_compressed(OUT_DIR / "v13_2_subpop_signatures.npz",
                        naive_order=np.array(naive_ord), W0_naive=W0_naive, W1_naive=W1_naive,
                        mem_order=np.array(mem_ord), W0_mem=W0_mem, W1_mem=W1_mem)

    # ---- 2) Load independent frozen positive-control program weights for residualization & Suite 4 specificity
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w

    def c1_u(w):
        wc = w - w.mean()
        return wc / max(np.linalg.norm(wc), 1e-12)

    v_nm_dense = c1_u(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"])
    v_nm_mark = c1_u(progs["Naive_Memory"]["Markers_NaiveMinusMemory"])
    v_nm_comb = c1_u(v_nm_dense + v_nm_mark)
    v_act_il2 = c1_u(progs["Activation"]["Hallmark_IL2_STAT5"])
    v_act_tnf = c1_u(progs["Activation"]["Hallmark_TNFA_NFKB"])
    v_act_comb = c1_u(v_act_il2 + v_act_tnf)
    v_ifn_comb = c1_u(c1_u(progs["IFN"]["Hallmark_IFN_alpha"]) + c1_u(progs["IFN"]["Hallmark_IFN_gamma"]))
    v_th2_comb = c1_u(c1_u(progs["Th2_Th1"]["Th2Th1_Ota"]) + c1_u(progs["Th2_Th1"]["Th2Th1_Hollbacker"]))

    # Per-cohort alignment of the 11 W_mix C1 signatures with v_NM and v_Act
    align_11 = {}
    for j, cid in enumerate(order11):
        w = W1_11[j]
        align_11[cid] = {
            "cos_vs_NM_dense": round(float(np.dot(w, v_nm_dense)), 4),
            "spearman_vs_NM_dense": round(float(spearmanr(w, v_nm_dense).statistic), 4),
            "cos_vs_NM_markers": round(float(np.dot(w, v_nm_mark)), 4),
            "cos_vs_Act_comb": round(float(np.dot(w, v_act_comb)), 4),
            "spearman_vs_Act_comb": round(float(spearmanr(w, v_act_comb).statistic), 4),
        }

    # Orthogonal residualizations of W1_11
    W1_res_nm_dense, vr_nm_dense = residualize_weights(W1_11, v_nm_dense[None, :])
    W1_res_nm_both, vr_nm_both = residualize_weights(W1_11, np.vstack([v_nm_dense, v_nm_mark]))
    W1_res_act, vr_act = residualize_weights(W1_11, np.vstack([v_act_il2, v_act_tnf]))
    W1_res_all, vr_all = residualize_weights(W1_11, np.vstack([v_nm_dense, v_nm_mark, v_act_il2, v_act_tnf]))

    # Weight-level correlation between consensus of Within-Naive, Within-Memory, and CD4_all
    w_cons_all = c1_u(W1_11.mean(0))
    w_cons_naive = c1_u(W1_naive.mean(0))
    w_cons_mem = c1_u(W1_mem.mean(0))

    # Load Zhu Perturb-seq + Suite 4 targets & expression covariate
    X, M = V.C.load_screen()
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    stem_genes = set(tc[tc.expected_sign == 1].gene.tolist())

    out = {
        "meta": {"seed": SEED, "nboot": NBOOT, "nperm": NPERM},
        "subpop_inventory": {"Within_Naive_CD4": naive_info, "Within_Memory_CD4": mem_info},
        "subpop_weight_correlations": {
            "naive_vs_cd4all_spearman": round(float(spearmanr(w_cons_naive, w_cons_all).statistic), 4),
            "memory_vs_cd4all_spearman": round(float(spearmanr(w_cons_mem, w_cons_all).statistic), 4),
            "naive_vs_memory_spearman": round(float(spearmanr(w_cons_naive, w_cons_mem).statistic), 4),
            "naive_vs_NM_dense_cos": round(float(np.dot(w_cons_naive, v_nm_dense)), 4),
            "memory_vs_NM_dense_cos": round(float(np.dot(w_cons_mem, v_nm_dense)), 4),
            "cd4all_vs_NM_dense_cos": round(float(np.dot(w_cons_all, v_nm_dense)), 4),
        },
        "subpop_c0_vs_c1": {"Within_Naive_CD4": {}, "Within_Memory_CD4": {}},
        "residualization_alignment_11cohorts": align_11,
        "residualization_variance_removed_mean": {
            "NM_dense": round(float(np.mean(vr_nm_dense)), 4),
            "NM_dense_plus_markers": round(float(np.mean(vr_nm_both)), 4),
            "Activation_2hallmarks": round(float(np.mean(vr_act)), 4),
            "NM_plus_Activation_all4": round(float(np.mean(vr_all)), 4),
        },
        "residualization_results": {},
        "suite4_specificity_benchmark": {},
    }

    bidx_n = draw_boot_idxs(len(naive_ord), rng, NBOOT)
    bidx_m = draw_boot_idxs(len(mem_ord), rng, NBOOT)
    bidx_11 = draw_boot_idxs(K11, rng, NBOOT)

    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        n = A.shape[0]
        A_col = A - A.mean(0, keepdims=True)
        A_row = A - A.mean(1, keepdims=True)
        A_rowz = A_row / np.maximum(A_row.std(1, keepdims=True), 1e-12)
        l2 = np.linalg.norm(A, axis=1)
        rl2 = rankdata(l2).astype(float)
        Xd_l2 = np.column_stack([np.ones(n), rl2])

        y_drv = np.array([1 if g in drv_genes else 0 for g in tn], dtype=int)
        y_stem = np.array([1 if g in stem_genes else 0 for g in tn], dtype=int)
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        st_expr = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy()
        st_l2 = pd.qcut(pd.Series(l2).rank(method="first"), 5, labels=False).to_numpy()
        st_dual = st_expr * 5 + st_l2

        dr_drv_ex = stratified_draws(st_expr, y_drv, rng, NPERM)
        dr_drv_du = stratified_draws(st_dual, y_drv, rng, NPERM)
        dr_stm_ex = stratified_draws(st_expr, y_stem, rng, NPERM)
        dr_stm_du = stratified_draws(st_dual, y_stem, rng, NPERM)

        # ---- 1) Pure Within-Naive & Within-Memory C0 vs C1 (+ B1_Systema, B5_RowZ) & Suite 4
        S1_11 = A @ W1_11.T
        cons_11_c1 = np.stack([V.zscore(S1_11[:, j]) for j in range(K11)], 1).mean(1)

        for pname, W0_p, W1_p, bidx_p in [
            ("Within_Naive_CD4", W0_naive, W1_naive, bidx_n),
            ("Within_Memory_CD4", W0_mem, W1_mem, bidx_m),
        ]:
            Kp = W0_p.shape[0]; iu = np.triu_indices(Kp, 1)
            S0p = A @ W0_p.T
            Ssys = A_col @ W0_p.T
            S1p = A @ W1_p.T
            Srz = A_rowz @ W1_p.T
            R0p, Rsys, R1p, Rrz = V.rho_mat(S0p), V.rho_mat(Ssys), V.rho_mat(S1p), V.rho_mat(Srz)
            assert float(np.max(np.abs(Rsys - R0p))) < 1e-12
            b0 = boot_distinct_vals(R0p, bidx_p); b1 = boot_distinct_vals(R1p, bidx_p); bd = b1 - b0
            cons_p_c1 = np.stack([V.zscore(S1p[:, j]) for j in range(Kp)], 1).mean(1)
            cons_p_c0 = np.stack([V.zscore(S0p[:, j]) for j in range(Kp)], 1).mean(1)
            out["subpop_c0_vs_c1"][pname][cn] = {
                "K": Kp, "n_pairs": int(len(iu[0])),
                "C0_mean": round(float(R0p[iu].mean()), 4),
                "C0_ci95": [round(float(np.quantile(b0, 0.025)), 4), round(float(np.quantile(b0, 0.975)), 4)],
                "C0_neg_frac": round(float((R0p[iu] < 0).mean()), 4),
                "B1_Systema_mean": round(float(Rsys[iu].mean()), 4),
                "C1_mean": round(float(R1p[iu].mean()), 4),
                "C1_ci95": [round(float(np.quantile(b1, 0.025)), 4), round(float(np.quantile(b1, 0.975)), 4)],
                "C1_neg_frac": round(float((R1p[iu] < 0).mean()), 4),
                "B5_RowZ_mean": round(float(Rrz[iu].mean()), 4),
                "C1_minus_C0": {
                    "mean": round(float(R1p[iu].mean() - R0p[iu].mean()), 4),
                    "ci95": [round(float(np.quantile(bd, 0.025)), 4), round(float(np.quantile(bd, 0.975)), 4)],
                    "p_one_sided": round(float(np.mean(bd <= 0.0)), 5),
                },
                "score_spearman_vs_11c_CD4all_C1": round(float(spearmanr(cons_p_c1, cons_11_c1).statistic), 4),
                "suite4_driver_C0": eval_suite4_vec(cons_p_c0, y_drv, -1.0, dr_drv_ex, dr_drv_du, Xd_l2),
                "suite4_driver_C1": eval_suite4_vec(cons_p_c1, y_drv, -1.0, dr_drv_ex, dr_drv_du, Xd_l2),
                "suite4_stem_C1": eval_suite4_vec(cons_p_c1, y_stem, +1.0, dr_stm_ex, dr_stm_du, Xd_l2),
            }

        # ---- 2) Residualization results on 11 cohorts
        iu11 = np.triu_indices(K11, 1)
        R_base = V.rho_mat(S1_11)
        res_cond = {}
        for rname, Wr in [
            ("C1_unresidualized", W1_11),
            ("C1_resid_NM_dense", W1_res_nm_dense),
            ("C1_resid_NM_dense_plus_markers", W1_res_nm_both),
            ("C1_resid_Activation", W1_res_act),
            ("C1_resid_NM_and_Activation", W1_res_all),
        ]:
            Sr = A @ Wr.T
            Rr = V.rho_mat(Sr)
            br = boot_distinct_vals(Rr, bidx_11)
            cons_r = np.stack([V.zscore(Sr[:, j]) for j in range(K11)], 1).mean(1)
            res_cond[rname] = {
                "cross_cohort_mean": round(float(Rr[iu11].mean()), 4),
                "cross_cohort_ci95": [round(float(np.quantile(br, 0.025)), 4), round(float(np.quantile(br, 0.975)), 4)],
                "retention_vs_C1": round(float(Rr[iu11].mean() / max(R_base[iu11].mean(), 1e-12)), 4),
                "score_spearman_vs_C1": round(float(spearmanr(cons_r, cons_11_c1).statistic), 4),
                "suite4_driver": eval_suite4_vec(cons_r, y_drv, -1.0, dr_drv_ex, dr_drv_du, Xd_l2),
                "suite4_stem": eval_suite4_vec(cons_r, y_stem, +1.0, dr_stm_ex, dr_stm_du, Xd_l2),
            }
        out["residualization_results"][cn] = res_cond

        # ---- 3) Suite 4 positive-control specificity benchmark (both directions reported transparently!)
        spec_cond = {}
        cons_naive_c1 = np.stack([V.zscore((A @ W1_naive.T)[:, j]) for j in range(W1_naive.shape[0])], 1).mean(1)
        cons_mem_c1 = np.stack([V.zscore((A @ W1_mem.T)[:, j]) for j in range(W1_mem.shape[0])], 1).mean(1)
        cons_resall = np.stack([V.zscore((A @ W1_res_all.T)[:, j]) for j in range(K11)], 1).mean(1)
        bench_vecs = {
            "CD4_aging_11c_C1": cons_11_c1,
            "CD4_Within_Naive_C1": cons_naive_c1,
            "CD4_Within_Memory_C1": cons_mem_c1,
            "CD4_aging_11c_resid_NM_Act": cons_resall,
            "PosCtrl_IFN": A @ v_ifn_comb,
            "PosCtrl_Th2_Th1": A @ v_th2_comb,
            "PosCtrl_NaiveMinusMemory_comb": A @ v_nm_comb,
            "PosCtrl_MemoryMinusNaive_comb": -(A @ v_nm_comb),
            "PosCtrl_NaiveMinusMemory_GSE179609": A @ v_nm_dense,
            "PosCtrl_Activation_Hallmark": A @ v_act_comb,
        }
        for bname, bvec in bench_vecs.items():
            spec_cond[bname] = {
                "score_spearman_vs_CD4_aging_11c": round(float(spearmanr(bvec, cons_11_c1).statistic), 4),
                "driver_neg_sign": eval_suite4_vec(bvec, y_drv, -1.0, dr_drv_ex, dr_drv_du, Xd_l2),
                "driver_pos_sign": eval_suite4_vec(bvec, y_drv, +1.0, dr_drv_ex, dr_drv_du, Xd_l2),
                "stem_pos_sign": eval_suite4_vec(bvec, y_stem, +1.0, dr_stm_ex, dr_stm_du, Xd_l2),
            }
        out["suite4_specificity_benchmark"][cn] = spec_cond
        print(f"V13-2 {cn}: Naive C0={out['subpop_c0_vs_c1']['Within_Naive_CD4'][cn]['C0_mean']}->C1={out['subpop_c0_vs_c1']['Within_Naive_CD4'][cn]['C1_mean']} "
              f"(drv={out['subpop_c0_vs_c1']['Within_Naive_CD4'][cn]['suite4_driver_C1']['auroc']}), "
              f"Mem C0={out['subpop_c0_vs_c1']['Within_Memory_CD4'][cn]['C0_mean']}->C1={out['subpop_c0_vs_c1']['Within_Memory_CD4'][cn]['C1_mean']} "
              f"(drv={out['subpop_c0_vs_c1']['Within_Memory_CD4'][cn]['suite4_driver_C1']['auroc']}), "
              f"ResidAll rho={res_cond['C1_resid_NM_and_Activation']['cross_cohort_mean']} drv={res_cond['C1_resid_NM_and_Activation']['suite4_driver']['auroc']}", flush=True)

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V13-2 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
