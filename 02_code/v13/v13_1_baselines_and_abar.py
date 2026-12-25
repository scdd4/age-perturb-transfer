#!/usr/bin/env python3
"""V13-1: 9 normalization baselines + Systema orthogonality proof + a-bar physical/biological anatomy.

Evaluates 10 scoring operators (B0..B8 + B6b) across:
  - Zhu 2026 (Rest, Stim8hr, Stim48hr) x 11-cohort W_mix and 8-cohort W_unif
  - Song 2025 (Untreated, Activated, 5,083 targets) x W_mix and W_unif
Reports:
  (i)   Cross-cohort mean Spearman, paired distinct-pair cohort bootstrap 95% CI, negative-pair fraction
  (ii)  11-fold (mix) and 8-fold (unif) LOCO predicting held-out C1 truth (and own-operator truth)
  (iii) Suite 4 tcell|driver_vs_bg AUROC, perm p, BH q, and auroc_partial_l2
  (iv)  Positive-control retention (IFN, Th2/Th1, Naive/Memory, Activation)
  (v)   Physical & biological anatomy of row-mean drift a_bar_t
Output: 04_results/tables/v13/v13_1_baselines_and_abar.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, pearsonr
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT_DIR = ROOT / "04_results/tables/v13"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v13_1_baselines_and_abar.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
SEED = 20261225
NBOOT = 5000
NPERM = 1000

OPERATORS = [
    "B0_Raw_C0",
    "B1_Systema_ColCenter",
    "B2_Cosine_Uncentered",
    "B3_C1_RowCenter",
    "B4_DoubleCenter",
    "B5_RowZ_Pearson",
    "B6_PC1_Removed",
    "B6b_PC1_3_Removed",
    "B7_Rank_Spearman_CMap",
    "B8_Robust_MedianMAD",
]


def draw_boot_indices(K, rng, nboot=NBOOT):
    idxs = np.empty((nboot, K), dtype=np.int64)
    for b in range(nboot):
        while True:
            idx = rng.integers(0, K, K)
            if np.any(idx != idx[0]):
                idxs[b] = idx
                break
    return idxs


def boot_distinct_mean(R, boot_idxs):
    nboot = boot_idxs.shape[0]
    vals = np.empty(nboot, dtype=np.float64)
    for b in range(nboot):
        idx = boot_idxs[b]
        mask = idx[:, None] != idx[None, :]
        vals[b] = R[np.ix_(idx, idx)][mask].mean()
    return vals


def prep_matrix_cache(A):
    """Precompute transforms of perturbation matrix A (n x p) once per condition."""
    A = np.asarray(A, dtype=np.float64)
    n, p = A.shape
    row_mean = A.mean(axis=1, keepdims=True)
    A_col = A - A.mean(axis=0, keepdims=True)
    A_row = A - row_mean
    A_dbl = A_row - A_row.mean(axis=0, keepdims=True)
    row_l2 = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    A_l2 = A / row_l2
    row_sd = np.maximum(A_row.std(axis=1, keepdims=True), 1e-12)
    A_rowz = A_row / row_sd

    # PCA (centered columns) top-3 singular vectors via randomized/exact thin SVD on covariance or direct SVD
    # For n ~ 11,400, p = 5,116, eigendecomposition of A_col.T @ A_col (5116 x 5116) or top-k is super fast!
    # Even faster: power iteration / scipy.sparse.linalg.svds for top 3 components (~0.4s)!
    from scipy.sparse.linalg import svds
    # Centered-column PCA top-3
    u_c, s_c, vt_c = svds(A_col, k=3)
    ord_c = np.argsort(-s_c)
    u_c, s_c, vt_c = u_c[:, ord_c], s_c[ord_c], vt_c[ord_c, :]
    A_pc1 = A_col - (u_c[:, :1] * s_c[:1]) @ vt_c[:1, :]
    A_pc13 = A_col - (u_c[:, :3] * s_c[:3]) @ vt_c[:3, :]

    # Uncentered SVD top-1 for a_bar anatomy comparison
    u_r, s_r, vt_r = svds(A, k=1)

    # Row-rank matrix (n x p), centered & unit-norm per row for exact Spearman dot product
    A_rank = np.empty_like(A)
    for i in range(n):
        r = rankdata(A[i])
        r = r - r.mean()
        A_rank[i] = r / max(np.linalg.norm(r), 1e-12)

    # Robust row median-centered / MAD-scaled
    rmed = np.median(A, axis=1, keepdims=True)
    A_rmed = A - rmed
    rmad = np.median(np.abs(A_rmed), axis=1, keepdims=True)
    rmad = np.where(rmad > 1e-12, rmad, np.maximum(A_row.std(axis=1, keepdims=True), 1e-12))
    A_rob = A_rmed / rmad

    total_var_c = float(np.sum(A_col ** 2))
    pc1_var_frac = float((s_c[0] ** 2) / max(total_var_c, 1e-12))
    pc13_var_frac = float(np.sum(s_c ** 2) / max(total_var_c, 1e-12))
    total_energy_raw = float(np.sum(A ** 2))
    abar_energy_frac = float(p * np.sum(row_mean ** 2) / max(total_energy_raw, 1e-12))

    return {
        "A": A, "A_col": A_col, "A_row": A_row, "A_dbl": A_dbl,
        "A_l2": A_l2, "A_rowz": A_rowz, "A_pc1": A_pc1, "A_pc13": A_pc13,
        "A_rank": A_rank, "A_rob": A_rob,
        "row_mean": row_mean.ravel(), "row_l2": row_l2.ravel(),
        "u1_pca": u_c[:, 0], "u1_raw": u_r[:, 0],
        "s_pca_top3": [round(float(x), 4) for x in s_c],
        "pc1_var_frac": round(pc1_var_frac, 4),
        "pc13_var_frac": round(pc13_var_frac, 4),
        "abar_energy_frac": round(abar_energy_frac, 4),
    }


def score_operator(cache, W0, op):
    """Apply operator `op` to response cache and raw unit-norm weight matrix W0 (K x p)."""
    W0 = V.unit_rows(W0)
    W1 = V.unit_rows(W0 - W0.mean(axis=1, keepdims=True))
    if op == "B0_Raw_C0":
        return cache["A"] @ W0.T
    if op == "B1_Systema_ColCenter":
        return cache["A_col"] @ W0.T
    if op == "B2_Cosine_Uncentered":
        return cache["A_l2"] @ W0.T
    if op == "B3_C1_RowCenter":
        return cache["A"] @ W1.T
    if op == "B4_DoubleCenter":
        return cache["A_dbl"] @ W0.T
    if op == "B5_RowZ_Pearson":
        return cache["A_rowz"] @ W1.T
    if op == "B6_PC1_Removed":
        return cache["A_pc1"] @ W0.T
    if op == "B6b_PC1_3_Removed":
        return cache["A_pc13"] @ W0.T
    if op == "B7_Rank_Spearman_CMap":
        W_rank = np.empty_like(W0)
        for j in range(W0.shape[0]):
            r = rankdata(W0[j])
            r = r - r.mean()
            W_rank[j] = r / max(np.linalg.norm(r), 1e-12)
        return cache["A_rank"] @ W_rank.T
    if op == "B8_Robust_MedianMAD":
        W_rob = np.empty_like(W0)
        for j in range(W0.shape[0]):
            med = np.median(W0[j])
            v = W0[j] - med
            mad = np.median(np.abs(v))
            if mad < 1e-12:
                mad = max(np.std(v), 1e-12)
            v = v / mad
            W_rob[j] = v / max(np.linalg.norm(v), 1e-12)
        return cache["A_rob"] @ W_rob.T
    raise ValueError(op)


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return float((ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k)))


def bh(pvals):
    p = np.asarray(pvals, float); m = len(p)
    order = np.argsort(p); q = np.empty(m); prev = 1.0
    for r in range(m - 1, -1, -1):
        val = min(prev, p[order[r]] * m / (r + 1))
        q[order[r]] = val; prev = val
    return q


def load_posctrl_weights(sym):
    df = pd.read_csv(POSCTRL_CSV)
    sym2ix = {s: i for i, s in enumerate(sym)}
    G = len(sym)
    progs = {}
    for (pname, sname), sub in df.groupby(["program", "source"]):
        w = np.zeros(G, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w
    return progs


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, audit12 = V.load_v12()
    sym, _ = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym)}
    X, M = V.C.load_screen()
    S6 = np.load(V.C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    progs = load_posctrl_weights(sym)

    # Expression covariate for Suite 4 stratified permutation
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    zh = pd.read_csv(FRZ / "FROZEN_genage_human.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    stem_genes = set(tc[tc.expected_sign == 1].gene.tolist())
    ga_genes = set(zh.gene.tolist())

    # Pre-draw cohort bootstrap indices per variant
    boot_idxs = {}
    weights_by_var = {}
    for var in ["mix", "unif"]:
        W0, W1, _, _ = V.get_weights(z12, var)
        order = audit12[f"{var}_order"]
        weights_by_var[var] = (order, W0, W1)
        boot_idxs[var] = draw_boot_indices(len(order), rng, NBOOT)

    # Screen definitions: Zhu (3 conds) + Song 2025 (2 conds)
    screens = []
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        screens.append(("Zhu2026", cn, A, tn, True))
    jt = np.array([str(x) for x in S6["targets"]])
    screens.append(("Song2025", "Untreated", S6["A_scm_untreated"].astype(np.float64), jt, False))
    screens.append(("Song2025", "Activated", S6["A_scm_activated"].astype(np.float64), jt, False))

    out = {
        "meta": {"seed": SEED, "nboot": NBOOT, "nperm": NPERM, "operators": OPERATORS},
        "systema_assertions": {},
        "doublecenter_assertions": {},
        "screens": {},
        "suite4_driver": {},
        "posctrl_retention": {},
        "abar_anatomy": {},
    }

    # Accumulators for Zhu 3-condition mean3 and BH
    zhu_suite4_p = []
    posctrl_acc = {op: {p: [] for p in progs} for op in OPERATORS}

    for scr_name, cn, A, tn, is_zhu in screens:
        ts = time.time()
        print(f"=== Preparing {scr_name} {cn} shape={A.shape} ===", flush=True)
        cache = prep_matrix_cache(A)
        n = A.shape[0]
        scr_key = f"{scr_name}|{cn}"
        out["screens"][scr_key] = {"n_targets": int(n), "variants": {}}

        # 1) Evaluate all 10 operators on mix and unif
        S_cache = {"mix": {}, "unif": {}}
        for var in ["mix", "unif"]:
            order, W0, W1 = weights_by_var[var]
            K = len(order)
            pairs = V.pair_indices(K)
            bidx = boot_idxs[var]
            var_out = {}
            R_by_op = {}
            bvals_by_op = {}
            for op in OPERATORS:
                S = score_operator(cache, W0, op)
                S_cache[var][op] = S
                R = V.rho_mat(S)
                R_by_op[op] = R
                v = np.array([R[i, j] for i, j in pairs], float)
                bv = boot_distinct_mean(R, bidx)
                bvals_by_op[op] = bv
                # Row-mean confounding |rho(S_j, a_bar)|
                rm_abs = [abs(float(spearmanr(S[:, j], cache["row_mean"]).statistic)) for j in range(K)]
                # LOCO: equal-weight z-scored consensus of K-1 cohorts predicting held-out C1 truth (and own-op truth)
                Z_op = np.stack([V.zscore(S[:, j]) for j in range(K)], axis=1)
                S_c1_truth = S_cache[var]["B3_C1_RowCenter"] if "B3_C1_RowCenter" in S_cache[var] else score_operator(cache, W0, "B3_C1_RowCenter")
                loco_vs_c1 = []
                loco_vs_own = []
                for h in range(K):
                    cons_h = np.delete(Z_op, h, axis=1).mean(axis=1)
                    loco_vs_c1.append(float(spearmanr(cons_h, S_c1_truth[:, h]).statistic))
                    loco_vs_own.append(float(spearmanr(cons_h, S[:, h]).statistic))
                var_out[op] = {
                    "mean_spearman": round(float(v.mean()), 4),
                    "median_spearman": round(float(np.median(v)), 4),
                    "ci95_boot": [round(float(np.quantile(bv, 0.025)), 4), round(float(np.quantile(bv, 0.975)), 4)],
                    "neg_frac": round(float((v < 0).mean()), 4),
                    "abs_rho_row_mean": round(float(np.mean(rm_abs)), 4),
                    "loco_vs_c1_mean": round(float(np.mean(loco_vs_c1)), 4),
                    "loco_vs_own_mean": round(float(np.mean(loco_vs_own)), 4),
                }
            # Paired diffs vs B0_Raw_C0 and vs B3_C1_RowCenter
            for op in OPERATORS:
                d_b0 = bvals_by_op[op] - bvals_by_op["B0_Raw_C0"]
                d_b3 = bvals_by_op[op] - bvals_by_op["B3_C1_RowCenter"]
                var_out[op]["delta_vs_B0"] = {
                    "mean": round(var_out[op]["mean_spearman"] - var_out["B0_Raw_C0"]["mean_spearman"], 4),
                    "ci95_boot": [round(float(np.quantile(d_b0, 0.025)), 4), round(float(np.quantile(d_b0, 0.975)), 4)],
                    "p_one_sided_gt0": round(float(np.mean(d_b0 <= 0.0)), 5),
                }
                var_out[op]["delta_vs_B3_C1"] = {
                    "mean": round(var_out[op]["mean_spearman"] - var_out["B3_C1_RowCenter"]["mean_spearman"], 4),
                    "ci95_boot": [round(float(np.quantile(d_b3, 0.025)), 4), round(float(np.quantile(d_b3, 0.975)), 4)],
                }

            # Built-in assertion: Systema B1_Systema_ColCenter rank-identical to B0_Raw_C0 (<1e-12)
            max_diff_sys = float(np.max(np.abs(R_by_op["B1_Systema_ColCenter"] - R_by_op["B0_Raw_C0"])))
            assert max_diff_sys < 1e-12, f"Systema rank diff {max_diff_sys} >= 1e-12 on {scr_key} {var}"
            # Built-in assertion: B4_DoubleCenter rank-identical to B3_C1_RowCenter (<1e-12)
            max_diff_dbl = float(np.max(np.abs(R_by_op["B4_DoubleCenter"] - R_by_op["B3_C1_RowCenter"])))
            assert max_diff_dbl < 1e-12, f"DoubleCenter rank diff {max_diff_dbl} >= 1e-12 on {scr_key} {var}"
            out["systema_assertions"][f"{scr_key}|{var}"] = {"max_abs_rho_diff": max_diff_sys, "passed_lt_1e12": True}
            out["doublecenter_assertions"][f"{scr_key}|{var}"] = {"max_abs_rho_diff": max_diff_dbl, "passed_lt_1e12": True}
            out["screens"][scr_key]["variants"][var] = var_out
            print(f"  {var}: B0={var_out['B0_Raw_C0']['mean_spearman']:.4f} B1_Sys={var_out['B1_Systema_ColCenter']['mean_spearman']:.4f} "
                  f"B2_Cos={var_out['B2_Cosine_Uncentered']['mean_spearman']:.4f} B3_C1={var_out['B3_C1_RowCenter']['mean_spearman']:.4f} "
                  f"B5_RowZ={var_out['B5_RowZ_Pearson']['mean_spearman']:.4f} B6_PC1={var_out['B6_PC1_Removed']['mean_spearman']:.4f} "
                  f"B7_Rank={var_out['B7_Rank_Spearman_CMap']['mean_spearman']:.4f} B8_Med={var_out['B8_Robust_MedianMAD']['mean_spearman']:.4f}", flush=True)

        # 2) Suite 4 driver_vs_bg & positive-control retention on Zhu 3 conditions
        if is_zhu:
            ti = {g: i for i, g in enumerate(tn)}
            y_drv = np.array([1 if g in drv_genes else 0 for g in tn], dtype=int)
            y_ga = np.array([1 if g in ga_genes else 0 for g in tn], dtype=int)
            tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
            tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
            strata = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy()
            bins = [np.flatnonzero(strata == q) for q in range(5)]
            k_per_bin = np.bincount(strata[y_drv == 1], minlength=5)
            draws_drv = []
            for _ in range(NPERM):
                samp = np.concatenate([rng.choice(bins[q], size=int(k_per_bin[q]), replace=False)
                                       for q in range(5) if k_per_bin[q] > 0])
                yb = np.zeros(n, dtype=int); yb[samp] = 1
                draws_drv.append(yb)

            rl2 = rankdata(cache["row_l2"]).astype(float)
            Xd_l2 = np.column_stack([np.ones(n), rl2])

            s4_cond = {}
            for op in OPERATORS:
                S_op = S_cache["mix"][op]
                cons = np.stack([V.zscore(S_op[:, j]) for j in range(S_op.shape[1])], axis=1).mean(axis=1)
                stat = -cons  # driver knockdown expected younger (<0)
                r = rankdata(stat)
                auc = auc_rank(r, y_drv)
                null = np.array([auc_rank(r, yb) for yb in draws_drv])
                p_perm = float((1 + np.sum(null >= auc)) / (1 + NPERM))
                resid_l2 = r - Xd_l2 @ np.linalg.lstsq(Xd_l2, r, rcond=None)[0]
                auc_part_l2 = float(roc_auc_score(y_drv, resid_l2))
                s4_cond[op] = {
                    "auroc": round(auc, 4),
                    "perm_p": round(p_perm, 5),
                    "auroc_partial_l2": round(auc_part_l2, 4),
                }
                zhu_suite4_p.append((cn, op, p_perm))
            out["suite4_driver"][cn] = s4_cond

            # Positive-control retention across all 10 operators
            for op in OPERATORS:
                for pname, srcs in progs.items():
                    Wm = np.stack([srcs[k] for k in srcs], axis=0)
                    Sp = score_operator(cache, Wm, op)
                    Rp = V.rho_mat(Sp)
                    k = Rp.shape[0]
                    off = [Rp[i, j] for i in range(k) for j in range(i + 1, k)]
                    posctrl_acc[op][pname].append(float(np.mean(off)))

        # 3) Physical & biological anatomy of a_bar_t
        abar = cache["row_mean"]
        l2 = cache["row_l2"]
        n_de_01 = np.sum(np.abs(A) > 0.10, axis=1).astype(float)
        n_de_25 = np.sum(np.abs(A) > 0.25, axis=1).astype(float)

        def corr_pair(x, y):
            return {
                "spearman": round(float(spearmanr(x, y).statistic), 4),
                "pearson": round(float(pearsonr(x, y).statistic), 4),
            }

        anat = {
            "abar_mean": round(float(abar.mean()), 6),
            "abar_sd": round(float(abar.std()), 6),
            "abar_energy_frac_of_A": cache["abar_energy_frac"],
            "pc1_var_frac": cache["pc1_var_frac"],
            "pc13_var_frac": cache["pc13_var_frac"],
            "corr_abar_vs_l2": corr_pair(abar, l2),
            "corr_abs_abar_vs_l2": corr_pair(np.abs(abar), l2),
            "corr_abar_vs_nDE_gt01": corr_pair(abar, n_de_01),
            "corr_abs_abar_vs_nDE_gt01": corr_pair(np.abs(abar), n_de_01),
            "corr_abar_vs_nDE_gt025": corr_pair(abar, n_de_25),
            "corr_abs_abar_vs_nDE_gt025": corr_pair(np.abs(abar), n_de_25),
            "corr_abar_vs_u1_pca_abs": {
                "abs_spearman": round(abs(float(spearmanr(abar, cache["u1_pca"]).statistic)), 4),
                "abs_pearson": round(abs(float(pearsonr(abar, cache["u1_pca"]).statistic)), 4),
            },
            "corr_abar_vs_u1_raw_abs": {
                "abs_spearman": round(abs(float(spearmanr(abar, cache["u1_raw"]).statistic)), 4),
                "abs_pearson": round(abs(float(pearsonr(abar, cache["u1_raw"]).statistic)), 4),
            },
            "corr_abar_vs_posctrl_C1": {},
        }
        for pname, srcs in progs.items():
            Wm = np.stack([srcs[k] for k in srcs], axis=0)
            Sp = score_operator(cache, Wm, "B3_C1_RowCenter")
            cons_p = np.stack([V.zscore(Sp[:, j]) for j in range(Sp.shape[1])], axis=1).mean(axis=1)
            anat["corr_abar_vs_posctrl_C1"][pname] = corr_pair(abar, cons_p)

        if is_zhu:
            # Evaluate a_bar_t alone as predictor of Suite 4 driver and Suite 2 GenAge
            r_pos = rankdata(abar); r_neg = rankdata(-abar); r_abs = rankdata(np.abs(abar))
            auc_drv_neg = auc_rank(r_neg, y_drv)
            auc_drv_pos = auc_rank(r_pos, y_drv)
            auc_drv_abs = auc_rank(r_abs, y_drv)
            p_drv_neg = float((1 + np.sum([auc_rank(r_neg, yb) >= auc_drv_neg for yb in draws_drv])) / (1 + NPERM))
            p_drv_abs = float((1 + np.sum([auc_rank(r_abs, yb) >= auc_drv_abs for yb in draws_drv])) / (1 + NPERM))
            auc_ga_abs = float(roc_auc_score(y_ga, np.abs(abar)))
            anat["abar_predicts_suite4_driver"] = {
                "auroc_signed_neg": round(auc_drv_neg, 4),
                "perm_p_signed_neg": round(p_drv_neg, 5),
                "auroc_signed_pos": round(auc_drv_pos, 4),
                "auroc_abs": round(auc_drv_abs, 4),
                "perm_p_abs": round(p_drv_abs, 5),
            }
            anat["abar_predicts_genage_human_abs_auroc"] = round(auc_ga_abs, 4)
        out["abar_anatomy"][scr_key] = anat
        print(f"  {scr_key} done in {time.time()-ts:.1f}s; |r(abar, u1_pca)|={anat['corr_abar_vs_u1_pca_abs']['abs_pearson']}", flush=True)

    # BH across Zhu Suite 4 (3 conds x 10 ops = 30 tests)
    qvals = bh([x[2] for x in zhu_suite4_p])
    for (cn, op, p), q in zip(zhu_suite4_p, qvals):
        out["suite4_driver"][cn][op]["bh_q"] = round(float(q), 5)

    # Summary mean3 across Zhu 3 conditions for operators
    zhu_summary = {}
    for var in ["mix", "unif"]:
        zhu_summary[var] = {}
        for op in OPERATORS:
            conds_v = [out["screens"][f"Zhu2026|{cn}"]["variants"][var][op] for cn in V.C.CONDS]
            zhu_summary[var][op] = {
                "mean3_spearman": round(float(np.mean([c["mean_spearman"] for c in conds_v])), 4),
                "mean3_neg_frac": round(float(np.mean([c["neg_frac"] for c in conds_v])), 4),
                "mean3_abs_rho_row": round(float(np.mean([c["abs_rho_row_mean"] for c in conds_v])), 4),
                "mean3_loco_vs_c1": round(float(np.mean([c["loco_vs_c1_mean"] for c in conds_v])), 4),
                "mean3_loco_vs_own": round(float(np.mean([c["loco_vs_own_mean"] for c in conds_v])), 4),
            }
            if var == "mix":
                s4v = [out["suite4_driver"][cn][op] for cn in V.C.CONDS]
                zhu_summary[var][op]["suite4_driver_mean3"] = round(float(np.mean([x["auroc"] for x in s4v])), 4)
                zhu_summary[var][op]["suite4_driver_part_l2_mean3"] = round(float(np.mean([x["auroc_partial_l2"] for x in s4v])), 4)
                zhu_summary[var][op]["suite4_driver_n_bh_lt05"] = int(sum(x["bh_q"] < 0.05 for x in s4v))
    out["zhu_mean3_summary"] = zhu_summary

    # Positive control retention summary (mean3 and % relative to B3_C1_RowCenter)
    for op in OPERATORS:
        out["posctrl_retention"][op] = {}
        for pname in progs:
            m3 = float(np.mean(posctrl_acc[op][pname]))
            out["posctrl_retention"][op][pname] = round(m3, 4)
    for op in OPERATORS:
        rel = {}
        for pname in progs:
            base = out["posctrl_retention"]["B3_C1_RowCenter"][pname]
            rel[pname] = round(out["posctrl_retention"][op][pname] / max(abs(base), 1e-12), 4)
        out["posctrl_retention"][op]["retention_ratio_vs_C1"] = rel

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V13-1 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
