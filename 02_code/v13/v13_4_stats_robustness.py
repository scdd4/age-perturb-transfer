#!/usr/bin/env python3
"""V13-4: Non-circular out-of-sample G-theory, continuous K=2..10 phase diagram,
cohort/platform/ancestry/outlier/age-nonlinearity sensitivity checks, bootstrap coverage simulation,
jackknife/permutation comparison, and non-Gaussian copula stress tests.

Output: 04_results/tables/v13/v13_4_stats_robustness.json
"""
import json
import sys
import time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, mannwhitneyu, fisher_exact

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = ROOT / "04_results/tables/v13/v13_4_stats_robustness.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
SEED = 20261225


def draw_boot_idxs(K, rng, nboot=2000):
    idxs = np.empty((nboot, K), dtype=np.int64)
    for b in range(nboot):
        while True:
            idx = rng.integers(0, K, K)
            if np.any(idx != idx[0]):
                idxs[b] = idx
                break
    return idxs


def boot_distinct_vals(R, boot_idxs):
    nboot = boot_idxs.shape[0]
    vals = np.empty(nboot, dtype=np.float64)
    for b in range(nboot):
        idx = boot_idxs[b]
        mask = idx[:, None] != idx[None, :]
        vals[b] = R[np.ix_(idx, idx)][mask].mean()
    return vals


def offdiag_mean(R):
    K = R.shape[0]
    iu = np.triu_indices(K, 1)
    return float(R[iu].mean())


def c0_c1_summary(R0, R1, rng, nboot=3000):
    K = R0.shape[0]
    bidx = draw_boot_idxs(K, rng, nboot)
    b0 = boot_distinct_vals(R0, bidx)
    b1 = boot_distinct_vals(R1, bidx)
    bd = b1 - b0
    iu = np.triu_indices(K, 1)
    m0 = float(R0[iu].mean()); m1 = float(R1[iu].mean())
    return {
        "K": int(K), "n_pairs": int(len(iu[0])),
        "C0_mean": round(m0, 4), "C0_ci95": [round(float(np.quantile(b0, 0.025)), 4), round(float(np.quantile(b0, 0.975)), 4)],
        "C0_neg_frac": round(float((R0[iu] < 0).mean()), 4),
        "C1_mean": round(m1, 4), "C1_ci95": [round(float(np.quantile(b1, 0.025)), 4), round(float(np.quantile(b1, 0.975)), 4)],
        "C1_neg_frac": round(float((R1[iu] < 0).mean()), 4),
        "diff_mean": round(m1 - m0, 4),
        "diff_ci95": [round(float(np.quantile(bd, 0.025)), 4), round(float(np.quantile(bd, 0.975)), 4)],
        "diff_p_one_sided": round(float(np.mean(bd <= 0.0)), 5),
    }


def empirical_half_corr(Z_eval, k, rng, ndraw=30):
    """Mean Spearman correlation between disjoint k-cohort averages inside Z_eval."""
    Ke = Z_eval.shape[1]
    if 2 * k > Ke:
        return np.nan
    vals = []
    # For small combinations (Ke<=6), enumerate or sample cleanly
    idx_all = np.arange(Ke)
    for _ in range(ndraw):
        perm = rng.permutation(idx_all)
        a = Z_eval[:, perm[:k]].mean(1)
        b = Z_eval[:, perm[k:2*k]].mean(1)
        vals.append(float(spearmanr(a, b).statistic))
    return float(np.mean(vals))


def fit_ols_and_nonlinear(npz_path, meta_path, is_counts=True):
    """Compare OLS linear age slope vs tertile (Old vs Young) and quadratic age^2 model."""
    z = np.load(npz_path, allow_pickle=True)
    meta = pd.read_csv(meta_path)
    if "counts" in z:
        mat = z["counts"].astype(np.float64)
    elif "expr" in z:
        mat = z["expr"].astype(np.float64)
    elif "X" in z:
        mat = z["X"].astype(np.float64)
    else:
        key = [k for k in z.files if z[k].ndim == 2][0]
        mat = z[key].astype(np.float64)
    if mat.shape[0] != len(meta) and mat.shape[1] == len(meta):
        mat = mat.T
    if is_counts:
        lib = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        Y = np.log2(mat / lib * 1e6 + 1.0)
    else:
        Y = mat.copy()
    ages = meta["age"].to_numpy(float)
    age10 = (ages - ages.mean()) / 10.0
    n, G = Y.shape
    # Replace NaNs with gene median
    col_med = np.nanmedian(Y, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    inds = np.where(~np.isfinite(Y))
    Y[inds] = np.take(col_med, inds[1])

    # Covariates: intercept + age10 (+ sex if present and variable)
    cols_lin = [np.ones(n), age10]
    if "sex" in meta.columns:
        sx = pd.Categorical(meta["sex"].astype(str)).codes.astype(float)
        if np.std(sx) > 1e-6:
            cols_lin.append((sx - sx.mean()) / sx.std())
    X_lin = np.column_stack(cols_lin)
    df_lin = n - X_lin.shape[1]
    XtX_inv = np.linalg.pinv(X_lin.T @ X_lin)
    B_lin = XtX_inv @ (X_lin.T @ Y)
    res_lin = Y - X_lin @ B_lin
    s2_lin = np.sum(res_lin ** 2, axis=0) / max(df_lin, 1)
    se_lin = np.sqrt(np.maximum(s2_lin * XtX_inv[1, 1], 1e-18))
    t_lin = B_lin[1] / se_lin

    # Quadratic model: intercept + age10 + age10^2 (+ sex)
    age10_sq = age10 ** 2 - np.mean(age10 ** 2)
    X_quad = np.column_stack([X_lin, age10_sq])
    df_quad = n - X_quad.shape[1]
    XtX_q_inv = np.linalg.pinv(X_quad.T @ X_quad)
    B_quad = XtX_q_inv @ (X_quad.T @ Y)
    res_quad = Y - X_quad @ B_quad
    s2_quad = np.sum(res_quad ** 2, axis=0) / max(df_quad, 1)
    se_q_lin = np.sqrt(np.maximum(s2_quad * XtX_q_inv[1, 1], 1e-18))
    t_quad_lin = B_quad[1] / se_q_lin
    # Extra R^2 from quadratic term
    ss_tot = np.maximum(np.sum((Y - Y.mean(0)) ** 2, axis=0), 1e-18)
    r2_lin = 1.0 - np.sum(res_lin ** 2, axis=0) / ss_tot
    r2_quad = 1.0 - np.sum(res_quad ** 2, axis=0) / ss_tot
    delta_r2_quad = r2_quad - r2_lin

    # Non-parametric age-binned tertile contrast (Oldest third vs Youngest third)
    q33, q67 = np.quantile(ages, [1/3, 2/3])
    m_old = ages >= q67; m_yng = ages <= q33
    Y_old = Y[m_old]; Y_yng = Y[m_yng]
    v_old = Y_old.var(axis=0, ddof=1) / max(m_old.sum(), 1)
    v_yng = Y_yng.var(axis=0, ddof=1) / max(m_yng.sum(), 1)
    t_tertile = (Y_old.mean(0) - Y_yng.mean(0)) / np.sqrt(np.maximum(v_old + v_yng, 1e-18))

    def c1_unit(w):
        w = np.where(np.isfinite(w), w, 0.0)
        wc = w - w.mean()
        return wc / max(np.linalg.norm(wc), 1e-12)

    w_lin = c1_unit(t_lin)
    w_qlin = c1_unit(t_quad_lin)
    w_tert = c1_unit(t_tertile)
    return {
        "n_donors": int(n), "age_min": float(ages.min()), "age_max": float(ages.max()),
        "weight_spearman_lin_vs_quad_linear": round(float(spearmanr(w_lin, w_qlin).statistic), 4),
        "weight_spearman_lin_vs_tertile": round(float(spearmanr(w_lin, w_tert).statistic), 4),
        "mean_r2_linear": round(float(np.mean(r2_lin)), 5),
        "mean_delta_r2_quadratic": round(float(np.mean(delta_r2_quad)), 5),
        "frac_genes_delta_r2_gt_002": round(float(np.mean(delta_r2_quad > 0.02)), 4),
        "w_lin": w_lin, "w_qlin": w_qlin, "w_tert": w_tert,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, audit12 = V.load_v12()
    order_mix = audit12["mix_order"]; K_mix = len(order_mix)
    order_unif = audit12["unif_order"]; K_unif = len(order_unif)
    W0_mix, W1_mix, _, _ = V.get_weights(z12, "mix")
    W0_unif, W1_unif, _, _ = V.get_weights(z12, "unif")
    sym, _ = V.C.load_axis()
    Bv2, _ = V.C.v2_basis(sym)
    W_m5_mix = V.C.strict_proj_apply_perp(Bv2, W1_mix)
    X, M = V.C.load_screen()

    out = {
        "meta": {"seed": SEED},
        "noncircular_gtheory": {"mix": {}, "unif": {}},
        "continuous_K_phase_diagram": {},
        "sensitivity_checks": {},
        "age_minor_audit": {},
        "nonlinear_age_audit": {},
        "bootstrap_coverage_and_jackknife": {},
        "copula_nongaussian_stress": {},
    }

    # Preload Zhu condition matrices & rank-standardized score matrices
    As, R0_mix_c, R1_mix_c, R0_unif_c, R1_unif_c = {}, {}, {}, {}, {}
    Z0_mix_c, Z1_mix_c, Z0_unif_c, Z1_unif_c = {}, {}, {}, {}
    for ci, cn in enumerate(V.C.CONDS):
        A, _ = V.C.cond_matrix(X, M, ci)
        As[cn] = A
        S0m = A @ W0_mix.T; S1m = A @ W1_mix.T
        S0u = A @ W0_unif.T; S1u = A @ W1_unif.T
        R0_mix_c[cn] = V.rho_mat(S0m); R1_mix_c[cn] = V.rho_mat(S1m)
        R0_unif_c[cn] = V.rho_mat(S0u); R1_unif_c[cn] = V.rho_mat(S1u)
        Z0_mix_c[cn] = V.rank_std(S0m); Z1_mix_c[cn] = V.rank_std(S1m)
        Z0_unif_c[cn] = V.rank_std(S0u); Z1_unif_c[cn] = V.rank_std(S1u)

    # ============================================================== 1) Non-circular G-theory (200 splits)
    print("=== 1) Non-circular out-of-sample G-theory ===", flush=True)
    for var, K_tot, K_fit, k_list, Z0_dict, Z1_dict in [
        ("mix", K_mix, 5, [1, 2, 3], Z0_mix_c, Z1_mix_c),
        ("unif", K_unif, 4, [1, 2], Z0_unif_c, Z1_unif_c),
    ]:
        N_SPLITS = 200
        for cn in V.C.CONDS:
            out["noncircular_gtheory"][var][cn] = {}
            for sub_name, Z_all in [("C0", Z0_dict[cn]), ("C1", Z1_dict[cn])]:
                preds = {k: [] for k in k_list}
                emps = {k: [] for k in k_list}
                for _ in range(N_SPLITS):
                    perm = rng.permutation(K_tot)
                    fit_ix = perm[:K_fit]; eval_ix = perm[K_fit:]
                    s2T, s2TC, s2E = V.gtheory_mom(Z_all[:, fit_ix])
                    Z_eval = Z_all[:, eval_ix]
                    for k in k_list:
                        preds[k].append(V.dstudy(s2T, s2TC, s2E, k))
                        emps[k].append(empirical_half_corr(Z_eval, k, rng, ndraw=15))
                per_k = {}
                all_err = []
                for k in k_list:
                    pa = np.array(preds[k]); ea = np.array(emps[k])
                    err = ea - pa
                    all_err.append(err)
                    # Out-of-sample 95% empirical coverage using distribution of predictions across splits
                    # Also check fraction of unseen emp inside [q025(pred), q975(pred)]
                    plo, phi = float(np.quantile(pa, 0.025)), float(np.quantile(pa, 0.975))
                    cov95 = float(np.mean((ea >= plo) & (ea <= phi)))
                    per_k[str(k)] = {
                        "pred_mean": round(float(pa.mean()), 4), "pred_sd": round(float(pa.std(ddof=1)), 4),
                        "emp_unseen_mean": round(float(ea.mean()), 4), "emp_unseen_sd": round(float(ea.std(ddof=1)), 4),
                        "bias_emp_minus_pred": round(float(err.mean()), 4),
                        "oos_rmse_splitwise": round(float(np.sqrt(np.mean(err ** 2))), 4),
                        "oos_mae_splitwise": round(float(np.mean(np.abs(err))), 4),
                        "mean_curve_abs_diff": round(float(abs(ea.mean() - pa.mean())), 4),
                        "pred_95pct_band_coverage_of_unseen": round(cov95, 4),
                    }
                mean_curve_rmse = float(np.sqrt(np.mean([per_k[str(k)]["mean_curve_abs_diff"] ** 2 for k in k_list])))
                splitwise_rmse = float(np.sqrt(np.mean(np.concatenate(all_err) ** 2)))
                out["noncircular_gtheory"][var][cn][sub_name] = {
                    "n_splits": N_SPLITS, "K_fit": K_fit, "K_eval": K_tot - K_fit,
                    "per_k": per_k,
                    "mean_curve_oos_rmse": round(mean_curve_rmse, 4),
                    "splitwise_oos_rmse": round(splitwise_rmse, 4),
                }
            print(f"  noncirc {var} {cn}: C1 mean_curve_oos_rmse={out['noncircular_gtheory'][var][cn]['C1']['mean_curve_oos_rmse']} "
                  f"(C0={out['noncircular_gtheory'][var][cn]['C0']['mean_curve_oos_rmse']})", flush=True)

    # ============================================================== 2) Continuous K=2..10 phase diagram
    print("=== 2) Continuous K=2..10 phase diagram ===", flush=True)
    for cn in V.C.CONDS:
        A = As[cn]
        S0 = A @ W0_mix.T; S1 = A @ W1_mix.T; Sm5 = A @ W_m5_mix.T
        Z0 = np.stack([V.zscore(S0[:, j]) for j in range(K_mix)], axis=1)
        Z1 = np.stack([V.zscore(S1[:, j]) for j in range(K_mix)], axis=1)
        Zm5 = np.stack([V.zscore(Sm5[:, j]) for j in range(K_mix)], axis=1)
        cond_k = {}
        for Ktr in range(2, K_mix):
            all_combos = list(combinations(range(K_mix), Ktr))
            if len(all_combos) <= 100:
                splits = all_combos
            else:
                ixs = rng.choice(len(all_combos), size=100, replace=False)
                splits = [all_combos[i] for i in ixs]
            res_m = {m: [] for m in ["C0_cons", "C1_cons", "Ridge_tail", "Soft_Multi_a05", "M5_V2"]}
            for tr in splits:
                tr_l = list(tr)
                te_l = [i for i in range(K_mix) if i not in tr]
                truth_te = Z1[:, te_l].mean(axis=1)
                res_m["C0_cons"].append(float(spearmanr(Z0[:, tr_l].mean(1), truth_te).statistic))
                res_m["C1_cons"].append(float(spearmanr(Z1[:, tr_l].mean(1), truth_te).statistic))
                res_m["M5_V2"].append(float(spearmanr(Zm5[:, tr_l].mean(1), truth_te).statistic))
                # Ridge_tail strictly fit on W1_mix[tr_l] (no target leakage)
                Wtr = W1_mix[tr_l]
                app_r, _ = V.ridge_operator(Wtr, mode="tail", A=None)
                wtr_r = app_r(Wtr)
                wc_r = np.mean(wtr_r, axis=0); wc_r /= max(np.linalg.norm(wc_r), 1e-12)
                res_m["Ridge_tail"].append(float(spearmanr(A @ wc_r, truth_te).statistic))
                # Soft_Multi alpha=0.5 strictly fit on W1_mix[tr_l]
                w_sm, _ = V.soft_multimod_weights(Wtr, 0.5)
                res_m["Soft_Multi_a05"].append(float(spearmanr(A @ w_sm, truth_te).statistic))
            entry_k = {"K_train": Ktr, "K_test": K_mix - Ktr, "n_splits": len(splits), "methods": {}}
            for m, vals in res_m.items():
                va = np.array(vals)
                entry_k["methods"][m] = {
                    "mean": round(float(va.mean()), 4), "sd": round(float(va.std(ddof=1)), 4),
                    "ci95": [round(float(np.quantile(va, 0.025)), 4), round(float(np.quantile(va, 0.975)), 4)],
                }
            diff_rc = np.array(res_m["Ridge_tail"]) - np.array(res_m["C1_cons"])
            diff_cc = np.array(res_m["C1_cons"]) - np.array(res_m["C0_cons"])
            entry_k["Ridge_minus_C1"] = {
                "mean": round(float(diff_rc.mean()), 4),
                "ci95": [round(float(np.quantile(diff_rc, 0.025)), 4), round(float(np.quantile(diff_rc, 0.975)), 4)],
                "win_frac": round(float((diff_rc > 0).mean()), 4),
            }
            entry_k["C1_minus_C0"] = {
                "mean": round(float(diff_cc.mean()), 4),
                "win_frac": round(float((diff_cc > 0).mean()), 4),
            }
            cond_k[str(Ktr)] = entry_k
        out["continuous_K_phase_diagram"][cn] = cond_k
        print(f"  K-phase {cn}: K=2 C1={cond_k['2']['methods']['C1_cons']['mean']} Ridge={cond_k['2']['methods']['Ridge_tail']['mean']} | "
              f"K=5 C1={cond_k['5']['methods']['C1_cons']['mean']} Ridge={cond_k['5']['methods']['Ridge_tail']['mean']} | "
              f"K=10 C1={cond_k['10']['methods']['C1_cons']['mean']} Ridge={cond_k['10']['methods']['Ridge_tail']['mean']} M5={cond_k['10']['methods']['M5_V2']['mean']}", flush=True)

    # Mean3 summary across K=2..10
    k_m3 = {}
    for Ktr in range(2, K_mix):
        ks = str(Ktr)
        k_m3[ks] = {
            m: round(float(np.mean([out["continuous_K_phase_diagram"][cn][ks]["methods"][m]["mean"] for cn in V.C.CONDS])), 4)
            for m in ["C0_cons", "C1_cons", "Ridge_tail", "Soft_Multi_a05", "M5_V2"]
        }
        k_m3[ks]["Ridge_minus_C1_mean3"] = round(k_m3[ks]["Ridge_tail"] - k_m3[ks]["C1_cons"], 4)
        k_m3[ks]["C1_minus_M5_mean3"] = round(k_m3[ks]["C1_cons"] - k_m3[ks]["M5_V2"], 4)
    out["continuous_K_phase_diagram"]["mean3"] = k_m3

    # ============================================================== 3) Cohort/outlier/platform/ancestry sensitivity
    print("=== 3) Sensitivity checks ===", flush=True)
    R0_m3 = np.mean([R0_mix_c[cn] for cn in V.C.CONDS], axis=0)
    R1_m3 = np.mean([R1_mix_c[cn] for cn in V.C.CONDS], axis=0)

    def eval_subset(keep_names):
        ix = [order_mix.index(c) for c in keep_names]
        res_s = {"kept_cohorts": keep_names, "mean3": c0_c1_summary(R0_m3[np.ix_(ix, ix)], R1_m3[np.ix_(ix, ix)], rng)}
        for cn in V.C.CONDS:
            res_s[cn] = c0_c1_summary(R0_mix_c[cn][np.ix_(ix, ix)], R1_mix_c[cn][np.ix_(ix, ix)], rng, nboot=2000)
        return res_s

    # (a) Drop low-reliability cohorts (r_half < 0.2: GSE78840, GSE56580, GSE131407)
    low_rel = {"GSE78840", "GSE56580", "GSE131407"}
    high_rel = [c for c in order_mix if c not in low_rel]
    out["sensitivity_checks"]["high_reliability_K8_drop_rhalf_lt02"] = eval_subset(high_rel)
    # Also learning curve K50/K70 on K=8 high-reliability cohorts
    hr_ix = [order_mix.index(c) for c in high_rel]
    hr_gt = {}
    for cn in V.C.CONDS:
        hr_gt[cn] = {}
        for sub_name, Z_all in [("C0", Z0_mix_c[cn][:, hr_ix]), ("C1", Z1_mix_c[cn][:, hr_ix])]:
            s2T, s2TC, s2E = V.gtheory_mom(Z_all)
            hr_gt[cn][sub_name] = {"K50": V.kstar(s2T, s2TC, s2E, 0.50), "K70": V.kstar(s2T, s2TC, s2E, 0.70)}
    out["sensitivity_checks"]["high_reliability_K8_gtheory"] = hr_gt

    # (b) Drop extreme DC cohorts
    out["sensitivity_checks"]["drop_Lupus_HC_K10"] = eval_subset([c for c in order_mix if c != "Lupus_HC"])
    out["sensitivity_checks"]["drop_Lupus_and_OneK1K_K9"] = eval_subset([c for c in order_mix if c not in {"Lupus_HC", "Zhu_OneK1K"}])

    # (c) Platform association with sum_w + Leave-One-Platform-Out + Leave-One-Ancestry-Out
    sw = W0_mix.sum(axis=1)
    plats = [V.PLATFORM_GROUP[c] for c in order_mix]
    ancs = [V.ANCESTRY[c] for c in order_mix]
    sw_sc = [float(sw[i]) for i in range(K_mix) if plats[i] == "scRNA-seq"]
    sw_arr = [float(sw[i]) for i in range(K_mix) if plats[i] == "microarray"]
    sw_bulk = [float(sw[i]) for i in range(K_mix) if plats[i] == "bulk RNA-seq"]
    mw_p = float(mannwhitneyu(sw_sc, sw_arr, alternative="two-sided").pvalue)
    # 2x2 table: (scRNA vs non-scRNA) x (sum_w > 0 vs sum_w < 0)
    sc_pos = sum(x > 0 for x in sw_sc); sc_neg = sum(x < 0 for x in sw_sc)
    nonsc_pos = sum(x > 0 for x in sw_arr + sw_bulk); nonsc_neg = sum(x < 0 for x in sw_arr + sw_bulk)
    fish_p = float(fisher_exact([[sc_pos, sc_neg], [nonsc_pos, nonsc_neg]]).pvalue)
    out["sensitivity_checks"]["platform_sumw_test"] = {
        "scRNA_sumw": [round(x, 2) for x in sw_sc], "microarray_sumw": [round(x, 2) for x in sw_arr],
        "bulk_sumw": [round(x, 2) for x in sw_bulk],
        "scRNA_pos_neg": [sc_pos, sc_neg], "non_scRNA_pos_neg": [nonsc_pos, nonsc_neg],
        "mannwhitney_scRNA_vs_microarray_p": round(mw_p, 4),
        "fisher_exact_sign_scRNA_vs_non_scRNA_p": round(fish_p, 4),
    }
    lopo = {}
    for drop_p in ["scRNA-seq", "microarray", "bulk RNA-seq"]:
        kept = [order_mix[i] for i in range(K_mix) if plats[i] != drop_p]
        lopo[f"drop_{drop_p}"] = eval_subset(kept)
    out["sensitivity_checks"]["leave_one_platform_out"] = lopo

    loao = {}
    for drop_a in ["European", "Asian", "Mixed"]:
        kept = [order_mix[i] for i in range(K_mix) if ancs[i] != drop_a]
        loao[f"drop_{drop_a}"] = eval_subset(kept)
    out["sensitivity_checks"]["leave_one_ancestry_out"] = loao

    # (d) Exact minor-age audit for GSE56033 and GSE214546
    for nm, pth in [
        ("GSE56033", ROOT / "01_data/raw_ext/v12_cohorts/geo/GSE56033/donor_meta.csv"),
        ("GSE214546", ROOT / "01_data/raw_ext/v12_cohorts/gse214546/donor_meta.csv"),
    ]:
        dm = pd.read_csv(pth)
        ag = dm["age"].to_numpy(float)
        bins = [0, 18, 30, 40, 50, 60, 70, 120]
        hist, _ = np.histogram(ag, bins=bins)
        out["age_minor_audit"][nm] = {
            "n_total": int(len(ag)),
            "n_age_lt18": int((ag < 18).sum()),
            "n_age_ge18": int((ag >= 18).sum()),
            "ages_lt18_exact": sorted([float(x) for x in ag[ag < 18]]),
            "age_min": float(ag.min()), "age_max": float(ag.max()),
            "age_hist_0_18_30_40_50_60_70_120": [int(x) for x in hist],
        }

    # (e) Linear vs Nonlinear / Tertile age effect audit on 3 widest-span cohorts
    print("=== 3e) Linear vs Nonlinear age effect audit ===", flush=True)
    A_rest = As["Rest"]
    for cname, npz_p, meta_p, is_cnt in [
        ("AIDA", ROOT / "01_data/raw_ext/v12_cohorts/census/AIDA/pseudobulk_counts.npz",
         ROOT / "01_data/raw_ext/v12_cohorts/census/AIDA/donor_meta.csv", True),
        ("GSE78840_unif", ROOT / "01_data/raw_ext/v12_cohorts/gse78840_unif/pseudobulk_counts.npz",
         ROOT / "01_data/raw_ext/v12_cohorts/gse78840_unif/donor_meta.csv", False),
        ("ImmuNexUT", ROOT / "01_data/raw_ext/v12_cohorts/immunexut/pseudobulk_counts.npz",
         ROOT / "01_data/raw_ext/v12_cohorts/immunexut/donor_meta.csv", True),
    ]:
        nl = fit_ols_and_nonlinear(npz_p, meta_p, is_counts=is_cnt)
        # Perturb-seq score correlation on Zhu Rest
        s_lin = A_rest @ nl.pop("w_lin")
        s_ql = A_rest @ nl.pop("w_qlin")
        s_te = A_rest @ nl.pop("w_tert")
        nl["zhu_rest_score_spearman_lin_vs_quad_linear"] = round(float(spearmanr(s_lin, s_ql).statistic), 4)
        nl["zhu_rest_score_spearman_lin_vs_tertile"] = round(float(spearmanr(s_lin, s_te).statistic), 4)
        out["nonlinear_age_audit"][cname] = nl

    # ============================================================== 4) Bootstrap coverage simulation & Jackknife/Perm
    print("=== 4) Bootstrap coverage simulation (500 reps) & Jackknife/Perm ===", flush=True)
    # Calibrate synthetic K=11 paired correlation matrices from empirical Zhu Rest C0 & C1
    # Model: latent target truth T ~ N(0,1) (n_sim=1000) + shared row-mean drift a_bar ~ N(0,1) + cohort noise
    # With true cohort correlation matrices matched to observed R0_mix_c["Rest"] and R1_mix_c["Rest"]!
    n_sim_reps = 500
    K_sim = 11
    # Known true population parameters: rho_C0_true = 0.21, rho_C1_true = 0.35, true diff = 0.14
    # Generate K_sim independent cohort signatures per replicate where each cohort has:
    #   s1_k = sqrt(0.35)*T + sqrt(0.65)*eps_k  (true E[corr(s1_i, s1_j)] = 0.35)
    #   s0_k = s1_k + dc_k * drift, where dc_k ~ N(0, sigma_dc^2) independently per cohort with E[dc]=0
    #   Wait: Var(s0_k) = 1 + dc_k^2, Cov(s0_i, s0_j) = 0.35 + dc_i*dc_j -> E[corr(s0_i, s0_j)] < 0.35!
    # Compute exact population ground-truth E[corr(s0_i, s0_j)] via large Monte Carlo (100,000 cohort pairs)
    sigma_dc = 0.85
    dc_mc1 = rng.normal(0, sigma_dc, 200000); dc_mc2 = rng.normal(0, sigma_dc, 200000)
    rho0_pop = float(np.mean((0.35 + dc_mc1 * dc_mc2) / np.sqrt((1.0 + dc_mc1**2) * (1.0 + dc_mc2**2))))
    rho1_pop = 0.35
    diff_pop = rho1_pop - rho0_pop

    cov_c0, cov_c1, cov_diff = 0, 0, 0
    ci_widths_diff = []
    n_tgt_sim = 600
    for rep in range(n_sim_reps):
        T_lat = rng.normal(0, 1, n_tgt_sim)
        drift = rng.normal(0, 1, n_tgt_sim)
        eps = rng.normal(0, 1, (n_tgt_sim, K_sim))
        dc = rng.normal(0, sigma_dc, K_sim)
        S1_s = np.sqrt(rho1_pop) * T_lat[:, None] + np.sqrt(1.0 - rho1_pop) * eps
        S0_s = S1_s + drift[:, None] * dc[None, :]
        R0_s = np.corrcoef(S0_s.T)
        R1_s = np.corrcoef(S1_s.T)
        bidx = draw_boot_idxs(K_sim, rng, nboot=1000)
        b0 = boot_distinct_vals(R0_s, bidx)
        b1 = boot_distinct_vals(R1_s, bidx)
        bd = b1 - b0
        if np.quantile(b0, 0.025) <= rho0_pop <= np.quantile(b0, 0.975): cov_c0 += 1
        if np.quantile(b1, 0.025) <= rho1_pop <= np.quantile(b1, 0.975): cov_c1 += 1
        lo, hi = float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))
        if lo <= diff_pop <= hi: cov_diff += 1
        ci_widths_diff.append(hi - lo)

    # Jackknife (Leave-One-Cohort-Out) & Cohort-level permutation on real mix & unif mean3
    def jackknife_and_perm(R0, R1):
        K = R0.shape[0]
        iu = np.triu_indices(K, 1)
        theta_hat = float(R1[iu].mean() - R0[iu].mean())
        jack = []
        for h in range(K):
            keep = [i for i in range(K) if i != h]
            sub0 = R0[np.ix_(keep, keep)]; sub1 = R1[np.ix_(keep, keep)]
            iu_s = np.triu_indices(K - 1, 1)
            jack.append(float(sub1[iu_s].mean() - sub0[iu_s].mean()))
        jack = np.array(jack)
        j_mean = float(jack.mean())
        se_jack = float(np.sqrt((K - 1) / K * np.sum((jack - j_mean) ** 2)))
        # Exact paired cohort-level sign-flip permutation (flip C0 <-> C1 label for each cohort?
        # Even cleaner: for each cohort i, swap cohort i's row/col between R0 and R1, or flip per-cohort jackknife pseudovalues!)
        # Pseudovalue sign-flip permutation test on the K leave-one-out contributions
        pseudo = K * theta_hat - (K - 1) * jack
        obs_t = float(pseudo.mean())
        n_perm_exact = 2 ** K
        ge = 0
        for mask in range(n_perm_exact):
            signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(K)])
            if float(np.mean(signs * pseudo)) >= obs_t - 1e-12:
                ge += 1
        return {
            "K": K, "theta_diff": round(theta_hat, 4),
            "jackknife_se": round(se_jack, 4),
            "jackknife_ci95_normal": [round(theta_hat - 1.96 * se_jack, 4), round(theta_hat + 1.96 * se_jack, 4)],
            "exact_cohort_signflip_p_one_sided": round(ge / n_perm_exact, 5),
            "n_exact_permutations": int(n_perm_exact),
        }

    R0_u_m3 = np.mean([R0_unif_c[cn] for cn in V.C.CONDS], axis=0)
    R1_u_m3 = np.mean([R1_unif_c[cn] for cn in V.C.CONDS], axis=0)
    out["bootstrap_coverage_and_jackknife"] = {
        "synthetic_coverage_500reps": {
            "n_reps": n_sim_reps, "K": K_sim,
            "true_rho_C0": round(rho0_pop, 4), "true_rho_C1": round(rho1_pop, 4), "true_diff": round(diff_pop, 4),
            "empirical_95ci_coverage_C0": round(cov_c0 / n_sim_reps, 4),
            "empirical_95ci_coverage_C1": round(cov_c1 / n_sim_reps, 4),
            "empirical_95ci_coverage_diff": round(cov_diff / n_sim_reps, 4),
            "mean_diff_ci_width": round(float(np.mean(ci_widths_diff)), 4),
        },
        "real_mix_mean3_jackknife_and_exact_perm": jackknife_and_perm(R0_m3, R1_m3),
        "real_unif_mean3_jackknife_and_exact_perm": jackknife_and_perm(R0_u_m3, R1_u_m3),
    }

    # ============================================================== 5) Non-Gaussian Copula stress test
    print("=== 5) Non-Gaussian Copula stress test ===", flush=True)
    iu11 = np.triu_indices(K_mix, 1)
    for cn in V.C.CONDS:
        A = As[cn]
        l2 = np.linalg.norm(A, axis=1)
        stress = {}
        variants_A = [
            ("full", A),
            ("drop_top1pct_L2", A[l2 <= np.quantile(l2, 0.99)]),
            ("drop_top5pct_L2", A[l2 <= np.quantile(l2, 0.95)]),
            ("winsorize_1_99", np.clip(A, np.quantile(A, 0.01), np.quantile(A, 0.99))),
            ("winsorize_5_95", np.clip(A, np.quantile(A, 0.05), np.quantile(A, 0.95))),
        ]
        for vname, Av in variants_A:
            Avc = Av - Av.mean(0)
            Cov = (Avc.T @ Avc) / (Av.shape[0] - 1)
            stress[vname] = {}
            for dname, W in [("C0", W0_mix), ("C1", W1_mix)]:
                obs = V.rho_mat(Av @ W.T)[iu11]
                pred = V.arcsin_pred(Cov, W)[iu11]
                stress[vname][dname] = {
                    "r_obs_pred": round(float(np.corrcoef(obs, pred)[0, 1]), 4),
                    "rmse": round(float(np.sqrt(np.mean((obs - pred) ** 2))), 4),
                }
        out["copula_nongaussian_stress"][cn] = stress

    # Synthetic heavy-tailed Student-t(df=3) response matrix with realistic low-rank + noise covariance
    G_p = W0_mix.shape[1]
    n_t3 = 4000
    # Low-rank factor structure with heavy-tailed t_3 scores + t_3 noise
    k_fac = 15
    F_load = rng.normal(0, 1, (k_fac, G_p)) / np.sqrt(G_p)
    # Add row-mean drift factor
    F_load[0] = 1.0 / np.sqrt(G_p)
    Z_fac = rng.standard_t(df=3, size=(n_t3, k_fac)) * np.linspace(3.0, 0.8, k_fac)[None, :]
    A_t3 = Z_fac @ F_load + 0.15 * rng.standard_t(df=3, size=(n_t3, G_p))
    A_t3c = A_t3 - A_t3.mean(0)
    Cov_t3 = (A_t3c.T @ A_t3c) / (n_t3 - 1)
    t3_res = {}
    for dname, W in [("C0", W0_mix), ("C1", W1_mix)]:
        obs = V.rho_mat(A_t3 @ W.T)[iu11]
        pred = V.arcsin_pred(Cov_t3, W)[iu11]
        t3_res[dname] = {
            "r_obs_pred": round(float(np.corrcoef(obs, pred)[0, 1]), 4),
            "rmse": round(float(np.sqrt(np.mean((obs - pred) ** 2))), 4),
        }
    out["copula_nongaussian_stress"]["synthetic_heavy_tail_t3"] = t3_res

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V13-4 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
