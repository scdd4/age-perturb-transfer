#!/usr/bin/env python3
"""V15-4:
  1) H_B expression-bin count scan B in {1, 5, 10, 25, 50} (K=2, K=5, 11-fold LOCO, 8-fold unif LOCO,
     30g T-cell driver, 108g Arce 2025, 4 positive controls)
  2) Paired H_B (B=25) - H_1 (C1) uncertainty (mean diff, cohort jackknife SE & 95% CI, paired bootstrap
     95% CI, paired one-sided p-value, per-cohort win count)
  3) Standardized regression slope beta_std verification across all 8 uniform-OLS donor cohorts
     (checking whether sum_g w_g sign flips and C0->C1 gains persist under beta_std and raw beta_age10)

Output: 04_results/tables/v15/v15_4_hb_scan_ci_and_stdbeta.json
"""
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ttest_1samp

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import phase2_signatures as P2
import perturb_gls as PG
import v14_1_perturbgls_benchmark as V141
import v14_2_cmetric_oblique as V142

OUT_DIR = ROOT / "04_results/tables/v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v15_4_hb_scan_ci_and_stdbeta.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 1000
NBOOT = 10000


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def unit_rows(W):
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def c0_c1_rows(W_raw):
    W0 = unit_rows(W_raw)
    Wc = W_raw - W_raw.mean(axis=1, keepdims=True)
    W1 = unit_rows(Wc)
    return W0, W1


def paired_cohort_boot_diff(R0, R1, rng, nboot=NBOOT):
    """Exact paired distinct-pair cohort-level bootstrap matching V12-1."""
    K = R0.shape[0]
    iu = np.triu_indices(K, 1)
    obs0 = float(R0[iu].mean())
    obs1 = float(R1[iu].mean())
    obs_d = obs1 - obs0
    diffs = np.empty(nboot, dtype=np.float64)
    for b in range(nboot):
        idx = rng.integers(0, K, K)
        # Distinct pairs i < j with idx[i] != idx[j]
        s0, s1, cnt = 0.0, 0.0, 0
        for i in range(K):
            for j in range(i + 1, K):
                if idx[i] != idx[j]:
                    s0 += R0[idx[i], idx[j]]
                    s1 += R1[idx[i], idx[j]]
                    cnt += 1
        diffs[b] = (s1 - s0) / cnt if cnt > 0 else 0.0
    return {
        "C0_mean": round(obs0, 4),
        "C1_mean": round(obs1, 4),
        "diff_mean": round(obs_d, 4),
        "boot_ci95": [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)],
        "boot_p1": round(float((1 + np.sum(diffs <= 0.0)) / (1 + nboot)), 5),
        "neg_frac_C0": round(float(np.mean(R0[iu] < 0)), 4),
        "neg_frac_C1": round(float(np.mean(R1[iu] < 0)), 4),
    }


def paired_vec_ci(d_vec, rng, nboot=NBOOT):
    d = np.asarray(d_vec, dtype=np.float64)
    K = len(d)
    mu = float(d.mean())
    # Jackknife SE
    jk = np.array([np.delete(d, i).mean() for i in range(K)])
    jk_se = float(np.sqrt((K - 1) / K * np.sum((jk - jk.mean()) ** 2)))
    # Bootstrap CI
    idx = rng.integers(0, K, (nboot, K))
    bmeans = d[idx].mean(axis=1)
    ci95 = [round(float(np.quantile(bmeans, 0.025)), 4), round(float(np.quantile(bmeans, 0.975)), 4)]
    p_boot1 = float((1 + np.sum(bmeans <= 0.0)) / (1 + nboot))
    # Exact 2^K sign-flip one-sided p (when K <= 12)
    if K <= 12:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=K)))
        null_m = (signs @ d) / K
        p_sign1 = float(np.mean(null_m >= mu - 1e-12))
    else:
        p_sign1 = p_boot1
    t_res = ttest_1samp(d, 0.0, alternative="greater")
    return {
        "K": K,
        "mean_diff": round(mu, 4),
        "n_improved": int(np.sum(d > 0)),
        "jackknife_se": round(jk_se, 4),
        "jackknife_ci95": [round(mu - 1.96 * jk_se, 4), round(mu + 1.96 * jk_se, 4)],
        "boot_ci95": ci95,
        "boot_p1": round(p_boot1, 5),
        "exact_sign_p1": round(p_sign1, 5),
        "paired_t_p1": round(float(t_res.pvalue), 5),
        "per_unit_diffs": [round(float(x), 4) for x in d],
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, _ = V.load_v12()
    sym2, _ = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)
    _, W1_11, names_11, _ = V.get_weights(z12, "mix")
    _, W1_8, names_8, _ = V.get_weights(z12, "unif")
    X, M = V.C.load_screen()

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())

    # Positive controls
    df_pc = pd.read_csv(POSCTRL_CSV)
    pc_pairs = {}
    for pname, sub in df_pc.groupby("program"):
        srcs = {}
        for sname, ssub in sub.groupby("source"):
            w = np.zeros(G_dim, dtype=np.float64)
            for g, wt in zip(ssub["gene"], ssub["weight"]):
                if g in sym2ix:
                    w[sym2ix[g]] = float(wt)
            wc = w - w.mean()
            srcs[sname] = wc / max(np.linalg.norm(wc), 1e-12)
        snames = sorted(srcs.keys())
        if len(snames) >= 2:
            pc_pairs[pname] = (srcs[snames[0]], srcs[snames[1]])

    # Fixed splits for K=2 (all 55 pairs) and K=5 (100 random splits) matching V14-1
    splits_k2 = list(itertools.combinations(range(11), 2))
    rng_sp = np.random.default_rng(SEED + 5)
    splits_k5 = [tuple(sorted(rng_sp.choice(11, size=5, replace=False).tolist())) for _ in range(100)]

    # Preload Zhu 3 conditions & dual strata
    zhu = {}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        At = PG.row_center_matrix(A)
        y_drv = np.array([1 if t in drv_genes else 0 for t in tn], dtype=int)
        y_arce = np.array([1 if t in arce_genes else 0 for t in tn], dtype=int)
        expr_t = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.median(expr_axis) for t in tn])
        l2_t = np.linalg.norm(A, axis=1)
        b_ex = pd.qcut(pd.Series(expr_t).rank(method="first"), 5, labels=False).to_numpy()
        b_l2 = pd.qcut(pd.Series(l2_t).rank(method="first"), 5, labels=False).to_numpy()
        strata = b_ex * 5 + b_l2
        zhu[cn] = {
            "A": A, "At": At, "tn": tn, "y_drv": y_drv, "y_arce": y_arce,
            "draws_drv": V142.stratified_draws(strata, y_drv, rng, NPERM),
            "draws_arce": V142.stratified_draws(strata, y_arce, rng, NPERM),
            # Fixed reference held-out C1 scores for apples-to-apples evaluation (matching V14-1!)
            "S1_ref_11": np.column_stack([zscore(At @ W1_11[k]) for k in range(11)]),
            "S1_ref_8": np.column_stack([zscore(At @ W1_8[k]) for k in range(8)]),
        }

    # --- Part 1 & 2: H_B bin scan B in {1, 5, 10, 25, 50} ---
    B_list = [1, 5, 10, 25, 50]
    scan = {}
    per_cohort_loco_mix = {}   # B -> (3, 11)
    per_cohort_loco_unif = {}  # B -> (3, 8)
    per_split_k5 = {}          # B -> (3, 100)

    for B in B_list:
        k2_c, k5_c, loco11_c, loco8_c, drv_c, arce_c = [], [], [], [], [], []
        pc_acc = {p: [] for p in pc_pairs}
        per_cohort_loco_mix[B] = np.zeros((3, 11))
        per_cohort_loco_unif[B] = np.zeros((3, 8))
        per_split_k5[B] = np.zeros((3, 100))

        for ci, cn in enumerate(V.C.CONDS):
            A = zhu[cn]["A"]
            Ab = zhu[cn]["At"] if B == 1 else V141.seurat_ctrl_bin_matrix(A, expr_axis, n_bins=B)
            S_11 = np.column_stack([zscore(Ab @ W1_11[k]) for k in range(11)])
            S_8 = np.column_stack([zscore(Ab @ W1_8[k]) for k in range(8)])
            S_ref_11 = zhu[cn]["S1_ref_11"]
            S_ref_8 = zhu[cn]["S1_ref_8"]

            # K=2
            vals_k2 = []
            for tr in splits_k2:
                te = [i for i in range(11) if i not in tr]
                vals_k2.append(float(spearmanr(S_11[:, tr].mean(1), S_ref_11[:, te].mean(1)).statistic))
            k2_c.append(float(np.mean(vals_k2)))

            # K=5
            for si, tr in enumerate(splits_k5):
                te = [i for i in range(11) if i not in tr]
                per_split_k5[B][ci, si] = float(spearmanr(S_11[:, tr].mean(1), S_ref_11[:, te].mean(1)).statistic)
            k5_c.append(float(per_split_k5[B][ci].mean()))

            # 11-fold LOCO
            for h in range(11):
                tr = [i for i in range(11) if i != h]
                per_cohort_loco_mix[B][ci, h] = float(spearmanr(S_11[:, tr].mean(1), S_ref_11[:, h]).statistic)
            loco11_c.append(float(per_cohort_loco_mix[B][ci].mean()))

            # 8-fold unif LOCO
            for h in range(8):
                tr = [i for i in range(8) if i != h]
                per_cohort_loco_unif[B][ci, h] = float(spearmanr(S_8[:, tr].mean(1), S_ref_8[:, h]).statistic)
            loco8_c.append(float(per_cohort_loco_unif[B][ci].mean()))

            # Gold standards
            cons = S_11.mean(axis=1)
            r_d = rankdata(-cons)
            ad = V142.auc_rank(r_d, zhu[cn]["y_drv"])
            pd_ = float((1 + np.sum([V142.auc_rank(r_d, yb) >= ad for yb in zhu[cn]["draws_drv"]])) / (1 + NPERM))
            drv_c.append((ad, pd_))

            r_a = rankdata(np.abs(cons))
            aa = V142.auc_rank(r_a, zhu[cn]["y_arce"])
            pa_ = float((1 + np.sum([V142.auc_rank(r_a, yb) >= aa for yb in zhu[cn]["draws_arce"]])) / (1 + NPERM))
            arce_c.append((aa, pa_))

            # Positive controls
            for pn, (wA, wB) in pc_pairs.items():
                pc_acc[pn].append(float(spearmanr(Ab @ wA, Ab @ wB).statistic))

        scan[f"B{B}"] = {
            "B": B,
            "K2_mean3": round(float(np.mean(k2_c)), 4),
            "K5_mean3": round(float(np.mean(k5_c)), 4),
            "LOCO_mix_mean3": round(float(np.mean(loco11_c)), 4),
            "LOCO_unif_mean3": round(float(np.mean(loco8_c)), 4),
            "Driver_30g_mean3": round(float(np.mean([x[0] for x in drv_c])), 4),
            "Driver_30g_n_sig": int(sum(x[1] < 0.05 for x in drv_c)),
            "Arce_108g_mean3": round(float(np.mean([x[0] for x in arce_c])), 4),
            "Arce_108g_n_sig": int(sum(x[1] < 0.05 for x in arce_c)),
            "pos_controls_mean3": {pn: round(float(np.mean(vs)), 4) for pn, vs in pc_acc.items()},
        }
        print(f"B={B}: K2={scan[f'B{B}']['K2_mean3']}, K5={scan[f'B{B}']['K5_mean3']}, "
              f"LOCO11={scan[f'B{B}']['LOCO_mix_mean3']}, LOCO8={scan[f'B{B}']['LOCO_unif_mean3']}", flush=True)

    # Part 2: Paired H_B (B=25) - H_1 (B=1) uncertainty
    d_loco11_mean3 = (per_cohort_loco_mix[25] - per_cohort_loco_mix[1]).mean(axis=0)
    d_loco8_mean3 = (per_cohort_loco_unif[25] - per_cohort_loco_unif[1]).mean(axis=0)
    d_k5_mean3 = (per_split_k5[25] - per_split_k5[1]).mean(axis=0)
    hb_vs_h1 = {
        "LOCO_mix_11c_mean3": paired_vec_ci(d_loco11_mean3, rng),
        "LOCO_unif_8c_mean3": paired_vec_ci(d_loco8_mean3, rng),
        "K5_100splits_mean3": paired_vec_ci(d_k5_mean3, rng),
        "LOCO_mix_by_cond": {
            cn: paired_vec_ci(per_cohort_loco_mix[25][ci] - per_cohort_loco_mix[1][ci], rng)
            for ci, cn in enumerate(V.C.CONDS)
        },
        "cohorts_11_order": [str(x) for x in names_11],
    }

    # --- Part 3: Standardized slope beta_std vs t-stat across all 8 W_unif cohorts ---
    print("=== Part 3: Standardized beta_std vs t-stat across 8 W_unif cohorts ===", flush=True)
    W_t_raw, W_braw_raw, W_bstd_raw = [], [], []
    per_cohort_beta = []
    for cid, cpath, is_cnt, plat in P2.UNIF_COHORTS:
        counts, meta = P2.load_cohort(cpath)
        Y = P2.normalize(counts, is_cnt)
        X_des, xnames, age, _, _, _ = P2.build_design(meta)
        t_mat, b_mat = P2.fit_t(Y, X_des)
        t_age = t_mat[:, 1].astype(np.float64)
        b_age = b_mat[:, 1].astype(np.float64)
        # Standardized regression slope: beta_std = beta_age10 * SD(age10) / SD(Y_g)
        sd_age = float(np.std(age, ddof=1))
        sd_y = np.std(Y, axis=0, ddof=1)
        b_std = np.where(sd_y > 1e-12, b_age * sd_age / np.maximum(sd_y, 1e-12), 0.0)
        b_std = np.nan_to_num(b_std, nan=0.0, posinf=0.0, neginf=0.0)
        t_age = np.nan_to_num(t_age, nan=0.0, posinf=0.0, neginf=0.0)
        b_age = np.nan_to_num(b_age, nan=0.0, posinf=0.0, neginf=0.0)

        W_t_raw.append(t_age)
        W_braw_raw.append(b_age)
        W_bstd_raw.append(b_std)

        u_t = t_age / max(np.linalg.norm(t_age), 1e-12)
        u_bs = b_std / max(np.linalg.norm(b_std), 1e-12)
        u_br = b_age / max(np.linalg.norm(b_age), 1e-12)
        per_cohort_beta.append({
            "cohort": cid, "platform": plat, "n_donors": int(len(meta)),
            "sum_w_tstat": round(float(u_t.sum()), 4),
            "sum_w_beta_std": round(float(u_bs.sum()), 4),
            "sum_w_beta_raw": round(float(u_br.sum()), 4),
            "spearman_t_vs_bstd": round(float(spearmanr(t_age, b_std).statistic), 4),
            "cosine_t_vs_bstd": round(float(np.dot(u_t, u_bs)), 4),
        })

    W_t_raw = np.vstack(W_t_raw)
    W_braw_raw = np.vstack(W_braw_raw)
    W_bstd_raw = np.vstack(W_bstd_raw)

    weight_variants = {}
    for wname, W_raw in [("t_stat", W_t_raw), ("beta_std", W_bstd_raw), ("beta_raw", W_braw_raw)]:
        W0, W1 = c0_c1_rows(W_raw)
        sums = W0.sum(axis=1)
        by_cond = {}
        R0_all, R1_all = [], []
        for ci, cn in enumerate(V.C.CONDS):
            A = zhu[cn]["A"]; At = zhu[cn]["At"]
            S0 = np.column_stack([zscore(A @ W0[k]) for k in range(8)])
            S1 = np.column_stack([zscore(At @ W1[k]) for k in range(8)])
            R0 = V.rho_mat(S0); R1 = V.rho_mat(S1)
            R0_all.append(R0); R1_all.append(R1)
            by_cond[cn] = paired_cohort_boot_diff(R0, R1, rng)
        R0_m3 = np.mean(R0_all, axis=0)
        R1_m3 = np.mean(R1_all, axis=0)
        weight_variants[wname] = {
            "sum_w_min": round(float(sums.min()), 4),
            "sum_w_max": round(float(sums.max()), 4),
            "n_pos": int(np.sum(sums > 0)),
            "n_neg": int(np.sum(sums < 0)),
            "by_cond": by_cond,
            "mean3": paired_cohort_boot_diff(R0_m3, R1_m3, rng),
        }

    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "nboot": NBOOT, "B_grid": B_list},
        "part1_hb_bin_scan": scan,
        "part2_hb_minus_h1_uncertainty": hb_vs_h1,
        "part3_standardized_beta_check": {
            "per_cohort": per_cohort_beta,
            "variants": weight_variants,
        },
        "summary": {
            "hb_minus_h1_loco11_mean3": hb_vs_h1["LOCO_mix_11c_mean3"]["mean_diff"],
            "hb_minus_h1_loco11_ci95": hb_vs_h1["LOCO_mix_11c_mean3"]["boot_ci95"],
            "hb_minus_h1_loco11_p1": hb_vs_h1["LOCO_mix_11c_mean3"]["exact_sign_p1"],
            "hb_minus_h1_k5_mean3": hb_vs_h1["K5_100splits_mean3"]["mean_diff"],
            "hb_minus_h1_k5_ci95": hb_vs_h1["K5_100splits_mean3"]["boot_ci95"],
            "beta_std_sum_w_range": [weight_variants["beta_std"]["sum_w_min"], weight_variants["beta_std"]["sum_w_max"]],
            "beta_std_n_pos_neg": [weight_variants["beta_std"]["n_pos"], weight_variants["beta_std"]["n_neg"]],
            "beta_std_mean3_C0_to_C1": [weight_variants["beta_std"]["mean3"]["C0_mean"], weight_variants["beta_std"]["mean3"]["C1_mean"]],
            "beta_std_mean3_diff_ci95": weight_variants["beta_std"]["mean3"]["boot_ci95"],
            "elapsed_sec": round(time.time() - t0, 1),
        },
    }
    V.save_json(OUT, out)
    print("V15-4 DONE", json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
