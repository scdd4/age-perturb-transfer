#!/usr/bin/env python3
"""V12-1: universality of DC-offset and C0 vs C1 across K cohorts."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = V.V12 / "v12_1_universality.json"
SEED = V.SEED
NBOOT = 10000


def mean_pairs(R, pairs):
    return float(np.mean([R[i, j] for i, j in pairs]))


def draw_boot_indices(K, rng, nboot=NBOOT):
    """Draw nboot cohort-level bootstrap index sets, requiring >=2 distinct cohorts."""
    idxs = np.empty((nboot, K), dtype=np.int64)
    for b in range(nboot):
        while True:
            idx = rng.integers(0, K, K)
            if np.any(idx != idx[0]):
                idxs[b] = idx
                break
    return idxs


def boot_mean_vals(R, boot_idxs):
    """Cohort-level bootstrap distribution over off-diagonal distinct pairs (idx[i] != idx[j])."""
    nboot = boot_idxs.shape[0]
    vals = np.empty(nboot, dtype=np.float64)
    for b in range(nboot):
        idx = boot_idxs[b]
        mask = idx[:, None] != idx[None, :]
        vals[b] = R[np.ix_(idx, idx)][mask].mean()
    return vals


def summarize(R, pairs, boot_idxs):
    v = np.array([R[i, j] for i, j in pairs], float)
    bvals = boot_mean_vals(R, boot_idxs)
    ci = [round(float(np.quantile(bvals, 0.025)), 4), round(float(np.quantile(bvals, 0.975)), 4)]
    return dict(n_pairs=int(len(v)), mean=round(float(v.mean()), 4),
                median=round(float(np.median(v)), 4),
                q25=round(float(np.quantile(v, 0.25)), 4),
                q75=round(float(np.quantile(v, 0.75)), 4),
                iqr=round(float(np.quantile(v, 0.75) - np.quantile(v, 0.25)), 4),
                min=round(float(v.min()), 4), max=round(float(v.max()), 4),
                neg_frac=round(float((v < 0).mean()), 4),
                ci95_mean=ci), bvals


def paired_diff_summary(R0, R1, pairs, b0, b1):
    diff = np.array([R1[i, j] - R0[i, j] for i, j in pairs], float)
    bdiff = b1 - b0
    ci_boot = [round(float(np.quantile(bdiff, 0.025)), 4), round(float(np.quantile(bdiff, 0.975)), 4)]
    p_one = float(np.mean(bdiff <= 0.0))
    p_two = float(min(1.0, 2.0 * min(np.mean(bdiff <= 0.0), np.mean(bdiff >= 0.0))))
    return dict(mean=round(float(diff.mean()), 4),
                median=round(float(np.median(diff)), 4),
                q25=round(float(np.quantile(diff, .25)), 4),
                q75=round(float(np.quantile(diff, .75)), 4),
                frac_positive=round(float((diff > 0).mean()), 4),
                pair_q025_q975=[round(float(np.quantile(diff, .025)), 4),
                                round(float(np.quantile(diff, .975)), 4)],
                ci95_mean_boot=ci_boot,
                ci95=ci_boot,
                p_one_sided=round(p_one, 6),
                p_two_sided=round(p_two, 6),
                n_boot_le_zero=int(np.sum(bdiff <= 0.0)))


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    z, audit = V.load_v12()
    X, M = V.C.load_screen()
    out = {"meta": dict(seed=SEED, nboot=NBOOT,
                        bootstrap_method="paired_cohort_distinct_pairs_no_self",
                        elapsed_sec=0), "variants": {}}
    for variant, order_key in [("unif", "unif_order"), ("mix", "mix_order")]:
        order = audit[order_key]
        W0, W1, Wb0, Wb1 = V.get_weights(z, variant)
        K = len(order)
        pairs = V.pair_indices(K)
        boot_idxs = draw_boot_indices(K, rng, NBOOT)
        # sum_w distribution
        def sw(W):
            s = W.sum(1)
            return dict(per_cohort={order[i]: round(float(s[i]), 4) for i in range(K)},
                        min=round(float(s.min()), 4), max=round(float(s.max()), 4),
                        range=round(float(s.max() - s.min()), 4),
                        iqr=round(float(np.quantile(s, .75) - np.quantile(s, .25)), 4),
                        pos_share_mean=round(float((W > 0).mean()), 4))
        entry = dict(order=order, K=K, n_pairs=len(pairs),
                     sum_w_C0=sw(W0), sum_w_C1=sw(W1), conditions={})
        # strata definitions
        plat = [V.PLATFORM_GROUP.get(k, "other") for k in order]
        anc = [V.ANCESTRY.get(k, "Mixed") for k in order]
        within_scrna = [(i, j) for i, j in pairs if plat[i] == "scRNA-seq" and plat[j] == "scRNA-seq"]
        within_bulk = [(i, j) for i, j in pairs if plat[i] != "scRNA-seq" and plat[j] != "scRNA-seq"]
        cross_plat = [(i, j) for i, j in pairs if (plat[i] == "scRNA-seq") != (plat[j] == "scRNA-seq")]
        anc_groups = {}
        for g in ["European", "Asian", "Mixed"]:
            anc_groups[g] = [(i, j) for i, j in pairs if anc[i] == g and anc[j] == g]
        same_anc = [(i, j) for i, j in pairs if anc[i] == anc[j]]
        diff_anc = [(i, j) for i, j in pairs if anc[i] != anc[j]]
        entry["strata_defs"] = dict(platform=dict(zip(order, plat)), ancestry=dict(zip(order, anc)),
                                    n_within_scrna=len(within_scrna), n_within_bulk=len(within_bulk),
                                    n_cross_platform=len(cross_plat),
                                    n_same_ancestry=len(same_anc), n_diff_ancestry=len(diff_anc))
        R0_list, R1_list = [], []
        for ci, cn in enumerate(V.C.CONDS):
            A, tn = V.C.cond_matrix(X, M, ci)
            n = A.shape[0]
            row_mean = A.mean(1)
            R0 = V.rho_mat(A @ W0.T)
            R1 = V.rho_mat(A @ W1.T)
            R0_list.append(R0); R1_list.append(R1)
            c0_sum, b0 = summarize(R0, pairs, boot_idxs)
            c1_sum, b1 = summarize(R1, pairs, boot_idxs)
            cond = dict(n_targets=int(n), C0=c0_sum, C1=c1_sum)
            # paired difference C1-C0 across cohorts (paired bootstrap) & pairs
            cond["C1_minus_C0"] = paired_diff_summary(R0, R1, pairs, b0, b1)
            # row mean confounding
            rm = {}
            for nm, W in [("C0", W0), ("C1", W1)]:
                S = A @ W.T
                vals = [abs(float(spearmanr(S[:, j], row_mean).statistic)) for j in range(K)]
                rm[nm] = dict(mean_abs=round(float(np.mean(vals)), 4),
                              median_abs=round(float(np.median(vals)), 4),
                              per_cohort={order[j]: round(vals[j], 4) for j in range(K)})
            cond["abs_rho_row_mean"] = rm
            # strata
            strata = {}
            for nm, pairs_s in [("platform_within_scrna", within_scrna),
                                ("platform_within_bulk_array", within_bulk),
                                ("platform_cross", cross_plat),
                                ("ancestry_same", same_anc), ("ancestry_different", diff_anc)]:
                if len(pairs_s) == 0:
                    strata[nm] = None
                    continue
                strata[nm] = dict(n_pairs=len(pairs_s),
                                  C0_mean=round(float(np.mean([R0[i, j] for i, j in pairs_s])), 4),
                                  C1_mean=round(float(np.mean([R1[i, j] for i, j in pairs_s])), 4))
            for g, pairs_g in anc_groups.items():
                if len(pairs_g) == 0:
                    strata[f"ancestry_within_{g}"] = None
                else:
                    strata[f"ancestry_within_{g}"] = dict(
                        n_pairs=len(pairs_g),
                        C0_mean=round(float(np.mean([R0[i, j] for i, j in pairs_g])), 4),
                        C1_mean=round(float(np.mean([R1[i, j] for i, j in pairs_g])), 4))
            cond["strata"] = strata
            # arcsin closed form
            Ac = A - A.mean(0)
            Cov = (Ac.T @ Ac) / (n - 1)
            arc = {}
            for nm, W, Robs in [("C0", W0, R0), ("C1", W1, R1)]:
                pred = V.arcsin_pred(Cov, W)
                o = np.array([Robs[i, j] for i, j in pairs], float)
                p = np.array([pred[i, j] for i, j in pairs], float)
                arc[nm] = dict(obs_mean=round(float(o.mean()), 4),
                               pred_mean=round(float(p.mean()), 4),
                               corr_obs_pred=round(float(np.corrcoef(o, p)[0, 1]), 4),
                               rmse=round(float(np.sqrt(np.mean((o - p) ** 2))), 4),
                               mae=round(float(np.mean(np.abs(o - p))), 4))
            cond["arcsin"] = arc
            cond["R0_matrix"] = np.round(R0, 4).tolist()
            cond["R1_matrix"] = np.round(R1, 4).tolist()
            entry["conditions"][cn] = cond
            print(variant, cn, "C0 mean", cond["C0"]["mean"], cond["C0"]["ci95_mean"],
                  "C1 mean", cond["C1"]["mean"], cond["C1"]["ci95_mean"],
                  "diff", cond["C1_minus_C0"]["mean"], cond["C1_minus_C0"]["ci95_mean_boot"],
                  "p1", cond["C1_minus_C0"]["p_one_sided"], flush=True)
        # 3-condition mean paired cohort-level bootstrap
        R0_m3 = np.mean(R0_list, axis=0)
        R1_m3 = np.mean(R1_list, axis=0)
        c0_m3, b0_m3 = summarize(R0_m3, pairs, boot_idxs)
        c1_m3, b1_m3 = summarize(R1_m3, pairs, boot_idxs)
        entry["mean3"] = dict(
            C0=c0_m3, C1=c1_m3,
            C1_minus_C0=paired_diff_summary(R0_m3, R1_m3, pairs, b0_m3, b1_m3),
        )
        print(variant, "mean3 C0", c0_m3["mean"], c0_m3["ci95_mean"],
              "C1", c1_m3["mean"], c1_m3["ci95_mean"],
              "diff", entry["mean3"]["C1_minus_C0"]["mean"],
              entry["mean3"]["C1_minus_C0"]["ci95_mean_boot"],
              "p1", entry["mean3"]["C1_minus_C0"]["p_one_sided"], flush=True)
        out["variants"][variant] = entry
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("DONE", out["meta"], flush=True)


if __name__ == "__main__":
    main()
