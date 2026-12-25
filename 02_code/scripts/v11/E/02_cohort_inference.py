"""E1 (T12-new): exact cohort-level inference on Zhu 3 conditions under C0, C1, C0+P, C1+P_perp.

4x4 cohort-centroid Spearman matrix (rank z-score within cohort, equal-weight centroid), exact enumeration of the
4^4 = 256 with-replacement cohort draws (cross-identity pairs), all leave-one-cohort (4) and leave-two-cohort (6)
subsets, and a 10,000-draw unbiased cross-cohort cluster bootstrap. Unit test on a zero-between truth simulation.
Output: 04_results/tables/v11/E/screen_v11_E_cohort.json
"""
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)

sym, z = C.load_axis()
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W = {"C0": W0, "C1": W1, "C0_P": C.strict_proj_apply(Bv2, W0), "C1_Pperp": C.strict_proj_apply_perp(Bv2, W1)}
X, M = C.load_screen()
COH = C.COHORT_ID
SIG_OF = C.SIG_OF_COHORT


def centroid_matrix(S):
    R = np.stack([rankdata(S[:, i]) for i in range(6)], 1).astype(float)
    R = (R - R.mean(0)) / R.std(0)
    cents = np.stack([R[:, SIG_OF[c]].mean(1) for c in range(4)], 1)
    return C.rho_mat(cents)


def exact_draws(M4, nboot=10000):
    vals = []
    n_single = 0
    for cs in product(range(4), repeat=4):
        if len(set(cs)) < 2:
            n_single += 1
            continue
        v = [M4[cs[a], cs[b]] for a in range(4) for b in range(a + 1, 4) if cs[a] != cs[b]]
        vals.append(np.mean(v))
    vals = np.array(vals)
    bs = np.empty(nboot)
    for k in range(nboot):
        cs = rng.integers(0, 4, 4)
        if len(set(cs.tolist())) < 2:
            bs[k] = np.nan
            continue
        bs[k] = np.mean([M4[cs[a], cs[b]] for a in range(4) for b in range(a + 1, 4) if cs[a] != cs[b]])
    bs = bs[~np.isnan(bs)]
    off = [M4[a, b] for a in range(4) for b in range(a + 1, 4)]
    loo = {}
    for drop in range(4):
        keep = [c for c in range(4) if c != drop]
        loo[C.COHORTS[drop]] = round(float(np.mean([M4[keep[a], keep[b]] for a in range(3) for b in range(a + 1, 3)])), 4)
    l2 = {}
    for a in range(4):
        for b in range(a + 1, 4):
            l2[f"{C.COHORTS[a]}|{C.COHORTS[b]}"] = round(float(M4[a, b]), 4)
    return dict(centroid_pairs=[round(float(x), 4) for x in off], centroid_mean=round(float(np.mean(off)), 4),
                centroid_median=round(float(np.median(off)), 4), centroid_min=round(float(np.min(off)), 4),
                centroid_max=round(float(np.max(off)), 4),
                leave_one_cohort=loo, loo_range=[min(loo.values()), max(loo.values())],
                leave_two_cohort=l2,
                exact_draws=dict(mean=round(float(vals.mean()), 4), sd=round(float(vals.std(ddof=1)), 4),
                                 q025=round(float(np.quantile(vals, 0.025)), 4), q975=round(float(np.quantile(vals, 0.975)), 4),
                                 p_single_cohort=round(n_single / 256.0, 4)),
                unbiased_bootstrap=dict(mean=round(float(bs.mean()), 4), sd=round(float(bs.std()), 4),
                                        ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                                        single_cohort_fraction=round(1 - len(bs) / nboot, 5)))


out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    entry = {}
    for vn, Wv in W.items():
        S = A @ Wv.T
        R = C.rho_mat(S)
        M4 = centroid_matrix(S)
        d = exact_draws(M4)
        d["mat4"] = [[round(float(x), 4) for x in row] for row in M4]
        d["between12_pairs"] = round(float(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS])), 4)
        d["within3_pairs"] = round(float(np.mean([R[i, j] for i, j in C.WITHIN_PAIRS])), 4)
        d["mean15"] = round(float(R[C.IU].mean()), 4)
        entry[vn] = d
        print(cn, vn, "centroid_mean", d["centroid_mean"], "exact mean", d["exact_draws"]["mean"],
              "CI", d["exact_draws"]["q025"], d["exact_draws"]["q975"], "loo range", d["loo_range"], flush=True)
    out["conditions"][cn] = entry

# unit test: zero-between truth simulation, new estimator mean ~ 0
Sigma = np.full((6, 6), 0.0); np.fill_diagonal(Sigma, 1.0)
for i, j in C.WITHIN_PAIRS:
    Sigma[i, j] = Sigma[j, i] = 0.65
L = np.linalg.cholesky(Sigma)
means = []
for r in range(40):
    Y = rng.standard_normal((1000, 6)) @ L.T
    S = np.stack([rankdata(Y[:, i]) for i in range(6)], 1).astype(float)
    M4 = centroid_matrix(S)
    vals = [np.mean([M4[cs[a], cs[b]] for a in range(4) for b in range(a + 1, 4) if cs[a] != cs[b]])
            for cs in product(range(4), repeat=4) if len(set(cs)) >= 2]
    means.append(np.mean(vals))
unit = dict(mean_est=round(float(np.mean(means)), 4), abs_mean=round(float(abs(np.mean(means))), 4), pass_lt_0_01=bool(abs(np.mean(means)) < 0.01))

res = dict(meta=C.meta_block("02_code/scripts/v11/E/02_cohort_inference.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="E1 exact cohort-level inference"), conditions=out["conditions"],
           unit_test_zero_between=unit)
C.save_json(C.OUT11 / "E" / "screen_v11_E_cohort.json", res)
print("unit", unit, "done", time.time() - t0)
