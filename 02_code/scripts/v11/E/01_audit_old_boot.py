"""E0 (T12-audit): quantify bias of the v10 cohort_bootstrap (72_source_level.py) on synthetic data with known truth.

Truth: 4 cohorts of sizes [1,1,3,1] (signatures 2,3,5 = SoundLife), true within-cohort correlation 0.65,
true between-cohort correlation 0.00.
  old  : verbatim v10 logic on the 6x6 signature correlation matrix (counts all i!=j pairs among resampled
         copies, so within-cohort pairs leak into the "between" estimate).
  new  : unbiased cohort-level estimator on the 4x4 cohort-centroid correlation matrix M4 (rank z-score within
         signature, equal-weight centroid per cohort, cross-identity pairs only in the 4^4 with-replacement draws).
  new2 : signature-level cross-cohort pairs only (mean of M[i,j] over i<j with COH[i] != COH[j]) = observed between12.
Also exact enumeration of the 256 draws on M4 and unit test on zero-between truth (|mean new| < 0.01).
Output: 04_results/tables/v11/E/screen_v11_E_bootaudit.json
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
COH = C.COHORT_ID  # [0,1,2,2,3,2]
SIG_OF = C.SIG_OF_COHORT  # cohort -> signature indices


def old_cohort_bootstrap(M, n_boot=2000, rng_=None):
    """Verbatim logic of 72_source_level.py::cohort_bootstrap."""
    members = {c: [i for i in range(6) if COH[i] == c] for c in range(4)}
    vals = np.empty(n_boot)
    for b in range(n_boot):
        cs = rng_.integers(0, 4, 4)
        ids = []
        for k, c in enumerate(cs):
            ids += [(i, k) for i in members[int(c)]]
        v = [M[i, j] for a, (i, ka) in enumerate(ids) for (j, kb) in ids[a + 1:] if i != j]
        vals[b] = np.mean(v) if v else np.nan
    return vals[~np.isnan(vals)]


def new_cohort_bootstrap(M4, n_boot=2000, rng_=None):
    """Cross-identity pairs of the 4x4 cohort-centroid matrix in with-replacement cohort draws."""
    vals = np.empty(n_boot)
    n_single = 0
    for b in range(n_boot):
        cs = rng_.integers(0, 4, 4)
        if len(set(cs.tolist())) < 2:
            vals[b] = np.nan; n_single += 1
            continue
        v = [M4[cs[a], cs[b_]] for a in range(4) for b_ in range(a + 1, 4) if cs[a] != cs[b_]]
        vals[b] = np.mean(v)
    return vals[~np.isnan(vals)], n_single / n_boot


def exact_enum(M4):
    vals = []
    n_single = 0
    for cs in product(range(4), repeat=4):
        if len(set(cs)) < 2:
            n_single += 1
            continue
        v = [M4[cs[a], cs[b_]] for a in range(4) for b_ in range(a + 1, 4) if cs[a] != cs[b_]]
        vals.append(np.mean(v))
    vals = np.array(vals)
    return dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
                q025=float(np.quantile(vals, 0.025)), q975=float(np.quantile(vals, 0.975)),
                p_single_cohort=n_single / 256.0, n_draws=int(len(vals)))


def centroid_mat(Y):
    S = np.stack([rankdata(Y[:, i]) for i in range(6)], 1).astype(float)
    S = (S - S.mean(0)) / S.std(0)
    cents = np.stack([S[:, SIG_OF[c]].mean(1) for c in range(4)], 1)
    return np.corrcoef(cents.T)


# correlation matrix: within 0.65 (pairs (2,3),(2,5),(3,5)), between 0
Sigma = np.full((6, 6), 0.0); np.fill_diagonal(Sigma, 1.0)
for i, j in C.WITHIN_PAIRS:
    Sigma[i, j] = Sigma[j, i] = 0.65
L = np.linalg.cholesky(Sigma)

NREP = 200
N_T = 2000
old_means, new_means, new2_means = [], [], []
old_ci_cov, new_ci_cov, old_ci_width, new_ci_width = [], [], [], []
old_nan_frac, new_single_frac = [], []
for r in range(NREP):
    Y = rng.standard_normal((N_T, 6)) @ L.T
    R = np.stack([rankdata(Y[:, i]) for i in range(6)], 1)
    M = np.corrcoef(R.T)
    M4 = centroid_mat(Y)
    ob = old_cohort_bootstrap(M, 2000, rng)
    nb, sf = new_cohort_bootstrap(M4, 2000, rng)
    new2_means.append(np.mean([M[i, j] for i in range(6) for j in range(i + 1, 6) if COH[i] != COH[j]]))
    old_means.append(ob.mean()); new_means.append(nb.mean())
    old_ci_cov.append(np.percentile(ob, 2.5) <= 0.0 <= np.percentile(ob, 97.5))
    new_ci_cov.append(np.percentile(nb, 2.5) <= 0.0 <= np.percentile(nb, 97.5))
    old_nan_frac.append(1 - len(ob) / 2000.0); new_single_frac.append(sf)
    old_ci_width.append(np.percentile(ob, 97.5) - np.percentile(ob, 2.5))
    new_ci_width.append(np.percentile(nb, 97.5) - np.percentile(nb, 2.5))
    if r == 0:
        ex = exact_enum(M4)

old_means = np.array(old_means); new_means = np.array(new_means); new2_means = np.array(new2_means)
unit_test_pass = bool(abs(new_means.mean()) < 0.01 and abs(new2_means.mean()) < 0.01)

res = dict(
    meta=C.meta_block("02_code/scripts/v11/E/01_audit_old_boot.py", [C.D / "arrays.npz"], SEED, t0,
                      note="synthetic audit of v10 cohort_bootstrap; n_rep=%d n_targets=%d" % (NREP, N_T)),
    truth=dict(within=0.65, between=0.0, cohort_sizes=[1, 1, 3, 1]),
    old=dict(mean_est=round(float(old_means.mean()), 4), bias=round(float(old_means.mean()), 4),
             sd_across_reps=round(float(old_means.std()), 4),
             ci_coverage_of_zero=round(float(np.mean(old_ci_cov)), 3),
             mean_ci_width=round(float(np.mean(old_ci_width)), 4),
             nan_drop_fraction=round(float(np.mean(old_nan_frac)), 5)),
    new=dict(mean_est=round(float(new_means.mean()), 4), bias=round(float(new_means.mean()), 4),
             sd_across_reps=round(float(new_means.std()), 4),
             ci_coverage_of_zero=round(float(np.mean(new_ci_cov)), 3),
             mean_ci_width=round(float(np.mean(new_ci_width)), 4),
             single_cohort_draw_fraction=round(float(np.mean(new_single_frac)), 5)),
    new2_signature_cross_cohort=dict(mean_est=round(float(new2_means.mean()), 4),
                                     sd_across_reps=round(float(new2_means.std()), 4)),
    exact_enumeration_example_rep0=ex,
    unit_test_new_bias_lt_0_01=unit_test_pass,
)
C.save_json(C.OUT11 / "E" / "screen_v11_E_bootaudit.json", res)
print("old", res["old"], "\nnew", res["new"], "\nnew2", res["new2_signature_cross_cohort"],
      "\nexact", ex, "\nunit pass", unit_test_pass)
print("done", time.time() - t0)
