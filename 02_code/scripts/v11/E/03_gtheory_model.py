"""E2 (T70): generalisability-theory variance components for the nested design target x cohort x signature.

Y_{t,c,s} = mu + u_t + v_{t,c} + e_{t,c,s}, signature nested in cohort (cohort sizes 1,1,3,1).
Rank-standardised scores (z-scored ranks per column). Henderson Method-3 / ANOVA moments:
  sigma2_E  = MS_E
  sigma2_TC = (MS_TC - MS_E) / k_TC,  k_TC = (S_tot - sum n_c^2 / S_tot) / (C - 1)
  sigma2_T  = MS_T / S_tot - (sum n_c^2 / S_tot^2) sigma2_TC - sigma2_E / S_tot
with jackknife over cohorts, target-bootstrap SE (200 draws), REML cross-check (statsmodels MixedLM, 2000-target subset),
identity checks (sigma2_T ~ rho_between, sigma2_T + sigma2_TC ~ rho_within) and the D-study curve
E rho^2(K_c) = sigma2_T / (sigma2_T + (sigma2_TC + sigma2_E)/K_c).
Variants: C0, C1, C1+P_perp; conditions Rest / Stim8hr / Stim48hr.
Output: 04_results/tables/v11/E/screen_v11_E_gtheory.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)
NC = np.array([1, 1, 3, 1])
SIG_OF = [0, 1, 2, 2, 3, 2]
KGRID = [1, 2, 4, 6, 8, 10, 15, 20]
NBOOT = 200
NREML = 2000


def rank_std(S):
    n = S.shape[0]
    Z = np.empty_like(S, dtype=float)
    sd = np.sqrt((n ** 2 - 1) / 12.0)
    for j in range(S.shape[1]):
        Z[:, j] = (rankdata(S[:, j]) - (n + 1) / 2.0) / sd
    return Z


def mom(Z, sig_of=None, nc=None):
    """Moment estimates of (sigma2_T, sigma2_TC, sigma2_E) for a design sig_of / nc."""
    sig_of = SIG_OF if sig_of is None else sig_of
    nc = NC if nc is None else np.asarray(nc)
    n = Z.shape[0]
    S_tot = Z.shape[1]
    Cc = len(nc)
    ybar_t = Z.mean(1)
    grand = Z.mean()
    SS_T = S_tot * np.sum((ybar_t - grand) ** 2)
    MS_T = SS_T / (n - 1)
    # cohort means per target
    SS_TC = 0.0
    SS_E = 0.0
    for c in range(Cc):
        cols = [j for j in range(S_tot) if sig_of[j] == c]
        if not cols:
            continue
        blk = Z[:, cols]
        ybar_tc = blk.mean(1)
        SS_TC += nc[c] * np.sum((ybar_tc - ybar_t) ** 2)
        SS_E += np.sum((blk - ybar_tc[:, None]) ** 2)
    df_TC = n * (Cc - 1)
    df_E = n * (S_tot - Cc)
    MS_TC = SS_TC / df_TC
    MS_E = SS_E / df_E
    k_TC = (S_tot - np.sum(nc ** 2) / S_tot) / (Cc - 1)
    s2_E = MS_E
    s2_TC = (MS_TC - MS_E) / k_TC
    s2_T = MS_T / S_tot - (np.sum(nc ** 2) / S_tot ** 2) * s2_TC - s2_E / S_tot
    return float(s2_T), float(s2_TC), float(s2_E)


def dstudy(s2_T, s2_TC, s2_E):
    c = s2_TC + s2_E
    curve = {str(k): round(float(s2_T / (s2_T + c / k)), 4) for k in KGRID}
    def kstar(target):
        if s2_T <= 0:
            return None
        k = c * (target / (1 - target)) / s2_T
        return int(np.ceil(k - 1e-9))
    return dict(curve=curve, k_for_050=kstar(0.50), k_for_070=kstar(0.70),
                k_continuous_050=round(float(c * 1.0 / s2_T), 3) if s2_T > 0 else None,
                k_continuous_070=round(float(c * (0.7 / 0.3) / s2_T), 3) if s2_T > 0 else None)


sym, z = C.load_axis()
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W = {"C0": W0, "C1": W1, "C1_Pperp": C.strict_proj_apply_perp(Bv2, W1)}
X, M = C.load_screen()

out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    entry = {}
    for vn, Wv in W.items():
        S = A @ Wv.T
        Z = rank_std(S)
        R = C.rho_mat(S)
        rb = float(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS]))
        rw = float(np.mean([R[i, j] for i, j in C.WITHIN_PAIRS]))
        s2T, s2TC, s2E = mom(Z)
        tot = s2T + s2TC + s2E
        # jackknife over cohorts
        jk = []
        for drop in range(4):
            keep = [c for c in range(4) if c != drop]
            cols = [j for j in range(6) if SIG_OF[j] in keep]
            remap = {c: k for k, c in enumerate(keep)}
            sig_of = [remap[SIG_OF[j]] for j in cols]
            nc = [NC[c] for c in keep]
            jk.append(mom(Z[:, cols], sig_of, nc))
        jk = np.array(jk)
        # target bootstrap SE
        boot = np.empty((NBOOT, 3))
        for b in range(NBOOT):
            ix = rng.integers(0, n, n)
            boot[b] = mom(Z[ix])
        entry[vn] = dict(
            sigma2_T=round(s2T, 4), sigma2_TC=round(s2TC, 4), sigma2_E=round(s2E, 4),
            total=round(tot, 4), shares=dict(T=round(s2T / tot, 4), TC=round(s2TC / tot, 4), E=round(s2E / tot, 4)),
            jackknife_T=[round(float(x), 4) for x in jk[:, 0]],
            jackknife_TC=[round(float(x), 4) for x in jk[:, 1]],
            jackknife_E=[round(float(x), 4) for x in jk[:, 2]],
            jackknife_range_T=[round(float(jk[:, 0].min()), 4), round(float(jk[:, 0].max()), 4)],
            boot_se=[round(float(x), 4) for x in boot.std(0)],
            rho_between=round(rb, 4), rho_within=round(rw, 4),
            identity_diff_T=round(s2T - rb, 4), identity_diff_sum=round(s2T + s2TC - rw, 4),
            dstudy=dstudy(s2T, s2TC, s2E))
        print(cn, vn, "s2", round(s2T, 4), round(s2TC, 4), round(s2E, 4), "tot", round(tot, 4),
              "rb", round(rb, 4), "rw", round(rw, 4), "K*0.5", entry[vn]["dstudy"]["k_for_050"],
              "K*0.7", entry[vn]["dstudy"]["k_for_070"], flush=True)
        # REML cross-check on a random subset (once per condition, C1 only)
        if vn == "C1":
            try:
                import statsmodels.formula.api as smf
                ix = rng.choice(n, size=min(NREML, n), replace=False)
                Zs = Z[ix]
                df = pd.DataFrame(dict(y=Zs.ravel(), target=np.repeat(np.arange(len(ix)), 6),
                                       tc=np.tile(np.array(SIG_OF), len(ix)),
                                       cohort=np.tile(np.array(SIG_OF), len(ix))))
                df["tc"] = df["target"].astype(str) + "_" + df["tc"].astype(str)
                md = smf.mixedlm("y ~ 1", df, groups=df["target"], vc_formula={"tc": "0 + C(tc)"})
                fit = md.fit(reml=True, method="lbfgs")
                reml = dict(sigma2_T=round(float(fit.cov_re.iloc[0, 0]), 4),
                            sigma2_TC=round(float(fit.vcomp[0]), 4),
                            sigma2_E=round(float(fit.scale), 4), converged=bool(fit.converged),
                            n_targets=int(len(ix)))
            except Exception as e:
                reml = dict(error=str(e)[:300])
            entry[vn]["reml_check"] = reml
            print(cn, "REML", reml, flush=True)
    out["conditions"][cn] = entry

res = dict(meta=C.meta_block("02_code/scripts/v11/E/03_gtheory_model.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="E2 G-theory nested variance components; nboot=%d" % NBOOT),
           design=dict(cohort_sizes=NC.tolist(), sig_of=SIG_OF, k_grid=KGRID), conditions=out["conditions"])
C.save_json(C.OUT11 / "E" / "screen_v11_E_gtheory.json", res)
print("done", time.time() - t0)
