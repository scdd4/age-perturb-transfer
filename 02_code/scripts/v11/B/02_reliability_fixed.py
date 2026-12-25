"""B2 (T11): fold-level reliability with unbiased arithmetic fold mean first, outer Fisher-z second (J_Fisher fix).

For 24 target folds: per-fold arithmetic mean over the 15 pairs rho_bar_f (and between12 mean);
  J_bar = mean_f rho_bar_f, SE = sd(rho_bar_f)/sqrt(24)
  J_outer = tanh(mean_f arctanh(rho_bar_f)), delta-method SE
compared with 1000-draw target bootstrap CI; assert |J_bar - rho_obs| < 0.005 and J_bar inside CI.
Variants: C0 raw, C1 raw, C0+P, C1+P, C1+P_perp; 3 conditions.
Output: 04_results/tables/v11/B/screen_v11_B_rel.json
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)
SPLITS = 24
NBOOT = 1000

sym, z = C.load_axis()
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W = {"C0_raw": W0, "C1_raw": W1, "C0_P": C.strict_proj_apply(Bv2, W0), "C1_P": C.strict_proj_apply(Bv2, W1),
     "C1_Pperp": C.strict_proj_apply_perp(Bv2, W1)}
X, M = C.load_screen()

out = {"conditions": {}}
all_pass = True
for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    entry = {}
    for vn, Wv in W.items():
        S = A @ Wv.T
        R = C.rho_mat(S)
        obs = float(R[C.IU].mean())
        obs_b = float(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS]))
        perm = rng.permutation(n)
        folds = np.array_split(perm, SPLITS)
        pf, pbf = [], []
        for f in folds:
            Rf = C.rho_mat(S[f])
            pf.append(float(Rf[C.IU].mean()))
            pbf.append(float(np.mean([Rf[i, j] for i, j in C.BETWEEN_PAIRS])))
        pf = np.array(pf); pbf = np.array(pbf)
        J_bar = float(pf.mean()); se = float(pf.std(ddof=1) / np.sqrt(SPLITS))
        zf = np.arctanh(np.clip(pf, -0.999, 0.999))
        J_outer = float(np.tanh(zf.mean()))
        se_outer = float((1 - J_outer ** 2) * zf.std(ddof=1) / np.sqrt(SPLITS))
        Jb_bar = float(pbf.mean()); seb = float(pbf.std(ddof=1) / np.sqrt(SPLITS))
        # bootstrap over targets
        Rb = np.empty(NBOOT)
        for b in range(NBOOT):
            ix = rng.integers(0, n, n)
            Rb[b] = C.rho_mat(S[ix])[C.IU].mean()
        ci95 = [float(np.percentile(Rb, 2.5)), float(np.percentile(Rb, 97.5))]
        ok = bool(abs(J_bar - obs) < 0.005 and ci95[0] < J_bar < ci95[1])
        all_pass = all_pass and ok
        entry[vn] = dict(obs_mean=round(obs, 4), J_bar=round(J_bar, 4), se=round(se, 4),
                         J_outer=round(J_outer, 4), se_outer=round(se_outer, 4),
                         J_between_bar=round(Jb_bar, 4), se_between=round(seb, 4), obs_between=round(obs_b, 4),
                         boot_ci=[round(x, 4) for x in ci95], boot_sd=round(float(Rb.std()), 4),
                         fold_sd=round(float(pf.std(ddof=1)), 4), diff_Jbar_obs=round(J_bar - obs, 5),
                         inside_ci=bool(ci95[0] < J_bar < ci95[1]), pass_assert=ok)
        print(cn, vn, "obs", round(obs, 4), "J_bar", round(J_bar, 4), "se", round(se, 4),
              "J_outer", round(J_outer, 4), "ci", np.round(ci95, 4), "pass", ok, flush=True)
    out["conditions"][cn] = entry

res = dict(meta=C.meta_block("02_code/scripts/v11/B/02_reliability_fixed.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="B2 fixed fold reliability (arithmetic fold mean first)"),
           splits=SPLITS, nboot=NBOOT, conditions=out["conditions"], all_assertions_pass=bool(all_pass))
C.save_json(C.OUT11 / "B" / "screen_v11_B_rel.json", res)
print("all pass", all_pass, "done", time.time() - t0)
