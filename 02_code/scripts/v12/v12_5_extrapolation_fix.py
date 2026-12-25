#!/usr/bin/env python3
"""V12-5 fix: fair pure-projection soft-shrink operator on G_A applied to unseen G_B cohorts.
Uses the exact same RNG split sequence as v12_5_extrapolation.py (one rng, 100 permutations per condition)."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = V.V12 / "v12_5_extrapolation_fix.json"
SEED = V.SEED
NREP = 100


def mean_pair_spearman(S):
    K = S.shape[1]
    if K < 2: return None
    vals = []
    for i in range(K):
        for j in range(i + 1, K):
            vals.append(float(spearmanr(S[:, i], S[:, j]).statistic))
    return float(np.mean(vals))


def summ(vals):
    a = np.asarray(vals, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return dict(mean=None, sd=None, ci95=[None, None], min=None, max=None)
    return dict(mean=round(float(a.mean()), 4), sd=round(float(a.std(ddof=1)), 4),
                ci95=[round(float(np.quantile(a, .025)), 4), round(float(np.quantile(a, .975)), 4)],
                min=round(float(a.min()), 4), max=round(float(a.max()), 4))


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    z, audit = V.load_v12()
    order = audit["mix_order"]; K = len(order)
    W0, W1, _, _ = V.get_weights(z, "mix")
    X, M = V.C.load_screen()
    out = {"meta": dict(seed=SEED, nrep=NREP, K=K, elapsed_sec=0), "conditions": {}}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        rec = {m: [] for m in ["soft_proj_alpha1", "ridge_gd_zero_lam"]}
        for rep in range(NREP):
            perm = rng.permutation(K)
            nA = K // 2
            ga = perm[:nA]; gb = perm[nA:]
            WA = W1[ga]; WB = W1[gb]
            truthB = A @ WB.T
            # pure projection onto multi-module basis of G_A (alpha=1.0, no test-signature retention)
            Q = V.q_from_basis(V.multi_basis_from_signatures(WA, 200))
            Wt = np.stack([V.shrink_vec(w, Q, 1.0) for w in WB])
            St = A @ Wt.T
            rec["soft_proj_alpha1"].append(dict(
                pred_vs_truth=float(np.mean([spearmanr(St[:, j], truthB[:, j]).statistic for j in range(len(gb))])),
                gb_cross_consistency=mean_pair_spearman(St)))
            # GD operator: count zero-lambda degeneracy explicitly
            apply, pm = V.ridge_operator(WA, mode="gd", A=A)
            Wt_gd = apply(WB)
            norms = np.linalg.norm(Wt_gd, axis=1)
            degenerate = bool(np.all(norms < 1e-8))
            if degenerate:
                rec["ridge_gd_zero_lam"].append(dict(pred_vs_truth=np.nan, gb_cross_consistency=np.nan,
                                                     r=int(pm["r"]), sigma_noise2=float(pm["sigma_noise2"]),
                                                     degenerate=1.0))
            else:
                St = A @ Wt_gd.T
                rec["ridge_gd_zero_lam"].append(dict(
                    pred_vs_truth=float(np.mean([spearmanr(St[:, j], truthB[:, j]).statistic for j in range(len(gb))])),
                    gb_cross_consistency=mean_pair_spearman(St),
                    r=int(pm["r"]), sigma_noise2=float(pm["sigma_noise2"]), degenerate=0.0))
        cond = {}
        for nm, rows in rec.items():
            cond[nm] = dict(
                pred_vs_truth=summ([r["pred_vs_truth"] for r in rows]),
                gb_cross_consistency=summ([r["gb_cross_consistency"] for r in rows]),
                extra={k: summ([r[k] for r in rows]) for k in rows[0] if k not in ("pred_vs_truth", "gb_cross_consistency")})
        out["conditions"][cn] = cond
        print(cn, "soft_proj pred", cond["soft_proj_alpha1"]["pred_vs_truth"]["mean"],
              "cons", cond["soft_proj_alpha1"]["gb_cross_consistency"]["mean"],
              "gd degen frac", cond["ridge_gd_zero_lam"]["extra"]["degenerate"]["mean"], flush=True)
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("DONE", out["meta"], flush=True)

if __name__ == "__main__":
    main()
