#!/usr/bin/env python3
"""V12-2: empirical learning curve vs G-theory D-study."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = V.V12 / "v12_2_learning_curve.json"
SEED = V.SEED
NDRAW = 500
NBOOT = 1000


def empirical_curve(Sz, grid, rng, ndraw=NDRAW):
    n, K = Sz.shape
    res = {}
    for k in grid:
        if 2 * k > K:
            continue
        vals = np.empty(ndraw)
        for b in range(ndraw):
            idx = rng.choice(K, size=2 * k, replace=False)
            a, bb = idx[:k], idx[k:]
            sa = Sz[:, a].mean(1)
            sb = Sz[:, bb].mean(1)
            vals[b] = float(spearmanr(sa, sb).statistic)
        res[str(k)] = dict(mean=round(float(vals.mean()), 4),
                           q025=round(float(np.quantile(vals, .025)), 4),
                           q975=round(float(np.quantile(vals, .975)), 4),
                           sd=round(float(vals.std()), 4))
    return res


def gtheory_with_boot(S, rng, nboot=NBOOT):
    Z = V.rank_std(S)
    s2T, s2TC, s2E = V.gtheory_mom(Z)
    K = S.shape[1]
    ks = np.empty((nboot, 2)); s2b = np.empty((nboot, 3))
    for b in range(nboot):
        idx = rng.integers(0, K, K)
        s2b[b] = V.gtheory_mom(Z[:, idx])
        k50 = V.kstar(*s2b[b], 0.50); k70 = V.kstar(*s2b[b], 0.70)
        ks[b, 0] = k50 if k50 is not None else np.nan
        ks[b, 1] = k70 if k70 is not None else np.nan
    def ci(v):
        v = v[np.isfinite(v)]
        if len(v) == 0: return [None, None]
        return [int(np.quantile(v, .025)), int(np.quantile(v, .975))]
    return dict(sigma2_T=round(s2T, 4), sigma2_TC=round(s2TC, 4), sigma2_E=round(s2E, 4),
                K50=V.kstar(s2T, s2TC, s2E, 0.50), K70=V.kstar(s2T, s2TC, s2E, 0.70),
                K50_ci=ci(ks[:, 0]), K70_ci=ci(ks[:, 1]),
                sigma2_boot_sd=[round(float(x), 4) for x in s2b.std(0)],
                dstudy={str(k): round(V.dstudy(s2T, s2TC, s2E, k), 4)
                        for k in range(1, max(12, K + 1))})


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    z, audit = V.load_v12()
    X, M = V.C.load_screen()
    out = {"meta": dict(seed=SEED, ndraw=NDRAW, nboot=NBOOT, elapsed_sec=0), "variants": {}}
    for variant, order_key in [("unif", "unif_order"), ("mix", "mix_order")]:
        order = audit[order_key]; K = len(order)
        W0, W1, _, _ = V.get_weights(z, variant)
        grid = [k for k in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20] if 2 * k <= K]
        entry = dict(order=order, K=K, k_grid=grid, conditions={})
        for ci, cn in enumerate(V.C.CONDS):
            A, tn = V.C.cond_matrix(X, M, ci)
            cond = {}
            for mn, W in [("C0", W0), ("C1", W1)]:
                S = A @ W.T
                Sz = np.stack([V.zscore(S[:, j]) for j in range(K)], 1)
                emp = empirical_curve(Sz, grid, rng)
                gt = gtheory_with_boot(S, rng)
                # compare at grid points
                diffs = []
                for k in grid:
                    if str(k) in emp:
                        diffs.append(emp[str(k)]["mean"] - gt["dstudy"].get(str(k), 0.0))
                # empirical K* if reached
                emp_k50 = next((k for k in grid if str(k) in emp and emp[str(k)]["mean"] >= 0.50), None)
                emp_k70 = next((k for k in grid if str(k) in emp and emp[str(k)]["mean"] >= 0.70), None)
                cond[mn] = dict(empirical=emp, gtheory=gt,
                                rmse_emp_vs_theory=round(float(np.sqrt(np.mean(np.square(diffs)))), 4),
                                empirical_K50=emp_k50, empirical_K70=emp_k70)
                print(variant, cn, mn, "K50", gt["K50"], "K70", gt["K70"],
                      "rmse", cond[mn]["rmse_emp_vs_theory"],
                      "emp", {k: v["mean"] for k, v in emp.items()}, flush=True)
            entry["conditions"][cn] = cond
        out["variants"][variant] = entry
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("DONE", out["meta"], flush=True)


if __name__ == "__main__":
    main()
