#!/usr/bin/env python3
"""V12-5: leak-free split-cohort extrapolation audit for M_Ridge_SVD / soft shrinkage."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = V.V12 / "v12_5_extrapolation.json"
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


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    z, audit = V.load_v12()
    order = audit["mix_order"]; K = len(order)
    W0, W1, _, _ = V.get_weights(z, "mix")
    X, M = V.C.load_screen()
    out = {"meta": dict(seed=SEED, nrep=NREP, K=K, elapsed_sec=0), "conditions": {}}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        S_all = A @ W1.T
        rec = {m: [] for m in ["ridge_gd", "ridge_tail", "soft_multi"]}
        base = []
        for rep in range(NREP):
            perm = rng.permutation(K)
            nA = K // 2
            ga = perm[:nA]; gb = perm[nA:]
            WA = W1[ga]; WB = W1[gb]
            truthB = A @ WB.T
            # baselines
            wc1 = np.mean(WA, 0); wc1 /= max(np.linalg.norm(wc1), 1e-12)
            wc0 = np.mean(W0[ga], 0); wc0 /= max(np.linalg.norm(wc0), 1e-12)
            base.append(dict(
                gb_raw_cross_consistency=mean_pair_spearman(truthB),
                ga_c1_cons_pred=float(np.mean([spearmanr(A @ wc1, truthB[:, j]).statistic for j in range(len(gb))])),
                ga_c0_cons_pred=float(np.mean([spearmanr(A @ wc0, truthB[:, j]).statistic for j in range(len(gb))])),
                nA=int(nA), nB=int(len(gb))))
            # ridge operators fit only on G_A
            for mode, nm in [("gd", "ridge_gd"), ("tail", "ridge_tail")]:
                apply, pm = V.ridge_operator(WA, mode=mode, A=A)
                Wt = apply(WB)
                St = A @ Wt.T
                pred = float(np.mean([spearmanr(St[:, j], truthB[:, j]).statistic for j in range(len(gb))]))
                rec[nm].append(dict(pred_vs_truth=pred,
                                    gb_cross_consistency=mean_pair_spearman(St),
                                    r=int(pm["r"]),
                                    sigma_noise2=float(pm["sigma_noise2"])))
            # soft multi-module operator fit only on G_A
            best_a, cvcurve = V.auto_alpha(WA, A)
            Q = V.q_from_basis(V.multi_basis_from_signatures(WA, 200))
            Wt = np.stack([V.shrink_vec(w, Q, best_a) for w in WB])
            St = A @ Wt.T
            rec["soft_multi"].append(dict(pred_vs_truth=float(np.mean([spearmanr(St[:, j], truthB[:, j]).statistic for j in range(len(gb))])),
                                          gb_cross_consistency=mean_pair_spearman(St),
                                          alpha=float(best_a)))
            if (rep + 1) % 20 == 0:
                print(cn, "rep", rep + 1, "elapsed", round(time.time() - t0, 1), flush=True)
        def summ(vals):
            a = np.asarray(vals, float)
            return dict(mean=round(float(a.mean()), 4), sd=round(float(a.std(ddof=1)), 4),
                        ci95=[round(float(np.quantile(a, .025)), 4), round(float(np.quantile(a, .975)), 4)],
                        min=round(float(a.min()), 4), max=round(float(a.max()), 4))
        cond = dict(
            n_targets=int(A.shape[0]),
            baseline=dict(gb_raw_cross_consistency=summ([b["gb_raw_cross_consistency"] for b in base]),
                          ga_c1_cons_pred=summ([b["ga_c1_cons_pred"] for b in base]),
                          ga_c0_cons_pred=summ([b["ga_c0_cons_pred"] for b in base])),
            operators={})
        for nm, rows in rec.items():
            cond["operators"][nm] = dict(
                pred_vs_truth=summ([r["pred_vs_truth"] for r in rows]),
                gb_cross_consistency=summ([r["gb_cross_consistency"] for r in rows]),
                extra={k: summ([r[k] for r in rows]) for k in rows[0] if k not in ("pred_vs_truth", "gb_cross_consistency")})
        out["conditions"][cn] = cond
        print(cn, "baseline", cond["baseline"]["ga_c1_cons_pred"]["mean"],
              "ridge_gd pred", cond["operators"]["ridge_gd"]["pred_vs_truth"]["mean"],
              "ridge_tail pred", cond["operators"]["ridge_tail"]["pred_vs_truth"]["mean"],
              "soft pred", cond["operators"]["soft_multi"]["pred_vs_truth"]["mean"], flush=True)
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("DONE", out["meta"], flush=True)


if __name__ == "__main__":
    main()
