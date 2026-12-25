#!/usr/bin/env python3
"""V12-3: large-K asymmetric Suite 1 LOCO blind prediction."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = V.V12 / "v12_3_suite1_loco.json"
SEED = V.SEED
ALPHAS = [0.3, 0.5, 0.7, 1.0]


def topk(scores, truth, k):
    a = set(np.argsort(-scores, kind="stable")[:k].tolist())
    b = set(np.argsort(-truth, kind="stable")[:k].tolist())
    ov = len(a & b)
    return dict(k=k, overlap=int(ov), jaccard=round(ov / max(len(a | b), 1), 4))


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    z, audit = V.load_v12()
    sym, _ = V.C.load_axis()
    Bv2, _ = V.C.v2_basis(sym)
    X, M = V.C.load_screen()
    out = {"meta": dict(seed=SEED, elapsed_sec=0), "variants": {}}
    for variant, order_key in [("unif", "unif_order"), ("mix", "mix_order")]:
        order = audit[order_key]; K = len(order)
        W0, W1, _, _ = V.get_weights(z, variant)
        rel, rel_med, rel_raw = V.load_reliability(audit, order)
        entry = dict(order=order, K=K, reliability=dict(values=[round(float(x), 4) for x in rel],
                                                       median_fill=round(float(rel_med), 4)),
                     conditions={})
        for ci, cn in enumerate(V.C.CONDS):
            A, tn = V.C.cond_matrix(X, M, ci)
            settings = {}
            for hi, cstar in enumerate(order):
                tr = [i for i in range(K) if i != hi]
                truth = A @ W1[hi]
                preds = {}
                # C0 consensus
                w = np.mean(W0[tr], 0); w /= max(np.linalg.norm(w), 1e-12)
                preds["C0_cons"] = A @ w
                # C1 consensus
                w = np.mean(W1[tr], 0); w /= max(np.linalg.norm(w), 1e-12)
                preds["C1_cons"] = A @ w
                # reliability weighted C1
                rw = np.maximum(rel[tr], 0.01); rw = rw / rw.sum()
                w = (rw[:, None] * W1[tr]).sum(0); w /= max(np.linalg.norm(w), 1e-12)
                preds["C1_reliability_wt"] = A @ w
                # M5_V2: SoundLife V2 10-module hard projection per train signature
                wp = V.C.strict_proj_apply_perp(Bv2, W1[tr])
                Sm5 = A @ wp.T
                Sm5 = (Sm5 - Sm5.mean(0)) / np.maximum(Sm5.std(0), 1e-12)
                preds["M5_V2"] = Sm5.mean(1)
                # Soft_MultiMod fixed alphas + auto CV
                for al in ALPHAS:
                    wa, _ = V.soft_multimod_weights(W1[tr], al)
                    preds[f"Soft_MultiMod_{al}"] = A @ wa
                best_a, cvcurve = V.auto_alpha(W1[tr], A)
                wa, _ = V.soft_multimod_weights(W1[tr], best_a)
                preds["Soft_MultiMod_CV"] = A @ wa
                # Ridge SVD GD and tail
                for mode, nm in [("gd", "M_Ridge_SVD_GD"), ("tail", "M_Ridge_SVD_tail")]:
                    apply, pm = V.ridge_operator(W1[tr], mode=mode, A=A)
                    wtr = apply(W1[tr])
                    wc = np.mean(wtr, 0); wc /= max(np.linalg.norm(wc), 1e-12)
                    preds[nm] = A @ wc
                # metrics
                mets = {}
                for pn, sc in preds.items():
                    mets[pn] = dict(spearman=round(float(spearmanr(sc, truth).statistic), 4),
                                    top100=topk(sc, truth, 100),
                                    top500=topk(sc, truth, 500))
                settings[cstar] = dict(held_out=cstar, train=[order[i] for i in tr],
                                       n_targets=int(A.shape[0]),
                                       auto_alpha=best_a, auto_alpha_curve=cvcurve,
                                       predictors=mets)
                print(variant, cn, cstar, {k: v["spearman"] for k, v in mets.items()}, flush=True)
            entry["conditions"][cn] = settings
        out["variants"][variant] = entry
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("DONE", out["meta"], flush=True)


if __name__ == "__main__":
    main()
