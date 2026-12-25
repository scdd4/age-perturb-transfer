#!/usr/bin/env python3
"""V14-1b: Eigenspectrum & regime-boundary diagnostic for PerturbGLS.

Quantifies why single-factor MINRES BLUP excels in 1-factor panels (unfiltered 5-cohort CD8+,
where lambda1 >> lambda2) yet concentrates weight in 2-factor panels (11-cohort CD4+, where
lambda1=4.78 and lambda2=3.31 reflect Naive/Memory-composition vs within-Naive axes), and
evaluates noise-gated full-covariance decorrelating GLS (PerturbGLS_Decorr: (G + lam I)^{-1} 1
on cohorts with mean off-diagonal correlation > 0.05) across Zhu CD4, Song CD4, CD8, and
external gold standards.

Output: 04_results/tables/v14/v14_1b_gls_regime_diagnostics.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v13"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG
import v13_5_external_generalization as V135

OUT = ROOT / "04_results/tables/v14/v14_1b_gls_regime_diagnostics.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def w_decorr(G, lam=1.0, gate=0.05):
    K = G.shape[0]
    if K <= 2:
        return np.ones(K) / K
    mo = (G.sum(1) - 1.0) / (K - 1.0)
    act = mo > gate
    if act.sum() < 2:
        return np.ones(K) / K
    Gs = G[np.ix_(act, act)]
    ws = np.linalg.solve(Gs + lam * np.eye(Gs.shape[0]), np.ones(Gs.shape[0]))
    ws = np.maximum(ws, 0.0)
    w = np.zeros(K)
    w[act] = ws
    return w / w.sum() if w.sum() > 1e-12 else np.ones(K) / K


def gram_and_scores(A, W1):
    At = PG.row_center_matrix(A)
    _, C_reg = PG.compute_response_cov(A, eps=1e-4)
    Wc, _ = PG.c_normalize_rows(W1, C_reg)
    G = (Wc @ C_reg) @ Wc.T
    G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
    Sc = At @ Wc.T
    S1 = np.column_stack([zscore(At @ W1[k]) for k in range(W1.shape[0])])
    ev, vec = np.linalg.eigh(G)
    ev = ev[::-1]; vec = vec[:, ::-1]
    return G, Sc, S1, ev, vec


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud = V.load_v12()
    sym2, _ = V.C.load_axis()
    _, W1_11, _, _ = V.get_weights(z12, "mix")
    _, W1_8, _, _ = V.get_weights(z12, "unif")
    X, M = V.C.load_screen()

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    arce_genes = set(pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")["id"].dropna().astype(str).tolist())

    out = {"meta": {"seed": SEED}, "cd4_11c_eigenspectrum_and_decorr": {}, "cd8_5c_eigenspectrum_and_decorr": {},
           "song2025_decorr": {}}

    # 1) CD4 11-cohort Zhu 3 conditions
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        G, Sc, S1, ev, vec = gram_and_scores(A, W1_11)
        K = 11
        y_d = np.array([1 if t in drv_genes else 0 for t in tn], dtype=int)
        y_a = np.array([1 if t in arce_genes else 0 for t in tn], dtype=int)
        al_dec = w_decorr(G, lam=1.0, gate=0.05)
        loco_c1, loco_dec = [], []
        for h in range(K):
            tr = [i for i in range(K) if i != h]
            loco_c1.append(float(spearmanr(S1[:, tr].mean(1), S1[:, h]).statistic))
            loco_dec.append(float(spearmanr(Sc[:, tr] @ w_decorr(G[np.ix_(tr, tr)], 1.0, 0.05), S1[:, h]).statistic))
        # K=5 (100 random splits)
        k5_c1, k5_dec = [], []
        for _ in range(100):
            tr = sorted(rng.choice(K, 5, replace=False).tolist())
            te = [i for i in range(K) if i not in tr]
            k5_c1.append(float(spearmanr(S1[:, tr].mean(1), S1[:, te].mean(1)).statistic))
            k5_dec.append(float(spearmanr(Sc[:, tr] @ w_decorr(G[np.ix_(tr, tr)], 1.0, 0.05), S1[:, te].mean(1)).statistic))
        s_dec = Sc @ al_dec
        out["cd4_11c_eigenspectrum_and_decorr"][cn] = {
            "top5_eigenvalues": [round(float(x), 3) for x in ev[:5]],
            "lambda2_over_lambda1": round(float(ev[1] / ev[0]), 4),
            "v2_loadings": {c: round(float(vec[i, 1]), 3) for i, c in enumerate(aud["mix_order"])},
            "alpha_decorr": {c: round(float(al_dec[i]), 4) for i, c in enumerate(aud["mix_order"])},
            "K5_C1_Equal": round(float(np.mean(k5_c1)), 4),
            "K5_PerturbGLS_Decorr": round(float(np.mean(k5_dec)), 4),
            "LOCO_C1_Equal": round(float(np.mean(loco_c1)), 4),
            "LOCO_PerturbGLS_Decorr": round(float(np.mean(loco_dec)), 4),
            "Suite4_Decorr_auroc": round(float(roc_auc_score(y_d, -s_dec)), 4),
            "Arce2025_Decorr_auroc": round(float(roc_auc_score(y_a, np.abs(s_dec))), 4),
        }

    # 2) CD8 5-cohort unfiltered (McCutcheon + Zhu 3 conds)
    z_cd8 = np.load(ROOT / "04_results/tables/v13/v13_5_cd8_signatures.npz", allow_pickle=True)
    W1_cd8 = z_cd8["W1"].astype(float)
    cd8_ord = [str(x) for x in z_cd8["order"]]
    idx4 = [i for i, c in enumerate(cd8_ord) if c != "Kasela_GSE78840_CD8"]
    A_mcc, _ = V135.load_mccutcheon_cd8(sym2)
    screens = [("McCutcheon2023_CD8_CRISPRi", A_mcc)] + [(f"Zhu2026_{cn}", V.C.cond_matrix(X, M, ci)[0]) for ci, cn in enumerate(V.C.CONDS)]
    for sname, A_s in screens:
        G, Sc, S1, ev, _ = gram_and_scores(A_s, W1_cd8)
        al_dec = w_decorr(G, lam=1.0, gate=0.05)
        l4_c1, l4_dec = [], []
        for h in idx4:
            tr = [i for i in range(5) if i != h]
            l4_c1.append(float(spearmanr(S1[:, tr].mean(1), S1[:, h]).statistic))
            l4_dec.append(float(spearmanr(Sc[:, tr] @ w_decorr(G[np.ix_(tr, tr)], 1.0, 0.05), S1[:, h]).statistic))
        out["cd8_5c_eigenspectrum_and_decorr"][sname] = {
            "eigenvalues": [round(float(x), 3) for x in ev],
            "lambda2_over_lambda1": round(float(ev[1] / ev[0]), 4),
            "alpha_decorr": {c: round(float(al_dec[i]), 4) for i, c in enumerate(cd8_ord)},
            "loco_4concordant_C1_Equal": round(float(np.mean(l4_c1)), 4),
            "loco_4concordant_PerturbGLS_Decorr": round(float(np.mean(l4_dec)), 4),
        }

    # 3) Song 2025 mix & unif
    S6 = np.load(V.C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    for cl, key in [("Untreated", "A_scm_untreated"), ("Activated", "A_scm_activated")]:
        A_s = S6[key].astype(float)
        out["song2025_decorr"][cl] = {}
        for var, Wv in [("mix", W1_11), ("unif", W1_8)]:
            G, Sc, S1, ev, _ = gram_and_scores(A_s, Wv)
            Kv = Wv.shape[0]
            l_c1 = [float(spearmanr(S1[:, [i for i in range(Kv) if i != h]].mean(1), S1[:, h]).statistic) for h in range(Kv)]
            l_dec = [float(spearmanr(Sc[:, [i for i in range(Kv) if i != h]] @ w_decorr(G[np.ix_([i for i in range(Kv) if i != h], [i for i in range(Kv) if i != h])], 1.0, 0.05), S1[:, h]).statistic) for h in range(Kv)]
            out["song2025_decorr"][cl][var] = {
                "top3_eigenvalues": [round(float(x), 3) for x in ev[:3]],
                "lambda2_over_lambda1": round(float(ev[1] / ev[0]), 4),
                "LOCO_C1_Equal": round(float(np.mean(l_c1)), 4),
                "LOCO_PerturbGLS_Decorr": round(float(np.mean(l_dec)), 4),
            }

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V14-1b DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
