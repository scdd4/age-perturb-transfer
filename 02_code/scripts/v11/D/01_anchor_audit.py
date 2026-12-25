"""D0 (T50): Zhu regulator anchor (coef_mean) independence audit + perturbation-intensity partial Spearman.

Anchor file: aging_prediction_condition_comparison_regulator_coefficients.csv (Zhu 2026 suppl; dataset_key
CD4T_Rest/Stim8hr/Stim48hr). Construction is not restated in the repository; audit is empirical:
  (1) Spearman of coef_mean and |coef_mean| with intensity metrics ||A_t||2, ||A_t||1, nDE, row mean, on-target KD;
  (2) Spearman of consensus / single-source scores with coef_mean under C0, C1, C0+P, C1+P_perp, raw and partial
      (rank residuals controlling ||A_t||2 and row mean).
Output: 04_results/tables/v11/D/screen_v11_D_anchor.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
Wv = {"C0": W0, "C1": W1, "C0_P": C.strict_proj_apply(Bv2, W0), "C1_Pperp": C.strict_proj_apply_perp(Bv2, W1)}


def rank_resid(y, X):
    """OLS residual of rank(y) on [1, rank(X columns)]."""
    ry = rankdata(y).astype(float)
    cols = [np.ones(len(y))] + [rankdata(X[:, k]).astype(float) for k in range(X.shape[1])]
    M = np.column_stack(cols)
    b = np.linalg.lstsq(M, ry, rcond=None)[0]
    return ry - M @ b


X, M = C.load_screen()
out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    coef, crank = C.anchor_regulator(cn)
    ti = {t: i for i, t in enumerate(tn)}
    common = [g for g in coef.index if g in ti]
    ii = np.array([ti[g] for g in common])
    c = coef.loc[common].to_numpy(float)
    Ac = A[ii]
    l2 = np.linalg.norm(Ac, axis=1)
    l1 = np.linalg.norm(Ac, axis=1, ord=1)
    nDE = (np.abs(Ac) > 1.0).sum(1)
    nDE05 = (np.abs(Ac) > 0.5).sum(1)
    rowmean = Ac.mean(1)
    ontgt = np.array([Ac[k, sym2ix[g]] if g in sym2ix else np.nan for k, g in enumerate(common)])
    ok_ont = np.isfinite(ontgt)
    intensity = dict(
        n_targets=int(len(common)),
        coef_vs_l2=round(float(spearmanr(c, l2).statistic), 4),
        coef_vs_l1=round(float(spearmanr(c, l1).statistic), 4),
        coef_vs_nDE1=round(float(spearmanr(c, nDE).statistic), 4),
        coef_vs_nDE05=round(float(spearmanr(c, nDE05).statistic), 4),
        coef_vs_rowmean=round(float(spearmanr(c, rowmean).statistic), 4),
        coef_vs_ontarget_kd=round(float(spearmanr(c[ok_ont], ontgt[ok_ont]).statistic), 4) if ok_ont.sum() > 5 else None,
        abscoef_vs_l2=round(float(spearmanr(np.abs(c), l2).statistic), 4),
        abscoef_vs_l1=round(float(spearmanr(np.abs(c), l1).statistic), 4),
        abscoef_vs_nDE1=round(float(spearmanr(np.abs(c), nDE).statistic), 4),
        abscoef_vs_rowmean=round(float(spearmanr(np.abs(c), rowmean).statistic), 4),
        abscoef_vs_ontarget_kd=round(float(spearmanr(np.abs(c)[ok_ont], np.abs(ontgt[ok_ont])).statistic), 4) if ok_ont.sum() > 5 else None,
        l2_vs_rowmean=round(float(spearmanr(l2, rowmean).statistic), 4),
        n_ontarget=int(ok_ont.sum()),
        correlation_between_intensity_metrics=dict(l2_rowmean=round(float(np.corrcoef(rankdata(l2), rankdata(rowmean))[0, 1]), 4),
                                                  l2_nDE1=round(float(np.corrcoef(rankdata(l2), rankdata(nDE))[0, 1]), 4)))
    Xint = np.column_stack([l2, rowmean])
    rc = rank_resid(c, Xint)
    var = {}
    for vn, W in Wv.items():
        S = Ac @ W.T
        Zs = C.zscore(S)
        cons = Zs.mean(1)
        rs = rank_resid(cons, Xint)
        v = dict(cons_raw=round(float(spearmanr(cons, c).statistic), 4),
                 cons_partial=round(float(spearmanr(rs, rc).statistic), 4),
                 cons_vs_l2=round(float(spearmanr(cons, l2).statistic), 4),
                 cons_vs_rowmean=round(float(spearmanr(cons, rowmean).statistic), 4),
                 per_sig_raw=[], per_sig_partial=[])
        for i in range(6):
            v["per_sig_raw"].append(round(float(spearmanr(S[:, i], c).statistic), 4))
            v["per_sig_partial"].append(round(float(spearmanr(rank_resid(S[:, i], Xint), rc).statistic), 4))
        var[vn] = v
    out["conditions"][cn] = dict(intensity=intensity, anchor_corr=var)
    print(cn, "coef vs l2/rowmean/nDE", intensity["coef_vs_l2"], intensity["coef_vs_rowmean"], intensity["coef_vs_nDE1"],
          "| C1 cons raw/partial", var["C1"]["cons_raw"], var["C1"]["cons_partial"],
          "| C0 raw/partial", var["C0"]["cons_raw"], var["C0"]["cons_partial"], flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/D/01_anchor_audit.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv"],
                             SEED, t0, note="D0 anchor independence audit"),
           anchor_description=dict(
               file="aging_prediction_condition_comparison_regulator_coefficients.csv (Zhu 2026 supplement)",
               columns="coef_mean, coef_sem, coef_rank, regulator, known_regulators, dataset_key, regulator_type, celltype, signature",
               dataset_keys="CD4T_Rest 2492 / CD4T_Stim8hr 2672 / CD4T_Stim48hr 2518 / CD4T_K562 3081",
               construction_verified=False,
               construction_note="construction is not restated in the repository; the file is a companion of the Zhu 2026 aging-signature "
                                 "supplement ('aging_prediction' coefficients) and therefore is not demonstrably independent of the Zhu screen / "
                                 "OneK1K signature; audit is empirical (intensity coupling and partial correlations)."),
           conditions=out["conditions"])
C.save_json(C.OUT11 / "D" / "screen_v11_D_anchor.json", res)
print("done", time.time() - t0)
