"""C4 (T41/T43): independent cohort expansion status (EXPANSION_LIMITED) + cohort pooling learning curve.

Expansion: time-boxed check; candidate Terekhova 2023 Immunity atlas is on Synapse (syn49637038), not a verified
<=5 GB direct download with donor-level age metadata; no new cohort added (EXPANSION_LIMITED). Primary 6 signatures /
4 cohorts unchanged.
Learning curve: disjoint halves of the M=4 cohorts (k=1: 6 pairs; k=2: 3 partitions); pooled weight = equal-weight
(and reliability/precision-weighted) mean of cohort centroid weights; Spearman between the two pooled scores on the
Zhu 3 conditions, under C0 and C1.
Output: 04_results/tables/v11/C/screen_v11_C_expansion.json
"""
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)

rel_path = C.OUT11 / "C" / "screen_v11_C_ceiling.json"
rel = json.load(open(rel_path)) if rel_path.exists() else None


def cohort_weights(W, rel_vn):
    """w_c per cohort = mean of member signature rows, unit-norm; precision = mean r/(1-r) of members."""
    out = {}
    for k, c in enumerate(C.COHORTS):
        idx = C.SIG_OF_COHORT[k]
        w = W[idx].mean(0)
        w = w / max(np.linalg.norm(w), 1e-12)
        prec = None
        if rel is not None:
            r = np.mean([rel["zhu_donor_pair_reliability"][rel_vn]["Rest"]["r_mean_per_sig"][i] for i in idx])
            r = float(np.clip(r, 0.05, 0.95))
            prec = r / (1 - r)
        out[c] = (w, prec)
    return out


def pool(ws, weights=None):
    Wm = np.stack(ws, 0)
    if weights is None:
        w = Wm.mean(0)
    else:
        w = (Wm * np.asarray(weights)[:, None]).sum(0) / np.sum(weights)
    return w / max(np.linalg.norm(w), 1e-12)


X, M = C.load_screen()
As = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    As[cn] = A

curve = {}
for cen, W, rel_vn in [("C0", W0, "C0"), ("C1", W1, "C1")]:
    cw = cohort_weights(W, rel_vn)
    names = C.COHORTS
    for k in [1, 2]:
        splits = []
        for A_ in combinations(range(4), k):
            rest = [i for i in range(4) if i not in A_]
            for B_ in combinations(rest, k):
                if k == 1 and A_[0] > B_[0]:
                    continue
                if k == 2 and A_[0] > B_[0]:
                    continue
                splits.append((A_, B_))
        rows = []
        for A_, B_ in splits:
            wa_eq = pool([cw[names[i]][0] for i in A_]); wb_eq = pool([cw[names[i]][0] for i in B_])
            pa = [cw[names[i]][1] for i in A_]; pb = [cw[names[i]][1] for i in B_]
            wa_iv = pool([cw[names[i]][0] for i in A_], pa) if all(x is not None for x in pa) else None
            wb_iv = pool([cw[names[i]][0] for i in B_], pb) if all(x is not None for x in pb) else None
            e = dict(groupA=[names[i] for i in A_], groupB=[names[i] for i in B_], eq={}, ivw={})
            for cn in C.CONDS:
                e["eq"][cn] = round(float(spearmanr(As[cn] @ wa_eq, As[cn] @ wb_eq).statistic), 4)
                if wa_iv is not None:
                    e["ivw"][cn] = round(float(spearmanr(As[cn] @ wa_iv, As[cn] @ wb_iv).statistic), 4)
            e["eq_mean3"] = round(float(np.mean([e["eq"][cn] for cn in C.CONDS])), 4)
            if e["ivw"]:
                e["ivw_mean3"] = round(float(np.mean([e["ivw"][cn] for cn in C.CONDS])), 4)
            rows.append(e)
        eq = np.array([r["eq_mean3"] for r in rows]); iv = np.array([r.get("ivw_mean3", np.nan) for r in rows])
        curve[f"{cen}_k{k}"] = dict(k=k, n_splits=len(rows),
                                    eq_mean=round(float(eq.mean()), 4), eq_sd=round(float(eq.std()), 4),
                                    eq_min=round(float(eq.min()), 4), eq_max=round(float(eq.max()), 4),
                                    ivw_mean=round(float(np.nanmean(iv)), 4) if np.isfinite(iv).any() else None,
                                    ivw_sd=round(float(np.nanstd(iv)), 4) if np.isfinite(iv).any() else None,
                                    splits=rows)
        print(cen, k, curve[f"{cen}_k{k}"]["eq_mean"], curve[f"{cen}_k{k}"]["ivw_mean"], flush=True)

# single-cohort pair baseline (mean Spearman between cohort centroids) for reference
base = {}
for cen, W, rel_vn in [("C0", W0, "C0"), ("C1", W1, "C1")]:
    cw = cohort_weights(W, rel_vn)
    vals = {}
    for cn in C.CONDS:
        S = {c: As[cn] @ cw[c][0] for c in C.COHORTS}
        vals[cn] = round(float(np.mean([spearmanr(S[C.COHORTS[a]], S[C.COHORTS[b]]).statistic
                                        for a in range(4) for b in range(a + 1, 4)])), 4)
    base[cen] = dict(per_cond=vals, mean3=round(float(np.mean(list(vals.values()))), 4))

res = dict(meta=C.meta_block("02_code/scripts/v11/C/05_cohort_expansion.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="C4 cohort expansion status + pooling learning curve"),
           expansion=dict(status="EXPANSION_LIMITED", n_new_cohorts=0, primary_cohorts=4,
                          search=dict(query="human CD4 T cell age cohort public single-cell/bulk with donor-level age",
                                      candidates=[dict(name="Terekhova et al. 2023 Immunity aging immune atlas",
                                                       access="Synapse syn49637038 (controlled/registration; not a direct <=5 GB download)",
                                                       verified=False,
                                                       note="accession and size seen only in search snippets; not verified against primary record; excluded")],
                                      time_box_h=2)),
           learning_curve=curve, single_cohort_baseline=base,
           definitions="pooled weight = unit-normalised mean of cohort centroid weights (mean of member C1 signature weights); "
                       "ivw uses precision r/(1-r) from Zhu donor-pair reliability; score Spearman on Zhu targets per condition, mean over 3")
C.save_json(C.OUT11 / "C" / "screen_v11_C_expansion.json", res)
print("baseline", base)
print("done", time.time() - t0)
