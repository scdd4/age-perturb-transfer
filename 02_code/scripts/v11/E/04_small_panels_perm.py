"""E3 (T73): small-sample panels exact permutation nulls + unified 6-study summary.

Panels (n <= 84): Freimer 22, GSE314342 bulk 9, GSE271788 84, GSE218985 24, GSE278572 4 states x 28.
Nulls (1000 draws each, C0 and C1): (a) independent target-label permutation (each source's target labels permuted
independently); (b) stratified gene-label permutation of signature weights (5 expression strata, weights shuffled
within stratum per signature; C1 re-centred and unit-normalised after shuffling).
6-study summary: between12 means per study from screen_v11_A_panels13.json (SoundLife within pairs not mixed into
the study summary); leave-one-study-out range.
Output: 04_results/tables/v11/E/screen_v11_E_panels.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import panel_loaders as PL

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)
B = 1000

sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)
W = {"C0": C.weights_c0(sig), "C1": C.weights_c1(sig)}
d = pd.read_parquet(C.AGE / "CD4_AGE_EFFECTS.parquet")
t1 = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
expr = t1.set_index("gene")["mean_log2cpm"].reindex(sym)
expr = expr.fillna(expr.median()).to_numpy(float)
strata = pd.qcut(pd.Series(expr).rank(method="first"), 5, labels=False).to_numpy()
strata_idx = [np.flatnonzero(strata == q) for q in range(5)]

pl = PL.load_all_small(sym, z)
panels = {k: pl[k]["E"].astype(np.float64) for k in ["Freimer 22-target", "GSE314342 bulk arrayed", "GSE271788 bulk KO",
                                                       "GSE218985 CD8 CRISPRi", "GSE278572 Resting-Teff", "GSE278572 Resting-Treg",
                                                       "GSE278572 Stimulated-Teff", "GSE278572 Stimulated-Treg"]}
print("loaded panels", {k: v.shape for k, v in panels.items()}, flush=True)


def metrics_from_S(S):
    R = C.rho_mat(S)
    return float(R[C.IU].mean()), float(np.mean([R[i, j] for i, j in C.WITHIN_PAIRS])), float(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS])), R


out = {}
for pn, E in panels.items():
    n = E.shape[0]
    out[pn] = dict(n_targets=n, variants={})
    for cen in ["C0", "C1"]:
        Wm = W[cen]
        S = E @ Wm.T
        m15, w3, b12, R = metrics_from_S(S)
        # (a) independent target permutation
        null_t = np.empty(B)
        for b in range(B):
            Sp = np.column_stack([S[rng.permutation(n), i] for i in range(6)])
            null_t[b] = C.rho_mat(Sp)[C.IU].mean()
        p_t = float((1 + np.sum(null_t >= m15)) / (1 + B))
        # (b) stratified gene-label permutation
        null_g = np.empty(B)
        for b in range(B):
            Wp = np.empty_like(Wm)
            for i in range(6):
                w = Wm[i].copy()
                for ix in strata_idx:
                    w[ix] = w[rng.permutation(ix)]
                if cen == "C1":
                    w = w - w.mean()
                Wp[i] = w / max(np.linalg.norm(w), 1e-12)
            Sp = E @ Wp.T
            null_g[b] = C.rho_mat(Sp)[C.IU].mean()
        p_g = float((1 + np.sum(null_g >= m15)) / (1 + B))
        out[pn]["variants"][cen] = dict(mean15=C.rnd(m15), within3=C.rnd(w3), between12=C.rnd(b12),
                                        mat=[[C.rnd(x) for x in row] for row in R],
                                        target_perm_null_mean=C.rnd(null_t.mean()), target_perm_null_sd=C.rnd(null_t.std()),
                                        target_perm_p=p_t,
                                        gene_perm_null_mean=C.rnd(null_g.mean()), gene_perm_null_sd=C.rnd(null_g.std()),
                                        gene_perm_null_q95=C.rnd(np.quantile(null_g, 0.95)), gene_perm_p=p_g)
    print(pn, {cen: (out[pn]["variants"][cen]["mean15"], out[pn]["variants"][cen]["target_perm_p"], out[pn]["variants"][cen]["gene_perm_p"]) for cen in ["C0", "C1"]}, flush=True)

# ---- 6-study summary (between12) from A5
a5 = json.load(open(C.OUT11 / "A" / "screen_v11_A_panels13.json"))
studies = a5["studies"]
st = {}
for vn in ["C0", "C1"]:
    vals = [s["between12"][vn] for s in studies]
    loo = [float(np.mean([v for j, v in enumerate(vals) if j != i])) for i in range(len(vals))]
    st[vn] = dict(per_study={s["study"]: s["between12"][vn] for s in studies},
                  mean6=C.rnd(np.mean(vals)), min=C.rnd(np.min(vals)), max=C.rnd(np.max(vals)),
                  loo_range=[C.rnd(min(loo)), C.rnd(max(loo))],
                  mean15_control_per_study={s["study"]: s["mean15"][vn] for s in studies},
                  mean15_control_mean6=C.rnd(np.mean([s["mean15"][vn] for s in studies])))
    print("6-study between12", vn, st[vn]["per_study"], st[vn]["mean6"], st[vn]["loo_range"], flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/E/04_small_panels_perm.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "arrays.npz", C.D / "jurkat_scmageck_v6.npz",
                              C.D / "gse278572_cells.npz", C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_MODULES_V2.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.EXT / "gse278572" / "features.tsv.gz"],
                             SEED, t0, note="E3 small-panel permutations; B=%d" % B),
           permutations=B, panels=out, study6_summary=st)
C.save_json(C.OUT11 / "E" / "screen_v11_E_panels.json", res)
print("done", time.time() - t0)
