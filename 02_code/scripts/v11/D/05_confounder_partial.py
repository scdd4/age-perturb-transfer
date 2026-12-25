"""D4 (T55): confounder-axis correlations (H8) and residual age scores after removing confounders.

Axes per condition: intensity ||A_t||2, row mean A_t, activation (C1 consensus of Hallmark IL2_STAT5 + TNFA_NFKB
indicator weights), Naive/Memory (C1 consensus of GSE179609 Naive-NonNaive difference + canonical markers).
Output: 04_results/tables/v11/D/screen_v11_D_confound.json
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
import pb_paths

t0 = time.time()
SEED = 20261223
sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig); W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W4 = C.strict_proj_apply_perp(Bv2, W1)
b609 = C.load_gse179609(sym)
GMTDIR = pb_paths.GMT_DIR


def read_gmt(fn):
    out = {}
    for line in open(GMTDIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = [g for g in fs[2:] if g]
    return out


hall = read_gmt("MSigDB_Hallmark_2020.gmt")


def find_set(d, *subs):
    for k in d:
        ku = k.upper().replace("_", " ")
        if all(s.upper() in ku for s in subs):
            return k
    return None


def set_weight(genes):
    w = np.zeros(G)
    for g in genes:
        if g in sym2ix:
            w[sym2ix[g]] = 1.0
    return w


d609 = pd.read_csv(C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz").dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
m609 = pd.read_csv(C.EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
na = m609[m609["cell subset"] == "CD4_BulkNaive"]["title"].tolist()
nn = m609[m609["cell subset"] == "CD4_BulkNonNaive"]["title"].tolist()
w_nm1 = (d609[na].mean(1) - d609[nn].mean(1)).reindex(sym).fillna(0).to_numpy(float)
NAIVE = ["CCR7", "SELL", "LEF1", "TCF7", "IL7R", "CD27", "CD28", "MAL", "LTB"]
MEM = ["GZMK", "GZMA", "NKG7", "PRF1", "GZMB", "KLRG1", "ZEB2", "CX3CR1", "FGFBP2", "TBX21", "EOMES"]
w_nm2 = set_weight(NAIVE) - set_weight(MEM)
ACT = [set_weight(hall[find_set(hall, "STAT5")]), set_weight(hall[find_set(hall, "NF-KB")])]
NM = [w_nm1, w_nm2]
ACT_W = C.unit_rows(C.center_rows(np.stack(ACT))).mean(0); ACT_W /= np.linalg.norm(ACT_W)
NM_W = C.unit_rows(C.center_rows(np.stack(NM))).mean(0); NM_W /= np.linalg.norm(NM_W)


def rank_resid(y, X):
    ry = rankdata(y).astype(float)
    M = np.column_stack([np.ones(len(y))] + [rankdata(X[:, k]).astype(float) for k in range(X.shape[1])])
    return ry - M @ np.linalg.lstsq(M, ry, rcond=None)[0]


X, M = C.load_screen()
out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    l2 = np.linalg.norm(A, axis=1)
    rm = A.mean(1)
    act = A @ ACT_W
    nm = A @ NM_W
    axes = {"intensity_l2": l2, "row_mean": rm, "activation": act, "naive_memory": nm}
    axes_rank = np.column_stack([rankdata(v) for v in axes.values()])
    e = {}
    for vn, W in [("C0", W0), ("C1", W1), ("C1_Pperp", W4)]:
        S = A @ W.T
        cons = C.zscore(S).mean(1)
        corr = {ax: dict(cons=C.rnd(float(spearmanr(cons, v).statistic)),
                         per_sig=[C.rnd(float(spearmanr(S[:, i], v).statistic)) for i in range(6)])
                for ax, v in axes.items()}
        # residual scores
        Sr = np.column_stack([rank_resid(S[:, i], axes_rank) for i in range(6)])
        R = C.rho_mat(Sr)
        cons_r = C.zscore(Sr).mean(1)
        a_reg, n_reg = C.anchor_regulator(cn)
        reg_r, _ = C.anchor_corr(Sr, tn, a_reg)
        g609_r, _, _ = C.gse179609_anchor(Sr, tn, sym2ix, b609)
        e[vn] = dict(axis_corr=corr, residual_metrics=C.metrics(R),
                     residual_metrics_between12=C.rnd(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS])),
                     residual_anchor_regulator=C.rnd(reg_r), residual_anchor_gse179609=C.rnd(g609_r),
                     residual_cons_vs_axes={ax: C.rnd(float(spearmanr(cons_r, v).statistic)) for ax, v in axes.items()})
    out["conditions"][cn] = e
    print(cn, "C1 cons |rho| axes", {ax: abs(e["C1"]["axis_corr"][ax]["cons"]) for ax in axes},
          "resid between C1", e["C1"]["residual_metrics_between12"], "C0", e["C0"]["residual_metrics_between12"], flush=True)

# H8: max over preregistered axes of |rho(S_C1 consensus, axis)|, mean over 3 conditions
axes_names = ["intensity_l2", "row_mean", "activation", "naive_memory"]
h8_stat = {}
for ax in axes_names:
    vals = [abs(out["conditions"][cn]["C1"]["axis_corr"][ax]["cons"]) for cn in C.CONDS]
    h8_stat[ax] = round(float(np.mean(vals)), 4)
mx = max(h8_stat.values())


def verdict(x):
    if x >= 0.30:
        return "SUPPORTED"
    if x >= 0.20:
        return "PARTIAL"
    return "NOT SUPPORTED"


out["H8"] = dict(abs_rho_mean3=h8_stat, max_abs_rho=mx, max_axis=max(h8_stat, key=h8_stat.get), verdict=verdict(mx),
                 note="H8 on |rho(S_C1 consensus, axis)| mean over 3 conditions; axes: intensity_l2, row_mean, activation, naive_memory")
print("H8", out["H8"], flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/D/05_confounder_partial.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz", C.EXT / "gse179609" / "cd4_meta_clean.tsv",
                              GMTDIR / "MSigDB_Hallmark_2020.gmt"],
                             SEED, t0, note="D4 confounder axes and residual scores"),
           axes=axes_names, conditions=out["conditions"], H8=out["H8"])
C.save_json(C.OUT11 / "D" / "screen_v11_D_confound.json", res)
print("done", time.time() - t0)
