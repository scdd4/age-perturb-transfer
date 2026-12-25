"""C3 (T42): weight-scale ablation (raw vs standardized t/z vs rank vs sign*log1p) under C0 and C1 on Zhu 3 conditions;
gene-axis coverage audit (5116 shared axis vs each signature's full table coverage of the Zhu screen genes).
Output: 04_results/tables/v11/C/screen_v11_C_wablation.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import pb_paths

t0 = time.time()
SEED = 20261223
sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)

# standardized versions where an SE/t/z exists
zt = pd.read_csv(C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv").drop_duplicates("gene_name").set_index("gene_name")
d = pd.read_parquet(C.AGE / "CD4_AGE_EFFECTS.parquet")
t1 = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
r = pd.read_parquet(C.AGE / "CD4_AGE_REPLICATION.parquet")
t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
c = pd.read_parquet(C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
STD = {
    "Zhu_OneK1K": zt["zscore"].reindex(sym).fillna(0).to_numpy(float),
    "GSE78840": z["Z2"].astype(float),
    "GSE275067_disc": t1.set_index("gene")["t"].reindex(sym).fillna(0).to_numpy(float),
    "GSE271896_rep": t2.set_index("gene")["t"].reindex(sym).fillna(0).to_numpy(float),
    "CIMA_CD4": c.set_index("gene_symbol")["V2B_t"].reindex(sym).fillna(0).to_numpy(float),
    "SoundLife_frozen": None,   # no SE in frozen set; standardized unavailable
}


def unit_rows(W):
    W = np.atleast_2d(W)
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


TR = {}
for k in C.AGE6:
    w = np.asarray(sig[k], float)
    TR.setdefault("raw", []).append(w)
    TR.setdefault("standardized", []).append(STD[k] if STD[k] is not None else w)
    TR.setdefault("rank", []).append(rankdata(w) - w.mean())
    TR.setdefault("sign_log1p", []).append(np.sign(w) * np.log1p(np.abs(w)))
TR = {k: np.stack(v) for k, v in TR.items()}
ab = {"C0": {}, "C1": {}}
for vn, Wd in TR.items():
    for cen in ["C0", "C1"]:
        W = unit_rows(Wd) if cen == "C0" else unit_rows(Wd - Wd.mean(1, keepdims=True))
        ab[cen][vn] = W

X, M = C.load_screen()
res_ab = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    e = {}
    for cen in ["C0", "C1"]:
        e[cen] = {}
        for vn, W in ab[cen].items():
            R = C.rho_mat(A @ W.T)
            e[cen][vn] = C.metrics(R)
            e[cen][vn]["between12"] = C.rnd(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS]))
    res_ab[cn] = e
    print("ablation", cn, {cen: {vn: (e[cen][vn]["mean15"], e[cen][vn]["between12"]) for vn in e[cen]} for cen in e}, flush=True)

# ---- gene-axis coverage audit
zhu_full = set(zt.index.astype(str))
axis_set = set(sym)
cov = {}
cov["Zhu_OneK1K"] = dict(full_table_genes=len(zhu_full), in_axis=len(zhu_full & axis_set))
cov["GSE78840"] = dict(full_table_genes=int(G), in_axis=int(G), note="Z2 is defined on the 5116 axis only")
cov["GSE275067_disc"] = dict(full_table_genes=int(d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")]["gene"].nunique()),
                             in_axis=int(len(set(d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")]["gene"]) & axis_set)))
cov["GSE271896_rep"] = dict(full_table_genes=int(r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")]["gene"].nunique()),
                            in_axis=int(len(set(r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")]["gene"]) & axis_set)))
cov["CIMA_CD4"] = dict(full_table_genes=int(c["gene_symbol"].nunique()), in_axis=int(len(set(c["gene_symbol"].dropna()) & axis_set)))
fz = pd.read_csv(pb_paths.FROZEN_CSV, usecols=["symbol"])
cov["SoundLife_frozen"] = dict(full_table_genes=int(fz["symbol"].nunique()), in_axis=int(len(set(fz["symbol"].dropna()) & axis_set)))
cov["Zhu_screen_full_genes"] = len(zhu_full)
cov["axis_genes_on_zhu_full"] = len(zhu_full & axis_set)
cov["note"] = ("screen_logfc_5116.npy is stored only on the 5116 shared axis; scoring outside the axis is not possible "
               "with the frozen matrices. Coverage is reported to quantify axis truncation.")
res = dict(meta=C.meta_block("02_code/scripts/v11/C/04_weight_ablation.py",
                             [C.D / "arrays.npz", C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz",
                              C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_REPLICATION.parquet",
                              C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv", pb_paths.FROZEN_CSV],
                             SEED, t0, note="C3 weight ablation + axis coverage"),
           ablation=res_ab, transforms=["raw", "standardized", "rank", "sign_log1p"],
           standardized_note="SoundLife_frozen has no SE -> standardized falls back to raw",
           coverage=cov)
C.save_json(C.OUT11 / "C" / "screen_v11_C_wablation.json", res)
print("coverage", cov)
print("done", time.time() - t0)
