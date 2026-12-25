"""D5 (T60-T62): PC1-PC10 biology annotation, C1 shared-axis gene loadings + module overlap, 11-TF convergence recheck.

PCs: eigenvectors of C = cov(A) (top 10), top-200 positive/negative gene loadings, hypergeometric enrichment vs
MSigDB Hallmark / Reactome / GO-BP (restricted to the 5116 axis, set size 5-500), BH FDR; angles with u1, activation
and Naive/Memory axes. C1 shared axis: first right singular vector of W1 and of P_perp W1. 11-TF cross-screen
convergence under C0/C1 (GSE218985 x Zhu), Zhu vs Jurkat and Zhu vs GSE278572 transfer under C0/C1.
Output: 04_results/tables/v11/D/screen_v11_D_biology.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import hypergeom, rankdata, spearmanr
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import panel_loaders as PL
import pb_paths

t0 = time.time()
SEED = 20261223
TFS11 = ["MYB", "HIC1", "FOXD2", "NR1D1", "NFATC3", "BATF3", "GABPA", "BATF", "JUN", "BHLHE40", "KLF2"]
sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig); W1 = C.weights_c1(sig)
Bv2, modnames = C.v2_basis(sym)
W4 = C.strict_proj_apply_perp(Bv2, W1)
b609 = C.load_gse179609(sym)
GMTDIR = pb_paths.GMT_DIR
COLL = {"Hallmark": "MSigDB_Hallmark_2020.gmt", "Reactome": "Reactome_Pathways_2024.gmt", "GO_BP": "GO_Biological_Process_2023.gmt"}


def read_gmt(fn):
    out = {}
    for line in open(GMTDIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            ii = sorted({sym2ix[g] for g in fs[2:] if g in sym2ix})
            if 5 <= len(ii) <= 500:
                out[fs[0]] = np.array(ii, dtype=int)
    return out


GMT = {k: read_gmt(v) for k, v in COLL.items()}
print("GMT sets on axis", {k: len(v) for k, v in GMT.items()}, flush=True)


def enrich(top_idx, coll):
    """top_idx: array of axis indices (size n); hypergeometric vs each gene set of collection; BH FDR."""
    n = len(top_idx)
    tset = np.zeros(G, dtype=bool); tset[top_idx] = True
    names, ps, ks, Ks = [], [], [], []
    for nm, ii in GMT[coll].items():
        k = int(tset[ii].sum())
        K = len(ii)
        p = hypergeom.sf(k - 1, G, K, n)
        names.append(nm); ps.append(p); ks.append(k); Ks.append(K)
    ps = np.array(ps)
    if len(ps) == 0:
        return []
    q = multipletests(ps, method="fdr_bh")[1]
    order = np.argsort(ps)[:5]
    return [dict(set=names[i], k=int(ks[i]), K=int(Ks[i]), n=n, p=float(ps[i]), q=float(q[i])) for i in order]


def read_gmt_full(fn):
    out = {}
    for line in open(GMTDIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = fs[2:]
    return out


hall = read_gmt_full(COLL["Hallmark"])


def set_weight(genes):
    w = np.zeros(G)
    for g in genes:
        if g in sym2ix:
            w[sym2ix[g]] = 1.0
    return w


def find_set(d, *subs):
    for k in d:
        ku = k.upper().replace("_", " ")
        if all(s.upper() in ku for s in subs):
            return k
    return None


d609 = pd.read_csv(C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz").dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
m609 = pd.read_csv(C.EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
na = m609[m609["cell subset"] == "CD4_BulkNaive"]["title"].tolist(); nn = m609[m609["cell subset"] == "CD4_BulkNonNaive"]["title"].tolist()
w_nm1 = (d609[na].mean(1) - d609[nn].mean(1)).reindex(sym).fillna(0).to_numpy(float)
NAIVE = ["CCR7", "SELL", "LEF1", "TCF7", "IL7R", "CD27", "CD28", "MAL", "LTB"]
MEM = ["GZMK", "GZMA", "NKG7", "PRF1", "GZMB", "KLRG1", "ZEB2", "CX3CR1", "FGFBP2", "TBX21", "EOMES"]
w_nm2 = set_weight(NAIVE) - set_weight(MEM)
ACT = [set_weight(hall[find_set(hall, "STAT5")]), set_weight(hall[find_set(hall, "NF-KB")])]
ACT_W = C.unit_rows(C.center_rows(np.stack(ACT))).mean(0); ACT_W /= np.linalg.norm(ACT_W)
NM_W = C.unit_rows(C.center_rows(np.stack([w_nm1, w_nm2]))).mean(0); NM_W /= np.linalg.norm(NM_W)
u1 = np.ones(G) / np.sqrt(G)

X, M = C.load_screen()
out = {"conditions": {}, "c1_shared_axis": {}, "tf11_convergence": {}}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    Ac = A - A.mean(0)
    Cm = (Ac.T @ Ac) / (n - 1)
    tr = float(np.trace(Cm))
    ev, V = eigh(Cm, subset_by_index=[G - 10, G - 1])
    ev = ev[::-1]; V = V[:, ::-1]
    pcs = []
    for k in range(10):
        v = V[:, k]
        up = np.argsort(-v)[:C.TOPN]; dn = np.argsort(v)[:C.TOPN]
        rec = dict(pc=k + 1, var_share=C.rnd(ev[k] / tr), cos2_u1=C.rnd(float((v @ u1) ** 2)),
                   cos_activation=C.rnd(float(v @ ACT_W)), cos_naive_memory=C.rnd(float(v @ NM_W)),
                   top_pos_genes=[sym[i] for i in up[:10]], top_neg_genes=[sym[i] for i in dn[:10]],
                   enrich_pos={c: enrich(up, c) for c in GMT}, enrich_neg={c: enrich(dn, c) for c in GMT})
        pcs.append(rec)
    out["conditions"][cn] = dict(trace=C.rnd(tr), top10_eigenvalues=[C.rnd(x) for x in ev], pcs=pcs)
    print(cn, "PC1 var", pcs[0]["var_share"], "cos2_u1", pcs[0]["cos2_u1"], "top hallmark", [e["set"] for e in pcs[0]["enrich_pos"]["Hallmark"][:2]], flush=True)
    del Cm, Ac

# ---- C1 shared axis (SVD of W1 and P_perp W1)
mod = pd.read_parquet(C.AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
mods = {m.replace("R8R_", ""): set(mod[mod.module == m].gene) for m in sorted(mod.module.unique())}
for nm, W in [("W1", W1), ("P_perp_W1", W4)]:
    U, sv, Vt = np.linalg.svd(W, full_matrices=False)
    v = Vt[0]
    up = np.argsort(-v)[:30]; dn = np.argsort(v)[:30]
    ov = {m: dict(pos=int(sum(sym[i] in gs for i in up)), neg=int(sum(sym[i] in gs for i in dn))) for m, gs in mods.items()}
    out["c1_shared_axis"][nm] = dict(singular_values=[C.rnd(x) for x in sv], var_share_first=C.rnd(float(sv[0] ** 2 / np.sum(sv ** 2))),
                                     top_pos_genes=[sym[i] for i in up], top_neg_genes=[sym[i] for i in dn],
                                     enrich_pos={c: enrich(up, c) for c in GMT}, enrich_neg={c: enrich(dn, c) for c in GMT},
                                     module_overlap=ov)
    print("shared axis", nm, "top pos", [sym[i] for i in up[:8]], "top neg", [sym[i] for i in dn[:8]], flush=True)

# ---- 11 TF convergence + cross-screen transfer under C0 / C1
S6, J5 = PL.load_jurkat()
pl = PL.load_all_small(sym, z)
cons_zhu = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    for cen, W in [("C0", W0), ("C1", W1)]:
        cons_zhu.setdefault(cen, {})[cn] = (C.zscore(A @ W.T).mean(1), tn)


def panel_cons(E, tnames, cen):
    W = W0 if cen == "C0" else W1
    return C.zscore(E @ W.T).mean(1), np.array([str(t) for t in tnames])


panels = {"GSE218985": (pl["GSE218985 CD8 CRISPRi"]["E"], pl["GSE218985 CD8 CRISPRi"]["targets"]),
          "Jurkat_untreated": (S6["A_scm_untreated"].astype(np.float64), np.array([str(x) for x in S6["targets"]])),
          "Jurkat_activated": (S6["A_scm_activated"].astype(np.float64), np.array([str(x) for x in S6["targets"]])),
          "GSE278572_Resting-Teff": (pl["GSE278572 Resting-Teff"]["E"], pl["GSE278572 Resting-Teff"]["targets"]),
          "GSE278572_Stimulated-Teff": (pl["GSE278572 Stimulated-Teff"]["E"], pl["GSE278572 Stimulated-Teff"]["targets"])}
tfres = {}
for cen in ["C0", "C1"]:
    tfres[cen] = {}
    for pn, (E, tg) in panels.items():
        cp, tp = panel_cons(E, tg, cen)
        d_p = {str(t): i for i, t in enumerate(tp)}
        tfres[cen][pn] = {}
        for cn in C.CONDS:
            cz, tz = cons_zhu[cen][cn]
            d_z = {str(t): i for i, t in enumerate(tz)}
            common = [g for g in TFS11 if g in d_p and g in d_z]
            allc = [t for t in tp if str(t) in d_z]
            tfres[cen][pn][cn] = dict(
                n_common_all=len(allc),
                transfer_spearman_all=C.rnd(float(spearmanr([cp[d_p[str(t)]] for t in allc], [cz[d_z[str(t)]] for t in allc]).statistic)),
                tf11_common=common,
                tf11_spearman=C.rnd(float(spearmanr([cp[d_p[g]] for g in common], [cz[d_z[g]] for g in common]).statistic)) if len(common) >= 4 else None)
        print("tf/transfer", cen, pn, {cn: (tfres[cen][pn][cn]["tf11_spearman"], tfres[cen][pn][cn]["transfer_spearman_all"]) for cn in C.CONDS}, flush=True)
out["tf11_convergence"] = dict(tfs=TFS11, results=tfres)

res = dict(meta=C.meta_block("02_code/scripts/v11/D/06_pc_biology.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              GMTDIR / "MSigDB_Hallmark_2020.gmt", GMTDIR / "Reactome_Pathways_2024.gmt", GMTDIR / "GO_Biological_Process_2023.gmt",
                              C.D / "jurkat_scmageck_v6.npz", C.D / "gse278572_cells.npz"],
                             SEED, t0, note="D5 PC biology + C1 shared axis + 11 TF convergence"),
           conditions=out["conditions"], c1_shared_axis=out["c1_shared_axis"], tf11_convergence=out["tf11_convergence"])
C.save_json(C.OUT11 / "D" / "screen_v11_D_biology.json", res)
print("done", time.time() - t0)
