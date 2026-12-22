"""Step 55 — v4 panels: three additional perturbation platforms beyond the Zhu 2026 Perturb-seq screen.

(1) GSE218985  McCutcheon 2023 (Nat Genet 55:2211) CRISPRi TF Perturb-seq in primary human CD8+CCR7+ T cells,
               3 donors, 24 TF targets (31 guides incl. 7 non-targeting), guide-capture assignment, pseudobulk logFC vs NT.
(2) Bulk arrayed CRISPRi validation (GSE314342 GEO suppl: Donor5-10 bulkRNA-seq csv.gz), 9 targets, 3-7 donors.
(3) GSE276097  Freimer/Marson IL2RA FACS-based CRISPR screen summary (1,351 genes x 3 contexts: Resting_Teff,
               Stimulated_Teff, Resting_Treg); MAGeCK lfc.
(4) GSE241933  McCutcheon 2023 CCR7 FACS screens: CRISPRi TF, CRISPRa TF, TFome KO (+/- BATF3).

For each platform: same-source / consensus correlation with the Zhu-screen scores (6 age signatures, raw and
module-projected), permutation p-values, Th2/Th1 positive controls, and cross-screen transfer.
Reads  01_data/derived/screen_logfc_5116.npy, arrays.npz, oa35 CD4_AGE_MODULES_V2.parquet,
       01_data/raw_ext/gse218985/D{1,2,3}/, 01_data/raw_ext/gse314342_geo/*.csv.gz,
       01_data/raw_ext/gse276097/GSE276097_S1_all_screens_gene_summary.xlsx, oa35 GSE241933 counts tables
Writes 04_results/tables/screen_v4.json
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
EXT = ROOT / "01_data" / "raw_ext"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
SUP = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
G241 = Path("/home/sine/oa35/02_data/raw/GSE241933")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
REF2 = ["Th2Th1_Ota", "Th2Th1_Hollbacker"]
IU = np.triu_indices(6, 1)
RNG = np.random.default_rng(20261219)


def strict_proj(B):
    """Orthogonal projection onto the row space of B: P = B^T (B B^T)^+ B."""
    B = np.asarray(B, dtype=np.float64)
    return B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B


def strict_proj_apply(B, W):
    """Apply the orthogonal module projection to weight rows without forming P: returns W @ P."""
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def stat6(M):
    o = M[IU]
    return dict(mean=round(float(o.mean()), 4), min=round(float(o.min()), 4), max=round(float(o.max()), 4),
                z78=round(float(M[0, 1]), 4), zcima=round(float(M[0, 4]), 4), z275=round(float(M[0, 2]), 4),
                z271=round(float(M[0, 3]), 4), zSL=round(float(M[0, 5]), 4), mat=np.round(M, 3).tolist())


def zcons(S):
    Z = (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)
    return Z.mean(1)


def arcsin_pred(C, W):
    WCW = W @ C @ W.T
    d = np.sqrt(np.diag(WCW))
    P = np.clip(WCW / np.outer(d, d), -1.0, 1.0)
    return (6.0 / np.pi) * np.arcsin(P / 2.0)


def boot_mean_ci(M, n=1000):
    o = M[IU]
    idx = RNG.integers(0, len(o), size=(n, len(o)))
    bs = o[idx].mean(1)
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def perm_p(x, y, n=2000):
    """two-sided permutation p for Spearman(x, y)."""
    obs = spearmanr(x, y)[0]
    cnt = 0
    for _ in range(n):
        if abs(spearmanr(x, RNG.permutation(y))[0]) >= abs(obs):
            cnt += 1
    return round(float((cnt + 1) / (n + 1)), 4)


def main():
    t0 = time.time()
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    nG = len(sym)

    sig = {"Zhu_OneK1K": z["Z1"].astype(float), "GSE78840": z["Z2"].astype(float)}
    d = pd.read_parquet(AGE / "CD4_AGE_EFFECTS.parquet")
    t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE275067_disc"] = t.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    r = pd.read_parquet(AGE / "CD4_AGE_REPLICATION.parquet")
    t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE271896_rep"] = t2.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    c = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
    sig["CIMA_CD4"] = c.set_index("gene_symbol")["V2B_beta"].reindex(sym).fillna(0).to_numpy(float)
    f = pd.read_csv("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv", usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    th = pd.read_csv(SUP / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
    for con in th.contrast.unique():
        sub = th[th.contrast == con].drop_duplicates("variable")
        sig["Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")] = sub.set_index("variable")["zscore"].reindex(sym).fillna(0).to_numpy(float)
    W = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in AGE6])
    Wref = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in REF2])

    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    B = np.zeros((len(mods), nG))
    for i, mn in enumerate(mods):
        ii = [sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix]
        B[i, ii] = 1.0 / np.sqrt(len(ii))
    Wm = strict_proj_apply(B, W)

    # ---- Zhu screen ----
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    target_cats = [str(x) for x in M["target_cats"]]
    tcodes = M["target_codes"]
    zhu = {}
    for ci, cn in enumerate(CONDS):
        sel = np.flatnonzero(cc == ci)
        tn = np.array([target_cats[tcodes[s]] for s in sel])
        A = np.asarray(X[sel], dtype=float)
        S = A @ W.T
        Sm = A @ Wm.T
        zhu[cn] = dict(tn=tn, t2i={t_: i for i, t_ in enumerate(tn)}, cons=pd.Series(zcons(S), index=tn),
                       cons_mod=pd.Series(zcons(Sm), index=tn), S=S, Sm=Sm, A=A)
    res = {"panels": {}, "cross_screen": {}, "positive_control": {}}

    # ======================= (1) GSE218985 =======================
    BASE = EXT / "gse218985"

    def donor_pseudobulk(dd):
        feat = pd.read_csv(BASE / dd / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
        Mm = mmread(BASE / dd / "matrix.mtx.gz").tocsc()
        gi = np.flatnonzero(feat.type.to_numpy() == "CRISPR Guide Capture")
        gene_i = np.flatnonzero(feat.type.to_numpy() == "Gene Expression")
        G = Mm[gi].toarray()
        tot = G.sum(0); am = G.argmax(0); mx = G.max(0)
        ok = (tot >= 2) & (mx >= 0.5 * tot)
        lab = feat.name.to_numpy()[gi][am][ok]
        Gg = Mm[gene_i][:, ok].tocsc()
        gsym = feat.name.to_numpy()[gene_i]
        idx = np.array([sym2ix.get(s, -1) for s in gsym])
        rows = np.array([np.flatnonzero(idx == j)[0] if (idx == j).any() else -1 for j in range(nG)])
        lib = np.asarray(Gg.sum(0)).ravel()
        P = {}
        for g in sorted(set(lab)):
            cols = np.flatnonzero(lab == g)
            if len(cols) < 5:
                continue
            v = np.asarray(Gg[:, cols].sum(1)).ravel() / lib[cols].sum() * 1e4
            vv = np.log2(v[rows.clip(0)] + 1.0); vv[rows < 0] = 0.0
            P[g] = vv
        P = pd.DataFrame(P).T
        ntg = [g for g in P.index if g.startswith("NT_")]
        base = P.loc[ntg].mean(0)
        tgts = {}
        for g in P.index:
            if g.startswith("NT_"):
                continue
            tg = g.rsplit("_", 1)[0]
            tgts.setdefault(tg, []).append(P.loc[g] - base)
        T = pd.DataFrame({tg: pd.concat(v, axis=1).mean(1) for tg, v in tgts.items()}).T
        ncell = {g: int(np.sum(lab == g)) for g in sorted(set(lab))}
        return T, int(ok.sum()), ncell

    don = {}
    p1 = {"per_donor": {}, "donor_donor": {}}
    for dd in ["D1", "D2", "D3"]:
        T, ncell, ncg = donor_pseudobulk(dd)
        don[dd] = T
        S = T.to_numpy() @ W.T
        Sm = T.to_numpy() @ Wm.T
        M6 = rho_mat(S); M6m = rho_mat(Sm)
        p1["per_donor"][dd] = dict(n_cells_assigned=ncell, n_targets=int(T.shape[0]), **stat6(M6),
                                   mod_mean=round(float(M6m[IU].mean()), 4), mod_min=round(float(M6m[IU].min()), 4),
                                   mod_max=round(float(M6m[IU].max()), 4), mod_mat=np.round(M6m, 3).tolist())
        print("GSE218985", dd, "cells", ncell, "raw", p1["per_donor"][dd]["mean"], "mod", p1["per_donor"][dd]["mod_mean"], round(time.time() - t0, 1), flush=True)
    common = sorted(set.intersection(*[set(T.index) for T in don.values()]))
    A218 = np.stack([don[dd].loc[common].to_numpy() for dd in ["D1", "D2", "D3"]]).mean(0)
    S = A218 @ W.T; Sm = A218 @ Wm.T
    M6 = rho_mat(S); M6m = rho_mat(Sm)
    p1["pooled"] = dict(n_targets=len(common), targets=common, **stat6(M6), mod_mean=round(float(M6m[IU].mean()), 4),
                        mod_min=round(float(M6m[IU].min()), 4), mod_max=round(float(M6m[IU].max()), 4),
                        mod_mat=np.round(M6m, 3).tolist(), boot_ci_raw=boot_mean_ci(M6), boot_ci_mod=boot_mean_ci(M6m))
    # arcsin prediction on pooled panel
    Ac = A218 - A218.mean(0)
    C218 = (Ac.T @ Ac) / (len(common) - 1)
    pr = arcsin_pred(C218, W)
    p1["arcsin"] = dict(raw_r=round(float(np.corrcoef(M6[IU], pr[IU])[0, 1]), 4),
                        raw_rmse=round(float(np.sqrt(np.mean((M6[IU] - pr[IU]) ** 2))), 4),
                        pred_mean=round(float(pr[IU].mean()), 4))
    # donor-donor same-source reliability
    rel = {"raw": [], "mod": []}
    for a, b in [("D1", "D2"), ("D1", "D3"), ("D2", "D3")]:
        sa = don[a].loc[common].to_numpy() @ W.T; sb = don[b].loc[common].to_numpy() @ W.T
        sam = don[a].loc[common].to_numpy() @ Wm.T; sbm = don[b].loc[common].to_numpy() @ Wm.T
        rel["raw"].append([round(float(spearmanr(sa[:, k], sb[:, k])[0]), 4) for k in range(6)])
        rel["mod"].append([round(float(spearmanr(sam[:, k], sbm[:, k])[0]), 4) for k in range(6)])
    p1["donor_donor"] = dict(pairs=["D1-D2", "D1-D3", "D2-D3"], raw=rel["raw"], mod=rel["mod"],
                             raw_mean_by_source=np.round(np.mean(rel["raw"], 0), 4).tolist(),
                             mod_mean_by_source=np.round(np.mean(rel["mod"], 0), 4).tolist())
    # top consensus targets
    c218 = zcons(S); c218m = zcons(Sm)
    o = np.argsort(-c218)
    p1["top_targets"] = dict(top=[(common[i], round(float(c218[i]), 3)) for i in o[:6]],
                             bottom=[(common[i], round(float(c218[i]), 3)) for i in o[-6:]],
                             top_mod=[(common[i], round(float(c218m[i]), 3)) for i in np.argsort(-c218m)[:6]])
    res["panels"]["GSE218985_crispri_perturbseq"] = p1
    print("GSE218985 pooled raw", p1["pooled"]["mean"], "mod", p1["pooled"]["mod_mean"], "arcsin", p1["arcsin"], flush=True)

    # ======================= (2) bulk arrayed validation =======================
    BULK = EXT / "gse314342_geo"

    def load_bulk(f):
        df = pd.read_csv(f, usecols=lambda c: c in ("gene_id", "gene_name") or c.endswith("_cpm"))
        cols = [c for c in df.columns if c.endswith("_cpm")]
        syms = df["gene_name"].astype(str).to_numpy()
        out = {}
        for j, c in enumerate(cols):
            s = pd.Series(df[c].to_numpy(float), index=syms); s = s[~s.index.duplicated()]
            out[c[:-4]] = s.reindex(sym).fillna(0.0).to_numpy(float)
        return out

    allv = {}
    for f in sorted(glob.glob(str(BULK / "*.csv.gz"))):
        if "Tact_cluster" in f:
            continue
        allv.update(load_bulk(f))
    lab = pd.DataFrame({"lab": list(allv.keys())})
    lab["donor"] = lab.lab.str.extract(r"(Donor[A-Za-z0-9]+)")
    lab["target"] = lab.lab.str.extract(r"_(NTC\d*|[A-Z0-9]+(?:-\d+)?)$")[0].str.replace(r"-\d+$", "", regex=True)
    lab["is_ntc"] = lab.target.str.startswith("NTC")
    L = np.stack([np.log2(allv[l] + 1.0) for l in lab.lab])
    recs = {}
    for dn, g in lab.groupby("donor"):
        idx = g.index.to_numpy(); ntc = idx[g.is_ntc.to_numpy()]
        if len(ntc) == 0:
            continue
        base = L[ntc].mean(0)
        for tg, gg in g[~g.is_ntc].groupby("target"):
            recs.setdefault(tg, {})[dn] = L[gg.index.to_numpy()].mean(0) - base
    bt = sorted(recs)
    Ab = np.stack([np.stack(list(recs[tg].values())).mean(0) for tg in bt])
    Sb = Ab @ W.T; Sbm = Ab @ Wm.T
    M6b = rho_mat(Sb); M6bm = rho_mat(Sbm)
    p2 = dict(n_targets=len(bt), targets=bt, n_donors={tg: len(recs[tg]) for tg in bt},
              **stat6(M6b), mod_mean=round(float(M6bm[IU].mean()), 4), mod_min=round(float(M6bm[IU].min()), 4),
              mod_max=round(float(M6bm[IU].max()), 4), mod_mat=np.round(M6bm, 3).tolist(),
              boot_ci_raw=boot_mean_ci(M6b), boot_ci_mod=boot_mean_ci(M6bm),
              per_donor_pooled={})
    # donor-level cross-source mean (donors with >=5 targets)
    for dn in sorted(set(lab.donor)):
        have = [tg for tg in bt if dn in recs[tg]]
        if len(have) >= 5:
            Ad = np.stack([recs[tg][dn] for tg in have])
            p2["per_donor_pooled"][dn] = dict(n_targets=len(have), raw=round(float(rho_mat(Ad @ W.T)[IU].mean()), 4),
                                              mod=round(float(rho_mat(Ad @ Wm.T)[IU].mean()), 4))
    res["panels"]["bulk_arrayed_GSE314342"] = p2
    print("bulk raw", p2["mean"], "mod", p2["mod_mean"], "per donor", p2["per_donor_pooled"], round(time.time() - t0, 1), flush=True)

    # ======================= (3) GSE276097 IL2RA FACS =======================
    x = pd.read_excel(EXT / "gse276097" / "GSE276097_S1_all_screens_gene_summary.xlsx").set_index("id")
    p3 = {"contexts": {}}
    for gc in ["Resting_Teff", "Stimulated_Teff", "Resting_Treg"]:
        ph_all = x["pos|lfc." + gc]
        entry = {}
        for cn in CONDS:
            tn = zhu[cn]["tn"]; t2i = zhu[cn]["t2i"]
            sh = [g_ for g_ in x.index if g_ in t2i]
            pv = ph_all.loc[sh].to_numpy(float)
            idx = [t2i[g_] for g_ in sh]
            S = zhu[cn]["S"][idx]; Sm = zhu[cn]["Sm"][idx]
            cons = zhu[cn]["cons"].loc[sh].to_numpy(); consm = zhu[cn]["cons_mod"].loc[sh].to_numpy()
            entry[cn] = dict(n=len(sh),
                             per_source={AGE6[k]: round(float(spearmanr(S[:, k], pv)[0]), 4) for k in range(6)},
                             per_source_mod={AGE6[k]: round(float(spearmanr(Sm[:, k], pv)[0]), 4) for k in range(6)},
                             cons=round(float(spearmanr(cons, pv)[0]), 4), cons_mod=round(float(spearmanr(consm, pv)[0]), 4),
                             p_cons=perm_p(cons, pv, 1000), p_cons_mod=perm_p(consm, pv, 1000))
        p3["contexts"][gc] = entry
        print("GSE276097", gc, {cn: (entry[cn]["cons"], entry[cn]["cons_mod"], entry[cn]["p_cons"]) for cn in CONDS}, flush=True)
    p3["n_genes"] = int(len(x))
    p3["lfc_range"] = [round(float(x["pos|lfc.Stimulated_Teff"].min()), 3), round(float(x["pos|lfc.Stimulated_Teff"].max()), 3)]
    res["panels"]["GSE276097_facs_il2ra"] = p3

    # ======================= (4) GSE241933 CCR7 FACS =======================
    p4 = {"screens": {}}
    for fn, nm in [("GSE241933_CRISPRi.TF.CCR7.counts.table.csv.gz", "CRISPRi_TF_CCR7"),
                   ("GSE241933_CRISPRa.TF.CCR7.counts.table.csv.gz", "CRISPRa_TF_CCR7"),
                   ("GSE241933_CRISPR.TFome.ko.without.BATF3.counts.table.csv.gz", "TFomeKO_noBATF3_CCR7"),
                   ("GSE241933_CRISPR.TFome.ko.with.BATF3.counts.table.csv.gz", "TFomeKO_withBATF3_CCR7")]:
        df = pd.read_csv(G241 / fn)
        low = [c_ for c_ in df.columns if c_.startswith("Low")]
        high = [c_ for c_ in df.columns if c_.startswith("High")]
        df["gene"] = df.gRNA.str.rsplit("_", n=1).str[0]
        df["lfc"] = np.log2((df[high].sum(1) + 0.5) / (df[low].sum(1) + 0.5))
        g = df.groupby("gene")["lfc"].agg(["mean", "count"])
        g = g[g["count"] >= 2]
        e = {"n_genes": int(len(g)), "n_guides": int(len(df)),
             "lfc_range": [round(float(g["mean"].min()), 3), round(float(g["mean"].max()), 3)]}
        for cn in CONDS:
            t2i = zhu[cn]["t2i"]
            sh = [g_ for g_ in g.index if g_ in t2i and g_ in sym2ix]
            pv = g.loc[sh, "mean"].to_numpy(float)
            idx = [t2i[g_] for g_ in sh]
            S = zhu[cn]["S"][idx]; Sm = zhu[cn]["Sm"][idx]
            cons = zhu[cn]["cons"].loc[sh].to_numpy(); consm = zhu[cn]["cons_mod"].loc[sh].to_numpy()
            e[cn] = dict(n=len(sh),
                         per_source={AGE6[k]: round(float(spearmanr(S[:, k], pv)[0]), 4) for k in range(6)},
                         per_source_mod={AGE6[k]: round(float(spearmanr(Sm[:, k], pv)[0]), 4) for k in range(6)},
                         cons=round(float(spearmanr(cons, pv)[0]), 4), cons_mod=round(float(spearmanr(consm, pv)[0]), 4),
                         p_cons=perm_p(cons, pv, 1000), p_cons_mod=perm_p(consm, pv, 1000),
                         th2th1={REF2[j]: round(float(spearmanr(pv, sig[REF2[j]][[sym2ix[g_] for g_ in sh]])[0]), 4) for j in range(2)})
        e["top"] = g.sort_values("mean", ascending=False).head(8)["mean"].round(3).to_dict()
        e["bottom"] = g.sort_values("mean").head(8)["mean"].round(3).to_dict()
        p4["screens"][nm] = e
        print("GSE241933", nm, "n", e["n_genes"], {cn: (e[cn]["cons"], e[cn]["p_cons"]) for cn in CONDS}, flush=True)
    res["panels"]["GSE241933_facs_ccr7"] = p4

    # ======================= cross-screen transfer =======================
    cs = {}
    for cn in CONDS:
        t2i = zhu[cn]["t2i"]
        # vs GSE218985
        sh = [t_ for t_ in common if t_ in t2i]
        idx = [t2i[t_] for t_ in sh]
        jj = [common.index(t_) for t_ in sh]
        sz = zhu[cn]["S"][idx]; szm = zhu[cn]["Sm"][idx]
        sb = S[jj]; sbm = Sm[jj]
        cz = zhu[cn]["cons"].loc[sh].to_numpy(); czm = zhu[cn]["cons_mod"].loc[sh].to_numpy()
        cb = zcons(sb); cbm = zcons(sbm)
        top_z = set(zhu[cn]["cons"].loc[sh].sort_values(ascending=False).index[:10])
        top_b = set(pd.Series(cb, index=sh).sort_values(ascending=False).index[:10])
        cs.setdefault("zhu_vs_GSE218985", {})[cn] = dict(
            n=len(sh),
            same_source_raw={AGE6[k]: round(float(spearmanr(sz[:, k], sb[:, k])[0]), 4) for k in range(6)},
            same_source_mod={AGE6[k]: round(float(spearmanr(szm[:, k], sbm[:, k])[0]), 4) for k in range(6)},
            consensus_raw=round(float(spearmanr(cz, cb)[0]), 4), consensus_mod=round(float(spearmanr(czm, cbm)[0]), 4),
            p_consensus_raw=perm_p(cz, cb, 1000), p_consensus_mod=perm_p(czm, cbm, 1000),
            top10_overlap=len(top_z & top_b), top10_expected=round(10 * 10 / len(sh), 2))
        # vs bulk
        sh2 = [t_ for t_ in bt if t_ in t2i]
        idx2 = [t2i[t_] for t_ in sh2]
        jj2 = [bt.index(t_) for t_ in sh2]
        sz2 = zhu[cn]["S"][idx2]; szm2 = zhu[cn]["Sm"][idx2]
        sb2 = Sb[jj2]; sbm2 = Sbm[jj2]
        cs.setdefault("zhu_vs_bulk_arrayed", {})[cn] = dict(
            n=len(sh2),
            same_source_raw={AGE6[k]: round(float(spearmanr(sz2[:, k], sb2[:, k])[0]), 4) for k in range(6)},
            same_source_mod={AGE6[k]: round(float(spearmanr(szm2[:, k], sbm2[:, k])[0]), 4) for k in range(6)},
            consensus_raw=round(float(spearmanr(zhu[cn]["cons"].loc[sh2].to_numpy(), zcons(sb2))[0]), 4),
            consensus_mod=round(float(spearmanr(zhu[cn]["cons_mod"].loc[sh2].to_numpy(), zcons(sbm2))[0]), 4))
    res["cross_screen"] = cs

    # ---- same-source cross-screen correlations on the 24 GSE218985 targets (descriptive) ----
    # (re-run from donor matrices stored in don; Zhu screen only, no consensus overlap significance claimed)
    for cn in CONDS:
        t2i = zhu[cn]["t2i"]
        sh = [t_ for t_ in common if t_ in t2i]
        idx = [t2i[t_] for t_ in sh]; jj = [common.index(t_) for t_ in sh]
        sz = zhu[cn]["S"][idx]; sb = S[jj]
        szm = zhu[cn]["Sm"][idx]; sbm = Sm[jj]
        cs["zhu_vs_GSE218985"][cn]["same_source_raw_all24"] = {AGE6[k]: round(float(spearmanr(sz[:, k], sb[:, k])[0]), 4) for k in range(6)}
        cs["zhu_vs_GSE218985"][cn]["same_source_mod_all24"] = {AGE6[k]: round(float(spearmanr(szm[:, k], sbm[:, k])[0]), 4) for k in range(6)}
        cs["zhu_vs_GSE218985"][cn]["cross_source_mean_raw"] = round(float(np.corrcoef(np.stack([rankdata(sz[:, k]) for k in range(6)] + [rankdata(sb[:, k]) for k in range(6)], 1).T)[:6, 6:].mean()), 4)
        cs["zhu_vs_GSE218985"][cn]["cross_source_mean_mod"] = round(float(np.corrcoef(np.stack([rankdata(szm[:, k]) for k in range(6)] + [rankdata(sbm[:, k]) for k in range(6)], 1).T)[:6, 6:].mean()), 4)
    res["positive_control"]["th2th1_vs_facs"] = {
        "GSE241933": {nm: {cn: p4["screens"][nm][cn]["th2th1"] for cn in CONDS} for nm in p4["screens"]}}
    # GSE276097 vs Th2Th1 refs
    for gc in ["Resting_Teff", "Stimulated_Teff", "Resting_Treg"]:
        for cn in CONDS:
            sh = [g_ for g_ in x.index if g_ in zhu[cn]["t2i"] and g_ in sym2ix]
            gidx = [sym2ix[g_] for g_ in sh]
            pv = x.loc[sh, "pos|lfc." + gc].to_numpy(float)
            res["positive_control"]["th2th1_vs_facs"].setdefault("GSE276097", {}).setdefault(gc, {})[cn] = {
                REF2[j]: round(float(spearmanr(pv, sig[REF2[j]][gidx])[0]), 4) for j in range(2)}
    res["meta"] = dict(script="55_v4_panels.py", elapsed_s=round(time.time() - t0, 1), axis_genes=nG,
                       note="GSE218985 donors D1-D3 CRISPRi; bulk arrayed GSE314342 GEO suppl Donor5-10; GSE276097 pos|lfc; GSE241933 Low vs High log2 ratio")
    (OUT / "screen_v4.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT / "screen_v4.json", "elapsed", res["meta"]["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
