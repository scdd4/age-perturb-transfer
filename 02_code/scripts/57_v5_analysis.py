"""Step 57 — v5: independent genome-scale Perturb-seq replication (GSE249595, Jurkat E6 CRISPRi CROP-seq,
Song 2025 Nat Cell Biol), independent external-anchor test (GSE143214 naive CD4 scRNA; GSE181005 TCM bulk),
and cross-platform convergent target analysis (GSE218985 x Zhu screen; Jurkat x Zhu screen).

Reads  01_data/derived/jurkat_logfc_5116.npz (from 56_jurkat_parse.py), arrays.npz,
       screen_logfc_5116.npy + meta, screen_scores.npz, screen_v4.json,
       oa35 CD4_AGE_MODULES_V2.parquet, signature sources, GSE143214 pseudobulk pkl, GSE181005 counts
Writes 04_results/tables/screen_v5.json
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
EXT = ROOT / "01_data" / "raw_ext"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
SUP = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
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


def perm_p(x, y, n=1000):
    obs = spearmanr(x, y)[0]
    cnt = 0
    for _ in range(n):
        if abs(spearmanr(x, RNG.permutation(y))[0]) >= abs(obs):
            cnt += 1
    return round(float((cnt + 1) / (n + 1)), 4)


def build_sig(sym):
    z = np.load(D / "arrays.npz", allow_pickle=True)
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
    return sig


def main():
    t0 = time.time()
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    nG = len(sym)
    sig = build_sig(sym)
    W = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in AGE6])
    Wref = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in REF2])
    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    B = np.zeros((len(mods), nG))
    for i, mn in enumerate(mods):
        ii = [sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix]
        B[i, ii] = 1.0 / np.sqrt(len(ii))
    Wm = strict_proj_apply(B, W)

    res = {"jurkat": {}, "anchor": {}, "convergence": {}, "cross_screen": {}}

    # =================== A. GSE249595 Jurkat panel ===================
    J = np.load(D / "jurkat_logfc_5116.npz", allow_pickle=True)
    jt = [str(x) for x in J["targets"]]
    jt2i = {t: i for i, t in enumerate(jt)}
    nT = len(jt)
    res["jurkat"]["meta"] = dict(n_targets=nT, n_axis_genes=nG,
                                 qc=[str(x) for x in J["qc"]])
    for cn in ["untreated", "activated"]:
        A = J[f"A_{cn}"].astype(np.float64)
        S = A @ W.T
        Sm = A @ Wm.T
        M6 = rho_mat(S); M6m = rho_mat(Sm)
        p = dict(N=int(J[f"N_{cn}"]), ncell_median=float(np.median(J[f"ncell_{cn}"])),
                 ncell_ge10=int((J[f"ncell_{cn}"] >= 10).sum()),
                 **stat6(M6), mod_mean=round(float(M6m[IU].mean()), 4), mod_min=round(float(M6m[IU].min()), 4),
                 mod_max=round(float(M6m[IU].max()), 4), mod_mat=np.round(M6m, 3).tolist(),
                 boot_ci_raw=boot_mean_ci(M6), boot_ci_mod=boot_mean_ci(M6m))
        # arcsin prediction
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (nT - 1)
        pr = arcsin_pred(C, W); prm = arcsin_pred(C, Wm)
        p["arcsin"] = dict(raw_r=round(float(np.corrcoef(M6[IU], pr[IU])[0, 1]), 4),
                           raw_rmse=round(float(np.sqrt(np.mean((M6[IU] - pr[IU]) ** 2))), 4),
                           mod_r=round(float(np.corrcoef(M6m[IU], prm[IU])[0, 1]), 4),
                           mod_rmse=round(float(np.sqrt(np.mean((M6m[IU] - prm[IU]) ** 2))), 4),
                           pred_mean=round(float(pr[IU].mean()), 4), pred_mean_mod=round(float(prm[IU].mean()), 4))
        # nulls: gene-strata permutation (control expression mean x across-target SD, 6x6 strata), 200 draws
        ctrl = J[f"nt_only_mean_{cn}"].astype(float)
        gsd = A.std(0)
        def dec(v):
            return np.argsort(np.argsort(v)) * 6 // len(v)
        ids = dec(ctrl) * 6 + dec(gsd)
        groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]
        null = []
        for _ in range(200):
            perm = np.arange(nG)
            for g in groups:
                perm[g] = RNG.permutation(g)
            null.append(rho_mat(A @ W[:, perm].T)[IU].mean())
        null = np.asarray(null)
        p["null_genestrata"] = dict(n=200, mean=round(float(null.mean()), 4), q95=round(float(np.quantile(null, 0.95)), 4),
                                    p=round(float((1 + (null >= p["mean"]).sum()) / 201), 4))
        R6 = np.stack([rankdata(S[:, i]) for i in range(6)], 1)
        R6 = (R6 - R6.mean(0)) / R6.std(0)
        tl = []
        for _ in range(200):
            perm = RNG.permutation(nT)
            tl.append(np.mean([np.corrcoef(R6[:, i], R6[perm, j])[0, 1] for i in range(6) for j in range(i + 1, 6)]))
        tl = np.asarray(tl)
        p["null_targetlabel"] = dict(n=200, mean=round(float(tl.mean()), 4), q95=round(float(np.quantile(tl, 0.95)), 4),
                                     p=round(float((1 + (tl >= p["mean"]).sum()) / 201), 4))
        # split-half (channels 1-8 vs 9-16)
        A1 = J[f"A_{cn}_h1"].astype(np.float64); A2 = J[f"A_{cn}_h2"].astype(np.float64)
        S1 = A1 @ W.T; S2 = A2 @ W.T
        S1m = A1 @ Wm.T; S2m = A2 @ Wm.T
        sh = {"raw": [round(float(spearmanr(S1[:, k], S2[:, k])[0]), 4) for k in range(6)],
              "mod": [round(float(spearmanr(S1m[:, k], S2m[:, k])[0]), 4) for k in range(6)]}
        sh["raw_mean"] = round(float(np.mean(sh["raw"])), 4); sh["mod_mean"] = round(float(np.mean(sh["mod"])), 4)
        # half-level cross-source means
        sh["h1_raw_mean"] = round(float(rho_mat(S1)[IU].mean()), 4); sh["h2_raw_mean"] = round(float(rho_mat(S2)[IU].mean()), 4)
        sh["h1_mod_mean"] = round(float(rho_mat(S1m)[IU].mean()), 4); sh["h2_mod_mean"] = round(float(rho_mat(S2m)[IU].mean()), 4)
        p["split_half"] = sh
        # lambda sensitivity
        lam = {}
        for l in ["0.1", "1.0", "10.0"]:
            Al = J[f"A_{cn}_lam{l}"].astype(np.float64)
            Sl = Al @ W.T
            lam[l] = dict(mean=round(float(rho_mat(Sl)[IU].mean()), 4),
                          corr_vs_lam1_raw=round(float(np.corrcoef(rankdata(Sl[:, 0]), rankdata(S[:, 0]))[0, 1]), 4),
                          corr_vs_lam1_all=round(float(np.mean([np.corrcoef(rankdata(Sl[:, k]), rankdata(S[:, k]))[0, 1] for k in range(6)])), 4))
        p["lambda_sensitivity"] = lam
        # on-target knockdown QC
        ont = J[f"ontarget_{cn}"].astype(float); ontz = J[f"ontarget_z_{cn}"].astype(float); ontp = J[f"ontarget_p_{cn}"].astype(float)
        p["ontarget"] = dict(median=round(float(np.median(ont)), 4), frac_negative=round(float((ont < 0).mean()), 4),
                             frac_p05=round(float((ontp < 0.05).mean()), 4), n=int(nT),
                             median_z=round(float(np.median(ontz)), 4))
        # consensus targets
        c_ = zcons(S); cm_ = zcons(Sm)
        o = np.argsort(-c_)
        p["top_targets"] = dict(top=[(jt[i], round(float(c_[i]), 3)) for i in o[:15]],
                                bottom=[(jt[i], round(float(c_[i]), 3)) for i in o[-15:]],
                                top_mod=[(jt[i], round(float(cm_[i]), 3)) for i in np.argsort(-cm_)[:15]],
                                bottom_mod=[(jt[i], round(float(cm_[i]), 3)) for i in np.argsort(cm_)[:15]])
        # percentile of named targets
        rk = pd.Series(c_).rank(pct=True).to_numpy()
        named = ["KLF2", "BHLHE40", "DNMT1", "MYB", "BATF", "GABPA", "HIC1", "JUN", "BATF3", "NFATC3", "FOXD2", "NR1D1", "JAK3", "IL2RA", "FOXP1", "ETS1", "GATA3", "IRF1", "IRF4", "STAT5A", "RELA", "MED12", "MBD2", "TNFAIP3", "YY1", "ZNF217", "KMT2A", "HIVEP2", "ATXN7L3", "CBFB", "FOXK1", "IRF2", "KMT2A"]
        p["named"] = {g: dict(z=round(float(c_[jt2i[g]]), 3), pct=round(float(rk[jt2i[g]]), 4), z_mod=round(float(cm_[jt2i[g]]), 3))
                      for g in dict.fromkeys(named) if g in jt2i}
        # positive control: Th2/Th1 refs cross-source agreement
        Sr = A @ Wref.T
        p["th2th1_ref_corr"] = round(float(spearmanr(Sr[:, 0], Sr[:, 1])[0]), 4)
        res["jurkat"][cn] = p
        print("Jurkat", cn, "N", p["N"], "raw", p["mean"], "mod", p["mod_mean"], "arcsin r", p["arcsin"]["raw_r"],
              "null p", p["null_genestrata"]["p"], p["null_targetlabel"]["p"], "split raw", sh["raw_mean"], "mod", sh["mod_mean"],
              "ontarget med", p["ontarget"]["median"], round(time.time() - t0, 1), flush=True)

    # condition-to-condition transfer within Jurkat (untreated vs activated)
    Su = J["A_untreated"].astype(np.float64) @ W.T; Sa = J["A_activated"].astype(np.float64) @ W.T
    Sum = J["A_untreated"].astype(np.float64) @ Wm.T; Sam = J["A_activated"].astype(np.float64) @ Wm.T
    res["jurkat"]["cond_transfer"] = dict(
        same_source_raw={AGE6[k]: round(float(spearmanr(Su[:, k], Sa[:, k])[0]), 4) for k in range(6)},
        same_source_mod={AGE6[k]: round(float(spearmanr(Sum[:, k], Sam[:, k])[0]), 4) for k in range(6)},
        consensus_raw=round(float(spearmanr(zcons(Su), zcons(Sa))[0]), 4),
        consensus_mod=round(float(spearmanr(zcons(Sum), zcons(Sam))[0]), 4))
    print("Jurkat cond transfer", res["jurkat"]["cond_transfer"], flush=True)

    # =================== B. cross-screen: Jurkat vs Zhu ===================
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]; target_cats = [str(x) for x in M["target_cats"]]; tcodes = M["target_codes"]
    zhu = {}
    for ci, cn in enumerate(CONDS):
        sel = np.flatnonzero(cc == ci)
        tn = np.array([target_cats[tcodes[s]] for s in sel])
        A = np.asarray(X[sel], dtype=np.float64)
        S = A @ W.T; Sm = A @ Wm.T
        zhu[cn] = dict(tn=tn, t2i={t: i for i, t in enumerate(tn)}, S=S, Sm=Sm, cons=zcons(S), cons_mod=zcons(Sm), A=A)

    # per-target consensus matrices for convergence analysis
    cs = {}
    for jc in ["untreated", "activated"]:
        Aj = J[f"A_{jc}"].astype(np.float64)
        Sj = Aj @ W.T; Sjm = Aj @ Wm.T
        cj = zcons(Sj); cjm = zcons(Sjm)
        for cn in CONDS:
            t2i = zhu[cn]["t2i"]
            common = [t for t in jt if t in t2i]
            ij = [jt2i[t] for t in common]; iz = [t2i[t] for t in common]
            sz = zhu[cn]["S"][iz]; szm = zhu[cn]["Sm"][iz]
            sb = Sj[ij]; sbm = Sjm[ij]
            cz = zhu[cn]["cons"][iz]; czm = zhu[cn]["cons_mod"][iz]
            cb = cj[ij]; cbm = cjm[ij]
            top_z = set(np.array(common)[np.argsort(-cz)[:10]]); top_b = set(np.array(common)[np.argsort(-cb)[:10]])
            bot_z = set(np.array(common)[np.argsort(cz)[:10]]); bot_b = set(np.array(common)[np.argsort(cb)[:10]])
            e = dict(n=len(common),
                     same_source_raw={AGE6[k]: round(float(spearmanr(sz[:, k], sb[:, k])[0]), 4) for k in range(6)},
                     same_source_mod={AGE6[k]: round(float(spearmanr(szm[:, k], sbm[:, k])[0]), 4) for k in range(6)},
                     consensus_raw=round(float(spearmanr(cz, cb)[0]), 4), consensus_mod=round(float(spearmanr(czm, cbm)[0]), 4),
                     p_consensus_raw=perm_p(cz, cb, 1000), p_consensus_mod=perm_p(czm, cbm, 1000),
                     top10_overlap=len(top_z & top_b), top10_expected=round(10 * 10 / len(common), 2),
                     bottom10_overlap=len(bot_z & bot_b),
                     cross_source_mean_raw=round(float(np.corrcoef(np.stack([rankdata(sz[:, k]) for k in range(6)] + [rankdata(sb[:, k]) for k in range(6)], 1).T)[:6, 6:].mean()), 4),
                     cross_source_mean_mod=round(float(np.corrcoef(np.stack([rankdata(szm[:, k]) for k in range(6)] + [rankdata(sbm[:, k]) for k in range(6)], 1).T)[:6, 6:].mean()), 4))
            e["same_source_raw_mean"] = round(float(np.mean(list(e["same_source_raw"].values()))), 4)
            e["same_source_mod_mean"] = round(float(np.mean(list(e["same_source_mod"].values()))), 4)
            cs.setdefault(f"zhu_vs_jurkat_{jc}", {})[cn] = e
            print("cross", jc, cn, "n", len(common), "same-src raw", e["same_source_raw_mean"], "mod", e["same_source_mod_mean"],
                  "cons", e["consensus_raw"], e["consensus_mod"], "top10", e["top10_overlap"], round(time.time() - t0, 1), flush=True)
    res["cross_screen"] = cs

    # =================== C. convergence: GSE218985 x Zhu (11 shared targets) ===================
    v4 = json.loads((OUT / "screen_v4.json").read_text(encoding="utf-8"))
    tt = v4["panels"]["GSE218985_crispri_perturbseq"]["top_targets"]
    g218 = dict(tt["top"]); g218.update(dict(tt["bottom"]))
    zs = np.load(OUT / "screen_scores.npz", allow_pickle=True)
    znames = [str(x) for x in zs["names"]]
    conv = {"GSE218985_x_Zhu": {}}
    for cn in CONDS:
        tn = [str(x) for x in zs[cn + "_target"]]
        idx = {g: i for i, g in enumerate(tn)}
        S = zs[cn + "_score"].astype(float)
        Z = (S[:6] - S[:6].mean(1, keepdims=True)) / np.maximum(S[:6].std(1, keepdims=True), 1e-12)
        cons = Z.mean(0); rk = pd.Series(cons).rank(pct=True).to_numpy()
        common = [g for g in g218 if g in idx]
        a = np.array([g218[g] for g in common]); b = np.array([cons[idx[g]] for g in common])
        conv["GSE218985_x_Zhu"][cn] = dict(
            n=len(common), targets=common, spearman=round(float(spearmanr(a, b)[0]), 4),
            p=perm_p(a, b, 1000),
            zhu_cons_z={g: round(float(cons[idx[g]]), 3) for g in common},
            zhu_pct={g: round(float(rk[idx[g]]), 4) for g in common},
            gse218985_z={g: float(g218[g]) for g in common},
            bottom3_shared=sorted(common, key=lambda g: cons[idx[g]])[:3],
            top3_shared=sorted(common, key=lambda g: -cons[idx[g]])[:3])
        print("conv", cn, "n", len(common), "rho", conv["GSE218985_x_Zhu"][cn]["spearman"], "p", conv["GSE218985_x_Zhu"][cn]["p"], flush=True)
    # DNMT1 present in Zhu?
    conv["DNMT1_in_zhu"] = {cn: ("DNMT1" in set(str(x) for x in zs[cn + "_target"])) for cn in CONDS}
    res["convergence"] = conv

    # =================== D. independent external anchor test ===================
    P = pd.read_pickle(EXT / "gse143214" / "pseudobulk_tpm_5116.pkl")
    Lp = np.log2(P + 1)
    yo = [c for c in Lp.columns if c.startswith("Young_")]; oo = [c for c in Lp.columns if c.startswith("Old_")]
    b143 = (Lp[oo].mean(1) - Lp[yo].mean(1)).fillna(0).to_numpy(float)
    m = pd.read_csv(EXT / "gse181005" / "entrez2sym.tsv", sep="\t", header=None, names=["eid", "sym"], dtype={"eid": str})
    e2s = dict(zip(m.eid, m.sym))
    out = {}
    for fn in sorted(glob.glob(str(EXT / "gse181005" / "x" / "*.csv.gz"))):
        dd = pd.read_csv(fn, header=None, names=["id", "cnt"], skiprows=1)
        dd["sym"] = dd["id"].astype(str).map(e2s); dd = dd.dropna(subset=["sym"])
        out[os.path.basename(fn).replace("GSM", "").split("_", 1)[1].replace(".csv.gz", "")] = dd.groupby("sym")["cnt"].sum()
    Xb = pd.DataFrame(out).reindex(sym)
    Lb = np.log2(Xb / Xb.sum(0) * 1e6 + 1)
    yc = [c for c in Lb.columns if c.startswith("HD_UN")]; oc = [c for c in Lb.columns if c.startswith("HD_OV")]
    b181 = (Lb[oc].mean(1) - Lb[yc].mean(1)).fillna(0).to_numpy(float)
    an = {"cohorts": {"GSE143214_naive": dict(n_old=len(oo), n_young=len(yo), donors=list(Lp.columns)),
                      "GSE181005_TCM": dict(n_old=len(oc), n_young=len(yc), samples=list(Lb.columns))}}
    # (1) gene-level correlation of the two cohort age effects with the six signatures
    an["vs_signatures"] = {"GSE143214_naive": {k: round(float(spearmanr(b143, sig[k])[0]), 4) for k in AGE6},
                           "GSE181005_TCM": {k: round(float(spearmanr(b181, sig[k])[0]), 4) for k in AGE6}}
    an["vs_signatures"]["GSE143214_naive"]["Th2Th1_Ota"] = round(float(spearmanr(b143, sig["Th2Th1_Ota"])[0]), 4)
    an["vs_signatures"]["GSE181005_TCM"]["Th2Th1_Ota"] = round(float(spearmanr(b181, sig["Th2Th1_Ota"])[0]), 4)
    # (2) vs anchor coefficients (Zhu aging-prediction regulator coefficients)
    co = pd.read_csv(SUP / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    an["vs_anchor_coef"] = {}
    for dk in sorted(co.dataset_key.unique()):
        s = co[co.dataset_key == dk].drop_duplicates("regulator").set_index("regulator")["coef_mean"]
        j = pd.DataFrame({"coef": s}).join(pd.DataFrame({"b181": pd.Series(b181, index=sym), "b143": pd.Series(b143, index=sym)}), how="inner").dropna()
        an["vs_anchor_coef"][dk] = dict(n=len(j), vs_GSE181005=round(float(spearmanr(j.coef, j.b181)[0]), 4),
                                        vs_GSE143214=round(float(spearmanr(j.coef, j.b143)[0]), 4))
    # (3) vs Zhu screen scores genome-scale (cons6 and per-source), for shared targets
    an["vs_screen_scores"] = {}
    for cn in CONDS:
        tn = [str(x) for x in zs[cn + "_target"]]
        ii = [i for i, g in enumerate(tn) if g in sym2ix]
        gi = np.array([sym2ix[tn[i]] for i in ii])
        S = zs[cn + "_score"].astype(float)
        e = dict(n=len(ii))
        for nm, arr in [("GSE143214", b143), ("GSE181005", b181)]:
            e[nm] = dict(single={AGE6[j]: round(float(spearmanr(S[j, ii], arr[gi])[0]), 4) for j in range(6)},
                         cons6=round(float(spearmanr(S[:6, ii].mean(0), arr[gi])[0]), 4))
        an["vs_screen_scores"][cn] = e
    # (4) as 7th / 8th signature source on the Zhu screen: cross-source mean raw and module-projected
    an["as_extra_source_screen"] = {}
    b143m = strict_proj_apply(B, (b143 / np.linalg.norm(b143))[None, :])[0]; b181m = strict_proj_apply(B, (b181 / np.linalg.norm(b181))[None, :])[0]
    W8 = np.vstack([W, b143 / np.linalg.norm(b143), b181 / np.linalg.norm(b181)])
    W8m = np.vstack([Wm, b143m, b181m])
    names8 = AGE6 + ["GSE143214_naive", "GSE181005_TCM"]
    for cn in CONDS:
        tn = [str(x) for x in zs[cn + "_target"]]
        A = zhu[cn]["A"]
        S8 = A @ W8.T; S8m = A @ W8m.T
        R8 = rho_mat(S8); R8m = rho_mat(S8m)
        iu8 = np.triu_indices(8, 1)
        an["as_extra_source_screen"][cn] = dict(
            raw_mean_6=round(float(R8[:6, :6][IU].mean()), 4), raw_mean_8=round(float(R8[iu8].mean()), 4),
            mod_mean_6=round(float(R8m[:6, :6][IU].mean()), 4), mod_mean_8=round(float(R8m[iu8].mean()), 4),
            new_vs_6_raw={names8[j]: round(float(R8[j, :6].mean()), 4) for j in range(6, 8)},
            new_vs_6_mod={names8[j]: round(float(R8m[j, :6].mean()), 4) for j in range(6, 8)},
            mat8_raw=np.round(R8, 3).tolist(), mat8_mod=np.round(R8m, 3).tolist())
        print("extra source", cn, an["as_extra_source_screen"][cn]["raw_mean_8"], an["as_extra_source_screen"][cn]["mod_mean_8"],
              an["as_extra_source_screen"][cn]["new_vs_6_raw"], an["as_extra_source_screen"][cn]["new_vs_6_mod"], flush=True)
    # (5) 22-target panel with 6 / +GSE143214 / +GSE181005 / 8 sources
    Y2 = z["Y2"].astype(float)
    an["as_extra_source_panel22"] = {}
    for label, keys, Wk, Wkm in [("6", AGE6, W, Wm),
                                 ("7+GSE143214", AGE6 + ["GSE143214_naive"], W8[[0, 1, 2, 3, 4, 5, 6]], W8m[[0, 1, 2, 3, 4, 5, 6]]),
                                 ("7+GSE181005", AGE6 + ["GSE181005_TCM"], W8[[0, 1, 2, 3, 4, 5, 7]], W8m[[0, 1, 2, 3, 4, 5, 7]]),
                                 ("8", names8, W8, W8m)]:
        n = len(keys); iu = np.triu_indices(n, 1)
        e = {}
        for ci, cn in enumerate(CONDS):
            S = Y2[ci] @ Wk.T; Sm = Y2[ci] @ Wkm.T
            R = rho_mat(S); Rm = rho_mat(Sm)
            e[cn] = dict(raw_mean=round(float(R[iu].mean()), 4), mod_mean=round(float(Rm[iu].mean()), 4),
                         new_vs_others_raw=[round(float(R[-1, j]), 3) for j in range(n - 1)] if n > 6 else None,
                         new_vs_others_mod=[round(float(Rm[-1, j]), 3) for j in range(n - 1)] if n > 6 else None)
        an["as_extra_source_panel22"][label] = e
        print("panel22", label, {cn: (e[cn]["raw_mean"], e[cn]["mod_mean"]) for cn in CONDS}, flush=True)
    res["anchor"] = an

    res["meta"] = dict(script="57_v5_analysis.py", elapsed_s=round(time.time() - t0, 1))
    (OUT / "screen_v5.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT / "screen_v5.json", res["meta"]["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
