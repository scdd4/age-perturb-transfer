"""Step 59 — v6 analysis: (A) Jurkat method upgrade (exact scMAGeCK-LR capsule, ablation, guide-level
deconvolution, guide split-half, guide on-target) from jurkat_scmageck_v6.npz; (B) larger independent
age cohort GSE179609 (CD4 naive / non-naive / Treg bulk, 9v8 / 9v9 / 9v8) with covariate adjustment;
(C) single-target orthogonal checks: GSE218986 BATF3 overexpression (CD8, 5 donors), GSE174809 BATF
RNAi knockdown (Th17, 24h/72h), Arce S7 Perturb-CITE-seq activation scores (28 targets x 4 states);
(D) deduplication note: Arce S1 == GSE276097 (identical values).

Reads  01_data/derived/{arrays.npz, jurkat_logfc_5116.npz, jurkat_scmageck_v6.npz,
        screen_logfc_5116.npy + meta, screen_scores.npz}, screen_v4.json, screen_v5.json,
       raw_ext/{gse179609, gse218986, gse174809, arce_nature}, oa35 modules/suppl tables
Writes 04_results/tables/screen_v6.json
"""
from __future__ import annotations

import json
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
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]; y = y[ok]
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


# ----------------------------------------------------------------------------------------------
def part_A(res, sym, sym2ix, nG, sig, W, Wm, B):
    """Jurkat method upgrade."""
    J = np.load(D / "jurkat_logfc_5116.npz", allow_pickle=True)
    S6 = np.load(D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    jt = [str(x) for x in J["targets"]]
    jt2i = {t: i for i, t in enumerate(jt)}
    nT = len(jt)
    assert jt == [str(x) for x in S6["targets"]]
    tix = S6["tgt_axis_ix"]
    g2t = S6["guide2tgt"]
    out = {"meta": dict(n_targets=nT, n_guides=int(len(g2t)),
                        n_guides_per_target={str(k): int(v) for k, v in zip(*np.unique(np.bincount(g2t, minlength=nT), return_counts=True))},
                        cap_quantile=0.95, cap_rule="per-gene 95th percentile of the non-zero values (sparse log2(CP10K+1) input)",
                        lambda_scm=0.01, lambda_guide=1.0)}
    models = [("v5_ridge_lam1_uncapped", lambda cn: J[f"A_{cn}"].astype(np.float64)),
              ("scmageck_capsule", lambda cn: S6[f"A_scm_{cn}"].astype(np.float64)),
              ("scmageck_nopenbase", lambda cn: S6[f"A_scm_nopenbase_{cn}"].astype(np.float64)),
              ("guide_level_lam1", lambda cn: S6[f"A_gl_lam1.0_{cn}"].astype(np.float64))]
    for cn in ["untreated", "activated"]:
        e = {"models": {}}
        As = {}
        for nm, fn in models:
            A = fn(cn)
            As[nm] = A
            S = A @ W.T; Sm = A @ Wm.T
            M6 = rho_mat(S); M6m = rho_mat(Sm)
            d = dict(**stat6(M6), mod_mean=round(float(M6m[IU].mean()), 4), mod_min=round(float(M6m[IU].min()), 4),
                     mod_max=round(float(M6m[IU].max()), 4), mod_mat=np.round(M6m, 3).tolist(),
                     boot_ci_raw=boot_mean_ci(M6), boot_ci_mod=boot_mean_ci(M6m))
            Ac = A - A.mean(0); C = (Ac.T @ Ac) / (nT - 1)
            pr = arcsin_pred(C, W); prm = arcsin_pred(C, Wm)
            d["arcsin"] = dict(raw_r=round(float(np.corrcoef(M6[IU], pr[IU])[0, 1]), 4),
                               raw_rmse=round(float(np.sqrt(np.mean((M6[IU] - pr[IU]) ** 2))), 4),
                               mod_r=round(float(np.corrcoef(M6m[IU], prm[IU])[0, 1]), 4),
                               mod_rmse=round(float(np.sqrt(np.mean((M6m[IU] - prm[IU]) ** 2))), 4),
                               pred_mean=round(float(pr[IU].mean()), 4), pred_mean_mod=round(float(prm[IU].mean()), 4))
            # on-target at target level
            ont = A[np.arange(nT), tix]
            d["ontarget_target"] = dict(median=round(float(np.median(ont)), 5), frac_negative=round(float((ont < 0).mean()), 4))
            e["models"][nm] = d
            print("A", cn, nm, "raw", d["mean"], "mod", d["mod_mean"], "arcsin r", d["arcsin"]["raw_r"], "ontarget", d["ontarget_target"], flush=True)
        # ablation difference: scm vs nopenbase
        e["ablation_diff"] = dict(max_abs=float(np.abs(As["scmageck_capsule"] - As["scmageck_nopenbase"]).max()),
                                  mean_abs=float(np.abs(As["scmageck_capsule"] - As["scmageck_nopenbase"]).mean()),
                                  note="penalty 0.01 on the NegCtrl column of ones (n_cells entries) is negligible vs its diagonal")
        # correlation between models (per-source target scores)
        Sv = As["v5_ridge_lam1_uncapped"] @ W.T
        e["corr_vs_v5"] = {}
        for nm in ["scmageck_capsule", "guide_level_lam1"]:
            Sx = As[nm] @ W.T; Sxm = As[nm] @ Wm.T
            Svm = As["v5_ridge_lam1_uncapped"] @ Wm.T
            e["corr_vs_v5"][nm] = dict(raw=round(float(np.mean([spearmanr(Sx[:, k], Sv[:, k])[0] for k in range(6)])), 4),
                                       mod=round(float(np.mean([spearmanr(Sxm[:, k], Svm[:, k])[0] for k in range(6)])), 4))
        # guide-level on-target (per guide, from B_gl and guide_ontarget)
        go = S6[f"guide_ontarget_{cn}"].astype(np.float64)
        e["guide_ontarget"] = dict(n=int(np.isfinite(go).sum()), median=round(float(np.nanmedian(go)), 5),
                                   frac_negative=round(float(np.nanmean(go < 0)), 4),
                                   iqr=[round(float(np.nanquantile(go, 0.25)), 5), round(float(np.nanquantile(go, 0.75)), 5)])
        # guide split-half reproducibility (guides alternate per target, lambda 1, each half fitted separately)
        A0 = S6[f"A_glsplit0_{cn}"].astype(np.float64); A1 = S6[f"A_glsplit1_{cn}"].astype(np.float64)
        ok = ~(np.isnan(A0).any(1) | np.isnan(A1).any(1))
        S0 = A0[ok] @ W.T; S1 = A1[ok] @ W.T; S0m = A0[ok] @ Wm.T; S1m = A1[ok] @ Wm.T
        gsh = dict(n_targets=int(ok.sum()),
                   raw=[round(float(spearmanr(S0[:, k], S1[:, k])[0]), 4) for k in range(6)],
                   mod=[round(float(spearmanr(S0m[:, k], S1m[:, k])[0]), 4) for k in range(6)])
        gsh["raw_mean"] = round(float(np.mean(gsh["raw"])), 4); gsh["mod_mean"] = round(float(np.mean(gsh["mod"])), 4)
        gsh["consensus_raw"] = round(float(spearmanr(zcons(S0), zcons(S1))[0]), 4)
        gsh["consensus_mod"] = round(float(spearmanr(zcons(S0m), zcons(S1m))[0]), 4)
        gsh["half_mean_raw"] = [round(float(rho_mat(S0)[IU].mean()), 4), round(float(rho_mat(S1)[IU].mean()), 4)]
        gsh["half_mean_mod"] = [round(float(rho_mat(S0m)[IU].mean()), 4), round(float(rho_mat(S1m)[IU].mean()), 4)]
        gsh["n_guides"] = [int(S6[f"n_glsplit0_{cn}"].sum()), int(S6[f"n_glsplit1_{cn}"].sum())]
        e["guide_split_half"] = gsh
        # channel split-half (v5) for side-by-side
        A1c = J[f"A_{cn}_h1"].astype(np.float64); A2c = J[f"A_{cn}_h2"].astype(np.float64)
        C1 = A1c @ W.T; C2 = A2c @ W.T; C1m = A1c @ Wm.T; C2m = A2c @ Wm.T
        csh = dict(raw=[round(float(spearmanr(C1[:, k], C2[:, k])[0]), 4) for k in range(6)],
                   mod=[round(float(spearmanr(C1m[:, k], C2m[:, k])[0]), 4) for k in range(6)])
        csh["raw_mean"] = round(float(np.mean(csh["raw"])), 4); csh["mod_mean"] = round(float(np.mean(csh["mod"])), 4)
        csh["consensus_raw"] = round(float(spearmanr(zcons(C1), zcons(C2))[0]), 4)
        csh["consensus_mod"] = round(float(spearmanr(zcons(C1m), zcons(C2m))[0]), 4)
        e["channel_split_half"] = csh
        # gene-strata null (same construction as v5: control expression x across-target SD, 6x6 strata, 200 draws) for scm & gl
        z = np.load(D / "arrays.npz", allow_pickle=True)
        ctrl = z["ctrl"][:, 0].astype(float)
        for nm in ["scmageck_capsule", "guide_level_lam1"]:
            A = As[nm]; gsd = A.std(0)
            def dec(v): return np.argsort(np.argsort(v)) * 6 // len(v)
            ids = dec(ctrl) * 6 + dec(gsd)
            groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]
            null = []
            for _ in range(200):
                perm = np.arange(nG)
                for g in groups: perm[g] = RNG.permutation(g)
                null.append(rho_mat(A @ W[:, perm].T)[IU].mean())
            null = np.asarray(null)
            e["models"][nm]["null_genestrata"] = dict(n=200, mean=round(float(null.mean()), 4), q95=round(float(np.quantile(null, 0.95)), 4),
                                                      p=round(float((1 + (null >= e["models"][nm]["mean"]).sum()) / 201), 4))
        # consensus targets & named targets for the guide-level model
        A = As["guide_level_lam1"]
        S = A @ W.T; Sm = A @ Wm.T
        c_ = zcons(S); cm_ = zcons(Sm)
        rk = pd.Series(c_).rank(pct=True).to_numpy()
        named = ["KLF2", "BHLHE40", "DNMT1", "MYB", "BATF", "GABPA", "HIC1", "JUN", "BATF3", "NFATC3", "FOXD2", "NR1D1", "JAK3", "IL2RA", "FOXP1", "ETS1", "GATA3", "IRF1", "IRF4", "STAT5A", "RELA", "MED12", "MBD2", "TNFAIP3", "YY1", "ZNF217", "KMT2A", "HIVEP2", "ATXN7L3", "CBFB", "FOXK1", "IRF2"]
        e["named_guide_level"] = {g: dict(z=round(float(c_[jt2i[g]]), 3), pct=round(float(rk[jt2i[g]]), 4), z_mod=round(float(cm_[jt2i[g]]), 3))
                                  for g in dict.fromkeys(named) if g in jt2i}
        e["named_scm"] = {g: dict(z=round(float(zcons(As["scmageck_capsule"] @ W.T)[jt2i[g]]), 3),
                                  z_mod=round(float(zcons(As["scmageck_capsule"] @ Wm.T)[jt2i[g]]), 3))
                          for g in dict.fromkeys(named) if g in jt2i}
        o = np.argsort(-c_)
        e["top_targets_guide_level"] = dict(top=[(jt[i], round(float(c_[i]), 3)) for i in o[:15]],
                                            bottom=[(jt[i], round(float(c_[i]), 3)) for i in o[-15:]])
        # Th2/Th1 positive control
        Wref = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in REF2])
        Sr = A @ Wref.T
        e["th2th1_ref_corr"] = round(float(spearmanr(Sr[:, 0], Sr[:, 1])[0]), 4)
        # target-label null for guide-level
        R6 = np.stack([rankdata(S[:, i]) for i in range(6)], 1); R6 = (R6 - R6.mean(0)) / R6.std(0)
        tl = []
        for _ in range(200):
            perm = RNG.permutation(nT)
            tl.append(np.mean([np.corrcoef(R6[:, i], R6[perm, j])[0, 1] for i in range(6) for j in range(i + 1, 6)]))
        tl = np.asarray(tl)
        e["models"]["guide_level_lam1"]["null_targetlabel"] = dict(n=200, mean=round(float(tl.mean()), 4), q95=round(float(np.quantile(tl, 0.95)), 4),
                                                                   p=round(float((1 + (tl >= e["models"]["guide_level_lam1"]["mean"]).sum()) / 201), 4))
        res["jurkat_v6"][cn] = e
        print("A done", cn, round(time.time() - res["_t0"], 1), flush=True)
    # condition transfer for scMAGeCK capsule and guide-level
    ct = {}
    for nm, key in [("scmageck_capsule", "A_scm"), ("guide_level_lam1", "A_gl_lam1.0")]:
        Su = S6[f"{key}_untreated"].astype(np.float64) @ W.T; Sa = S6[f"{key}_activated"].astype(np.float64) @ W.T
        Sum = S6[f"{key}_untreated"].astype(np.float64) @ Wm.T; Sam = S6[f"{key}_activated"].astype(np.float64) @ Wm.T
        ct[nm] = dict(same_source_raw={AGE6[k]: round(float(spearmanr(Su[:, k], Sa[:, k])[0]), 4) for k in range(6)},
                      same_source_mod={AGE6[k]: round(float(spearmanr(Sum[:, k], Sam[:, k])[0]), 4) for k in range(6)},
                      consensus_raw=round(float(spearmanr(zcons(Su), zcons(Sa))[0]), 4),
                      consensus_mod=round(float(spearmanr(zcons(Sum), zcons(Sam))[0]), 4))
    res["jurkat_v6"]["cond_transfer"] = ct
    print("A cond transfer", ct, flush=True)


# ----------------------------------------------------------------------------------------------
def part_B(res, sym, sym2ix, nG, sig, W, Wm, B):
    """GSE179609 larger independent age cohort."""
    d = pd.read_csv(EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz")
    d = d.dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
    m = pd.read_csv(EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
    m["age"] = m["age"].astype(float)
    Dm = d.reindex(sym)
    present = Dm.notna().any(axis=1).to_numpy()
    out = {"meta": dict(n_axis_genes=int(present.sum()), n_missing=int((~present).sum()),
                        design_note="Older donors are mostly NIA (CMV serostatus NA) and Young mostly UPenn; age is confounded with location, batch and CMV; adjusted model includes sex, library preparation group and location.")}
    zs = np.load(OUT / "screen_scores.npz", allow_pickle=True)
    co = pd.read_csv(SUP / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    subsets = ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]
    eff = {}
    for sub in subsets:
        mm = m[m["cell subset"] == sub].set_index("title")
        Y = Dm[mm.index].fillna(0).to_numpy(float).T
        age = mm["age"].to_numpy() / 10.0
        old = (mm["donor type"].to_numpy() == "Older").astype(float)
        sex = (mm["Sex"].to_numpy() == "Male").astype(float)
        batch = pd.get_dummies(mm["library preparation group"].astype(str), drop_first=True).to_numpy(float)
        loc = (mm["sample acquisition location"].to_numpy() == "NIA").astype(float)
        def ols(X): return np.linalg.lstsq(X, Y, rcond=None)[0][1]
        e = {}
        e["old_minus_young"] = Y[old == 1].mean(0) - Y[old == 0].mean(0)
        e["age10"] = ols(np.column_stack([np.ones(len(age)), age]))
        e["age10_adj"] = ols(np.column_stack([np.ones(len(age)), age, sex, batch, loc]))
        up = (mm["sample acquisition location"].to_numpy() == "UPenn")
        e["old_minus_young_UPenn_only"] = Y[up & (old == 1)].mean(0) - Y[up & (old == 0)].mean(0)
        eff[sub] = e
        # gene-level continuous age Spearman
        ra = np.array([spearmanr(Y[:, j], age)[0] for j in range(nG)]); ra = np.nan_to_num(ra)
        e["gene_age_spearman"] = ra
        se = {}
        for nm in ["old_minus_young", "age10", "age10_adj", "old_minus_young_UPenn_only"]:
            b = e[nm]
            se[nm] = {k: round(float(spearmanr(b, sig[k])[0]), 4) for k in AGE6 + ["Th2Th1_Ota", "Th2Th1_Hollbacker"]}
            se[nm]["p_Zhu"] = perm_p(b, sig["Zhu_OneK1K"], 1000)
            se[nm]["p_CIMA"] = perm_p(b, sig["CIMA_CD4"], 1000)
        se["gene_age_spearman"] = {k: round(float(spearmanr(ra, sig[k])[0]), 4) for k in AGE6 + ["Th2Th1_Ota", "Th2Th1_Hollbacker"]}
        # vs anchor coefficients
        va = {}
        for dk in sorted(co.dataset_key.unique()):
            s = co[co.dataset_key == dk].drop_duplicates("regulator").set_index("regulator")["coef_mean"]
            for nm in ["old_minus_young", "age10_adj"]:
                j = pd.DataFrame({"coef": s, "b": pd.Series(e[nm], index=sym)}).dropna()
                va.setdefault(nm, {})[dk] = dict(n=len(j), rho=round(float(spearmanr(j.coef, j.b)[0]), 4), p=perm_p(j.coef.to_numpy(), j.b.to_numpy(), 500))
        se["vs_anchor_coef"] = va
        # vs Zhu screen scores / consensus
        vs = {}
        for cn in CONDS:
            tn = [str(x) for x in zs[cn + "_target"]]
            ii = [i for i, g in enumerate(tn) if g in sym2ix]
            gi = np.array([sym2ix[tn[i]] for i in ii])
            S = zs[cn + "_score"].astype(float)
            entry = {}
            for nm in ["old_minus_young", "age10_adj", "gene_age_spearman"]:
                arr = e[nm][gi]
                entry[nm] = dict(single={AGE6[j]: round(float(spearmanr(S[j, ii], arr)[0]), 4) for j in range(6)},
                                 cons6=round(float(spearmanr(S[:6, ii].mean(0), arr)[0]), 4),
                                 p_cons6=perm_p(S[:6, ii].mean(0), arr, 500))
            vs[cn] = entry
        se["vs_screen_scores"] = vs
        # marker genes
        mk = {}
        for g in ["CDKN1A", "CDKN2A", "GZMB", "PRF1", "TCF7", "LEF1", "SELL", "IL7R", "CCR7", "B2M", "MKI67", "HLA-DRA", "CD28", "CD27", "KLRG1", "ZEB2", "EOMES", "TBX21", "FOXP3", "CTLA4"]:
            if g in sym2ix:
                j = sym2ix[g]
                mk[g] = dict(old_minus_young=round(float(e["old_minus_young"][j]), 3), age10_adj=round(float(e["age10_adj"][j]), 3),
                             rho_age=round(float(ra[j]), 3))
        se["markers"] = mk
        out[sub] = dict(n_young=int((1 - old).sum()), n_old=int(old.sum()), n_UPenn=int(up.sum()),
                        age_range_young=[float(mm["age"][old == 0].min()), float(mm["age"][old == 0].max())],
                        age_range_old=[float(mm["age"][old == 1].min()), float(mm["age"][old == 1].max())],
                        corr_vs_signatures=se)
        print("B", sub, "old-young", {k: se["old_minus_young"][k] for k in AGE6}, "adj", {k: se["age10_adj"][k] for k in AGE6}, flush=True)

    # as 7th source on the Zhu screen (genome-scale + 22-target panel), using the age10_adj vector (Naive, NonNaive, Treg)
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]; target_cats = [str(x) for x in M["target_cats"]]; tcodes = M["target_codes"]
    z = np.load(D / "arrays.npz", allow_pickle=True)
    Y2 = z["Y2"].astype(float)
    out["as_extra_source_screen"] = {}
    for sub in subsets:
        b = eff[sub]["age10_adj"]
        bm = strict_proj_apply(B, (b / np.linalg.norm(b))[None, :])[0]
        W7 = np.vstack([W, b / np.linalg.norm(b)]); W7m = np.vstack([Wm, bm])
        iu7 = np.triu_indices(7, 1)
        names7 = AGE6 + [f"GSE179609_{sub}"]
        e = {}
        for ci, cn in enumerate(CONDS):
            sel = np.flatnonzero(cc == ci)
            A = np.asarray(X[sel], dtype=np.float64)
            S7 = A @ W7.T; S7m = A @ W7m.T
            R7 = rho_mat(S7); R7m = rho_mat(S7m)
            e[cn] = dict(raw_mean_6=round(float(R7[:6, :6][IU].mean()), 4), raw_mean_7=round(float(R7[iu7].mean()), 4),
                         mod_mean_6=round(float(R7m[:6, :6][IU].mean()), 4), mod_mean_7=round(float(R7m[iu7].mean()), 4),
                         new_vs_6_raw={names7[j]: round(float(R7[j, :6].mean()), 4) for j in range(6, 7)},
                         new_vs_6_mod={names7[j]: round(float(R7m[j, :6].mean()), 4) for j in range(6, 7)})
            S22 = Y2[ci] @ W7.T; S22m = Y2[ci] @ W7m.T
            R22 = rho_mat(S22); R22m = rho_mat(S22m)
            e[cn]["panel22_raw_mean_6"] = round(float(R22[:6, :6][IU].mean()), 4)
            e[cn]["panel22_raw_mean_7"] = round(float(R22[iu7].mean()), 4)
            e[cn]["panel22_mod_mean_6"] = round(float(R22m[:6, :6][IU].mean()), 4)
            e[cn]["panel22_mod_mean_7"] = round(float(R22m[iu7].mean()), 4)
            e[cn]["panel22_new_vs_6_mod"] = [round(float(R22m[6, j]), 3) for j in range(6)]
        out["as_extra_source_screen"][sub] = e
        print("B extra", sub, {cn: (e[cn]["mod_mean_6"], e[cn]["mod_mean_7"], e[cn]["new_vs_6_mod"]) for cn in CONDS}, flush=True)
    res["anchor_gse179609"] = out


# ----------------------------------------------------------------------------------------------
def part_C(res, sym, sym2ix, nG, sig, W, Wm):
    """Single-target orthogonal checks: GSE218986 BATF3-OE, GSE174809 BATF-KD, Arce S7 activation scores."""
    zs = np.load(OUT / "screen_scores.npz", allow_pickle=True)
    out = {}

    # ---- (1) GSE218986 BATF3 overexpression (CD8, 5 donors) ----
    t = pd.read_csv(EXT / "gse218986" / "GSE218986_tpm_values.all.txt.gz", sep="\t")
    t["sym"] = t.gene_id.str.split(".").str[0].map(dict(zip(np.load(D / "arrays.npz", allow_pickle=True)["ens2"].astype(str), sym)))
    t = t.dropna(subset=["sym"]).drop_duplicates("sym").set_index("sym")
    G = np.log2(t[["cd8.rnaseq.GFP.d%d" % i for i in range(1, 6)]].to_numpy(float) + 1.0)
    Bt = np.log2(t[["cd8.rnaseq.BATF3.d%d" % i for i in range(1, 6)]].to_numpy(float) + 1.0)
    per = Bt - G
    dmean = per.mean(1); sd = dmean.std(ddof=1)
    from scipy.stats import ttest_1samp
    tt = ttest_1samp(per, 0.0, axis=1)
    tp = tt.pvalue
    idx = np.array([sym2ix[s] for s in t.index])
    e = dict(n_genes=int(len(idx)), n_donors=5, batf3_self_log2fc=round(float(dmean[list(t.index).index("BATF3")]), 3),
             donor_consistent_frac=round(float((np.sign(per) == np.sign(dmean)[:, None]).all(1).mean()), 4),
             n_de_p05=int((tp < 0.05).sum()), n_de_p05_expected=round(0.05 * len(idx), 1),
             vs_signatures={k: round(float(spearmanr(dmean, sig[k][idx])[0]), 4) for k in AGE6 + ["Th2Th1_Ota", "Th2Th1_Hollbacker"]},
             p_vs_Zhu=perm_p(dmean, sig["Zhu_OneK1K"][idx], 1000))
    for k in AGE6:
        e.setdefault("p_vs_sig", {})[k] = perm_p(dmean, sig[k][idx], 1000)
    e["vs_screen"] = {}
    for cn in CONDS:
        tn = [str(x) for x in zs[cn + "_target"]]; ti = {g: i for i, g in enumerate(tn)}
        S = zs[cn + "_score"].astype(float)
        Z = (S[:6] - S[:6].mean(1, keepdims=True)) / S[:6].std(1, keepdims=True); cons = Z.mean(0)
        sh = [g for g in t.index if g in ti]
        shi = [list(t.index).index(g) for g in sh]; tii = [ti[g] for g in sh]
        e["vs_screen"][cn] = dict(n=len(sh), cons=round(float(spearmanr(dmean[shi], cons[tii])[0]), 4), p=perm_p(dmean[shi], cons[tii], 1000),
                                  per_source={AGE6[j]: round(float(spearmanr(dmean[shi], S[j, tii])[0]), 4) for j in range(6)})
    o = np.argsort(-dmean)
    e["top_up"] = [(str(t.index[i]), round(float(dmean[i]), 2)) for i in o[:10]]
    e["top_down"] = [(str(t.index[i]), round(float(dmean[i]), 2)) for i in o[-10:]]
    out["GSE218986_BATF3_OE"] = e
    print("C1 GSE218986", e["batf3_self_log2fc"], e["vs_signatures"], e["vs_screen"]["Rest"], flush=True)

    # ---- (2) GSE174809 BATF RNAi knockdown (Th17, 24h / 72h, 3 reps) ----
    c = pd.read_csv(EXT / "gse174809" / "GSE174809_countValues.txt.gz", sep="\t")
    c = c.dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol")
    cols = [x for x in c.columns if x not in ("entrezid", "symbol")]
    Xc = c[cols].to_numpy(float)
    C = pd.DataFrame(np.log2(Xc / Xc.sum(0) * 1e6 + 1), index=c.index, columns=cols)
    e2 = {}
    for tm, pref in [("24h", "BATF_24h"), ("72h", "BATF_72h")]:
        kd = C[[pref + "_KD_rep%d" % i for i in (1, 2, 3)]]; sc = C[[pref + "_Scr_rep%d" % i for i in (1, 2, 3)]]
        dd = kd.mean(1) - sc.mean(1)
        # per-replicate spread for t-like statistic (Welch on 3 vs 3)
        from scipy.stats import ttest_ind
        tstat, pv = ttest_ind(kd.to_numpy(), sc.to_numpy(), axis=1, equal_var=False)
        tv = pd.Series(pv, index=C.index)
        gs = [g for g in C.index if g in sym2ix]
        gi = np.array([sym2ix[g] for g in gs]); dv = dd[gs].to_numpy()
        e2[tm] = dict(n_genes=len(gs), batf_self_log2fc=round(float(dd.get("BATF", np.nan)), 3),
                      n_de_p05=int((tv < 0.05).sum()), n_de_p05_expected=round(0.05 * len(gs), 1),
                      vs_signatures={k: round(float(spearmanr(dv, sig[k][gi])[0]), 4) for k in AGE6 + ["Th2Th1_Ota", "Th2Th1_Hollbacker"]},
                      p_vs_Zhu=perm_p(dv, sig["Zhu_OneK1K"][gi], 1000),
                      vs_screen={})
        for cn in CONDS:
            tn = [str(x) for x in zs[cn + "_target"]]; ti = {g: i for i, g in enumerate(tn)}
            S = zs[cn + "_score"].astype(float)
            Z = (S[:6] - S[:6].mean(1, keepdims=True)) / S[:6].std(1, keepdims=True); cons = Z.mean(0)
            sh = [g for g in gs if g in ti]
            e2[tm]["vs_screen"][cn] = dict(n=len(sh), cons=round(float(spearmanr(dd[sh].to_numpy(), cons[[ti[g] for g in sh]])[0]), 4),
                                           p=perm_p(dd[sh].to_numpy(), cons[[ti[g] for g in sh]], 1000))
        o = np.argsort(-dv)
        e2[tm]["top_up"] = [(gs[i], round(float(dv[i]), 2)) for i in o[:10]]
        e2[tm]["top_down"] = [(gs[i], round(float(dv[i]), 2)) for i in o[-10:]]
    out["GSE174809_BATF_KD"] = e2
    print("C2 GSE174809", {tm: (e2[tm]["batf_self_log2fc"], e2[tm]["vs_signatures"]["Zhu_OneK1K"], e2[tm]["vs_screen"]["Rest"]["cons"]) for tm in e2}, flush=True)

    # ---- (3) Arce S7 Perturb-CITE-seq activation scores (28 targets x 4 states) ----
    s7 = pd.read_excel(EXT / "arce_nature" / "x" / "2023-10-17819C-s3" / "2023-10-17819C-S7_perturb_seq_activation_scoring_summary_table.xlsx")
    nt = s7[s7.sg_target == "Non-Targeting"].set_index("HTO_maxID")["median.activation.score"]
    s7["delta"] = s7["median.activation.score"] - s7["HTO_maxID"].map(nt)
    P = s7[s7.sg_target != "Non-Targeting"].pivot(index="sg_target", columns="HTO_maxID", values="delta")
    PADJ = s7[s7.sg_target != "Non-Targeting"].pivot(index="sg_target", columns="HTO_maxID", values="padj")
    e3 = dict(n_targets=int(P.shape[0]), states=list(P.columns), deltas={g: {st: round(float(P.loc[g, st]), 1) for st in P.columns} for g in P.index})
    e3["vs_screen"] = {}
    for cn in CONDS:
        tn = [str(x) for x in zs[cn + "_target"]]; ti = {g: i for i, g in enumerate(tn)}
        S = zs[cn + "_score"].astype(float)
        Z = (S[:6] - S[:6].mean(1, keepdims=True)) / S[:6].std(1, keepdims=True); cons = Z.mean(0)
        sh = [g for g in P.index if g in ti]
        e3["vs_screen"][cn] = dict(n=len(sh), per_state={st: dict(rho=round(float(spearmanr(P.loc[sh, st], cons[[ti[g] for g in sh]])[0]), 4),
                                                                   p=perm_p(P.loc[sh, st].to_numpy(), cons[[ti[g] for g in sh]], 1000))
                                                    for st in P.columns})
    # GSE218985 x S7 on 4 shared targets (BATF, DNMT1, KLF2, MYB) -- descriptive only
    v4 = json.loads((OUT / "screen_v4.json").read_text(encoding="utf-8"))
    p4 = v4["panels"]["GSE218985_crispri_perturbseq"]["top_targets"]
    g218 = dict(p4["top"]); g218.update(dict(p4["bottom"]))
    sh4 = [g for g in P.index if g in g218]
    e3["vs_GSE218985_shared4"] = dict(targets=sh4, gse218985_z={g: g218[g] for g in sh4},
                                      spearman={st: round(float(spearmanr(P.loc[sh4, st], [g218[g] for g in sh4])[0]), 4) for st in P.columns})
    # GSE276097 / Arce S1 identity check
    a1 = pd.read_excel(EXT / "arce_nature" / "x" / "2023-10-17819C-s3" / "2023-10-17819C-S1_all_screens_results.xlsx", sheet_name="gene_summary").set_index("id")
    g2 = pd.read_excel(EXT / "gse276097" / "GSE276097_S1_all_screens_gene_summary.xlsx").set_index("id")
    sh = sorted(set(a1.index) & set(g2.index))
    ident = all(bool((a1.loc[sh, c].to_numpy() == g2.loc[sh, c].to_numpy()).all()) for c in a1.columns if c in g2.columns)
    out["Arce_S7_activation"] = e3
    out["Arce_S1_equals_GSE276097"] = dict(n_shared=len(sh), identical_values=bool(ident),
                                            note="Arce S1 (MAGeCK IL2RA FACS screen gene summary) is value-identical to GSE276097 S1 already used in v4; not counted as an additional dataset")
    print("C3 Arce S7", {cn: {st: e3["vs_screen"][cn]["per_state"][st]["rho"] for st in P.columns} for cn in CONDS}, "S1==GSE276097", ident, flush=True)
    res["single_target"] = out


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
    res = {"jurkat_v6": {}, "anchor_gse179609": {}, "single_target": {}, "_t0": t0}
    part_A(res, sym, sym2ix, nG, sig, W, Wm, B)
    part_B(res, sym, sym2ix, nG, sig, W, Wm, B)
    part_C(res, sym, sym2ix, nG, sig, W, Wm)
    res.pop("_t0")
    res["meta"] = dict(script="59_v6_analysis.py", elapsed_s=round(time.time() - t0, 1))
    (OUT / "screen_v6.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT / "screen_v6.json", res["meta"]["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
