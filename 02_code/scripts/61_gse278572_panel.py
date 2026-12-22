"""Step 61 — GSE278572 (Arce et al. primary human CD4 Perturb-CITE-seq) panel statistics, if the raw matrix
was parsed (60_gse278572_parse.py --post -> 01_data/derived/gse278572_cells.npz).

Per state (Resting-Teff, Resting-Treg, Stimulated-Teff, Stimulated-Treg):
  - pseudobulk log2(CP10K+1) per target (cells carrying that target's guides) and per non-targeting cells (pooled);
    effect = target pseudobulk - NT pseudobulk on the 5,116-gene axis (28 targets x 5,116)
  - cross-source mean Spearman (six signatures, raw and module-projected), bootstrap CI over 15 source pairs
  - on-target knockdown for targets whose gene is on the axis
  - guide-level reproducibility: effect computed separately from guide 1 vs guide 2 of each target; per-source
    Spearman between the two guides (targets with >= MIN_CELLS per guide)
  - correlation with Zhu-screen consensus (3 conditions, shared targets), GSE218985 (shared targets), and Arce S7
    activation scores (per state); convergence across platforms on shared targets
Writes 04_results/tables/screen_v6_gse278572.json and merges the block into screen_v6.json ("primary_cd4_gse278572").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT / "01_data" / "derived"
OUT = ROOT / "04_results" / "tables"
EXT = ROOT / "01_data" / "raw_ext"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
SUP = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
STATES = ["Resting-Teff", "Resting-Treg", "Stimulated-Teff", "Stimulated-Treg"]
IU = np.triu_indices(6, 1)
RNG = np.random.default_rng(20261219)
MIN_CELLS = 20
NFEAT = 36807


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
    R = np.stack([pd.Series(S[:, i]).rank().to_numpy() for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def boot_ci(M, n=1000):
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


def main():
    cells = np.load(D / "gse278572_cells.npz", allow_pickle=True)
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    nG = len(sym)
    feat = pd.read_csv(EXT / "gse278572" / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
    col2axis = np.full(NFEAT, -1, dtype=np.int32)
    for f, (nm, ty) in enumerate(zip(feat["name"].astype(str), feat["type"].astype(str))):
        if ty == "Gene Expression" and nm in sym2ix:
            col2axis[f] = sym2ix[nm]
    M = csr_matrix((cells["data"], cells["indices"], cells["indptr"]), shape=tuple(cells["shape"]))
    cols = col2axis[np.asarray(M.indices)]
    # remap columns to axis indices (axis rows are unique feature rows -> unique genes)
    ok = cols >= 0
    rows = np.repeat(np.arange(M.shape[0]), np.diff(M.indptr))[ok]
    A_ax = csr_matrix((M.data[ok].astype(np.float32), (rows, cols[ok])), shape=(M.shape[0], nG))
    state = cells["state"]; tgt_ix = cells["tgt_ix"]; fc = cells["feature_call"].astype(str); is_nt = cells["is_nt"].astype(bool)
    targets = [str(x) for x in cells["targets"]]
    nT = len(targets)
    sig = build_sig(sym)
    W = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in AGE6])
    Wref = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in ["Th2Th1_Ota", "Th2Th1_Hollbacker"]])
    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    B = np.zeros((len(mods), nG))
    for i, mn in enumerate(mods):
        ii = [sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix]
        B[i, ii] = 1.0 / np.sqrt(len(ii))
    Wm = strict_proj_apply(B, W)
    zs = np.load(OUT / "screen_scores.npz", allow_pickle=True)
    v4 = json.loads((OUT / "screen_v4.json").read_text(encoding="utf-8"))
    p4 = v4["panels"]["GSE218985_crispri_perturbseq"]["top_targets"]
    g218 = dict(p4["top"]); g218.update(dict(p4["bottom"]))
    s7 = pd.read_excel(EXT / "arce_nature" / "x" / "2023-10-17819C-s3" / "2023-10-17819C-S7_perturb_seq_activation_scoring_summary_table.xlsx")
    nt = s7[s7.sg_target == "Non-Targeting"].set_index("HTO_maxID")["median.activation.score"]
    s7["delta"] = s7["median.activation.score"] - s7["HTO_maxID"].map(nt)
    P7 = s7[s7.sg_target != "Non-Targeting"].pivot(index="sg_target", columns="HTO_maxID", values="delta")
    S7STATE = {"Resting-Teff": "Resting-Teff", "Resting-Treg": "Resting-Treg", "Stimulated-Teff": "Stimulated-Teff", "Stimulated-Treg": "Stimulated-Treg"}

    def pseudobulk(mask):
        X = A_ax[mask]
        tot = np.asarray(X.sum(1)).ravel().astype(np.float64)
        lib = np.maximum(tot, 1.0)
        return X, lib

    def effects(cellmask):
        """target x gene effect matrix: log2(CP10K+1) target pseudobulk minus NT pseudobulk."""
        Xt, libt = pseudobulk(cellmask)
        ti = tgt_ix[cellmask]
        nt_m = is_nt[cellmask]
        # NT pseudobulk: sum over all NT cells
        nt_sum = np.asarray(Xt[nt_m].sum(0)).ravel().astype(np.float64)
        nt_lib = max(float(np.asarray(Xt[nt_m].sum(1)).sum()), 1.0)
        nt_l = np.log2(nt_sum / nt_lib * 1e4 + 1.0)
        E = np.zeros((nT, nG)); ncell = np.zeros(nT, dtype=int)
        for t in range(nT):
            mt = ti == t
            ncell[t] = int(mt.sum())
            if ncell[t] == 0:
                E[t] = np.nan
                continue
            s_ = np.asarray(Xt[mt].sum(0)).ravel().astype(np.float64)
            l_ = max(float(np.asarray(Xt[mt].sum(1)).sum()), 1.0)
            E[t] = np.log2(s_ / l_ * 1e4 + 1.0) - nt_l
        return E, ncell

    out = {"meta": dict(n_cells=int(M.shape[0]), states=STATES, min_cells_per_guide=MIN_CELLS,
                        note="pseudobulk log2(CP10K+1) on the 5,116-gene axis; effect = target - non-targeting; "
                             "single-guide cells after QC (GEX ngenes>=500, umi>=1000, pct_mt<15) and HTO CLR demux (margin>=0.45, top raw>=15)")}
    A_state = {}
    for s, st in enumerate(STATES):
        cm = (state == s)
        E, ncell = effects(cm)
        A_state[st] = E
        S = E @ W.T; Sm = E @ Wm.T
        okrow = ~np.isnan(E).any(1)
        M6 = rho_mat(S[okrow]); M6m = rho_mat(Sm[okrow])
        Sr = E[okrow] @ Wref.T
        d = dict(n_cells=int(cm.sum()), n_targets=int(okrow.sum()),
                 ncell_min=int(ncell[okrow].min()), ncell_median=int(np.median(ncell[okrow])),
                 raw_mean=round(float(M6[IU].mean()), 4), raw_min=round(float(M6[IU].min()), 4), raw_max=round(float(M6[IU].max()), 4),
                 mod_mean=round(float(M6m[IU].mean()), 4), mod_min=round(float(M6m[IU].min()), 4), mod_max=round(float(M6m[IU].max()), 4),
                 boot_ci_raw=boot_ci(M6), boot_ci_mod=boot_ci(M6m),
                 mat=np.round(M6, 3).tolist(), mod_mat=np.round(M6m, 3).tolist(),
                 th2th1_ref_corr=round(float(spearmanr(Sr[:, 0], Sr[:, 1])[0]), 4))
        # mean correlation of each source with the other five (raw/mod)
        d["per_source_raw"] = {AGE6[k]: round(float(np.mean([M6[k, j] for j in range(6) if j != k])), 4) for k in range(6)}
        d["per_source_mod"] = {AGE6[k]: round(float(np.mean([M6m[k, j] for j in range(6) if j != k])), 4) for k in range(6)}
        # on-target knockdown
        ont = {}
        for t, g in enumerate(targets):
            if g in sym2ix and not np.isnan(E[t]).any():
                ont[g] = round(float(E[t, sym2ix[g]]), 4)
        d["ontarget"] = dict(n=len(ont), median=round(float(np.median(list(ont.values()))), 4) if ont else None,
                             frac_negative=round(float(np.mean(np.array(list(ont.values())) < 0)), 4) if ont else None, values=ont)
        # guide-level reproducibility: effect per guide (pseudobulk of cells carrying that guide), correlate guide 1 vs guide 2 per source
        try:
            gs = []
            for t, g in enumerate(targets):
                fcs = sorted(set(fc[cm & (tgt_ix == t)]))
                if len(fcs) >= 2:
                    gs.append((t, fcs[0], fcs[1]))
            if gs:
                Xt, libt = pseudobulk(cm)
                nt_m = is_nt[cm]
                nt_sum = np.asarray(Xt[nt_m].sum(0)).ravel().astype(np.float64); nt_lib = max(float(np.asarray(Xt[nt_m].sum(1)).sum()), 1.0)
                nt_l = np.log2(nt_sum / nt_lib * 1e4 + 1.0)
                E1 = np.full((len(gs), nG), np.nan); E2 = np.full((len(gs), nG), np.nan); keep = np.zeros(len(gs), dtype=bool); ncg = []
                for i, (t, f1, f2) in enumerate(gs):
                    okg = True
                    for arr, f in [(E1, f1), (E2, f2)]:
                        mf = cm & (fc == f)
                        if mf.sum() < MIN_CELLS:
                            okg = False; break
                        s_ = np.asarray(A_ax[mf].sum(0)).ravel().astype(np.float64); l_ = max(float(np.asarray(A_ax[mf].sum(1)).sum()), 1.0)
                        arr[i] = np.log2(s_ / l_ * 1e4 + 1.0) - nt_l
                    keep[i] = okg
                if keep.sum() >= 5:
                    S1 = E1[keep] @ W.T; S2 = E2[keep] @ W.T; S1m = E1[keep] @ Wm.T; S2m = E2[keep] @ Wm.T
                    d["guide_repro"] = dict(n_targets=int(keep.sum()),
                                            raw=[round(float(spearmanr(S1[:, k], S2[:, k])[0]), 4) for k in range(6)],
                                            mod=[round(float(spearmanr(S1m[:, k], S2m[:, k])[0]), 4) for k in range(6)])
                    d["guide_repro"]["raw_mean"] = round(float(np.mean(d["guide_repro"]["raw"])), 4)
                    d["guide_repro"]["mod_mean"] = round(float(np.mean(d["guide_repro"]["mod"])), 4)
                    d["guide_repro"]["n_cells_guide_min"] = int(min((cm & (fc == f)).sum() for i, (t, f1, f2) in enumerate(gs) if keep[i] for f in (f1, f2)))
        except Exception as ex:
            d["guide_repro"] = dict(error=str(ex))
        # gene-permutation null (200 draws; permuting genes shared across the six source projections)
        nul = []; nulm = []
        for _ in range(200):
            pg = RNG.permutation(nG)
            nul.append(float(rho_mat(E @ W[:, pg].T)[IU].mean())); nulm.append(float(rho_mat(E @ Wm[:, pg].T)[IU].mean()))
        nul = np.asarray(nul); nulm = np.asarray(nulm)
        d["null_gene_perm"] = dict(n=200, raw_mean=round(float(nul.mean()), 4), raw_sd=round(float(nul.std()), 4), raw_q95=round(float(np.quantile(nul, 0.95)), 4),
                                   raw_p=round(float((1 + (nul >= d["raw_mean"]).sum()) / 201), 4),
                                   mod_mean=round(float(nulm.mean()), 4), mod_q95=round(float(np.quantile(nulm, 0.95)), 4),
                                   mod_p=round(float((1 + (nulm >= d["mod_mean"]).sum()) / 201), 4))
        # analytical metric prediction (6/pi) arcsin(r/2) from the 28 x 5116 effect covariance
        C = np.cov(E.T); WCW = W @ C @ W.T; dd = np.sqrt(np.outer(np.diag(WCW), np.diag(WCW)))
        rr = WCW / dd; pr = (6 / np.pi) * np.arcsin(np.clip(rr / 2, -1, 1))
        WCWm = Wm @ C @ Wm.T; ddm = np.sqrt(np.outer(np.diag(WCWm), np.diag(WCWm))); rm = WCWm / ddm; prm = (6 / np.pi) * np.arcsin(np.clip(rm / 2, -1, 1))
        d["arcsin"] = dict(raw_pred_mean=round(float(pr[IU].mean()), 4), raw_r=round(float(np.corrcoef(M6[IU], pr[IU])[0, 1]), 4),
                           raw_rmse=round(float(np.sqrt(np.mean((M6[IU] - pr[IU]) ** 2))), 4),
                           mod_pred_mean=round(float(prm[IU].mean()), 4), mod_r=round(float(np.corrcoef(M6m[IU], prm[IU])[0, 1]), 4),
                           mod_rmse=round(float(np.sqrt(np.mean((M6m[IU] - prm[IU]) ** 2))), 4))
        # cross-state transfer of the consensus scores (28 targets): mean over 6 sources, state a vs state b
        out.setdefault("_S", {})[st] = (S, Sm)
        # mean consensus z across the six sources (unit-variance per source)
        zS = (S - S.mean(0)) / np.maximum(S.std(0), 1e-12); zSm = (Sm - Sm.mean(0)) / np.maximum(Sm.std(0), 1e-12)
        d["consensus_z_mean"] = {targets[t]: round(float(zS[t].mean()), 4) for t in range(nT)}
        d["consensus_z_mod_mean"] = {targets[t]: round(float(zSm[t].mean()), 4) for t in range(nT)}
        # vs Zhu screen consensus / single sources on shared targets
        vs = {}
        for cn in CONDS:
            tn = [str(x) for x in zs[cn + "_target"]]; ti = {g: i for i, g in enumerate(tn)}
            Sx = zs[cn + "_score"].astype(float)
            Z = (Sx[:6] - Sx[:6].mean(1, keepdims=True)) / Sx[:6].std(1, keepdims=True); cons = Z.mean(0)
            sh = [g for g in targets if g in ti]
            ai = [targets.index(g) for g in sh]; si = [ti[g] for g in sh]
            arr = S[ai].mean(1); arrm = Sm[ai].mean(1)
            vs[cn] = dict(n=len(sh), cons_raw=round(float(spearmanr(arr, cons[si])[0]), 4), p_raw=perm_p(arr, cons[si], 1000),
                          cons_mod=round(float(spearmanr(arrm, cons[si])[0]), 4), p_mod=perm_p(arrm, cons[si], 1000),
                          per_source_raw={AGE6[k]: round(float(spearmanr(S[ai, k], Sx[k, si])[0]), 4) for k in range(6)},
                          per_source_mod={AGE6[k]: round(float(spearmanr(Sm[ai, k], Sx[k, si])[0]), 4) for k in range(6)})
        d["vs_zhu_screen"] = vs
        # vs GSE218985 (shared targets)
        sh = [g for g in targets if g in g218]
        d["vs_gse218985"] = dict(n=len(sh), targets=sh,
                                 raw=round(float(spearmanr([S[targets.index(g)].mean() for g in sh], [g218[g] for g in sh])[0]), 4) if len(sh) >= 3 else None,
                                 mod=round(float(spearmanr([Sm[targets.index(g)].mean() for g in sh], [g218[g] for g in sh])[0]), 4) if len(sh) >= 3 else None)
        # vs Arce S7 activation scores (same state)
        st7 = P7.columns[0] if st not in P7.columns else st
        sh = [g for g in targets if g in P7.index]
        d["vs_arce_S7_same_state"] = dict(n=len(sh), raw=round(float(spearmanr([S[targets.index(g)].mean() for g in sh], P7.loc[sh, st7].to_numpy())[0]), 4),
                                          mod=round(float(spearmanr([Sm[targets.index(g)].mean() for g in sh], P7.loc[sh, st7].to_numpy())[0]), 4))
        # target-level pathway check for the axis-targeting guides (e.g. BATF): z-scored effect across axis genes vs each signature z
        tz = {}
        for t, g in enumerate(targets):
            if g in sym2ix and not np.isnan(E[t]).any():
                eff = E[t]; eff = (eff - eff.mean()) / max(eff.std(), 1e-12)
                tz[g] = dict(effect_sd=round(float(E[t].std()), 4),
                             rho={AGE6[k]: round(float(spearmanr(eff, sig[AGE6[k]])[0]), 4) for k in range(6)},
                             rho_th2th1={ "Ota": round(float(spearmanr(eff, sig["Th2Th1_Ota"])[0]), 4),
                                          "Hollbacker": round(float(spearmanr(eff, sig["Th2Th1_Hollbacker"])[0]), 4)},
                             z_mean_six=round(float(np.mean([(S[t, k] - S[:, k].mean()) / max(S[:, k].std(), 1e-12) for k in range(6)])), 4))
        d["target_effect_vs_sig"] = tz
        # extremes
        c_ = (S - S.mean(0)) / np.maximum(S.std(0), 1e-12); cm_ = c_.mean(1)
        o = np.argsort(-cm_)
        d["top_targets"] = [(targets[i], round(float(cm_[i]), 3)) for i in o[:8]]
        d["bottom_targets"] = [(targets[i], round(float(cm_[i]), 3)) for i in o[-8:]]
        out[st] = d
        print("state", st, "cells", d["n_cells"], "targets", d["n_targets"], "raw", d["raw_mean"], "mod", d["mod_mean"],
              "ontarget", d["ontarget"]["median"], "vsZhu", {c: vs[c]["cons_raw"] for c in CONDS}, flush=True)
    # cross-state transfer of target scores (same source, raw/mod)
    tl = {}
    Sd = out.pop("_S")
    for a in STATES:
        for b in STATES:
            if a >= b: continue
            Sa, Sam = Sd[a]; Sb, Sbm = Sd[b]
            tl[f"{a}__vs__{b}"] = dict(raw=[round(float(spearmanr(Sa[:, k], Sb[:, k])[0]), 4) for k in range(6)],
                                       mod=[round(float(spearmanr(Sam[:, k], Sbm[:, k])[0]), 4) for k in range(6)],
                                       raw_mean=round(float(np.mean([spearmanr(Sa[:, k], Sb[:, k])[0] for k in range(6)])), 4),
                                       mod_mean=round(float(np.mean([spearmanr(Sam[:, k], Sbm[:, k])[0] for k in range(6)])), 4))
    out["cross_state_transfer"] = tl
    (OUT / "screen_v6_gse278572.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    p = OUT / "screen_v6.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        j["primary_cd4_gse278572"] = out
        p.write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT / "screen_v6_gse278572.json", flush=True)


if __name__ == "__main__":
    main()
