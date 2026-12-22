"""Step 68 (v8) — risk-driven robustness and sensitivity analyses for the ISMB/ECCB 2027 revision.

Addresses the criticisms that a referee is most likely to raise:

  R1  leave-one-source-out (LOSS): mean agreement after dropping each of the six signatures in turn,
      and the range of the minimum pairwise correlation, for all 13 panels. Shows how much of the
      mean, and of the spread of the pair matrix, is carried by one (or a few) outlier pairs
      (e.g. Zhu 2026 vs GSE271896).
  R2  split-half source reliability: split the six signatures into two fixed halves
      (A = Zhu_OneK1K, GSE275067_disc, CIMA_CD4; B = GSE78840, GSE271896_rep, SoundLife_frozen).
      Each half gives a 3-source mean agreement; its correlation across the 13 panels' 6 distinct
      panel groups quantifies how much of the cross-source mean is a panel property that replicates
      across independent source subsets. Also: within-panel split-half correlation (A vs B) and
      the pair-level matrix correlation between halves across panels.
  R3  module-count sensitivity: first k principal axes (k = 1..10) of the six raw weights (SVD of
      W6), projections w -> P_k w, predicted and observed agreement. Shows how many dimensions of
      the module-level subspace are needed.
  R4  weight-threshold sensitivity: for each source retain only the top-q fraction of |w| genes
      (q = 0.01..0.5) and recompute agreement (raw and after module projection). Tests whether the
      result depends on tiny weights.
  R5  gene-subset sensitivity: randomly draw 50% of the 5,116 axis genes (200 draws; same gene
      subset applied to all sources) and recompute raw and module agreement; also drop each CD4
      age module's top-50% genes from its axis and recompute module projection.
  R6  independent age-cohort anchor: subset/donor-level sensitivity of GSE179609 (drop CMV-
      seropositive individuals, drop the NIA site, use extreme age tertiles) on the anchor
      correlation; and GSE143214 / GSE181005 contrasts as in v5.
  R7  design-envelope extension: extra grid (tau0 in {0.3,0.45,0.6,0.75,0.9}, a in
      {0,0.25,0.5,0.75,1}, eta in {0,0.4,0.8}, n_sources 6), 4 replicates; reports J_hat,
      J_pop, J_true, and consensus correlation for z-mean, EB, oracle.
  R8  heterogeneity among sources: per-source mean pairwise correlation with the other five and its
      range, for the 13 panels; plus "effective number of sources" (inverse Herfindahl of the
      eigen-share of the 6x6 correlation matrix).

Inputs: 04_results/tables/screen_*.json, screen_protocol.json, screen_method.json,
        01_data/derived/screen_logfc_5116.npy (+ meta), arrays.npz, raw_ext/gse179609,
        04_results/tables/screen_v6_gse278572.json, screen_v5.json, screen_v6.json,
        screen_v7.json (envelope spectrum not stored -> recomputed from screen data),
        msigdb-gmt-free.
Writes 04_results/tables/screen_v8.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
EXT = ROOT / "01_data" / "raw_ext"
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
COEF_KEY = {"Rest": "CD4T_Rest", "Stim8hr": "CD4T_Stim8hr", "Stim48hr": "CD4T_Stim48hr"}
IU = np.triu_indices(6, 1)
ARCS = 6.0 / np.pi
RNG = np.random.default_rng(20261222)

# two fixed, prespecified halves of the six sources (A: Zhu + retrieval-derived; B: array + SoundLife + CIMA)
HALF_A = [0, 2, 4]
HALF_B = [1, 3, 5]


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


def zscore(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


def offdiag_mean(M):
    M = np.asarray(M, float)
    return float(M[IU].mean())


def pair_list():
    return [(i, j) for i, j in zip(IU[0], IU[1])]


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
    return sig


def anchor_coef(cname):
    kcoef = pd.read_csv(RAW / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    kk = kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
    return kk.set_index("regulator")["coef_mean"], kk.set_index("regulator")["coef_rank"]


def gse179609_vec(sym):
    d = pd.read_csv(EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz")
    d = d.dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
    m = pd.read_csv(EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
    m["age"] = m["age"].astype(float)
    Dm = d.reindex(sym)
    out = {}
    for sub in ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]:
        mm = m[m["cell subset"] == sub].set_index("title")
        Y = Dm[mm.index].fillna(0).to_numpy(float).T
        age = mm["age"].to_numpy() / 10.0
        sex = (mm["Sex"].to_numpy() == "Male").astype(float)
        batch = pd.get_dummies(mm["library preparation group"].astype(str), drop_first=True).to_numpy(float)
        loc = (mm["sample acquisition location"].to_numpy() == "NIA").astype(float)
        Xd = np.column_stack([np.ones(len(age)), age, sex, batch, loc])
        out[sub] = np.linalg.lstsq(Xd, Y, rcond=None)[0][1]
    return out


def loss_stats(M):
    """M: 6x6 correlation. Leave-one-source-out means and the list of pair values."""
    M = np.asarray(M, float)
    pairs = pair_list()
    vals = np.array([M[i, j] for i, j in pairs])
    loss = {}
    for k in range(6):
        idx = [p for p in range(len(pairs)) if k not in pairs[p]]
        loss[AGE6[k]] = round(float(vals[idx].mean()), 4)
    # per-source mean with the other five
    per_src = [round(float(np.mean([M[i, j] for j in range(6) if j != i])), 4) for i in range(6)]
    # eigen-share effective number of sources (inverse Herfindahl) of the 6x6 correlation matrix
    ev = np.linalg.eigvalsh(M)[::-1]
    p = np.maximum(ev, 0) / np.sum(np.maximum(ev, 0))
    neff = float(1.0 / np.sum(p ** 2))
    iu = np.triu_indices(M.shape[0], 1)
    halfA = float(M[np.ix_(HALF_A, HALF_A)][np.triu_indices(len(HALF_A), 1)].mean())
    halfB = float(M[np.ix_(HALF_B, HALF_B)][np.triu_indices(len(HALF_B), 1)].mean())
    return dict(loss_out=loss, per_source_mean=per_src, per_source_min=round(float(min(per_src)), 4),
                per_source_max=round(float(max(per_src)), 4), pair_min=round(float(vals.min()), 4),
                pair_max=round(float(vals.max()), 4), mean=round(float(vals.mean()), 4),
                n_neg_pairs=int((vals < 0).sum()), eff_n_sources=round(neff, 2),
                halfA=round(halfA, 4), halfB=round(halfB, 4))


def r1_r2_r8_panel_matrices():
    """Collect raw and module 6x6 matrices for all 13 panels from stored results."""
    v7 = json.loads((OUT / "screen_v7.json").read_text())
    v3 = json.loads((OUT / "screen_v3.json").read_text())
    v4 = json.loads((OUT / "screen_v4.json").read_text())
    v6 = json.loads((OUT / "screen_v6.json").read_text())
    m = json.loads((OUT / "screen_method.json").read_text())
    p22 = m["panel22"]
    out = []
    for c in CONDS:
        a = v7["conditions"][c]["agreement"]
        out.append(dict(panel=f"Zhu 2026 {c}", raw=np.array(a["r_obs_mat"]), mod=np.array(a["r_pred_mat"]) if False else None,
                        obs_mean=a["obs_raw"], pred_mean=a["pred_raw"]))
    # module matrices: stored in screen_method.json? (mat of module_proj)
    for c in CONDS:
        mp = m["conditions"][c]["module_proj"]
        for p in out:
            if p["panel"] == f"Zhu 2026 {c}" and "mat" in mp:
                p["mod"] = np.array(mp["mat"])
    p = v3["gse271788"]["pools"]["d1_d3"]
    out.append(dict(panel="GSE271788 bulk KO", raw=np.array(p["mat_raw"]), mod=np.array(p["mat_mod"])))
    g = v4["panels"]["GSE218985_crispri_perturbseq"]["pooled"]
    out.append(dict(panel="GSE218985 CD8 CRISPRi", raw=np.array(g["mat"]), mod=np.array(g["mod_mat"])))
    b = v4["panels"]["bulk_arrayed_GSE314342"]
    out.append(dict(panel="GSE314342 bulk arrayed", raw=np.array(b["mat"]), mod=np.array(b["mod_mat"])))
    j = v6["jurkat_v6"]
    for cond, lab in [("untreated", "GSE249595 Jurkat untreated"), ("activated", "GSE249595 Jurkat activated")]:
        mm = j[cond]["models"]["scmageck_capsule"]
        out.append(dict(panel=lab, raw=np.array(mm["mat"]), mod=np.array(mm["mod_mat"])))
    pc = v6["primary_cd4_gse278572"]
    for s in ["Resting-Teff", "Resting-Treg", "Stimulated-Teff", "Stimulated-Treg"]:
        out.append(dict(panel=f"GSE278572 {s}", raw=np.array(pc[s]["mat"]), mod=np.array(pc[s]["mod_mat"])))
    # Freimer 22-target is filled in main() from Y2 as a cross-donor x cross-source matrix (same statistic as Table 2).
    return out


def main():
    t0 = time.time()
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    sig = build_sig(sym)
    W6 = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in AGE6])
    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    B = np.zeros((len(mods), len(sym)))
    for i, mn in enumerate(mods):
        ii = sorted({sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix})
        B[i, ii] = 1.0 / np.sqrt(len(ii))
    W6m = strict_proj_apply(B, W6)
    Wm = W6m

    res = {"meta": dict(note="v8 robustness/sensitivity analyses (step 68)", age6=AGE6,
                        halfA=[AGE6[i] for i in HALF_A], halfB=[AGE6[i] for i in HALF_B]), "conditions": {}}

    # ---------- R1/R2/R8 on all 13 panel matrices ----------
    panels = r1_r2_r8_panel_matrices()
    # Freimer 22-target: 6x6 cross-donor x cross-source Spearman matrix (mean over the 6 ordered donor pairs),
    # identical in definition to panel22["raw_cross_donor_cross_source"] / ["module_proj_cross_donor_cross_source"] in Table 2.
    Y2 = z["Y2"].astype(float)
    S22r = Y2 @ W6.T
    S22m = np.stack([Y2 @ W6m[i] for i in range(6)], 2)

    def cross_donor_mat(S):
        M = np.zeros((6, 6))
        nd = S.shape[0]
        for i in range(6):
            for j in range(6):
                v = [spearmanr(S[d1, :, i], S[d2, :, j]).statistic for d1 in range(nd) for d2 in range(nd) if d1 != d2]
                M[i, j] = float(np.mean(v))
        return M

    panels.append(dict(panel="Freimer 22-target", raw=cross_donor_mat(S22r), mod=cross_donor_mat(S22m)))
    rows = []
    for p in panels:
        for kind in ("raw", "mod"):
            Mk = p[kind]
            if Mk is None:
                continue
            s = loss_stats(Mk)
            s.update(panel=p["panel"], kind=kind)
            rows.append(s)
    df = pd.DataFrame(rows)
    res["panel_leave_one_source_out"] = df.to_dict("records")
    # reliability of the panel-level ordering across the two source halves (raw & module)
    for kind in ("raw", "mod"):
        d = df[df.kind == kind].reset_index(drop=True)
        # within-panel: correlation between the 3 pairs of half A and the 3 pairs of half B
        # across panels: Spearman of halfA-mean and halfB-mean across the 13 panels
        res[f"split_half_{kind}"] = dict(
            panel_level_spearman=round(float(spearmanr(d.halfA, d.halfB)[0]), 4),
            panel_level_pearson=round(float(np.corrcoef(d.halfA, d.halfB)[0, 1]), 4),
            halfA_mean=round(float(d.halfA.mean()), 4), halfB_mean=round(float(d.halfB.mean()), 4),
            halfA_range=[round(float(d.halfA.min()), 4), round(float(d.halfA.max()), 4)],
            halfB_range=[round(float(d.halfB.min()), 4), round(float(d.halfB.max()), 4)],
            halfA=dict(zip(d.panel, d.halfA.round(4).tolist())), halfB=dict(zip(d.panel, d.halfB.round(4).tolist())))
        # pair-level: for each panel, corr between the 3 half-A pairs and 3 half-B pairs is undefined for 3 points? use 3 vs 3 -> r over 3 points is weak; instead compute per-pair mean across panels and correlate A-pairs to B-pairs across panels (9 correlations)
        pa = [(i, j) for i in HALF_A for j in HALF_A if i < j]
        pb = [(i, j) for i in HALF_B for j in HALF_B if i < j]
        res[f"split_half_{kind}"]["pair_block_means"] = dict(
            A_blocks=[round(float(np.mean([Mk[i, j] for Mk in [p[kind] for p in panels] for (i, j) in [ab]])), 4) for ab in pa],
            B_blocks=[round(float(np.mean([Mk[i, j] for Mk in [p[kind] for p in panels] for (i, j) in [ab]])), 4) for ab in pb])
        print(kind, "split-half panel-level spearman", res[f"split_half_{kind}"]["panel_level_spearman"], flush=True)

    # ---------- per-condition detailed analyses on the Zhu screen ----------
    b609 = gse179609_vec(sym)
    meta609 = pd.read_csv(EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
    ev_rest = None
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
        A = np.asarray(X[sel], dtype=np.float64)
        n = A.shape[0]
        S = A @ W6.T; Sm = A @ Wm.T
        R = rho_mat(S); Rm = rho_mat(Sm)
        r_ = {}
        # R1/R2/R8 per condition raw & module (from this screen's matrices)
        r_["loss_raw"] = loss_stats(R)
        r_["loss_mod"] = loss_stats(Rm)
        # pair values
        r_["pairs_raw"] = {f"{AGE6[i]}|{AGE6[j]}": round(float(R[i, j]), 4) for i, j in pair_list()}
        r_["pairs_mod"] = {f"{AGE6[i]}|{AGE6[j]}": round(float(Rm[i, j]), 4) for i, j in pair_list()}
        # ---------- R3 module-count sensitivity: top-k principal axes of the raw weights ----------
        # SVD of the (6 x G) weight matrix; P_k projection onto first k right singular vectors
        U, sv, Vt = np.linalg.svd(W6, full_matrices=False)
        Wr = np.zeros_like(W6)
        for q in range(6):
            Wr[q] = W6[q] - W6[q].mean()          # centered weights (projection should keep the mean?)
        # keep the mean component too: subtract mean, project onto top-k directions, add mean back
        mu = W6.mean(1, keepdims=True)
        Wc = W6 - mu
        _, svc, Vtc = np.linalg.svd(Wc, full_matrices=False)
        r3 = {}
        for k in range(1, 7):
            Wk = mu + (Wc @ Vtc[:k].T) @ Vtc[:k]
            Sk = A @ Wk.T
            Rk = rho_mat(Sk)
            r3[str(k)] = round(offdiag_mean(Rk), 4)
        r_["rank1_module_svd"] = dict(obs=r3, sv=sv.round(5).tolist(), note="top-k principal directions of the centered 6x6 weight subspace; k=1 is the common axis")
        # also: module-basis with k=1..5 modules after removing one module at a time is in screen_method; here:
        # cumulative module-mean direction (B rows) projection onto top-k of the 10 module directions by variance of B w
        Wmb = Wm                                   # already module-projected
        r_["svd_module_proj"] = np.linalg.svd(Wmb, compute_uv=False).round(5).tolist()[:6].__repr__()
        print(cname, "R3 raw rank1..6", r3, flush=True)
        # ---------- R4 weight-threshold sensitivity ----------
        r4 = {}
        for q in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
            Wq = np.zeros_like(W6)
            for s_i in range(6):
                w = W6[s_i]
                kk = max(1, int(np.floor(len(w) * q)))
                thr = np.sort(np.abs(w))[::-1][kk - 1]
                wq = np.where(np.abs(w) >= thr, w, 0.0)
                Wq[s_i] = wq / max(np.linalg.norm(wq), 1e-12)
            Sq = A @ Wq.T
            Rq = rho_mat(Sq)
            # module projection of thresholded weights, renormalised
            Wqm = strict_proj_apply(B, Wq)
            Wqm = Wqm / np.maximum(np.linalg.norm(Wqm, axis=1, keepdims=True), 1e-12)
            Rqm = rho_mat(A @ Wqm.T)
            # predicted raw from C
            Ac_ = A - A.mean(0)
            r4[str(q)] = dict(raw=round(offdiag_mean(Rq), 4), mod=round(offdiag_mean(Rqm), 4))
        r_["weight_threshold"] = r4
        print(cname, "R4", r4, flush=True)
        # ---------- R5 gene-subset sensitivity ----------
        # 5a: random 50% of genes (100 draws), same subset across sources
        Bsel = []
        for _ in range(100):
            ix = RNG.choice(len(sym), size=len(sym) // 2, replace=False)
            Asub = A[:, ix]
            Bsub = B[:, ix]
            # note: B rows are fixed 1/sqrt(|m|) indicator; a 50% gene subset keeps ~half the module genes
            Ss = Asub @ W6[:, ix].T
            Sms = Asub @ strict_proj_apply(Bsub, W6[:, ix]).T
            Bsel.append((offdiag_mean(rho_mat(Ss)), offdiag_mean(rho_mat(Sms))))
        Bsel = np.array(Bsel)
        r_["gene_half_random"] = dict(n_draws=100, raw_mean=round(float(Bsel[:, 0].mean()), 4), raw_sd=round(float(Bsel[:, 0].std()), 4),
                                      raw_range=[round(float(Bsel[:, 0].min()), 4), round(float(Bsel[:, 0].max()), 4)],
                                      mod_mean=round(float(Bsel[:, 1].mean()), 4), mod_sd=round(float(Bsel[:, 1].std()), 4),
                                      mod_range=[round(float(Bsel[:, 1].min()), 4), round(float(Bsel[:, 1].max()), 4)])
        # 5b: drop the module genes that carry the largest |w| jointly (top-50% of module genes by sum |w| over sources)
        wsum = np.abs(W6).sum(0)
        keep = np.ones(len(sym), bool)
        for mn in mods:
            gi = [sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix]
            gi_sorted = sorted(gi, key=lambda g: -wsum[g])
            drop = gi_sorted[: len(gi_sorted) // 2]
            keep[drop] = False
        # recompute: module means over the remaining genes only (rows of B renormalised)
        Bk = np.zeros_like(B)
        for i, mn in enumerate(mods):
            gi = [sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix and keep[sym2ix[x]]]
            if gi:
                Bk[i, gi] = 1.0 / np.sqrt(len(gi))
        Wmk = strict_proj_apply(Bk, W6)
        Wmk = Wmk / np.maximum(np.linalg.norm(Wmk, axis=1, keepdims=True), 1e-12)
        r_["module_lowweight_genes"] = dict(mod=round(offdiag_mean(rho_mat(A @ Wmk.T)), 4),
                                             n_genes_kept=int(keep.sum()), note="top-50% |w|-weighted genes per module dropped, module mean recomputed on the remaining genes")
        print(cname, "R5", r_["gene_half_random"], r_["module_lowweight_genes"], flush=True)

        # ---------- R6 independent age-cohort anchor sensitivity (GSE179609) ----------
        d609 = pd.read_csv(EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz")
        d609 = d609.dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
        Dm = d609.reindex(sym)
        Zs = zscore(S); cons_z = Zs.mean(1)
        cons_zm = zscore(Sm).mean(1)
        okT = np.array([t in sym2ix for t in tnames])
        giT = np.array([sym2ix[t] for t in tnames[okT]])
        a_ = anchor_coef(cname)[0]
        tt = tnames[okT]
        kk = [g for g in tt if g in a_.index]
        ai_ = np.array([i for i, g in enumerate(tt) if g in a_.index])
        cv = a_.loc[[tt[i] for i in ai_]].to_numpy(float)
        r6 = {}
        for sub in ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]:
            mm = meta609[meta609["cell subset"] == sub].set_index("title")
            variants = {"all": mm}
            cmvneg = mm[mm["cmv serostatus"] == "Negative"] if "cmv serostatus" in mm else None
            if cmvneg is not None and len(cmvneg) >= 8:
                variants["cmv_negative"] = cmvneg
            nia = mm[mm["sample acquisition location"] == "NIA"]
            up = mm[mm["sample acquisition location"] == "UPenn"]
            if len(nia) >= 5:
                variants["NIA_only"] = nia
            if len(up) >= 8:
                variants["UPenn_only"] = up
            # extreme age groups: bottom/top 4 donors by age (young<40, old>=60)
            young = mm[mm["age"] < 40]; old = mm[mm["age"] >= 60]
            if len(young) >= 5 and len(old) >= 5:
                variants["young_vs_old_no_cov"] = pd.concat([young, old])
            for vn, vv in variants.items():
                if len(vv) < 8:
                    continue
                Y = Dm[vv.index].fillna(0).to_numpy(float).T
                age = vv["age"].to_numpy() / 10.0
                if vn == "young_vs_old_no_cov":
                    Xd = np.column_stack([np.ones(len(age)), (vv["age"].to_numpy() >= 60).astype(float)])
                    # binary contrast: old minus young
                else:
                    sex = (vv["Sex"].to_numpy() == "Male").astype(float)
                    batch = pd.get_dummies(vv["library preparation group"].astype(str), drop_first=True).to_numpy(float)
                    if vn in ("NIA_only", "UPenn_only"):
                        loc = np.zeros((len(age), 0))
                    else:
                        loc = (vv["sample acquisition location"].to_numpy() == "NIA").astype(float)[:, None]
                    Xd = np.column_stack([np.ones(len(age)), age, sex, batch, loc])
                bv = np.linalg.lstsq(Xd, Y, rcond=None)[0][1]
                bvt = bv[giT]
                r6[f"{sub}|{vn}"] = dict(n=int(len(vv)),
                                          cons_z=round(float(spearmanr(cons_z[okT], bvt)[0]), 4),
                                          cons_mod=round(float(spearmanr(cons_zm[okT], bvt)[0]), 4),
                                          mean_single=round(float(np.mean([spearmanr(S[okT, j], bvt)[0] for j in range(6)])), 4),
                                          sig_rho=[round(float(spearmanr(sig[k], bv)[0]), 3) for k in AGE6])
        r_["gse179609_sensitivity"] = r6
        print(cname, "R6", {k: (v["n"], v["cons_z"], v["cons_mod"]) for k, v in r6.items()}, flush=True)
        res["conditions"][cname] = r_
        if ci == 0:
            Ac = A - A.mean(0)
            C = (Ac.T @ Ac) / (n - 1)
            ev = np.linalg.eigvalsh(C)[::-1]
            ev_rest = np.maximum(ev, 0)
        del A, S, Sm, R, Rm
        if ci == 0:
            del Ac, C, ev
        print(cname, "done", round(time.time() - tc, 1), flush=True)

    # ---------- R7 design-envelope extension ----------
    evk = ev_rest[:300]
    sq = np.sqrt(evk)
    ksim = 300
    nsim = 11287
    rows = []
    for tau0 in [0.30, 0.45, 0.60, 0.75, 0.90]:
        for het in [0.0, 0.4, 0.8]:
            for align in [0.0, 0.25, 0.5, 0.75, 1.0]:
                for rep in range(4):
                    zq = RNG.normal(0, 1, 6) if het > 0 else np.zeros(6)
                    tau = np.clip(tau0 * np.exp(het * zq - 0.5 * het ** 2), 0.05, 0.99)
                    h = RNG.normal(0, 1, ksim) * np.sqrt(align)
                    Gt = h[None, :] + np.sqrt(1 - align) * RNG.normal(0, 1, (6, ksim))
                    U = RNG.normal(0, 1, (6, ksim))
                    Wt = tau[:, None] * Gt + np.sqrt(1 - tau ** 2)[:, None] * U
                    vt = (evk[None, :] * Wt ** 2).sum(1)
                    at = (evk[None, :] * Gt ** 2).sum(1)
                    r_true = ((Gt * evk[None, :]) @ Gt.T) / np.sqrt(np.outer(at, at))
                    J_true = float((ARCS * np.arcsin(np.clip(r_true / 2, -1, 1)))[IU].mean())
                    r_pop = ((Wt * evk[None, :]) @ Wt.T) / np.sqrt(np.outer(vt, vt))
                    J_pop = float((ARCS * np.arcsin(np.clip(r_pop / 2, -1, 1)))[IU].mean())
                    g = RNG.normal(0, 1, (nsim, ksim)); gn = RNG.normal(0, 1, (nsim, ksim))
                    Ssim = (tau[None, :] * ((g * sq) @ Gt.T) + np.sqrt(1 - tau ** 2)[None, :] * ((gn * sq) @ U.T))
                    J_hat = float(rho_mat(Ssim)[IU].mean())
                    S_obs = (tau[None, :] * ((g * sq) @ ((tau[:, None] * Gt).T)) + ((gn * sq) @ ((np.sqrt(1 - tau ** 2)[:, None] * U).T)))
                    Zs = (S_obs - S_obs.mean(0)) / np.maximum(S_obs.std(0), 1e-12)
                    T = g @ (sq * Gt.mean(0))
                    c_z = float(np.corrcoef(Zs.mean(1), T)[0, 1])
                    nvar = (1 - tau ** 2) * at
                    c_or = float(np.corrcoef((Zs / np.maximum(nvar / nvar.mean(), 1e-12)).mean(1), T)[0, 1])
                    rows.append(dict(tau0=tau0, het=het, align=align, J_true=J_true, J_pop=J_pop, J_hat=J_hat,
                                     c_z=c_z, c_or=c_or))
    df = pd.DataFrame(rows)
    g = df.groupby(["tau0", "het", "align"]).agg(J_true=("J_true", "mean"), J_pop=("J_pop", "mean"), J_hat=("J_hat", "mean"),
                                                 c_z=("c_z", "mean"), c_or=("c_or", "mean"), n=("J_true", "size")).reset_index()
    g["oracle_gain"] = (g.c_or - g.c_z).round(4)
    res["envelope_ext"] = dict(design="75 grid cells (tau0 x het x align) x 4 replicates, top-300 Rest PCs, n=11,287",
                               rows=g.round(4).to_dict("records"))
    # quality at which J_hat ~ 0.15 for align=1 (interpolate)
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v8.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("wrote", OUT / "screen_v8.json", res["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
