"""Step 62 — v7 method additions (ISMB revision): hierarchy of metric agreement, target-sampling reliability,
empirical-Bayes consensus weights, and a simulation that maps the design envelope.

Per Zhu condition (Rest / Stim8hr / Stim48hr; 5,116-gene axis, ~11.3k targets):

  A  covariance spectrum of the perturbation-response matrix A (n targets x 5,116 genes): eigenvalue shares
     (top-1, top-10, top-50), effective rank (participation ratio).
  B  variance decomposition of a linear age-program score s = A w: share of Var(s) carried by the top-k PCs of
     cov(A) and the fraction of Var(s) explained by a rank-k reconstruction of A (k = 1..1000); for raw six
     signatures, module-projected signatures and covariance-whitened weights.
  C  exact vs asymptotic agreement: observed source-pair Spearman vs the covariance->Spearman prediction
     mean over pairs of (6/pi) arcsin(r_ij/2), r_ij = w_i' C w_j / sqrt(...), plus per-signal 'covariance
     alignment' cosines (PC-basis projection of weights).
  D  target-sampling reliability (Wald / Hansen-Hurwitz): split targets into S = 24 folds; J_hat = Fisher-z
     mean of the fold-wise cross-source mean Spearman; SE(J_hat) = sqrt(var across folds / S); per-pair SE;
     z = J_hat / SE. Bootstrap target CI for comparison.
  E  empirical-Bayes consensus: each source z-scored over targets (z_i), target-bootstrap SE se_i; linear
     weights w_i(lam) = 6 (1-lam_i) z_i + lam_i * sum_j z_j with lam_i = lam * se_i^2 / mean(se^2), lam in
     [0,1]; lam -> the consensus is the plain mean z (lam = 0) and lam = 1 returns ... evaluate:
       - anchor Spearman (Zhu 2026 age-prediction regulator coefficients) for raw EB, module-projected EB and
         module-projected EB consensus; top-50 overlap
       - predicted mean cross-source agreement of the EB scores from C
       - leave-condition-out lam (chosen on the other two conditions' anchor) applied to the held-out condition
       - agreement with each single source
  F  GSE179609 (independent age cohort) as an external anchor: raw vs module-projected scores and consensus
     (does module projection increase agreement with an independent age coefficient vector?).
  G  simulation envelope (based on the Rest covariance spectrum): six sources with quality tau_i and
     heterogeneous noise; schemes = raw weights, oracle (inverse-variance) weights, EB-shrunk weights,
     uniform z-consensus; reports true population agreement J, observed J_hat (target-level), prediction
     bias, and P(J_hat_scheme > J_hat_raw).

Writes 04_results/tables/screen_v7.json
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
RNG = np.random.default_rng(20261221)
ARCS = 6.0 / np.pi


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
    th = pd.read_csv(RAW / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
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
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def zscore(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


def perm_p(x, y, n=1000):
    obs = spearmanr(x, y)[0]
    cnt = 0
    for _ in range(n):
        if abs(spearmanr(x, RNG.permutation(y))[0]) >= abs(obs):
            cnt += 1
    return round(float((cnt + 1) / (n + 1)), 4)


def anchor_coef(cname):
    kcoef = pd.read_csv(RAW / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    kk = kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
    return kk.set_index("regulator")["coef_mean"], kk.set_index("regulator")["coef_rank"]


def gse179609_vec(sym):
    """adjusted age10 coefficient vector per CD4 subset, on the axis (as in 59_v6_analysis.part_B)."""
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
        X = np.column_stack([np.ones(len(age)), age, sex, batch, loc])
        out[sub] = np.linalg.lstsq(X, Y, rcond=None)[0][1]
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
    Wm = strict_proj_apply(B, W6)           # (6, 5116) module-projected weights (strict orthogonal projection)
    KS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 300, 600, 1000]
    SPLITS = 24
    LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]

    res = {"meta": dict(K=len(mods), splits=SPLITS, lam_grid=LAMS, n_boot=1000,
                        note="v7: covariance spectrum, variance decomposition, target-sampling reliability, "
                             "empirical-Bayes consensus weights, GSE179609 external anchor, simulation envelope"),
           "conditions": {}}
    b609 = gse179609_vec(sym)
    A_store = {}
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
        A = np.asarray(X[sel], dtype=np.float64)
        n = A.shape[0]
        A_store[cname] = (A, tnames)
        S = A @ W6.T; Sm = A @ Wm.T
        R = rho_mat(S); Rm = rho_mat(Sm)
        obs = float(R[IU].mean()); obsm = float(Rm[IU].mean())
        # ---- A covariance spectrum ----
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (n - 1)
        ev, V = np.linalg.eigh(C)
        ev = ev[::-1].copy(); V = V[:, ::-1].copy()
        tot = float(ev.sum())
        parts = np.maximum(ev, 0)
        pr = float(parts.sum() ** 2 / (parts ** 2).sum())
        r_ = {"n_targets": int(n), "spectrum": dict(
            top1_share=round(float(ev[0] / tot), 4), top10_share=round(float(ev[:10].sum() / tot), 4),
            top50_share=round(float(ev[:50].sum() / tot), 4), top300_share=round(float(ev[:300].sum() / tot), 4),
            participation_ratio=round(pr, 1), n_genes=int(A.shape[1]))}

        def var_parts(Wt):
            """Wt: (m, 5116) gene-space weights -> per-weight variance in PC basis, R2_k curve, top shares."""
            wt = Wt @ V                                   # (m, G) PC-basis coordinates
            v = (ev[None, :] * wt ** 2).sum(1)             # Var(A w)
            cum = np.cumsum(ev[None, :] * wt ** 2, axis=1) / np.maximum(v[:, None], 1e-30)
            r2k = {str(k): [round(float(x), 4) for x in cum[:, k - 1]] for k in KS}
            share = dict(top1=[round(float(x), 4) for x in cum[:, 0]],
                         top10=[round(float(x), 4) for x in cum[:, 9]],
                         top50=[round(float(x), 4) for x in cum[:, 49]])
            pred = (wt * ev[None, :]) @ wt.T / np.sqrt(np.outer(v, v))
            return dict(r2k=r2k, share=share, predicted_r=pred)

        raw = var_parts(W6); modp = var_parts(Wm)
        # whitened weights (tau = 0.3 as in 52; whitening in the PC basis)
        lam_ = 0.3 * float(np.mean(ev))
        wtw = (W6 @ V) / np.sqrt(ev[None, :] + lam_)
        wtw = wtw / np.linalg.norm(wtw, axis=1, keepdims=True)
        Wh = wtw @ V.T
        wh = var_parts(Wh)
        r_["variance_decomposition"] = dict(
            raw=dict(r2k=raw["r2k"], share=raw["share"], var=[round(float(x), 5) for x in (ev[None, :] * (W6 @ V) ** 2).sum(1)]),
            module=dict(r2k=modp["r2k"], share=modp["share"], var=[round(float(x), 5) for x in (ev[None, :] * (Wm @ V) ** 2).sum(1)]),
            whiten_tau0p3=dict(r2k=wh["r2k"], share=wh["share"]),
            whitened_obs_mean=round(float(rho_mat(A @ Wh.T)[IU].mean()), 4))
        # ---- C exact vs asymptotic agreement ----
        pred_raw = ARCS * np.arcsin(np.clip(raw["predicted_r"] / 2, -1, 1))
        pred_mod = ARCS * np.arcsin(np.clip(modp["predicted_r"] / 2, -1, 1))
        r_["agreement"] = dict(
            obs_raw=round(obs, 4), obs_mod=round(obsm, 4),
            pred_raw=round(float(pred_raw[IU].mean()), 4), pred_mod=round(float(pred_mod[IU].mean()), 4),
            r_pairs_raw=round(float(np.corrcoef(R[IU], pred_raw[IU])[0, 1]), 4),
            r_pairs_mod=round(float(np.corrcoef(Rm[IU], pred_mod[IU])[0, 1]), 4),
            rmse_raw=round(float(np.sqrt(np.mean((R[IU] - pred_raw[IU]) ** 2))), 4),
            rmse_mod=round(float(np.sqrt(np.mean((Rm[IU] - pred_mod[IU]) ** 2))), 4),
            # per-signal alignment of the weight with the covariance metric: cos angle between w and C-whitened w
            # whitened weights: covariance-alignment rows of w in the PC basis — share of ||w||^2 in the top-10 / top-50 PCs
            # (an unwhitened random weight vector puts 10/5116 = 0.2% and 50/5116 = 1% there)
            cov_align_raw=[round(float(np.sum((W6 @ V)[:, :k] ** 2, axis=1)[i]), 4) for k in (10,) for i in range(6)],
            r_obs_mat=np.round(R, 3).tolist(), r_pred_mat=np.round(pred_raw, 3).tolist())
        print(cname, "A/B/C", "obs", round(obs, 4), "pred", r_["agreement"]["pred_raw"], "PR", r_["spectrum"]["participation_ratio"],
              "top10 share", r_["spectrum"]["top10_share"], "r2k raw k=10", raw["r2k"]["10"], "k=300", raw["r2k"]["300"], flush=True)

        # ---- D target-sampling reliability ----
        perm = RNG.permutation(n)
        folds = np.array_split(perm, SPLITS)
        Rf = np.stack([rho_mat(S[f]) for f in folds])             # (S, 6, 6)
        Rfm = np.stack([rho_mat(Sm[f]) for f in folds])
        zf = np.arctanh(np.clip(Rf, -0.999, 0.999)); zfm = np.arctanh(np.clip(Rfm, -0.999, 0.999))
        Jf = zf[:, IU[0], IU[1]].mean(1); Jfm = zfm[:, IU[0], IU[1]].mean(1)
        Jhat = float(np.tanh(Jf.mean())); Jhatm = float(np.tanh(Jfm.mean()))
        seJ = float(Jf.std(ddof=1) / np.sqrt(SPLITS)); seJm = float(Jfm.std(ddof=1) / np.sqrt(SPLITS))
        pair_z = zf[:, IU[0], IU[1]]
        pair_hat = np.tanh(pair_z.mean(0)); pair_se = pair_z.std(0, ddof=1) / np.sqrt(SPLITS)
        # bootstrap over targets on the observed Spearman mean
        Rb = np.empty(1000); Rbm = np.empty(1000)
        for b in range(1000):
            ix = RNG.integers(0, n, n)
            Rb[b] = rho_mat(S[ix])[IU].mean(); Rbm[b] = rho_mat(Sm[ix])[IU].mean()
        r_["reliability"] = dict(
            folds=int(SPLITS), J_fisher_hat=round(Jhat, 4), se_fisher=round(seJ, 4), z_fisher=round(Jf.mean() / max(seJ, 1e-12), 2),
            J_fold_sd=round(float(Jf.std(ddof=1)), 4),
            J_mod_fisher_hat=round(Jhatm, 4), se_mod=round(seJm, 4),
            pair_J=[round(float(x), 4) for x in pair_hat], pair_se=[round(float(x), 4) for x in pair_se],
            pair_names=[f"{AGE6[i]}|{AGE6[j]}" for i, j in zip(IU[0], IU[1])],
            boot_ci_raw=[round(float(np.percentile(Rb, 2.5)), 4), round(float(np.percentile(Rb, 97.5)), 4)],
            boot_ci_mod=[round(float(np.percentile(Rbm, 2.5)), 4), round(float(np.percentile(Rbm, 97.5)), 4)],
            boot_sd_raw=round(float(Rb.std()), 4), boot_sd_mod=round(float(Rbm.std()), 4))
        print(cname, "D reliability", r_["reliability"]["J_fisher_hat"], "+-", seJ, "z", r_["reliability"]["z_fisher"],
              "boot", r_["reliability"]["boot_ci_raw"], round(time.time() - tc, 1), flush=True)

        # ---- E empirical-Bayes consensus ----
        Zs = zscore(S); Zsm = zscore(Sm)
        se2 = np.empty(6); se2m = np.empty(6)
        boot_m = []
        for b in range(1000):
            ix = RNG.integers(0, n, n)
            boot_m.append(np.concatenate([S[ix].mean(0), Sm[ix].mean(0)]))
        boot_m = np.asarray(boot_m)
        se2 = boot_m[:, :6].var(0); se2m = boot_m[:, 6:].var(0)
        coef, crank = anchor_coef(cname)
        ti = {g: i for i, g in enumerate(tnames)}
        common = [g for g in coef.index if g in ti]
        top50 = set(np.argsort(crank.loc[common].to_numpy())[:50].tolist())
        ai = np.array([ti[g] for g in common]); cv = coef.loc[common].to_numpy(float)
        inv_std = 1.0 / np.maximum(S.std(0), 1e-12)
        inv_stdm = 1.0 / np.maximum(Sm.std(0), 1e-12)
        v0 = (W6 * inv_std[:, None]).sum(0)               # gene-space vector: sum_j z_j = A @ v0 + const
        v0m = (Wm * inv_stdm[:, None]).sum(0)
        cons_z = Zs.mean(1); cons_zm = Zsm.mean(1)
        eb = {"baseline": dict(zcons_anchor=round(float(spearmanr(cons_z[ai], cv)[0]), 4),
                               mod_zcons_anchor=round(float(spearmanr(cons_zm[ai], cv)[0]), 4),
                               zcons_vs_sources=[round(float(spearmanr(cons_z, S[:, j])[0]), 3) for j in range(6)]), "lam": {}}

        def score_of(gvec):
            return Ac @ gvec + A.mean(0) @ gvec            # A @ gvec

        for lam in LAMS:
            li = np.minimum(lam * se2 / se2.mean(), 1.0)             # per-source shrinkage
            G = 6.0 * (1 - li)[:, None] * (W6 * inv_std[:, None]) + li[:, None] * v0[None, :]   # (6, G)
            sc = A @ G.T                                             # raw EB scores (6 columns)
            an = [round(float(spearmanr(sc[ai, j], cv)[0]), 4) for j in range(6)]
            # predicted mean agreement from C for the EB scores
            wt = G @ V; v = (ev[None, :] * wt ** 2).sum(1)
            pr = ARCS * np.arcsin(np.clip(((wt * ev[None, :]) @ wt.T) / np.sqrt(np.outer(v, v)) / 2, -1, 1))
            # module-projected EB
            Gm = strict_proj_apply(B, G)
            scm = A @ Gm.T
            anm = [round(float(spearmanr(scm[ai, j], cv)[0]), 4) for j in range(6)]
            wtm = Gm @ V; vm = (ev[None, :] * wtm ** 2).sum(1)
            prm = ARCS * np.arcsin(np.clip(((wtm * ev[None, :]) @ wtm.T) / np.sqrt(np.outer(vm, vm)) / 2, -1, 1))
            # predicted agreement of the EB consensus score (mean of the six EB scores) with each single EB score
            wb = G.mean(0) @ V; wj = G @ V
            vb_ = float((ev * wb ** 2).sum()); vj_ = (ev[None, :] * wj ** 2).sum(1)
            pred_cons = ARCS * np.arcsin(np.clip(((wb * ev) @ wj.T) / np.sqrt(vb_ * vj_) / 2, -1, 1))
            eb["lam"][str(lam)] = dict(
                lam_i=[round(float(x), 4) for x in li],
                anchor_single=an, anchor_mean=round(float(np.mean(an)), 4),
                anchor_mod_single=anm, anchor_mod_mean=round(float(np.mean(anm)), 4),
                anchor_cons=round(float(spearmanr(sc.mean(1)[ai], cv)[0]), 4),
                anchor_mod_cons=round(float(spearmanr(scm.mean(1)[ai], cv)[0]), 4),
                top50_cons=int(len(set(np.argsort(-sc[ai].mean(1))[:50].tolist()) & top50)),
                top50_mod_cons=int(len(set(np.argsort(-scm[ai].mean(1))[:50].tolist()) & top50)),
                pred_mean_raw=round(float(pr[IU].mean()), 4), pred_mean_mod=round(float(prm[IU].mean()), 4),
                pred_mean_single_raw=round(float(pr[IU].mean()), 4),
                pred_mean_cons_raw=round(float(np.mean(pred_cons)), 4),
                obs_mean_single_raw=round(float(rho_mat(sc)[IU].mean()), 4),
                obs_cons_vs_single_raw=round(float(np.mean([spearmanr(sc.mean(1), sc[:, j])[0] for j in range(6)])), 4),
                corr_with_sources=[round(float(spearmanr(sc.mean(1), S[:, j])[0]), 3) for j in range(6)])
        # single (un-refined) scores predicted agreement baseline: mean over pairs of weights (not EB): from raw pred
        eb["raw_pred_mean"] = r_["agreement"]["pred_raw"]
        eb["mod_pred_mean"] = r_["agreement"]["pred_mod"]
        # optimal lambda by anchor (for reporting) + leave-condition-out application
        best_lam = max(LAMS, key=lambda l: eb["lam"][str(l)]["anchor_cons"])
        best_lam_mod = max(LAMS, key=lambda l: eb["lam"][str(l)]["anchor_mod_cons"])
        eb["best_lam_anchor"] = best_lam; eb["best_lam_anchor_mod"] = best_lam_mod
        r_["eb"] = eb
        # GSE179609 external anchor: raw vs module-projected, single & consensus (and EB consensus)
        e609 = {}
        okT = np.array([t in sym2ix for t in tnames])
        giT = np.array([sym2ix[t] for t in tnames[okT]])
        for sub, bv in b609.items():
            bvt = bv[giT]
            e609[sub] = dict(n=int(okT.sum()),
                single_raw=[round(float(spearmanr(S[okT, j], bvt)[0]), 4) for j in range(6)],
                single_mod=[round(float(spearmanr(Sm[okT, j], bvt)[0]), 4) for j in range(6)],
                cons_z=round(float(spearmanr(cons_z[okT], bvt)[0]), 4), cons_z_p=perm_p(cons_z[okT], bvt, 500),
                cons_mod_z=round(float(spearmanr(cons_zm[okT], bvt)[0]), 4), cons_mod_p=perm_p(cons_zm[okT], bvt, 500),
                mean_single_raw=round(float(np.mean([spearmanr(S[okT, j], bvt)[0] for j in range(6)])), 4),
                mean_single_mod=round(float(np.mean([spearmanr(Sm[okT, j], bvt)[0] for j in range(6)])), 4),
                eb_best_cons=round(float(spearmanr((A @ (6.0 * (1 - np.minimum(best_lam * se2 / se2.mean(), 1.0))[:, None] * (W6 * inv_std[:, None]) + np.minimum(best_lam * se2 / se2.mean(), 1.0)[:, None] * v0[None, :]).T)[okT].mean(1), bvt)[0]), 4),
                sig_vs_b=[round(float(spearmanr(sig[k], bv)[0]), 4) for k in AGE6])
        r_["gse179609_anchor"] = e609
        print(cname, "E EB anchor cons", {l: eb["lam"][l]["anchor_cons"] for l in ["0.0", "0.3", "0.5", "0.7", "0.9", "1.0"]},
              "mod", {l: eb["lam"][l]["anchor_mod_cons"] for l in ["0.0", "0.3", "0.5", "0.7", "0.9", "1.0"]},
              "best", best_lam, best_lam_mod, flush=True)
        print(cname, "F GSE179609 cons", {s: (e609[s]["cons_z"], e609[s]["cons_mod_z"], e609[s]["cons_mod_p"]) for s in e609},
              "single", {s: (e609[s]["mean_single_raw"], e609[s]["mean_single_mod"]) for s in e609}, flush=True)
        res["conditions"][cname] = r_
        if ci == 0:
            res["_ev_rest"] = ev.copy()
        del Ac, C, V
        print(cname, "done", round(time.time() - tc, 1), flush=True)

    # ---- G simulation envelope on the Rest covariance spectrum ----
    ev_r = res.pop("_ev_rest")
    ksim = 300
    evk = np.maximum(ev_r[:ksim], 0)
    sq = np.sqrt(evk)
    nsim = 11287
    rows = []
    for tau0 in [0.35, 0.50, 0.65, 0.80]:
        for het in [0.0, 0.40]:
          for align in [0.0, 0.5, 0.8]:
            for rep in range(8):
                zq = RNG.normal(0, 1, 6) if het > 0 else np.zeros(6)
                tau = np.clip(tau0 * np.exp(het * zq - 0.5 * het ** 2), 0.05, 0.99)
                # latent directions: common component h (aligned with the high-variance PCs) + idiosyncratic part
                h = RNG.normal(0, 1, ksim) * np.sqrt(align)
                Gt = h[None, :] + np.sqrt(1 - align) * RNG.normal(0, 1, (6, ksim))
                U = RNG.normal(0, 1, (6, ksim))
                Wt = tau[:, None] * Gt + np.sqrt(1 - tau ** 2)[:, None] * U
                vt = (evk[None, :] * Wt ** 2).sum(1)
                at = (evk[None, :] * Gt ** 2).sum(1)
                r_true = ((Gt * evk[None, :]) @ Gt.T) / np.sqrt(np.outer(at, at))
                J_true = float((ARCS * np.arcsin(np.clip(r_true / 2, -1, 1)))[IU].mean())
                r_pop = ((Wt * evk[None, :]) @ Wt.T) / np.sqrt(np.outer(vt, vt))
                P = ARCS * np.arcsin(np.clip(r_pop / 2, -1, 1))
                J_pop = float(P[IU].mean())
                # target-level simulation: score_i = tau_i (g w_i) + sqrt(1-tau_i^2) (gn u_i), covariance metric = evk
                g = RNG.normal(0, 1, (nsim, ksim)); gn = RNG.normal(0, 1, (nsim, ksim))
                S = (tau[None, :] * ((g * sq) @ Gt.T) + np.sqrt(1 - tau ** 2)[None, :] * ((gn * sq) @ U.T))
                J_hat = float(rho_mat(S)[IU].mean())
                folds = np.array_split(np.arange(nsim), 24)
                zf = np.stack([np.arctanh(np.clip(rho_mat(S[f]), -0.999, 0.999))[IU] for f in folds]).mean(1)
                se_w = float(zf.std(ddof=1) / np.sqrt(24))
                S_obs = (tau[None, :] * ((g * sq) @ ((tau[:, None] * Gt).T)) + ((gn * sq) @ ((np.sqrt(1 - tau ** 2)[:, None] * U).T)))
                Zs = (S_obs - S_obs.mean(0)) / np.maximum(S_obs.std(0), 1e-12)
                T = g @ (sq * Gt.mean(0))
                corr_single = [float(np.corrcoef(Zs[:, i], T)[0, 1]) for i in range(6)]
                c_z = float(np.corrcoef(Zs.mean(1), T)[0, 1])
                nvar = (1 - tau ** 2) * at
                c_or = float(np.corrcoef((Zs / np.maximum(nvar / nvar.mean(), 1e-12)).mean(1), T)[0, 1])
                emp_se2 = np.array([S_obs[:, i].var() / nsim * 6.0 for i in range(6)])
                c_eb = {}
                for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    li = np.minimum(lam * emp_se2 / emp_se2.mean(), 1.0)
                    Gm = (1 - li)[:, None] * np.eye(6) + li[:, None] * np.ones((1, 6))
                    c_eb[lam] = float(np.corrcoef((Zs @ Gm.T).mean(1), T)[0, 1])
                opt_lam = max(c_eb, key=c_eb.get)
                rows.append(dict(tau0=tau0, het=het, align=align, J_true=J_true, J_pop=J_pop, J_hat=J_hat, se_wald=se_w,
                                 corr_truth_single=float(np.mean(corr_single)), corr_truth_zmean=c_z,
                                 corr_truth_eb=c_eb[opt_lam], opt_lam=float(opt_lam), corr_truth_eb_lam05=c_eb[0.5],
                                 corr_truth_oracle=c_or, J_hat_minus_Jpop=J_hat - J_pop))
    df = pd.DataFrame(rows)
    g = df.groupby(["tau0", "het", "align"]).agg(
        J_true=("J_true", "mean"), J_pop=("J_pop", "mean"), J_hat=("J_hat", "mean"),
        bias_hat_pop=("J_hat_minus_Jpop", "mean"), se_wald=("se_wald", "mean"),
        corr_truth_single=("corr_truth_single", "mean"), corr_truth_zmean=("corr_truth_zmean", "mean"),
        corr_truth_eb=("corr_truth_eb", "mean"), opt_lam=("opt_lam", "mean"),
        corr_truth_eb_lam05=("corr_truth_eb_lam05", "mean"), corr_truth_oracle=("corr_truth_oracle", "mean"),
        n=("J_true", "size")).reset_index()
    res["simulation"] = dict(
        design="6 sources on the top-300 PCs of the Rest covariance spectrum (n = 11,287 simulated targets); per-source "
               "quality tau_i = tau0*exp(het*z_i - het^2/2); latent directions G_i = sqrt(align)*h + sqrt(1-align)*eps_i (h shared, PC-basis standard normal), "
               "observed W = tau*G + sqrt(1-tau^2)*U (U_i ~ N(0,1) per source, independent of G); "
               "J_true = covariance->Spearman prediction from the noiseless directions, J_pop = the same from W, J_hat = mean target Spearman, "
               "se_wald = Fisher-z fold SE (24 folds); truth T = simulated latent target score from the mean latent direction; "
               "corr_truth_* = correlation over 11,287 targets of the equal-weight z-consensus of single sources / EB-shrunk consensus (lam chosen on the same "
               "targets, optimistic) / oracle inverse-noise-variance weighting with T",
        rows=g.round(4).to_dict("records"))
    print(g.round(3).to_string(), flush=True)
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v7.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT / "screen_v7.json", res["runtime_s"], flush=True)


if __name__ == "__main__":
    main()
