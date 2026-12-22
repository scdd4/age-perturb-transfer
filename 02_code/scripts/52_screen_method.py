"""Step 52 — constructive methods and pathway-level benchmark on the genome-scale readout (v2).

For each of the three culture conditions (Rest / Stim8hr / Stim48hr; 5,116-gene axis, ~11.3k targets):

  A  module-basis projection: weights projected onto the 10 CD4 age modules (CD4_AGE_MODULES_V2),
     • observed source-pair matrix
     • random matched-size basis null (200 draws)
     • leave-one-module-out (10)
     • shrinkage continuum alpha in {0, .25, .5, .75, 1}
     • tier sensitivity (REPLICATED_DIR_P05 vs DISCOVERY_PERM_Q05 modules)
     • module-level weight matrix (10 x 6) and its pairwise Pearson range
  B  gene-set library controls: Hallmark 2020, Reactome 2024, GO BP 2023 projections
  C  whitening (ridge on response covariance C = cov(A)): in-sample tau grid; cross-condition transfer
     (C estimated on one condition, applied to another)
  D  low-rank SVD controls (k = 5, 10, 20, 50, 100, 300)
  E  consensus scores: leave-one-source-out z-mean consensus vs each source; rank-mean consensus;
     reliability-weighted consensus (weights from each source's cross-condition stability)
  F  external anchor: Zhu 2026 aging-prediction regulator coefficients
     (aging_prediction_condition_comparison_regulator_coefficients.csv, per condition) — Spearman
     with each single-source score, z-mean consensus, rank-mean consensus, module-projected scores
     and module-projected consensus; top-50 overlap with the top regulator coefficients.
     Also polarization anchor (Th2/Th1 ota_* coefficients) as a positive control for the anchor itself.
  G  22-target Freimer panel: raw vs module-projected cross-donor cross-source Spearman

Reads  01_data/derived/screen_logfc_5116.npy, screen_logfc_5116_meta.npz, arrays.npz, signature sources.
Writes 04_results/tables/screen_method.json, 04_results/tables/screen_method_extra.npz
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.utils.extmath import randomized_svd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
IU = np.triu_indices(6, 1)
COEF_KEY = {"Rest": "CD4T_Rest", "Stim8hr": "CD4T_Stim8hr", "Stim48hr": "CD4T_Stim48hr"}
POL_KEY = {"Rest": "ota_Rest", "Stim8hr": "ota_Stim8hr", "Stim48hr": "ota_Stim48hr"}


def build_signatures(sym):
    z = np.load(D / "arrays.npz", allow_pickle=False)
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


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def stat6(S):
    M = rho_mat(S)[:6, :6]
    o = M[IU]
    return dict(mean=round(float(o.mean()), 4), min=round(float(o.min()), 4), max=round(float(o.max()), 4),
                z78=round(float(M[0, 1]), 4), zcima=round(float(M[0, 4]), 4), z275=round(float(M[0, 2]), 4),
                z271=round(float(M[0, 3]), 4), zSL=round(float(M[0, 5]), 4), mat=np.round(M, 3).tolist())


def make_basis(mod_df, sym, sym2ix, tier=None, min_size=5):
    mm = mod_df if tier is None else mod_df[mod_df.tier == tier]
    mods = sorted(mm.module.unique())
    rows, names = [], []
    for mn in mods:
        ii = sorted({sym2ix[x] for x in set(mm[mm.module == mn].gene) if x in sym2ix})
        if len(ii) >= min_size:
            v = np.zeros(len(sym), dtype=np.float32)
            v[ii] = 1.0 / np.sqrt(len(ii))
            rows.append(v)
            names.append(mn)
    return np.stack(rows), names


def strict_proj(B):
    """Orthogonal projection onto the row space of B: P = B^T (B B^T)^+ B.

    Rows of B need not be orthogonal (age modules overlap), so B^T B is only a
    frame/synthesis operator; the orthogonal projection uses the pseudo-inverse
    of the module Gram matrix.  Equal to Q Q^T for an orthonormal QR basis of B^T.
    """
    B = np.asarray(B, dtype=np.float64)
    return B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B


def strict_proj_apply(B, W):
    """Apply the orthogonal module projection to weight rows without forming P: returns W @ P."""
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def load_gmt(path, sym2ix, min_size=5):
    rows = []
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        ii = [sym2ix[x] for x in set(f[2:]) if x in sym2ix]
        if len(ii) >= min_size:
            v = np.zeros(len(sym2ix), dtype=np.float32)
            v[ii] = 1.0 / np.sqrt(len(ii))
            rows.append(v)
    return np.stack(rows)


def main():
    t0 = time.time()
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    z = np.load(D / "arrays.npz", allow_pickle=False)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    sig = build_signatures(sym)
    W8 = np.stack([sig[k] / max(np.linalg.norm(sig[k]), 1e-12) for k in AGE6 + ["Th2Th1_Ota", "Th2Th1_Hollbacker"]])
    W6 = W8[:6]
    rng = np.random.default_rng(7301)

    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    Bm, mod_names = make_basis(mod, sym, sym2ix)
    sizes = (Bm > 0).sum(1).tolist()
    Bm_r, mod_names_r = make_basis(mod, sym, sym2ix, tier="REPLICATED_DIR_P05")
    Bm_d, mod_names_d = make_basis(mod, sym, sym2ix, tier="DISCOVERY_PERM_Q05")
    Bh = load_gmt("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS/MSigDB_Hallmark_2020.gmt", sym2ix)
    Br = load_gmt("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS/Reactome_Pathways_2024.gmt", sym2ix)
    Bg = load_gmt("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS/GO_Biological_Process_2023.gmt", sym2ix)
    print("bases", Bm.shape, Bm_r.shape, Bm_d.shape, Bh.shape, Br.shape, Bg.shape, flush=True)

    kcoef = pd.read_csv(RAW / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    pcoef = pd.read_csv(RAW / "polarization_prediction_condition_comparison_regulator_coefficients.csv")

    res = {"module_names": [str(x) for x in mod_names], "module_sizes": sizes,
           "projection_operator": "P = B^T (B B^T)^+ B (orthogonal projection onto the row space of B; rows of B are "
                                  "1/sqrt(|m|) module indicators and overlap, so B^T B is a non-orthogonal frame operator)",
           "module_gram_eigenvalues": np.round(np.linalg.eigvalsh(Bm.astype(np.float64) @ Bm.astype(np.float64).T)[::-1], 4).tolist(),
           "module_tiers": {"replicated": len(mod_names_r), "discovery": len(mod_names_d)},
           "gene_set_library_sizes": {"hallmark": int(Bh.shape[0]), "reactome": int(Br.shape[0]), "gobp": int(Bg.shape[0])},
           "conditions": {}}
    extra = {}

    W6m = strict_proj_apply(Bm, W6)

    def proj(A, B, W):
        return A @ strict_proj_apply(B, W).T

    # ---- 22-target panel module projection ----
    Y2 = z["Y2"].astype(float)
    S22r = Y2 @ W6.T
    S22m = np.stack([Y2 @ W6m[i] for i in range(6)], 2)

    def panel_cross(S):
        vals = []
        for i in range(6):
            for j in range(6):
                if i == j:
                    continue
                for d1 in range(3):
                    for d2 in range(3):
                        if d1 == d2:
                            continue
                        vals.append(spearmanr(S[d1, :, i], S[d2, :, j]).statistic)
        return float(np.mean(vals))

    res["panel22"] = {"raw_cross_donor_cross_source": round(panel_cross(S22r), 4),
                      "module_proj_cross_donor_cross_source": round(panel_cross(S22m), 4),
                      "raw_mat": np.round(rho_mat(S22r.reshape(-1, 6))[:6, :6], 3).tolist(),
                      "module_proj_mat": np.round(rho_mat(S22m.reshape(-1, 6))[:6, :6], 3).tolist()}
    print("panel22", res["panel22"]["raw_cross_donor_cross_source"], res["panel22"]["module_proj_cross_donor_cross_source"], flush=True)

    S_raw_store = {}
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
        A = np.asarray(X[sel], dtype=np.float32).astype(np.float64)
        n = A.shape[0]
        r_ = {}
        S = A @ W8.T
        S_raw_store[cname] = S[:, :6].astype(np.float32)
        r_["raw"] = stat6(S[:, :6])

        # ---- A module projection ----
        Sm = proj(A, Bm, W6)
        r_["module_proj"] = stat6(Sm)
        Mw = Bm @ W6.T                                  # (10, 6)
        Mc = np.corrcoef(Mw.T)
        r_["module_weights"] = np.round(Mw, 4).tolist()
        r_["module_weight_pearson"] = dict(min=round(float(Mc[IU].min()), 3), max=round(float(Mc[IU].max()), 3),
                                            mean=round(float(Mc[IU].mean()), 3))
        # random matched-size basis null
        rn = []
        for it in range(200):
            Br_ = np.zeros_like(Bm)
            for mi, sz in enumerate(sizes):
                jj = rng.choice(len(sym), size=sz, replace=False)
                Br_[mi, jj] = 1.0 / np.sqrt(sz)
            Sr = proj(A, Br_, W6)
            rn.append(rho_mat(Sr)[IU].mean())
        rn = np.asarray(rn)
        r_["random_basis_null"] = dict(n=200, mean=round(float(rn.mean()), 4), q95=round(float(np.quantile(rn, 0.95)), 4),
                                       p=float((1 + (rn >= r_["module_proj"]["mean"]).sum()) / 201))
        # leave-one-module-out
        lomo = {}
        for mi in range(Bm.shape[0]):
            B_ = Bm.copy()
            B_[mi] = 0
            S_ = proj(A, B_, W6)
            lomo[str(mod_names[mi])] = round(float(rho_mat(S_)[IU].mean()), 4)
        r_["leave_one_module_out"] = lomo
        # shrinkage continuum
        r_["shrinkage"] = {}
        for al in [0.0, 0.25, 0.5, 0.75, 1.0]:
            Ss = []
            for i in range(6):
                v = (1 - al) * W6[i] + al * W6m[i]
                v = v / np.linalg.norm(v)
                Ss.append(A @ v)
            r_["shrinkage"][str(al)] = stat6(np.stack(Ss, 1))["mean"]
        # tier sensitivity
        r_["tier_sensitivity"] = dict(
            replicated=stat6(proj(A, Bm_r, W6))["mean"], discovery=stat6(proj(A, Bm_d, W6))["mean"])
        print(cname, "module_proj", r_["module_proj"]["mean"], "null", r_["random_basis_null"],
              "shrink", r_["shrinkage"], "tiers", r_["tier_sensitivity"], round(time.time() - tc, 1), flush=True)

        # ---- B gene-set library controls ----
        r_["library_proj"] = {}
        for lab, B in [("hallmark", Bh), ("reactome", Br), ("gobp", Bg)]:
            st = stat6(proj(A, B, W6))
            r_["library_proj"][lab] = {k: st[k] for k in ("mean", "min", "max")}
        print(cname, "libraries", {k: v["mean"] for k, v in r_["library_proj"].items()}, round(time.time() - tc, 1), flush=True)

        # ---- C whitening ----
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (n - 1)
        ev, V = np.linalg.eigh(C)
        ev = ev[::-1]
        V = V[:, ::-1]

        r_["whiten_insample"] = {}
        for tau in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
            lam = tau * float(np.mean(np.diag(C)))
            Vw = (W6 @ V) / (ev[None, :] + lam) @ V.T
            Vw = Vw / np.linalg.norm(Vw, axis=1, keepdims=True)
            r_["whiten_insample"][str(tau)] = stat6(A @ Vw.T)
            # unit whitened weight vectors for cross-condition transfer
            extra[f"{cname}_whiten_tau{tau}"] = Vw.astype(np.float32)
            if tau == 0.3:
                extra[f"{cname}_whiten_tau0.3"] = Vw.astype(np.float32)
        print(cname, "whiten insample", {k: v["mean"] for k, v in r_["whiten_insample"].items()}, round(time.time() - tc, 1), flush=True)

        # ---- D low-rank SVD ----
        U, Sv, Vt = randomized_svd(Ac, n_components=300, n_iter=4, random_state=0)
        r_["lowrank"] = {}
        for k in [5, 10, 20, 50, 100, 300]:
            Ss = np.stack([U[:, :k] @ (Sv[:k] * (Vt[:k] @ W6[i])) for i in range(6)], 1)
            r_["lowrank"][str(k)] = stat6(Ss)["mean"]
        r_["svd_energy_top10"] = [round(float(x), 4) for x in ((Sv ** 2) / np.sum(Sv ** 2))[:10]]
        print(cname, "lowrank", r_["lowrank"], round(time.time() - tc, 1), flush=True)

        # ---- E consensus ----
        S6 = S[:, :6]
        Z6 = (S6 - S6.mean(0)) / S6.std(0)
        loso = {}
        for i in range(6):
            others = [j for j in range(6) if j != i]
            cv = Z6[:, others].mean(1)
            loso[AGE6[i]] = dict(
                cons_vs_src=round(float(spearmanr(cv, S6[:, i]).statistic), 3),
                mean_single=round(float(np.mean([spearmanr(S6[:, j], S6[:, i]).statistic for j in others])), 3),
                max_single=round(float(np.max([spearmanr(S6[:, j], S6[:, i]).statistic for j in others])), 3))
        r_["loso_z"] = loso
        Rk = np.stack([rankdata(S6[:, i]) for i in range(6)], 1)
        rk_cons = Rk.mean(1)
        r_["rank_mean_consensus_vs_sources"] = [round(float(spearmanr(rk_cons, S6[:, i]).statistic), 3) for i in range(6)]
        z_cons = Z6.mean(1)
        r_["z_mean_consensus_vs_sources"] = [round(float(spearmanr(z_cons, S6[:, i]).statistic), 3) for i in range(6)]
        # sign agreement across sources (fraction targets where all 6 z-scores share sign)
        r_["sign_agreement_share"] = round(float(((Z6 > 0).all(1) | (Z6 < 0).all(1)).mean()), 4)
        extra[f"{cname}_zcons"] = z_cons.astype(np.float32)
        extra[f"{cname}_scores"] = S6.astype(np.float32)
        extra[f"{cname}_targets"] = tnames
        # module-projected consensus
        Zm = (Sm - Sm.mean(0)) / Sm.std(0)
        r_["module_proj_zcons_vs_sources"] = [round(float(spearmanr(Zm.mean(1), Sm[:, i]).statistic), 3) for i in range(6)]
        extra[f"{cname}_mod_zcons"] = Zm.mean(1).astype(np.float32)

        # ---- F external anchor: author aging-prediction regulator coefficients ----
        kk = kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
        tidx = {t: i for i, t in enumerate(tnames)}
        common = [x for x in kk.regulator if x in tidx]
        ii = np.array([tidx[x] for x in common])
        cv = kk.set_index("regulator").loc[common, "coef_mean"].to_numpy(float)
        croute = kk.set_index("regulator").loc[common, "coef_rank"].to_numpy(float)
        top50 = set(np.argsort(croute)[:50].tolist())
        anchor = {"n_common": int(len(common)), "single": {}, "module_proj_single": {}, "top50_overlap": {}}
        for j, nm in enumerate(AGE6):
            anchor["single"][nm] = round(float(spearmanr(S6[ii, j], cv).statistic), 3)
            anchor["top50_overlap"][nm] = int(len(set(np.argsort(-S6[ii, j])[:50].tolist()) & top50))
        anchor["cons_z"] = round(float(spearmanr(z_cons[ii], cv).statistic), 3)
        anchor["cons_rank"] = round(float(spearmanr(rk_cons[ii], cv).statistic), 3)
        anchor["module_proj_cons_z"] = round(float(spearmanr(Zm.mean(1)[ii], cv).statistic), 3)
        for j, nm in enumerate(AGE6):
            anchor["module_proj_single"][nm] = round(float(spearmanr(Sm[ii, j], cv).statistic), 3)
        anchor["top50_overlap"]["cons_z"] = int(len(set(np.argsort(-z_cons[ii])[:50].tolist()) & top50))
        anchor["top50_overlap"]["module_proj_cons_z"] = int(len(set(np.argsort(-Zm.mean(1)[ii])[:50].tolist()) & top50))
        # polarization anchor positive control
        pk = pcoef[pcoef.dataset_key == POL_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
        pcommon = [x for x in pk.regulator if x in tidx]
        pii = np.array([tidx[x] for x in pcommon])
        pcv = pk.set_index("regulator").loc[pcommon, "coef_mean"].to_numpy(float)
        anchor["polarization_anchor"] = {nm: round(float(spearmanr(S[pii, j], pcv).statistic), 3) for j, nm in enumerate(AGE6 + ["Th2Th1_Ota", "Th2Th1_Hollbacker"])}
        anchor["polarization_anchor"]["n_common"] = int(len(pcommon))
        r_["anchor"] = anchor
        print(cname, "anchor", {k: anchor[k] for k in ("single", "cons_z", "cons_rank", "module_proj_cons_z")},
              "pol", anchor["polarization_anchor"], round(time.time() - tc, 1), flush=True)

        # ---- reliability-weighted consensus (weights from the OTHER two conditions' cross-condition stability) ----
        rel = {}
        for j, nm in enumerate(AGE6):
            vals = []
            for cj, cother in enumerate(CONDS):
                if cj == ci:
                    continue
                to = S_raw_store.get(cother)
                if to is None:
                    continue
                tn_o = np.array([str(x) for x in M["target_cats"][M["target_codes"][np.flatnonzero(cc == cj)]]])
                ib = {x: k for k, x in enumerate(tn_o)}
                pr = [(k, ib[x]) for k, x in enumerate(tnames) if x in ib]
                ia_ = [x[0] for x in pr]
                ib_ = [x[1] for x in pr]
                vals.append(spearmanr(S6[ia_, j], to[ib_, j]).statistic)
            rel[nm] = round(float(np.mean(vals)), 3) if vals else None
        r_["reliability_cross_cond"] = rel

        res["conditions"][cname] = r_
        print(cname, "done", round(time.time() - tc, 1), flush=True)

    # ---- second pass: cross-condition whitening transfer + reliability-weighted consensus ----
    for ci, cname in enumerate(CONDS):
        r_ = res["conditions"][cname]
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float32).astype(np.float64)
        tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
        tr = {}
        for cf in CONDS:
            if cf == cname:
                continue
            for tau in [0.1, 0.3, 1.0]:
                Vw = extra[f"{cf}_whiten_tau{tau}"].astype(np.float64)
                tr[f"{cf}->{cname}|tau{tau}"] = stat6(A @ Vw.T)["mean"]
        r_["whiten_transfer"] = tr
        # reliability-weighted consensus
        rel = r_["reliability_cross_cond"]
        wv = np.array([rel[n] if rel[n] is not None else 1.0 for n in AGE6])
        wv = np.maximum(wv, 0.0)
        wv = wv / wv.sum()
        S6 = extra[f"{cname}_scores"].astype(np.float64)
        Z6 = (S6 - S6.mean(0)) / S6.std(0)
        rwc = Z6 @ wv
        # anchor alignment for the reliability-weighted consensus
        kk =kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
        tidx = {t: i for i, t in enumerate(tnames)}
        common = [x for x in kk.regulator if x in tidx]
        ii = np.array([tidx[x] for x in common])
        cv = kk.set_index("regulator").loc[common, "coef_mean"].to_numpy(float)
        r_["reliability_weights"] = np.round(wv, 3).tolist()
        r_["anchor"]["reliability_weighted_cons"] = round(float(spearmanr(rwc[ii], cv).statistic), 3)
        r_["reliability_weighted_cons_vs_sources"] = [round(float(spearmanr(rwc, S6[:, j]).statistic), 3) for j in range(6)]
        print(cname, "whiten transfer", {k: round(v, 3) for k, v in tr.items()}, "rwc", r_["anchor"]["reliability_weighted_cons"], flush=True)

    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_method.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(OUT / "screen_method_extra.npz", **extra)
    print("saved", res["runtime_s"])


if __name__ == "__main__":
    main()
