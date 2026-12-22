"""Step 75 - v10 agreement gain versus information loss of the module projection.

The orthogonal module projection P = B^T (B B^T)^+ B raises cross-signature agreement
from ~0.15 to ~0.60 on the Zhu screen.  This script quantifies what is lost on the
way, per culture condition (Rest / Stim8hr / Stim48hr):

  weights    effective rank (participation ratio and entropy of singular values) of
             the row-normalized 6 x 5116 weight matrix, before and after projection;
             mean pairwise angle between the six weight directions; per-source angle
             between w_i and P w_i; share of weight energy retained in the module
             subspace ||P w_i||^2 / ||w_i||^2
  scores     effective number of sources (inverse Herfindahl and entropy of the
             eigenvalues of the 6 x 6 score correlation matrix, Spearman and Pearson),
             effective rank of the standardized score matrix, mean pairwise Spearman
  anchors    external anchor correlations of the consensus score: Zhu aging-prediction
             regulator coefficients (primary) and GSE179609 age coefficients (three
             CD4 subsets); top-50 overlap with the regulator anchor
  continuum  shrinkage w(alpha) = (1-alpha) w + alpha P w for alpha = 0, 0.1, ..., 1:
             mean Spearman, effective sources, weight effective rank, mean weight
             angle, anchor correlations, and the closed-form predicted mean

Reads  screen_logfc_5116.npy (+ meta), arrays.npz, oa35 modules, Zhu regulator
       coefficients, GSE179609 external cohort (if present under 01_data/raw_ext)
Writes 04_results/tables/screen_v10_infoloss.json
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
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_paths import AGE, FROZEN_CSV, ZHU_SUPPL  # noqa: E402

OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
EXT = ROOT / "01_data" / "raw_ext" / "gse179609"
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
IU = np.triu_indices(6, 1)
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
COEF_KEY = {"Rest": "CD4T_Rest", "Stim8hr": "CD4T_Stim8hr", "Stim48hr": "CD4T_Stim48hr"}
ALPHAS = [round(0.1 * k, 1) for k in range(11)]
ARCS = 6.0 / np.pi


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def zscore(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


def unit_rows(W):
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def strict_proj_apply(B, W):
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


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
    f = pd.read_csv(FROZEN_CSV, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    return sig


def anchor_coef(cname):
    kcoef = pd.read_csv(ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    kk = kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
    return kk.set_index("regulator")["coef_mean"], kk.set_index("regulator")["coef_rank"]


def erank(sv):
    """Participation ratio and entropy effective rank of a singular-value spectrum."""
    s2 = np.asarray(sv, dtype=float) ** 2
    if s2.sum() <= 0:
        return 0.0, 0.0
    p = s2 / s2.sum()
    pr = float(1.0 / np.sum(p ** 2))
    ent = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    return pr, ent


def neff_from_corr(R):
    ev = np.linalg.eigvalsh(R)[::-1]
    ev = np.maximum(ev, 0)
    p = ev / ev.sum()
    pr = float(1.0 / np.sum(p ** 2))
    ent = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    return pr, ent


def weight_geom(W):
    Wu = unit_rows(W)
    sv = np.linalg.svd(Wu, compute_uv=False)
    pr, ent = erank(sv)
    Cw = Wu @ Wu.T
    cos = np.clip(Cw[IU], -1, 1)
    return dict(w_erank_pr=round(pr, 3), w_erank_ent=round(ent, 3),
                w_cos_mean=round(float(cos.mean()), 4),
                w_angle_deg=round(float(np.degrees(np.arccos(cos)).mean()), 2),
                w_sv=[round(float(x), 3) for x in sv])


def score_geom(S):
    Rs = rho_mat(S)
    Rp = np.corrcoef(S.T)
    pr_s, ent_s = neff_from_corr(Rs)
    pr_p, ent_p = neff_from_corr(Rp)
    Z = zscore(S)
    sv = np.linalg.svd(Z, compute_uv=False)
    er, ee = erank(sv)
    return dict(mean_spearman=round(float(Rs[IU].mean()), 4),
                neff_spearman_pr=round(pr_s, 3), neff_spearman_ent=round(ent_s, 3),
                neff_pearson_pr=round(pr_p, 3), neff_pearson_ent=round(ent_p, 3),
                score_erank_pr=round(er, 3), score_erank_ent=round(ee, 3),
                spearman_mat=np.round(Rs, 3).tolist(), pearson_mat=np.round(Rp, 3).tolist())


def main():
    t0 = time.time()
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    n = len(sym)
    sym2ix = {s: i for i, s in enumerate(sym)}
    sig = build_sig(sym)
    W6 = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in AGE6])

    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    B = np.zeros((len(mods), n))
    for i, mn in enumerate(mods):
        ii = sorted({sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix})
        B[i, ii] = 1.0 / np.sqrt(len(ii))
    Wm = strict_proj_apply(B, W6)
    ret_energy = (np.linalg.norm(Wm, axis=1) ** 2) / (np.linalg.norm(W6, axis=1) ** 2)
    cos_rot = np.sum(W6 * Wm, axis=1) / (np.linalg.norm(W6, axis=1) * np.linalg.norm(Wm, axis=1))
    ang_rot = np.degrees(np.arccos(np.clip(cos_rot, -1, 1)))

    # GSE179609 anchor coefficients (subset "all": age + sex + batch + location), if data present
    a609 = None
    if (EXT / "GSE179609_CD4bulk_log2bc.csv.gz").exists() and (EXT / "cd4_meta_clean.tsv").exists():
        meta = pd.read_csv(EXT / "cd4_meta_clean.tsv", sep="\t")
        d609 = pd.read_csv(EXT / "GSE179609_CD4bulk_log2bc.csv.gz").dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
        Dm = d609.reindex(sym)
        a609 = {}
        for sub in ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]:
            mm = meta[meta["cell subset"] == sub].set_index("title")
            Y = Dm[mm.index].fillna(0).to_numpy(float).T
            age = mm["age"].to_numpy() / 10.0
            sex = (mm["Sex"].to_numpy() == "Male").astype(float)
            batch = pd.get_dummies(mm["library preparation group"].astype(str), drop_first=True).to_numpy(float)
            loc = (mm["sample acquisition location"].to_numpy() == "NIA").astype(float)[:, None]
            Xd = np.column_stack([np.ones(len(age)), age, sex, batch, loc])
            bv = np.linalg.lstsq(Xd, Y, rcond=None)[0][1]
            a609[sub] = bv
    if a609 is None:
        print("GSE179609 files not found; anchor609 skipped", flush=True)

    res = {"meta": dict(age6=AGE6, alphas=ALPHAS,
                        note="v10 information-loss analysis of the orthogonal module projection P = B^T (BB^T)^+ B",
                        n_modules=len(mods), retained_energy=[round(float(x), 4) for x in ret_energy],
                        rotation_angle_deg=[round(float(x), 2) for x in ang_rot]),
           "weights": dict(raw=weight_geom(W6), module=weight_geom(Wm)),
           "conditions": {}}
    print("weights raw:", res["weights"]["raw"], flush=True)
    print("weights module:", res["weights"]["module"], flush=True)
    print("retained energy:", np.round(ret_energy, 3), "rotation deg:", np.round(ang_rot, 1), flush=True)

    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float64)
        tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
        tidx = {t: i for i, t in enumerate(tnames)}
        a_reg, a_rank = anchor_coef(cname)
        common = [x for x in a_reg.index if x in tidx]
        ii = np.array([tidx[x] for x in common])
        cv = a_reg.loc[common].to_numpy(float)
        top50 = set(np.argsort(a_rank.loc[common].to_numpy(float))[:50].tolist())
        # GSE179609 anchors on the targets present in this condition
        ok609 = None
        if a609 is not None:
            ok609 = {}
            for sub, bv in a609.items():
                ok = np.array([t in sym2ix for t in tnames])
                gi = np.array([sym2ix[t] for t in tnames[ok]])
                ok609[sub] = (ok, bv[gi])

        def anchor_block(S):
            cons = zscore(S).mean(1)
            r_reg = float(spearmanr(cons[ii], cv).statistic)
            ov = len(set(np.argsort(-cons[ii])[:50].tolist()) & top50)
            out = dict(anchor_reg=r_reg, anchor_reg_top50_overlap=ov)
            if ok609 is not None:
                vals = {}
                for sub, (ok, bv) in ok609.items():
                    vals[sub] = float(spearmanr(cons[ok], bv).statistic)
                out["anchor_gse179609"] = round(float(np.mean(list(vals.values()))), 4)
                out["anchor_gse179609_subsets"] = {k: round(v, 4) for k, v in vals.items()}
            return out

        d = {"n_targets": int(len(sel))}
        for lab, Wk in [("raw", W6), ("module", Wm)]:
            S = A @ Wk.T
            b = score_geom(S)
            b.update(anchor_block(S))
            d[lab] = b
            print(cname, lab, "mean", b["mean_spearman"], "neff_sp", b["neff_spearman_pr"],
                  "neff_pear", b["neff_pearson_pr"], "score_erank", b["score_erank_pr"],
                  "anchor", round(b["anchor_reg"], 3), b.get("anchor_gse179609"), flush=True)

        # continuum alpha
        C = np.cov(A, rowvar=False)
        cont = []
        for al in ALPHAS:
            Wa = (1 - al) * W6 + al * Wm
            S = A @ Wa.T
            b = score_geom(S)
            g = weight_geom(Wa)
            an = anchor_block(S)
            num = Wa @ C @ Wa.T
            den = np.sqrt(np.outer(np.diag(num), np.diag(num)))
            r = np.clip(num / np.maximum(den, 1e-30), -1, 1)
            pred = ARCS * np.arcsin(r / 2)
            cont.append(dict(alpha=al, mean_spearman=b["mean_spearman"], pred_mean=round(float(pred[IU].mean()), 4),
                             neff_spearman_pr=b["neff_spearman_pr"], neff_spearman_ent=b["neff_spearman_ent"],
                             neff_pearson_pr=b["neff_pearson_pr"], score_erank_pr=b["score_erank_pr"],
                             w_erank_pr=g["w_erank_pr"], w_erank_ent=g["w_erank_ent"],
                             w_angle_deg=g["w_angle_deg"], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in an.items() if k != "anchor_gse179609_subsets"}))
        d["continuum"] = cont
        res["conditions"][cname] = d
        print(cname, "continuum", [(c["alpha"], c["mean_spearman"], c["neff_spearman_pr"], c["w_erank_pr"],
                                     round(c["anchor_reg"], 3)) for c in cont], round(time.time() - tc, 1), flush=True)
        del A, C

    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v10_infoloss.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "screen_v10_infoloss.json", res["runtime_s"])


if __name__ == "__main__":
    main()
