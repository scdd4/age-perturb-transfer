"""Step 73 — v9 closed-form prediction diagnostics.

The closed form predicts the cross-source Spearman correlation as
    rho_ij = (6/pi) arcsin(r_ij / 2),  r_ij = w_i^T C w_j / sqrt((w_i^T C w_i)(w_j^T C w_j)),
with C = cov(A) the response covariance across targets.  r_ij is exactly the Pearson
correlation of the two scores, so the approximation is the bivariate-normal copula
mapping Pearson -> Spearman.  This script provides the diagnostics requested in review:

  (a) distribution / tail diagnostics of the score joint distribution (skewness, excess
      kurtosis, tail share), and the direct copula check: observed Spearman vs
      (6/pi) arcsin(observed Pearson / 2) — separates the copula approximation from
      the estimation of C.
  (b) held-out target prediction: K-fold CV (5 folds x 5 repeats).  C estimated on
      training targets predicts held-out Spearman; compared with
        - in-sample closed form (C from all targets)
        - direct Pearson on held-out scores (copula-mapped)
        - direct Pearson without copula mapping
        - empirical linear calibration fitted on the training targets
        - empirical linear calibration of the copula prediction fitted on training targets
  (c) cross-condition transfer: C estimated on one culture condition predicts the
      observed Spearman matrix of another condition (same weights).
  (d) identity check: r_ij from C equals the Pearson correlation of the scores exactly.

Reads  screen_logfc_5116.npy, arrays.npz, oa35 modules
Writes 04_results/tables/screen_v9_closedform.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, rankdata, skew

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402
OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = pb_paths.AGE
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
IU = np.triu_indices(6, 1)
ARCS = 6.0 / np.pi
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
RNG = np.random.default_rng(7301)


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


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
    f = pd.read_csv(pb_paths.FROZEN_CSV, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    return sig


def strict_proj_apply(B, W):
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def g_arcsin(r):
    return ARCS * np.arcsin(np.clip(r / 2, -1, 1))


def r_from_C(C, W):
    WC = W @ C
    v = np.einsum("ij,ij->i", W, WC)
    return (WC @ W.T) / np.sqrt(np.outer(v, v))


def fit_stats(pred, obs):
    d = pred - obs
    return dict(pair_r=round(float(np.corrcoef(pred, obs)[0, 1]), 4),
                rmse=round(float(np.sqrt(np.mean(d ** 2))), 4),
                mae=round(float(np.mean(np.abs(d))), 4),
                bias=round(float(np.mean(d)), 4))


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
    Wm = strict_proj_apply(B, W6)
    Wsets = {"raw": W6, "module": Wm}

    res = {"meta": dict(age6=AGE6, n_folds=5, n_repeats=5, seed=7301,
                        note="v9 closed-form diagnostics: copula check, held-out target prediction, cross-condition transfer"),
           "conditions": {}}
    C_store = {}
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float64)
        n = A.shape[0]
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (n - 1)
        C_store[cname] = C
        r_ = {"n_targets": int(n)}
        for kind, W in Wsets.items():
            S = A @ W.T
            R = rho_mat(S)
            Rp = np.corrcoef(S.T)
            rC = r_from_C(C, W)
            d = {}
            # (d) identity: r_C equals Pearson of scores
            d["identity_max_abs_diff_rC_vs_pearson_scores"] = float(np.abs(rC[IU] - Rp[IU]).max())
            # (a) score distribution diagnostics
            Z = (S - S.mean(0)) / S.std(0)
            d["score_distribution"] = {
                "skew": [round(float(skew(S[:, j])), 4) for j in range(6)],
                "excess_kurtosis": [round(float(kurtosis(S[:, j])), 4) for j in range(6)],
                "frac_abs_z_gt3": [round(float((np.abs(Z[:, j]) > 3).mean()), 4) for j in range(6)],
                "max_abs_z": [round(float(np.abs(Z[:, j]).max()), 2) for j in range(6)],
                "frac_abs_z_gt5": [round(float((np.abs(Z[:, j]) > 5).mean()), 5) for j in range(6)]}
            # direct copula check: observed Spearman vs g(observed Pearson)
            cop_pred = g_arcsin(Rp)
            d["copula_check_observed_pearson"] = dict(
                **fit_stats(cop_pred[IU], R[IU]),
                max_abs_diff=round(float(np.abs(cop_pred[IU] - R[IU]).max()), 4),
                pearson_minus_spearman_mean=round(float((Rp[IU] - R[IU]).mean()), 4),
                spearman_pearson_mat_pearson=round(float(np.corrcoef(Rp[IU], R[IU])[0, 1]), 4))
            # in-sample closed form
            pred_in = g_arcsin(rC)
            d["in_sample_closed_form"] = fit_stats(pred_in[IU], R[IU])
            # linear calibration in-sample (empirical fit, optimistic)
            b1, b0 = np.polyfit(rC[IU], R[IU], 1)
            d["in_sample_linear_fit_rC"] = dict(**fit_stats(b0 + b1 * rC[IU], R[IU]), slope=round(float(b1), 4), intercept=round(float(b0), 4))
            # (b) held-out target prediction
            folds = np.array_split(RNG.permutation(n), 5)
            rows = []
            for rep in range(5):
                folds = np.array_split(RNG.permutation(n), 5)
                for k in range(5):
                    te = folds[k]
                    tr = np.concatenate([folds[j] for j in range(5) if j != k])
                    At = A[tr]
                    Atc = At - At.mean(0)
                    Ct = (Atc.T @ Atc) / (len(tr) - 1)
                    Ste = A[te] @ W.T
                    Rte = rho_mat(Ste)
                    rp_te = np.corrcoef(Ste.T)
                    rCt = r_from_C(Ct, W)
                    pred_cv = g_arcsin(rCt)
                    # empirical linear calibration fitted on the training targets
                    Str = At @ W.T
                    Rtr = rho_mat(Str)
                    rCtr = r_from_C(Ct, W)
                    b1, b0 = np.polyfit(rCtr[IU], Rtr[IU], 1)
                    c1, c0 = np.polyfit(g_arcsin(rCtr)[IU], Rtr[IU], 1)
                    rows.append(dict(
                        closed_form=fit_stats(pred_cv[IU], Rte[IU]),
                        direct_pearson_copula=fit_stats(g_arcsin(rp_te)[IU], Rte[IU]),
                        direct_pearson=fit_stats(rp_te[IU], Rte[IU]),
                        empirical_linear_rC=fit_stats(b0 + b1 * rCt[IU], Rte[IU]),
                        empirical_linear_copula=fit_stats(c0 + c1 * pred_cv[IU], Rte[IU]),
                        obs_mean=float(Rte[IU].mean()), pred_mean=float(pred_cv[IU].mean())))
            agg = {}
            for key in ["closed_form", "direct_pearson_copula", "direct_pearson", "empirical_linear_rC", "empirical_linear_copula"]:
                agg[key] = {m: round(float(np.mean([row[key][m] for row in rows])), 4) for m in ("pair_r", "rmse", "mae", "bias")}
                agg[key]["rmse_sd"] = round(float(np.std([row[key]["rmse"] for row in rows])), 4)
            agg["n_splits"] = len(rows)
            agg["obs_mean_mean"] = round(float(np.mean([row["obs_mean"] for row in rows])), 4)
            agg["pred_mean_mean"] = round(float(np.mean([row["pred_mean"] for row in rows])), 4)
            d["heldout_targets"] = agg
            r_[kind] = d
            print(cname, kind, "insample", d["in_sample_closed_form"], "heldout", agg["closed_form"], "pearson", agg["direct_pearson_copula"],
                  "lin", agg["empirical_linear_rC"], round(time.time() - tc, 1), flush=True)
        # observed matrices for cross-condition transfer
        S_r = A @ W6.T
        S_m = A @ Wm.T
        r_["obs_mats"] = {"raw": np.round(rho_mat(S_r), 4).tolist(), "module": np.round(rho_mat(S_m), 4).tolist()}
        res["conditions"][cname] = r_
        del A, Ac, C
        print(cname, "done", round(time.time() - tc, 1), flush=True)

    # (c) cross-condition transfer of C
    xc = {}
    for kind, W in Wsets.items():
        for c1 in CONDS:
            for c2 in CONDS:
                if c1 == c2:
                    continue
                pred = g_arcsin(r_from_C(C_store[c1], W))
                obs = np.array(res["conditions"][c2]["obs_mats"][kind])
                xc[f"{kind}|{c1}->{c2}"] = fit_stats(pred[IU], obs[IU])
                xc[f"{kind}|{c1}->{c2}"]["pred_mean"] = round(float(pred[IU].mean()), 4)
                xc[f"{kind}|{c1}->{c2}"]["obs_mean"] = round(float(obs[IU].mean()), 4)
    res["cross_condition_transfer"] = xc
    print("cross-cond", {k: (v["pair_r"], v["rmse"]) for k, v in xc.items()}, flush=True)
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v9_closedform.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "screen_v9_closedform.json", res["runtime_s"])


if __name__ == "__main__":
    main()
