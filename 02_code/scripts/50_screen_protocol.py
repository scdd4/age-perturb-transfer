"""Step 50 — genome-scale evaluation protocol for age-program perturbation scoring (v2, corrected alignment).

For each of the three Zhu 2026 culture conditions (Rest / Stim8hr / Stim48hr; ~11.3k targets each;
5,116-gene shared axis) and the six age signatures (+ two non-age Th2/Th1 reference programs):

  A  baseline source-pair Spearman matrix + summary (mean / min / max / key pairs)
  B  null controls
       - gene-strata permutation (600 draws): permute all signature weights jointly within
         6x6 expression mean x SD strata of the control profile
       - target-label permutation (200 draws per pair-set): permute the target order of the
         scores of one signature relative to the others (pairwise, averaged over pairs)
       - bootstrap CI over targets (1000 draws)
  C  weight-scheme benchmark (raw / clip 5,3,2,1 / quantile rank / sign only / top 10% |w| /
     top 1%, 5%, 20% genes by |w|)
  D  QC strata (ontarget_significant, n_total_de_genes >= 10/25/50/100, donor_correlation_all_mean
     > 0.05/0.10, ~low_target_gex, combo)
  E  metric-alignment diagnostic: observed source-pair Spearman vs correlation predicted by the
     response covariance metric C = cov(A), vs plain weight Pearson.  Shows ranking agreement is
     governed by covariance-aligned weights.

Reads  01_data/derived/screen_logfc_5116.npy (ens2 column order), screen_logfc_5116_meta.npz,
       arrays.npz, GWCD4i.DE_stats.h5ad (obs only), signature sources.
Writes 04_results/tables/screen_protocol.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")
H5 = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/GWCD4i.DE_stats.h5ad")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
REF2 = ["Th2Th1_Ota", "Th2Th1_Hollbacker"]
SCHEMES = ["raw", "clip5", "clip3", "clip2", "clip1", "quantile_rank", "sign_only",
           "top10pct", "top1", "top5", "top20"]
IU = np.triu_indices(6, 1)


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
    f = pd.read_csv(FROZEN, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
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


def scheme(w, sn):
    if sn == "raw":
        return w
    if sn.startswith("clip"):
        k = float(sn[4:])
        return np.clip(w, -k, k)
    if sn == "quantile_rank":
        rk = pd.Series(np.abs(w)).rank(method="average").to_numpy()
        return np.sign(w) * rk / len(w)
    if sn == "sign_only":
        return np.sign(w)
    if sn == "top10pct":
        kk = int(np.floor((np.abs(w) > 0).sum() * 0.10))
        thr = np.sort(np.abs(w))[::-1][kk - 1]
        return np.where(np.abs(w) >= thr, w, 0.0)
    if sn.startswith("top"):
        pct = float(sn[3:]) / 100.0
        kk = max(1, int(np.floor(len(w) * pct)))
        thr = np.sort(np.abs(w))[::-1][kk - 1]
        return np.where(np.abs(w) >= thr, w, 0.0)
    raise ValueError(sn)


def main():
    t0 = time.time()
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    z = np.load(D / "arrays.npz", allow_pickle=False)
    sym = [str(x) for x in z["sym2"]]
    assert [str(x) for x in M["col_ens"]][:3] == [str(x) for x in z["ens2"]][:3]
    ctrl = z["ctrl"]
    sig = build_signatures(sym)
    names = AGE6 + REF2
    W = np.stack([sig[k] / max(np.linalg.norm(sig[k]), 1e-12) for k in names])
    W6 = W[:6]

    rng = np.random.default_rng(7301)
    # gene strata from control expression mean x SD (6x6)
    Gmean = ctrl.mean(1)
    Gsd = ctrl.std(1)

    def dec(v):
        return np.argsort(np.argsort(v)) * 6 // len(v)

    ids = dec(Gmean) * 6 + dec(Gsd)
    groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]

    with h5py.File(H5, "r") as h:
        onsign = h["obs"]["ontarget_significant"][:]
        ndegen = h["obs"]["n_total_de_genes"][:]
        dcorr = h["obs"]["donor_correlation_all_mean"][:]
        lowgex = h["obs"]["low_target_gex"][:]

    res = {"conditions": {}, "schemes": SCHEMES,
           "signature_names": names, "n_genes": int(len(sym))}
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float32).astype(np.float64)
        n = A.shape[0]
        r_ = {}
        S = A @ W.T
        r_["n_targets"] = int(n)
        r_["baseline6"] = stat6(S[:, :6])
        r_["baseline8_mat"] = np.round(rho_mat(S), 3).tolist()
        r_["baseline8_mean_offdiag"] = round(float(rho_mat(S)[np.triu_indices(8, 1)].mean()), 4)
        print(cname, "raw mean", r_["baseline6"]["mean"], round(time.time() - tc, 1), flush=True)

        # ---- B1: gene-strata permutation (joint permutation of all weights within strata) ----
        null = []
        for it in range(600):
            p = np.arange(len(sym))
            for g in groups:
                p[g] = rng.permutation(g)
            Sp = A @ W6[:, p].T
            null.append(rho_mat(Sp)[IU].mean())
        null = np.asarray(null)
        r_["null_genestrata"] = dict(n=600, mean=round(float(null.mean()), 4), q95=round(float(np.quantile(null, 0.95)), 4),
                                     p=float((1 + (null >= r_["baseline6"]["mean"]).sum()) / 601))
        print(cname, "null genestrata", r_["null_genestrata"], round(time.time() - tc, 1), flush=True)

        # ---- B2: target-label permutation, correctly implemented ----
        # For each source pair (i,j): correlate S[:,i] with S[perm,j] (permuted target order).
        # Average the 15 pair values per draw.
        R6 = np.stack([rankdata(S[:, i]) for i in range(6)], 1)
        R6 = (R6 - R6.mean(0)) / R6.std(0)
        tl = []
        for _ in range(200):
            perm = rng.permutation(n)
            vals = []
            for i in range(6):
                for j in range(i + 1, 6):
                    vals.append(np.corrcoef(R6[:, i], R6[perm, j])[0, 1])
            tl.append(np.mean(vals))
        tl = np.asarray(tl)
        r_["null_targetlabel"] = dict(n=200, mean=round(float(tl.mean()), 4), q95=round(float(np.quantile(tl, 0.95)), 4),
                                      p=float((1 + (tl >= r_["baseline6"]["mean"]).sum()) / 201))
        print(cname, "null targetlabel", r_["null_targetlabel"], flush=True)

        # ---- B3: bootstrap CI over targets ----
        bs = []
        for _ in range(1000):
            ii = rng.integers(0, n, n)
            bs.append(rho_mat(S[ii, :6])[IU].mean())
        bs = np.asarray(bs)
        r_["boot_ci95"] = [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)]
        print(cname, "boot CI", r_["boot_ci95"], round(time.time() - tc, 1), flush=True)

        # ---- C: weight-scheme benchmark ----
        sch = {}
        for sn in SCHEMES:
            Ss = []
            for kname in AGE6:
                v = scheme(sig[kname], sn)
                v = v / max(np.linalg.norm(v), 1e-12)
                Ss.append(A @ v)
            st = stat6(np.stack(Ss, 1))
            sch[sn] = {kk: st[kk] for kk in ("mean", "min", "max", "z78", "zcima", "z275", "z271", "zSL")}
        r_["schemes"] = sch
        print(cname, "schemes", {k: v["mean"] for k, v in sch.items()}, round(time.time() - tc, 1), flush=True)

        # ---- D: QC strata ----
        on_s = onsign[sel].astype(bool)
        nde = ndegen[sel]
        dd = np.nan_to_num(dcorr[sel], nan=-9.0)
        lgx = lowgex[sel].astype(bool)
        strata = {"all": np.ones(n, bool), "onsign": on_s, "de>=10": nde >= 10, "de>=25": nde >= 25,
                  "de>=50": nde >= 50, "de>=100": nde >= 100, "dcorr>0.05": dd > 0.05, "dcorr>0.10": dd > 0.10,
                  "~lowgex": ~lgx, "combo": on_s & (nde >= 25) & (dd > 0.05)}
        qc = {}
        for lab, mask in strata.items():
            st = stat6(S[mask, :6])
            qc[lab] = dict(n=int(mask.sum()), mean=st["mean"], min=st["min"], max=st["max"],
                           z78=st["z78"], zcima=st["zcima"], z275=st["z275"], z271=st["z271"], zSL=st["zSL"])
        r_["qc"] = qc
        print(cname, "qc", {k: (v["n"], v["mean"]) for k, v in qc.items()}, round(time.time() - tc, 1), flush=True)

        # ---- E: metric alignment ----
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (n - 1)
        Gm = W6 @ C @ W6.T
        dn_ = np.sqrt(np.diag(Gm))
        Ml = Gm / np.outer(dn_, dn_)
        Wc = W6 - W6.mean(1, keepdims=True)
        Mp = np.corrcoef(Wc)
        obs = rho_mat(S[:, :6])
        r_["metric_alignment"] = dict(
            corr_metric_vs_obs=round(float(np.corrcoef(Ml[IU], obs[IU])[0, 1]), 4),
            corr_weightpearson_vs_obs=round(float(np.corrcoef(Mp[IU], obs[IU])[0, 1]), 4),
            mat_metric=np.round(Ml, 3).tolist(), mat_weight_pearson=np.round(Mp, 3).tolist())
        # C eigenspectrum (top-10 share)
        ev_ = np.linalg.eigvalsh(C)[::-1]
        r_["C_eigen_top10_share"] = [round(float(x), 4) for x in (ev_[:10] / ev_.sum())]
        print(cname, "metric align", r_["metric_alignment"]["corr_metric_vs_obs"], "pearson", r_["metric_alignment"]["corr_weightpearson_vs_obs"],
              "C top", r_["C_eigen_top10_share"][:4], round(time.time() - tc, 1), flush=True)
        res["conditions"][cname] = r_

    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_protocol.json").write_text(json.dumps(res, indent=2))
    print("saved", OUT / "screen_protocol.json", res["runtime_s"])


if __name__ == "__main__":
    main()
