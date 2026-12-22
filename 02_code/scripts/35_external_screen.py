"""Step 35 (v2, corrected) — genome-scale external perturbation readout (Zhu 2026 DE_stats.h5ad, all targets).

v1 bug: weight vector W (ordered along the 5,116-gene axis `ens2` of arrays.npz) was scattered
into `w[axis_idx] = W[si]` where axis_idx maps h5ad column order to axis order; this permuted
the weights relative to the h5ad columns. Fixed here by re-ordering the h5ad columns to the
`ens2` order before scoring (`X[:, col_order] @ W.T`).

Reads the full author DE_stats.h5ad (11,287 / 11,415 / 11,281 targets across Rest / Stim8hr /
Stim48hr), restricts to the 5,116-gene axis, projects all 8 signatures (6 age + 2 non-age) onto
every perturbation.

Outputs: 04_results/tables/screen_scores.npz, screen_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

OUT = ROOT / "04_results" / "tables"
H5 = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/GWCD4i.DE_stats.h5ad")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
CACHE = ROOT / "01_data" / "derived" / "screen_logfc_5116.npy"


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def build_signatures(ens, sym):
    """Return dict name -> vector aligned to the 5,116 ens/sym axis (zeros where unobserved)."""
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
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
        v = sub.set_index("variable")["zscore"].reindex(sym).fillna(0).to_numpy(float)
        sig["Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")] = v
    return sig


def main():
    t0 = time.time()
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    ens2 = [str(x) for x in z["ens2"]]
    sig = build_signatures(ens2, [str(x) for x in z["sym2"]])
    W = np.stack([v / max(np.linalg.norm(v), 1e-12) for v in sig.values()])
    names = list(sig.keys())

    if CACHE.exists():
        X = np.load(CACHE, mmap_mode="r")          # (33983, 5116) in ens2 column order
        assert X.shape[1] == len(ens2)
    else:
        with h5py.File(H5, "r") as f:
            vi = [x.decode() for x in f["var"]["_index"][:]]
            keep_var = [i for i, g in enumerate(vi) if g in set(ens2)]
            ens_keep = [vi[i] for i in keep_var]
            col_order = [ens_keep.index(g) for g in ens2]   # ens2 order -> h5ad column position
            X = f["layers"]["log_fc"][:, keep_var][:, col_order].astype(np.float32)
        print("read log_fc", time.time() - t0, X.shape, flush=True)
        # analysis-ready cache: rows = h5ad rows, columns = ens2 order (read by 50/52)
        np.save(CACHE, X.astype(np.float32))
        META = ROOT / "01_data" / "derived" / "screen_logfc_5116_meta.npz"
        if not META.exists():
            with h5py.File(H5, "r") as f:
                cc_ = f["obs"]["culture_condition"]
                ccats_ = [x.decode() for x in cc_["categories"][:]]
                ccodes_ = cc_["codes"][:]
                tn_ = f["obs"]["target_contrast_gene_name"]
                tcats_ = [x.decode() for x in tn_["categories"][:]]
                tcodes_ = tn_["codes"][:]
            np.savez_compressed(META, col_ens=np.array(ens2), cond_codes=ccodes_, cond_cats=np.array(ccats_),
                                target_codes=tcodes_, target_cats=np.array(tcats_))

    with h5py.File(H5, "r") as f:
        cc = f["obs"]["culture_condition"]
        cats = [x.decode() for x in cc["categories"][:]]
        codes = cc["codes"][:]
        tn = f["obs"]["target_contrast_gene_name"]
        tcats = [x.decode() for x in tn["categories"][:]]
        tcodes = tn["codes"][:]
        vi = [x.decode() for x in f["var"]["_index"][:]]

    store = {}
    summary = {"n_var": len(vi), "n_axis_matched": len(ens2), "signature_names": names}
    for ci, cname in enumerate(cats):
        sel = np.flatnonzero(codes == ci)
        tname = np.array([tcats[j] for j in tcodes[sel]])
        Xc = np.asarray(X[sel], dtype=np.float32)
        S = (Xc @ W.T.astype(np.float32)).T.astype(np.float32)   # (S, n_targets)
        store[cname + "_target"] = tname
        store[cname + "_score"] = S
        R = np.stack([unit(rank_rows(S[i].astype(np.float64))) for i in range(len(names))])
        M = R @ R.T
        summary[cname] = {"n_targets": int(len(sel)), "corr": np.round(M, 4).tolist()}
        print(cname, "n_targets", len(sel), flush=True)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if names[i] == "Zhu_OneK1K":
                    print(f"  rho {names[i]:17s} vs {names[j]:17s} = {M[i, j]: .3f}")
        print("  age6 offdiag mean", round(float(M[:6, :6][~np.eye(6, dtype=bool)].mean()), 3))

    # cross-condition same-signature ranking
    cc_m = []
    for i in range(len(names)):
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            Ta, Sa = store[cats[a] + "_target"], store[cats[a] + "_score"][i]
            Tb, Sb = store[cats[b] + "_target"], store[cats[b] + "_score"][i]
            common = np.intersect1d(Ta, Tb)
            ia = pd.Index(Ta).get_indexer(common)
            ib = pd.Index(Tb).get_indexer(common)
            ra, rb = rank_rows(Sa[ia]), rank_rows(Sb[ib])
            rho = float(np.corrcoef(ra, rb)[0, 1])
            cc_m.append(dict(sig=names[i], a=cats[a], b=cats[b], n=len(common), rho=rho))
    summary["cross_condition"] = cc_m

    # cross-condition x cross-source: mean Spearman over the 3x3 condition pairs (i != j allowed)
    Mcc = np.zeros((len(names), len(names)))
    for i in range(len(names)):
        for j in range(len(names)):
            v = []
            for a in range(len(cats)):
                Ta = store[cats[a] + "_target"]
                Sa = store[cats[a] + "_score"][i]
                for b in range(len(cats)):
                    Tb = store[cats[b] + "_target"]
                    Sb = store[cats[b] + "_score"][j]
                    common = np.intersect1d(Ta, Tb)
                    ia = pd.Index(Ta).get_indexer(common)
                    ib = pd.Index(Tb).get_indexer(common)
                    v.append(np.corrcoef(rank_rows(Sa[ia]), rank_rows(Sb[ib]))[0, 1])
            Mcc[i, j] = np.mean(v)
    summary["cross_condition_cross_source"] = {"names": names, "matrix": np.round(Mcc, 4).tolist()}

    # top-k overlap between Zhu and GSE78840 per condition (and full ranking spearman)
    tops = {}
    for cname in cats:
        S = store[cname + "_score"]
        i1, i2 = names.index("Zhu_OneK1K"), names.index("GSE78840")
        for k in (50, 100, 500, 1000):
            a = set(np.argsort(-S[i1])[:k])
            b = set(np.argsort(-S[i2])[:k])
            tops.setdefault(cname, {})[f"top{k}"] = dict(overlap=len(a & b), expected=k * k / S.shape[1])
        tops[cname]["spearman"] = float(np.corrcoef(rank_rows(S[i1]), rank_rows(S[i2]))[0, 1])
    summary["top_overlap"] = tops

    # analysis-ready cache in axis column order + metadata
    meta = np.load(ROOT / "01_data/derived/screen_logfc_5116_meta.npz", allow_pickle=True)
    if CACHE.exists() and "col_ens" in meta.files and [str(x) for x in meta["col_ens"]] == ens2:
        pass
    np.savez_compressed(OUT / "screen_scores.npz", names=np.array(names), **store)
    (OUT / "screen_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["n_var", "n_axis_matched", "top_overlap"]}, indent=2))


if __name__ == "__main__":
    main()
