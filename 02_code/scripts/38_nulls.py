"""Step 38 — save permutation null distributions for Figure 2 (fast, reuses 30/37 logic).

  null_targetperm_2src : 1999 target-label permutations shared across donors (2-source primary)
  null_strata_2src     : 999 expression-mean x SD (6x6) stratified gene-label permutations (2-source)
  null_strata_6src     : 999 same permutations (6-source age mean over 15 pairs)
  obs_2src, obs_6src, six_source_pair_values (90 values)
Writes 04_results/tables/nulls.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
OUT = ROOT / "04_results" / "tables"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def unit(a):
    b = a - a.mean(axis=-1, keepdims=True)
    return b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-14)


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Y2 = z["Y2"].astype(np.float64)
    Z1, Z2 = z["Z1"].astype(float), z["Z2"].astype(float)
    sym = [str(x) for x in z["sym2"]]
    ctrl = z["ctrl"]
    D, T = 3, 22
    sig = {"Zhu_OneK1K": Z1, "GSE78840": Z2}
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
    names = list(sig.keys())
    off = ~np.eye(D, dtype=bool)

    def mean_off(w1, w2, y=Y2):
        s1 = y @ (w1 / np.linalg.norm(w1))
        s2 = y @ (w2 / np.linalg.norm(w2))
        M = unit(rank_rows(s1)) @ unit(rank_rows(s2)).T
        return float(M[off].mean())

    # pair values 6-source
    pair_vals = []
    for i in range(6):
        for j in range(i + 1, 6):
            pair_vals.append(mean_off(sig[names[i]], sig[names[j]]))
    pair_vals = np.array(pair_vals)
    obs6 = float(pair_vals.mean())

    # target-label permutation (2-source)
    rng = np.random.default_rng(7301)
    a_obs = Y2 @ (Z1 / np.linalg.norm(Z1))
    b_obs = Y2 @ (Z2 / np.linalg.norm(Z2))
    ra = unit(rank_rows(a_obs))
    tp = []
    for _ in range(1999):
        p_ = rng.permutation(T)
        Mx = ra @ unit(rank_rows(b_obs[:, p_])).T
        tp.append(float(Mx[off].mean()))
    tp = np.array(tp)

    # stratified gene permutations
    A = ctrl.mean(axis=1)
    B = ctrl.std(axis=1)

    def dec(x):
        return np.argsort(np.argsort(x)) * 6 // len(x)

    ids = dec(A) * 6 + dec(B)
    groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]
    W = np.stack([sig[n] for n in names])
    rng = np.random.default_rng(7301)
    n2, n6 = [], []
    for _ in range(999):
        p_ = np.arange(len(A))
        for g in groups:
            p_[g] = rng.permutation(g)
        Wp = W[:, p_]
        n2.append(mean_off(Wp[0], Wp[1]))
        v = [mean_off(Wp[i], Wp[j]) for i in range(6) for j in range(i + 1, 6)]
        n6.append(np.mean(v))
    n2, n6 = np.array(n2), np.array(n6)
    out = dict(obs_2src=mean_off(Z1, Z2), obs_6src=obs6, pair_vals=pair_vals,
               null_targetperm=tp, null_strata_2src=n2, null_strata_6src=n6)
    np.savez_compressed(OUT / "nulls.npz", **out)
    print({k: (round(float(v), 3) if not hasattr(v, "ndim") or v.ndim == 0 else (v.shape, round(float(v.mean()), 3))) for k, v in out.items()})
    print("p tp", (1 + (tp >= out["obs_2src"]).sum()) / 2000,
          "p s2", (1 + (n2 >= out["obs_2src"]).sum()) / 1000,
          "p s6", (1 + (n6 >= obs6).sum()) / 1000)


if __name__ == "__main__":
    main()
