"""Step 32 — external Zhu RNA condition panels: all age signatures + reference programs.

Uses the shared 5,116-gene axis Zhu RNA matrices stored in arrays.npz
(Restrna / Stim8hrrna / Stim48hrrna: 2 donor-pair combinations x n_targets x 5116),
restricted to the 12 targets common to all three conditions.
Metric definition follows the trial appendix (stress.py / age.py rho):
  X = unit(row-rank of scores under signature i), Y = unit(row-rank under signature j)
  cross-combination rho = mean of X @ Y.T over off-diagonal rows (different donor pairs)
  same-combination  rho = mean of the diagonal (shared donor-pair measurement)

Outputs 04_results/tables/external_ext.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

OUT = ROOT / "04_results" / "tables"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def rho_pair(v, w, agg=np.mean):
    """v, w: (n_comb, n_targets) scores. Off-diagonal = different donor-pair combinations."""
    X, Y = unit(rank_rows(v)), unit(rank_rows(w))
    M = X @ Y.T
    off = ~np.eye(len(X), dtype=bool)
    return float(M[off].mean()), float(np.mean(np.diag(M))), M


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Z1, Z2 = z["Z1"], z["Z2"]
    sym2 = [str(x) for x in z["sym2"]]
    sig = {"Zhu_OneK1K": Z1.astype(float), "GSE78840": Z2.astype(float)}
    d = pd.read_parquet(AGE / "CD4_AGE_EFFECTS.parquet")
    t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE275067_disc"] = t.set_index("gene")["beta_per_decade"].reindex(sym2).fillna(0).to_numpy(float)
    r = pd.read_parquet(AGE / "CD4_AGE_REPLICATION.parquet")
    t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE271896_rep"] = t2.set_index("gene")["beta_per_decade"].reindex(sym2).fillna(0).to_numpy(float)
    c = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
    sig["CIMA_CD4"] = c.set_index("gene_symbol")["V2B_beta"].reindex(sym2).fillna(0).to_numpy(float)
    f = pd.read_csv(FROZEN, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym2).fillna(0).to_numpy(float)
    th = pd.read_csv(RAW / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
    for con in th.contrast.unique():
        sub = th[th.contrast == con].drop_duplicates("variable")
        sig["Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")] = sub.set_index("variable")["zscore"].reindex(sym2).fillna(0).to_numpy(float)
    names = list(sig.keys())
    W = {k: v / max(np.linalg.norm(v), 1e-12) for k, v in sig.items()}

    U = np.array(sorted(set.intersection(*(set(z[k + "idx"].tolist()) for k in CONDS))))
    out = {"common_targets": [str(z["common"][i]) for i in U], "condition": {}}

    for cond in CONDS:
        idx = z[cond + "idx"]
        loc = np.array([list(idx).index(i) for i in U])
        Xm = z[cond + "rna"][:, loc, :].astype(float)
        S = {n: Xm @ W[n] for n in names}
        M_cross = np.zeros((len(names), len(names)))
        M_same = np.zeros((len(names), len(names)))
        per_comb = {}
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                mc, ms, M = rho_pair(S[ni], S[nj])
                M_cross[i, j], M_same[i, j] = mc, ms
                if i < j and (ni == "Zhu_OneK1K" or nj == "Zhu_OneK1K") and "Th2" not in ni + nj:
                    per_comb[f"{ni}__{nj}"] = np.round(M, 4).tolist()
        out["condition"][cond] = {
            "n": int(len(U)),
            "cross_combination": np.round(M_cross, 3).tolist(),
            "same_combination": np.round(M_same, 3).tolist(),
            "zhu_vs_gse78840_cross": float(M_cross[0, 1]),
            "ota_vs_hollbacker_cross": float(M_cross[names.index("Th2Th1_Ota"), names.index("Th2Th1_Hollbacker")]),
            "per_comb_zhu_pairs": per_comb,
        }
        print(cond, "Zhu vs GSE78840 cross-comb:", round(float(M_cross[0, 1]), 4),
              "same-comb:", round(float(M_same[0, 1]), 4),
              "| Ota vs Hollbacker cross-comb:", round(float(M_cross[6, 7]), 4))

    out["names"] = names
    (OUT / "external_ext.json").write_text(json.dumps(out, indent=2))
    print("saved", OUT / "external_ext.json")


if __name__ == "__main__":
    main()
