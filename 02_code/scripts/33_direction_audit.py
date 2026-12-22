"""Step 33 — direction audit of the age signatures + screen structure checks.

For each of the 6 age signatures: top +/- genes, sign concordance with the Zhu
signature on canonical markers, and correlations with the other signatures.
Also: screen score correlation structure (Pearson vs Spearman; top-target agreement).
Writes 04_results/tables/direction_audit.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "04_results" / "tables"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
MARK = ["CDKN1A", "CDKN2A", "GZMB", "PRF1", "GZMH", "NKG7", "TCF7", "LEF1", "CCR7", "CD27", "IL7R", "SELL"]


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    sym = [str(x) for x in z["sym2"]]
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
    names = list(sig.keys())
    s = pd.Series(np.arange(len(sym)), index=sym)

    out = {"top_genes": {}, "marker_concordance": {}, "spearman_vs_zhu": {}}
    zhu = sig["Zhu_OneK1K"]
    zv = pd.Series(zhu, index=sym)
    for n in names:
        v = pd.Series(sig[n], index=sym)
        top_pos = v.sort_values(ascending=False).head(12)
        top_neg = v.sort_values().head(12)
        out["top_genes"][n] = {"pos": [[g, round(float(x), 4)] for g, x in top_pos.items()],
                               "neg": [[g, round(float(x), 4)] for g, x in top_neg.items()]}
        out["spearman_vs_zhu"][n] = float(pd.Series(sig[n]).corr(pd.Series(zhu), method="spearman"))
        conc = {}
        for g in MARK:
            if g in s.index:
                a, b = zv.iloc[s[g]], v.iloc[s[g]]
                if n == "Zhu_OneK1K":
                    continue
                conc[g] = dict(zhu=round(float(a), 3), sig=round(float(b), 3),
                               agree=bool(np.sign(a) == np.sign(b)) if b != 0 else None)
        out["marker_concordance"][n] = conc

    # screen checks: Pearson vs Spearman for Zhu vs GSE78840/CIMA and nonzero fraction
    sc = np.load(OUT / "screen_scores.npz", allow_pickle=True)
    snames = [str(x) for x in sc["names"]]
    scr = {}
    for cond in CONDS:
        S = sc[cond + "_score"].astype(np.float64)
        d_ = {}
        for i, j in [(0, 1), (0, 4), (0, 2), (0, 3), (0, 5)]:
            d_[f"{snames[i]}__{snames[j]}"] = dict(
                pearson=float(np.corrcoef(S[i], S[j])[0, 1]),
                spearman=float(pd.Series(S[i]).corr(pd.Series(S[j]), method="spearman")))
        # share of targets with |score| above a threshold (effective signal)
        d_["n_abs_zhu_gt_0.1"] = int((np.abs(S[0]) > 0.1).sum())
        d_["n_abs_gse78840_gt_0.1"] = int((np.abs(S[1]) > 0.1).sum())
        d_["n_targets"] = int(S.shape[1])
        scr[cond] = d_
    out["screen"] = scr

    (OUT / "direction_audit.json").write_text(json.dumps(out, indent=2))
    for n in names:
        tg = out["top_genes"][n]
        print(n, "rho_vs_Zhu", round(out["spearman_vs_zhu"][n], 3))
        print("   pos:", [g for g, _ in tg["pos"][:10]])
        print("   neg:", [g for g, _ in tg["neg"][:10]])
    for n in names[1:]:
        c_ = out["marker_concordance"][n]
        agree = sum(1 for k, v in c_.items() if v["agree"])
        print(n, "marker concordance", agree, "/", len(c_))
    print(json.dumps(scr, indent=1))


if __name__ == "__main__":
    main()
