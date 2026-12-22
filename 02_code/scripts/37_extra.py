"""Step 37 — supplementary summaries for manuscript tables/figures.

  * two-source leave-one-donor-out and leave-one-target-out (checks trial appendix values)
  * six-source primary: share of positive pair values, matched-strata permutation null
  * per-signature consensus ranking of the 22 targets, top-5 lists, top-10 Jaccard across sources
  * external conditions: average cross-source cross-combination rho over age pairs
  * full screen: top-k overlap for all signature pairs, per condition

Writes 04_results/tables/extra_summary.json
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


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Y2 = z["Y2"].astype(np.float64)
    Z1, Z2 = z["Z1"].astype(float), z["Z2"].astype(float)
    sym = [str(x) for x in z["sym2"]]
    ctrl = z["ctrl"]
    common = [str(x) for x in z["common"]]
    D, T, G = Y2.shape
    out = {}

    def rho_off(w1, w2, y=Y2):
        s1 = y @ (w1 / np.linalg.norm(w1))
        s2 = y @ (w2 / np.linalg.norm(w2))
        M = unit(rank_rows(s1)) @ unit(rank_rows(s2)).T
        off = ~np.eye(len(M), dtype=bool)
        return float(M[off].mean()), M[off]

    # ---- two-source LODO / LTO (reproduce trial appendix numbers) ----
    lodo2 = [rho_off(Z1, Z2, np.delete(Y2, k, 0))[0] for k in range(D)]
    lto2 = [rho_off(Z1, Z2, np.delete(Y2, k, 1))[0] for k in range(T)]
    out["two_source_lodo"] = lodo2
    out["two_source_lto"] = dict(min=float(min(lto2)), median=float(np.median(lto2)), max=float(max(lto2)))

    # ---- build the 6 age signatures ----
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
    th = pd.read_csv(RAW / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
    for con in th.contrast.unique():
        sub = th[th.contrast == con].drop_duplicates("variable")
        sig["Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")] = sub.set_index("variable")["zscore"].reindex(sym).fillna(0).to_numpy(float)
    names = list(sig.keys())
    age_names = names[:6]

    # ---- six-source distribution + matched-strata null ----
    vals = []
    for i in range(6):
        for j in range(i + 1, 6):
            _, v = rho_off(sig[names[i]], sig[names[j]])
            vals.extend(v.tolist())
    vals = np.asarray(vals)
    out["six_source_dist"] = dict(n=int(vals.size), mean=float(vals.mean()), median=float(np.median(vals)),
                                  positive_share=float((vals > 0).mean()),
                                  q=[float(x) for x in np.quantile(vals, [.05, .25, .75, .95])])

    def six_mean(wlist):
        acc = []
        for i in range(6):
            for j in range(i + 1, 6):
                acc.extend(rho_off(wlist[i], wlist[j])[1].tolist())
        return float(np.mean(acc))

    obs6 = six_mean([sig[n] for n in age_names])
    A = ctrl.mean(axis=1)
    B = ctrl.std(axis=1)

    def dec(x):
        return np.argsort(np.argsort(x)) * 6 // len(x)

    ids = dec(A) * 6 + dec(B)
    groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]
    rng = np.random.default_rng(7301)
    null = []
    for _ in range(999):
        p_ = np.arange(len(A))
        for g in groups:
            p_[g] = rng.permutation(g)
        null.append(six_mean([sig[n][p_] for n in age_names]))
    null = np.asarray(null)
    out["six_source_matched_null"] = dict(obs=obs6, p=float((1 + (null >= obs6).sum()) / 1000),
                                          q=[float(x) for x in np.quantile(null, [.025, .5, .975])])

    # ---- consensus target rankings ----
    ranks = {}
    for n in names:
        s = Y2 @ (sig[n] / np.linalg.norm(sig[n]))      # (3, 22)
        rk = rank_rows(s) + 1                            # 1 = highest score
        ranks[n] = rk.mean(0)
    tab = pd.DataFrame(ranks, index=common).round(2)
    tab["range"] = tab.max(axis=1) - tab.min(axis=1)
    tab["mean"] = tab[names[:6]].mean(axis=1)
    tab = tab.sort_values("mean")
    out["target_rank_table"] = tab.reset_index().rename(columns={"index": "target"}).to_dict(orient="records")
    tops = {}
    for n in names:
        order = np.argsort(ranks[n])
        tops[n] = [common[k] for k in order[:5]]
    out["top5_per_source"] = tops
    jac = {}
    for i in range(6):
        for j in range(i + 1, 6):
            a = set(np.argsort(ranks[age_names[i]])[:10])
            b = set(np.argsort(ranks[age_names[j]])[:10])
            jac[f"{age_names[i]}__{age_names[j]}"] = round(len(a & b) / len(a | b), 3)
    out["top10_jaccard_age_pairs"] = jac

    # ---- external conditions: mean cross-source cross-combination rho ----
    ext = json.loads((OUT / "external_ext.json").read_text())
    ec = {}
    for cond in CONDS:
        M = np.array(ext["condition"][cond]["cross_combination"], dtype=float)
        idm = ~np.eye(8, dtype=bool)
        age6 = M[:6, :6][~np.eye(6, dtype=bool)]
        ec[cond] = dict(mean_age6=float(age6.mean()), min=float(age6.min()), max=float(age6.max()),
                        zhu_gse78840=float(M[0, 1]), zhu_cima=float(M[0, 4]),
                        ota_hollbacker=float(M[6, 7]))
    out["external_summary"] = ec

    # ---- full screen: top-k overlaps for all pairs ----
    sc = np.load(OUT / "screen_scores.npz", allow_pickle=True)
    snames = [str(x) for x in sc["names"]]
    overlap = {}
    for cond in CONDS:
        S = sc[cond + "_score"].astype(np.float64)
        n = S.shape[1]
        d_ = {}
        for i in range(len(snames)):
            for j in range(i + 1, len(snames)):
                row = {}
                for k in (50, 100, 500):
                    row[f"top{k}"] = int(len(set(np.argsort(-S[i])[:k]) & set(np.argsort(-S[j])[:k])))
                d_[f"{snames[i]}__{snames[j]}"] = row
        overlap[cond] = dict(n=n, pairs=d_)
    out["screen_top_overlap"] = overlap

    (OUT / "extra_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("two-source LODO", [round(x, 3) for x in lodo2], "LTO", {k: round(v, 3) for k, v in out["two_source_lto"].items()})
    print("six-source dist", out["six_source_dist"])
    print("six-source matched null", out["six_source_matched_null"])
    print(tab.round(1).to_string())
    print(json.dumps(tops, indent=1))
    print("top10 jaccard", jac)
    print("external summary", json.dumps(ec, indent=1))
    for cond in CONDS:
        print(cond, "top50 Zhu-CIMA", overlap[cond]["pairs"]["Zhu_OneK1K__CIMA_CD4"]["top50"],
              "Zhu-GSE78840", overlap[cond]["pairs"]["Zhu_OneK1K__GSE78840"])


if __name__ == "__main__":
    main()
