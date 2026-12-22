"""Step 72 — v9 source-level statistical inference for cross-source agreement.

The 15 source pairs among the six age signatures are not 15 independent observations:
the six signatures come from three study cohorts (OneK1K/Yazar 2022: Zhu_OneK1K,
GSE78840; SoundLife: GSE275067_disc, GSE271896_rep, SoundLife_frozen; CIMA/Yin 2026:
CIMA_CD4).  Target-level bootstrap / Fisher-z fold SEs describe sampling of targets
only, conditional on these six signatures.  This script reports:

  - within-cohort vs between-cohort pair means (raw and strict module projection)
  - cohort-centroid agreement matrix (z-mean score of each cohort's signatures)
  - leave-one-cohort-out means
  - three uncertainty layers per condition:
      target bootstrap   (resample 11k targets; conditional on the six sources)
      source bootstrap   (resample the six sources with replacement; 10,000 draws)
      cohort bootstrap   (resample the three cohorts with replacement; 10,000 draws)
    and a two-stage source+target bootstrap (1,000 draws)
  - the same source-bootstrap CI for all 13 panels from the stored 6x6 matrices

Reads  screen_logfc_5116.npy, arrays.npz, oa35 modules, screen_method.json,
       screen_v3.json, screen_v4.json, screen_v6.json
Writes 04_results/tables/screen_v9_sources.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
COHORT = ["OneK1K/Yazar2022", "OneK1K/Yazar2022", "SoundLife", "SoundLife", "CIMA/Yin2026", "SoundLife"]
COHORT_NAMES = ["OneK1K/Yazar2022", "SoundLife", "CIMA/Yin2026"]
IU = np.triu_indices(6, 1)
PAIRS = list(zip(IU[0].tolist(), IU[1].tolist()))
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
RNG = np.random.default_rng(7201)


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def zscore(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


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
    return sig


def strict_proj_apply(B, W):
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def pair_values(M):
    return np.array([M[i, j] for i, j in PAIRS])


def source_bootstrap(M, n_boot=10000):
    """Resample the six sources with replacement; mean over pairs of distinct sources."""
    vals = np.empty(n_boot)
    for b in range(n_boot):
        s = RNG.integers(0, 6, 6)
        v = [M[i, j] for a, i in enumerate(s) for j in s[a + 1:] if i != j]
        vals[b] = np.mean(v) if v else np.nan
    vals = vals[~np.isnan(vals)]
    return vals


def cohort_bootstrap(M, n_boot=10000):
    """Resample the three cohorts with replacement; pairs of distinct signatures across sampled cohorts."""
    members = {c: [i for i in range(6) if COHORT[i] == c] for c in COHORT_NAMES}
    vals = np.empty(n_boot)
    for b in range(n_boot):
        cs = RNG.integers(0, 3, 3)
        ids = []
        for k, c in enumerate(cs):
            ids += [(i, k) for i in members[COHORT_NAMES[c]]]
        v = [M[i, j] for a, (i, ka) in enumerate(ids) for (j, kb) in ids[a + 1:] if i != j]
        vals[b] = np.mean(v) if v else np.nan
    return vals[~np.isnan(vals)]


def ci95(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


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

    within_pairs = [(i, j) for i, j in PAIRS if COHORT[i] == COHORT[j]]
    between_pairs = [(i, j) for i, j in PAIRS if COHORT[i] != COHORT[j]]
    within_idx = [PAIRS.index(p) for p in within_pairs]

    res = {"meta": dict(age6=AGE6, cohort=COHORT, cohorts=COHORT_NAMES,
                        n_pairs=15, n_within_pairs=len(within_pairs), n_between_pairs=len(between_pairs),
                        within_pairs=[f"{AGE6[i]}|{AGE6[j]}" for i, j in within_pairs],
                        note="v9 source-level inference: the 15 pairs are not independent; six signatures come from "
                             "three study cohorts"), "conditions": {}}
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float64)
        n = A.shape[0]
        S = A @ W6.T
        Sm = A @ Wm.T
        r_ = {"n_targets": int(n)}
        for kind, Sc in [("raw", S), ("module", Sm)]:
            Mk = rho_mat(Sc)
            v = pair_values(Mk)
            zv = zscore(Sc)
            cents = {c: zv[:, [i for i in range(6) if COHORT[i] == c]].mean(1) for c in COHORT_NAMES}
            Cc = np.corrcoef(np.stack([cents[c] for c in COHORT_NAMES], 1).T)
            d = dict(
                mean=round(float(v.mean()), 4), pair_min=round(float(v.min()), 4), pair_max=round(float(v.max()), 4),
                within_mean=round(float(v[within_idx].mean()), 4),
                between_mean=round(float(np.mean([Mk[i, j] for i, j in between_pairs])), 4),
                within_minus_between=round(float(v[within_idx].mean() - np.mean([Mk[i, j] for i, j in between_pairs])), 4),
                cohort_centroid_mat=np.round(Cc, 3).tolist(),
                cohort_centroid_offdiag=[round(float(Cc[0, 1]), 3), round(float(Cc[0, 2]), 3), round(float(Cc[1, 2]), 3)],
                pairs={f"{AGE6[i]}|{AGE6[j]}": round(float(Mk[i, j]), 4) for i, j in PAIRS},
                mat=np.round(Mk, 3).tolist())
            for c in COHORT_NAMES:
                keep = [i for i in range(6) if COHORT[i] != c]
                iu = np.triu_indices(len(keep), 1)
                d[f"leave_out_{c}"] = round(float(Mk[np.ix_(keep, keep)][iu].mean()), 4)
            sb = source_bootstrap(Mk)
            cb = cohort_bootstrap(Mk)
            d["source_bootstrap"] = dict(n=len(sb), sd=round(float(sb.std()), 4), ci=ci95(sb),
                                         ci_width=round(float(np.percentile(sb, 97.5) - np.percentile(sb, 2.5)), 4))
            d["cohort_bootstrap"] = dict(n=len(cb), sd=round(float(cb.std()), 4), ci=ci95(cb),
                                         ci_width=round(float(np.percentile(cb, 97.5) - np.percentile(cb, 2.5)), 4))
            # target bootstrap (1,000 draws) and two-stage source+target (300 draws)
            tb = np.empty(1000)
            for b in range(1000):
                ix = RNG.integers(0, n, n)
                tb[b] = pair_values(rho_mat(Sc[ix])).mean()
            d["target_bootstrap"] = dict(n=1000, sd=round(float(tb.std()), 4), ci=ci95(tb),
                                         ci_width=round(float(np.percentile(tb, 97.5) - np.percentile(tb, 2.5)), 4))
            stb = np.empty(300)
            for b in range(300):
                s = RNG.integers(0, 6, 6)
                ix = RNG.integers(0, n, n)
                R_ = np.stack([rankdata(Sc[ix, i]) for i in range(6)], 1)
                C_ = np.corrcoef(R_.T)
                vv = [C_[i, j] for a, i in enumerate(s) for j in s[a + 1:] if i != j]
                stb[b] = np.mean(vv) if vv else np.nan
            stb = stb[~np.isnan(stb)]
            d["source_target_bootstrap"] = dict(n=len(stb), sd=round(float(stb.std()), 4), ci=ci95(stb))
            r_[kind] = d
            print(cname, kind, "mean", d["mean"], "within", d["within_mean"], "between", d["between_mean"],
                  "srcCI", d["source_bootstrap"]["ci"], "cohortCI", d["cohort_bootstrap"]["ci"],
                  "tgtCI", d["target_bootstrap"]["ci"], round(time.time() - tc, 1), flush=True)
        res["conditions"][cname] = r_
        del A, S, Sm

    # ---- all 13 panels: source-bootstrap CI from the stored 6x6 matrices ----
    m = json.loads((OUT / "screen_method.json").read_text())
    v3 = json.loads((OUT / "screen_v3.json").read_text())
    v4 = json.loads((OUT / "screen_v4.json").read_text())
    v6 = json.loads((OUT / "screen_v6.json").read_text())
    panels = []
    for c in CONDS:
        panels.append((f"Zhu 2026 {c}", np.array(m["conditions"][c]["raw"]["mat"]),
                       np.array(m["conditions"][c]["module_proj"]["mat"])))
    panels.append(("Freimer 22-target", np.array(m["panel22"]["raw_mat"]), np.array(m["panel22"]["module_proj_mat"])))
    p = v3["gse271788"]["pools"]["d1_d3"]
    panels.append(("GSE271788 bulk KO", np.array(p["mat_raw"]), np.array(p["mat_mod"])))
    g = v4["panels"]["GSE218985_crispri_perturbseq"]["pooled"]
    panels.append(("GSE218985 CD8 CRISPRi", np.array(g["mat"]), np.array(g["mod_mat"])))
    b = v4["panels"]["bulk_arrayed_GSE314342"]
    panels.append(("GSE314342 bulk arrayed", np.array(b["mat"]), np.array(b["mod_mat"])))
    j = v6["jurkat_v6"]
    for cond, lab in [("untreated", "GSE249595 Jurkat untreated"), ("activated", "GSE249595 Jurkat activated")]:
        mm = j[cond]["models"]["scmageck_capsule"]
        panels.append((lab, np.array(mm["mat"]), np.array(mm["mod_mat"])))
    pc = v6["primary_cd4_gse278572"]
    for s in ["Resting-Teff", "Resting-Treg", "Stimulated-Teff", "Stimulated-Treg"]:
        panels.append((f"GSE278572 {s}", np.array(pc[s]["mat"]), np.array(pc[s]["mod_mat"])))
    rows = []
    for lab, Mr, Mm in panels:
        row = dict(panel=lab)
        for kind, Mk in [("raw", Mr), ("module", Mm)]:
            sb = source_bootstrap(Mk, 4000)
            v = pair_values(Mk)
            row[kind] = dict(mean=round(float(v.mean()), 4), src_ci=ci95(sb), src_sd=round(float(sb.std()), 4))
        rows.append(row)
    res["panels_source_bootstrap"] = rows
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v9_sources.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "screen_v9_sources.json", res["runtime_s"])


if __name__ == "__main__":
    main()
