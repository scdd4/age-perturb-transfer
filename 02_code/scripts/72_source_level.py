"""Step 72 - v10 source-level statistical inference for cross-source agreement.

The 15 source pairs among the six age signatures are not 15 independent observations.
The six signatures come from FOUR independent study cohorts:

    OneK1K/Yazar 2022   Zhu_OneK1K                 (Zhu 2026 CD4 Perturb-seq DE table)
    GSE78840/Kasela2017 GSE78840                   (Kasela 2017 CD4 array, independent cohort)
    SoundLife           GSE275067_disc, GSE271896_rep, SoundLife_frozen
    CIMA/Yin 2026       CIMA_CD4

(only SoundLife contributes more than one signature).  The primary evidence on
generalisation to new sources is therefore cohort-level:

  - within-cohort (3 SoundLife pairs) vs between-cohort (12 pairs) means
  - 4 x 4 cohort-centroid agreement matrix
  - leave-one-cohort-out means (drop all signatures of one cohort)
  - cohort bootstrap: resample the four cohorts with replacement (10,000 draws)

The resampling of the six signatures with replacement is reported as a
SIGNATURE-RESAMPLING SENSITIVITY analysis, not as a source-level population interval:
it treats the six signatures as exchangeable draws and cannot represent the four-cohort
structure.  Target bootstrap (resample targets, conditional on the six signatures) and
a two-stage signature+target resampling are reported alongside with the same caveat.

For the 13 validation panels the same signature-resampling sensitivity is reported per
panel, and panels are grouped by study (6 studies; the 13 panels are not 13 independent
laboratories), with study-level means and a study bootstrap over the six studies.

Reads  screen_logfc_5116.npy, arrays.npz, oa35 modules, screen_method.json,
       screen_v3.json, screen_v4.json, screen_v6.json
Writes 04_results/tables/screen_v10_sources.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_paths import AGE, FROZEN_CSV  # noqa: E402

OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
COHORT = ["OneK1K/Yazar2022", "GSE78840/Kasela2017", "SoundLife", "SoundLife", "CIMA/Yin2026", "SoundLife"]
COHORT_NAMES = ["OneK1K/Yazar2022", "GSE78840/Kasela2017", "SoundLife", "CIMA/Yin2026"]
IU = np.triu_indices(6, 1)
PAIRS = list(zip(IU[0].tolist(), IU[1].tolist()))
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
RNG = np.random.default_rng(7201)

STUDY_OF_PANEL = {
    "Zhu 2026 Rest": "Zhu 2026 (GSE314342)", "Zhu 2026 Stim8hr": "Zhu 2026 (GSE314342)",
    "Zhu 2026 Stim48hr": "Zhu 2026 (GSE314342)", "GSE314342 bulk arrayed": "Zhu 2026 (GSE314342)",
    "Freimer 22-target": "Freimer 2022 (GSE171677/GSE171736)",
    "GSE271788 bulk KO": "Weinstock 2024 (GSE271788)",
    "GSE218985 CD8 CRISPRi": "McCutcheon 2023 (GSE218985)",
    "GSE249595 Jurkat untreated": "Song 2025 (GSE249595)", "GSE249595 Jurkat activated": "Song 2025 (GSE249595)",
    "GSE278572 Resting-Teff": "Arce 2025 (GSE278572)", "GSE278572 Resting-Treg": "Arce 2025 (GSE278572)",
    "GSE278572 Stimulated-Teff": "Arce 2025 (GSE278572)", "GSE278572 Stimulated-Treg": "Arce 2025 (GSE278572)",
}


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
    f = pd.read_csv(FROZEN_CSV, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    return sig


def strict_proj_apply(B, W):
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def pair_values(M):
    return np.array([M[i, j] for i, j in PAIRS])


def signature_resample(M, n_boot=10000):
    """Sensitivity analysis only: resample the six signatures with replacement."""
    vals = np.empty(n_boot)
    for b in range(n_boot):
        s = RNG.integers(0, 6, 6)
        v = [M[i, j] for a, i in enumerate(s) for j in s[a + 1:] if i != j]
        vals[b] = np.mean(v) if v else np.nan
    vals = vals[~np.isnan(vals)]
    return vals


def cohort_bootstrap(M, n_boot=10000):
    """Primary cohort-level resampling: resample the four cohorts with replacement."""
    members = {c: [i for i in range(6) if COHORT[i] == c] for c in COHORT_NAMES}
    vals = np.empty(n_boot)
    for b in range(n_boot):
        cs = RNG.integers(0, len(COHORT_NAMES), len(COHORT_NAMES))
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


def boot_summary(v, label):
    return dict(label=label, n=int(len(v)), sd=round(float(v.std()), 4), ci=ci95(v),
                ci_width=round(float(np.percentile(v, 97.5) - np.percentile(v, 2.5)), 4))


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
                        note="v10 source-level inference: four independent cohorts (OneK1K/Yazar 2022, "
                             "GSE78840/Kasela 2017, SoundLife, CIMA/Yin 2026); cohort-level analysis is primary; "
                             "signature resampling is a sensitivity analysis, not a population interval"),
           "conditions": {}}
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
            off = [float(Cc[i, j]) for i in range(4) for j in range(i + 1, 4)]
            d = dict(
                mean=round(float(v.mean()), 4), pair_min=round(float(v.min()), 4), pair_max=round(float(v.max()), 4),
                within_mean=round(float(v[within_idx].mean()), 4),
                between_mean=round(float(np.mean([Mk[i, j] for i, j in between_pairs])), 4),
                within_minus_between=round(float(v[within_idx].mean() - np.mean([Mk[i, j] for i, j in between_pairs])), 4),
                cohort_centroid_mat=np.round(Cc, 3).tolist(),
                cohort_centroid_offdiag=[round(x, 3) for x in off],
                pairs={f"{AGE6[i]}|{AGE6[j]}": round(float(Mk[i, j]), 4) for i, j in PAIRS},
                mat=np.round(Mk, 3).tolist())
            for c in COHORT_NAMES:
                keep = [i for i in range(6) if COHORT[i] != c]
                iu = np.triu_indices(len(keep), 1)
                d[f"leave_out_{c}"] = round(float(Mk[np.ix_(keep, keep)][iu].mean()), 4)
            # cohort-level primary: cohort bootstrap; signature resampling: sensitivity only
            cb = cohort_bootstrap(Mk)
            sb = signature_resample(Mk)
            d["cohort_bootstrap"] = boot_summary(cb, "cohort-level resampling (primary)")
            d["signature_resampling_sensitivity"] = boot_summary(sb, "signature resampling (sensitivity only)")
            # target bootstrap (1,000 draws, conditional on the six signatures) and two-stage sensitivity (300 draws)
            tb = np.empty(1000)
            for b in range(1000):
                ix = RNG.integers(0, n, n)
                tb[b] = pair_values(rho_mat(Sc[ix])).mean()
            d["target_bootstrap"] = boot_summary(tb, "target resampling (conditional on the six signatures)")
            stb = np.empty(300)
            for b in range(300):
                s = RNG.integers(0, 6, 6)
                ix = RNG.integers(0, n, n)
                R_ = np.stack([rankdata(Sc[ix, i]) for i in range(6)], 1)
                C_ = np.corrcoef(R_.T)
                vv = [C_[i, j] for a, i in enumerate(s) for j in s[a + 1:] if i != j]
                stb[b] = np.mean(vv) if vv else np.nan
            stb = stb[~np.isnan(stb)]
            d["signature_target_resampling_sensitivity"] = boot_summary(stb, "signature + target resampling (sensitivity only)")
            r_[kind] = d
            print(cname, kind, "mean", d["mean"], "within", d["within_mean"], "between", d["between_mean"],
                  "cohortCI", d["cohort_bootstrap"]["ci"], "sigCI", d["signature_resampling_sensitivity"]["ci"],
                  "tgtCI", d["target_bootstrap"]["ci"], round(time.time() - tc, 1), flush=True)
        res["conditions"][cname] = r_
        del A, S, Sm

    # ---- all 13 panels: signature-resampling sensitivity per panel, grouped by study ----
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
        row = dict(panel=lab, study=STUDY_OF_PANEL[lab])
        for kind, Mk in [("raw", Mr), ("module", Mm)]:
            sb = signature_resample(Mk, 4000)
            v = pair_values(Mk)
            row[kind] = dict(mean=round(float(v.mean()), 4), sig_resample_ci=ci95(sb), sig_resample_sd=round(float(sb.std()), 4),
                             excludes_zero=bool(ci95(sb)[0] > 0 or ci95(sb)[1] < 0))
        rows.append(row)
    res["panels_signature_resampling"] = rows

    # study-level grouping (6 studies; 13 panels)
    study_names = []
    for r in rows:
        if r["study"] not in study_names:
            study_names.append(r["study"])
    study_rows = []
    for st in study_names:
        ps = [r for r in rows if r["study"] == st]
        study_rows.append(dict(study=st, n_panels=len(ps), panels=[r["panel"] for r in ps],
                               raw_mean=round(float(np.mean([r["raw"]["mean"] for r in ps])), 4),
                               module_mean=round(float(np.mean([r["module"]["mean"] for r in ps])), 4),
                               raw_excl_zero=int(sum(r["raw"]["excludes_zero"] for r in ps)),
                               module_excl_zero=int(sum(r["module"]["excludes_zero"] for r in ps))))
    # study bootstrap: resample the six studies with replacement, average of study means
    sr = np.array([x["raw_mean"] for x in study_rows])
    sm = np.array([x["module_mean"] for x in study_rows])
    ns = len(study_rows)
    br = np.array([sr[RNG.integers(0, ns, ns)].mean() for _ in range(10000)])
    bm = np.array([sm[RNG.integers(0, ns, ns)].mean() for _ in range(10000)])
    res["studies"] = dict(
        n_studies=ns, n_panels=len(rows), rows=study_rows,
        study_bootstrap=dict(raw=boot_summary(br, "study resampling (6 studies)"),
                             module=boot_summary(bm, "study resampling (6 studies)")),
        note="13 panels come from 6 studies; study-level means give each study equal weight; the study "
             "bootstrap resamples the six study means (not individual panels)")
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v10_sources.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "screen_v10_sources.json", res["runtime_s"])


if __name__ == "__main__":
    main()
