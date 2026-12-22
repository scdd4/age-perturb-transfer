"""Step 74 - v10 leave-one-cohort-out (LOCO) module construction and validation.

Motivation.  The frozen ten-module basis CD4_AGE_MODULES_V2 is built by the OpenAge
pipeline from two SoundLife cohorts (GSE275067 discovery, GSE271896 replication;
see docs/module_provenance.md).  Three of the six age signatures scored on the Zhu
screen (GSE275067_disc, GSE271896_rep, SoundLife_frozen) come from the same SoundLife
cohorts.  This script tests whether the agreement gain of the module projection
depends on using the cohorts that also define the test signatures.

Independent modules are built from each of the other three cohorts with a single
pre-specified rule: top 200 genes per direction by absolute effect on the 5,116-gene
axis (OneK1K/Zhu: |zscore|; GSE78840: |t|; CIMA: |V2B_beta_std|).  No threshold is
tuned on the held-out cohort.  Four LOCO rounds leave out one cohort at a time; the
basis for a round is the union of the modules of the three remaining cohorts
(SoundLife contributes its frozen 10 V2 modules).  For every round and condition
(Rest / Stim8hr / Stim48hr) the script reports, on the six age signatures:

  raw                 unit-norm signatures, no projection
  current_V2          frozen SoundLife V2 basis (10 modules)
  loco                basis built from the three training cohorts (independent of test)
  test_only           basis built from the held-out cohort itself (in-cohort reference)
  all_cohorts         union of all four cohort bases (upper reference)
  random_subspace     Haar-random subspace of dimension rank(B_loco) (20 draws)
  random_modules      random gene sets matched to the module sizes of B_loco (50 draws)

and, separately, the frozen V2 basis evaluated on the three non-SoundLife signatures
(OneK1K, GSE78840, CIMA), which V2 never saw, together with the basis built from
those three cohorts alone.  Significance-filtered module lists (Zhu adj_p<0.05,
GSE78840 nominal p<0.05, CIMA V2B_perm_q<0.05) are reported as a sensitivity analysis.

Reads  01_data/derived/screen_logfc_5116.npy (+ meta), arrays.npz, oa35 modules /
       effects / CIMA table, Zhu DE table
Writes 04_results/tables/screen_v10_loco.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata, spearmanr, t as tdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_paths import AGE, FROZEN_CSV, ZHU_SUPPL  # noqa: E402

OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
COHORTS = ["OneK1K/Yazar2022", "GSE78840/Kasela2017", "SoundLife", "CIMA/Yin2026"]
COHORT_OF_SIG = ["OneK1K/Yazar2022", "GSE78840/Kasela2017", "SoundLife", "SoundLife", "CIMA/Yin2026", "SoundLife"]
SIG_OF_COHORT = {
    "OneK1K/Yazar2022": [0],
    "GSE78840/Kasela2017": [1],
    "SoundLife": [2, 3, 5],
    "CIMA/Yin2026": [4],
}
NON_SOUNDLIFE = [0, 1, 4]
IU = np.triu_indices(6, 1)
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
COEF_KEY = {"Rest": "CD4T_Rest", "Stim8hr": "CD4T_Stim8hr", "Stim48hr": "CD4T_Stim48hr"}
TOPN = 200
N_SUBSPACE = 20
N_RANDMOD = 50
RNG = np.random.default_rng(7401)


# ----------------------------------------------------------------------------- helpers
def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def zscore(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


def strict_proj_apply(B, W):
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def make_basis(sets, n_genes):
    """Row-normalized indicator basis from a list of gene-index sets."""
    B = np.zeros((len(sets), n_genes))
    for i, s in enumerate(sets):
        if s:
            B[i, sorted(s)] = 1.0 / np.sqrt(len(s))
    return B


def top_dir_sets(vals, topn=TOPN, mask=None):
    """Top-`topn` UP and DOWN genes by |effect| on the axis; `mask` restricts candidates."""
    v = np.asarray(vals, dtype=float).copy()
    v = np.nan_to_num(v)
    if mask is not None:
        v = np.where(mask, v, 0.0)
    up = np.flatnonzero(v > 0)
    up = up[np.argsort(-v[up], kind="stable")][:topn]
    dn = np.flatnonzero(v < 0)
    dn = dn[np.argsort(v[dn], kind="stable")][:topn]
    return {"UP": set(up.tolist()), "DOWN": set(dn.tolist())}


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
    return kk.set_index("regulator")["coef_mean"]


def anchor_corr(S, tnames, a):
    Zs = zscore(S)
    cons = Zs.mean(1)
    ii = [i for i, t in enumerate(tnames) if t in a.index]
    cv = a.loc[[tnames[i] for i in ii]].to_numpy(float)
    return float(spearmanr(cons[ii], cv).statistic), len(ii)


def eval_weights(A, W, tnames, a):
    S = A @ W.T
    R = rho_mat(S)
    v = R[IU]
    return dict(mean=float(v.mean()), within=float(np.mean([R[2, 3], R[2, 5], R[3, 5]])),
                between=float(np.mean([R[i, j] for i, j in zip(*IU) if not (COHORT_OF_SIG[i] == COHORT_OF_SIG[j] == "SoundLife")])),
                anchor=anchor_corr(S, tnames, a)[0], mat=R)


def rnd(x, k=4):
    return round(float(x), k)


# ----------------------------------------------------------------------------- main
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

    # ---------------- cohort-specific module sets (primary rule + significance sensitivity)
    mod_sets = {}       # cohort -> list of (name, set) primary
    mod_sets_sig = {}   # cohort -> list of (name, set) significance-filtered (where available)
    module_audit = {}

    # OneK1K / Zhu DE table
    zt = pd.read_csv(ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv")
    zt = zt.drop_duplicates("gene_name").set_index("gene_name")
    zhu_z = np.nan_to_num(zt["zscore"].reindex(sym).to_numpy(float))
    zhu_p = zt["adj_p_value"].reindex(sym).to_numpy(float)
    zhu_mask = np.nan_to_num(zhu_p, nan=1.0) < 0.05
    s = top_dir_sets(zhu_z)
    mod_sets["OneK1K/Yazar2022"] = [("OneK1K_UP", s["UP"]), ("OneK1K_DOWN", s["DOWN"])]
    ss = top_dir_sets(zhu_z, mask=zhu_mask)
    mod_sets_sig["OneK1K/Yazar2022"] = [("OneK1K_UP_sig", ss["UP"]), ("OneK1K_DOWN_sig", ss["DOWN"])]
    module_audit["OneK1K/Yazar2022"] = dict(effect="zscore (Zhu DE table, contrast age_bin (Yaza2022 Discovery))",
                                            n_pos=int((zhu_z > 0).sum()), n_neg=int((zhu_z < 0).sum()),
                                            n_sig_on_axis=int(zhu_mask.sum()),
                                            sig_up=len(ss["UP"]), sig_down=len(ss["DOWN"]),
                                            up=len(s["UP"]), down=len(s["DOWN"]))

    # GSE78840 / Kasela 2017: Z2 is the signed t statistic (200 donors, 73 predictors, df=127)
    gse_t = z["Z2"].astype(float)
    df_g = 200 - 73
    p_g = 2 * tdist.sf(np.abs(gse_t), df_g)
    q_g = false_discovery_control(p_g, method="bh")
    gse_mask = p_g < 0.05
    s = top_dir_sets(gse_t)
    mod_sets["GSE78840/Kasela2017"] = [("GSE78840_UP", s["UP"]), ("GSE78840_DOWN", s["DOWN"])]
    ss = top_dir_sets(gse_t, mask=gse_mask)
    mod_sets_sig["GSE78840/Kasela2017"] = [("GSE78840_UP_sig", ss["UP"]), ("GSE78840_DOWN_sig", ss["DOWN"])]
    module_audit["GSE78840/Kasela2017"] = dict(effect="Z2 signed t statistic (df=127)", df=df_g,
                                               n_pos=int((gse_t > 0).sum()), n_neg=int((gse_t < 0).sum()),
                                               min_q=float(q_g.min()), n_q05=int((q_g < 0.05).sum()),
                                               n_p05=int(gse_mask.sum()),
                                               sig_up=len(ss["UP"]), sig_down=len(ss["DOWN"]),
                                               up=len(s["UP"]), down=len(s["DOWN"]))

    # CIMA / Yin 2026: V2B standardized age effect
    cim = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol").set_index("gene_symbol")
    cima_b = np.nan_to_num(cim["V2B_beta_std"].reindex(sym).to_numpy(float))
    cima_q = np.nan_to_num(cim["V2B_perm_q"].reindex(sym).to_numpy(float), nan=1.0)
    cima_mask = cima_q < 0.05
    s = top_dir_sets(cima_b)
    mod_sets["CIMA/Yin2026"] = [("CIMA_UP", s["UP"]), ("CIMA_DOWN", s["DOWN"])]
    ss = top_dir_sets(cima_b, mask=cima_mask)
    mod_sets_sig["CIMA/Yin2026"] = [("CIMA_UP_sig", ss["UP"]), ("CIMA_DOWN_sig", ss["DOWN"])]
    module_audit["CIMA/Yin2026"] = dict(effect="V2B_beta_std (CIMA CD4 pseudobulk)",
                                        n_pos=int((cima_b > 0).sum()), n_neg=int((cima_b < 0).sum()),
                                        n_sig_on_axis=int(cima_mask.sum()),
                                        sig_up=len(ss["UP"]), sig_down=len(ss["DOWN"]),
                                        up=len(s["UP"]), down=len(s["DOWN"]))

    # SoundLife: frozen V2 modules
    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    v2_sets = []
    for mn in mods:
        ii = {sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix}
        v2_sets.append((mn.replace("R8R_", ""), ii))
    mod_sets["SoundLife"] = v2_sets
    module_audit["SoundLife"] = dict(effect="frozen CD4_AGE_MODULES_V2 (GSE275067 discovery / GSE271896 replication)",
                                     n_modules=len(v2_sets), sizes=[len(x[1]) for x in v2_sets])

    # bases
    B = {}
    B["OneK1K/Yazar2022"] = make_basis([x[1] for x in mod_sets["OneK1K/Yazar2022"]], n)
    B["GSE78840/Kasela2017"] = make_basis([x[1] for x in mod_sets["GSE78840/Kasela2017"]], n)
    B["CIMA/Yin2026"] = make_basis([x[1] for x in mod_sets["CIMA/Yin2026"]], n)
    B["SoundLife"] = make_basis([x[1] for x in v2_sets], n)
    B_v2 = B["SoundLife"]
    B_all = np.vstack([B[c] for c in COHORTS])
    B_loco = {c: np.vstack([B[k] for k in COHORTS if k != c]) for c in COHORTS}
    B_indep3 = np.vstack([B["OneK1K/Yazar2022"], B["GSE78840/Kasela2017"], B["CIMA/Yin2026"]])

    basis_audit = {c: dict(n_modules=int(B[c].shape[0]), sizes=[int((B[c][i] > 0).sum()) for i in range(B[c].shape[0])],
                           rank=int(np.linalg.matrix_rank(B[c])),
                           n_unique_genes=int((np.abs(B[c]).sum(0) > 0).sum())) for c in COHORTS}
    basis_audit["all"] = dict(n_modules=int(B_all.shape[0]), rank=int(np.linalg.matrix_rank(B_all)))
    basis_audit["indep3"] = dict(n_modules=int(B_indep3.shape[0]), rank=int(np.linalg.matrix_rank(B_indep3)))
    for c in COHORTS:
        basis_audit[f"loco_{c}"] = dict(n_modules=int(B_loco[c].shape[0]), rank=int(np.linalg.matrix_rank(B_loco[c])))

    res = {"meta": dict(age6=AGE6, cohorts=COHORTS, cohort_of_sig=COHORT_OF_SIG,
                        note="v10 leave-one-cohort-out module construction: independent modules from OneK1K, "
                             "GSE78840 and CIMA use the fixed rule top-200 per direction by |effect| on the "
                             "5,116-gene axis; SoundLife contributes its frozen V2 modules",
                        n_subspace=N_SUBSPACE, n_randmod=N_RANDMOD, seed=7401, topn=TOPN),
           "modules": module_audit, "bases": basis_audit, "rounds": {}, "non_soundlife": {}}

    # ---------------- LOCO rounds
    for test in COHORTS:
        Bl = B_loco[test]
        dim_l = int(np.linalg.matrix_rank(Bl))
        sizes_l = [int((Bl[i] > 0).sum()) for i in range(Bl.shape[0])]
        # pre-draw random bases for this round
        rnd_sub = []
        for _ in range(N_SUBSPACE):
            Q, _ = np.linalg.qr(RNG.normal(size=(n, dim_l)))
            rnd_sub.append(Q)
        rnd_mod = []
        for _ in range(N_RANDMOD):
            sets = [set(RNG.choice(n, size=s, replace=False).tolist()) for s in sizes_l]
            rnd_mod.append(make_basis(sets, n))
        test_involved = [(i, j) for i, j in zip(*IU) if (COHORT_OF_SIG[i] == test or COHORT_OF_SIG[j] == test)]
        test_free = [(i, j) for i, j in zip(*IU) if (COHORT_OF_SIG[i] != test and COHORT_OF_SIG[j] != test)]
        rounds = {}
        for ci, cname in enumerate(CONDS):
            tc = time.time()
            sel = np.flatnonzero(cc == ci)
            A = np.asarray(X[sel], dtype=np.float64)
            tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
            a = anchor_coef(cname)
            W = {
                "raw": W6,
                "current_V2": strict_proj_apply(B_v2, W6),
                "loco": strict_proj_apply(Bl, W6),
                "test_only": strict_proj_apply(B[test], W6),
                "all_cohorts": strict_proj_apply(B_all, W6),
            }
            d = {"n_targets": int(len(sel)), "variants": {}}
            for k, Wk in W.items():
                e = eval_weights(A, Wk, tnames, a)
                d["variants"][k] = dict(mean=rnd(e["mean"]), within=rnd(e["within"]), between=rnd(e["between"]),
                                        anchor=rnd(e["anchor"]),
                                        test_involved=rnd(np.mean([e["mat"][i, j] for i, j in test_involved])),
                                        test_free=rnd(np.mean([e["mat"][i, j] for i, j in test_free])) if test_free else None,
                                        mat=np.round(e["mat"], 3).tolist())
            # random subspace control
            obs = d["variants"]["loco"]["mean"]
            rs = [eval_weights(A, W6 @ (Q @ Q.T), tnames, a)["mean"] for Q in rnd_sub]
            rm = [eval_weights(A, strict_proj_apply(Bk, W6), tnames, a)["mean"] for Bk in rnd_mod]
            for lab, arr in [("random_subspace", rs), ("random_modules", rm)]:
                arr = np.asarray(arr)
                d["variants"][lab] = dict(mean=rnd(arr.mean()), sd=rnd(arr.std()), q95=rnd(np.percentile(arr, 95)),
                                          max=rnd(arr.max()), p_vs_loco=rnd((1 + (arr >= obs).sum()) / (len(arr) + 1)))
            rounds[cname] = d
            print(f"[LOCO test={test}] {cname}: raw {d['variants']['raw']['mean']:.3f} "
                  f"V2 {d['variants']['current_V2']['mean']:.3f} loco {obs:.3f} test {d['variants']['test_only']['mean']:.3f} "
                  f"all {d['variants']['all_cohorts']['mean']:.3f} rsub {d['variants']['random_subspace']['mean']:.3f} "
                  f"rmod {d['variants']['random_modules']['mean']:.3f} ({time.time()-tc:.1f}s)", flush=True)
            del A
        res["rounds"][test] = dict(dim_loco=dim_l, n_modules_loco=int(Bl.shape[0]), sizes_loco=sizes_l,
                                   n_test_involved=len(test_involved), n_test_free=len(test_free),
                                   conditions=rounds)

    # ---------------- significance-filtered sensitivity (same LOCO structure, non-SoundLife bases only)
    sens = {}
    for test in COHORTS:
        if test == "SoundLife":
            continue
        Bl = np.vstack([make_basis([x[1] for x in mod_sets_sig[k]], n) for k in COHORTS if k != test and k != "SoundLife"]
                       + [B_v2])
        dim_l = int(np.linalg.matrix_rank(Bl))
        conds = {}
        for ci, cname in enumerate(CONDS):
            sel = np.flatnonzero(cc == ci)
            A = np.asarray(X[sel], dtype=np.float64)
            tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
            a = anchor_coef(cname)
            e = eval_weights(A, strict_proj_apply(Bl, W6), tnames, a)
            conds[cname] = dict(mean=rnd(e["mean"]), within=rnd(e["within"]), between=rnd(e["between"]),
                                anchor=rnd(e["anchor"]), dim=dim_l, n_modules=int(Bl.shape[0]))
            del A
        sens[test] = conds
    res["sensitivity_significance_filtered"] = sens

    # ---------------- frozen V2 evaluated on the three non-SoundLife signatures
    iu3 = np.triu_indices(3, 1)
    B_indep3_p = strict_proj_apply(B_indep3, W6)
    Wv2_p = strict_proj_apply(B_v2, W6)
    dim3 = int(np.linalg.matrix_rank(B_indep3))
    rnd_sub3 = []
    for _ in range(N_SUBSPACE):
        Q, _ = np.linalg.qr(RNG.normal(size=(n, dim3)))
        rnd_sub3.append(Q)
    sizes3 = [int((B_indep3[i] > 0).sum()) for i in range(B_indep3.shape[0])]
    rnd_mod3 = [make_basis([set(RNG.choice(n, size=s, replace=False).tolist()) for s in sizes3], n)
                for _ in range(N_RANDMOD)]
    ns = {}
    for ci, cname in enumerate(CONDS):
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float64)
        tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
        a = anchor_coef(cname)
        d = {"n_targets": int(len(sel)), "variants": {}}
        for lab, Wk in [("raw", W6), ("V2", Wv2_p), ("indep3", B_indep3_p)]:
            S = A @ Wk.T
            R = rho_mat(S)
            R3 = R[np.ix_(NON_SOUNDLIFE, NON_SOUNDLIFE)]
            d["variants"][lab] = dict(mean3=rnd(R3[iu3].mean()), pairs={f"{AGE6[NON_SOUNDLIFE[i]]}|{AGE6[NON_SOUNDLIFE[j]]}": rnd(R3[i, j])
                                                                       for i, j in zip(*iu3)},
                                      mean6=rnd(R[IU].mean()), anchor=rnd(anchor_corr(S, tnames, a)[0]),
                                      mat6=np.round(R, 3).tolist())
        rs = []
        for Q in rnd_sub3:
            R = rho_mat(A @ (W6 @ (Q @ Q.T)).T)
            rs.append(R[np.ix_(NON_SOUNDLIFE, NON_SOUNDLIFE)][iu3].mean())
        rm = []
        for Bk in rnd_mod3:
            R = rho_mat(A @ strict_proj_apply(Bk, W6).T)
            rm.append(R[np.ix_(NON_SOUNDLIFE, NON_SOUNDLIFE)][iu3].mean())
        obs = d["variants"]["V2"]["mean3"]
        for lab, arr in [("random_subspace", rs), ("random_modules", rm)]:
            arr = np.asarray(arr)
            d["variants"][lab] = dict(mean3=rnd(arr.mean()), sd=rnd(arr.std()), q95=rnd(np.percentile(arr, 95)),
                                      max=rnd(arr.max()), p_vs_V2=rnd((1 + (arr >= obs).sum()) / (len(arr) + 1)))
        ns[cname] = d
        print(f"[non-SoundLife 3 sigs] {cname}: raw {d['variants']['raw']['mean3']:.3f} V2 {obs:.3f} "
              f"indep3 {d['variants']['indep3']['mean3']:.3f} rsub {d['variants']['random_subspace']['mean3']:.3f} "
              f"rmod {d['variants']['random_modules']['mean3']:.3f}", flush=True)
        del A
    res["non_soundlife"] = dict(signatures=[AGE6[i] for i in NON_SOUNDLIFE], dim_indep3=dim3, conditions=ns)

    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v10_loco.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "screen_v10_loco.json", res["runtime_s"])


if __name__ == "__main__":
    main()
