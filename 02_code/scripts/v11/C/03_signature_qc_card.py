"""C2 (T40): signature quality card + weak-signature sensitivity (all6 vs drop GSE78840 vs 4 cohort centroids).

Metadata fields are taken from 00_admin/DATA_MANIFEST.md and the frozen effect tables; no values are invented.
Output: 04_results/tables/v11/C/screen_v11_C_sigqc.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as tdist
from scipy.stats import false_discovery_control as fdc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import pb_paths

t0 = time.time()
SEED = 20261223
MARK = ["CDKN1A", "CDKN2A", "GZMB", "PRF1", "GZMH", "NKG7", "TCF7", "LEF1", "CCR7", "CD27", "IL7R", "SELL"]
META = {
    "Zhu_OneK1K": dict(cohort="OneK1K/Yazar2022", platform="CD4 T scRNA Perturb-seq DE (Zhu 2026) / OneK1K age_bin contrast",
                       n_donors=None, age_range=None, model="age_bin contrast (Yazar 2022 discovery)", effect_scale="zscore (signed)"),
    "GSE78840": dict(cohort="GSE78840/Kasela2017", platform="CD4 T microarray (Kasela 2017)", n_donors=200, age_range=None,
                     model="signed t statistic, df=127 (expression-controlled)", effect_scale="t"),
    "GSE275067_disc": dict(cohort="SoundLife", platform="CD4 T scRNA pseudobulk (SoundLife discovery)", n_donors=211, age_range=None,
                           model="age10+sex+cmv+batch", effect_scale="beta_per_decade"),
    "GSE271896_rep": dict(cohort="SoundLife", platform="CD4 T scRNA pseudobulk (SoundLife replication, Day 0)", n_donors=60, age_range=None,
                          model="age10+sex+cmv+batch", effect_scale="beta_per_decade"),
    "CIMA_CD4": dict(cohort="CIMA/Yin2026", platform="CD4 scRNA pseudobulk (CIMA)", n_donors=421, age_range="20-77",
                     model="V2B (age + covariates)", effect_scale="V2B_beta"),
    "SoundLife_frozen": dict(cohort="SoundLife", platform="SoundLife frozen age gene set (levels A2/B/C)", n_donors=92, age_range=None,
                             model="frozen multi-cohort meta (symbol-mean beta)", effect_scale="beta"),
}

sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W4 = C.strict_proj_apply_perp(Bv2, W1)

# ---- per-signature QC fields
# FDR<0.05 counts on the 5116 axis
zt = pd.read_csv(C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv")
zt = zt.drop_duplicates("gene_name").set_index("gene_name")
zhu_q = zt["adj_p_value"].reindex(sym)
d = pd.read_parquet(C.AGE / "CD4_AGE_EFFECTS.parquet")
t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
disc_q = t.set_index("gene")["q_bh"].reindex(sym)
r = pd.read_parquet(C.AGE / "CD4_AGE_REPLICATION.parquet")
t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
rep_q = t2.set_index("gene")["q_bh"].reindex(sym)
c = pd.read_parquet(C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
cima_q = c.set_index("gene_symbol")["V2B_q"].reindex(sym)
# GSE78840: t -> two-sided p -> BH on the 5116 axis
tstat = z["Z2"].astype(float)
p_gse = 2 * tdist.sf(np.abs(tstat), df=127)
q_gse = pd.Series(fdc(p_gse), index=sym)
fz = pd.read_csv(pb_paths.FROZEN_CSV, usecols=["symbol", "beta", "q_censored", "level"])
fz = fz.groupby("symbol").agg(beta=("beta", "mean"), q=("q_censored", "min"))
sl_q = fz["q"].reindex(sym)
Q = {"Zhu_OneK1K": zhu_q, "GSE78840": q_gse, "GSE275067_disc": disc_q, "GSE271896_rep": rep_q,
     "CIMA_CD4": cima_q, "SoundLife_frozen": sl_q}
zhu_vec = pd.Series(sig["Zhu_OneK1K"], index=sym)

# reliability from C1 JSON if available
rel_path = C.OUT11 / "C" / "screen_v11_C_ceiling.json"
rel = json.load(open(rel_path)) if rel_path.exists() else None

card = {}
for k in C.AGE6:
    w = np.asarray(sig[k], float)
    u1e = float((w.sum() ** 2) / (G * max(float(w @ w), 1e-30)))
    v = pd.Series(w, index=sym)
    agree, tot = 0, 0
    for g in MARK:
        if g in sym2ix and k != "Zhu_OneK1K":
            a, b = zhu_vec[g], v[g]
            if b != 0:
                tot += 1; agree += int(np.sign(a) == np.sign(b))
    q = Q[k]
    n_sig = int((q.reindex(sym) < 0.05).sum())
    rec = dict(META[k], n_sig_fdr05_axis=n_sig, n_axis_nonzero=int((w != 0).sum()),
               sum_w=round(float(w.sum()), 4), u1_energy_share=round(u1e, 4),
               marker_agree_vs_zhu=(f"{agree}/{tot}" if k != "Zhu_OneK1K" else "12/12 (reference)"),
               marker_agree_n=agree if k != "Zhu_OneK1K" else 12)
    if rel is not None:
        rec["r_split_C0_Rest"] = rel["zhu_donor_pair_reliability"]["C0"]["Rest"]["r_mean_per_sig"][C.AGE6.index(k)]
        rec["r_split_C1_Rest"] = rel["zhu_donor_pair_reliability"]["C1"]["Rest"]["r_mean_per_sig"][C.AGE6.index(k)]
        rec["r_split_C1_mean3cond"] = round(float(np.mean([rel["zhu_donor_pair_reliability"]["C1"][cn]["r_mean_per_sig"][C.AGE6.index(k)] for cn in C.CONDS])), 4)
    card[k] = rec
    print("card", k, rec["n_sig_fdr05_axis"], rec["sum_w"], rec["u1_energy_share"], rec["marker_agree_vs_zhu"], flush=True)

# ---- sensitivity: all6 vs drop GSE78840 vs 4 cohort centroids
X, M = C.load_screen()
KEEP5 = [0, 2, 3, 4, 5]
POS5 = {k: i for i, k in enumerate(KEEP5)}
WP5 = [(POS5[2], POS5[3]), (POS5[2], POS5[5]), (POS5[3], POS5[5])]
BP5 = [(a, b) for a in range(5) for b in range(a + 1, 5) if (a, b) not in WP5]


def mets(R, wp, bp):
    iu = np.triu_indices(R.shape[0], 1)
    return dict(mean15=C.rnd(R[iu].mean()), within3=C.rnd(np.mean([R[i, j] for i, j in wp])),
                between12=C.rnd(np.mean([R[i, j] for i, j in bp])))


sens = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    e = {}
    for vn, W in [("C0", W0), ("C1", W1), ("L4", W4)]:
        S = A @ W.T
        R = C.rho_mat(S)
        e[f"all6_{vn}"] = mets(R, C.WITHIN_PAIRS, C.BETWEEN_PAIRS)
        S5 = S[:, KEEP5]
        R5 = C.rho_mat(S5)
        e[f"dropGSE78840_5sig_{vn}"] = mets(R5, WP5, BP5)
        # 4 cohort centroids (rank-z per signature, equal-weight centroid)
        cents = C.cohort_centroids(S, rank_z=True)
        Xc = np.stack([cents[c_] for c_ in C.COHORTS], 1)
        Rc = C.rho_mat(Xc)
        e[f"cohort_centroids4_{vn}"] = dict(mean6=C.rnd(Rc[np.triu_indices(4, 1)].mean()),
                                            pairs=[[C.rnd(x) for x in row] for row in Rc],
                                            mat6=[[C.rnd(x) for x in row] for row in R])
    sens[cn] = e
    print("sens", cn, {k: (v.get("between12", v.get("mean6"))) for k, v in e.items()}, flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/C/03_signature_qc_card.py",
                             [C.D / "arrays.npz", C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz",
                              C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_REPLICATION.parquet",
                              C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet", C.AGE / "CD4_AGE_MODULES_V2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv", pb_paths.FROZEN_CSV],
                             SEED, t0, note="C2 signature quality card + sensitivity"),
           markers=MARK, card=card, sensitivity=sens,
           meta_source="00_admin/DATA_MANIFEST.md (cohort N / model / scale); age_range recorded only where documented")
C.save_json(C.OUT11 / "C" / "screen_v11_C_sigqc.json", res)
print("done", time.time() - t0)
