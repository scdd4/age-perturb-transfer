"""A0 (T20): G0 full recompute of C0-C6 centering variants on Zhu 3 conditions + 300-target slice check.

Output: 04_results/tables/v11/A/screen_v11_A_g0.json
Run: /home/sine/anaconda3/bin/python 02_code/scripts/v11/A/01_g0_centering.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
np.random.seed(SEED)
OUT = C.OUT11 / "A"
OUT.mkdir(parents=True, exist_ok=True)

sym, z = C.load_axis()
sym2ix = {s: i for i, s in enumerate(sym)}
G = len(sym)
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
X, M = C.load_screen()

v10 = json.load(open(C.OUT / "screen_method.json"))
VARIANTS = ["C0", "C1", "C3", "C4a", "C4b", "C5", "C6"]

out = {}
for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    Ac = A - A.mean(0)
    Cmat = (Ac.T @ Ac) / (n - 1)
    variants, Cmat, (ev, V) = C.score_variants(A, W0, W1, Cmat)
    cond = dict(n_targets=int(n), n_genes=int(G), variants={})
    for v in VARIANTS:
        S = variants[v]
        R = C.rho_mat(S)
        cm = C.centroid_matrix(S, rank_z=True, spearman=True)
        cp = C.centroid_matrix(S, rank_z=False, spearman=False)
        cond["variants"][v] = dict(
            metrics=C.metrics(R), mat=[[C.rnd(x) for x in row] for row in R],
            pairs=C.rho_pairs(R),
            centroid_spearman=[[C.rnd(x) for x in row] for row in cm],
            centroid_pearson=[[C.rnd(x) for x in row] for row in cp],
        )
    # v10 comparison on C0
    v10mat = np.asarray(v10["conditions"][cn]["raw"]["mat"], float)
    R0 = np.asarray(cond["variants"]["C0"]["mat"], float)
    d = np.abs(R0 - v10mat)
    cond["vs_v10"] = dict(v10_raw_mean=v10["conditions"][cn]["raw"]["mean"],
                          mat_maxabs_diff=C.rnd(float(d.max()), 6),
                          mat_meanabs_diff=C.rnd(float(d.mean()), 6),
                          v10_raw_mat=[[C.rnd(x) for x in row] for row in v10mat])
    out[cn] = cond
    print(cn, n, {v: (cond["variants"][v]["metrics"]["mean15"], cond["variants"][v]["metrics"]["within3"],
                      cond["variants"][v]["metrics"]["between12"]) for v in VARIANTS}, flush=True)

# ---------------- H1 mechanical verdict
db = {cn: out[cn]["variants"]["C1"]["metrics"]["between12"] - out[cn]["variants"]["C0"]["metrics"]["between12"] for cn in C.CONDS}
mean_db = float(np.mean(list(db.values())))
min_db = float(np.min(list(db.values())))
if mean_db >= 0.15 and min_db >= 0.10:
    h1 = "SUPPORTED"
elif mean_db >= 0.05:
    h1 = "PARTIAL"
else:
    h1 = "NOT SUPPORTED"
H1 = dict(delta_between=db, mean_delta_between=C.rnd(mean_db), min_delta_between=C.rnd(min_db), verdict=h1)

# ---------------- guardrail: C0 reproduces v10
target = [0.1514, 0.1335, 0.1677]
got = [out[cn]["variants"]["C0"]["metrics"]["mean15"] for cn in C.CONDS]
dev = [abs(g - t) for g, t in zip(got, target)]
guard = dict(target=target, got=got, max_abs_dev=C.rnd(max(dev), 6), tol=0.0005, passed=bool(max(dev) <= 0.0005))

# ---------------- 300-target slice check
ex = C.ROOT / "06_delivery" / "ismb_package" / "apt" / "examples" / "example_real"
zs = np.load(ex / "zhu_rest_300targets.npz", allow_pickle=True)
E = zs["E"].astype(np.float64)
sgenes = [str(g) for g in zs["genes"]]
stargets = [str(t) for t in zs["targets"]]
col = np.array([sym2ix[g] for g in sgenes])
A_rest, tnames_rest = C.cond_matrix(X, M, 0)
E_ax = np.zeros((E.shape[0], G))
E_ax[:, col] = E
# locate slice rows in full Rest matrix by target name
ti = {t: i for i, t in enumerate(tnames_rest)}
ridx = np.array([ti[t] for t in stargets])
maxabs = float(np.abs(E_ax - A_rest[ridx]).max())
first300 = bool(np.array_equal(ridx, np.arange(300)) and list(tnames_rest[:300]) == stargets)
ss = np.load(ex / "signatures6.npz", allow_pickle=True)
Wslice = np.stack([ss[f"s{i+1}"].astype(float) for i in range(6)])
sig_maxabs = float(np.abs(C.unit_rows(Wslice) - W0).max())
S0 = E_ax @ W0.T
S1 = E_ax @ W1.T
m0 = C.metrics_from_scores(S0)
m1 = C.metrics_from_scores(S1)
pi_vals = dict(C0_mean=0.1567, C0_between=0.0286, C1_mean=0.3852, C1_between=0.3462)
slice_check = dict(
    source=str(ex / "zhu_rest_300targets.npz"),
    definition="first 300 Rest targets in alphabetical order (targets A1BG..), as built by 64_apt_examples.py; NOT filtered by effect size or QC",
    first_300_alphabetical=first300,
    maxabs_E_vs_full_rest=C.rnd(maxabs, 8),
    maxabs_signatures6_vs_build_sig=C.rnd(sig_maxabs, 8),
    C0=m0, C1=m1,
    pi_hand_values=pi_vals,
    diff_vs_pi=dict(C0_mean=C.rnd(m0["mean15"] - pi_vals["C0_mean"]), C0_between=C.rnd(m0["between12"] - pi_vals["C0_between"]),
                    C1_mean=C.rnd(m1["mean15"] - pi_vals["C1_mean"]), C1_between=C.rnd(m1["between12"] - pi_vals["C1_between"])),
)

res = dict(
    meta=C.meta_block("02_code/scripts/v11/A/01_g0_centering.py",
                      [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                       C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_REPLICATION.parquet",
                       C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet", C.AGE / "CD4_AGE_MODULES_V2.parquet",
                       C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                       ex / "zhu_rest_300targets.npz", ex / "signatures6.npz", C.OUT / "screen_method.json"],
                      SEED, t0, note="A0 G0 recompute"),
    H1=H1, guardrail=guard, slice_check=slice_check, conditions=out,
)
C.save_json(OUT / "screen_v11_A_g0.json", res)
print("H1", H1)
print("guardrail", guard)
print("slice", slice_check["C0"]["mean15"], slice_check["C0"]["between12"], slice_check["C1"]["mean15"], slice_check["C1"]["between12"],
      "first300", first300, "maxabsE", slice_check["maxabs_E_vs_full_rest"], "sig", sig_maxabs)
print("done", time.time() - t0)
