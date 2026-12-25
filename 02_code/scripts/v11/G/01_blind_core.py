"""G (T80): independent re-implementation check (QR/SVD linear algebra; no pinv; self-contained statistics).

Recomputes from the frozen raw inputs: C0/C1 metrics on Zhu 3 conditions, strict module projection P and P_perp via QR
orthonormal bases, G-theory variance components via ANOVA moments, exact 4^4 cohort-centroid enumeration.
Compares with stored v11 outputs (A0, A4, E1, E2): projection max abs diff <= 1e-6, statistics diff <= 0.001,
G-theory diff <= 0.005. NOTE: single-agent execution -> independent code path (not a blind separate agent);
recorded in DEVIATIONS.md.
Output: 04_results/tables/v11/G/screen_v11_G_blind.json
"""
import importlib.util
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
D = ROOT / "01_data" / "derived"
OUT11 = ROOT / "04_results" / "tables" / "v11"
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402

t0 = time.time()
SEED = 20261223
AGE = pb_paths.AGE

z = np.load(D / "arrays.npz", allow_pickle=True)
sym = [str(x) for x in z["sym2"]]
G = len(sym)
spec = importlib.util.spec_from_file_location("v10_74", str(ROOT / "02_code" / "scripts" / "74_loco_modules.py"))
m74 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m74)
sg = m74.build_sig(sym)
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
Wraw = np.stack([np.asarray(sg[k], float) for k in AGE6])
W0 = Wraw / np.linalg.norm(Wraw, axis=1, keepdims=True)
Wc = Wraw - Wraw.mean(1, keepdims=True)
W1 = Wc / np.linalg.norm(Wc, axis=1, keepdims=True)
WITHIN = [(2, 3), (2, 5), (3, 5)]
iu = np.triu_indices(6, 1)
PAIRS = list(zip(iu[0].tolist(), iu[1].tolist()))
BETWEEN = [p for p in PAIRS if p not in WITHIN]

X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
CONDS = ["Rest", "Stim8hr", "Stim48hr"]


def srho(S):
    R = np.apply_along_axis(rankdata, 0, S)
    return np.corrcoef(R.T)


def met(S):
    R = srho(S)
    return dict(mean15=float(R[iu].mean()), within3=float(np.mean([R[i, j] for i, j in WITHIN])),
                between12=float(np.mean([R[i, j] for i, j in BETWEEN])))


def load_cond(ci):
    sel = np.flatnonzero(M["cond_codes"] == ci)
    A = np.asarray(X[sel], dtype=np.float64)
    tn = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
    return A, tn


# ---- V2 module basis via QR (no pinv)
mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
sym2ix = {s: i for i, s in enumerate(sym)}
B = np.zeros((mod.module.nunique(), G))
for r, mn in enumerate(sorted(mod.module.unique())):
    gs = [sym2ix[g] for g in set(mod[mod.module == mn].gene) if g in sym2ix]
    B[r, gs] = 1.0 / np.sqrt(len(gs))
u1 = np.ones(G) / np.sqrt(G)
Bp = B - np.outer(B @ u1, u1)
Q = np.linalg.qr(B.T, mode="reduced")[0]
Qp = np.linalg.qr(Bp.T, mode="reduced")[0]
# projection operator agreement with pinv formula
Ppinv = B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B
Pqr = Q @ Q.T
proj_diff = float(np.abs(Ppinv - Pqr).max())
Pperp_qr = Qp @ Qp.T
idem_perp = float(np.abs(Pperp_qr @ Pperp_qr - Pperp_qr).max())
perp_ones = float(np.abs(Pperp_qr @ np.ones(G)).max())

a0 = json.load(open(OUT11 / "A" / "screen_v11_A_g0.json"))
a4 = json.load(open(OUT11 / "A" / "screen_v11_A_decomp.json"))
e1 = json.load(open(OUT11 / "E" / "screen_v11_E_cohort.json"))
e2 = json.load(open(OUT11 / "E" / "screen_v11_E_gtheory.json"))

out = {"conditions": {}, "diff": {}}
for ci, cn in enumerate(CONDS):
    A, tn = load_cond(ci)
    S0 = A @ W0.T; S1 = A @ W1.T
    m0 = met(S0); m1 = met(S1)
    SL4 = (W1 @ Qp) @ (Qp.T @ A.T)
    mL4 = met(SL4.T)
    SL3 = (W0 @ Q) @ (Q.T @ A.T)
    mL3 = met(SL3.T)
    # projection diff vs pinv on W1
    Wpinv = ((W1 @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B
    Wqr = (W1 @ Q) @ Q.T
    pj = float(np.abs(Wpinv - Wqr).max())
    out["conditions"][cn] = dict(C0=m0, C1=m1, L4_Pperp=mL4, L3_P=mL3, proj_apply_maxabs_qr_vs_pinv=pj)
    # compare to stored
    d0 = max(abs(m0[k] - a0["conditions"][cn]["variants"]["C0"]["metrics"][k]) for k in ["mean15", "within3", "between12"])
    d1 = max(abs(m1[k] - a0["conditions"][cn]["variants"]["C1"]["metrics"][k]) for k in ["mean15", "within3", "between12"])
    d4 = abs(mL4["mean15"] - a4["conditions"][cn]["V2"]["levels"]["L4"]["metrics"]["mean15"])
    out["diff"][cn] = dict(vs_A0_C0=round(d0, 6), vs_A0_C1=round(d1, 6), vs_A4_L4=round(d4, 6),
                           proj_apply_maxabs=round(pj, 12))
    print(cn, "C0", round(m0["mean15"], 4), "C1", round(m1["mean15"], 4), "L4", round(mL4["mean15"], 4), "diffs", out["diff"][cn], flush=True)

# ---- G-theory independent ANOVA moments for C1 Rest
def rank_std(S):
    n = S.shape[0]
    Z = np.empty_like(S, dtype=float)
    sd = np.sqrt((n ** 2 - 1) / 12.0)
    for j in range(S.shape[1]):
        Z[:, j] = (rankdata(S[:, j]) - (n + 1) / 2.0) / sd
    return Z


def mom(Z, sig_of, nc):
    n = Z.shape[0]; S_tot = Z.shape[1]; Cc = len(nc); nc = np.asarray(nc, float)
    ybar_t = Z.mean(1); grand = Z.mean()
    MS_T = S_tot * np.sum((ybar_t - grand) ** 2) / (n - 1)
    SS_TC = 0.0; SS_E = 0.0
    for c in range(Cc):
        cols = [j for j in range(S_tot) if sig_of[j] == c]
        blk = Z[:, cols]; m = blk.mean(1)
        SS_TC += nc[c] * np.sum((m - ybar_t) ** 2)
        SS_E += np.sum((blk - m[:, None]) ** 2)
    MS_TC = SS_TC / (n * (Cc - 1)); MS_E = SS_E / (n * (S_tot - Cc))
    k = (S_tot - np.sum(nc ** 2) / S_tot) / (Cc - 1)
    s2E = MS_E; s2TC = (MS_TC - MS_E) / k
    s2T = MS_T / S_tot - (np.sum(nc ** 2) / S_tot ** 2) * s2TC - s2E / S_tot
    return float(s2T), float(s2TC), float(s2E)


A, tn = load_cond(0)
S1 = A @ W1.T
Z = rank_std(S1)
s2T, s2TC, s2E = mom(Z, [0, 1, 2, 2, 3, 2], [1, 1, 3, 1])
g_stored = e2["conditions"]["Rest"]["C1"]
gd = max(abs(s2T - g_stored["sigma2_T"]), abs(s2TC - g_stored["sigma2_TC"]), abs(s2E - g_stored["sigma2_E"]))
print("G-theory indep", round(s2T, 4), round(s2TC, 4), round(s2E, 4), "stored", g_stored["sigma2_T"], g_stored["sigma2_TC"], g_stored["sigma2_E"], "maxdiff", round(gd, 5), flush=True)

# ---- exact cohort centroid enumeration C1 Rest
R = np.apply_along_axis(rankdata, 0, S1)
R = (R - R.mean(0)) / R.std(0)
cents = np.stack([R[:, [2, 3, 5]].mean(1), R[:, [0]].mean(1), R[:, [1]].mean(1), R[:, [4]].mean(1)], 1)
M4 = np.corrcoef(np.apply_along_axis(rankdata, 0, cents).T)
vals = []
for cs in product(range(4), repeat=4):
    if len(set(cs)) < 2:
        continue
    vals.append(np.mean([M4[cs[a], cs[b]] for a in range(4) for b in range(a + 1, 4) if cs[a] != cs[b]]))
exact_mean = float(np.mean(vals))
stored = e1["conditions"]["Rest"]["C1_Pperp"]["exact_draws"]["mean"]
e1_C1 = e1["conditions"]["Rest"]["C1"]["centroid_mean"]
# compare with stored C1 (non-projected) exact mean
e1_exact_C1 = e1["conditions"]["Rest"]["C1"]["exact_draws"]["mean"]
ediff = abs(exact_mean - e1_exact_C1)
print("cohort exact C1 Rest", round(exact_mean, 4), "stored", e1_exact_C1, "diff", round(ediff, 5), flush=True)

asserts = dict(proj_operator_qr_vs_pinv_le_1e6=bool(proj_diff <= 1e-6),
               perp_idempotency_le_1e6=bool(idem_perp <= 1e-6), perp_annihilates_ones=bool(perp_ones <= 1e-10),
               stats_diff_le_0_001=bool(max(out["diff"][cn]["vs_A0_C0"] for cn in CONDS) <= 0.001 and
                                        max(out["diff"][cn]["vs_A0_C1"] for cn in CONDS) <= 0.001),
               gtheory_diff_le_0_005=bool(gd <= 0.005), cohort_exact_diff_le_0_001=bool(ediff <= 0.001))
res = dict(meta=dict(script="02_code/scripts/v11/99_independent_check.py", git_hash="019d798490f789f2eca6066e8fc2122659b11d02",
                     prereg_sha256="71f54b9a354044192aedf7e56aa9e1e051347f6ed8fd23ebd27406d43f7caf32", seed=SEED,
                     inputs=[dict(path=str(D / "screen_logfc_5116.npy"), size=int((D / "screen_logfc_5116.npy").stat().st_size)),
                             dict(path=str(D / "arrays.npz"), size=int((D / "arrays.npz").stat().st_size))],
                     runtime_s=round(time.time() - t0, 1), definitions_version="v11.0",
                     note="single-agent independent code path (QR/SVD, no pinv for projection); not a blind separate agent"),
           conditions=out["conditions"], diff=out["diff"],
           projection=dict(qr_vs_pinv_operator_maxabs=proj_diff, perp_idempotency=idem_perp, perp_times_ones=perp_ones,
                           rank_Q=int(Q.shape[1]), rank_Qp=int(Qp.shape[1])),
           gtheory_indep=dict(sigma2_T=round(s2T, 4), sigma2_TC=round(s2TC, 4), sigma2_E=round(s2E, 4), maxdiff_vs_E2=round(gd, 5)),
           cohort_exact_C1_Rest=dict(indep=round(exact_mean, 4), stored=e1_exact_C1, diff=round(ediff, 5)),
           assertions=asserts, all_pass=bool(all(asserts.values())))
(OUT11 / "G").mkdir(parents=True, exist_ok=True)
(OUT11 / "G" / "screen_v11_G_blind.json").write_text(json.dumps(res, indent=1))
print("assertions", asserts, "all_pass", res["all_pass"], "done", time.time() - t0)
