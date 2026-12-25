"""A3 (T23): projection null controls (H5) — do signal-free signatures become consistent after V2 module projection?

Three null W_null (6 x 5116), 200 draws each, Zhu 3 conditions, C0 (project then score) and C1 (centre, unit, project).
Output: 04_results/tables/v11/A/screen_v11_A_projnull.json
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
NDRAW = 200
rng = np.random.default_rng(SEED)

sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
u1 = np.ones(G) / np.sqrt(G)
Bv2, mods = C.v2_basis(sym)
# checks
P = C.proj_matrix(Bv2)
P2 = P @ P
Pm = C.proj_matrix(C.perp_basis(Bv2))
Pm2 = Pm @ Pm
checks = dict(P_idempotency_maxabs=float(np.abs(P2 - P).max()), P_perp_idempotency_maxabs=float(np.abs(Pm2 - Pm).max()),
              P_perp_times_1_maxabs=float(np.abs(Pm @ np.ones(G)).max()),
              rank_Bv2=int(np.linalg.matrix_rank(Bv2)), rank_Bperp=int(np.linalg.matrix_rank(C.perp_basis(Bv2))))

X, M = C.load_screen()
Aconds = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    Aconds[cn] = A


def batch_project(Wb, perp=False):
    K = Wb.shape[0]
    flat = Wb.reshape(K * 6, G)
    B = C.perp_basis(Bv2) if perp else Bv2
    return C.strict_proj_apply(B, flat).reshape(K, 6, G)


def summarize(Wb, perp=False):
    """Wb: (K,6,G) already row-normalised (C0 or C1). Returns per-condition metrics arrays."""
    PW = batch_project(Wb, perp=perp)   # (K,6,G)
    K = Wb.shape[0]
    out = {}
    for cn in C.CONDS:
        A = Aconds[cn]
        n = A.shape[0]
        S = (PW.reshape(-1, G) @ A.T).reshape(K, 6, n).transpose(0, 2, 1)   # (K,n,6) via BLAS GEMM
        m15, w3, b12 = [], [], []
        rowcorr = np.zeros((Wb.shape[0], 6))
        for k in range(Wb.shape[0]):
            R = C.rho_mat(S[k])
            m15.append(R[C.IU].mean())
            w3.append(np.mean([R[i, j] for i, j in C.WITHIN_PAIRS]))
            b12.append(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS]))
            for i in range(6):
                rowcorr[k, i] = np.mean([R[i, j] for j in range(6) if j != i])
        m15 = np.array(m15); w3 = np.array(w3); b12 = np.array(b12)
        out[cn] = dict(mean15=dict(mean=float(m15.mean()), sd=float(m15.std()), q05=float(np.quantile(m15, 0.05)), q95=float(np.quantile(m15, 0.95))),
                       within3=dict(mean=float(w3.mean()), sd=float(w3.std())),
                       between12=dict(mean=float(b12.mean()), sd=float(b12.std()), q95=float(np.quantile(b12, 0.95))),
                       per_sig_mean_corr_with_others={k: dict(mean=round(float(rowcorr[:, i].mean()), 4), sd=round(float(rowcorr[:, i].std()), 4))
                                                      for i, k in enumerate(C.AGE6)})
    return out


results = {}
# ---- Null 1: independent gene-label permutation (preserves marginal + sum)
Wp = np.empty((NDRAW, 6, G))
for k in range(NDRAW):
    for i in range(6):
        Wp[k, i] = W0[i][rng.permutation(G)]
res = {}
for lab, Wb in [("C0", Wp), ("C1", C.unit_rows(C.center_rows(Wp.reshape(-1, G))).reshape(NDRAW, 6, G))]:
    res[lab] = summarize(Wb)
results["permutation"] = res
print("perm done", time.time() - t0, flush=True)

# ---- Null 2: i.i.d. Gaussian white noise (unit rows)
Gg = rng.standard_normal((NDRAW, 6, G))
Gn = C.unit_rows(Gg.reshape(-1, G)).reshape(NDRAW, 6, G)
res = {}
for lab, Wb in [("C0", Gn), ("C1", C.unit_rows(C.center_rows(Gn.reshape(-1, G))).reshape(NDRAW, 6, G))]:
    res[lab] = summarize(Wb)
results["gaussian"] = res
print("gauss done", time.time() - t0, flush=True)

# ---- Null 3: sum-preserving Gaussian (keep u1 component of true signature, random orthogonal part with same norm)
# orthogonal part: g - (g.u1)u1, normalise to unit, times ||w_orth||
Worth_norm = np.linalg.norm(W0 - np.outer(W0 @ u1, u1), axis=1)   # (6,)
G3 = rng.standard_normal((NDRAW, 6, G))
G3 = G3 - np.einsum("kig,g->ki", G3, u1)[:, :, None] * u1[None, None, :]
G3 = C.unit_rows(G3.reshape(-1, G)).reshape(NDRAW, 6, G)
par = np.outer(W0 @ u1, u1)   # (6,G)
W3 = par[None] + G3 * Worth_norm[None, :, None]
res = {}
for lab, Wb in [("C0", C.unit_rows(W3.reshape(-1, G)).reshape(NDRAW, 6, G)),
                ("C1", C.unit_rows(C.center_rows(W3.reshape(-1, G))).reshape(NDRAW, 6, G))]:
    res[lab] = summarize(Wb)
results["sum_preserving_gaussian"] = res
print("sumgauss done", time.time() - t0, flush=True)

# ---- H5 verdict per null type using Rest (primary) and mean over 3 conditions
def verdict(c0mean, c1mean):
    if c0mean >= 0.15 and abs(c1mean) <= 0.05:
        return "SUPPORTED"
    if c0mean < 0.05:
        return "NOT SUPPORTED"
    return "PARTIAL"

h5 = {}
for nt in ["permutation", "gaussian", "sum_preserving_gaussian"]:
    per = {}
    for cn in C.CONDS:
        per[cn] = dict(C0_mean=round(results[nt]["C0"][cn]["mean15"]["mean"], 4),
                       C1_mean=round(results[nt]["C1"][cn]["mean15"]["mean"], 4),
                       C0_between=round(results[nt]["C0"][cn]["between12"]["mean"], 4),
                       C1_between=round(results[nt]["C1"][cn]["between12"]["mean"], 4),
                       verdict=verdict(results[nt]["C0"][cn]["mean15"]["mean"], results[nt]["C1"][cn]["mean15"]["mean"]))
    m0 = np.mean([per[cn]["C0_mean"] for cn in C.CONDS])
    m1 = np.mean([per[cn]["C1_mean"] for cn in C.CONDS])
    h5[nt] = dict(per_condition=per, mean_C0=round(float(m0), 4), mean_C1=round(float(m1), 4),
                  verdict_mean3=verdict(m0, m1), verdict_Rest=per["Rest"]["verdict"])

# combined primary (permutation + gaussian)
m0 = np.mean([h5["permutation"]["mean_C0"], h5["gaussian"]["mean_C0"]])
m1 = np.mean([h5["permutation"]["mean_C1"], h5["gaussian"]["mean_C1"]])
h5["combined_perm_gauss"] = dict(mean_C0=round(float(m0), 4), mean_C1=round(float(m1), 4), verdict=verdict(m0, m1))

res_json = dict(meta=C.meta_block("02_code/scripts/v11/A/04_proj_null_controls.py",
                                  [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                                   C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                                   C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                                   C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                                  SEED, t0, note="A3 projection null controls; NDRAW=%d" % NDRAW, ndraw=NDRAW),
                 checks=checks, results=results, H5=h5)
C.save_json(C.OUT11 / "A" / "screen_v11_A_projnull.json", res_json)
print("H5", {k: (v.get("mean_C0"), v.get("mean_C1"), v.get("verdict", v.get("verdict_mean3"))) for k, v in h5.items()})
print("done", time.time() - t0)
