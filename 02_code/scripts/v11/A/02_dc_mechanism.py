"""A1 (T21): global-displacement coupling diagnostics (H2).

Output: 04_results/tables/v11/A/screen_v11_A_mech.json
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
np.random.seed(SEED)

sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
u1 = np.ones(G) / np.sqrt(G)
X, M = C.load_screen()

# ---- weight-level diagnostics
wdiag = {}
for i, k in enumerate(C.AGE6):
    w = W0[i]  # unit norm
    sw = float(w.sum())
    wdiag[k] = dict(sum_w=round(sw, 4), sum_w_sqrtG=round(sw / np.sqrt(G), 4),
                    pos_frac=round(float((w > 0).mean()), 4), neg_frac=round(float((w < 0).mean()), 4),
                    u1_energy=round(sw ** 2 / (G * float(w @ w)), 4),
                    cos_u1=round(sw / np.sqrt(G), 4),
                    sum_w_C1=round(float(W1[i].sum()), 6),
                    n_nonzero=int((w != 0).sum()))
wdiag["GSE78840"] = wdiag["GSE78840"]

conds = {}
H2_pairs = None
for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    print(cn, "loaded", A.shape, round(time.time() - t0, 1), flush=True)
    n = A.shape[0]
    Ac = A - A.mean(0)
    Cmat = (Ac.T @ Ac) / (n - 1)
    rowmean = A.mean(1)
    rownorm = np.linalg.norm(A, axis=1)
    Acn = np.linalg.norm(Ac, axis=1)
    variants = {"C0": A @ W0.T, "C1": A @ W1.T, "C3": (Ac / np.maximum(Acn[:, None], 1e-12)) @ W1.T}
    g_ = A.mean(1); gc_ = g_ - g_.mean()
    beta_ = (gc_ @ A) / max(float(gc_ @ gc_), 1e-30)
    variants["C4a"] = (Ac - np.outer(gc_, beta_)) @ W1.T
    # top-60 eigenpairs only (LAPACK dsyevr subset)
    from scipy.linalg import eigh as sp_eigh
    ev, V = sp_eigh(Cmat, subset_by_index=[G - 60, G - 1])
    ev = ev[::-1]
    V = V[:, ::-1]
    print(cn, "eig done", round(time.time() - t0, 1), flush=True)
    cos_u1 = np.abs(V.T @ u1)
    top20_cos = [round(float(x), 4) for x in cos_u1[:20]]
    u1_energy_top10 = float((cos_u1[:10] ** 2).sum())
    u1_energy_top1 = float(cos_u1[0] ** 2)
    u1_energy_top50 = float((cos_u1[:50] ** 2).sum())
    pc_share = [round(float(x), 4) for x in (ev[:10] / ev.sum())]
    # per signature score correlations with row mean / norm and variance decomposition
    per = {}
    for i, k in enumerate(C.AGE6):
        d = {}
        for v in ["C0", "C1", "C3", "C4a"]:
            S = variants[v][:, i]
            d[f"rho_rowmean_{v}"] = round(float(spearmanr(S, rowmean).statistic), 4)
            d[f"rho_rownorm_{v}"] = round(float(spearmanr(S, rownorm).statistic), 4)
            if v in ("C1", "C3", "C4a"):
                d[f"rho_rowmean_centered_{v}"] = round(float(spearmanr(S, rowmean - rowmean.mean()).statistic), 4)
        # variance decomposition for C0 and C1 weight
        for lab, w in (("C0", W0[i]), ("C1", W1[i])):
            wpar = (w @ u1) * u1
            worth = w - wpar
            tot = float(w @ Cmat @ w)
            vpar = float(wpar @ Cmat @ wpar)
            vorth = float(worth @ Cmat @ worth)
            cross = 2 * float(wpar @ Cmat @ worth)
            proj = V.T @ w
            comp = ev * proj ** 2
            d[f"var_total_{lab}"] = round(tot, 5)
            d[f"var_par_{lab}"] = round(vpar, 5)
            d[f"var_orth_{lab}"] = round(vorth, 5)
            d[f"var_cross_{lab}"] = round(cross, 5)
            d[f"frac_par_{lab}"] = round(vpar / tot, 4) if tot > 0 else None
            d[f"frac_orth_{lab}"] = round(vorth / tot, 4) if tot > 0 else None
            d[f"frac_cross_{lab}"] = round(cross / tot, 4) if tot > 0 else None
            d[f"pc_share_top1_{lab}"] = round(float(comp[:1].sum() / tot), 4) if tot > 0 else None
            d[f"pc_share_top10_{lab}"] = round(float(comp[:10].sum() / tot), 4) if tot > 0 else None
            d[f"pc_share_top50_{lab}"] = round(float(comp[:50].sum() / tot), 4) if tot > 0 else None
        per[k] = d
    # shared-axis weight: mean of W1 rows
    cons_w1 = W1.mean(0)
    cons_w1_unit = cons_w1 / np.linalg.norm(cons_w1)
    pc1_cons = float((V.T @ cons_w1_unit)[0] ** 2)
    # per-signature |rho(S_C0, rowmean)|
    r0 = np.array([abs(per[k]["rho_rowmean_C0"]) for k in C.AGE6])
    r1 = np.array([abs(per[k]["rho_rowmean_C1"]) for k in C.AGE6])
    conds[cn] = dict(n_targets=int(n), eig_top20_abs_cos_u1=top20_cos,
                     u1_energy_top1=round(u1_energy_top1, 4), u1_energy_top10=round(u1_energy_top10, 4),
                     u1_energy_top50=round(u1_energy_top50, 4),
                     pc_variance_share_top10=pc_share,
                     eigen_top10=[round(float(x), 5) for x in ev[:10]], trace=round(float(ev.sum()), 5),
                     consensus_w1_cos2_pc1=round(pc1_cons, 4),
                     per_signature=per,
                     abs_rho_rowmean_C0={k: round(float(x), 4) for k, x in zip(C.AGE6, r0)},
                     abs_rho_rowmean_C1={k: round(float(x), 4) for k, x in zip(C.AGE6, r1)})
    if cn == "Rest":
        sel = r0 >= 0.5
        n_sel = int(sel.sum())
        drop = float(np.mean(r0[sel] - r1[sel])) if n_sel else 0.0
        if n_sel >= 3 and drop >= 0.2:
            h2 = "SUPPORTED"
        elif 1 <= n_sel <= 2:
            h2 = "PARTIAL"
        elif n_sel >= 3 and drop < 0.2:
            # >=3 satisfy but drop insufficient -> not in PARTIAL wording ("恰 1-2 个满足") -> conservative: NOT SUPPORTED per table
            h2 = "NOT SUPPORTED"
        else:
            h2 = "NOT SUPPORTED"
        H2_pairs = dict(n_sig_abs_rho_ge_05=n_sel,
                        selected=[k for k, s in zip(C.AGE6, sel) if s],
                        mean_abs_rho_C0_selected=round(float(r0[sel].mean()), 4) if n_sel else None,
                        mean_abs_rho_C1_selected=round(float(r1[sel].mean()), 4) if n_sel else None,
                        mean_drop_selected=round(drop, 4), verdict=h2)
    print(cn, "top1 cos2", round(u1_energy_top1, 4), "top10", round(u1_energy_top10, 4), "top10 share", pc_share[:3],
          "abs rho rowmean C0", np.round(r0, 3), "C1", np.round(r1, 3), flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/A/02_dc_mechanism.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_REPLICATION.parquet",
                              C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet", C.AGE / "CD4_AGE_MODULES_V2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="A1 DC mechanism"),
           weight_diagnostics=wdiag, conditions=conds, H2=H2_pairs)
C.save_json(C.OUT11 / "A" / "screen_v11_A_mech.json", res)
print("H2", H2_pairs)
print("done", time.time() - t0)
