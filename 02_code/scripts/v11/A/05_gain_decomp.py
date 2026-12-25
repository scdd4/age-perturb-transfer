"""A4 (T24/T25): gain-decomposition ladder L0-L7 (V2, 4 LOCO bases, indep3) + sign-balanced random modules (H6, P2).

Levels:
  L0 raw W (C0); L1 centred W^c (C1); L2 P W; L3 P W^c; L4 P_perp W^c (orthogonal to 1);
  L5 C1 + Haar random zero-mean subspace (dim = rank(B_perp), 200 draws);
  L6 C1 + top-d PCs of response covariance C (d = rank(B_perp));
  L7 C1 + rank-1 leading right singular direction of W^c.
Output: 04_results/tables/v11/A/screen_v11_A_decomp.json
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
NDRAW = 200
rng = np.random.default_rng(SEED)

sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
u1 = np.ones(G) / np.sqrt(G)
b609 = C.load_gse179609(sym)
bases = C.loco_bases(sym)
Bv2 = bases["cohort"]["SoundLife"]
basis_sets = {"V2": Bv2, "indep3": bases["indep3"]}
for c in C.COHORTS:
    basis_sets[f"LOCO_drop_{c}"] = bases["loco"][c]

X, M = C.load_screen()


def haar_zero_mean(d, rng):
    Z = rng.standard_normal((G, d))
    Z -= Z.mean(0, keepdims=True)
    Q, _ = np.linalg.qr(Z)
    # re-centre columns to kill numerical u1 leakage, re-orthonormalise once
    Q -= Q.mean(0, keepdims=True)
    Q, _ = np.linalg.qr(Q)
    return Q


def eval_W(W, A, tnames, cn, anchors):
    S = A @ W.T
    R = C.rho_mat(S)
    m = C.metrics(R)
    sg = C.score_geom(S)
    wg = C.weight_geom(W)
    reg = anchors["reg"]
    ar, na = C.anchor_corr(S, tnames, reg[0])
    a6, a6d, n6 = C.gse179609_anchor(S, tnames, sym2ix, b609)
    return dict(metrics=m, score_geom=sg, weight_geom=wg,
                anchor_reg=None if ar is None else round(ar, 4), anchor_gse179609=round(a6, 4),
                anchor_gse179609_sub={k: round(v, 4) for k, v in a6d.items()})


out = {"levels": ["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7"], "ndraw_L5": NDRAW, "conditions": {}, "bases": {}}
for name, B in basis_sets.items():
    Bp = C.perp_basis(B)
    d = int(np.linalg.matrix_rank(Bp))
    out["bases"][name] = dict(n_modules=int(B.shape[0]), rank_B=int(np.linalg.matrix_rank(B)), rank_Bperp=d)

for ci, cn in enumerate(C.CONDS):
    A, tnames = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    Ac = A - A.mean(0)
    Cmat = (Ac.T @ Ac) / (n - 1)
    ev, V = np.linalg.eigh(Cmat)
    ev = ev[::-1]; V = V[:, ::-1]
    anchors = {"reg": C.anchor_regulator(cn)}
    cond = {}
    for name, B in basis_sets.items():
        Bp = C.perp_basis(B)
        d = out["bases"][name]["rank_Bperp"]
        levels = {}
        levels["L0"] = eval_W(W0, A, tnames, cn, anchors)
        levels["L1"] = eval_W(W1, A, tnames, cn, anchors)
        levels["L2"] = eval_W(C.strict_proj_apply(B, W0), A, tnames, cn, anchors)
        levels["L3"] = eval_W(C.strict_proj_apply(B, W1), A, tnames, cn, anchors)
        W4 = C.strict_proj_apply_perp(B, W1)
        levels["L4"] = eval_W(W4, A, tnames, cn, anchors)
        # L5 random zero-mean subspaces
        m15, w3, b12, neff, ancreg, anc609 = [], [], [], [], [], []
        for k in range(NDRAW):
            Q = haar_zero_mean(d, rng)
            Wk = (W1 @ Q) @ Q.T
            Sk = A @ Wk.T
            Rk = C.rho_mat(Sk)
            m15.append(Rk[C.IU].mean())
            w3.append(np.mean([Rk[i, j] for i, j in C.WITHIN_PAIRS]))
            b12.append(np.mean([Rk[i, j] for i, j in C.BETWEEN_PAIRS]))
            neff.append(C.neff_from_corr(Rk)[0])
            if k % 5 == 0:
                ar, _ = C.anchor_corr(Sk, tnames, anchors["reg"][0])
                a6, _, _ = C.gse179609_anchor(Sk, tnames, sym2ix, b609)
                ancreg.append(ar); anc609.append(a6)
        m15 = np.array(m15); w3 = np.array(w3); b12 = np.array(b12)
        obs = levels["L4"]["metrics"]["mean15"]
        levels["L5"] = dict(metrics=dict(mean15=round(float(m15.mean()), 4), within3=round(float(w3.mean()), 4), between12=round(float(b12.mean()), 4),
                                         mean15_sd=round(float(m15.std()), 4), mean15_q95=round(float(np.quantile(m15, 0.95)), 4),
                                         within3_sd=round(float(w3.std()), 4), between12_sd=round(float(b12.std()), 4),
                                         between12_q95=round(float(np.quantile(b12, 0.95)), 4)),
                              p_vs_L4=round(float((1 + (m15 >= obs).sum()) / (NDRAW + 1)), 4),
                              neff_mean=round(float(np.mean(neff)), 3),
                              anchor_reg_mean=None if not ancreg else round(float(np.mean(ancreg)), 4),
                              anchor_gse179609_mean=None if not anc609 else round(float(np.mean(anc609)), 4))
        # L6 top-d PCs of C
        Vd = V[:, :d]
        W6 = (W1 @ Vd) @ Vd.T
        levels["L6"] = eval_W(W6, A, tnames, cn, anchors)
        # L7 rank-1 right singular direction of W1
        _, s_, Vt = np.linalg.svd(W1, full_matrices=False)
        v1 = Vt[0]
        W7 = np.outer(W1 @ v1, v1)
        levels["L7"] = eval_W(W7, A, tnames, cn, anchors)
        # gains
        g = dict(
            delta_DC=round(levels["L1"]["metrics"]["mean15"] - levels["L0"]["metrics"]["mean15"], 4),
            delta_comp=round(levels["L5"]["metrics"]["mean15"] - levels["L1"]["metrics"]["mean15"], 4),
            delta_mod_spec_L4_minus_L5=round(levels["L4"]["metrics"]["mean15"] - levels["L5"]["metrics"]["mean15"], 4),
            delta_mod_spec_L3_minus_L5=round(levels["L3"]["metrics"]["mean15"] - levels["L5"]["metrics"]["mean15"], 4),
            L4_minus_L1=round(levels["L4"]["metrics"]["mean15"] - levels["L1"]["metrics"]["mean15"], 4),
            between_delta_DC=round(levels["L1"]["metrics"]["between12"] - levels["L0"]["metrics"]["between12"], 4),
            between_delta_comp=round(levels["L5"]["metrics"]["between12"] - levels["L1"]["metrics"]["between12"], 4),
            between_delta_mod_spec=round(levels["L4"]["metrics"]["between12"] - levels["L5"]["metrics"]["between12"], 4),
        )
        cond[name] = dict(levels=levels, gains=g)
        print(cn, name, "L0", levels["L0"]["metrics"]["mean15"], "L1", levels["L1"]["metrics"]["mean15"],
              "L2", levels["L2"]["metrics"]["mean15"], "L3", levels["L3"]["metrics"]["mean15"],
              "L4", levels["L4"]["metrics"]["mean15"], "L5", levels["L5"]["metrics"]["mean15"],
              "L6", levels["L6"]["metrics"]["mean15"], "L7", levels["L7"]["metrics"]["mean15"],
              "dmod", g["delta_mod_spec_L4_minus_L5"], "p", levels["L5"]["p_vs_L4"], flush=True)

    # ---- T25 sign-balanced random modules (matched size + expression mean x SD strata)
    ctrl = z["ctrl"]
    Gm = ctrl.mean(1); Gs = ctrl.std(1)
    dec = lambda v: np.argsort(np.argsort(v)) * 6 // len(v)
    ids = dec(Gm) * 6 + dec(Gs)
    groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]
    sizes = [int(np.sum(Bv2[i] != 0)) for i in range(Bv2.shape[0])]
    # pool of genes per stratum for sampling without replacement
    r_bal, r_unc = [], []
    m15_bal, m15_unc = [], []
    for k in range(NDRAW):
        rows_c, rows_u = [], []
        for sz in sizes:
            pick = []
            # stratified sample: allocate proportional to stratum size then fill
            alloc = np.floor(sz * np.array([len(g) for g in groups]) / G).astype(int)
            rem = sz - alloc.sum()
            if rem > 0:
                w = np.array([len(g) for g in groups]) / G * sz - alloc
                alloc[np.argsort(-w)[:rem]] += 1
            for g, a in zip(groups, alloc):
                if a > 0:
                    pick.append(rng.choice(g, size=min(a, len(g)), replace=False))
            idx = np.concatenate(pick)
            v = np.zeros(G); v[idx] = 1.0
            rows_u.append(v / np.sqrt(len(idx)))
            vc = v - v.mean(); vc /= np.linalg.norm(vc)
            rows_c.append(vc)
        Bu = np.stack(rows_u); Bc = np.stack(rows_c)
        # centred random modules, strict projection on W1
        Wb = C.strict_proj_apply(Bc, W1)
        Rb = C.rho_mat(A @ Wb.T)
        m15_bal.append(Rb[C.IU].mean())
        # uncentred random modules (legacy, frame projection on raw W0)
        Wu = C.strict_proj_apply(Bu, W0)
        Ru = C.rho_mat(A @ Wu.T)
        m15_unc.append(Ru[C.IU].mean())
    m15_bal = np.array(m15_bal); m15_unc = np.array(m15_unc)
    cond["T25_random_modules"] = dict(
        centred_on_C1=dict(mean=round(float(m15_bal.mean()), 4), sd=round(float(m15_bal.std()), 4),
                           q95=round(float(np.quantile(m15_bal, 0.95)), 4),
                           p_vs_L4=round(float((1 + (m15_bal >= cond["V2"]["levels"]["L4"]["metrics"]["mean15"]).sum()) / (NDRAW + 1)), 4)),
        uncentred_on_C0=dict(mean=round(float(m15_unc.mean()), 4), sd=round(float(m15_unc.std()), 4),
                             q95=round(float(np.quantile(m15_unc, 0.95)), 4)))
    print(cn, "T25 centred", cond["T25_random_modules"]["centred_on_C1"], "uncentred", cond["T25_random_modules"]["uncentred_on_C0"], flush=True)
    out["conditions"][cn] = cond

# ---- H6 verdict (V2 basis, C1: L4 - L5), per condition + mean
h6 = {}
for cn in C.CONDS:
    g = out["conditions"][cn]["V2"]["gains"]["delta_mod_spec_L4_minus_L5"]
    h6[cn] = dict(L4_minus_L5=g, verdict=("SUPPORTED" if g <= 0.18 else ("PARTIAL" if g <= 0.27 else "NOT SUPPORTED")))
mean_g = float(np.mean([h6[cn]["L4_minus_L5"] for cn in C.CONDS]))
out["H6"] = dict(per_condition=h6, mean_L4_minus_L5=round(mean_g, 4),
                 verdict=("SUPPORTED" if mean_g <= 0.18 else ("PARTIAL" if mean_g <= 0.27 else "NOT SUPPORTED")))
out["P1_point_C1"] = {cn: out["conditions"][cn]["V2"]["levels"]["L1"]["metrics"] for cn in C.CONDS}
out["P2_point"] = {cn: dict(L4=out["conditions"][cn]["V2"]["levels"]["L4"]["metrics"]["mean15"],
                            L5_mean=out["conditions"][cn]["V2"]["levels"]["L5"]["metrics"]["mean15"],
                            L4_minus_L5=out["conditions"][cn]["V2"]["gains"]["delta_mod_spec_L4_minus_L5"]) for cn in C.CONDS}

res = dict(meta=C.meta_block("02_code/scripts/v11/A/05_gain_decomp.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv",
                              C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz", C.EXT / "gse179609" / "cd4_meta_clean.tsv"],
                             SEED, t0, note="A4 gain decomposition ladder; NDRAW=%d" % NDRAW),
           **out)
C.save_json(C.OUT11 / "A" / "screen_v11_A_decomp.json", res)
print("H6", out["H6"])
print("done", time.time() - t0)
