#!/usr/bin/env python3
"""V14-1: PerturbGLS vs 14+ comprehensive baselines (incl. IVW, Seurat AddModuleScore, Sparse Top-500).

Evaluates strictly zero-leakage performance across:
  1) Continuous K=2..10 phase diagram on Zhu 2026 (Rest/Stim8hr/Stim48hr, up to 100 splits per K)
  2) 11-fold LOCO (W_mix) & 8-fold LOCO (W_unif) on Zhu 2026 and Song 2025 (5,083 targets)
  3) Unfiltered 5-cohort CD8+ (incl. noisy Kasela_CD8!) on McCutcheon 2023 CD8+ CRISPRi, Zhu, Song
  4) External biological gold standards: Suite 4 (30g), Arce 2025 (108g), Reactome TCR (65g) & PD-1 (20g)
     under 25-bin dual (expr x ||a_t||_2) stratified permutation + 4 positive-control retention
  5) Unsupervised PerturbGLS latent loading theta_hat vs independent donor-level r_half correlation

Output: 04_results/tables/v14/v14_1_perturbgls_benchmark.json
"""
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG

OUT_DIR = ROOT / "04_results/tables/v14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v14_1_perturbgls_benchmark.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
GMT_DIR = Path("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS")
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
SEED = 20261225
NPERM = 1000


def read_gmt(fn):
    out = {}
    p = GMT_DIR / fn
    if not p.exists():
        # fallback search
        cand = list((ROOT / "01_data").rglob(fn))
        if not cand:
            return out
        p = cand[0]
    for line in open(p, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = [g.strip() for g in fs[2:] if g.strip()]
    return out


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def unit_rows(W):
    nrm = np.linalg.norm(W, axis=1, keepdims=True)
    return W / np.maximum(nrm, 1e-12)


def sparse_top_k(W0, k=500):
    W_sp = np.zeros_like(W0)
    for i in range(W0.shape[0]):
        idx = np.argpartition(np.abs(W0[i]), -k)[-k:]
        W_sp[i, idx] = W0[i, idx]
    Wc = W_sp - W_sp.mean(axis=1, keepdims=True)
    return unit_rows(Wc)


def seurat_ctrl_bin_matrix(A, expr_axis, n_bins=25):
    """Seurat AddModuleScore style: subtract per-target mean within each baseline-expression bin."""
    bins = pd.qcut(pd.Series(expr_axis).rank(method="first"), n_bins, labels=False).to_numpy()
    A_out = A.copy()
    for b in range(n_bins):
        m = bins == b
        if np.any(m):
            A_out[:, m] -= A[:, m].mean(axis=1, keepdims=True)
    return A_out


def rank_rows(A):
    return np.apply_along_axis(rankdata, 1, A)


def make_soft_multi_cons(W1_tr):
    """Multi-cohort soft shrinkage (alpha=0.5 toward training multi-cohort SVD subspace) consensus."""
    U, s, Vt = np.linalg.svd(W1_tr, full_matrices=False)
    r = min(max(1, W1_tr.shape[0] - 1), 3)
    B = Vt[:r]
    P_W = (W1_tr @ B.T) @ B
    W_s = 0.5 * W1_tr + 0.5 * P_W
    W_s = W_s - W_s.mean(axis=1, keepdims=True)
    W_s = unit_rows(W_s)
    w = W_s.mean(axis=0)
    w = w - w.mean()
    return w / max(np.linalg.norm(w), 1e-12)


def make_ridge_tail_cons(W1_tr):
    """Euclidean Ridge_tail SVD consensus fitted strictly on W1_tr."""
    U, s, Vt = np.linalg.svd(W1_tr, full_matrices=False)
    K = W1_tr.shape[0]
    sig2 = float(s[-1] ** 2) if K >= 2 else 0.0
    if K >= 3:
        r = K - 1
        lam = np.maximum(0.0, 1.0 - sig2 / np.maximum(s[:r] ** 2, 1e-12))
    else:
        r = 1
        lam = np.array([max(0.0, 1.0 - sig2 / max(s[0] ** 2, 1e-12))])
    if np.all(lam <= 1e-8):
        w = W1_tr.mean(0)
    else:
        W_r = (U[:, :r] * (s[:r] * lam)) @ Vt[:r]
        W_r = W_r - W_r.mean(axis=1, keepdims=True)
        W_r = unit_rows(W_r)
        w = W_r.mean(0)
    w = w - w.mean()
    return w / max(np.linalg.norm(w), 1e-12)


def precompute_screen_views(A, expr_axis):
    """Precompute operator-transformed matrices & C covariance for a screen A."""
    At = PG.row_center_matrix(A)
    C_raw, C_reg = PG.compute_response_cov(A, eps=1e-4)
    A_col = A - A.mean(axis=0, keepdims=True)
    A_rowz = At / np.maximum(At.std(axis=1, keepdims=True), 1e-12)
    A_cos = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    A_seu = seurat_ctrl_bin_matrix(A, expr_axis, n_bins=25)
    # PC1-3 removed from column-centered A (exact top-3 Lanczos SVD -> 500x faster than full SVD!)
    k_sv = min(3, min(A_col.shape) - 1)
    U, s, Vt = svds(A_col, k=k_sv, random_state=SEED)
    A_pc3 = A_col - (U * s) @ Vt
    A_rk = rank_rows(A)
    return {
        "A": A, "At": At, "C_raw": C_raw, "C_reg": C_reg,
        "A_col": A_col, "A_rowz": A_rowz, "A_cos": A_cos,
        "A_seu": A_seu, "A_pc3": A_pc3, "A_rk": A_rk,
    }


def precompute_cohort_pack(views, W0_full, W1_full, Wsp_full, P_v2):
    """Precompute per-cohort n x K score matrices and K x K C-Gram for exact 50x speedup."""
    A = views["A"]; At = views["At"]; C_reg = views["C_reg"]
    K = W0_full.shape[0]
    S_b0 = np.column_stack([zscore(A @ W0_full[k]) for k in range(K)])
    S_b1 = np.column_stack([zscore(views["A_col"] @ W0_full[k]) for k in range(K)])
    S_b2 = np.column_stack([zscore(views["A_cos"] @ W0_full[k]) for k in range(K)])
    S_b3 = np.column_stack([zscore(At @ W1_full[k]) for k in range(K)])
    S_b5 = np.column_stack([zscore(views["A_rowz"] @ W1_full[k]) for k in range(K)])
    S_pc3 = np.column_stack([zscore(views["A_pc3"] @ W0_full[k]) for k in range(K)])
    S_seu = np.column_stack([zscore(views["A_seu"] @ W1_full[k]) for k in range(K)])
    rk_cols = []
    for k in range(K):
        rk_w = rankdata(W1_full[k]); rk_w = rk_w - rk_w.mean()
        rk_cols.append(zscore(views["A_rk"] @ rk_w))
    S_rk = np.column_stack(rk_cols)

    # Raw At @ W1 (for IVW, Soft_Multi, Ridge_tail), Sparse, M5
    S_at_w1 = At @ W1_full.T  # n x K
    S_sp = At @ Wsp_full.T
    W_m5 = W1_full @ P_v2
    W_m5 = unit_rows(W_m5 - W_m5.mean(axis=1, keepdims=True))
    S_m5 = At @ W_m5.T

    # C-metric unit-norm W1 and full K x K Gram matrix
    CW1 = C_reg @ W1_full.T  # p x K
    cnorms = np.sqrt(np.maximum(np.sum(W1_full.T * CW1, axis=0), 1e-12))
    W_c = W1_full / cnorms[:, None]
    G_full = (W_c @ C_reg) @ W_c.T
    G_full = 0.5 * (G_full + G_full.T)
    np.fill_diagonal(G_full, 1.0)
    S_c = S_at_w1 / cnorms[None, :]  # exact At @ W_c.T

    # Euclidean Gram for fast Soft_Multi / Ridge_tail
    E_full = W1_full @ W1_full.T
    return {
        "S_b0": S_b0, "S_b1": S_b1, "S_b2": S_b2, "S_b3": S_b3, "S_b5": S_b5,
        "S_pc3": S_pc3, "S_seu": S_seu, "S_rk": S_rk,
        "S_at_w1": S_at_w1, "S_sp": S_sp, "S_m5": S_m5,
        "S_c": S_c, "G_full": G_full, "E_full": E_full, "W1_full": W1_full, "W_c": W_c,
    }


def score_from_pack(pack, tr, n_donors_full):
    """Exact fast scoring for all 18 methods strictly from training indices `tr`."""
    idx = np.asarray(tr, dtype=int)
    K = len(idx)
    n_arr = np.asarray([n_donors_full[i] for i in idx], dtype=np.float64)
    wt_sq = np.sqrt(np.maximum(n_arr, 1.0)); wt_sq /= wt_sq.sum()
    wt_n = np.maximum(n_arr, 1.0); wt_n /= wt_n.sum()

    # Exact Soft_Multi and Ridge_tail via K x K Euclidean Gram E_tr = W1_tr W1_tr^T
    E_tr = pack["E_full"][np.ix_(idx, idx)]
    ev, U = np.linalg.eigh(E_tr)
    ord_e = np.argsort(ev)[::-1]
    ev = np.maximum(ev[ord_e], 0.0); U = U[:, ord_e]
    s = np.sqrt(ev)

    # Soft_Multi: W_s = 0.5*W1_tr + 0.5*(U[:, :r] @ U[:, :r].T @ W1_tr), row-normalized in Euclidean norm
    r_soft = min(max(1, K - 1), 3)
    M_soft = 0.5 * np.eye(K) + 0.5 * (U[:, :r_soft] @ U[:, :r_soft].T)  # W_s = M_soft @ W1_tr
    nrm_soft = np.sqrt(np.maximum(np.diag(M_soft @ E_tr @ M_soft.T), 1e-12))
    c_soft = (M_soft / nrm_soft[:, None]).mean(axis=0)  # length-K coef over W1_tr

    # Ridge_tail: W_r = ((U[:, :r] * lam) @ U[:, :r].T) @ W1_tr
    sig2 = float(ev[-1]) if K >= 2 else 0.0
    r_rdg = max(1, K - 1)
    lam = np.maximum(0.0, 1.0 - sig2 / np.maximum(ev[:r_rdg], 1e-12))
    if np.all(lam <= 1e-8):
        c_rdg = np.ones(K) / K
    else:
        M_rdg = (U[:, :r_rdg] * lam[None, :]) @ U[:, :r_rdg].T
        nrm_rdg = np.sqrt(np.maximum(np.diag(M_rdg @ E_tr @ M_rdg.T), 1e-12))
        c_rdg = (M_rdg / nrm_rdg[:, None]).mean(axis=0)

    # PerturbGLS purely from K x K training C-Gram G_tr!
    G_tr = pack["G_full"][np.ix_(idx, idx)]
    theta, psi = PG.minres_single_factor(G_tr)
    if K <= 2:
        al_cl = np.ones(K) / K
        al_fa = np.ones(K) / K
        al_cv = np.ones(K) / K
    else:
        al_cl = PG.weights_from_theta_psi(theta, psi, gamma=1.0 / (K - 1.0))
        al_fa = PG.weights_from_theta_psi(theta, psi, gamma=0.5 / max(K - 2.0, 0.5))
        best_g, _ = PG.select_gamma_loocv_gram(G_tr)
        al_cv = PG.weights_from_theta_psi(theta, psi, gamma=best_g)

    # PerturbGLS_Soft: exact match to PG.fit_perturbgls(..., mode="soft", soft_shrink=0.35)
    ev_c, Qc = np.linalg.eigh(G_tr)
    v1 = Qc[:, -1].copy()
    if float(np.dot(v1, al_cl)) < 0:
        v1 = -v1
    v1 = np.maximum(v1, 0.0)
    if v1.sum() > 1e-12:
        v1 = v1 / v1.sum()
        c_pgsoft = 0.65 * al_cl + 0.35 * v1
    else:
        c_pgsoft = al_cl

    S_at = pack["S_at_w1"][:, idx]
    S_c = pack["S_c"][:, idx]
    return {
        "B0_Raw_C0": pack["S_b0"][:, idx].mean(axis=1),
        "B1_Systema_ColCenter": pack["S_b1"][:, idx].mean(axis=1),
        "B2_Cosine_Uncentered": pack["S_b2"][:, idx].mean(axis=1),
        "B3_C1_Equal": pack["S_b3"][:, idx].mean(axis=1),
        "B5_RowZ_Pearson": pack["S_b5"][:, idx].mean(axis=1),
        "B6b_PC1_3_Removed": pack["S_pc3"][:, idx].mean(axis=1),
        "B7_Rank_Spearman_CMap": pack["S_rk"][:, idx].mean(axis=1),
        "B9_IVW_sqrtN": S_at @ wt_sq,
        "B9b_IVW_N": S_at @ wt_n,
        "B10_Seurat_CtrlBin": pack["S_seu"][:, idx].mean(axis=1),
        "B11_Sparse_Top500": pack["S_sp"][:, idx].mean(axis=1),
        "M5_V2_HardProj": pack["S_m5"][:, idx].mean(axis=1),
        "Soft_Multi": S_at @ c_soft,
        "Ridge_tail": S_at @ c_rdg,
        "PerturbGLS_Closed": S_c @ al_cl,
        "PerturbGLS_FA": S_c @ al_fa,
        "PerturbGLS_CV": S_c @ al_cv,
        "PerturbGLS_Soft": S_c @ c_pgsoft,
    }


def score_methods_on_train(views, W0_tr, W1_tr, n_donors_tr, P_v2, W_sp_tr):
    """Compute target score vectors for all 17 methods strictly from training cohorts."""
    A = views["A"]; At = views["At"]; C_reg = views["C_reg"]
    K = W0_tr.shape[0]
    w0_eq = W0_tr.mean(0)
    w1_eq = W1_tr.mean(0); w1_eq = (w1_eq - w1_eq.mean())
    w1_eq /= max(np.linalg.norm(w1_eq), 1e-12)

    # IVW weights (sqrt(N) and N)
    n_arr = np.asarray(n_donors_tr, dtype=np.float64)
    wt_sq = np.sqrt(np.maximum(n_arr, 1.0)); wt_sq /= wt_sq.sum()
    wt_n = np.maximum(n_arr, 1.0); wt_n /= wt_n.sum()
    w_ivw_sq = wt_sq @ W1_tr; w_ivw_sq -= w_ivw_sq.mean()
    w_ivw_n = wt_n @ W1_tr; w_ivw_n -= w_ivw_n.mean()

    # Sparse top-500 consensus
    w_sp = W_sp_tr.mean(0); w_sp -= w_sp.mean()

    # M5 V2 hard projection
    W_m5 = (W1_tr @ P_v2)
    W_m5 = unit_rows(W_m5 - W_m5.mean(1, keepdims=True))
    w_m5 = W_m5.mean(0)

    # Soft_Multi & Ridge_tail
    w_soft = make_soft_multi_cons(W1_tr)
    w_ridge = make_ridge_tail_cons(W1_tr)

    # PerturbGLS variants (strictly from W1_tr and unlabeled C_reg!)
    pg_closed = PG.fit_perturbgls(W1_tr, C_reg, mode="closed")
    pg_fa = PG.fit_perturbgls(W1_tr, C_reg, mode="fa")
    pg_cv = PG.fit_perturbgls(W1_tr, C_reg, mode="cv")
    pg_soft = PG.fit_perturbgls(W1_tr, C_reg, mode="soft", soft_shrink=0.35)

    # CMap rank Spearman consensus: average z-scored Spearman(a_t, w_k)
    S_rk = np.zeros(A.shape[0], dtype=np.float64)
    for k in range(K):
        rk_w = rankdata(W1_tr[k])
        rk_w = rk_w - rk_w.mean()
        S_rk += zscore(views["A_rk"] @ rk_w)
    S_rk /= K

    # B0/B1/B3/B5 consensus by average z-scored score (consistent with v12/v13)
    s_b0 = np.mean([zscore(A @ W0_tr[k]) for k in range(K)], axis=0)
    s_b1 = np.mean([zscore(views["A_col"] @ W0_tr[k]) for k in range(K)], axis=0)
    s_b2 = np.mean([zscore(views["A_cos"] @ W0_tr[k]) for k in range(K)], axis=0)
    s_b3 = np.mean([zscore(At @ W1_tr[k]) for k in range(K)], axis=0)
    s_b5 = np.mean([zscore(views["A_rowz"] @ W1_tr[k]) for k in range(K)], axis=0)
    s_pc3 = np.mean([zscore(views["A_pc3"] @ W0_tr[k]) for k in range(K)], axis=0)
    s_seu = np.mean([zscore(views["A_seu"] @ W1_tr[k]) for k in range(K)], axis=0)

    scores = {
        "B0_Raw_C0": s_b0,
        "B1_Systema_ColCenter": s_b1,
        "B2_Cosine_Uncentered": s_b2,
        "B3_C1_Equal": s_b3,
        "B5_RowZ_Pearson": s_b5,
        "B6b_PC1_3_Removed": s_pc3,
        "B7_Rank_Spearman_CMap": S_rk,
        "B9_IVW_sqrtN": At @ w_ivw_sq,
        "B9b_IVW_N": At @ w_ivw_n,
        "B10_Seurat_CtrlBin": s_seu,
        "B11_Sparse_Top500": At @ w_sp,
        "M5_V2_HardProj": At @ w_m5,
        "Soft_Multi": At @ w_soft,
        "Ridge_tail": At @ w_ridge,
        "PerturbGLS_Closed": At @ pg_closed["w_C"],
        "PerturbGLS_FA": At @ pg_fa["w_C"],
        "PerturbGLS_CV": At @ pg_cv["w_C"],
        "PerturbGLS_Soft": At @ pg_soft["w_C"],
    }
    return scores, {"closed": pg_closed, "fa": pg_fa, "cv": pg_cv, "soft": pg_soft}


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return float((ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k)))


def stratified_draws(strata, y, rng, nperm):
    uniq = np.unique(strata)
    bins = {u: np.flatnonzero(strata == u) for u in uniq}
    k_bin = {u: int(np.sum((strata == u) & (y == 1))) for u in uniq}
    n = len(y)
    draws = []
    for _ in range(nperm):
        samp = np.concatenate([rng.choice(bins[u], size=k_bin[u], replace=False)
                               for u in uniq if k_bin[u] > 0])
        yb = np.zeros(n, dtype=int); yb[samp] = 1
        draws.append(yb)
    return draws


def eval_gold_vec(vec, y, mode, draws_dual, Xd_l2):
    stat = -vec if mode == "neg" else (np.abs(vec) if mode == "abs" else vec)
    r = rankdata(stat)
    auc = auc_rank(r, y)
    p_du = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws_dual])) / (1 + len(draws_dual)))
    resid_l2 = r - Xd_l2 @ np.linalg.lstsq(Xd_l2, r, rcond=None)[0]
    auc_l2 = float(roc_auc_score(y, resid_l2))
    return {"auroc": round(auc, 4), "perm_p_dual": round(p_du, 5), "auroc_partial_l2": round(auc_l2, 4)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, aud12 = V.load_v12()
    man12 = json.loads((ROOT / "04_results/tables/v12/FROZEN_v12_cohorts_manifest.json").read_text())
    sym2, z_arr = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G = len(sym2)

    # Donor counts & independent r_half for the 11 mix cohorts and 8 unif cohorts
    nd_map = {"Zhu_OneK1K": 981, "GSE78840": 200, "GSE78840_unif": 200, "SoundLife": 211, "CIMA_CD4": 421}
    rhalf_map = {}
    for c in man12["cohorts"]:
        cid = c["cohort_id"]
        if c.get("n_donors") is not None:
            nd_map[cid] = int(c["n_donors"])
    for cid, info in aud12["cohorts"].items():
        if info.get("n_donors") is not None:
            nd_map[cid] = int(info["n_donors"])
        rh = info.get("r_donor_half")
        if isinstance(rh, dict) and rh.get("spearman_mean") is not None:
            rhalf_map[cid] = float(rh["spearman_mean"])
    # Map mix names explicitly
    mix_order = aud12["mix_order"]; K11 = len(mix_order)
    unif_order = aud12["unif_order"]; K8 = len(unif_order)
    nd_11 = [nd_map[c] for c in mix_order]
    nd_8 = [nd_map[c] for c in unif_order]

    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    W0_8, W1_8, _, _ = V.get_weights(z12, "unif")
    Wsp_11 = sparse_top_k(W0_11, 500)
    Wsp_8 = sparse_top_k(W0_8, 500)

    # V2 zero-mean projector P_perp
    B_v2, _ = V.C.v2_basis(sym2)
    P_v2 = V.C.proj_matrix(V.C.perp_basis(B_v2))

    # Baseline expression axis for Seurat AddModuleScore & dual-stratified permutation
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    # External gold gene sets
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())
    # Arce 2025 Nature 108 hits (exact same source as V13-3)
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", []))
    pd1_genes = set(react.get("PD-1 Signaling", []))
    assert len(tcr_genes) > 50 and len(pd1_genes) > 15 and len(arce_genes) > 100, \
        f"Gold set load failed: arce={len(arce_genes)}, tcr={len(tcr_genes)}, pd1={len(pd1_genes)}"

    # Load positive control programs
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w

    X, M = V.C.load_screen()

    out = {
        "meta": {"seed": SEED, "nperm": NPERM, "mix_order": mix_order, "mix_donors": nd_11,
                 "unif_order": unif_order, "unif_donors": nd_8},
        "unsupervised_weights_11cohorts": {},
        "theta_vs_rhalf_audit": {},
        "continuous_K_phase_diagram": {},
        "loco_zhu": {"mix": {}, "unif": {}},
        "loco_song2025": {"mix": {}, "unif": {}},
        "cd8_unfiltered_5cohorts": {},
        "external_gold_11cohorts": {},
        "posctrl_retention": {},
    }

    # Precompute Zhu views for 3 conditions
    zhu_views = {}
    zhu_tn = {}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        zhu_views[cn] = precompute_screen_views(A, expr_axis)
        zhu_tn[cn] = tn

    # ========================================================== 1) Unsupervised weights & theta vs r_half
    print("=== 1) Unsupervised PerturbGLS loadings & theta vs r_half ===", flush=True)
    for cn in V.C.CONDS:
        vw = zhu_views[cn]
        fit_cl = PG.fit_perturbgls(W1_11, vw["C_reg"], mode="closed")
        fit_fa = PG.fit_perturbgls(W1_11, vw["C_reg"], mode="fa")
        fit_cv = PG.fit_perturbgls(W1_11, vw["C_reg"], mode="cv")
        out["unsupervised_weights_11cohorts"][cn] = {
            "cohorts": mix_order,
            "theta_minres": [round(float(x), 4) for x in fit_cl["theta"]],
            "psi_minres": [round(float(x), 4) for x in fit_cl["psi"]],
            "alpha_closed": [round(float(x), 4) for x in fit_cl["alpha"]],
            "alpha_fa": [round(float(x), 4) for x in fit_fa["alpha"]],
            "alpha_cv": [round(float(x), 4) for x in fit_cv["alpha"]],
            "gamma_cv": float(fit_cv["gamma"]),
        }
    # Correlate mean3 theta across the cohorts with known donor r_half
    mean_th = np.mean([out["unsupervised_weights_11cohorts"][cn]["theta_minres"] for cn in V.C.CONDS], axis=0)
    mean_al_cl = np.mean([out["unsupervised_weights_11cohorts"][cn]["alpha_closed"] for cn in V.C.CONDS], axis=0)
    mean_al_fa = np.mean([out["unsupervised_weights_11cohorts"][cn]["alpha_fa"] for cn in V.C.CONDS], axis=0)
    pairs_rh = []
    for i, cid in enumerate(mix_order):
        rh = rhalf_map.get(cid, rhalf_map.get(cid + "_unif"))
        if rh is not None:
            pairs_rh.append((cid, float(mean_th[i]), float(mean_al_fa[i]), float(rh)))
    r_sp, p_sp = spearmanr([x[1] for x in pairs_rh], [x[3] for x in pairs_rh])
    out["theta_vs_rhalf_audit"] = {
        "n_cohorts_with_rhalf": len(pairs_rh),
        "spearman_theta_vs_rhalf": round(float(r_sp), 4),
        "p_value": round(float(p_sp), 5),
        "per_cohort": {cid: {"theta_mean3": round(float(mean_th[i]), 4),
                             "alpha_closed_mean3": round(float(mean_al_cl[i]), 4),
                             "alpha_fa_mean3": round(float(mean_al_fa[i]), 4),
                             "r_half": rhalf_map.get(cid, rhalf_map.get(cid + "_unif"))}
                       for i, cid in enumerate(mix_order)},
    }
    print(f"  Unsupervised theta vs r_half (n={len(pairs_rh)}): Spearman={r_sp:.4f} (p={p_sp:.4f})", flush=True)
    for cid, d in out["theta_vs_rhalf_audit"]["per_cohort"].items():
        print(f"    {cid:12s}: theta={d['theta_mean3']:.3f} alpha_cl={d['alpha_closed_mean3']:.3f} alpha_fa={d['alpha_fa_mean3']:.3f} r_half={d['r_half']}", flush=True)

    # ========================================================== 2) Continuous K=2..10 phase diagram (Zhu 3 conds)
    print("=== 2) Continuous K=2..10 phase diagram across 18 methods ===", flush=True)
    # Pre-draw identical splits for K=2..10 so every method & condition shares splits cleanly
    splits_by_K = {}
    for K in range(2, 11):
        all_c = list(itertools.combinations(range(K11), K))
        if len(all_c) <= 100:
            splits_by_K[K] = [list(c) for c in all_c]
        else:
            sel = rng.choice(len(all_c), size=100, replace=False)
            splits_by_K[K] = [list(all_c[int(i)]) for i in sorted(sel)]

    METH_NAMES = None
    zhu_packs_11 = {}
    for cn in V.C.CONDS:
        vw = zhu_views[cn]; At = vw["At"]
        pack11 = precompute_cohort_pack(vw, W0_11, W1_11, Wsp_11, P_v2)
        zhu_packs_11[cn] = pack11
        # Exact equivalence assertion on split 0 (K=5) vs direct score_methods_on_train
        if cn == "Rest":
            tr0 = splits_by_K[5][0]
            s_fast = score_from_pack(pack11, tr0, nd_11)
            s_slow, _ = score_methods_on_train(vw, W0_11[tr0], W1_11[tr0], [nd_11[i] for i in tr0], P_v2, Wsp_11[tr0])
            for mk in s_fast:
                r_chk = float(spearmanr(s_fast[mk], s_slow[mk]).statistic)
                assert r_chk > 0.999999, f"Fast pack mismatch for {mk}: r={r_chk}"
            print("  Fast precomputed pack verified against direct solver: all 18 methods r > 0.999999!", flush=True)
        # Precompute per-cohort C1 z-scored target scores for unseen evaluation truth
        S1_all = pack11["S_b3"]  # n x 11
        out["continuous_K_phase_diagram"][cn] = {}
        for K in range(2, 11):
            sp_list = splits_by_K[K]
            recs = {}
            for tr in sp_list:
                te = [i for i in range(K11) if i not in tr]
                y_true = S1_all[:, te].mean(axis=1)
                scores = score_from_pack(pack11, tr, nd_11)
                if METH_NAMES is None:
                    METH_NAMES = list(scores.keys())
                for m, sv in scores.items():
                    r = float(spearmanr(sv, y_true).statistic)
                    recs.setdefault(m, []).append(r)
            k_res = {"K_train": K, "K_test": K11 - K, "n_splits": len(sp_list), "methods": {}, "deltas_vs_C1": {}}
            c1_arr = np.array(recs["B3_C1_Equal"])
            for m in METH_NAMES:
                arr = np.array(recs[m])
                k_res["methods"][m] = {
                    "mean": round(float(arr.mean()), 4),
                    "sd": round(float(arr.std(ddof=1)), 4),
                    "ci95": [round(float(np.quantile(arr, 0.025)), 4), round(float(np.quantile(arr, 0.975)), 4)],
                }
                if m != "B3_C1_Equal":
                    diff = arr - c1_arr
                    k_res["deltas_vs_C1"][m] = {
                        "mean": round(float(diff.mean()), 4),
                        "ci95": [round(float(np.quantile(diff, 0.025)), 4), round(float(np.quantile(diff, 0.975)), 4)],
                        "win_frac": round(float(np.mean(diff > 0)), 4),
                    }
            out["continuous_K_phase_diagram"][cn][str(K)] = k_res
        print(f"  K-phase {cn} done | K=2: C1={out['continuous_K_phase_diagram'][cn]['2']['methods']['B3_C1_Equal']['mean']:.4f} "
              f"PG_Cl={out['continuous_K_phase_diagram'][cn]['2']['methods']['PerturbGLS_Closed']['mean']:.4f} | "
              f"K=5: C1={out['continuous_K_phase_diagram'][cn]['5']['methods']['B3_C1_Equal']['mean']:.4f} "
              f"PG_Cl={out['continuous_K_phase_diagram'][cn]['5']['methods']['PerturbGLS_Closed']['mean']:.4f} "
              f"PG_FA={out['continuous_K_phase_diagram'][cn]['5']['methods']['PerturbGLS_FA']['mean']:.4f} | "
              f"K=10: C1={out['continuous_K_phase_diagram'][cn]['10']['methods']['B3_C1_Equal']['mean']:.4f} "
              f"PG_FA={out['continuous_K_phase_diagram'][cn]['10']['methods']['PerturbGLS_FA']['mean']:.4f}", flush=True)

    # Mean3 summary for K-phase
    out["continuous_K_phase_diagram"]["mean3"] = {}
    for K in range(2, 11):
        ks = str(K)
        out["continuous_K_phase_diagram"]["mean3"][ks] = {
            m: round(float(np.mean([out["continuous_K_phase_diagram"][c][ks]["methods"][m]["mean"] for c in V.C.CONDS])), 4)
            for m in METH_NAMES
        }
        out["continuous_K_phase_diagram"]["mean3"][ks]["PerturbGLS_Closed_minus_C1"] = round(
            out["continuous_K_phase_diagram"]["mean3"][ks]["PerturbGLS_Closed"] - out["continuous_K_phase_diagram"]["mean3"][ks]["B3_C1_Equal"], 4)
        out["continuous_K_phase_diagram"]["mean3"][ks]["PerturbGLS_FA_minus_C1"] = round(
            out["continuous_K_phase_diagram"]["mean3"][ks]["PerturbGLS_FA"] - out["continuous_K_phase_diagram"]["mean3"][ks]["B3_C1_Equal"], 4)

    # ========================================================== 3) 11-fold & 8-fold LOCO on Zhu 2026 & Song 2025
    print("=== 3) LOCO on Zhu 2026 (mix & unif) and Song 2025 (5,083 targets) ===", flush=True)
    # Mix LOCO on Zhu is already K=10 above; also compute Unif 8-fold LOCO on Zhu
    for cn in V.C.CONDS:
        out["loco_zhu"]["mix"][cn] = {m: out["continuous_K_phase_diagram"][cn]["10"]["methods"][m]["mean"] for m in METH_NAMES}
        vw = zhu_views[cn]
        pack8 = precompute_cohort_pack(vw, W0_8, W1_8, Wsp_8, P_v2)
        S1_8 = pack8["S_b3"]
        recs8 = {}
        for h in range(K8):
            tr = [i for i in range(K8) if i != h]
            scores = score_from_pack(pack8, tr, nd_8)
            for m, sv in scores.items():
                recs8.setdefault(m, []).append(float(spearmanr(sv, S1_8[:, h]).statistic))
        out["loco_zhu"]["unif"][cn] = {m: round(float(np.mean(recs8[m])), 4) for m in METH_NAMES}
    for var in ["mix", "unif"]:
        out["loco_zhu"][var]["mean3"] = {
            m: round(float(np.mean([out["loco_zhu"][var][c][m] for c in V.C.CONDS])), 4) for m in METH_NAMES
        }

    # Song 2025 LOCO (Untreated & Activated)
    S6 = np.load(V.C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    for cl, key in [("Untreated", "A_scm_untreated"), ("Activated", "A_scm_activated")]:
        vw_s = precompute_screen_views(S6[key].astype(np.float64), expr_axis)
        for var, W0_v, W1_v, Wsp_v, nd_v, Kv in [
            ("mix", W0_11, W1_11, Wsp_11, nd_11, K11),
            ("unif", W0_8, W1_8, Wsp_8, nd_8, K8),
        ]:
            pack_s = precompute_cohort_pack(vw_s, W0_v, W1_v, Wsp_v, P_v2)
            S1_s = pack_s["S_b3"]
            recs_s = {}
            for h in range(Kv):
                tr = [i for i in range(Kv) if i != h]
                scores = score_from_pack(pack_s, tr, nd_v)
                for m, sv in scores.items():
                    recs_s.setdefault(m, []).append(float(spearmanr(sv, S1_s[:, h]).statistic))
            out["loco_song2025"][var][cl] = {m: round(float(np.mean(recs_s[m])), 4) for m in METH_NAMES}
    for var in ["mix", "unif"]:
        out["loco_song2025"][var]["mean2"] = {
            m: round(0.5 * (out["loco_song2025"][var]["Untreated"][m] + out["loco_song2025"][var]["Activated"][m]), 4)
            for m in METH_NAMES
        }
    print(f"  Song2025 mix LOCO mean2: C1={out['loco_song2025']['mix']['mean2']['B3_C1_Equal']:.4f} "
          f"PG_Cl={out['loco_song2025']['mix']['mean2']['PerturbGLS_Closed']:.4f} "
          f"PG_FA={out['loco_song2025']['mix']['mean2']['PerturbGLS_FA']:.4f}", flush=True)

    # ========================================================== 4) Unfiltered 5-cohort CD8+ (NO manual drop of Kasela_CD8!)
    print("=== 4) Unfiltered 5-cohort CD8+ automatic down-weighting test ===", flush=True)
    z_cd8 = np.load(ROOT / "04_results/tables/v13/v13_5_cd8_signatures.npz", allow_pickle=True)
    v13_5 = json.loads((ROOT / "04_results/tables/v13/v13_5_external_generalization.json").read_text())
    cd8_ord = [str(x) for x in z_cd8["order"]]
    W0_cd8, W1_cd8 = z_cd8["W0"].astype(np.float64), z_cd8["W1"].astype(np.float64)
    Wsp_cd8 = sparse_top_k(W0_cd8, 500)
    nd_cd8 = [int(v13_5["cd8_cohorts_inventory"][c]["n_donors"]) for c in cd8_ord]
    idx_4rna = [i for i, c in enumerate(cd8_ord) if c != "Kasela_GSE78840_CD8"]

    # Load McCutcheon 2023 CD8 CRISPRi directly via V13-5 helper
    sys.path.insert(0, str(ROOT / "02_code/v13"))
    import v13_5_external_generalization as V135
    A_mcc, _ = V135.load_mccutcheon_cd8(sym2)

    cd8_screens = {
        "McCutcheon2023_CD8_CRISPRi": precompute_screen_views(A_mcc, expr_axis),
        "Zhu2026_Rest": zhu_views["Rest"],
        "Zhu2026_Stim8hr": zhu_views["Stim8hr"],
        "Zhu2026_Stim48hr": zhu_views["Stim48hr"],
    }
    for sname, vw in cd8_screens.items():
        # Unsupervised weights learned on ALL 5 unfiltered CD8+ cohorts
        _, fits = score_methods_on_train(vw, W0_cd8, W1_cd8, nd_cd8, P_v2, Wsp_cd8)
        # 5-fold LOCO on all 5 cohorts AND 4-RNA-target LOCO (evaluating held-out concordant RNA-seq cohorts
        # when training ALWAYS includes noisy Kasela_CD8 + the other 3 RNA-seq cohorts -> zero manual filtering!)
        S1_5 = np.stack([zscore(vw["At"] @ W1_cd8[k]) for k in range(5)], axis=1)
        loco_all5, loco_4rna_targets = {}, {}
        for h in range(5):
            tr = [i for i in range(5) if i != h]
            scores, _ = score_methods_on_train(vw, W0_cd8[tr], W1_cd8[tr], [nd_cd8[i] for i in tr], P_v2, Wsp_cd8[tr])
            for m, sv in scores.items():
                r = float(spearmanr(sv, S1_5[:, h]).statistic)
                loco_all5.setdefault(m, []).append(r)
                if h in idx_4rna:
                    loco_4rna_targets.setdefault(m, []).append(r)
        out["cd8_unfiltered_5cohorts"][sname] = {
            "cohorts": cd8_ord,
            "theta_minres": [round(float(x), 4) for x in fits["fa"]["theta"]],
            "alpha_closed": [round(float(x), 4) for x in fits["closed"]["alpha"]],
            "alpha_fa": [round(float(x), 4) for x in fits["fa"]["alpha"]],
            "alpha_cv": [round(float(x), 4) for x in fits["cv"]["alpha"]],
            "loco_all5_mean": {m: round(float(np.mean(loco_all5[m])), 4) for m in METH_NAMES},
            "loco_on_4concordant_targets_with_Kasela_in_train": {
                m: round(float(np.mean(loco_4rna_targets[m])), 4) for m in METH_NAMES
            },
        }
        k_ix = cd8_ord.index("Kasela_GSE78840_CD8")
        print(f"  CD8 {sname:26s}: Kasela theta={fits['fa']['theta'][k_ix]:.3f} alpha_cl={fits['closed']['alpha'][k_ix]:.3f} "
              f"alpha_fa={fits['fa']['alpha'][k_ix]:.3f} | 4-target LOCO (Kasela in train!): "
              f"C1={out['cd8_unfiltered_5cohorts'][sname]['loco_on_4concordant_targets_with_Kasela_in_train']['B3_C1_Equal']:.4f} "
              f"IVW={out['cd8_unfiltered_5cohorts'][sname]['loco_on_4concordant_targets_with_Kasela_in_train']['B9_IVW_sqrtN']:.4f} "
              f"PG_Cl={out['cd8_unfiltered_5cohorts'][sname]['loco_on_4concordant_targets_with_Kasela_in_train']['PerturbGLS_Closed']:.4f} "
              f"PG_FA={out['cd8_unfiltered_5cohorts'][sname]['loco_on_4concordant_targets_with_Kasela_in_train']['PerturbGLS_FA']:.4f}", flush=True)

    # ========================================================== 5) External biological validation (11c) & PosCtrl retention
    print("=== 5) External biological validation (Suite 4, Arce 108g, TCR, PD-1) & PosCtrl ===", flush=True)
    gold_sets = {
        "Suite4_Driver_30g": (drv_genes, "neg"),
        "Arce2025_CRISPR_108g": (arce_genes, "abs"),
        "Reactome_TCR_65g": (tcr_genes, "abs"),
        "Reactome_PD1_20g": (pd1_genes, "abs"),
    }
    for cn in V.C.CONDS:
        vw = zhu_views[cn]; tn = zhu_tn[cn]; n = len(tn)
        l2 = np.linalg.norm(vw["A"], axis=1)
        rl2 = rankdata(l2).astype(float)
        Xd_l2 = np.column_stack([np.ones(n), rl2])
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        st_dual = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy() * 5 + \
                  pd.qcut(pd.Series(l2).rank(method="first"), 5, labels=False).to_numpy()

        scores_11, _ = score_methods_on_train(vw, W0_11, W1_11, nd_11, P_v2, Wsp_11)
        out["external_gold_11cohorts"][cn] = {}
        for gname, (gset, mode) in gold_sets.items():
            y = np.array([1 if t in gset else 0 for t in tn], dtype=int)
            draws_d = stratified_draws(st_dual, y, rng, NPERM)
            out["external_gold_11cohorts"][cn][gname] = {
                "n_pos": int(y.sum()),
                "methods": {m: eval_gold_vec(scores_11[m], y, mode, draws_d, Xd_l2) for m in METH_NAMES},
            }

    # Mean3 summary for external gold
    out["external_gold_11cohorts"]["mean3"] = {}
    for gname in gold_sets:
        out["external_gold_11cohorts"]["mean3"][gname] = {
            m: {
                "auroc_mean3": round(float(np.mean([out["external_gold_11cohorts"][c][gname]["methods"][m]["auroc"] for c in V.C.CONDS])), 4),
                "min_p_dual": round(float(min(out["external_gold_11cohorts"][c][gname]["methods"][m]["perm_p_dual"] for c in V.C.CONDS)), 5),
                "n_p_dual_lt05": int(sum(out["external_gold_11cohorts"][c][gname]["methods"][m]["perm_p_dual"] < 0.05 for c in V.C.CONDS)),
            } for m in METH_NAMES
        }

    # Positive control retention (2 signatures per program -> PerturbGLS at K=2 auto-equals C1!)
    for pname, sdict in progs.items():
        snames = sorted(sdict.keys())
        W0_pc = unit_rows(np.stack([sdict[s] for s in snames], axis=0))
        W1_pc = unit_rows(W0_pc - W0_pc.mean(1, keepdims=True))
        Wsp_pc = sparse_top_k(W0_pc, 500)
        res_p = {}
        for cn in V.C.CONDS:
            vw = zhu_views[cn]
            # Evaluate between-source agreement for the 2 positive control sources under each operator view
            rk0 = rankdata(W1_pc[0]); rk0 -= rk0.mean()
            rk1 = rankdata(W1_pc[1]); rk1 -= rk1.mean()
            res_p[cn] = {
                "B0_Raw_C0": float(spearmanr(vw["A"] @ W0_pc[0], vw["A"] @ W0_pc[1]).statistic),
                "B1_Systema_ColCenter": float(spearmanr(vw["A_col"] @ W0_pc[0], vw["A_col"] @ W0_pc[1]).statistic),
                "B3_C1_Equal": float(spearmanr(vw["At"] @ W1_pc[0], vw["At"] @ W1_pc[1]).statistic),
                "B5_RowZ_Pearson": float(spearmanr(vw["A_rowz"] @ W1_pc[0], vw["A_rowz"] @ W1_pc[1]).statistic),
                "B6b_PC1_3_Removed": float(spearmanr(vw["A_pc3"] @ W0_pc[0], vw["A_pc3"] @ W0_pc[1]).statistic),
                "B7_Rank_Spearman_CMap": float(spearmanr(vw["A_rk"] @ rk0, vw["A_rk"] @ rk1).statistic),
                "B10_Seurat_CtrlBin": float(spearmanr(vw["A_seu"] @ W1_pc[0], vw["A_seu"] @ W1_pc[1]).statistic),
                "B11_Sparse_Top500": float(spearmanr(vw["At"] @ Wsp_pc[0], vw["At"] @ Wsp_pc[1]).statistic),
                "PerturbGLS_Closed": float(spearmanr(vw["At"] @ W1_pc[0], vw["At"] @ W1_pc[1]).statistic),  # K=2 exact identity!
            }
        out["posctrl_retention"][pname] = {
            k: round(float(np.mean([res_p[c][k] for c in V.C.CONDS])), 4) for k in res_p["Rest"]
        }

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V14-1 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
