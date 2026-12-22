"""Step 71 — v9 projection audit: module-basis operators compared on the Zhu screen.

The paper's module-basis weights are defined through the 10 x 5116 module indicator
matrix B (rows 1/sqrt(|m|)).  Rows overlap (genes may belong to several modules), so
B^T B is a non-orthogonal frame/synthesis operator, not an orthogonal projection.
This script compares, for each culture condition (Rest / Stim8hr / Stim48hr):

  raw                 unit-norm source signatures W6
  frame_BtB           W6 @ B^T B                      (non-orthogonal frame operator; v2-v8 primary)
  strict_pinv         W6 @ P,  P = B^T (B B^T)^+ B    (orthogonal projection onto row space of B; v9 primary)
  qr_basis            W6 @ Q Q^T, Q from QR(B^T)      (orthonormal module basis; identical to strict)
  disjoint_maxw       shared genes assigned to the module with max |weight_beta_std|; rows disjoint ->
                      Bx^T Bx is an orthogonal projection (overlap removed)
  unique_only         only genes in exactly one module (rows disjoint, renormalised)
  top10_pcs           orthogonal projection on top-10 PCs of the response covariance C
  top10_pcs_std       orthogonal projection on top-10 PCs of the correlation matrix of C
  random_subspace10   mean over 20 Haar-random 10-dim subspaces
  random_modules_BtB  mean over 50 random matched-size module bases, frame operator
  random_modules_strict  mean over 50 random matched-size module bases, strict projection

For each variant: observed cross-source mean Spearman, closed-form predicted mean,
pair-level r / RMSE between observed and predicted 15 pairs, min / max.

Also reports module geometry: sizes, number of overlapping module pairs, genes in >1
module, max membership, unique genes, eigenvalues of B B^T, idempotency errors of
B^T B vs P, and the Frobenius distance between the two operators.

Reads  01_data/derived/screen_logfc_5116.npy, arrays.npz, oa35 modules / signatures
Writes 04_results/tables/screen_v9_projection.json
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402
OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = pb_paths.AGE
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
IU = np.triu_indices(6, 1)
ARCS = 6.0 / np.pi
CONDS = ["Rest", "Stim8hr", "Stim48hr"]


def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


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
    f = pd.read_csv(pb_paths.FROZEN_CSV, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    return sig


def strict_proj(B):
    B = np.asarray(B, dtype=np.float64)
    return B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B


def strict_proj_apply(B, W):
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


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
    members = []
    for i, mn in enumerate(mods):
        ii = sorted({sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix})
        B[i, ii] = 1.0 / np.sqrt(len(ii))
        members.append(set(ii))
    sizes = [len(m) for m in members]
    overlap = {}
    for i in range(len(mods)):
        for j in range(i + 1, len(mods)):
            k = len(members[i] & members[j])
            if k:
                overlap[f"{mods[i]}|{mods[j]}"] = k
    cnt = Counter()
    for m in members:
        for g in m:
            cnt[g] += 1
    n_shared = int(sum(1 for g, c in cnt.items() if c > 1))
    max_mem = int(max(cnt.values()))
    n_unique_genes = int(len(cnt))

    G = B @ B.T
    P_strict = B.T @ np.linalg.pinv(G) @ B
    Q, _ = np.linalg.qr(B.T)
    P_qr = Q @ Q.T
    P_btb = B.T @ B
    geo = dict(
        n_modules=len(mods), module_names=[str(x) for x in mods], sizes=sizes,
        sum_sizes=int(sum(sizes)), n_unique_genes=n_unique_genes, n_shared_genes=n_shared,
        max_membership=max_mem, n_overlapping_pairs=len(overlap),
        overlaps=dict(sorted(overlap.items(), key=lambda kv: -kv[1])),
        gram_eigenvalues=np.round(np.linalg.eigvalsh(G)[::-1], 4).tolist(),
        gram_rank=int(np.linalg.matrix_rank(G)),
        btb_idempotency_max_err=float(np.abs(P_btb @ P_btb - P_btb).max()),
        strict_idempotency_max_err=float(np.abs(P_strict @ P_strict - P_strict).max()),
        strict_vs_qr_max_abs_diff=float(np.abs(P_strict - P_qr).max()),
        frob_dist_btb_strict=float(np.linalg.norm(P_btb - P_strict, "fro")),
        trace_btb=float(np.trace(P_btb)), trace_strict=float(np.trace(P_strict)),
    )
    print("geometry", {k: v for k, v in geo.items() if k not in ("overlaps", "module_names", "sizes")}, flush=True)

    # disjoint assignment: shared gene -> module with largest |weight_beta_std|
    mm = mod.copy()
    mm["absw"] = mm["weight_beta_std"].abs()
    best = mm.sort_values(["gene", "absw"], ascending=[True, False]).drop_duplicates("gene")
    Bx = np.zeros_like(B)
    for mn, grp in best.groupby("module"):
        i = mods.index(mn)
        ii = sorted({sym2ix[x] for x in grp.gene if x in sym2ix})
        Bx[i, ii] = 1.0 / np.sqrt(len(ii))
    # unique-only modules
    Bu = B.copy()
    for i in range(len(mods)):
        for g in np.flatnonzero(B[i] > 0):
            if cnt[g] > 1:
                Bu[i, g] = 0
        Bu[i] /= np.linalg.norm(Bu[i])
    geo["disjoint_sizes"] = (Bx > 0).sum(1).tolist()
    geo["unique_only_sizes"] = (Bu > 0).sum(1).tolist()
    geo["disjoint_row_overlap_max"] = float((Bx @ Bx.T - np.eye(len(mods))).max())
    geo["disjoint_operator"] = "Bx^T Bx with disjoint rows (orthogonal projection; Bx Bx^T = I)"
    geo["unique_only_operator"] = "Bu^T Bu with disjoint rows (orthogonal projection; Bu Bu^T = I)"

    rng = np.random.default_rng(9101)
    n_rand_sub = 20
    n_rand_mod = 50
    res = {"meta": dict(age6=AGE6, n_modules=len(mods), n_random_subspaces=n_rand_sub,
                        n_random_modules=n_rand_mod, seed=9101,
                        note="v9 projection audit: frame operator B^T B vs strict orthogonal projection "
                             "P = B^T (B B^T)^+ B and controls"),
           "geometry": geo, "conditions": {}}

    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        A = np.asarray(X[sel], dtype=np.float64)
        n = A.shape[0]
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (n - 1)
        ev, V = np.linalg.eigh(C)
        ev = ev[::-1]
        V = V[:, ::-1]
        del Ac
        sd = np.sqrt(np.diag(C))
        Cn = C / np.outer(sd, sd)
        _, Vn = np.linalg.eigh(Cn)
        Vn = Vn[:, ::-1]

        def pred_of(W):
            WC = W @ C
            v = np.einsum("ij,ij->i", W, WC)
            r = (WC @ W.T) / np.sqrt(np.outer(v, v))
            return ARCS * np.arcsin(np.clip(r / 2, -1, 1))

        variants = {
            "raw": W6,
            "frame_BtB": (W6 @ B.T) @ B,
            "strict_pinv": strict_proj_apply(B, W6),
            "qr_basis": (W6 @ Q) @ Q.T,
            "disjoint_maxw": (W6 @ Bx.T) @ Bx,
            "unique_only": (W6 @ Bu.T) @ Bu,
            "top10_pcs": (W6 @ V[:, :10]) @ V[:, :10].T,
            "top10_pcs_std": (W6 @ Vn[:, :10]) @ Vn[:, :10].T,
        }
        out = {}
        for k, Wv in variants.items():
            Mx = rho_mat(A @ Wv.T)
            Px = pred_of(Wv)
            out[k] = dict(
                obs_mean=round(float(Mx[IU].mean()), 4), obs_min=round(float(Mx[IU].min()), 4),
                obs_max=round(float(Mx[IU].max()), 4), pred_mean=round(float(Px[IU].mean()), 4),
                pair_r=round(float(np.corrcoef(Mx[IU], Px[IU])[0, 1]), 4),
                rmse=round(float(np.sqrt(np.mean((Mx[IU] - Px[IU]) ** 2))), 4),
                obs_mat=np.round(Mx, 3).tolist(), pred_mat=np.round(Px, 3).tolist())
        # random 10-dim subspaces
        rs = []
        for it in range(n_rand_sub):
            H = rng.normal(size=(len(sym), 10))
            Qr, _ = np.linalg.qr(H)
            Wr = W6 @ (Qr @ Qr.T)
            Mx = rho_mat(A @ Wr.T)
            Px = pred_of(Wr)
            rs.append((float(Mx[IU].mean()), float(Px[IU].mean())))
        rs = np.asarray(rs)
        out["random_subspace10"] = dict(
            n=n_rand_sub, obs_mean=round(float(rs[:, 0].mean()), 4), obs_sd=round(float(rs[:, 0].std(ddof=1)), 4),
            obs_q05=round(float(np.quantile(rs[:, 0], 0.05)), 4), obs_q95=round(float(np.quantile(rs[:, 0], 0.95)), 4),
            pred_mean=round(float(rs[:, 1].mean()), 4), pred_sd=round(float(rs[:, 1].std(ddof=1)), 4))
        # random matched-size module bases (frame and strict)
        r1, r2 = [], []
        for it in range(n_rand_mod):
            Br = np.zeros_like(B)
            for mi, sz in enumerate(sizes):
                jj = rng.choice(len(sym), size=sz, replace=False)
                Br[mi, jj] = 1.0 / np.sqrt(sz)
            r1.append(float(rho_mat(A @ (W6 @ (Br.T @ Br)).T)[IU].mean()))
            Wr2 = strict_proj_apply(Br, W6)
            r2.append(float(rho_mat(A @ Wr2.T)[IU].mean()))
        out["random_modules_BtB"] = dict(n=n_rand_mod, obs_mean=round(float(np.mean(r1)), 4),
                                         obs_sd=round(float(np.std(r1, ddof=1)), 4),
                                         obs_q95=round(float(np.quantile(r1, 0.95)), 4),
                                         p=float((1 + sum(x >= out["strict_pinv"]["obs_mean"] for x in r1)) / (n_rand_mod + 1)))
        out["random_modules_strict"] = dict(n=n_rand_mod, obs_mean=round(float(np.mean(r2)), 4),
                                            obs_sd=round(float(np.std(r2, ddof=1)), 4),
                                            obs_q95=round(float(np.quantile(r2, 0.95)), 4),
                                            p=float((1 + sum(x >= out["strict_pinv"]["obs_mean"] for x in r2)) / (n_rand_mod + 1)))
        out["n_targets"] = int(n)
        res["conditions"][cname] = out
        print("==", cname, "n", n, round(time.time() - tc, 1), flush=True)
        for k, v in out.items():
            if isinstance(v, dict):
                print("  %-22s obs %s pred %s r %s rmse %s" % (k, v.get("obs_mean"), v.get("pred_mean"), v.get("pair_r"), v.get("rmse")), flush=True)
        del A, C

    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v9_projection.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "screen_v9_projection.json", res["runtime_s"])


if __name__ == "__main__":
    main()
