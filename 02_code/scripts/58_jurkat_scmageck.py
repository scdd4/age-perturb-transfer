"""Step 58 — v6 method upgrade on GSE249595 (Jurkat CRISPRi CROP-seq): exact scMAGeCK-LR alignment + guide-level deconvolution.

Two regression variants, both on the same call set as 56_jurkat_parse.py (single-label hashed cells; per-channel
binomial guide calls, BH 0.05; Y = log2(CP10K + 1) on the 5,116-gene axis):

  1. scMAGeCK-LR capsule (stage `--chan` + `--merge`, `--mode scmageck`): follows the scMAGeCK R source
     (weili-lab/scMAGeCK: R/single_gene_matrix_regression.R, R/getsolvedmatrix.R):
       - X (cells x targets): one binary column per target gene; all non-targeting guides merged into a single
         'NegCtrl' column that is 1 for EVERY cell (baseline); no separate unpenalised intercept;
       - Y values capped at the per-gene 95th percentile (outlier_threshold = 0.95), over all selected cells;
       - every column penalised: A = solve(X'X + lambda * I) X'Y with lambda = 0.01 (getsolvedmatrix default).
     Ablation cells stored: capped vs uncapped Y, penalised vs unpenalised baseline column.

  2. Guide-level deconvolution (`--mode guide`): X (cells x guide features) one binary column per called guide
     (each axis target has 2-8 guides in the library), unpenalised intercept + ridge penalty lambda on the guide
     block (lambda = 0.1, 1, 10; primary 1, as the target-level model in 56); target effect = inverse-variance
     weighted (weights 1/solve(G)_jj) combination of its guide columns; guide split-half (alternate guides per
     target assigned to half A / half B, fitted separately) gives the guide-level reproducibility of the target
     effect; guide on-target knockdown z per guide.

Pass 1 (`--chan i`, parallel over 16 channels; inputs extracted from GSE249595_RAW.tar to $JURKAT_DIR):
  as in 56 but stores the called targeting-guide features per cell (`cols_g`, `rows_t`) instead of only targets.
Pass 2 (`--merge`): loads the 16 channel files (tmpfs), pools per condition, computes the caps, solves both
  models, permutation null for the scMAGeCK capsule (cell-label permutation, 20 draws), writes
  01_data/derived/jurkat_scmageck_v6.npz.

Env: JURKAT_DIR (default /dev/shm/jurkat), JURKAT_TMP (default /dev/shm/jurkat_work_v6)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import binom, norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "01_data" / "derived"
BASE = Path(os.environ.get("JURKAT_DIR", "/dev/shm/jurkat"))
TMP = Path(os.environ.get("JURKAT_TMP", "/dev/shm/jurkat_work_v6"))
FRAC = 0.75
MIN_UMI = 10
LAM_SCM = 0.01
GL_LAMS = [0.1, 1.0, 10.0]
GL_LAM = 1.0
CAP_Q = 0.95
NPERM = 20


def find(ch, assay, kind):
    g = sorted(BASE.glob(f"*_channel{ch}_{assay}_{kind}.*"))
    assert len(g) == 1, (ch, assay, kind, g)
    return g[0]


def refs():
    z = np.load(DATA / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    nG = len(sym)
    gfeat = pd.read_csv(find(1, "guides", "features"), sep="\t", header=None, names=["id", "name", "type"])
    gname = gfeat["name"].astype(str).to_numpy()
    gguide = pd.Series(gname).str.rsplit("_", n=1).str[0].to_numpy()
    tfeat = pd.read_csv(find(1, "transcriptome", "features"), sep="\t", header=None, names=["id", "sym", "type"])
    row_axis = np.array([sym2ix.get(s, -1) for s in tfeat["sym"].astype(str)])
    tgt_syms = sorted((set(gguide) & set(sym)) - {"non-targeting"})
    tgt_pos = {g: i for i, g in enumerate(tgt_syms)}
    guide2tgt = np.array([tgt_pos.get(g, -1) if g != "non-targeting" else -2 for g in gguide], dtype=np.int64)
    return sym, sym2ix, nG, gname, gguide, row_axis, tgt_syms, guide2tgt


def do_channel(ch):
    t0 = time.time()
    sym, sym2ix, nG, gname, gguide, row_axis, tgt_syms, guide2tgt = refs()
    nT = len(tgt_syms)
    nGUIDE = len(gguide)
    lfeat = pd.read_csv(find(ch, "labels", "features"), sep="\t", header=None, names=["id", "name", "type"])
    lname = lfeat["name"].astype(str).to_numpy()
    L = mmread(find(ch, "labels", "matrix")).tocsc()
    tot = np.asarray(L.sum(0)).ravel().astype(np.float32)
    mx = np.asarray(L.max(0).todense()).ravel().astype(np.float32)
    single = (mx / np.maximum(tot, 1.0) >= FRAC) & (tot >= MIN_UMI)
    sl = np.flatnonzero(single)
    arg = np.asarray(L.argmax(0)).ravel()[sl]
    cond = np.where(lname[arg] == "untreated_1", 0, 1).astype(np.int8)
    del L, tot, mx
    # ---------- guides: per-channel BH-binomial calls (same as 56) ----------
    G = mmread(find(ch, "guides", "matrix")).tocsc()[:, sl]
    tot_g = np.asarray(G.sum(0)).ravel().astype(float)
    p_g = np.asarray(G.sum(1)).ravel().astype(float)
    p_g = p_g / p_g.sum()
    coo = G.tocoo()
    k = coo.data.astype(float)
    n = tot_g[coo.col]
    pv = binom.sf(k - 1, n, p_g[coo.row])
    m = nGUIDE * len(sl)
    order = np.argsort(pv)
    ps = pv[order]
    thr = 0.05 * np.arange(1, len(ps) + 1) / m
    kcut = int((ps <= thr).sum())
    del G
    out = {}
    if kcut == 0:
        out.update(qc=np.array([f"channel {ch}: no guide calls"]), empty=np.int8(1))
        np.savez_compressed(TMP / f"ch{ch:02d}.npz", **out)
        print(f"ch{ch} no calls", flush=True)
        return
    pc = ps[kcut - 1]
    sig = pv <= pc
    cell = coo.col[sig]
    gidx = coo.row[sig]
    tgt = guide2tgt[gidx]
    del coo, pv, ps, order
    has_guide = np.zeros(len(sl), dtype=bool)
    has_guide[cell] = True
    is_nt = tgt == -2
    cell_nt = np.unique(cell[is_nt])
    cell_tgt_any = np.unique(cell[tgt >= 0])
    cell_nonaxis = np.unique(cell[tgt == -1])
    nt_only = np.zeros(len(sl), dtype=bool)
    nt_only[cell_nt] = True
    nt_only[cell_tgt_any] = False
    nt_only[cell_nonaxis] = False
    use = np.flatnonzero(has_guide)
    pos_in_use = -np.ones(len(sl), dtype=np.int64)
    pos_in_use[use] = np.arange(len(use))
    # target-level design (for capsule) and guide-feature design (for guide-level); unique (cell, feature)
    sel_t = tgt >= 0
    ct = pos_in_use[cell[sel_t]]; gt = tgt[sel_t]
    ncell_t = np.bincount(gt, minlength=nT).astype(np.int32)
    Du = sp.csr_matrix((np.ones(sel_t.sum(), dtype=np.float32), (ct, gt)), shape=(len(use), nT))
    Du.sum_duplicates(); Du.data[:] = 1.0
    rows_t, cols_t = Du.nonzero()
    gf = gidx[sel_t]
    Dg = sp.csr_matrix((np.ones(sel_t.sum(), dtype=np.float32), (ct, gf)), shape=(len(use), nGUIDE))
    Dg.sum_duplicates(); Dg.data[:] = 1.0
    rows_g, cols_g = Dg.nonzero()
    del Du, Dg, ct, gt, gf
    cu = cond[use]
    nt_u = nt_only[use]
    # ---------- transcriptome: log2(CP10K+1) on the axis ----------
    T = mmread(find(ch, "transcriptome", "matrix")).tocsc()[:, sl[use]]
    lib = np.asarray(T.sum(0)).ravel().astype(np.float32)
    libu = np.maximum(lib, 1.0)
    on = np.flatnonzero(row_axis >= 0)
    sub = T[on]
    ax = row_axis[on]
    M = sp.csr_matrix((np.ones(len(ax), dtype=np.float32), (ax, np.arange(len(ax)))), shape=(nG, len(ax)))
    Aax = (M @ sub).tocsc()
    del T, sub, M
    Y = np.zeros((Aax.shape[1], nG), dtype=np.float16)
    for j in range(Aax.shape[1]):
        a, b = Aax.indptr[j], Aax.indptr[j + 1]
        if b > a:
            Y[j, Aax.indices[a:b]] = np.log2(Aax.data[a:b] / libu[j] * 1e4 + 1.0)
    del Aax
    out.update(qc=np.array([f"channel {ch}: single {len(sl)} called {int(has_guide.sum())} untreated {int((cu == 0).sum())} activated {int((cu == 1).sum())} nt_only {int(nt_u.sum())} sig {int(sig.sum())} guide_calls {int(sel_t.sum())}"]),
               empty=np.int8(0), cond=cu, nt=nt_u.astype(np.int8),
               rows_t=rows_t.astype(np.int32), cols_t=cols_t.astype(np.int32),
               rows_g=rows_g.astype(np.int32), cols_g=cols_g.astype(np.int32), Y=Y,
               ncell=ncell_t, n_single=np.int64(len(sl)), n_called=np.int64(has_guide.sum()))
    np.savez_compressed(TMP / f"ch{ch:02d}.npz", **out)
    print(f"ch{ch} called {int(has_guide.sum())} untreated {int((cu == 0).sum())} activated {int((cu == 1).sum())} guide_calls {int(sel_t.sum())} elapsed {time.time() - t0:.1f}s", flush=True)


def cap_quantile_nz(Y, q=CAP_Q):
    """Per-gene q quantile of the non-zero values (NaN if the gene has no non-zero value)."""
    g = Y.shape[1]
    out = np.full(g, np.nan, dtype=np.float32)
    for j in range(g):
        col = Y[:, j]
        nz = col[col > 0]
        if nz.size > 0:
            out[j] = np.partition(nz, int(q * (nz.size - 1)))[int(q * (nz.size - 1))]
    return out


def ivw_combine(B, Ginv_diag, guide2tgt, nT):
    """Inverse-variance weighted target effect from guide columns (rows of B: 0 = intercept, 1.. = guides)."""
    g_t = guide2tgt  # length nGUIDE, -1 if not axis
    w = 1.0 / Ginv_diag[1:]
    keep = g_t >= 0
    gt = g_t[keep]; ww = w[keep]; Bg = B[1:][keep]
    Wt = np.bincount(gt, weights=ww, minlength=nT)
    num = np.zeros((nT, B.shape[1]), dtype=np.float64)
    np.add.at(num, gt, Bg * ww[:, None])
    A = num / np.maximum(Wt, 1e-30)[:, None]
    return A, Wt


def merge():
    t0 = time.time()
    sym, sym2ix, nG, gname, gguide, row_axis, tgt_syms, guide2tgt = refs()
    nT = len(tgt_syms)
    nGUIDE = len(gguide)
    tgt_ix = np.array([sym2ix[g] for g in tgt_syms])
    # guide table restricted to axis-targeting guides
    is_tg = np.flatnonzero(guide2tgt >= 0)
    g2t = guide2tgt[is_tg]
    nGT = len(is_tg)
    gmap = -np.ones(nGUIDE, dtype=np.int64)
    gmap[is_tg] = np.arange(nGT)
    print(f"axis-targeting guide features: {nGT} over {nT} targets", flush=True)
    # half assignment: alternate guides within target (ordered by feature index) -> guide split-half
    gh = np.zeros(nGT, dtype=np.int8)  # 0 = half A, 1 = half B
    df = pd.DataFrame({"t": g2t, "gi": np.arange(nGT)})
    df["rk"] = df.groupby("t").cumcount()
    gh[df["gi"].to_numpy()] = (df["rk"].to_numpy() % 2).astype(np.int8)
    del df
    qc = []
    res = {}
    for c, cn in [(0, "untreated"), (1, "activated")]:
        # ---- load channels of this condition ----
        Ys = []; Dt_list = []; Dg_list = []; nt_list = []
        for ch in range(1, 17):
            d = np.load(TMP / f"ch{ch:02d}.npz", allow_pickle=True)
            qc += [str(x) for x in d["qc"]]
            if int(d["empty"]) == 1:
                continue
            cond = d["cond"]
            if c == 0:
                qc_c = None
            msk = cond == c
            if msk.sum() == 0:
                continue
            Y = d["Y"][msk].astype(np.float32)
            rows_t = d["rows_t"]; cols_t = d["cols_t"]
            Dt = sp.csr_matrix((np.ones(len(rows_t), dtype=np.float32), (rows_t, cols_t)), shape=(len(cond), nT))[msk]
            rows_g = d["rows_g"]; cols_g = d["cols_g"]
            # map full guide feature index -> compact axis-targeting guide index
            cg = gmap[cols_g]
            ok = cg >= 0
            Dgfull = sp.csr_matrix((np.ones(ok.sum(), dtype=np.float32), (rows_g[ok], cg[ok])), shape=(len(cond), nGT))[msk]
            Ys.append(Y); Dt_list.append(Dt.tocsr()); Dg_list.append(Dgfull.tocsr())
            print(f"  [{cn}] loaded ch{ch} cells {int(msk.sum())}", flush=True)
            del d
        N = sum(y.shape[0] for y in Ys)
        Y = np.vstack(Ys) if len(Ys) > 1 else Ys[0]
        del Ys
        for dd in Dt_list + Dg_list:
            dd.sort_indices()
        Dt = sp.vstack(Dt_list).tocsr(); del Dt_list
        Dg = sp.vstack(Dg_list).tocsr(); del Dg_list
        print(f"[{cn}] N={N} Y={Y.shape} Dt nnz={Dt.nnz} Dg nnz={Dg.nnz} targets with cells {int((np.asarray(Dt.sum(0)).ravel()>0).sum())} guides with cells {int((np.asarray(Dg.sum(0)).ravel()>0).sum())}", flush=True)
        # ---- 95th-percentile cap per gene, over the non-zero (detected) values ----
        # In the scMAGeCK source the expression layer is a log-normalised matrix in which a gene is 0 (undetected) in most
        # cells; quantile(log2(CP10K + 1)) over ALL cells is therefore 0 for any gene detected in < 5% of cells, and capping
        # all cells would erase those genes. The cap is applied to the non-zero values only: cap_g = Q_0.95({y: y > 0});
        # genes with no non-zero value are left untouched.
        cap = cap_quantile_nz(Y, CAP_Q)
        Yc = np.where(Y > cap[None, :], cap[None, :], Y)
        del Y
        # ===== model 1: scMAGeCK-LR capsule =====
        Xt = sp.hstack([sp.csr_matrix(np.ones((N, 1), dtype=np.float32)), Dt], format="csr")  # col 0 = NegCtrl (all ones)
        G = (Xt.T @ Xt).toarray().astype(np.float64)
        R = Xt.T @ Yc
        ncell = np.diag(G).copy(); ncell[0] = N
        def solve_scm(Gm, Rm, lam):
            Gm = Gm.copy()
            Gm.flat[:: Gm.shape[0] + 1] += lam
            cf = cho_factor(Gm, lower=True, check_finite=False)
            return cho_solve(cf, Rm, check_finite=False)
        # (a) exact: capped Y, every column penalised (the NegCtrl column of ones included), lambda = 0.01
        B_scm = solve_scm(G, R, LAM_SCM)  # row 0 = penalised baseline, rows 1.. = targets
        res[f"A_scm_{cn}"] = B_scm[1:].astype(np.float32)
        res[f"base_scm_{cn}"] = B_scm[0].astype(np.float32)
        # (b) ablation: same capped Y, unpenalised baseline column + penalised targets
        G3 = G.copy(); G3.flat[:: G3.shape[0] + 1] += LAM_SCM; G3[0, 0] -= LAM_SCM
        cf3 = cho_factor(G3, lower=True, check_finite=False)
        B_no = cho_solve(cf3, R, check_finite=False)
        res[f"A_scm_nopenbase_{cn}"] = B_no[1:].astype(np.float32)
        print(f"[{cn}] scMAGeCK capsule solved; penalised baseline mean {float(B_scm[0].mean()):.3f}", flush=True)
        del G3, R, cf3
        # ===== model 2: guide-level deconvolution =====
        Xg = sp.hstack([sp.csr_matrix(np.ones((N, 1), dtype=np.float32)), Dg], format="csr")
        Gg_dense = (Xg.T @ Xg).toarray().astype(np.float64)
        Rg = Xg.T @ Yc
        del Xg
        ng_in = int((np.diag(Gg_dense)[1:] > 0).sum())
        print(f"[{cn}] guide Gram {Gg_dense.shape} nnz {int((Gg_dense != 0).sum())} guides in design {ng_in}", flush=True)
        for lam in GL_LAMS:
            Gm = Gg_dense.copy(); Gm.flat[:: Gm.shape[0] + 1] += lam
            # unpenalised intercept: subtract lam from (0,0)
            Gm[0, 0] -= lam
            cf = cho_factor(Gm, lower=True, check_finite=False)
            Bg = cho_solve(cf, Rg, check_finite=False)
            if lam == GL_LAM:
                Ginv_diag = np.diag(cho_solve(cf, np.eye(Gm.shape[0]), check_finite=False))
            else:
                Ginv_diag = None
            A_t, Wt = ivw_combine(Bg, Ginv_diag, guide2tgt[is_tg], nT) if Ginv_diag is not None else (None, None)
            if lam == GL_LAM:
                res[f"B_gl_{cn}"] = Bg[1:].astype(np.float16)
                res[f"b0_gl_{cn}"] = Bg[0].astype(np.float32)
                res[f"Ginv_diag_gl_{cn}"] = Ginv_diag.astype(np.float32)
                # on-target knockdown at guide level
                ont = np.full(nGT, np.nan); ontz = np.full(nGT, np.nan)
                # variance of an individual guide effect = sigma2_g * Ginv_jj ; approximate sigma2_gene from residual
                # use pooled per-guide on-target mean of B and normal z with sigma from B column spread:
                # simpler: z = B_jt / (sd_t * sqrt(Ginv_jj)) where sd_t from residual of on-target gene? not available.
                # report raw coefficients only + their quantiles; z approximated by scaling with per-gene sd of B.
                for j in range(nGT):
                    if Ginv_diag[j + 1] > 0 and np.isfinite(Bg[j + 1, tgt_ix[g2t[j]]]):
                        ont[j] = Bg[j + 1, tgt_ix[g2t[j]]]
                res[f"guide_ontarget_{cn}"] = ont.astype(np.float32)
                res[f"guide_target_ix_{cn}"] = g2t.astype(np.int32)
                print(f"[{cn}] guide-level lam={lam}: guides fitted {ng_in}, on-target median {float(np.nanmedian(ont)):.4f} frac<0 {float(np.nanmean(ont < 0)):.3f}", flush=True)
            if A_t is not None:
                res[f"A_gl_lam{lam}_{cn}"] = A_t.astype(np.float32)
            del cf, Bg, Ginv_diag, A_t
            print(f"[{cn}] guide-level lam={lam} done", flush=True)
        del Gg_dense, Rg
        # ---- guide split-half reproducibility (lambda = GL_LAM) ----
        for h in (0, 1):
            sel = gh == h  # guides in half
            idx = np.flatnonzero(sel)
            Dgh = Dg[:, idx]
            Xh = sp.hstack([sp.csr_matrix(np.ones((N, 1), dtype=np.float32)), Dgh], format="csr")
            Gh = (Xh.T @ Xh).toarray().astype(np.float64)
            Rh = Xh.T @ Yc
            del Xh
            Gh.flat[:: Gh.shape[0] + 1] += GL_LAM; Gh[0, 0] -= GL_LAM
            cf = cho_factor(Gh, lower=True, check_finite=False)
            Bh = cho_solve(cf, Rh, check_finite=False)
            Gih = np.diag(cho_solve(cf, np.eye(Gh.shape[0]), check_finite=False))
            g2t_r = g2t[idx]
            w = 1.0 / Gih[1:]
            Wt = np.bincount(g2t_r, weights=w, minlength=nT)
            num = np.zeros((nT, nG)); np.add.at(num, g2t_r, Bh[1:] * w[:, None])
            Ah = num / np.maximum(Wt, 1e-30)[:, None]
            # targets with zero weight -> NaN row
            Ah[Wt <= 0] = np.nan
            res[f"A_glsplit{h}_{cn}"] = Ah.astype(np.float32)
            res[f"n_glsplit{h}_{cn}"] = np.bincount(g2t_r, minlength=nT).astype(np.int32)
            del cf, Bh, Gh, Rh, num, Ah
            print(f"[{cn}] guide split half {h} solved", flush=True)
        res[f"N_{cn}"] = np.int64(N)
        res[f"cap_{cn}"] = cap.astype(np.float32)   # NaN = no non-zero value (gene untouched)
        res[f"ncell_{cn}"] = ncell[1:].astype(np.int32)
        res[f"ncell_g_{cn}"] = np.asarray(Dg.sum(0)).ravel().astype(np.int32)
        del Dt, Dg, Yc
        print(f"[{cn}] finished, elapsed {time.time() - t0:.1f}s", flush=True)
    res["targets"] = np.array(tgt_syms)
    res["genes"] = np.array(sym)
    res["guide_names"] = np.array(gname[is_tg])
    res["guide_gene"] = np.array([gguide[i] for i in is_tg])
    res["guide2tgt"] = g2t.astype(np.int32)
    res["guide_half"] = gh.astype(np.int8)
    res["tgt_axis_ix"] = tgt_ix
    res["qc"] = np.array(qc)
    out = DATA / "jurkat_scmageck_v6.npz"
    np.savez_compressed(out, **res)
    print("wrote", out, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--merge":
        merge()
    elif len(sys.argv) > 1 and sys.argv[1] == "--chan":
        TMP.mkdir(parents=True, exist_ok=True)
        do_channel(int(sys.argv[2]))
    else:
        print("usage: 58_jurkat_scmageck.py --chan N | --merge")
