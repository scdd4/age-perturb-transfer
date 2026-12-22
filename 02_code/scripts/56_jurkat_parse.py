"""Step 56 — parse GSE249595 (Song 2025 Nat Cell Biol, PMID 40011559): genome-scale CRISPRi CROP-seq
Perturb-seq in Jurkat E6 (dCas9-KRAB), 16 10x channels, cell-hashing (untreated vs anti-TCR/anti-CD28
activated), high-MOI library (18,600 target genes + 250 non-targeting guides; 83,401 guide features).

Per channel (files extracted from GSE249595_RAW.tar to $JURKAT_DIR, default /dev/shm/jurkat):
  labels_{features,matrix}: 7 hash labels (activated1-6, untreated) -> single-label cells (max fraction >= 0.75,
      total label UMI >= 10) assigned to untreated / activated
  guides_{features,matrix}: binomial test per channel (P(Binom(n_cell, p_guide) >= k), p_guide = guide UMI share;
      BH 0.05 over all guide x cell tests) -> called guides per cell; target = gene symbol before "_N"
  transcriptome_{features,matrix}: library-size normalized log2(CP10K + 1) on the 5,116-gene axis

Two passes:
  pass 1 (parallel per channel, --chan i): labels -> single-label cells; guides -> binomial calls -> target list
      per cell; transcriptome -> per-cell axis CP10K vector for cells carrying >=1 axis target. Saves a small
      per-channel .npz to $JURKAT_TMP (default /dev/shm/jurkat_work).
  pass 2 (--merge): accumulates sufficient statistics across channels and solves ridge regression of every axis
      gene on the binary cell x target design (D_jX = 1 if cell j carries >= 1 called guide targeting axis gene X;
      scMAGeCK-LR style, intercept unpenalized, lambda = 1) -> target x gene matrix A (5,083 axis targets x 5,116
      genes) per condition (untreated / activated). Also lambda sensitivity (0.1, 10), channel split-half
      (channels 1-8 vs 9-16), on-target knockdown stats, non-targeting-only reference means.

Reads  $JURKAT_DIR/GSM79514*_channel{1..16}_{guides,labels,transcriptome}_*.gz, arrays.npz (sym2 axis)
Writes $JURKAT_TMP/ch{i:02d}.npz, 01_data/derived/jurkat_logfc_5116.npz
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
TMP = Path(os.environ.get("JURKAT_TMP", "/dev/shm/jurkat_work"))
LAMS = [0.1, 1.0, 10.0]
LAM = 1.0
FRAC = 0.75
MIN_UMI = 10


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
    gguide = gfeat["name"].astype(str).str.rsplit("_", n=1).str[0].to_numpy()
    tfeat = pd.read_csv(find(1, "transcriptome", "features"), sep="\t", header=None, names=["id", "sym", "type"])
    row_axis = np.array([sym2ix.get(s, -1) for s in tfeat["sym"].astype(str)])
    tgt_syms = sorted((set(gguide) & set(sym)) - {"non-targeting"})
    tgt_pos = {g: i for i, g in enumerate(tgt_syms)}
    guide2tgt = np.array([tgt_pos.get(g, -1) if g != "non-targeting" else -2 for g in gguide], dtype=np.int64)
    return sym, sym2ix, nG, gguide, row_axis, tgt_syms, guide2tgt


def do_channel(ch):
    t0 = time.time()
    sym, sym2ix, nG, gguide, row_axis, tgt_syms, guide2tgt = refs()
    nT = len(tgt_syms)
    nGUIDE = len(gguide)
    # ---------- labels ----------
    lfeat = pd.read_csv(find(ch, "labels", "features"), sep="\t", header=None, names=["id", "name", "type"])
    lname = lfeat["name"].astype(str).to_numpy()
    L = mmread(find(ch, "labels", "matrix")).tocsc()
    tot = np.asarray(L.sum(0)).ravel().astype(np.float32)
    mx = np.asarray(L.max(0).todense()).ravel().astype(np.float32)
    frac = mx / np.maximum(tot, 1.0)
    single = (frac >= FRAC) & (tot >= MIN_UMI)
    sl = np.flatnonzero(single)
    arg = np.asarray(L.argmax(0)).ravel()[sl]
    cond = np.where(lname[arg] == "untreated_1", 0, 1).astype(np.int8)
    del L, tot, mx, frac
    # ---------- guides ----------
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
    sel = tgt >= 0
    cc = cell[sel]; tt = tgt[sel]
    pos_in_use = -np.ones(len(sl), dtype=np.int64)
    pos_in_use[use] = np.arange(len(use))
    Dm = sp.csr_matrix((np.ones(sel.sum(), dtype=np.float32), (pos_in_use[cc], tt)), shape=(len(use), nT))
    Dm.sum_duplicates()
    Dm.data[:] = 1.0
    Dc = Dm.tocsr()
    rows_t, cols_t = Dc.nonzero()
    cu = cond[use]
    nt_u = nt_only[use]
    # ---------- transcriptome ----------
    T = mmread(find(ch, "transcriptome", "matrix")).tocsc()[:, sl[use]]
    lib = np.asarray(T.sum(0)).ravel().astype(np.float32)
    libu = np.maximum(lib, 1.0)
    on = np.flatnonzero(row_axis >= 0)
    sub = T[on]
    ax = row_axis[on]
    # aggregate duplicate symbols
    M = sp.csr_matrix((np.ones(len(ax), dtype=np.float32), (ax, np.arange(len(ax)))), shape=(nG, len(ax)))
    Aax = (M @ sub).tocsc()
    del T, sub, M
    # per-cell normalized values: store as float16 log2(CP10K+1) matrix for used cells
    Y = np.zeros((Aax.shape[1], nG), dtype=np.float16)
    Acsc = Aax.tocsc()
    for j in range(Acsc.shape[1]):
        a, b = Acsc.indptr[j], Acsc.indptr[j + 1]
        if b > a:
            Y[j, Acsc.indices[a:b]] = np.log2(Acsc.data[a:b] / libu[j] * 1e4 + 1.0)
    del Aax, Acsc
    out.update(qc=np.array([f"channel {ch}: single {len(sl)} called {int(has_guide.sum())} untreated {int((cu == 0).sum())} activated {int((cu == 1).sum())} nt_only {int(nt_u.sum())} sig {int(sig.sum())}"]),
               empty=np.int8(0), cond=cu, nt=nt_u.astype(np.int8),
               rows_t=rows_t.astype(np.int32), cols_t=cols_t.astype(np.int32), Y=Y,
               ncell=np.bincount(tt, minlength=nT).astype(np.int32),
               n_single=np.int64(len(sl)), n_called=np.int64(has_guide.sum()))
    np.savez_compressed(TMP / f"ch{ch:02d}.npz", **out)
    print(f"ch{ch} single {len(sl)} called {int(has_guide.sum())} untreated {int((cu == 0).sum())} activated {int((cu == 1).sum())} nt_only {int(nt_u.sum())} sig {int(sig.sum())} elapsed {time.time() - t0:.1f}s", flush=True)


def merge():
    t0 = time.time()
    sym, sym2ix, nG, gguide, row_axis, tgt_syms, guide2tgt = refs()
    nT = len(tgt_syms)
    tgt_ix = np.array([sym2ix[g] for g in tgt_syms])
    acc = {}
    for c in (0, 1):
        for h in (0, 1):
            acc[(c, h)] = dict(N=0, sy=np.zeros(nG), sy2=np.zeros(nG), DtD=np.zeros((nT, nT)),
                               DtY=np.zeros((nT, nG)), n_nt=0, sy_nt=np.zeros(nG))
    qc = []
    for ch in range(1, 17):
        f = TMP / f"ch{ch:02d}.npz"
        d = np.load(f, allow_pickle=True)
        qc += [str(x) for x in d["qc"]]
        if int(d["empty"]) == 1:
            continue
        half = 0 if ch <= 8 else 1
        Y = d["Y"].astype(np.float64)
        cond = d["cond"]; nt = d["nt"].astype(bool)
        rows_t = d["rows_t"]; cols_t = d["cols_t"]
        Dc = sp.csr_matrix((np.ones(len(rows_t), dtype=np.float32), (rows_t, cols_t)), shape=(Y.shape[0], nT))
        ncell = d["ncell"].astype(np.int64)
        for c in (0, 1):
            msk = cond == c
            if msk.sum() == 0:
                continue
            a = acc[(c, half)]
            a["N"] += int(msk.sum())
            a["sy"] += Y[msk].sum(0)
            a["sy2"] += (Y[msk] ** 2).sum(0)
            Dm = Dc[msk].tocsr()
            a["DtD"] += (Dm.T @ Dm).toarray().astype(np.float64)
            a["DtY"] += (Dm.T @ Y[msk])
            nm = nt[msk]
            if nm.any():
                a["n_nt"] += int(nm.sum())
                a["sy_nt"] += Y[msk][nm].sum(0)
            del Dm
        del Y, Dc
        print(f"merged ch{ch} N={len(cond)}", flush=True)

    def solve(keys):
        N = sum(acc[k]["N"] for k in keys)
        sy = sum(acc[k]["sy"] for k in keys)
        sy2 = sum(acc[k]["sy2"] for k in keys)
        DtD = sum(acc[k]["DtD"] for k in keys)
        DtY = sum(acc[k]["DtY"] for k in keys)
        ncell = np.diag(DtD).copy()
        out = {}
        for lam in LAMS:
            G = np.empty((nT + 1, nT + 1), dtype=np.float64)
            G[0, 0] = N
            G[0, 1:] = ncell
            G[1:, 0] = ncell
            G[1:, 1:] = DtD
            G[1:, 1:].flat[:: nT + 1] += lam
            R = np.empty((nT + 1, nG), dtype=np.float64)
            R[0] = sy
            R[1:] = DtY
            c = cho_factor(G, lower=True, overwrite_a=False, check_finite=False)
            B = cho_solve(c, R, check_finite=False)
            out[lam] = B
            if lam == LAM:
                Ginv_diag = np.diag(cho_solve(c, np.eye(nT + 1), check_finite=False))
                GB = G @ B
                rss = sy2 - 2.0 * (B * R).sum(0) + (B * GB).sum(0)
                df = max(N - (nT + 1), 1)
                sigma2 = np.maximum(rss / df, 1e-12)
                out["se"] = np.sqrt(sigma2[None, :] * Ginv_diag[1:, None])
                out["N"] = N
                out["ncell"] = ncell
        return out

    res = {"targets": np.array(tgt_syms), "genes": np.array(sym), "tgt_axis_ix": tgt_ix}
    for c, cn in [(0, "untreated"), (1, "activated")]:
        for h, hn in [(0, "h1"), (1, "h2")]:
            o = solve([(c, h)])
            res[f"A_{cn}_{hn}"] = o[LAM][1:].astype(np.float32)
            res[f"N_{cn}_{hn}"] = np.int64(o["N"])
            res[f"ncell_{cn}_{hn}"] = o["ncell"].astype(np.int32)
            print(cn, hn, "N", o["N"], "median cells/target", float(np.median(o["ncell"])), flush=True)
        o = solve([(c, 0), (c, 1)])
        for lam in LAMS:
            res[f"A_{cn}_lam{lam}"] = o[lam][1:].astype(np.float32)
        A = o[LAM][1:]
        res[f"A_{cn}"] = A.astype(np.float32)
        res[f"beta0_{cn}"] = o[LAM][0].astype(np.float32)
        res[f"se_{cn}"] = o["se"].astype(np.float32)
        res[f"N_{cn}"] = np.int64(o["N"])
        res[f"ncell_{cn}"] = o["ncell"].astype(np.int32)
        ont = A[np.arange(nT), tgt_ix].astype(np.float64)
        se_ont = o["se"][np.arange(nT), tgt_ix].astype(np.float64)
        zt = ont / np.maximum(se_ont, 1e-12)
        res[f"ontarget_{cn}"] = ont.astype(np.float32)
        res[f"ontarget_z_{cn}"] = zt.astype(np.float32)
        res[f"ontarget_p_{cn}"] = norm.sf(-zt).astype(np.float32)
        nt_mean = sum(acc[(c, h)]["sy_nt"] for h in (0, 1)) / max(sum(acc[(c, h)]["n_nt"] for h in (0, 1)), 1)
        res[f"nt_only_mean_{cn}"] = nt_mean.astype(np.float32)
        res[f"nt_only_n_{cn}"] = np.int64(sum(acc[(c, h)]["n_nt"] for h in (0, 1)))
        print(cn, "N", o["N"], "median cells/target", float(np.median(o["ncell"])), "targets ncell>=10:", int((o["ncell"] >= 10).sum()),
              "on-target KD median", float(np.median(ont)), "frac<0", float((ont < 0).mean()), "p<0.05", int((res[f'ontarget_p_{cn}'] < 0.05).sum()), flush=True)
    res["qc"] = np.array(qc)
    np.savez_compressed(DATA / "jurkat_logfc_5116.npz", **res)
    print("wrote", DATA / "jurkat_logfc_5116.npz", "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--merge":
        merge()
    elif len(sys.argv) > 1 and sys.argv[1] == "--chan":
        TMP.mkdir(parents=True, exist_ok=True)
        do_channel(int(sys.argv[2]))
    else:
        print("usage: 56_jurkat_parse.py --chan N | --merge")
