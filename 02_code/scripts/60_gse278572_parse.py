"""Step 60 — GSE278572 (Arce et al. primary human CD4 Perturb-CITE-seq, 28 targets x 2 guides, 4 states) prep
for the C streaming MatrixMarket filter (02_code/c/mtx_parse.c).

Builds, from the GEO metadata files only (no matrix needed):
  01_data/derived/gse278572_prep/rowmap.bin      int32[36808]  (1-based row: 0 ignore, 1 GEX non-axis, 2 GEX axis, 3 MT (13 MT- genes; none on the axis), 4..7 HTO0..3)
  01_data/derived/gse278572_prep/cand_cols.bin   int32[nCand]  0-based column indices of single-guide cells (calls.csv num_features==1)
  01_data/derived/gse278572_prep/cand_meta.npz   barcode, guide feature id, target gene, is_nt
Then the filter is run as
  pigz -dc GSE278572_matrix.mtx.gz | mtx_parse rowmap.bin cand_cols.bin nCand outprefix
and `--post` (after the C filter) applies QC + HTO demultiplexing and writes
  01_data/derived/gse278572_cells.npz: per-cell umi, ngenes, mt, hto(4), state (0 Rest-Teff, 1 Rest-Treg,
  2 Stim-Teff, 3 Stim-Treg; -1 = fail), guide index, target index (-1 NT), and the axis-gene count matrix
  (cells x 5116, uint16) for QC-passing demultiplexed single-guide cells.

Usage: 60_gse278572_parse.py --prep | --post <outprefix>
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT / "01_data" / "derived"
PREP = D / "gse278572_prep"
EXT = ROOT / "01_data" / "raw_ext" / "gse278572"
NFEAT = 36807
HTO_ROWS = (36804, 36805, 36806, 36807)  # HTO_1 Resting_Treg ... HTO_4 Stimulated_Teff (1-based)
HTO_NAMES = ["Resting_Treg", "Stimulated_Treg", "Resting_Teff", "Stimulated_Teff"]
STATES = ["Resting-Teff", "Resting-Treg", "Stimulated-Teff", "Stimulated-Treg"]
QC_NGENES, QC_UMI, QC_MT = 500, 1000, 15.0
HTO_MARGIN, HTO_TOP_RAW = 0.45, 15


def read_features():
    f = pd.read_csv(EXT / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
    assert len(f) == NFEAT, len(f)
    return f


def read_calls():
    c = pd.read_csv(EXT / "calls.csv.gz")
    return c


def prep():
    PREP.mkdir(parents=True, exist_ok=True)
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    f = read_features()
    rowmap = np.zeros(NFEAT + 1, dtype=np.int32)
    gex = f.index[f["type"] == "Gene Expression"].to_numpy() + 1
    assert gex[0] == 1 and gex[-1] == 36601 and len(gex) == 36601
    axis_n = 0; mt_n = 0
    for r in gex:
        nm = str(f.at[r - 1, "name"])
        if nm in sym2ix:
            rowmap[r] = 2; axis_n += 1
        elif nm.startswith("MT-"):
            rowmap[r] = 3; mt_n += 1
        else:
            rowmap[r] = 1
    for r in HTO_ROWS:
        assert f.at[r - 1, "id"].startswith("HTO_"), f.at[r - 1, "id"]
        rowmap[r] = 4 + HTO_ROWS.index(r)
    rowmap.tofile(PREP / "rowmap.bin")
    bc = pd.read_csv(EXT / "barcodes.tsv.gz", header=None, names=["barcode"])
    bc["col"] = np.arange(len(bc))
    c = read_calls()
    single = c[c["num_features"] == 1].copy()
    # guide feature id -> target gene
    gfeat = f[(f["type"] == "CRISPR Guide Capture")].copy()
    assert len(gfeat) == 65, len(gfeat)
    gfeat["target"] = gfeat["name"].str.rsplit("_", n=1).str[0]
    gfeat["is_nt"] = gfeat["target"].str.startswith("Non-Targeting")
    gmap = gfeat.set_index("id")
    single["target"] = single["feature_call"].map(gmap["target"])
    single["is_nt"] = single["feature_call"].map(gmap["is_nt"])
    missing = single["target"].isna()
    print(f"calls rows {len(c)}, single-feature {len(single)}, unmapped feature_call {int(missing.sum())}", flush=True)
    single = single[~missing].merge(bc, left_on="cell_barcode", right_on="barcode", how="inner")
    single = single.sort_values("col")
    cand = single["col"].to_numpy(np.int32)
    cand.tofile(PREP / "cand_cols.bin")
    tgts = sorted(t for t in single["target"].unique() if not t.startswith("Non-Targeting"))
    t2i = {t: i for i, t in enumerate(tgts)}
    tgt_ix = np.array([-1 if nt else t2i[t] for t, nt in zip(single["target"], single["is_nt"])], dtype=np.int32)
    np.savez(PREP / "cand_meta.npz", nCand=len(cand), barcode=single["cell_barcode"].to_numpy(str),
             feature_call=single["feature_call"].to_numpy(str), target=single["target"].to_numpy(str),
             is_nt=single["is_nt"].to_numpy(bool), tgt_ix=tgt_ix, targets=np.array(tgts),
             axis_rows=np.flatnonzero(rowmap == 2), genes=np.array(sym))
    print(f"rowmap axis rows {axis_n}, MT rows {mt_n}, cand cols {len(cand)} (NT {int(single['is_nt'].sum())}, targets {len(tgts)}), "
          f"axis target genes present {sum(t in sym2ix for t in tgts)}/{len(tgts)}", flush=True)
    print("guide feature_call counts:", single["target"].value_counts().to_dict(), flush=True)


def post(outprefix):
    outprefix = Path(outprefix)
    m = np.load(PREP / "cand_meta.npz", allow_pickle=True)
    nCand = int(m["nCand"])
    umi = np.fromfile(str(outprefix) + ".umi", dtype=np.int64)
    ng = np.fromfile(str(outprefix) + ".ngenes", dtype=np.int32)
    mt = np.fromfile(str(outprefix) + ".mt", dtype=np.int64)
    hto = np.fromfile(str(outprefix) + ".hto", dtype=np.int32).reshape(nCand, 4)
    ptr = np.fromfile(str(outprefix) + ".ptr", dtype=np.int64)
    gidx = np.fromfile(str(outprefix) + ".gidx", dtype=np.uint16)
    gcnt = np.fromfile(str(outprefix) + ".gcnt", dtype=np.int32)
    assert len(umi) == nCand and len(ptr) == nCand + 1
    print(f"loaded {nCand} candidate cells, kept nz {len(gidx)}", flush=True)
    # HTO CLR demultiplexing (as in the original preprocessing: log1p, row-centred CLR, top-1 vs top-2 margin, top raw)
    hl = np.log1p(hto.astype(np.float64))
    clr = hl - hl.mean(1, keepdims=True)
    order = np.argsort(-clr, axis=1)
    top1 = order[:, 0]; top2 = order[:, 1]
    v1 = clr[np.arange(nCand), top1]; v2 = clr[np.arange(nCand), top2]
    margin = v1 - v2
    topraw = hto[np.arange(nCand), top1]
    demux = (margin >= HTO_MARGIN) & (topraw >= HTO_TOP_RAW)
    pct_mt = 100.0 * mt / np.maximum(umi, 1)
    qc = (ng >= QC_NGENES) & (umi >= QC_UMI) & (pct_mt < QC_MT)
    state = np.where(demux, top1, -1).astype(np.int8)
    # map HTO index (0 Resting_Treg, 1 Stimulated_Treg, 2 Resting_Teff, 3 Stimulated_Teff) to STATES order
    hto2state = {0: 1, 1: 3, 2: 0, 3: 2}
    state = np.array([hto2state[int(s)] if s >= 0 else -1 for s in state], dtype=np.int8)
    keep = qc & demux
    tgt_ix = m["tgt_ix"].astype(np.int32)
    print(f"QC pass {int(qc.sum())} ({qc.mean():.3f}); demux pass {int(demux.sum())} ({demux.mean():.3f}); both {int(keep.sum())}", flush=True)
    for s in range(4):
        print(f"  state {STATES[s]}: {int((keep & (state == s)).sum())}", flush=True)
    # build sparse axis-gene count matrix for kept cells
    rows = np.repeat(np.arange(nCand, dtype=np.int64), np.diff(ptr))
    sel = keep[rows]
    rr = rows[sel]; gg = gidx[sel].astype(np.int64); cc = gcnt[sel].astype(np.int32)
    M = sp.csr_matrix((cc.astype(np.float32), (rr, gg)), shape=(nCand, NFEAT))
    M = M[keep]
    np.savez_compressed(D / "gse278572_cells.npz", umi=umi[keep], ngenes=ng[keep], mt=mt[keep], hto=hto[keep],
                        state=state[keep], tgt_ix=tgt_ix[keep], target=m["target"][keep], feature_call=m["feature_call"][keep],
                        is_nt=m["is_nt"][keep], barcode=m["barcode"][keep], targets=m["targets"], genes=m["genes"],
                        indptr=M.indptr, indices=M.indices.astype(np.uint16), data=M.data.astype(np.uint16),
                        shape=np.array(M.shape), axis_rows=m["axis_rows"], states=np.array(STATES))
    print("wrote", D / "gse278572_cells.npz", M.shape, M.nnz, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--prep":
        prep()
    elif len(sys.argv) > 2 and sys.argv[1] == "--post":
        post(sys.argv[2])
    else:
        print("usage: 60_gse278572_parse.py --prep | --post <outprefix>")
