"""Shared panel effect-matrix loaders for v11 (C/E scripts).

Reconstructs target x 5116 effect matrices exactly as in 02_code/scripts/v11/A/06_panels13_c0c1.py
(same loaders as v10: 54_v3_upgrades.py, 55_v4_panels.py, 61_gse278572_panel.py).
Returns dicts; nothing is written.
"""
from __future__ import annotations

import glob
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v11_common as C
import pb_paths


def load_freimer(z):
    """Y2: (3 donors, 22 targets, 5116)."""
    return z["Y2"].astype(np.float64)


def load_gse271788(sym, z):
    """Returns dict(per_donor={donor: (targets, E)}, common_targets, E_mean)."""
    G = len(sym)
    G271788 = pb_paths.GSE271788_COUNTS
    with gzip.open(G271788, "rt") as f:
        f.readline()
        cols = f.readline().rstrip("\n").split("\t")
        samps = cols[6:]
        ids, rows = [], []
        for line in f:
            fs = line.rstrip("\n").split("\t")
            ids.append(fs[0].split(".")[0])
            rows.append(np.array(fs[6:], dtype=np.float64))
    Mc = np.stack(rows)
    id2ix = {g: i for i, g in enumerate(ids)}
    ens = [str(x).split(".")[0] for x in z["ens2"]]
    ax = np.array([id2ix[g] for g in ens])
    pat = re.compile(r"Donor_(\d+)_([A-Za-z0-9]+)_?(\d*)_?(\d*)\.dedup\.bam")
    meta = pd.DataFrame([(pat.search(s).group(1), pat.search(s).group(2)) for s in samps], columns=["donor", "target"])
    lib = Mc.sum(0)
    Xg = np.log2(Mc[ax] / lib[None, :] * np.median(lib) + 1.0)
    per = {}
    for dn in sorted(meta.donor.unique()):
        m = (meta.donor == dn).to_numpy()
        ix_c = np.flatnonzero(m & (meta.target == "AAVS1").to_numpy())
        cm = Xg[:, ix_c].mean(1)
        tg = [t for t in sorted(set(meta.target[m])) if t != "AAVS1"]
        Am = np.zeros((len(tg), G))
        for i, t in enumerate(tg):
            ix_t = np.flatnonzero(m & (meta.target == t).to_numpy())
            Am[i] = Xg[:, ix_t].mean(1) - cm
        per[dn] = (np.array(tg), Am)
    return dict(per_donor=per, common=["1", "3"])


def load_gse218985(sym):
    """Returns dict(donor -> DataFrame targets x 5116)."""
    EXT = C.EXT
    BASE = EXT / "gse218985"

    def donor_pseudobulk(dd):
        feat = pd.read_csv(BASE / dd / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
        Mm = mmread(BASE / dd / "matrix.mtx.gz").tocsc()
        gi = np.flatnonzero(feat.type.to_numpy() == "CRISPR Guide Capture")
        gene_i = np.flatnonzero(feat.type.to_numpy() == "Gene Expression")
        Gc = Mm[gi].toarray()
        tot = Gc.sum(0); am = Gc.argmax(0); mx = Gc.max(0)
        ok = (tot >= 2) & (mx >= 0.5 * tot)
        lab = feat.name.to_numpy()[gi][am][ok]
        Gg = Mm[gene_i][:, ok].tocsc()
        gsym = feat.name.to_numpy()[gene_i]
        first = {}
        for i_, s_ in enumerate(gsym):
            if s_ not in first:
                first[s_] = i_
        rows = np.array([first.get(s_, -1) for s_ in sym])
        lib = np.asarray(Gg.sum(0)).ravel()
        P = {}
        for g in sorted(set(lab)):
            cols = np.flatnonzero(lab == g)
            if len(cols) < 5:
                continue
            v = np.asarray(Gg[:, cols].sum(1)).ravel() / lib[cols].sum() * 1e4
            vv = np.log2(v[rows.clip(0)] + 1.0); vv[rows < 0] = 0.0
            P[g] = vv
        P = pd.DataFrame(P).T
        ntg = [g for g in P.index if g.startswith("NT_")]
        base = P.loc[ntg].mean(0)
        tgts = {}
        for g in P.index:
            if g.startswith("NT_"):
                continue
            tg = g.rsplit("_", 1)[0]
            tgts.setdefault(tg, []).append(P.loc[g] - base)
        T = pd.DataFrame({tg: pd.concat(v, axis=1).mean(1) for tg, v in tgts.items()}).T
        return T

    return {dd: donor_pseudobulk(dd) for dd in ["D1", "D2", "D3"]}


def load_gse314342_bulk(sym):
    EXT = C.EXT
    BULK = EXT / "gse314342_geo"

    def load_bulk(f):
        df = pd.read_csv(f, usecols=lambda c: c in ("gene_id", "gene_name") or c.endswith("_cpm"))
        cols = [c for c in df.columns if c.endswith("_cpm")]
        syms = df["gene_name"].astype(str).to_numpy()
        out = {}
        for j, c in enumerate(cols):
            s = pd.Series(df[c].to_numpy(float), index=syms); s = s[~s.index.duplicated()]
            out[c[:-4]] = s.reindex(sym).fillna(0.0).to_numpy(float)
        return out

    allv = {}
    for f in sorted(glob.glob(str(BULK / "*.csv.gz"))):
        if "Tact_cluster" in f:
            continue
        allv.update(load_bulk(f))
    lab = pd.DataFrame({"lab": list(allv.keys())})
    lab["donor"] = lab.lab.str.extract(r"(Donor[A-Za-z0-9]+)")
    lab["target"] = lab.lab.str.extract(r"_(NTC\d*|[A-Z0-9]+(?:-\d+)?)$")[0].str.replace(r"-\d+$", "", regex=True)
    lab["is_ntc"] = lab.target.str.startswith("NTC")
    L = np.stack([np.log2(allv[l] + 1.0) for l in lab.lab])
    recs = {}
    for dn, g in lab.groupby("donor"):
        idx = g.index.to_numpy(); ntc = idx[g.is_ntc.to_numpy()]
        if len(ntc) == 0:
            continue
        base = L[ntc].mean(0)
        for tg, gg in g[~g.is_ntc].groupby("target"):
            recs.setdefault(tg, {})[dn] = L[gg.index.to_numpy()].mean(0) - base
    bt = sorted(recs)
    Ab = np.stack([np.stack(list(recs[tg].values())).mean(0) for tg in bt])
    return Ab, np.array(bt)


def load_jurkat():
    S6 = np.load(C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    J5 = np.load(C.D / "jurkat_logfc_5116.npz", allow_pickle=True)
    return S6, J5


def load_gse278572(sym):
    """Returns dict with cell arrays, sparse axis matrix, targets, states and an effects function."""
    G = len(sym)
    sym2ix = {s: i for i, s in enumerate(sym)}
    cells = np.load(C.D / "gse278572_cells.npz", allow_pickle=True)
    NFEAT = 36807
    feat = pd.read_csv(C.EXT / "gse278572" / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
    col2axis = np.full(NFEAT, -1, dtype=np.int32)
    for f_, (nm, ty) in enumerate(zip(feat["name"].astype(str), feat["type"].astype(str))):
        if ty == "Gene Expression" and nm in sym2ix:
            col2axis[f_] = sym2ix[nm]
    Mm = csr_matrix((cells["data"], cells["indices"], cells["indptr"]), shape=tuple(cells["shape"]))
    cols = col2axis[np.asarray(Mm.indices)]
    ok = cols >= 0
    rows_ = np.repeat(np.arange(Mm.shape[0]), np.diff(Mm.indptr))[ok]
    A_ax = csr_matrix((Mm.data[ok].astype(np.float32), (rows_, cols[ok])), shape=(Mm.shape[0], G))
    state = cells["state"]; tgt_ix = cells["tgt_ix"]; is_nt = cells["is_nt"].astype(bool)
    targets278 = [str(x) for x in cells["targets"]]
    nT = len(targets278)
    states = [str(x) for x in cells["states"]]
    hto = cells["hto"]
    fc = np.array([str(x) for x in cells["feature_call"]])

    def effects(cm):
        Xt = A_ax[cm]
        ti = tgt_ix[cm]; nt_m = is_nt[cm]
        nt_sum = np.asarray(Xt[nt_m].sum(0)).ravel().astype(np.float64)
        nt_lib = max(float(np.asarray(Xt[nt_m].sum(1)).sum()), 1.0)
        nt_l = np.log2(nt_sum / nt_lib * 1e4 + 1.0)
        E = np.zeros((nT, G)); ncell = np.zeros(nT, dtype=int)
        for t in range(nT):
            mt = ti == t
            ncell[t] = int(mt.sum())
            if ncell[t] == 0:
                E[t] = np.nan
                continue
            s_ = np.asarray(Xt[mt].sum(0)).ravel().astype(np.float64)
            l_ = max(float(np.asarray(Xt[mt].sum(1)).sum()), 1.0)
            E[t] = np.log2(s_ / l_ * 1e4 + 1.0) - nt_l
        return E, ncell

    return dict(effects=effects, state=state, tgt_ix=tgt_ix, is_nt=is_nt, targets=np.array(targets278),
                states=states, hto=hto, feature_call=fc, n_cells=int(A_ax.shape[0]))


def load_all_small(sym, z):
    """Load the small-sample panels needed by E3/C1: Freimer (3 donors), GSE314342 (9), GSE271788 (84),
    GSE218985 (3 donors, pooled 24), GSE278572 (4 states x 28). Returns dict name -> dict(E, targets, extra)."""
    out = {}
    Y2 = load_freimer(z)
    out["Freimer 22-target"] = dict(E=Y2.mean(0), targets=np.array([str(x) for x in z["t22"]]) if "t22" in z.files else None, donors=Y2)
    Ab, bt = load_gse314342_bulk(sym)
    out["GSE314342 bulk arrayed"] = dict(E=Ab, targets=bt)
    g13 = load_gse271788(sym, z)
    per = g13["per_donor"]
    tg_all = sorted(set(per["1"][0]) & set(per["3"][0]))
    E13 = np.zeros((len(tg_all), len(sym)))
    for dn in ["1", "3"]:
        tg, Am = per[dn]
        idx = [list(tg).index(x) for x in tg_all]
        E13 += Am[idx]
    E13 /= 2
    out["GSE271788 bulk KO"] = dict(E=E13, targets=np.array(tg_all), per_donor=per)
    don = load_gse218985(sym)
    common = sorted(set.intersection(*[set(T.index) for T in don.values()]))
    A218 = np.stack([don[dd].loc[common].to_numpy() for dd in ["D1", "D2", "D3"]]).mean(0)
    out["GSE218985 CD8 CRISPRi"] = dict(E=A218, targets=np.array(common), donors=don)
    g278 = load_gse278572(sym)
    for s_, st in enumerate(g278["states"]):
        E, ncell = g278["effects"](g278["state"] == s_)
        okrow = ~np.isnan(E).any(1)
        out[f"GSE278572 {st}"] = dict(E=E[okrow], targets=g278["targets"][okrow], cells=g278, state_idx=s_)
    return out
