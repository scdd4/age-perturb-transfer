"""Step 10 — rebuild arrays.npz for project B from the original releases on S1.

Inputs (read-only; roots configured in 02_code/src/pb_paths.py or via environment variables):
  Freimer RNA/ATAC counts: <PROB_RAW_ROOT>/GSE171677, <PROB_RAW_ROOT>/GSE171736
  Zhu aging signature:     <PROB_ZHU_SUPPL_DIR>/CD4T_aging_signature_DE_results_full.suppl_table.csv
  Zhu log_fc per donor-pair: <PROA_RESPONSES>  (hashes checked vs DATA_MANIFEST)
  GSE78840 matrix / GPL10558 annot / GSE59065 matrix: <PROB_ROOT>/01_data/raw_download

Outputs: <PROB_ROOT>/01_data/derived/arrays.npz and build_audit.json
"""
import csv
import gzip
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402
OUT = ROOT / "01_data" / "derived"
RAW = pb_paths.RAW_ROOT
DL = ROOT / "01_data" / "raw_download"
PROA = pb_paths.PROA_RESPONSES


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def source(n, tail):
    return RAW / f"GSE{n}" / f"GSE{n}_{tail}.gz"


def table(name):
    return pd.read_csv(RAW / "GSE314342_czi" / "suppl_tables" / name)


def load_zhu_rows():
    """Reconstruct the external_rows layout from ProA responses.npz (sha-verified)."""
    z = np.load(PROA, allow_pickle=False)
    pairs = [str(p) for p in z["zhu_pair"]]
    ens = np.array([str(g) for g in z["zhu_gene_" + pairs[0]]])
    for p in pairs[1:]:
        assert [str(g) for g in z["zhu_gene_" + p]] == list(ens)
    use = [pairs[0], pairs[-1]]
    rows = {}
    for i, p in zip([0, 5], use):
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            tg = [str(t) for t in z[f"zhu_target_{p}_{cond}"]]
            mat = z[f"zhu_{p}_{cond}"].astype(np.float64)
            for ti, t in enumerate(tg):
                rows[f"{cond}_{i}_{t}"] = mat[ti]
    return ens, rows, pairs, use


def main():
    ds = ["1", "3", "4"]
    bands = ["RNA", "ATAC"]
    mats = []
    maps = []
    stats = {}
    qc = []
    depths = []
    for label, file in zip(bands, [source(171677, "RNA_UMI_dedup_counts.txt"),
                                    source(171736, "ATAC_counts.txt")]):
        with gzip.open(file, "rt") as f:
            header = f.readline().strip().split("\t")[6:]
        assert len(set(header)) == len(header)
        tb = pd.read_csv(file, sep="\t", usecols=header, dtype=np.float64)
        assert list(tb) == header
        counts = tb.to_numpy().T
        assert np.isfinite(counts).all() and np.min(counts) >= 0
        cpm = 1e6 * counts / counts.sum(axis=1, keepdims=True)
        ctrl = [i for i, x in enumerate(header) if "_AAVS1_" in x]
        keep = (cpm[ctrl] >= 1).sum(axis=0) >= int(np.ceil(len(ctrl) / 2))
        x = np.log2(cpm[:, keep] + 1)
        m = {}
        desc = {}
        for d in ds:
            ids = [i for i in ctrl if header[i].startswith("Donor_" + d + "_")]
            tr = {v.split("_", 2)[2]: i for i, v in enumerate(header)
                  if v.startswith("Donor_" + d + "_") and i not in ctrl}
            m[d] = {t: x[i] - x[ids].mean(axis=0) for t, i in tr.items()}
            desc[d] = [len(ids), len(tr)]
        cc = [i for i in ctrl if not (label == "RNA" and header[i] == "Donor_4_AAVS1_6")]
        k = (cpm[cc] >= 1).sum(axis=0) >= int(np.ceil(len(cc) / 2))
        qc.append({d: {name: np.log2(cpm[header.index("Donor_" + d + "_" + name), k] + 1)
                       for name in m[d]} for d in ds})
        depths.append({d: {name: np.log(counts[header.index("Donor_" + d + "_" + name)].sum())
                           for name in m[d]} for d in ds})
        stats[label + "_QC_nfeat"] = int(k.sum())
        mats.append(m)
        maps.extend(set(m[d]) for d in ds)
        stats[label] = {"matrix_rows": len(tb), "features_kept": int(keep.sum()),
                        "columns": len(header), "controls_and_ko_by_donor": desc}
        del counts, tb, cpm, x
    pool = set.union(*maps)
    common = sorted(set.intersection(*maps))
    n = len(common)
    stats.update(complete_ko=common, union_ko=sorted(pool),
                 missing={lab + "_" + d: sorted(pool - set(m[d]))
                          for lab, m in zip(bands, mats) for d in ds})
    assert n == 22
    raw = np.array([[v @ v.T for d in ds for v in [np.stack([m[d][t] for t in common])]]
                    for m in mats])

    sig = table("CD4T_aging_signature_DE_results_full.suppl_table.csv")
    coef = table("aging_prediction_condition_comparison_regulator_coefficients.csv")
    assert sig.variable.is_unique and np.isfinite(sig.zscore).all() and sig.contrast.nunique() == 1

    file = RAW / "GSE171677" / "GSE171677_RNA_UMI_dedup_counts.txt.gz"
    a = pd.read_csv(file, sep="\t", usecols=lambda x: x == "Geneid" or x.startswith("Donor_"))
    genes = a.pop("Geneid").str.split(".").str[0]
    r = a.to_numpy(dtype=float)
    c = r / r.sum(axis=0) * 1e6
    cid = [i for i, x in enumerate(a) if "_AAVS1_" in x and x != "Donor_4_AAVS1_6"]
    keep = ((c[:, cid] >= 1).sum(axis=1) >= int(np.ceil(len(cid) / 2))) & ~genes.duplicated(keep=False).to_numpy()
    g = sig.loc[~sig.gene_name.isin(pool)].set_index("variable")
    keep = keep & genes.isin(g.index).to_numpy()
    g = g.loc[genes[keep]]
    z = np.abs(g.zscore.to_numpy())
    ns = int(np.floor(len(z) * .10))
    active = np.argsort(-z, kind="stable")[:ns]

    x = np.log2(1 + c[keep])
    ctrl = x[:, cid]
    Y = np.stack([x[:, [a.columns.get_loc("Donor_" + d + "_" + t) for t in common]].T for d in ds])
    Y -= Y.mean(axis=1, keepdims=True)

    ens, D, pairs, use = load_zhu_rows()

    def samples(k):
        p = DL / f"GSE{k}_series_matrix.txt.gz"
        text = zlib.decompressobj(31).decompress(p.read_bytes()).decode(errors="replace")
        assert "!series_matrix_table_begin" in text
        body = text.split("!series_matrix_table_begin")[0].splitlines()

        def vals(s):
            return next(csv.reader([s], delimiter="\t"))[1:]

        title = vals(next(s for s in body if s.startswith("!Sample_title")))
        dat = [{"title": t} for t in title]
        for s in body:
            if s.startswith("!Sample_characteristics_ch1"):
                for dd, v in zip(dat, vals(s), strict=True):
                    key, mark, value = v.partition(": ")
                    if mark:
                        dd[key.lower()] = value
            if s.startswith("!Sample_description") and str(k) == "246337":
                for dd, v in zip(dat, vals(s), strict=True):
                    dd["desc"] = v
        return dat

    u = {"m": samples(59065), "e": samples(78840),
         "enc": lambda df, names: np.c_[np.ones(len(df)), pd.get_dummies(df[names], drop_first=True).to_numpy(float)]}
    ever = set(s["title"].split("_")[1].split()[0] for s in u["m"])
    samples_e = u["e"]
    info = pd.DataFrame(samples_e)
    with gzip.open(DL / "GSE78840_series_matrix.txt.gz", "rt", errors="replace") as fh:
        for pos, line in enumerate(fh):
            if line.startswith("!Sample_title"):
                assert next(csv.reader([line], delimiter="\t"))[1:] == info.title.to_list()
            if line.startswith("!Sample_geo_accession"):
                info["gsm"] = next(csv.reader([line], delimiter="\t"))[1:]
            if line.startswith("!series_matrix_table_begin"):
                break
    cd = info[info.title.str.contains("_CD4 ")].copy()
    n0 = len(cd)
    cd = cd[~cd.title.str.split("_").str[1].isin(ever)]
    assert cd.title.is_unique
    cd.age = cd.age.astype(float)
    X = u["enc"](cd, ["gender", "sentrix.barcode", "sample.section"])
    age = cd.age.to_numpy() / 10
    W = np.c_[X, age]
    h = age - X @ np.linalg.pinv(X) @ age
    lab = pd.read_csv(DL / "GPL10558.annot.gz", compression="gzip", sep="\t", skiprows=28,
                      usecols=["ID", "Gene symbol"], quoting=csv.QUOTE_NONE)
    lab = lab[lab.ID.str.startswith("ILMN_") & lab["Gene symbol"].notna()]
    lab = lab[~lab.ID.duplicated(keep=False)]
    df = pd.read_csv(DL / "GSE78840_series_matrix.txt.gz", compression="gzip", sep="\t",
                     skiprows=pos + 1, index_col=0, usecols=["ID_REF", *cd.gsm], low_memory=False)
    df = df.loc[df.index.str.startswith("ILMN_"), cd.gsm]
    assert len(df) == 38839, len(df)
    df = df.join(lab.set_index("ID"), how="left").groupby("Gene symbol").median().dropna()
    ix2 = np.flatnonzero(g.gene_name.isin(df.index) & ~g.gene_name.duplicated(keep=False) & g.index.isin(ens))
    signals = df.loc[g.gene_name.iloc[ix2]].to_numpy().T
    B = signals.T @ h / (h @ h)
    err = signals - W @ np.linalg.pinv(W) @ signals
    tr = B * np.sqrt((len(cd) - np.linalg.matrix_rank(W)) * (h @ h) / (err ** 2).sum(0))
    assert np.isfinite(tr).all()

    ix = np.flatnonzero(g.index.isin(ens))
    Y2 = Y[:, :, ix2]
    R0 = Y2 @ Y2.transpose(0, 2, 1)
    Z1 = g.zscore.to_numpy()[ix2]
    print("sizes", raw.shape, Y.shape, len(cd), len(g), len(ix), len(ix2), flush=True)
    print("cor(ref z, GSE78840 t) on ix2:", np.corrcoef(Z1, tr)[0, 1], flush=True)

    groups = {}
    for cc_ in ["Rest", "Stim8hr", "Stim48hr"]:
        tg = sorted([k.split("_", 2)[2] for k in D if k.startswith(cc_ + "_0_")])
        ti = np.array([common.index(t) for t in tg])
        groups[cc_ + "idx"] = ti
        groups[cc_ + "rna"] = np.stack([[D[cc_ + "_" + str(i) + "_" + t][pd.Index(ens).get_indexer(g.index[ix2])]
                                         for t in tg] for i in [0, 5]])
        assert np.isfinite(groups[cc_ + "rna"]).all()
    Q = np.array([[u_ @ u_.T for d in ds for u_ in [np.stack([m[d][t] for t in common])]] for m in qc])
    adj = raw.copy()
    for i, dep in enumerate(depths):
        for j, d in enumerate(ds):
            l = np.array([dep[d][t] for t in common])
            Xd = np.stack([np.ones(n), l], axis=1)
            P = np.eye(n) - Xd @ np.linalg.pinv(Xd)
            adj[i, j] = P @ raw[i, j] @ P

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "arrays.npz", raw=raw,
                        depth=np.array([[[dep[d][t] for t in common] for d in ds] for dep in depths]),
                        Q=Q, adj=adj, R0=R0, Y2=Y2, Z1=Z1, Z2=tr, ctrl=ctrl[ix2],
                        common=common, ens2=np.array(g.index[ix2].tolist()),
                        sym2=np.array(g.gene_name.iloc[ix2].tolist()), **groups)
    audit = {
        "stats": stats,
        "files_sha256_16": {
            "GSE171677_RNA_counts": sha16(source(171677, "RNA_UMI_dedup_counts.txt")),
            "GSE171736_ATAC_counts": sha16(source(171736, "ATAC_counts.txt")),
            "zhu_signature": sha16(RAW / "GSE314342_czi/suppl_tables/CD4T_aging_signature_DE_results_full.suppl_table.csv"),
            "zhu_coef": sha16(RAW / "GSE314342_czi/suppl_tables/aging_prediction_condition_comparison_regulator_coefficients.csv"),
            "proa_responses": sha16(PROA),
            "GSE78840_matrix": sha16(DL / "GSE78840_series_matrix.txt.gz"),
            "GPL10558_annot": sha16(DL / "GPL10558.annot.gz"),
            "GSE59065_matrix": sha16(DL / "GSE59065_series_matrix.txt.gz"),
        },
        "GSE78840": {"n_cd4_all": int(n0), "n_excluded_overlap_59065": int(n0 - len(cd)),
                      "n_used": int(len(cd)), "features_gene_symbol": int(signals.shape[1]),
                      "n_predictors": int(W.shape[1]), "rank_W": int(np.linalg.matrix_rank(W)),
                      "age_range": [float(cd.age.min()), float(cd.age.max())]},
        "feature_axis": {"n_ix2": int(len(ix2)), "n_active_top10pct": int(ns),
                         "n_g_kept": int(len(g))},
        "signature_corr_pearson_ix2": float(np.corrcoef(Z1, tr)[0, 1]),
        "zhu_pairs_used": use,
        "panels": {k: [common[i] for i in groups[k + "idx"]] for k in ["Rest", "Stim8hr", "Stim48hr"]},
    }
    (OUT / "build_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in audit.items() if k != "stats"}, indent=2)[:2000])
    print("saved", OUT / "arrays.npz")


if __name__ == "__main__":
    main()
