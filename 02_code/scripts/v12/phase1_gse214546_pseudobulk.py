#!/usr/bin/env python3
"""v12 phase 1: build donor pseudobulk for GSE214546 scRNA-seq h5 files."""
import json, re, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy.sparse import csc_matrix

ROOT = Path("/home/sine/ProB")
RAW = ROOT / "01_data/raw_ext/v12_cohorts"
H5 = RAW / "gse214546/h5"
OUT = RAW / "gse214546"

def main():
    t0 = time.time()
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=True)
    sym2 = [str(x) for x in z["sym2"]]; ens2 = [str(x) for x in z["ens2"]]
    ens_to_axis = {e: i for i, e in enumerate(ens2)}
    sm = pd.read_csv(H5 / "samples.csv")
    rows = []; mats = []; coverage_genes = set()
    for i, r in sm.iterrows():
        fp = H5 / r["out"]
        if not fp.exists() or fp.stat().st_size < 100000:
            print("MISSING", fp, flush=True); continue
        with h5py.File(fp, "r") as f:
            labels = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["matrix/observations/seurat_pbmc_type"][:]])
            sel = np.where(np.isin(labels, ["CD4 Naive", "CD4 Memory"]))[0]
            n_cd4 = int(len(sel))
            if n_cd4 == 0:
                print("NO_CD4", r["title"], flush=True); continue
            shape = tuple(int(x) for x in f["matrix/shape"][:])
            n_genes, n_cells = shape
            data = f["matrix/data"][:]
            indices = f["matrix/indices"][:]
            indptr = f["matrix/indptr"][:]
            gid = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["matrix/features/id"][:]])
        rowmap = np.array([ens_to_axis.get(g.split(".")[0], -1) for g in gid], dtype=np.int32)
        M = csc_matrix((data.astype(np.float32), indices.astype(np.int32), indptr.astype(np.int32)), shape=(n_genes, n_cells))
        Msel = M[:, sel]
        keep = rowmap >= 0
        if keep.any():
            M2 = Msel[keep, :]
            vec = np.asarray(M2.sum(axis=1)).ravel()
            ax = rowmap[keep]
            pb = np.zeros(len(ens2), dtype=np.float32)
            np.add.at(pb, ax, vec)
        else:
            pb = np.zeros(len(ens2), dtype=np.float32)
        coverage_genes.update(np.where(pb > 0)[0].tolist())
        mats.append(pb)
        m = re.search(r"_(B\d+)", str(r["title"]))
        rows.append(dict(donor_id=str(r["subject_id"]), age=float(r["age"]), sex=str(r["Sex"]),
                         n_cd4_cells=n_cd4, batch=(m.group(1) if m else ""),
                         gsm=str(r["gsm"]), race=str(r.get("race", "")),
                         n_cells_total=n_cells))
        print("processed", i+1, r["subject_id"], "cd4", n_cd4, "elapsed", round(time.time()-t0,1), flush=True)
    meta = pd.DataFrame(rows)
    meta = meta[meta.n_cd4_cells >= 50].copy()
    keep_idx = [i for i, r in enumerate(rows) if r["donor_id"] in set(meta.donor_id)]
    mat = np.vstack([mats[i] for i in keep_idx]).astype(np.float32)
    meta = meta.sort_values("donor_id").reset_index(drop=True)
    # reorder mat to match sorted meta
    order = {d: i for i, d in enumerate([rows[i]["donor_id"] for i in keep_idx])}
    mat = np.vstack([mat[order[d]] for d in meta.donor_id])
    stats = dict(n_donors=int(len(meta)), age_min=float(meta.age.min()), age_max=float(meta.age.max()),
                 age_span=float(meta.age.max()-meta.age.min()), age_sd=float(meta.age.std(ddof=1)),
                 n_cells_total=int(meta.n_cd4_cells.sum()))
    print("stats", stats, flush=True)
    assert stats["n_donors"] >= 25 and stats["age_span"] >= 25 and stats["age_sd"] >= 8.0, stats
    cov = int((mat.sum(axis=0) > 0).sum())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pseudobulk_counts.npz", counts=mat,
                        donor_id=meta.donor_id.astype(str).to_numpy(),
                        sym2=np.array(sym2), ens2=np.array(ens2))
    meta.to_csv(OUT / "donor_meta.csv", index=False)
    sha = hashlib.sha256((OUT / "pseudobulk_counts.npz").read_bytes()).hexdigest()
    info = dict(cohort_key="GSE214546", source="GEO GSE214546 naive T cell aging scRNA-seq",
                accession="GSE214546", doi="10.1038/s41590-025-02241-4",
                platform="scRNA-seq (10x 5' / TEA-seq; processed labeled h5)", platform_group="scRNA-seq",
                ancestry="Mixed (Caucasian/African American/Other)", value_type="raw counts (CD4 Naive+Memory cells summed)",
                cell_type="CD4 Naive + CD4 Memory T cells", n_donors=stats["n_donors"],
                age_min=stats["age_min"], age_max=stats["age_max"], age_span=stats["age_span"],
                age_sd=stats["age_sd"], n_cells_total=stats["n_cells_total"],
                gene_coverage=cov, mapped_genes=len(ens_to_axis),
                notes="48 healthy donors with known age; CD4 Naive and CD4 Memory cells; >=50 CD4 cells/donor",
                elapsed_sec=round(time.time()-t0,1), sha256_npz=sha)
    (OUT / "cohort_info.json").write_text(json.dumps(info, indent=2))
    print("DONE", json.dumps(info), flush=True)

if __name__ == "__main__":
    main()
