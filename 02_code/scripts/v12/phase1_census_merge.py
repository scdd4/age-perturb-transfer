#!/usr/bin/env python3
"""v12 phase 1 merge direct Census partial pseudobulk matrices into final cohort files."""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd

CENSUS_VERSION = "2025-11-08"
CD4_TYPES = [
    "CD4-positive, alpha-beta T cell",
    "naive thymus-derived CD4-positive, alpha-beta T cell",
    "central memory CD4-positive, alpha-beta T cell",
    "effector memory CD4-positive, alpha-beta T cell",
    "CD4-positive, alpha-beta memory T cell",
    "CD4-positive, alpha-beta cytotoxic T cell",
    "regulatory T cell",
    "naive regulatory T cell",
    "memory regulatory T cell",
    "CD4-positive, CD25-positive, alpha-beta regulatory T cell",
    "CD4-positive, CD25-positive, CCR4-positive, alpha-beta regulatory T cell",
    "memory CCR4-positive regulatory T cell",
    "natural T-regulatory cell",
    "T follicular regulatory cell",
    "T follicular helper cell",
    "CD4-positive helper T cell",
    "effector CD4-positive, alpha-beta T cell",
    "activated CD4-positive, alpha-beta T cell",
    "activated CD4-positive, alpha-beta T cell, human",
    "effector memory CD4-positive, alpha-beta T cell, terminally differentiated",
    "T-helper 1 cell", "T-helper 2 cell", "T-helper 17 cell", "T-helper 22 cell",
]
COLLECTIONS = {
    "AIDA": dict(collection_id="ced320a1-29f3-47c1-a735-513c7084d508",
                 dataset_ids=["c838aec3-03ef-4398-b882-0e3912abfff0"]),
    "Lupus_HC": dict(collection_id="436154da-bcf1-4130-9c8b-120ff9a888f2",
                     dataset_ids=["218acb0f-9f2f-4f76-b90b-15a4b7c7f629"]),
}

def parse_age(s):
    if not isinstance(s, str): return np.nan
    m = re.search(r"(\d+)\s*-\s*year", s)
    if m: return float(m.group(1))
    m = re.search(r"(\d+)\s*year", s)
    if m: return float(m.group(1))
    return np.nan

def main(key):
    cfg = COLLECTIONS[key]
    out = Path("/home/sine/ProB/01_data/raw_ext/v12_cohorts/census") / key
    d = pd.read_parquet("/home/sine/ProB/04_results/tables/v12/census_obs_cd4.parquet")
    vf = d.dataset_id.isin(cfg["dataset_ids"]) & (d.tissue_general == "blood") & \
         (d.disease == "normal") & (d.is_primary_data == True) & d.cell_type.isin(CD4_TYPES)
    obs = d[vf].copy(); obs["age"] = obs.development_stage.map(parse_age)
    rows = []
    for dn, g in obs.groupby("donor_id", observed=True):
        ages = g.age.dropna().unique()
        if len(ages) == 0: continue
        rows.append(dict(donor_id=dn, age=float(ages[0]), n_cd4_cells=int(len(g)),
                         sex=g.sex.mode().iloc[0], assay=g.assay.mode().iloc[0],
                         suspension_type=g.suspension_type.mode().iloc[0] if "suspension_type" in g else "",
                         self_reported_ethnicity=g.self_reported_ethnicity.mode().iloc[0],
                         dataset_id=g.dataset_id.mode().iloc[0]))
    dm = pd.DataFrame(rows)
    dm = dm[dm.n_cd4_cells >= 50].sort_values("donor_id").reset_index(drop=True)
    files = sorted(out.glob("partial_*.npz"))
    print(key, "merging", [f.name for f in files], flush=True)
    pb = None; total_obs = 0; total_rows = 0
    for f in files:
        z = np.load(f, allow_pickle=True)
        ids = [str(x) for x in z["donor_ids"]]
        assert ids == dm.donor_id.tolist(), (key, f.name, len(ids), len(dm))
        arr = z["pb"].astype(np.float64)
        pb = arr if pb is None else pb + arr
        total_obs += int(z["n_obs"]); total_rows += int(z["n_rows"])
    a = dm.age.to_numpy(float)
    stats = dict(n_donors=int(len(dm)), age_min=float(a.min()), age_max=float(a.max()),
                 age_span=float(a.max() - a.min()), age_sd=float(a.std(ddof=1)),
                 n_cells_total=int(dm.n_cd4_cells.sum()), n_cells_streamed=int(total_obs))
    cov = int((pb.sum(axis=0) > 0).sum())
    z0 = np.load("/home/sine/ProB/01_data/derived/arrays.npz", allow_pickle=True)
    sym2 = [str(x) for x in z0["sym2"]]; ens2 = [str(x) for x in z0["ens2"]]
    np.savez_compressed(out / "pseudobulk_counts.npz", counts=pb.astype(np.float32),
                        donor_id=dm.donor_id.astype(str).to_numpy(),
                        sym2=np.array(sym2), ens2=np.array(ens2))
    dm.to_csv(out / "donor_meta.csv", index=False)
    meta = dict(cohort_key=key, source=f"CZ CELLxGENE Census {CENSUS_VERSION} collection {cfg['collection_id']}",
                accession=cfg["collection_id"], doi="",
                collection_id=cfg["collection_id"], dataset_ids=cfg["dataset_ids"],
                census_version=CENSUS_VERSION, n_donors=stats["n_donors"], age_min=stats["age_min"],
                age_max=stats["age_max"], age_span=stats["age_span"], age_sd=stats["age_sd"],
                n_cells_total=stats["n_cells_total"], n_cells_streamed=stats["n_cells_streamed"],
                gene_coverage=cov, n_rows_read=int(total_rows), n_chunks=len(files),
                assay=dm.assay.mode().iloc[0], ethnicity=dm.self_reported_ethnicity.mode().iloc[0],
                platform="scRNA-seq", platform_group="scRNA-seq",
                value_type="raw counts (CD4+ alpha-beta T subsets summed)",
                ancestry=("Asian" if key == "AIDA" else "European"),
                notes=("AIDA Phase 1 Data Freeze v2 dataset c838aec3 only; v1 dataset b0e547f0 excluded because 20/21 donors overlap (strict donor dedupe)"
                       if key == "AIDA" else "Lupus SLE study healthy controls dataset 218acb0f"),
                stream_method="Census axis_query raw counts; single direct tables() read per dataset; CD4+ cells of eligible donors")
    (out / "cohort_info.json").write_text(json.dumps(meta, indent=2))
    print(key, "DONE", json.dumps(meta), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
