#!/usr/bin/env python3
"""v12 phase 1 chunked Census streaming: process a subset of obs joinids and save partial pseudobulk."""
import sys, json, time, re
from pathlib import Path
import numpy as np, pandas as pd
import cellxgene_census, tiledbsoma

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
    "AIDA": dict(dataset_ids=["b0e547f0-462b-4f81-b31b-5b0a5d96f537", "c838aec3-03ef-4398-b882-0e3912abfff0"]),
    "Lupus_HC": dict(dataset_ids=["218acb0f-9f2f-4f76-b90b-15a4b7c7f629"]),
}

def parse_age(s):
    if not isinstance(s, str): return np.nan
    m = re.search(r"(\d+)\s*-\s*year", s)
    if m: return float(m.group(1))
    m = re.search(r"(\d+)\s*year", s)
    if m: return float(m.group(1))
    return np.nan

def load_obs(key):
    cfg = COLLECTIONS[key]
    d = pd.read_parquet("/home/sine/ProB/04_results/tables/v12/census_obs_cd4.parquet")
    vf = (d.dataset_id.isin(cfg["dataset_ids"]) & (d.tissue_general == "blood") &
          (d.disease == "normal") & (d.is_primary_data == True) &
          d.cell_type.isin(CD4_TYPES))
    obs = d[vf].copy()
    obs["age"] = obs.development_stage.map(parse_age)
    rows = []
    for did, g in obs.groupby("donor_id", observed=True):
        ages = g.age.dropna().unique()
        if len(ages) == 0: continue
        rows.append(dict(donor_id=did, age=float(ages[0]), n_cd4_cells=int(len(g)),
                         sex=g.sex.mode().iloc[0], assay=g.assay.mode().iloc[0],
                         suspension_type=g.suspension_type.mode().iloc[0] if "suspension_type" in g else "",
                         self_reported_ethnicity=g.self_reported_ethnicity.mode().iloc[0],
                         dataset_id=g.dataset_id.mode().iloc[0]))
    dm = pd.DataFrame(rows)
    dm = dm[dm.n_cd4_cells >= 50].sort_values("donor_id").reset_index(drop=True)
    return obs, dm

def main():
    key, idx, nch = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    out = Path("/home/sine/ProB/01_data/raw_ext/v12_cohorts/census") / key
    out.mkdir(parents=True, exist_ok=True)
    obs, dm = load_obs(key)
    donor_ids = dm.donor_id.tolist(); donor_to_row = {d: i for i, d in enumerate(donor_ids)}
    obs_map = obs.set_index("soma_joinid")["donor_id"].to_dict()
    all_join = np.sort(obs.soma_joinid.to_numpy())
    # contiguous joinid ranges (random coords make TileDB slow)
    chunks = np.array_split(all_join, nch)
    cj = chunks[idx]
    print(key, "chunk", idx, "nch", nch, "obs", len(cj), "donors", len(dm), "time", round(time.time()-t0,1), flush=True)
    z = np.load("/home/sine/ProB/01_data/derived/arrays.npz", allow_pickle=True)
    ens2 = [str(x) for x in z["ens2"]]
    with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
        cd = census["census_data"]["homo_sapiens"]
        var = cd.ms["RNA"]["var"].read().concat().to_pandas()
        ens_to_axis = {e: i for i, e in enumerate(ens2)}
        var_map = np.full(int(var.soma_joinid.max()) + 2, -1, dtype=np.int16)
        for sid, fid in zip(var.soma_joinid.to_numpy(), var.feature_id.astype(str)):
            if fid in ens_to_axis: var_map[int(sid)] = ens_to_axis[fid]
        var_ids = var.loc[var.feature_id.astype(str).isin(ens_to_axis), "soma_joinid"].to_numpy()
        q = cd.axis_query(measurement_name="RNA",
                          obs_query=tiledbsoma.AxisQuery(coords=(cj,)),
                          var_query=tiledbsoma.AxisQuery(coords=(var_ids,)))
        print(key, "chunk", idx, "query nobs", q.n_obs, "nvars", q.n_vars, "open", round(time.time()-t0,1), flush=True)
        pb = np.zeros((len(dm), len(ens2)), dtype=np.float32)
        nrows = 0; nblk = 0
        for tab, coords in q.X("raw").blockwise(axis=0, size=10000).tables():
            nblk += 1
            block_obs = np.asarray(coords[0], dtype=np.int64)
            block_donor = np.array([donor_to_row.get(obs_map.get(int(x), ""), -1) for x in block_obs], dtype=np.int32)
            d0 = tab.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
            d1 = tab.column(1).to_numpy(zero_copy_only=False).astype(np.int64)
            dat = tab.column(2).to_numpy(zero_copy_only=False).astype(np.float32)
            ax = var_map[d1]
            keep = (ax >= 0) & (d0 >= 0) & (d0 < len(block_obs))
            if keep.any():
                dr = block_donor[d0[keep]]
                keep2 = dr >= 0
                if keep2.any():
                    np.add.at(pb, (dr[keep2], ax[keep][keep2]), dat[keep][keep2])
            nrows += len(dat)
            print(key, "chunk", idx, "block", nblk, "rows", nrows, "elapsed", round(time.time()-t0,1), flush=True)
        q.close()
    np.savez_compressed(out / f"partial_chunk{idx}.npz", pb=pb, donor_ids=np.array(donor_ids),
                        n_obs=len(cj), n_rows=nrows, n_blocks=nblk)
    print(key, "chunk", idx, "SAVED", "elapsed", round(time.time()-t0,1), flush=True)

if __name__ == "__main__":
    main()
