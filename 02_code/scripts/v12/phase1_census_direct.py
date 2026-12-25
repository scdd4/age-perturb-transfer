#!/usr/bin/env python3
"""v12 phase 1 direct single-query Census read per dataset -> donor pseudobulk."""
import sys, json, time, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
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
    "AIDA": dict(collection_id="ced320a1-29f3-47c1-a735-513c7084d508",
                 dataset_ids=["b0e547f0-462b-4f81-b31b-5b0a5d96f537", "c838aec3-03ef-4398-b882-0e3912abfff0"]),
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

def main(key, did):
    t0 = time.time()
    cfg = COLLECTIONS[key]
    out = Path("/home/sine/ProB/01_data/raw_ext/v12_cohorts/census") / key
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet("/home/sine/ProB/04_results/tables/v12/census_obs_cd4.parquet")
    vf = (d.dataset_id == did) & (d.tissue_general == "blood") & (d.disease == "normal") & \
         (d.is_primary_data == True) & d.cell_type.isin(CD4_TYPES)
    obs = d[vf].copy(); obs["age"] = obs.development_stage.map(parse_age)
    rows = []
    for dn, g in obs.groupby("donor_id", observed=True):
        ages = g.age.dropna().unique()
        if len(ages) == 0: continue
        rows.append(dict(donor_id=dn, age=float(ages[0]), n_cd4_cells=int(len(g)),
                         sex=g.sex.mode().iloc[0], assay=g.assay.mode().iloc[0],
                         suspension_type=g.suspension_type.mode().iloc[0] if "suspension_type" in g else "",
                         self_reported_ethnicity=g.self_reported_ethnicity.mode().iloc[0],
                         dataset_id=str(did)))
    dm = pd.DataFrame(rows)
    dm = dm[dm.n_cd4_cells >= 50].sort_values("donor_id").reset_index(drop=True)
    # restrict obs to eligible donors only
    obs = obs[obs.donor_id.isin(set(dm.donor_id))].copy()
    donor_ids = dm.donor_id.tolist(); dmap = {x: i for i, x in enumerate(donor_ids)}
    obs_map = obs.set_index("soma_joinid")["donor_id"].to_dict()
    cj = np.sort(obs.soma_joinid.to_numpy())
    print(key, did[:8], "eligible obs", len(cj), "donors", len(dm), "time", round(time.time()-t0,1), flush=True)
    z = np.load("/home/sine/ProB/01_data/derived/arrays.npz", allow_pickle=True)
    ens2 = [str(x) for x in z["ens2"]]
    with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
        cd = census["census_data"]["homo_sapiens"]
        var = cd.ms["RNA"]["var"].read().concat().to_pandas()
        ens_to_axis = {e: i for i, e in enumerate(ens2)}
        vids = var.loc[var.feature_id.astype(str).isin(ens_to_axis), "soma_joinid"].to_numpy()
        print(key, did[:8], "var ready", round(time.time()-t0,1), flush=True)
        q = cd.axis_query(measurement_name="RNA",
                          obs_query=tiledbsoma.AxisQuery(coords=(cj,)),
                          var_query=tiledbsoma.AxisQuery(coords=(vids,)))
        print(key, did[:8], "query", q.n_obs, q.n_vars, round(time.time()-t0,1), flush=True)
        tab = q.X("raw").tables().concat()
        print(key, did[:8], "table rows", tab.num_rows, "time", round(time.time()-t0,1), flush=True)
        d0 = tab.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
        d1 = tab.column(1).to_numpy(zero_copy_only=False).astype(np.int64)
        dat = tab.column(2).to_numpy(zero_copy_only=False).astype(np.float32)
        del tab
        var_map = np.full(int(var.soma_joinid.max()) + 2, -1, dtype=np.int16)
        for sid, fid in zip(var.soma_joinid.to_numpy(), var.feature_id.astype(str)):
            if fid in ens_to_axis: var_map[int(sid)] = ens_to_axis[fid]
        ax = var_map[d1]
        del d1
        # map obs joinid -> donor row
        maxj = int(cj[-1])
        obs_row = np.full(maxj + 2, -1, dtype=np.int32)
        for j in cj:
            obs_row[int(j)] = dmap.get(obs_map.get(int(j), ""), -1)
        dr = obs_row[d0] if d0.max() <= maxj else np.array([obs_row[int(x)] if x <= maxj else -1 for x in d0], dtype=np.int32)
        del d0
        keep = (dr >= 0) & (ax >= 0)
        pb = sparse.coo_matrix((dat[keep], (dr[keep], ax[keep])),
                               shape=(len(dm), len(ens2))).toarray()
        del dr, ax, dat, keep
        print(key, did[:8], "accumulated", round(time.time()-t0,1), flush=True)
        # save partial
        np.savez_compressed(out / f"partial_{did[:8]}.npz", pb=pb.astype(np.float32),
                            donor_ids=np.array(donor_ids), n_obs=len(cj), n_rows=int(obs.shape[0]))
    print(key, did[:8], "DONE", round(time.time()-t0,1), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
