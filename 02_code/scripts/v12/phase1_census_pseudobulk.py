#!/usr/bin/env python3
"""v12 phase 1: stream Census raw counts for a collection and build donor pseudobulk."""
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

def main(key):
    cfg = COLLECTIONS[key]
    out = Path("/home/sine/ProB/01_data/raw_ext/v12_cohorts/census") / key
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # shared axis
    z = np.load("/home/sine/ProB/01_data/derived/arrays.npz", allow_pickle=True)
    sym2 = [str(x) for x in z["sym2"]]; ens2 = [str(x) for x in z["ens2"]]
    with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
        cd = census["census_data"]["homo_sapiens"]
        var = cd.ms["RNA"]["var"].read().concat().to_pandas()
        ens_to_axis = {e: i for i, e in enumerate(ens2)}
        var_map = np.full(int(var.soma_joinid.max()) + 2, -1, dtype=np.int16)
        for sid, fid in zip(var.soma_joinid.to_numpy(), var.feature_id.astype(str)):
            if fid in ens_to_axis: var_map[int(sid)] = ens_to_axis[fid]
        var_ids = var.loc[var.feature_id.astype(str).isin(ens_to_axis), "soma_joinid"].to_numpy()
        print(key, "gene axis mapped", int((var_map >= 0).sum()), "var_ids", len(var_ids), flush=True)
        ds_list = ",".join(repr(x) for x in cfg["dataset_ids"])
        ct = ",".join(repr(x) for x in CD4_TYPES)
        vf = (f"dataset_id in [{ds_list}] and tissue_general == 'blood' and disease == 'normal' "
              f"and is_primary_data == True and cell_type in [{ct}]")
        obs = cd.obs.read(column_names=["dataset_id", "donor_id", "cell_type", "development_stage",
                                        "sex", "assay", "suspension_type", "self_reported_ethnicity",
                                        "soma_joinid"], value_filter=vf).concat().to_pandas()
        print(key, "obs cells", len(obs), "donors", obs.donor_id.nunique(), "time", round(time.time()-t0,1), flush=True)
        obs["age"] = obs.development_stage.map(parse_age)
        # donor aggregation
        rows = []
        for did, g in obs.groupby("donor_id", observed=True):
            ages = g.age.dropna().unique()
            if len(ages) == 0: continue
            age = float(ages[0])
            rows.append(dict(donor_id=did, age=age, n_cd4_cells=int(len(g)),
                             sex=g.sex.mode().iloc[0], assay=g.assay.mode().iloc[0],
                             suspension_type=g.suspension_type.mode().iloc[0] if "suspension_type" in g else "",
                             self_reported_ethnicity=g.self_reported_ethnicity.mode().iloc[0],
                             dataset_id=g.dataset_id.mode().iloc[0]))
        dm = pd.DataFrame(rows)
        dm = dm[dm.n_cd4_cells >= 50].copy()
        a = dm.age.to_numpy(float)
        stats = dict(n_donors=int(len(dm)), age_min=float(a.min()), age_max=float(a.max()),
                     age_span=float(a.max()-a.min()), age_sd=float(a.std(ddof=1)),
                     n_cells_total=int(dm.n_cd4_cells.sum()), n_cells_streamed=int(len(obs)))
        print(key, "eligible donor stats", stats, flush=True)
        assert stats["n_donors"] >= 25 and stats["age_span"] >= 25 and stats["age_sd"] >= 8.0, (key, stats)
        dm = dm.sort_values("donor_id").reset_index(drop=True)
        donor_ids = dm.donor_id.tolist()
        donor_to_row = {d: i for i, d in enumerate(donor_ids)}
        # map global obs joinid -> donor row (only eligible donors)
        obs_map = obs.set_index("soma_joinid")["donor_id"].to_dict()
        # AxisQuery on the same filter; stream blockwise
        oq = tiledbsoma.AxisQuery(value_filter=vf)
        vq = tiledbsoma.AxisQuery(coords=(var_ids,))
        q = cd.axis_query(measurement_name="RNA", obs_query=oq, var_query=vq)
        print(key, "query nobs", q.n_obs, "nvars", q.n_vars, flush=True)
        pb = np.zeros((len(dm), len(ens2)), dtype=np.float32)
        nrows = 0; nblk = 0
        for tab, coords in q.X("raw").blockwise(axis=0, size=10000).tables():
            nblk += 1
            block_obs = np.asarray(coords[0], dtype=np.int64)
            # donor row per block obs
            block_donor = np.array([donor_to_row.get(obs_map.get(int(x), ""), -1) for x in block_obs], dtype=np.int32)
            d0 = tab.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
            d1 = tab.column(1).to_numpy(zero_copy_only=False).astype(np.int64)
            dat = tab.column(2).to_numpy(zero_copy_only=False).astype(np.float32)
            ax = var_map[d1]
            keep = (ax >= 0) & (d0 >= 0) & (d0 < len(block_obs))
            if keep.any():
                d0k = d0[keep]; axk = ax[keep]; datk = dat[keep]
                dr = block_donor[d0k]
                keep2 = dr >= 0
                if keep2.any():
                    np.add.at(pb, (dr[keep2], axk[keep2]), datk[keep2])
            nrows += len(dat)
            if nblk % 5 == 0:
                print(key, "block", nblk, "rows", nrows, "elapsed", round(time.time()-t0,1), flush=True)
        q.close()
    coverage = int((pb.sum(axis=0) > 0).sum())
    np.savez_compressed(out / "pseudobulk_counts.npz", counts=pb.astype(np.float32),
                        donor_id=np.array(donor_ids), sym2=np.array(sym2), ens2=np.array(ens2))
    dm.to_csv(out / "donor_meta.csv", index=False)
    meta = dict(cohort_key=key, collection_id=cfg["collection_id"], dataset_ids=cfg["dataset_ids"],
                census_version=CENSUS_VERSION, n_donors=int(len(dm)), age_min=stats["age_min"],
                age_max=stats["age_max"], age_span=stats["age_span"], age_sd=stats["age_sd"],
                n_cells_total=stats["n_cells_total"], n_cells_streamed=stats["n_cells_streamed"],
                gene_coverage=coverage, n_rows_read=int(nrows), n_blocks=int(nblk),
                elapsed_sec=round(time.time()-t0,1), assay=dm.assay.mode().iloc[0],
                ethnicity=dm.self_reported_ethnicity.mode().iloc[0], platform="scRNA-seq",
                stream_method="Census AxisQuery raw counts; all CD4 cells of eligible donors")
    (out / "cohort_info.json").write_text(json.dumps(meta, indent=2))
    print(key, "DONE", json.dumps(meta), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
