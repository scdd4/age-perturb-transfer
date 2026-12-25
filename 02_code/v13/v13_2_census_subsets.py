#!/usr/bin/env python3
"""V13-2a background helper: extract donor-level Naive_CD4 and Memory_CD4 pseudobulks
from CELLxGENE Census 2025-11-08 for Lupus_HC (n=99) and AIDA v2 (n=592) in one pass each.
Saves under 04_results/tables/v13/census_subsets/ (never touches v12 frozen dirs).
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import cellxgene_census, tiledbsoma

CENSUS_VERSION = "2025-11-08"
OUT_ROOT = Path("/home/sine/ProB/04_results/tables/v13/census_subsets")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

NAIVE_TYPES = [
    "naive thymus-derived CD4-positive, alpha-beta T cell",
]
MEMORY_TYPES = [
    "central memory CD4-positive, alpha-beta T cell",
    "effector memory CD4-positive, alpha-beta T cell",
    "CD4-positive, alpha-beta memory T cell",
    "effector memory CD4-positive, alpha-beta T cell, terminally differentiated",
]
ALL_TARGET_TYPES = NAIVE_TYPES + MEMORY_TYPES

DATASETS = {
    "Lupus_HC": "218acb0f-9f2f-4f76-b90b-15a4b7c7f629",
    "AIDA": "c838aec3-03ef-4398-b882-0e3912abfff0",
    "OneK1K": "3faad104-2ab8-4434-816d-474d8d2641db",
}


def parse_age(s):
    if not isinstance(s, str):
        return np.nan
    m = re.search(r"(\d+)\s*-\s*year", s)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)\s*year", s)
    if m:
        return float(m.group(1))
    return np.nan


def run_one(key, did):
    t0 = time.time()
    out = OUT_ROOT / key
    out.mkdir(parents=True, exist_ok=True)
    if (out / "Naive_CD4_pb.npz").exists() and (out / "Memory_CD4_pb.npz").exists():
        print(key, "already extracted, skipping", flush=True)
        return
    d = pd.read_parquet("/home/sine/ProB/04_results/tables/v12/census_obs_cd4.parquet")
    vf = (
        (d.dataset_id == did)
        & (d.tissue_general == "blood")
        & (d.disease == "normal")
        & (d.is_primary_data == True)
        & d.cell_type.isin(ALL_TARGET_TYPES)
    )
    obs = d[vf].copy()
    obs["age"] = obs.development_stage.map(parse_age)
    obs["sub"] = np.where(obs.cell_type.isin(NAIVE_TYPES), "Naive_CD4", "Memory_CD4")
    obs = obs[obs["age"].notna()].copy()

    # Build donor-x-subset keys (>= 20 cells per donor per subset)
    obs["ds_key"] = obs["donor_id"].astype(str) + "||" + obs["sub"].astype(str)
    counts = obs.groupby("ds_key", observed=True).size()
    valid_keys = sorted(counts[counts >= 20].index.tolist())
    obs = obs[obs["ds_key"].isin(set(valid_keys))].copy()

    rows = []
    for k, g in obs.groupby("ds_key", observed=True):
        dn, sub = k.split("||", 1)
        rows.append(dict(
            ds_key=k, donor_id=dn, subset=sub, age=float(g["age"].iloc[0]),
            n_cells=int(len(g)), sex=str(g["sex"].mode().iloc[0]),
            assay=str(g["assay"].mode().iloc[0]),
        ))
    meta = pd.DataFrame(rows).sort_values(["subset", "donor_id"]).reset_index(drop=True)
    kmap = {k: i for i, k in enumerate(meta["ds_key"].tolist())}
    obs_map = obs.set_index("soma_joinid")["ds_key"].to_dict()
    cj = np.sort(obs.soma_joinid.to_numpy())
    print(f"[{key}] obs={len(cj)} ds_pairs={len(meta)} "
          f"(Naive={(meta.subset=='Naive_CD4').sum()}, Mem={(meta.subset=='Memory_CD4').sum()}) t={time.time()-t0:.1f}s",
          flush=True)

    z = np.load("/home/sine/ProB/01_data/derived/arrays.npz", allow_pickle=True)
    ens2 = [str(x) for x in z["ens2"]]
    ens_to_axis = {e: i for i, e in enumerate(ens2)}

    with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
        cd = census["census_data"]["homo_sapiens"]
        var = cd.ms["RNA"]["var"].read().concat().to_pandas()
        vids = var.loc[var.feature_id.astype(str).isin(ens_to_axis), "soma_joinid"].to_numpy()
        q = cd.axis_query(
            measurement_name="RNA",
            obs_query=tiledbsoma.AxisQuery(coords=(cj,)),
            var_query=tiledbsoma.AxisQuery(coords=(vids,)),
        )
        print(f"[{key}] query n_obs={q.n_obs} n_vars={q.n_vars} t={time.time()-t0:.1f}s", flush=True)
        tab = q.X("raw").tables().concat()
        print(f"[{key}] rows={tab.num_rows} t={time.time()-t0:.1f}s", flush=True)
        d0 = tab.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
        d1 = tab.column(1).to_numpy(zero_copy_only=False).astype(np.int64)
        dat = tab.column(2).to_numpy(zero_copy_only=False).astype(np.float32)
        del tab

        var_map = np.full(int(var.soma_joinid.max()) + 2, -1, dtype=np.int16)
        for sid, fid in zip(var.soma_joinid.to_numpy(), var.feature_id.astype(str)):
            if fid in ens_to_axis:
                var_map[int(sid)] = ens_to_axis[fid]
        ax = var_map[d1]
        del d1

        maxj = int(cj[-1])
        obs_row = np.full(maxj + 2, -1, dtype=np.int32)
        for j in cj:
            obs_row[int(j)] = kmap.get(obs_map.get(int(j), ""), -1)
        dr = obs_row[d0] if d0.max() <= maxj else np.array(
            [obs_row[int(x)] if x <= maxj else -1 for x in d0], dtype=np.int32
        )
        del d0
        keep = (dr >= 0) & (ax >= 0)
        pb_all = sparse.coo_matrix(
            (dat[keep], (dr[keep], ax[keep])), shape=(len(meta), len(ens2))
        ).toarray().astype(np.float32)
        del dr, ax, dat, keep

    for sub in ["Naive_CD4", "Memory_CD4"]:
        m = (meta["subset"] == sub).to_numpy()
        sub_meta = meta[m].reset_index(drop=True)
        sub_pb = pb_all[m]
        sub_meta.to_csv(out / f"{sub}_meta.csv", index=False)
        np.savez_compressed(
            out / f"{sub}_pb.npz",
            counts=sub_pb,
            donor_ids=sub_meta["donor_id"].to_numpy(),
            ages=sub_meta["age"].to_numpy(float),
            sex=sub_meta["sex"].to_numpy(),
            n_cells=sub_meta["n_cells"].to_numpy(int),
        )
        print(f"[{key}] saved {sub}: n_donors={len(sub_meta)} total_cells={int(sub_meta['n_cells'].sum())} t={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["Lupus_HC", "AIDA"]
    for k in targets:
        run_one(k, DATASETS[k])
