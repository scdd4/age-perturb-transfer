#!/usr/bin/env python3
"""Collection-level summary of Census CD4 obs candidates."""
import re
import numpy as np, pandas as pd
from pathlib import Path
T = Path("/home/sine/ProB/04_results/tables/v12")
df = pd.read_parquet(T / "census_obs_cd4.parquet")
ds = pd.read_parquet(T / "census_datasets.parquet")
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
df["age"] = df.development_stage.map(parse_age)
df = df.merge(ds[["dataset_id", "collection_id", "collection_name", "collection_doi", "dataset_title"]], on="dataset_id", how="left")
print("n collections", df.collection_id.nunique(), "n datasets", df.dataset_id.nunique())
# collection-level donor aggregation (sum cells across datasets of same collection)
rows = []
for cid, g in df.groupby("collection_id", observed=True):
    d = g.groupby("donor_id", observed=True).agg(
        n_cells=("cell_type", "size"), age=("age", "first"), sex=("sex", "first"),
        assay=("assay", lambda x: x.mode().iloc[0]),
        ethnicity=("self_reported_ethnicity", lambda x: x.mode().iloc[0]),
        n_datasets=("dataset_id", "nunique"),
    ).reset_index()
    d = d[d.n_cells >= 50]
    a = d.age.dropna()
    rows.append(dict(collection_id=cid, collection_name=g.collection_name.mode().iloc[0],
                     doi=g.collection_doi.mode().iloc[0],
                     n_datasets=g.dataset_id.nunique(), n_donors_ge50=len(d),
                     n_donors_age=len(a), n_cells=int(g.shape[0]),
                     age_min=a.min() if len(a) else np.nan, age_max=a.max() if len(a) else np.nan,
                     age_span=(a.max()-a.min()) if len(a) else np.nan,
                     age_sd=a.std(ddof=1) if len(a)>1 else np.nan,
                     assay=d.assay.mode().iloc[0] if len(d) else "",
                     ethnicity=d.ethnicity.mode().iloc[0] if len(d) else "",
                     n_assay=g.assay.nunique()))
r = pd.DataFrame(rows)
r["pass_donors"] = r.n_donors_ge50 >= 25
r["pass_age"] = (r.age_span >= 25) & (r.age_sd >= 8.0)
r["pass_all"] = r.pass_donors & r.pass_age
r = r.sort_values(["pass_all", "n_donors_ge50", "n_cells"], ascending=[False, False, False])
r.to_csv(T / "census_cd4_candidate_collections.csv", index=False)
cols = ["collection_id", "collection_name", "doi", "assay", "ethnicity", "n_datasets", "n_donors_ge50", "n_cells", "age_min", "age_max", "age_span", "age_sd", "pass_donors", "pass_age", "pass_all"]
print("collections", len(r), "pass donors", int(r.pass_donors.sum()), "pass age", int(r.pass_age.sum()), "pass all", int(r.pass_all.sum()))
print("\n=== PASS ALL ===")
print(r[r.pass_all][cols].to_string(index=False))
print("\n=== TOP 50 by donors ===")
print(r.head(50)[cols].to_string(index=False))
