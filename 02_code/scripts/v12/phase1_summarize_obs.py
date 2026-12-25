#!/usr/bin/env python3
"""Summarize Census CD4 obs, parse exact numeric ages, rank candidate cohorts."""
import re, json
import numpy as np, pandas as pd
from pathlib import Path

T = Path("/home/sine/ProB/04_results/tables/v12")
df = pd.read_parquet(T / "census_obs_cd4.parquet")
ds = pd.read_parquet(T / "census_datasets.parquet")
print("obs", df.shape)
print("development_stage sample", df.development_stage.value_counts().head(15).to_dict())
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
print("age parsed cells", df.age.notna().mean(), "unique stages unparsed",
      df.loc[df.age.isna(), "development_stage"].value_counts().head(15).to_dict())
# donor-level aggregation per dataset
rows = []
for did, g in df.groupby("dataset_id", observed=True):
    d = g.groupby("donor_id", observed=True).agg(
        n_cells=("cell_type", "size"), age=("age", "first"), sex=("sex", "first"),
        assay=("assay", lambda x: x.mode().iloc[0]),
        ethnicity=("self_reported_ethnicity", lambda x: x.mode().iloc[0]),
        n_assay=("assay", "nunique"),
        n_age=("age", "nunique"), n_stage=("development_stage", "nunique"),
        stages=("development_stage", lambda x: "|".join(sorted(set(map(str, x)))[:3])),
    ).reset_index()
    d = d[d.n_cells >= 50]
    a = d.age.dropna()
    if len(a) == 0:
        continue
    rows.append(dict(dataset_id=did, n_donors_all=g.donor_id.nunique(), n_donors_ge50=len(d),
                     n_age=len(a), n_cells=int(g.shape[0]),
                     age_min=float(a.min()), age_max=float(a.max()),
                     age_span=float(a.max() - a.min()), age_sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                     age_mean=float(a.mean()), assay=d.assay.mode().iloc[0] if len(d) else "",
                     ethnicity=d.ethnicity.mode().iloc[0] if len(d) else "",
                     n_assays=int(g.assay.nunique())))
r = pd.DataFrame(rows)
r = r.merge(ds[["dataset_id", "collection_id", "collection_name", "collection_doi", "collection_doi_label",
                "dataset_title", "dataset_total_cell_count"]], on="dataset_id", how="left")
r["pass_donors"] = r.n_donors_ge50 >= 25
r["pass_age"] = (r.age_span >= 25) & (r.age_sd >= 8.0)
r["pass_all"] = r.pass_donors & r.pass_age
r = r.sort_values(["pass_all", "n_donors_ge50", "n_cells"], ascending=[False, False, False])
r.to_csv(T / "census_cd4_candidate_datasets.csv", index=False)
print("datasets with age", len(r), "pass donors", int(r.pass_donors.sum()),
      "pass age", int(r.pass_age.sum()), "pass all", int(r.pass_all.sum()))
cols = ["dataset_id", "collection_id", "collection_name", "assay", "ethnicity", "n_donors_ge50", "n_cells",
        "age_min", "age_max", "age_span", "age_sd", "pass_donors", "pass_age", "pass_all"]
print(r[r.pass_all][cols].to_string(index=False))
print("\nNear misses (pass donors only):")
print(r[r.pass_donors & ~r.pass_age][cols].head(30).to_string(index=False))
