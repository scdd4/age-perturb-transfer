#!/usr/bin/env python3
"""v12 phase 1: scan CELLxGENE Census obs for eligible CD4+ blood cohorts."""
import json, time, sys
from pathlib import Path
import cellxgene_census
import pandas as pd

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
]
ct = ", ".join(repr(x) for x in CD4_TYPES)
vf = ("tissue_general == 'blood' and disease == 'normal' and is_primary_data == True "
      f"and cell_type in [{ct}]")
out = Path("/home/sine/ProB/04_results/tables/v12/census_obs_cd4.parquet")
out.parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
    obs = census["census_data"]["homo_sapiens"]["obs"]
    rb = obs.read(column_names=["dataset_id", "donor_id", "cell_type", "development_stage",
                                "sex", "assay", "self_reported_ethnicity", "tissue", "soma_joinid"],
                  value_filter=vf)
    df = rb.concat().to_pandas()
print("cells", len(df), "time", round(time.time() - t0, 1), flush=True)
df.to_parquet(out)
# dataset metadata
with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
    ds = census["census_info"]["datasets"].read().concat().to_pandas()
print("datasets table", ds.shape, ds.columns.tolist(), flush=True)
ds.to_parquet(out.with_name("census_datasets.parquet"))
# quick summary by dataset
g = df.groupby("dataset_id").agg(n_cells=("donor_id", "size"), n_donors=("donor_id", "nunique"),
                                 n_celltypes=("cell_type", "nunique")).reset_index()
g = g.merge(ds[["dataset_id", "collection_id", "collection_name", "dataset_title", "assay", "doi", "cell_count"]],
            on="dataset_id", how="left")
g = g.sort_values("n_cells", ascending=False)
g.to_csv("/home/sine/ProB/04_results/tables/v12/census_cd4_by_dataset.csv", index=False)
print(g.head(40).to_string(index=False), flush=True)
print("n_datasets", len(g), "total_donors", df.donor_id.nunique(), flush=True)
