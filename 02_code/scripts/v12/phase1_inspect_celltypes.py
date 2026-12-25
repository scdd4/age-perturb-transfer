#!/usr/bin/env python3
"""Inspect all cell_type labels in blood normal primary cells and broader collection list."""
import cellxgene_census, pandas as pd, time
CENSUS_VERSION = "2025-11-08"
t0=time.time()
with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
    obs = census["census_data"]["homo_sapiens"]["obs"]
    rb = obs.read(column_names=["cell_type"], value_filter="tissue_general == 'blood' and disease == 'normal' and is_primary_data == True")
    ct = rb.concat().to_pandas()
print("cells", len(ct), "time", round(time.time()-t0,1), flush=True)
vc = ct.cell_type.value_counts()
print(vc.head(80).to_string())
print("\nCD4-containing:")
print(vc[vc.index.str.contains("CD4|regulatory|helper|follicular", case=False)].to_string())
