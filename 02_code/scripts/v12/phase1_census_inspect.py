#!/usr/bin/env python3
"""Inspect Census RNA var/X schema and gene-axis mapping."""
import cellxgene_census, pandas as pd, numpy as np, time
CENSUS_VERSION="2025-11-08"
with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
    ms=census["census_data"]["homo_sapiens"]["ms"]["RNA"]
    print("ms keys", list(ms.keys()))
    var=ms["var"].read().concat().to_pandas()
    print("var shape",var.shape,var.columns.tolist())
    print(var.head().to_string())
    print("X", type(ms["X"]), ms["X"].schema if hasattr(ms["X"],"schema") else "")
    # load shared axis
    z=np.load("/home/sine/ProB/01_data/derived/arrays.npz", allow_pickle=True)
    print("npz keys", list(z.keys()), "sym2", z["sym2"].shape, z["sym2"][:5], "ens2", z["ens2"][:5])
    sym2=set(map(str,z["sym2"])); ens2=set(map(str,z["ens2"]))
    # var feature_id maybe ENSG with version; feature_name symbol
    print("var feature_id examples", var.iloc[:5,0].tolist())
    if "feature_name" in var.columns:
        m=var["feature_name"].astype(str).isin(sym2)
        print("match feature_name", m.sum())
    if "feature_id" in var.columns:
        base=var["feature_id"].astype(str).str.split(".").str[0]
        print("match feature_id base ens2", base.isin(ens2).sum())
        # also feature_id exact
        print("match feature_id exact ens2", var["feature_id"].astype(str).isin(ens2).sum())
        # sym2 maybe symbols; check
