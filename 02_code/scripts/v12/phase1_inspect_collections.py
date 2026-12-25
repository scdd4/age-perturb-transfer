#!/usr/bin/env python3
"""List all collections in Census blood normal primary and their CD4 donor counts."""
import cellxgene_census, pandas as pd, time
CENSUS_VERSION = "2025-11-08"
with cellxgene_census.open_soma(census_version=CENSUS_VERSION) as census:
    ds = census["census_info"]["datasets"].read().concat().to_pandas()
    sc = census["census_info"]["summary_cell_counts"].read().concat().to_pandas()
print("summary_cell_counts cols", sc.columns.tolist(), sc.shape)
print(sc.head().to_string())
print(sc['organism'].value_counts() if 'organism' in sc else '')
# inspect datasets with collection names
print(ds[['collection_id','collection_name','collection_doi','dataset_id','dataset_title']].drop_duplicates().shape)
# print all collections with blood normal primary CD4 counts from saved obs
T="/home/sine/ProB/04_results/tables/v12/"
obs=pd.read_parquet(T+"census_obs_cd4.parquet")
print("collections in CD4 obs", obs.dataset_id.nunique())
m=obs.groupby('dataset_id').agg(cells=('donor_id','size'), donors=('donor_id','nunique')).reset_index().merge(ds[['dataset_id','collection_id','collection_name','collection_doi']],on='dataset_id',how='left')
mc=m.groupby(['collection_id','collection_name','collection_doi']).agg(datasets=('dataset_id','nunique'),cells=('cells','sum')).reset_index().sort_values('cells',ascending=False)
print(mc.to_string(index=False))
