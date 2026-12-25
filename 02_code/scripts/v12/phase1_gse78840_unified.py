#!/usr/bin/env python3
"""v12 phase 1: donor-level matrix for existing GSE78840 cohort, for unified-pipeline audit."""
import csv, gzip, json, hashlib, time, zlib
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/sine/ProB")
DL = ROOT / "01_data/raw_download"
OUT = ROOT / "01_data/raw_ext/v12_cohorts/gse78840_unif"

def main():
    t0 = time.time()
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=True)
    sym2 = [str(x) for x in z["sym2"]]; ens2 = [str(x) for x in z["ens2"]]
    p = DL / "GSE78840_series_matrix.txt.gz"
    text = zlib.decompressobj(31).decompress(p.read_bytes()).decode(errors="replace")
    body = text.split("!series_matrix_table_begin")[0].splitlines()
    def vals(s):
        return next(csv.reader([s], delimiter="\t"))[1:]
    title = vals(next(s for s in body if s.startswith("!Sample_title")))
    info = pd.DataFrame([{"title": t} for t in title])
    for s in body:
        if s.startswith("!Sample_characteristics_ch1"):
            for i, v in enumerate(vals(s)):
                key, mark, value = v.partition(": ")
                if mark:
                    info.loc[i, key.lower()] = value
        if s.startswith("!Sample_geo_accession"):
            info["gsm"] = vals(s)
    # exclude GSE59065 overlapping samples, exactly as v11
    m = DL / "GSE59065_series_matrix.txt.gz"
    mt = zlib.decompressobj(31).decompress(m.read_bytes()).decode(errors="replace")
    ever = set()
    for line in mt.splitlines():
        if line.startswith("!Sample_title"):
            for t in next(csv.reader([line], delimiter="\t"))[1:]:
                ever.add(t.split("_")[1].split()[0])
    cd = info[info.title.str.contains("_CD4 ")].copy()
    cd = cd[~cd.title.str.split("_").str[1].isin(ever)].reset_index(drop=True)
    cd["age"] = cd.age.astype(float)
    # table position
    pos = next(i for i, l in enumerate(gzip.open(p, "rt", errors="replace")) if l.startswith("!series_matrix_table_begin"))
    lab = pd.read_csv(DL / "GPL10558.annot.gz", compression="gzip", sep="\t", skiprows=28,
                      usecols=["ID", "Gene symbol"], quoting=csv.QUOTE_NONE)
    lab = lab[lab.ID.str.startswith("ILMN_") & lab["Gene symbol"].notna()]
    lab = lab[~lab.ID.duplicated(keep=False)]
    df = pd.read_csv(p, compression="gzip", sep="\t", skiprows=pos + 1, index_col=0,
                     usecols=["ID_REF", *cd.gsm], low_memory=False)
    df = df.loc[df.index.str.startswith("ILMN_"), cd.gsm]
    df = df.join(lab.set_index("ID"), how="left").groupby("Gene symbol").median().dropna()
    signals = df.loc[sym2].to_numpy(dtype=np.float32).T
    assert signals.shape == (len(cd), len(sym2)), signals.shape
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "pseudobulk_counts.npz", counts=signals,
                        donor_id=cd.gsm.astype(str).to_numpy(),
                        sym2=np.array(sym2), ens2=np.array(ens2))
    meta = pd.DataFrame(dict(donor_id=cd.gsm.astype(str), age=cd.age.astype(float),
                             sex=cd.gender.astype(str).str.lower().map({"female":"F","male":"M"}),
                             batch=cd["sentrix.barcode"].astype(str) + "|" + cd["sample.section"].astype(str),
                             n_cd4_cells=np.nan, gsm=cd.gsm.astype(str)))
    meta.to_csv(OUT / "donor_meta.csv", index=False)
    sha = hashlib.sha256((OUT / "pseudobulk_counts.npz").read_bytes()).hexdigest()
    info_out = dict(cohort_key="GSE78840_unif", source="GEO GSE78840 Kasela 2017 CD4 (existing cohort, unified re-extraction)",
                    accession="GSE78840", doi="10.1371/journal.pgen.1006643",
                    platform="microarray (Illumina HumanHT-12 v4, GPL10558)", platform_group="microarray",
                    ancestry="European American (Estonian cohort)", value_type="log2 intensity (provided)",
                    cell_type="CD4+ T cells", n_donors=int(len(meta)),
                    age_min=float(meta.age.min()), age_max=float(meta.age.max()),
                    age_span=float(meta.age.max()-meta.age.min()), age_sd=float(meta.age.std(ddof=1)),
                    gene_coverage=len(sym2), mapped_genes=len(sym2),
                    notes="same donor set as v11 GSE78840 signature; unified pipeline re-extraction; batch chip|section",
                    elapsed_sec=round(time.time()-t0,1), sha256_npz=sha)
    (OUT / "cohort_info.json").write_text(json.dumps(info_out, indent=2))
    print(json.dumps(info_out), flush=True)

if __name__ == "__main__":
    main()
