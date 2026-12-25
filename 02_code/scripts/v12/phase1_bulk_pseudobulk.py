#!/usr/bin/env python3
"""v12 phase 1: build donor pseudobulk matrices for bulk/array cohorts."""
import gzip, json, re, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/sine/ProB")
RAW = ROOT / "01_data/raw_ext/v12_cohorts"
OUT = RAW

def load_axis():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=True)
    return [str(x) for x in z["sym2"]], [str(x) for x in z["ens2"]]

def read_series_matrix(path):
    fields = {}
    table_start = None
    with gzip.open(path, "rt", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.startswith("!Sample_"):
                p = line.rstrip("\n").split("\t")
                fields.setdefault(p[0], []).append([x.strip('"') for x in p[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                table_start = i + 1
                break
    df = pd.read_csv(path, sep="\t", skiprows=table_start, index_col=0, low_memory=False)
    # drop trailing !series_matrix_table_end row if parsed
    df = df[~df.index.astype(str).str.startswith("!")]
    df.index = df.index.astype(str)
    for c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce")
    return fields, df

def sample_meta(fields):
    n = len(fields["!Sample_title"][0])
    gsm = fields["!Sample_geo_accession"][0]
    title = fields["!Sample_title"][0]
    rows = []
    for j in range(n):
        d = {"gsm": gsm[j], "title": title[j]}
        for vals in fields.get("!Sample_characteristics_ch1", []):
            v = vals[j] if j < len(vals) else ""
            if ":" in v:
                k, val = v.split(":", 1)
                d[k.strip()] = val.strip()
        rows.append(d)
    return pd.DataFrame(rows)

def parse_annot(path, id_col="ID", sym_col="Gene symbol"):
    lines = []
    with gzip.open(path, "rt", errors="ignore") as f:
        in_tab = False
        header = None
        for line in f:
            s = line.rstrip("\n")
            if s.startswith("!platform_table_begin"):
                in_tab = True; continue
            if s.startswith("!platform_table_end"):
                break
            if in_tab:
                p = s.split("\t")
                if header is None:
                    header = [x.strip().strip('"') for x in p]
                else:
                    lines.append(p)
    df = pd.DataFrame(lines, columns=header)
    return df[[id_col, sym_col]].copy()

def map_probes(df, annot, sym2):
    # df: probe x sample; annot ID, Gene symbol
    m = annot.dropna(subset=["ID", "Gene symbol"]).copy()
    m["ID"] = m["ID"].astype(str); m["Gene symbol"] = m["Gene symbol"].astype(str).str.strip()
    # keep single symbols only; split multiple symbols? Affy may have ///; use first token if exact match later
    m["sym"] = m["Gene symbol"].str.split("///").str[0].str.strip()
    m = m[m["sym"].isin(set(sym2))].drop_duplicates(["ID", "sym"])
    sub = df.loc[df.index.isin(set(m["ID"]))].copy()
    sub["sym"] = m.set_index("ID").loc[sub.index, "sym"].values
    # average probes per symbol
    out = sub.groupby("sym").mean()
    # align
    mat = pd.DataFrame(0.0, index=sym2, columns=df.columns)
    common = [s for s in sym2 if s in out.index]
    mat.loc[common, :] = out.loc[common, :].values
    mapped = len(common)
    return mat.T, mapped

def save_cohort(key, mat, meta, info, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    sym2, ens2 = load_axis()
    assert mat.shape[1] == len(sym2)
    mat = mat.astype(np.float32)
    cov = int((np.nan_to_num(mat, nan=0.0).sum(axis=0) != 0).sum())
    np.savez_compressed(outdir / "pseudobulk_counts.npz", counts=mat,
                        donor_id=meta.donor_id.astype(str).to_numpy(),
                        sym2=np.array(sym2), ens2=np.array(ens2))
    meta.to_csv(outdir / "donor_meta.csv", index=False)
    sha = hashlib.sha256((outdir / "pseudobulk_counts.npz").read_bytes()).hexdigest()
    info = dict(info, cohort_key=key, n_donors=int(len(meta)),
                age_min=float(meta.age.min()), age_max=float(meta.age.max()),
                age_span=float(meta.age.max()-meta.age.min()),
                age_sd=float(meta.age.std(ddof=1)),
                gene_coverage=cov, mapped_genes=int(info.get("mapped_genes", 0)),
                sha256_npz=sha)
    (outdir / "cohort_info.json").write_text(json.dumps(info, indent=2))
    print(key, "SAVED", json.dumps({k: info[k] for k in ["n_donors","age_min","age_max","age_span","age_sd","gene_coverage","mapped_genes","sha256_npz"]}), flush=True)
    return info

def process_gse56033(sym2):
    key = "GSE56033"
    t0 = time.time()
    path = RAW / "geo/GSE56033_series_matrix.txt.gz"
    fields, df = read_series_matrix(path)
    sm = sample_meta(fields)
    # map sample columns by GSM order
    assert list(df.columns) == sm.gsm.tolist()
    annot = parse_annot(RAW / "geo/GPL6244.annot.gz")
    mat_s, mapped = map_probes(df, annot, sym2)
    # collapse replicate donor by title base
    bases = []
    for t in sm.title:
        m = re.match(r"([^ ]+?)(BR\d+)?\s*\[CD4\]", t)
        bases.append(m.group(1) if m else t.split()[0])
    sm["donor_id"] = bases
    age_a = sm["age (yrs)"] if "age (yrs)" in sm else pd.Series(index=sm.index, dtype=object)
    age_b = sm["age"] if "age" in sm else pd.Series(index=sm.index, dtype=object)
    sm["age"] = pd.to_numeric(age_a.combine_first(age_b), errors="coerce")
    sex_a = sm["gender"] if "gender" in sm else pd.Series(index=sm.index, dtype=object)
    sex_b = sm["Sex"] if "Sex" in sm else pd.Series(index=sm.index, dtype=object)
    sex_raw = sex_a.combine_first(sex_b).astype(str).str.lower()
    sm["sex"] = sex_raw.map({"female":"F","male":"M","f":"F","m":"M"})
    sm["batch"] = sm.get("batch", "")
    mat_s.index = sm.gsm.values
    # average replicates per donor
    rows = []
    donor_mats = []
    for did, g in sm.groupby("donor_id", sort=True):
        idx = g.gsm.tolist()
        donor_mats.append(mat_s.loc[idx].mean(axis=0).to_numpy())
        rows.append(dict(donor_id=did, age=float(g.age.iloc[0]), sex=g.sex.mode().iloc[0],
                         n_cd4_cells=np.nan, batch=g.batch.mode().iloc[0] if "batch" in g else "",
                         n_replicates=len(idx), gsm=";".join(idx)))
    meta = pd.DataFrame(rows)
    keep = meta["age"].notna().to_numpy()
    meta = meta[keep].reset_index(drop=True)
    mat = np.vstack([m for m, k in zip(donor_mats, keep) if k])
    # linear intensity -> log2(x+1)
    mat = np.log2(np.clip(mat, 0, None) + 1.0)
    info = dict(source="GEO GSE56033 ImmVar CD4 naive", accession="GSE56033",
                doi="10.1016/j.cell.2014.03.043", platform="microarray (Affymetrix HuGene 1.0 ST, GPL6244)",
                platform_group="microarray", ancestry="Mixed (ImmVar Boston: EU/AA/EA)",
                value_type="log2(intensity+1)", cell_type="sorted naive CD4+ T cells (CD3+CD4+CD62L+CD25-)",
                mapped_genes=mapped, notes="12 donors with BR1 technical replicate samples averaged; 499 samples -> 487 donors",
                elapsed_sec=round(time.time()-t0,1))
    return save_cohort(key, mat, meta, info, OUT / "geo/GSE56033")

def process_gse56580(sym2):
    key = "GSE56580"; t0 = time.time()
    path = RAW / "geo/GSE56580_series_matrix.txt.gz"
    fields, df = read_series_matrix(path)
    sm = sample_meta(fields)
    assert list(df.columns) == sm.gsm.tolist()
    annot = parse_annot(RAW / "geo/GPL10558.annot.gz")
    mat, mapped = map_probes(df, annot, sym2)
    sm["age"] = sm["age (yrs)"].astype(float)
    sm["sex"] = np.nan
    sm["batch"] = sm.get("well", "")
    sm["donor_id"] = sm.gsm
    meta = sm[["gsm","donor_id","age","sex","batch","ChIP","racegendersite"]].copy()
    meta["n_cd4_cells"] = np.nan
    mat.index = sm.gsm.values
    info = dict(source="GEO GSE56580 MESA transcriptome", accession="GSE56580",
                doi="10.1161/CIRCULATIONAHA.117.031215", platform="microarray (Illumina HumanHT-12 v4, GPL10558)",
                platform_group="microarray", ancestry="Mixed (MESA)",
                value_type="log2 intensity (provided)", cell_type="CD4+ T cells (magnetic bead isolated)",
                mapped_genes=mapped, notes="sex not provided in GEO header; batch=well; racegendersite coded",
                elapsed_sec=round(time.time()-t0,1))
    return save_cohort(key, mat.to_numpy(), meta, info, OUT / "geo/GSE56580")

def process_gse131407(sym2):
    key = "GSE131407"; t0 = time.time()
    path = RAW / "geo/GSE131407_series_matrix.txt.gz"
    fields, df = read_series_matrix(path)
    sm = sample_meta(fields)
    assert list(df.columns) == sm.gsm.tolist()
    annot = parse_annot(RAW / "geo/GPL10558.annot.gz")
    mat, mapped = map_probes(df, annot, sym2)
    sm["age"] = sm["age"].astype(float)
    sm["sex"] = sm["Sex"]
    sm["batch"] = ""
    sm["donor_id"] = sm.gsm
    meta = sm[["gsm","donor_id","age","sex","batch","cell type"]].copy()
    meta["n_cd4_cells"] = np.nan
    mat.index = sm.gsm.values
    info = dict(source="GEO GSE131407 BLSA CD4", accession="GSE131407",
                doi="10.1080/15548627.2021.1907514", platform="microarray (Illumina HumanHT-12 v4, GPL10558)",
                platform_group="microarray", ancestry="European American (BLSA)",
                value_type="log2 intensity (provided)", cell_type="CD4+ T cells",
                mapped_genes=mapped, notes="healthy BLSA participants; 33 unique donors",
                elapsed_sec=round(time.time()-t0,1))
    return save_cohort(key, mat.to_numpy(), meta, info, OUT / "geo/GSE131407")

def process_immunexut(sym2, ens2):
    key = "ImmuNexUT"; t0 = time.time()
    clin = pd.read_csv(RAW / "immunexut/clinical_diagnosis_age_sex_v2.txt", sep="\t")
    hc = clin[clin.disease.astype(str).str.upper() == "HC"].copy()
    hc["age"] = pd.to_numeric(hc.age, errors="coerce")
    hc = hc.dropna(subset=["age"])
    hc_ids = hc.id.astype(str).tolist()
    ens_to_axis = {e: i for i, e in enumerate(ens2)}
    files = ["Naive_CD4_count.txt","Mem_CD4_count.txt","Fr_I_nTreg_count.txt","Fr_II_eTreg_count.txt",
             "Fr_III_T_count.txt","Th1_count.txt","Th2_count.txt","Th17_count.txt","Tfh_count.txt"]
    pb = np.zeros((len(hc_ids), len(ens2)), dtype=np.float64)
    used = set()
    for fn in files:
        p = RAW / "immunexut/counts" / fn
        hdr = pd.read_csv(p, sep="\t", nrows=0)
        cols = hdr.columns.tolist()
        present = [d for d in hc_ids if d in cols]
        used.update(present)
        df = pd.read_csv(p, sep="\t", usecols=["Gene_id"] + present)
        gid = df["Gene_id"].astype(str).str.split(".").str[0].to_numpy()
        ax = np.array([ens_to_axis.get(g, -1) for g in gid], dtype=np.int32)
        keep = ax >= 0
        if keep.any():
            vals = df.loc[keep, present].to_numpy(dtype=np.float64)
            for j, d in enumerate(present):
                row = hc_ids.index(d)
                # sum multiple Ensembl rows mapping to same axis
                np.add.at(pb[row], ax[keep], vals[:, j])
        print(key, "read", fn, "present", len(present), "rows", len(df), flush=True)
    # keep donors present in at least one CD4 subset
    keep_rows = [i for i, d in enumerate(hc_ids) if d in used]
    hc = hc.set_index("id").loc[[hc_ids[i] for i in keep_rows]].reset_index()
    pb = pb[keep_rows]
    meta = pd.DataFrame(dict(donor_id=hc.id.astype(str), age=hc.age.astype(float),
                             sex=hc.sex.astype(str), batch="", n_cd4_cells=np.nan,
                             n_cd4_subsets=len(files)))
    info = dict(source="NBDC/DDBJ ImmuNexUT E-GEAD-397", accession="E-GEAD-397",
                doi="10.1038/s41590-021-00976-4", platform="bulk RNA-seq (9 sorted CD4+ T-cell subsets summed)",
                platform_group="bulk RNA-seq", ancestry="Japanese (Asian)",
                value_type="raw counts (sum of 9 CD4+ subsets)", cell_type="CD4+ T cells (Naive, Mem, Treg, Th1, Th2, Th17, Tfh)",
                mapped_genes=int(len(set(ens2))), notes="79 healthy controls (HC); counts summed across 9 CD4 subsets per donor",
                elapsed_sec=round(time.time()-t0,1))
    return save_cohort(key, pb, meta, info, OUT / "immunexut")

if __name__ == "__main__":
    sym2, ens2 = load_axis()
    process_gse56033(sym2)
    process_gse56580(sym2)
    process_gse131407(sym2)
    process_immunexut(sym2, ens2)
