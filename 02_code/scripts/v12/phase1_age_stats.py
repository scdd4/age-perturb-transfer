#!/usr/bin/env python3
import re, numpy as np, pandas as pd
from pathlib import Path
B=Path("/home/sine/ProB/01_data/raw_ext/v12_cohorts/meta")
def read_header(fn):
    lines=open(fn,errors="ignore").read().splitlines()
    fields={}
    for l in lines:
        if l.startswith("!Sample_"):
            p=l.split("\t")
            fields.setdefault(p[0],[]).append([x.strip('"') for x in p[1:]])
    return fields
def char_table(fields):
    # each characteristic line corresponds to one key; get key from first value
    out={}
    n=len(fields.get("!Sample_title",[[]])[0])
    for vals in fields.get("!Sample_characteristics_ch1",[]):
        key=None
        for v in vals:
            if ":" in v:
                key=v.split(":")[0].strip(); break
        if key is None: key="none"
        # values may contain mixed keys due weird GEO; align per sample, extract after colon
        arr=[]
        for v in vals:
            arr.append(v.split(":",1)[1].strip() if ":" in v else v.strip())
        out[key]=arr
    return n,out
for fn in ["GSE56033_GSE56033_series_matrix.txt.gz.header.txt","GSE56580_GSE56580_series_matrix.txt.gz.header.txt","GSE74937_GSE74937_series_matrix.txt.gz.header.txt","GSE214546_GSE214546_series_matrix.txt.gz.header.txt","GSE231906_GSE231906-GPL24676_series_matrix.txt.gz.header.txt"]:
    f=read_header(B/fn); n,ch=char_table(f)
    titles=f.get("!Sample_title",[[]])[0]
    print("\n===",fn,"n",n)
    print("titles sample",titles[:5])
    # find age key
    agekey=[k for k in ch if "age" in k.lower()][0]
    def parse_age(s):
        s=s.strip()
        m=re.match(r"(\d+(?:\.\d+)?)\s*year", s, re.I)
        if m: return float(m.group(1))
        m=re.match(r"(\d+(?:\.\d+)?)\s*month", s, re.I)
        if m: return float(m.group(1))/12
        try: return float(s)
        except: return np.nan
    ages=np.array([parse_age(x) for x in ch[agekey]])
    ok=~np.isnan(ages)
    a=ages[ok]
    print("age key",agekey,"parsed",ok.sum(),"min",a.min() if len(a) else None,"max",a.max() if len(a) else None,"span",a.max()-a.min() if len(a) else None,"sd",a.std(ddof=1) if len(a)>1 else None)
    print("age unique", sorted(set(a))[:10], "...", sorted(set(a))[-5:])
    # print keys
    print("keys", list(ch.keys()))
    if "tissue" in ch:
        print("tissue counts", pd.Series(ch["tissue"]).value_counts().to_dict())
    if "cell type" in ch:
        print("cell type counts", pd.Series(ch["cell type"]).value_counts().to_dict())
    # subject id key
    sk=[k for k in ch if "subject" in k.lower()]
    if sk:
        print("subject key",sk[0],"unique",len(set(ch[sk[0]])), "sample", ch[sk[0]][:5])
