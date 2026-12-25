#!/usr/bin/env python3
import glob, re, os, numpy as np, pandas as pd
base="/home/sine/ProB/01_data/raw_ext/v12_cohorts/meta"
for fn in sorted(glob.glob(base+"/*.header.txt")):
    lines=open(fn, errors="ignore").read().splitlines()
    print("\n=====", os.path.basename(fn))
    for l in lines:
        if l.startswith("!Series_title") or l.startswith("!Series_overall_design"):
            print(l[:400])
    # collect sample fields
    fields={}
    for l in lines:
        if l.startswith("!Sample_"):
            parts=l.split("\t")
            key=parts[0]
            vals=parts[1:]
            fields.setdefault(key, []).append(vals)
    # characteristics keys are split across lines; extract key prefixes from each line
    chars=[]
    for vals in fields.get("!Sample_characteristics_ch1", []):
        # key before colon from first non-empty
        key=None
        for v in vals:
            if ":" in v:
                key=v.split(":")[0]; break
        uniq=sorted(set(vals))
        chars.append((key,len(vals),len(uniq),uniq[:8]))
    print("n samples", len(fields.get("!Sample_title",[[]])[0]))
    print("source uniq", sorted(set(fields.get("!Sample_source_name_ch1",[[]])[0]))[:5])
    for key,n,u,ex in chars:
        print("  CHAR",key,"n",n,"uniq",u,"ex",ex)
