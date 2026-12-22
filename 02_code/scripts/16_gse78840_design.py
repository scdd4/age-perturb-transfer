"""Step 16 — design diagnostics for the GSE78840 signature (why split-half weights are unstable).

Computes, for the full 200-donor sample and for 30 random 100-donor halves:
  rank of the covariate design W (age + intercept + gender + chip + section dummies),
  residual age variance h'h, share of subjects with leverage = 1 (saturated by their own
  chip/section dummy), R^2 of age ~ covariates.
Saves 04_results/tables/gse78840_design.json
"""
import csv
import gzip
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DL = ROOT / "01_data" / "raw_download"
OUT = ROOT / "04_results" / "tables"


def main():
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
                k, m, val = v.partition(": ")
                if m:
                    info.loc[i, k.lower()] = val
    m = DL / "GSE59065_series_matrix.txt.gz"
    mt = zlib.decompressobj(31).decompress(m.read_bytes()).decode(errors="replace")
    ever = set(t.split("_")[1].split()[0] for l in mt.splitlines() if l.startswith("!Sample_title")
               for t in next(csv.reader([l], delimiter="\t"))[1:])
    cd = info[info.title.str.contains("_CD4 ")].copy()
    cd = cd[~cd.title.str.split("_").str[1].isin(ever)].reset_index(drop=True)
    cd["age"] = cd.age.astype(float)

    def stats(cd_):
        X = pd.get_dummies(cd_[["gender", "sentrix.barcode", "sample.section"]], drop_first=True).to_numpy(float)
        X = np.c_[np.ones(len(cd_)), X]
        age = cd_.age.to_numpy() / 10.0
        rank = int(np.linalg.matrix_rank(X))
        h = age - X @ np.linalg.pinv(X) @ age
        lev = np.diag(X @ np.linalg.pinv(X))
        r2 = 1 - float(h @ h) / float(((age - age.mean()) ** 2).sum())
        return dict(n=int(len(cd_)), rank_W=rank, n_params=X.shape[1], h2=float(h @ h),
                    r2_age_X=r2, n_leverage_1=int((lev > 0.999).sum()),
                    share_leverage_1=float((lev > 0.999).mean()), max_leverage=float(lev.max()))

    out = {"full": stats(cd)}
    rng = np.random.default_rng(1)
    halves = []
    for _ in range(30):
        perm = rng.permutation(len(cd))
        for half in (perm[:100], perm[100:]):
            halves.append(stats(cd.iloc[half].reset_index(drop=True)))
    keys = ["rank_W", "h2", "r2_age_X", "share_leverage_1"]
    out["halves_mean"] = {k: float(np.mean([h_[k] for h_ in halves])) for k in keys}
    out["halves_range"] = {k: [float(np.min([h_[k] for h_ in halves])), float(np.max([h_[k] for h_ in halves]))] for k in keys}
    (OUT / "gse78840_design.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
