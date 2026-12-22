"""Step 15 — GSE78840 age-signature audit: covariate spec, leverage, split-half reliability.

Recomputes the GSE78840 signed t-statistic (Z2) from the raw series matrix and checks:
  * baseline == stored Z2 (max abs diff)
  * alternative covariate sets: age+gender only; age+gender+chip; age+gender+section
  * trimming top-5% leverage subjects (hat diagonal of W)
  * split-half reliability of the signature (random 100/100 donor splits)
  * cross-source rho (Zhu weight vs each variant signature) on the Freimer 3x22 tensor
Also audits the GSE78840 sample design: chips, sections, age distribution, batch confounding.

Writes 04_results/tables/gse78840_audit.json
"""
import csv
import gzip
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

DL = ROOT / "01_data" / "raw_download"
OUT = ROOT / "04_results" / "tables"


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def cross_rho(y, w1, w2):
    s1 = y @ (w1 / np.linalg.norm(w1))
    s2 = y @ (w2 / np.linalg.norm(w2))
    M = unit(rank_rows(s1)) @ unit(rank_rows(s2)).T
    return float(M[~np.eye(len(M), dtype=bool)].mean())


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Y2 = z["Y2"].astype(np.float64)
    Z1 = z["Z1"].astype(float)
    Z2 = z["Z2"].astype(float)
    ix_names = [str(x) for x in z["sym2"]]

    # ---- sample table ----
    p = DL / "GSE78840_series_matrix.txt.gz"
    text = zlib.decompressobj(31).decompress(p.read_bytes()).decode(errors="replace")
    body = text.split("!series_matrix_table_begin")[0].splitlines()

    def vals(s):
        return next(csv.reader([s], delimiter="\t"))[1:]

    title = vals(next(s for s in body if s.startswith("!Sample_title")))
    info = pd.DataFrame([{"title": t} for t in title])
    for s in body:
        if s.startswith("!Sample_characteristics_ch1"):
            for dd, v in zip(info.to_dict("records"), vals(s), strict=True):
                pass
            for i, v in enumerate(vals(s)):
                key, mark, value = v.partition(": ")
                if mark:
                    info.loc[i, key.lower()] = value
        if s.startswith("!Sample_geo_accession"):
            info["gsm"] = vals(s)
    m = DL / "GSE59065_series_matrix.txt.gz"
    mt = zlib.decompressobj(31).decompress(m.read_bytes()).decode(errors="replace")
    ever = set()
    for line in mt.splitlines():
        if line.startswith("!Sample_title"):
            for t in next(csv.reader([line], delimiter="\t"))[1:]:
                ever.add(t.split("_")[1].split()[0])
    cd = info[info.title.str.contains("_CD4 ")].copy()
    n0 = len(cd)
    cd = cd[~cd.title.str.split("_").str[1].isin(ever)].reset_index(drop=True)
    cd["age"] = cd.age.astype(float)
    design = {}
    design["n_chips"] = int(cd["sentrix.barcode"].nunique())
    design["chip_size"] = cd["sentrix.barcode"].value_counts().describe().round(2).to_dict()
    design["n_sections"] = int(cd["sample.section"].nunique())
    design["n_singleton_chips"] = int((cd["sentrix.barcode"].value_counts() == 1).sum())
    design["n_subjects_in_singleton_chips"] = int(cd["sentrix.barcode"].map(cd["sentrix.barcode"].value_counts()).eq(1).sum())
    design["section_counts"] = {str(k): int(v) for k, v in cd["sample.section"].value_counts().items()}
    design["gender_counts"] = {str(k): int(v) for k, v in cd.gender.value_counts().items()}

    def dummy(cols):
        X = pd.get_dummies(cd[cols], drop_first=True).to_numpy(float)
        return np.c_[np.ones(len(cd)), X]

    def age_t(X):
        age = cd.age.to_numpy() / 10
        W = np.c_[X, age]
        h = age - X @ np.linalg.pinv(X) @ age
        return W, h

    lab = pd.read_csv(DL / "GPL10558.annot.gz", compression="gzip", sep="\t", skiprows=28,
                      usecols=["ID", "Gene symbol"], quoting=csv.QUOTE_NONE)
    lab = lab[lab.ID.str.startswith("ILMN_") & lab["Gene symbol"].notna()]
    lab = lab[~lab.ID.duplicated(keep=False)]
    df = pd.read_csv(DL / "GSE78840_series_matrix.txt.gz", compression="gzip", sep="\t",
                     skiprows=pos + 1 if (pos := next(i for i, l in enumerate(gzip.open(p, "rt", errors="replace")) if l.startswith("!series_matrix_table_begin"))) else 0,
                     index_col=0, usecols=["ID_REF", *cd.gsm], low_memory=False)
    df = df.loc[df.index.str.startswith("ILMN_"), cd.gsm]
    df = df.join(lab.set_index("ID"), how="left").groupby("Gene symbol").median().dropna()
    signals = df.loc[ix_names].to_numpy().T          # (200, 5116)
    assert signals.shape == (len(cd), len(ix_names)), signals.shape

    def tstat(W, h, S):
        B = S.T @ h / (h @ h)
        err = S - W @ np.linalg.pinv(W) @ S
        return B * np.sqrt((len(S) - np.linalg.matrix_rank(W)) * (h @ h) / (err ** 2).sum(0))

    out = {"design": design, "n_cd4_total": int(n0), "n_used": int(len(cd)),
           "age": {"min": float(cd.age.min()), "median": float(cd.age.median()), "max": float(cd.age.max())}}

    # baseline (exact reproduction)
    X0 = dummy(["gender", "sentrix.barcode", "sample.section"])
    W0, h0 = age_t(X0)
    z_base = tstat(W0, h0, signals)
    out["baseline_vs_stored_maxabs"] = float(np.max(np.abs(z_base - Z2)))
    out["baseline_pearson_stored"] = float(np.corrcoef(z_base, Z2)[0, 1])

    # leverage of baseline design
    Hd = W0 @ np.linalg.pinv(W0)
    lev = np.diag(Hd)
    out["leverage"] = {"mean": float(lev.mean()), "max": float(lev.max()),
                       "n_gt_2p_over_n": int((lev > 2 * W0.shape[1] / len(cd)).sum()),
                       "thr_2p_over_n": float(2 * W0.shape[1] / len(cd))}

    variants = {}
    # (1) age + gender only
    X1 = dummy(["gender"])
    W1, h1 = age_t(X1)
    z1 = tstat(W1, h1, signals)
    variants["age_gender_only"] = z1
    # (2) age + gender + chip only (no section)
    X2 = dummy(["gender", "sentrix.barcode"])
    W2, h2 = age_t(X2)
    z2 = tstat(W2, h2, signals)
    variants["age_gender_chip"] = z2
    # (3) age + gender + section only
    X3 = dummy(["gender", "sample.section"])
    W3, h3 = age_t(X3)
    variants["age_gender_section"] = tstat(W3, h3, signals)
    # (4) trim top 5% leverage subjects
    keep = lev <= np.quantile(lev, 0.95)
    Xt = dummy(["gender", "sentrix.barcode", "sample.section"])[keep]
    # recompute with subset
    cd_sub = cd[keep].reset_index(drop=True)

    def age_t_sub(X, age):
        W = np.c_[X, age]
        h = age - X @ np.linalg.pinv(X) @ age
        return W, h
    Wt, ht = age_t_sub(Xt, cd_sub.age.to_numpy() / 10)
    variants["trim_leverage_top5"] = tstat(Wt, ht, signals[keep])
    # (5) remove one section level with smallest count (if any tiny group) -> skip; instead check drop section 1? no

    # split-half reliability
    rng = np.random.default_rng(20261218)
    sh_corr, sh_cross, sh_pear, sh_sign = [], [], [], []
    for _ in range(30):
        perm = rng.permutation(len(cd))
        halves = []
        for half in (perm[:100], perm[100:]):
            cdh = cd.iloc[half].reset_index(drop=True)
            Xh = pd.get_dummies(cdh[["gender", "sentrix.barcode", "sample.section"]], drop_first=True).to_numpy(float)
            Xh = np.c_[np.ones(len(cdh)), Xh]
            eh = cdh.age.to_numpy() / 10
            Wh = np.c_[Xh, eh]
            hh = eh - Xh @ np.linalg.pinv(Xh) @ eh
            halves.append(tstat(Wh, hh, signals[half]))
        first, second = halves
        sh_corr.append(float(pd.Series(first).corr(pd.Series(second), method="spearman")))
        sh_pear.append(float(np.corrcoef(first, second)[0, 1]))
        sh_sign.append(float((np.sign(first) == np.sign(second)).mean()))
        sh_cross.append(cross_rho(Y2, Z1, first))
    out["split_half"] = {"spearman_between_halves_mean": float(np.mean(sh_corr)),
                         "pearson_between_halves_mean": float(np.mean(sh_pear)),
                         "sign_agreement_between_halves": float(np.mean(sh_sign)),
                         "spearman_between_halves_q": [float(x) for x in np.quantile(sh_corr, [.05, .5, .95])],
                         "cross_rho_zhu_vs_half_mean": float(np.mean(sh_cross)),
                         "cross_rho_zhu_vs_half_q": [float(x) for x in np.quantile(sh_cross, [.05, .5, .95])]}

    var_out = {}
    for k, v in variants.items():
        var_out[k] = {
            "pearson_with_baseline": float(np.corrcoef(v, Z2)[0, 1]),
            "spearman_with_baseline": float(pd.Series(v).corr(pd.Series(Z2), method="spearman")),
            "cross_rho_with_zhu": cross_rho(Y2, Z1, v),
            "same_source_cross_donor": float((unit(rank_rows(Y2 @ (v / np.linalg.norm(v)))) @
                                              unit(rank_rows(Y2 @ (v / np.linalg.norm(v)))).T)[~np.eye(3, dtype=bool)].mean()),
        }
        print(k, {kk: round(vv, 4) for kk, vv in var_out[k].items()}, flush=True)
    out["variants"] = var_out
    out["baseline"] = {"cross_rho_with_zhu": cross_rho(Y2, Z1, Z2)}
    out["split_half"]["valid"] = True
    (OUT / "gse78840_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ["design", "age", "baseline_vs_stored_maxabs",
                                           "baseline_pearson_stored", "leverage", "split_half"]}, indent=1))


if __name__ == "__main__":
    main()
