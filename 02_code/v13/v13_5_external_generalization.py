#!/usr/bin/env python3
"""V13-5: External generalization across (1) Song 2025 (5,083 targets, Untreated & Activated)
for all 11 CD4+ cohorts (W_mix) & 8 uniform cohorts (W_unif), and (2) Second cell type:
5 independent human CD8+ T-cell aging cohorts (CIMA, SoundLife, Kasela/GSE78840, ImmuNexUT,
Wells/GSE214546) evaluated on McCutcheon 2023 CD8+ CRISPRi Perturb-seq (GSE218985),
Song 2025, and Zhu 2026.

Also caches GSE214546 Naive_CD4 and Memory_CD4 donor pseudobulks under 04_results/tables/v13/
for instant reuse in V13-2. Never modifies any v11/v12 frozen files.
Output: 04_results/tables/v13/v13_5_external_generalization.json
"""
import csv, gzip, io, json, re, sys, tarfile, time, zipfile, zlib
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix
from scipy.stats import spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT_DIR = ROOT / "04_results/tables/v13"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v13_5_external_generalization.json"
SUB_DIR = OUT_DIR / "gse214546_subsets"
SUB_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261225
NBOOT = 5000


def draw_boot_idxs(K, rng, nboot=NBOOT):
    idxs = np.empty((nboot, K), dtype=np.int64)
    for b in range(nboot):
        while True:
            idx = rng.integers(0, K, K)
            if np.any(idx != idx[0]):
                idxs[b] = idx
                break
    return idxs


def boot_distinct_vals(R, boot_idxs):
    vals = np.empty(boot_idxs.shape[0], dtype=np.float64)
    for b in range(boot_idxs.shape[0]):
        idx = boot_idxs[b]
        mask = idx[:, None] != idx[None, :]
        vals[b] = R[np.ix_(idx, idx)][mask].mean()
    return vals


def eval_c0_c1_panel(A, W0, W1, order, rng):
    K = len(order)
    pairs = V.pair_indices(K)
    iu = np.triu_indices(K, 1)
    S0 = A @ W0.T; S1 = A @ W1.T
    R0 = V.rho_mat(S0); R1 = V.rho_mat(S1)
    bidx = draw_boot_idxs(K, rng, NBOOT)
    b0 = boot_distinct_vals(R0, bidx); b1 = boot_distinct_vals(R1, bidx); bd = b1 - b0
    rm = A.mean(1)
    rm0 = [abs(float(spearmanr(S0[:, j], rm).statistic)) for j in range(K)]
    rm1 = [abs(float(spearmanr(S1[:, j], rm).statistic)) for j in range(K)]
    Ac = A - A.mean(0)
    Cov = (Ac.T @ Ac) / max(A.shape[0] - 1, 1)
    p0 = V.arcsin_pred(Cov, W0)[iu]; o0 = R0[iu]
    p1 = V.arcsin_pred(Cov, W1)[iu]; o1 = R1[iu]
    return {
        "n_targets": int(A.shape[0]), "K": K, "n_pairs": len(pairs),
        "C0_mean": round(float(o0.mean()), 4),
        "C0_ci95_boot": [round(float(np.quantile(b0, 0.025)), 4), round(float(np.quantile(b0, 0.975)), 4)],
        "C0_neg_frac": round(float((o0 < 0).mean()), 4),
        "C1_mean": round(float(o1.mean()), 4),
        "C1_ci95_boot": [round(float(np.quantile(b1, 0.025)), 4), round(float(np.quantile(b1, 0.975)), 4)],
        "C1_neg_frac": round(float((o1 < 0).mean()), 4),
        "C1_minus_C0": {
            "mean": round(float(o1.mean() - o0.mean()), 4),
            "ci95_boot": [round(float(np.quantile(bd, 0.025)), 4), round(float(np.quantile(bd, 0.975)), 4)],
            "p_one_sided": round(float(np.mean(bd <= 0.0)), 5),
        },
        "abs_rho_row_mean": {"C0": round(float(np.mean(rm0)), 4), "C1": round(float(np.mean(rm1)), 4)},
        "arcsin": {
            "C0_r": round(float(np.corrcoef(o0, p0)[0, 1]), 4),
            "C0_rmse": round(float(np.sqrt(np.mean((o0 - p0) ** 2))), 4),
            "C1_r": round(float(np.corrcoef(o1, p1)[0, 1]), 4),
            "C1_rmse": round(float(np.sqrt(np.mean((o1 - p1) ** 2))), 4),
        },
        "R0_matrix": np.round(R0, 4).tolist(),
        "R1_matrix": np.round(R1, 4).tolist(),
    }


def ols_age_tstat(mat, ages, sex=None, is_counts=True):
    """Unified OLS t-stat for age10 (+ sex if variable). Dynamic column index age_idx == 1."""
    mat = np.asarray(mat, dtype=np.float64)
    if is_counts:
        lib = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        Y = np.log2(mat / lib * 1e6 + 1.0)
    else:
        Y = mat.copy()
    ages = np.asarray(ages, dtype=np.float64)
    keep_d = np.isfinite(ages)
    Y = Y[keep_d]; ages = ages[keep_d]
    if sex is not None:
        sex = np.asarray(sex)[keep_d]
    n, G = Y.shape
    # Gene filter: finite >= 80% and sd > 1e-8
    fin = np.isfinite(Y)
    good_g = (fin.mean(axis=0) >= 0.80) & (np.nanstd(Y, axis=0) > 1e-8)
    col_med = np.nanmedian(Y, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    inds = np.where(~fin)
    Y[inds] = np.take(col_med, inds[1])

    age10 = (ages - ages.mean()) / 10.0
    cols = [np.ones(n), age10]
    col_names = ["intercept", "age10"]
    if sex is not None:
        sx = pd.Categorical(pd.Series(sex).astype(str)).codes.astype(float)
        if np.std(sx) > 1e-6:
            cols.append((sx - sx.mean()) / sx.std())
            col_names.append("sex")
    X = np.column_stack(cols)
    age_idx = col_names.index("age10")
    assert age_idx == 1
    df = n - X.shape[1]
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ (X.T @ Y)
    res = Y - X @ B
    s2 = np.sum(res ** 2, axis=0) / max(df, 1)
    se = np.sqrt(np.maximum(s2 * XtX_inv[age_idx, age_idx], 1e-18))
    t = np.where(good_g, B[age_idx] / se, 0.0)
    t = np.where(np.isfinite(t), t, 0.0)
    return t, int(n), int(good_g.sum())


def load_mccutcheon_cd8(sym):
    """Load McCutcheon 2023 GSE218985 CD8+ CRISPRi Perturb-seq (exact logic of v11 06_panels13_c0c1.py)."""
    BASE = V.C.EXT / "gse218985"
    def donor_pb(dd):
        feat = pd.read_csv(BASE / dd / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
        Mm = mmread(BASE / dd / "matrix.mtx.gz").tocsc()
        gi = np.flatnonzero(feat.type.to_numpy() == "CRISPR Guide Capture")
        gene_i = np.flatnonzero(feat.type.to_numpy() == "Gene Expression")
        Gc = Mm[gi].toarray()
        tot = Gc.sum(0); am = Gc.argmax(0); mx = Gc.max(0)
        ok = (tot >= 2) & (mx >= 0.5 * tot)
        lab = feat.name.to_numpy()[gi][am][ok]
        Gg = Mm[gene_i][:, ok].tocsc()
        gsym = feat.name.to_numpy()[gene_i]
        first = {}
        for i_, s_ in enumerate(gsym):
            if s_ not in first: first[s_] = i_
        rows = np.array([first.get(s_, -1) for s_ in sym])
        lib = np.asarray(Gg.sum(0)).ravel()
        P = {}
        for g in sorted(set(lab)):
            cols = np.flatnonzero(lab == g)
            if len(cols) < 5: continue
            v = np.asarray(Gg[:, cols].sum(1)).ravel() / lib[cols].sum() * 1e4
            vv = np.log2(v[rows.clip(0)] + 1.0); vv[rows < 0] = 0.0
            P[g] = vv
        P = pd.DataFrame(P).T
        ntg = [g for g in P.index if g.startswith("NT_")]
        base = P.loc[ntg].mean(0)
        tgts = {}
        for g in P.index:
            if g.startswith("NT_"): continue
            tg = g.rsplit("_", 1)[0]
            tgts.setdefault(tg, []).append(P.loc[g] - base)
        return pd.DataFrame({tg: pd.concat(v, axis=1).mean(1) for tg, v in tgts.items()}).T
    don = {dd: donor_pb(dd) for dd in ["D1", "D2", "D3"]}
    common = sorted(set.intersection(*[set(T.index) for T in don.values()]))
    A = np.stack([don[dd].loc[common].to_numpy() for dd in ["D1", "D2", "D3"]]).mean(0)
    return A, np.array(common)


def extract_kasela_cd8(sym2):
    DL = ROOT / "01_data/raw_download"
    p = DL / "GSE78840_series_matrix.txt.gz"
    text = zlib.decompressobj(31).decompress(p.read_bytes()).decode(errors="replace")
    body = text.split("!series_matrix_table_begin")[0].splitlines()
    def vals(s): return next(csv.reader([s], delimiter="\t"))[1:]
    title = vals(next(s for s in body if s.startswith("!Sample_title")))
    info = pd.DataFrame([{"title": t} for t in title])
    for s in body:
        if s.startswith("!Sample_characteristics_ch1"):
            for i, v in enumerate(vals(s)):
                k, mk, val = v.partition(": ")
                if mk: info.loc[i, k.lower()] = val
        if s.startswith("!Sample_geo_accession"):
            info["gsm"] = vals(s)
    # Deduplicate against GSE59065
    m = DL / "GSE59065_series_matrix.txt.gz"
    mt = zlib.decompressobj(31).decompress(m.read_bytes()).decode(errors="replace")
    ever = set()
    for line in mt.splitlines():
        if line.startswith("!Sample_title"):
            for tt in next(csv.reader([line], delimiter="\t"))[1:]:
                ever.add(tt.split("_")[1].split()[0])
    cd = info[info.title.str.contains("_CD8 ")].copy()
    cd = cd[~cd.title.str.split("_").str[1].isin(ever)].reset_index(drop=True)
    cd["age"] = cd["age"].astype(float)
    pos = next(i for i, l in enumerate(gzip.open(p, "rt", errors="replace")) if l.startswith("!series_matrix_table_begin"))
    lab = pd.read_csv(DL / "GPL10558.annot.gz", compression="gzip", sep="\t", skiprows=28,
                      usecols=["ID", "Gene symbol"], quoting=csv.QUOTE_NONE)
    lab = lab[lab.ID.str.startswith("ILMN_") & lab["Gene symbol"].notna()]
    lab = lab[~lab.ID.duplicated(keep=False)]
    df = pd.read_csv(p, compression="gzip", sep="\t", skiprows=pos + 1, index_col=0,
                     usecols=["ID_REF", *cd.gsm], low_memory=False)
    df = df.loc[df.index.str.startswith("ILMN_"), cd.gsm]
    df = df.join(lab.set_index("ID"), how="left").groupby("Gene symbol").median().dropna()
    mat = df.reindex(sym2).to_numpy(dtype=np.float64).T
    t, n, n_good = ols_age_tstat(mat, cd["age"].to_numpy(float), cd["gender"].to_numpy(), is_counts=False)
    return t, {"n_donors": n, "age_min": float(cd["age"].min()), "age_max": float(cd["age"].max()),
               "platform": "microarray", "ancestry": "European", "n_good_genes": n_good}


def extract_immunexut_cd8(ens2):
    RAW = ROOT / "01_data/raw_ext/v12_cohorts/immunexut"
    clin = pd.read_csv(RAW / "clinical_diagnosis_age_sex_v2.txt", sep="\t")
    hc = clin[clin.disease.astype(str).str.upper() == "HC"].copy()
    hc["age"] = pd.to_numeric(hc["age"], errors="coerce")
    hc = hc.dropna(subset=["age"])
    hc_ids = hc["id"].astype(str).tolist()
    ens_to_axis = {e: i for i, e in enumerate(ens2)}
    cd8_files = {"Naive_CD8_count.txt", "CM_CD8_count.txt", "EM_CD8_count.txt", "TEMRA_CD8_count.txt", "Mem_CD8_count.txt"}
    pb = np.zeros((len(hc_ids), len(ens2)), dtype=np.float64)
    used = set()
    with zipfile.ZipFile(RAW / "E-GEAD-397.processed.zip") as zf:
        with zf.open("count.tar") as tf_raw:
            with tarfile.open(fileobj=io.BytesIO(tf_raw.read())) as tf:
                for mem in tf.getmembers():
                    if Path(mem.name).name not in cd8_files:
                        continue
                    fobj = tf.extractfile(mem)
                    df = pd.read_csv(fobj, sep="\t")
                    present = [d for d in hc_ids if d in df.columns]
                    used.update(present)
                    gid = df["Gene_id"].astype(str).str.split(".").str[0].to_numpy()
                    ax = np.array([ens_to_axis.get(g, -1) for g in gid], dtype=np.int32)
                    keep = ax >= 0
                    if keep.any():
                        vals = df.loc[keep, present].to_numpy(dtype=np.float64)
                        for j, d in enumerate(present):
                            np.add.at(pb[hc_ids.index(d)], ax[keep], vals[:, j])
    keep_rows = [i for i, d in enumerate(hc_ids) if d in used]
    hc = hc.set_index("id").loc[[hc_ids[i] for i in keep_rows]].reset_index()
    pb = pb[keep_rows]
    t, n, n_good = ols_age_tstat(pb, hc["age"].to_numpy(float), hc["sex"].to_numpy(), is_counts=True)
    return t, {"n_donors": n, "age_min": float(hc["age"].min()), "age_max": float(hc["age"].max()),
               "platform": "bulk RNA-seq", "ancestry": "Asian", "n_good_genes": n_good}


def extract_gse214546_cd8_and_cache_cd4_subsets(ens2):
    """Single pass over the 48 GSE214546 h5 files: extracts CD8, CD4 Naive, and CD4 Memory pseudobulks."""
    if (SUB_DIR / "CD8_pb.npz").exists() and (SUB_DIR / "Naive_CD4_pb.npz").exists() and (SUB_DIR / "Memory_CD4_pb.npz").exists():
        zc = np.load(SUB_DIR / "CD8_pb.npz", allow_pickle=True)
        t, n, n_good = ols_age_tstat(zc["counts"], zc["ages"], zc["sex"], is_counts=True)
        ages = zc["ages"].astype(float)
        return t, {"n_donors": n, "age_min": float(ages.min()), "age_max": float(ages.max()),
                   "total_cells": int(zc["n_cells"].sum()), "platform": "scRNA-seq", "ancestry": "Mixed", "n_good_genes": n_good}
    H5 = ROOT / "01_data/raw_ext/v12_cohorts/gse214546/h5"
    ens_to_axis = {e: i for i, e in enumerate(ens2)}
    sm = pd.read_csv(H5 / "samples.csv")
    subsets = {
        "CD8": ["CD8 Naive", "CD8 effector"],
        "Naive_CD4": ["CD4 Naive"],
        "Memory_CD4": ["CD4 Memory"],
    }
    rows_sub = {k: [] for k in subsets}
    mats_sub = {k: [] for k in subsets}
    for _, r in sm.iterrows():
        fp = H5 / r["out"]
        if not fp.exists() or fp.stat().st_size < 100000:
            continue
        with h5py.File(fp, "r") as f:
            labels = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["matrix/observations/seurat_pbmc_type"][:]])
            shape = tuple(int(x) for x in f["matrix/shape"][:])
            data = f["matrix/data"][:]
            indices = f["matrix/indices"][:]
            indptr = f["matrix/indptr"][:]
            gid = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["matrix/features/id"][:]])
        rowmap = np.array([ens_to_axis.get(g.split(".")[0], -1) for g in gid], dtype=np.int32)
        keep_g = rowmap >= 0
        ax = rowmap[keep_g]
        M = csc_matrix((data.astype(np.float32), indices.astype(np.int32), indptr.astype(np.int32)), shape=shape)
        M_ax = M[keep_g, :]
        for sk, slist in subsets.items():
            sel = np.where(np.isin(labels, slist))[0]
            if len(sel) < 20:
                continue
            vec = np.asarray(M_ax[:, sel].sum(axis=1)).ravel()
            pb = np.zeros(len(ens2), dtype=np.float32)
            np.add.at(pb, ax, vec)
            mats_sub[sk].append(pb)
            rows_sub[sk].append(dict(donor_id=str(r["subject_id"]), age=float(r["age"]), sex=str(r["Sex"]), n_cells=int(len(sel))))
    # Cache Naive_CD4 and Memory_CD4 for V13-2
    for sk in ["Naive_CD4", "Memory_CD4", "CD8"]:
        dfm = pd.DataFrame(rows_sub[sk])
        mat = np.vstack(mats_sub[sk]).astype(np.float32)
        dfm.to_csv(SUB_DIR / f"{sk}_meta.csv", index=False)
        np.savez_compressed(SUB_DIR / f"{sk}_pb.npz", counts=mat, donor_ids=dfm["donor_id"].to_numpy(),
                            ages=dfm["age"].to_numpy(float), sex=dfm["sex"].to_numpy(), n_cells=dfm["n_cells"].to_numpy(int))
    df_cd8 = pd.DataFrame(rows_sub["CD8"])
    mat_cd8 = np.vstack(mats_sub["CD8"])
    t, n, n_good = ols_age_tstat(mat_cd8, df_cd8["age"].to_numpy(float), df_cd8["sex"].to_numpy(), is_counts=True)
    return t, {"n_donors": n, "age_min": float(df_cd8["age"].min()), "age_max": float(df_cd8["age"].max()),
               "total_cells": int(df_cd8["n_cells"].sum()), "platform": "scRNA-seq", "ancestry": "Mixed", "n_good_genes": n_good}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, audit12 = V.load_v12()
    sym2, z_arr = V.C.load_axis()
    ens2 = [str(x) for x in z_arr["ens2"]]

    out = {
        "meta": {"seed": SEED, "nboot": NBOOT},
        "song2025_cd4_11cohorts": {},
        "cd8_cohorts_inventory": {},
        "cd8_generalization": {},
        "cd8_4rnaseq_sensitivity": {},
    }

    # ============================================================== 1) Song 2025 (5,083 targets) full 11c & 8c report
    print("=== 1) Song 2025 (5,083 targets) full 11-cohort & 8-cohort generalization ===", flush=True)
    S6 = np.load(V.C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
    for var in ["mix", "unif"]:
        order = audit12[f"{var}_order"]
        W0, W1, _, _ = V.get_weights(z12, var)
        out["song2025_cd4_11cohorts"][var] = {}
        for cond_label, key in [("Untreated", "A_scm_untreated"), ("Activated", "A_scm_activated")]:
            A_song = S6[key].astype(np.float64)
            res = eval_c0_c1_panel(A_song, W0, W1, order, rng)
            out["song2025_cd4_11cohorts"][var][cond_label] = res
            print(f"  Song2025 {var} {cond_label}: C0={res['C0_mean']} -> C1={res['C1_mean']} "
                  f"(diff={res['C1_minus_C0']['mean']} CI={res['C1_minus_C0']['ci95_boot']} p1={res['C1_minus_C0']['p_one_sided']}) "
                  f"neg={res['C0_neg_frac']}->{res['C1_neg_frac']} rm={res['abs_rho_row_mean']['C0']}->{res['abs_rho_row_mean']['C1']} "
                  f"copula_r={res['arcsin']['C0_r']}/{res['arcsin']['C1_r']}", flush=True)

    # ============================================================== 2) 5 independent CD8+ T-cell aging cohorts
    print("=== 2) Extracting 5 independent CD8+ T-cell aging cohorts from disk ===", flush=True)
    cd8_raw = {}
    # 2a) CIMA CD8+
    df_cima = pd.read_parquet(V.C.AGE / "CD8_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol").set_index("gene_symbol")
    t_cima = df_cima["V2B_t"].reindex(sym2).fillna(0.0).to_numpy(float)
    cd8_raw["CIMA_CD8"] = t_cima
    out["cd8_cohorts_inventory"]["CIMA_CD8"] = {"n_donors": 421, "platform": "scRNA-seq", "ancestry": "Asian", "source": "CD8_AGE_EFFECTS_R2.parquet (V2B_t)"}

    # 2b) SoundLife Discovery CD8+
    df_sl = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    sl8 = df_sl[(df_sl.group == "CD8_T_all") & (df_sl.model == "age10+sex+cmv+batch")].drop_duplicates("gene").set_index("gene")
    t_sl = sl8["t"].reindex(sym2).fillna(0.0).to_numpy(float)
    cd8_raw["SoundLife_CD8"] = t_sl
    out["cd8_cohorts_inventory"]["SoundLife_CD8"] = {"n_donors": int(sl8["n_donors"].median()), "platform": "scRNA-seq", "ancestry": "Mixed", "source": "CD4_AGE_EFFECTS.parquet (CD8_T_all)"}

    # 2c) Kasela / GSE78840 CD8+
    t_kas, info_kas = extract_kasela_cd8(sym2)
    cd8_raw["Kasela_GSE78840_CD8"] = t_kas
    out["cd8_cohorts_inventory"]["Kasela_GSE78840_CD8"] = info_kas

    # 2d) ImmuNexUT CD8+
    t_imm, info_imm = extract_immunexut_cd8(ens2)
    cd8_raw["ImmuNexUT_CD8"] = t_imm
    out["cd8_cohorts_inventory"]["ImmuNexUT_CD8"] = info_imm

    # 2e) Wells / GSE214546 CD8+ (also caches Naive_CD4 and Memory_CD4 for V13-2!)
    t_wel, info_wel = extract_gse214546_cd8_and_cache_cd4_subsets(ens2)
    cd8_raw["Wells_GSE214546_CD8"] = t_wel
    out["cd8_cohorts_inventory"]["Wells_GSE214546_CD8"] = info_wel

    cd8_order = list(cd8_raw.keys())
    W0_cd8 = V.unit_rows(np.stack([cd8_raw[k] for k in cd8_order], axis=0))
    W1_cd8 = V.unit_rows(W0_cd8 - W0_cd8.mean(axis=1, keepdims=True))
    sw_cd8 = W0_cd8.sum(axis=1)
    g2i = {g: i for i, g in enumerate(sym2)}
    cd8_markers = {"CCR7": -1, "LEF1": -1, "TCF7": -1, "NELL2": -1, "ACTN1": -1, "CD27": -1, "CD28": -1,
                   "GZMA": 1, "GZMB": 1, "GZMH": 1, "NKG7": 1, "PRF1": 1, "CST7": 1, "CCL5": 1}
    for i, k in enumerate(cd8_order):
        out["cd8_cohorts_inventory"][k]["sum_w_C0"] = round(float(sw_cd8[i]), 3)
        out["cd8_cohorts_inventory"][k]["pos_share_C0"] = round(float((W0_cd8[i] > 0).mean()), 4)
        ok = sum(1 for g, sgn in cd8_markers.items() if g in g2i and W1_cd8[i, g2i[g]] * sgn > 0)
        tot = sum(1 for g in cd8_markers if g in g2i)
        out["cd8_cohorts_inventory"][k]["marker_concordance_14"] = round(ok / max(tot, 1), 4)
        out["cd8_cohorts_inventory"][k]["marker_concordance_n"] = f"{ok}/{tot}"
    print("CD8 sum_w_C0:", {k: round(float(sw_cd8[i]), 2) for i, k in enumerate(cd8_order)}, flush=True)

    # Save CD8 signatures for reproducibility
    np.savez_compressed(OUT_DIR / "v13_5_cd8_signatures.npz", order=np.array(cd8_order), W0=W0_cd8, W1=W1_cd8)

    # Evaluate 5 CD8+ cohorts AND 4 RNA-seq/scRNA-seq sensitivity (dropping noisy Kasela microarray)
    idx4 = [i for i, k in enumerate(cd8_order) if k != "Kasela_GSE78840_CD8"]
    ord4 = [cd8_order[i] for i in idx4]
    W0_cd8_4, W1_cd8_4 = W0_cd8[idx4], W1_cd8[idx4]

    A_mcc, tg_mcc = load_mccutcheon_cd8(sym2)
    print("Loaded McCutcheon 2023 CD8 CRISPRi:", A_mcc.shape, flush=True)
    out["cd8_generalization"]["McCutcheon2023_CD8_CRISPRi"] = eval_c0_c1_panel(A_mcc, W0_cd8, W1_cd8, cd8_order, rng)
    out["cd8_4rnaseq_sensitivity"]["McCutcheon2023_CD8_CRISPRi"] = eval_c0_c1_panel(A_mcc, W0_cd8_4, W1_cd8_4, ord4, rng)

    X, M = V.C.load_screen()
    for ci, cn in enumerate(V.C.CONDS):
        A_z, _ = V.C.cond_matrix(X, M, ci)
        out["cd8_generalization"][f"Zhu2026_{cn}"] = eval_c0_c1_panel(A_z, W0_cd8, W1_cd8, cd8_order, rng)
        out["cd8_4rnaseq_sensitivity"][f"Zhu2026_{cn}"] = eval_c0_c1_panel(A_z, W0_cd8_4, W1_cd8_4, ord4, rng)
    for cond_label, key in [("Untreated", "A_scm_untreated"), ("Activated", "A_scm_activated")]:
        A_s = S6[key].astype(np.float64)
        out["cd8_generalization"][f"Song2025_{cond_label}"] = eval_c0_c1_panel(A_s, W0_cd8, W1_cd8, cd8_order, rng)
        out["cd8_4rnaseq_sensitivity"][f"Song2025_{cond_label}"] = eval_c0_c1_panel(A_s, W0_cd8_4, W1_cd8_4, ord4, rng)

    for k, v in out["cd8_generalization"].items():
        v4 = out["cd8_4rnaseq_sensitivity"][k]
        print(f"  CD8-5 {k:26s}: C0={v['C0_mean']:.4f}->C1={v['C1_mean']:.4f} ({v['C1_minus_C0']['mean']:+.4f}) | "
              f"CD8-4RNA {v4['C0_mean']:.4f}->C1={v4['C1_mean']:.4f} ({v4['C1_minus_C0']['mean']:+.4f}, CI={v4['C1_minus_C0']['ci95_boot']})", flush=True)

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("V13-5 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
