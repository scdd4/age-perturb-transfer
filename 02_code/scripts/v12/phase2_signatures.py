#!/usr/bin/env python3
"""v12 phase 2: unified-pipeline and mixed/published signatures + donor split-half audit."""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v11"))
import v11_common as C

RAW = ROOT / "01_data/raw_ext/v12_cohorts"
OUT = ROOT / "04_results/tables/v12"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261223
NSH = 20

NEW_COHORTS = [
    ("AIDA", RAW / "census/AIDA", True, "scRNA-seq"),
    ("Lupus_HC", RAW / "census/Lupus_HC", True, "scRNA-seq"),
    ("GSE56033", RAW / "geo/GSE56033", False, "microarray"),
    ("GSE56580", RAW / "geo/GSE56580", False, "microarray"),
    ("GSE131407", RAW / "geo/GSE131407", False, "microarray"),
    ("ImmuNexUT", RAW / "immunexut", True, "bulk RNA-seq"),
    ("GSE214546", RAW / "gse214546", True, "scRNA-seq"),
]
UNIF_COHORTS = [("GSE78840_unif", RAW / "gse78840_unif", False, "microarray")] + NEW_COHORTS
EXISTING = ["Zhu_OneK1K", "GSE78840", "SoundLife", "CIMA_CD4"]
MARKERS12 = {
    "CCR7": -1, "CD27": -1, "CDKN1A": +1, "CDKN2A": +1, "GZMB": +1, "GZMH": +1,
    "IL7R": -1, "LEF1": -1, "NKG7": +1, "PRF1": +1, "SELL": -1, "TCF7": -1,
}


def load_cohort(path):
    d = np.load(path / "pseudobulk_counts.npz", allow_pickle=True)
    counts = d["counts"].astype(np.float64)
    donor = [str(x) for x in d["donor_id"]]
    meta = pd.read_csv(path / "donor_meta.csv")
    meta["donor_id"] = meta["donor_id"].astype(str)
    meta = meta.set_index("donor_id").loc[donor].reset_index()
    return counts, meta


def normalize(counts, is_counts):
    if is_counts:
        total = counts.sum(axis=1, keepdims=True)
        return np.log2(counts / np.maximum(total, 1.0) * 1e6 + 1.0)
    return counts.copy()


def build_design(meta, batch_max=20):
    n = len(meta)
    age = pd.to_numeric(meta["age"], errors="coerce").to_numpy(float) / 10.0
    cols = [np.ones(n), age]
    names = ["intercept", "age10"]
    sex_used = False
    if "sex" in meta:
        s = meta["sex"].astype(str).str.strip().str.lower()
        s = s.map({"female": "F", "f": "F", "male": "M", "m": "M", "nan": "", "none": "", "": ""})
        vals = s.unique()
        if (s != "").any() and s.nunique() >= 2:
            cols.append((s == "M").to_numpy(float))
            names.append("sex_M")
            sex_used = True
    batch_used = False
    batch_note = "absent"
    if "batch" in meta:
        b = meta["batch"].astype(str).fillna("")
        b = b.replace({"nan": "", "None": "", "": ""})
        nl = b.nunique()
        if 2 <= nl <= min(batch_max, max(2, n // 4)):
            dummies = pd.get_dummies(b, drop_first=True, dtype=float)
            cols.extend([dummies[c].to_numpy(float) for c in dummies.columns])
            names.extend([f"batch_{c}" for c in dummies.columns])
            batch_used = True
            batch_note = f"{nl} levels included"
        else:
            batch_note = f"{nl} levels dropped (rule: 2..{min(batch_max, max(2, n // 4))})"
    X = np.column_stack(cols)
    # drop zero-variance columns beyond intercept
    keep = [0] + [j for j in range(1, X.shape[1]) if np.std(X[:, j]) > 1e-10]
    X = X[:, keep]
    names = [names[j] for j in keep]
    # if rank deficient, drop batch columns first
    if np.linalg.matrix_rank(X) < X.shape[1] and batch_used:
        keep2 = [j for j, nm in enumerate(names) if not nm.startswith("batch_")]
        X = X[:, keep2]; names = [names[j] for j in keep2]
        batch_used = False
        batch_note = batch_note + "; dropped for collinearity"
    if np.linalg.matrix_rank(X) < X.shape[1]:
        keep2 = [j for j, nm in enumerate(names) if not nm.startswith("sex_")]
        X = X[:, keep2]; names = [names[j] for j in keep2]
        sex_used = False
    return X, names, age, sex_used, batch_used, batch_note


def fit_t(Y, X):
    n = Y.shape[0]
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    resid = Y - X @ B
    rank = np.linalg.matrix_rank(X)
    df = max(n - rank, 1)
    sigma2 = (resid ** 2).sum(0) / df
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(sigma2[None, :] * np.diag(XtX_inv)[:, None], 1e-30))
    t = B / se
    t[:, sigma2 <= 1e-30] = 0.0
    return t.T, B.T


def unit_rows(W):
    W = np.atleast_2d(np.asarray(W, dtype=float))
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def c0_c1(t):
    c0 = t / max(np.linalg.norm(t), 1e-12)
    tc = t - t.mean()
    c1 = tc / max(np.linalg.norm(tc), 1e-12)
    return c0, c1


def split_half(Y, meta, mask, rng):
    n = len(meta)
    idx = np.arange(n)
    rs, rp, sg = [], [], []
    for _ in range(NSH):
        perm = rng.permutation(idx)
        h = n // 2
        a, b = perm[:h], perm[h:2 * h]
        ts = []
        for half in (a, b):
            mh = meta.iloc[half].reset_index(drop=True)
            Xh, namesh, _, _, _, _ = build_design(mh)
            age_idx_h = namesh.index("age10")
            assert age_idx_h == 1, ("split_half age10 column mismatch", namesh)
            th, _ = fit_t(Y[half][:, mask], Xh)
            ts.append(th[:, age_idx_h])
        rs.append(float(spearmanr(ts[0], ts[1]).statistic))
        rp.append(float(np.corrcoef(ts[0], ts[1])[0, 1]))
        sg.append(float((np.sign(ts[0]) == np.sign(ts[1])).mean()))
    return dict(spearman_mean=float(np.mean(rs)), pearson_mean=float(np.mean(rp)),
                sign_agreement_mean=float(np.mean(sg)),
                spearman_q05_q50_q95=[float(x) for x in np.quantile(rs, [.05, .5, .95])])


def canonical(t, sym2):
    ix = {s: i for i, s in enumerate(sym2)}
    genes = [g for g in MARKERS12 if g in ix]
    tv = np.array([t[ix[g]] for g in genes], float)
    ev = np.array([MARKERS12[g] for g in genes], float)
    frac = float(np.mean(np.sign(tv) == ev))
    rho = float(spearmanr(tv, ev).statistic)
    return dict(fraction_match=frac, spearman_with_expected=rho,
                signs={g: int(np.sign(t[ix[g]])) for g in genes})


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sym2, z = C.load_axis()
    sym2 = [str(x) for x in sym2]
    G = len(sym2)
    sig = C.load_signatures(sym2)

    audit = {"cohorts": {}, "unif_order": [], "mix_order": [], "meta": {}}
    arrays = {}

    # ---- unified cohorts
    for key, path, is_counts, platform in UNIF_COHORTS:
        if not (path / "pseudobulk_counts.npz").exists():
            print("SKIP missing", key, path, flush=True)
            continue
        counts, meta = load_cohort(path)
        Y = normalize(counts, is_counts)
        if is_counts:
            mask = (Y > 0).mean(axis=0) >= 0.20
        else:
            mask = (np.isfinite(Y).mean(axis=0) >= 0.80) & (np.nanstd(Y, axis=0) > 1e-8)
        assert np.isfinite(Y[:, mask]).all(), ("non-finite values in fitted expression matrix", key)
        X, names, age, sex_used, batch_used, batch_note = build_design(meta)
        age_idx = names.index("age10")
        assert age_idx == 1, ("age10 must be column 1 of design", key, names)
        t = np.zeros(G); b = np.zeros(G)
        th, bh = fit_t(Y[:, mask], X)
        t[mask] = th[:, age_idx]; b[mask] = bh[:, age_idx]  # age10 t-stat / coefficient
        # beta is on age10 scale; t is age10 t-stat
        c0, c1 = c0_c1(t)
        b0, b1 = c0_c1(b)
        sh = split_half(Y, meta, mask, rng)
        can = canonical(t, sym2)
        info = json.loads((path / "cohort_info.json").read_text()) if (path / "cohort_info.json").exists() else {}
        # ---- mandatory anti-leakage / sanity assertions ----
        if key in [k[0] for k in NEW_COHORTS]:
            ps = float((c0 > 0).mean())
            assert 0.15 < ps < 0.85, ("pos_share_C0 outside (0.15,0.85) - intercept leak?", key, ps)
            assert sh["spearman_mean"] < 0.90, ("r_donor_half >= 0.90 - intercept leak?", key, sh["spearman_mean"])
            print(f"12-marker {key}: frac={can['fraction_match']:.3f} rho={can['spearman_with_expected']:.3f} signs={can['signs']}", flush=True)
        if key == "AIDA":
            assert can["fraction_match"] >= 0.65, ("AIDA 12-marker concordance too low", can)
        # adult-only (age >= 18) sensitivity, recorded only, does not alter frozen primary
        adult_sens = None
        age_num = pd.to_numeric(meta["age"], errors="coerce").to_numpy(float)
        if np.nanmin(age_num) < 18.0:
            am = age_num >= 18.0
            if int(am.sum()) >= 25:
                ma = meta.loc[am].reset_index(drop=True)
                Xa, namesa, _, _, _, _ = build_design(ma)
                age_ia = namesa.index("age10")
                assert age_ia == 1, ("adult age10 column mismatch", key, namesa)
                ta = np.zeros(G)
                tha, _ = fit_t(Y[am][:, mask], Xa)
                ta[mask] = tha[:, age_ia]
                c0a, _ = c0_c1(ta)
                cana = canonical(ta, sym2)
                adult_sens = dict(
                    n_donors_adult=int(am.sum()),
                    age_min=float(np.nanmin(age_num[am])), age_max=float(np.nanmax(age_num[am])),
                    spearman_t_full_vs_adult=float(spearmanr(t[mask], ta[mask]).statistic),
                    sign_agreement_t=float((np.sign(t[mask]) == np.sign(ta[mask])).mean()),
                    pos_share_C0_adult=float((c0a > 0).mean()),
                    sum_w_C0_adult=float(c0a.sum()),
                    canonical_12marker_concordance_adult=cana)
                print(f"adult-only {key}: n={int(am.sum())} rho={adult_sens['spearman_t_full_vs_adult']:.4f} sign_agree={adult_sens['sign_agreement_t']:.4f} pos_share={adult_sens['pos_share_C0_adult']:.3f}", flush=True)
        arrays[f"t_{key}"] = t.astype(np.float32)
        arrays[f"beta_{key}"] = b.astype(np.float32)
        arrays[f"c0_{key}"] = c0.astype(np.float32)
        arrays[f"c1_{key}"] = c1.astype(np.float32)
        arrays[f"mask_{key}"] = mask
        arrays[f"b0_{key}"] = b0.astype(np.float32)
        arrays[f"b1_{key}"] = b1.astype(np.float32)
        audit["cohorts"][key] = dict(
            cohort_key=key, source=info.get("source", ""), accession=info.get("accession", ""),
            doi=info.get("doi", ""), platform=info.get("platform", platform),
            platform_group=info.get("platform_group", platform), ancestry=info.get("ancestry", ""),
            n_donors=int(len(meta)), age_min=float(meta.age.min()), age_max=float(meta.age.max()),
            age_mean=float(meta.age.mean()), age_sd=float(meta.age.std(ddof=1)),
            age_range=[float(meta.age.min()), float(meta.age.max())],
            n_cells_total=int(info.get("n_cells_total", 0)) if info.get("n_cells_total", 0) else None,
            gene_coverage=int((np.nan_to_num(counts, nan=0).sum(axis=0) != 0).sum()),
            n_expressed=int(mask.sum()), sum_w_C0=float(c0.sum()), sum_w_C1=float(c1.sum()),
            pos_share_C0=float((c0 > 0).mean()), pos_share_C1=float((c1 > 0).mean()),
            r_donor_half=sh, canonical_12marker_concordance=can,
            adult_only_sensitivity=adult_sens,
            model=dict(design=names, sex_used=sex_used, batch_used=batch_used,
                       batch_note=batch_note, value_type="log2(CPM+1)" if is_counts else "log2 intensity"),
            sha256_npz=info.get("sha256_npz", ""))
        print("unif", key, "n", len(meta), "expr", int(mask.sum()), "sumC0", round(float(c0.sum()), 3),
              "pos_share_C0", round(float((c0 > 0).mean()), 3),
              "r_half", round(sh["spearman_mean"], 4), flush=True)
        audit["unif_order"].append(key)

    # ---- W_unif matrices
    W_unif_C0 = unit_rows(np.stack([arrays[f"c0_{k}"] for k in audit["unif_order"]]))
    W_unif_C1 = unit_rows(np.stack([arrays[f"c1_{k}"] for k in audit["unif_order"]]))
    W_unif_beta_C0 = unit_rows(np.stack([arrays[f"b0_{k}"] for k in audit["unif_order"]]))
    W_unif_beta_C1 = unit_rows(np.stack([arrays[f"b1_{k}"] for k in audit["unif_order"]]))
    arrays["W_unif_C0"] = W_unif_C0.astype(np.float32)
    arrays["W_unif_C1"] = W_unif_C1.astype(np.float32)
    arrays["W_unif_beta_C0"] = W_unif_beta_C0.astype(np.float32)
    arrays["W_unif_beta_C1"] = W_unif_beta_C1.astype(np.float32)

    # ---- W_mix: original 4 published + 7 new unified
    mix_rows_C0 = []; mix_rows_C1 = []; mix_rows_b0 = []; mix_rows_b1 = []
    mix_order = []
    # existing published
    for nm, sigkey in [("Zhu_OneK1K", "Zhu_OneK1K"), ("GSE78840", "GSE78840"),
                       ("SoundLife", "GSE275067_disc"), ("CIMA_CD4", "CIMA_CD4")]:
        v = np.asarray(sig[sigkey], float)
        c0, c1 = c0_c1(v)
        mix_rows_C0.append(c0); mix_rows_C1.append(c1)
        mix_rows_b0.append(c0); mix_rows_b1.append(c1)
        mix_order.append(nm)
        audit["cohorts"][nm] = dict(
            cohort_key=nm, source="published signature retained from v11", accession=sigkey,
            doi="", platform="published/mixed", platform_group="published/mixed", ancestry="",
            n_donors=None, age_min=None, age_max=None, age_sd=None, gene_coverage=G,
            n_expressed=G, sum_w_C0=float(c0.sum()), sum_w_C1=float(c1.sum()),
            pos_share_C0=float((c0 > 0).mean()), pos_share_C1=float((c1 > 0).mean()),
            r_donor_half=({"spearman_mean": 0.0095208966417446, "pearson_mean": 0.009771658466087369,
                           "sign_agreement_mean": 0.502071931196247,
                           "spearman_q05_q50_q95": [-0.08035100937602227, 0.0009331171720639989, 0.09184222849139156],
                           "source": "v11 gse78840_audit.json 30x100/100 splits"}
                          if nm == "GSE78840" else None),
            canonical_12marker_concordance=None,
            model=dict(design=["published"], sex_used=None, batch_used=None, value_type="published"))
    # new unified
    for k in NEW_COHORTS:
        key = k[0]
        if key not in audit["cohorts"]:
            continue
        c0 = arrays[f"c0_{key}"].astype(float); c1 = arrays[f"c1_{key}"].astype(float)
        b0 = arrays[f"b0_{key}"].astype(float); b1 = arrays[f"b1_{key}"].astype(float)
        mix_rows_C0.append(c0); mix_rows_C1.append(c1)
        mix_rows_b0.append(b0); mix_rows_b1.append(b1)
        mix_order.append(key)
    W_mix_C0 = unit_rows(np.stack(mix_rows_C0))
    W_mix_C1 = unit_rows(np.stack(mix_rows_C1))
    W_mix_beta_C0 = unit_rows(np.stack(mix_rows_b0))
    W_mix_beta_C1 = unit_rows(np.stack(mix_rows_b1))
    arrays["W_mix_C0"] = W_mix_C0.astype(np.float32)
    arrays["W_mix_C1"] = W_mix_C1.astype(np.float32)
    arrays["W_mix_beta_C0"] = W_mix_beta_C0.astype(np.float32)
    arrays["W_mix_beta_C1"] = W_mix_beta_C1.astype(np.float32)
    audit["mix_order"] = mix_order

    # mixed-metric sensitivity: for new cohorts randomly use t / beta / zscore(t)
    rng2 = np.random.default_rng(SEED + 1)
    rows0 = []; rows1 = []
    for nm in mix_order:
        if nm in EXISTING:
            v = np.asarray(sig[{"Zhu_OneK1K": "Zhu_OneK1K", "GSE78840": "GSE78840",
                                "SoundLife": "GSE275067_disc", "CIMA_CD4": "CIMA_CD4"}[nm]], float)
            c0, c1 = c0_c1(v)
        else:
            mode = rng2.choice(["t", "beta", "z"])
            if mode == "t":
                v = arrays[f"t_{nm}"].astype(float)
            elif mode == "beta":
                v = arrays[f"beta_{nm}"].astype(float)
            else:
                tt = arrays[f"t_{nm}"].astype(float)
                v = (tt - tt.mean()) / max(tt.std(), 1e-12)
            c0, c1 = c0_c1(v)
            audit["cohorts"][nm]["mixed_metric_draw"] = str(mode)
        rows0.append(c0); rows1.append(c1)
    arrays["W_mix_mixed_C0"] = unit_rows(np.stack(rows0)).astype(np.float32)
    arrays["W_mix_mixed_C1"] = unit_rows(np.stack(rows1)).astype(np.float32)

    # save
    np.savez_compressed(OUT / "v12_signatures.npz", sym2=np.array(sym2), **arrays)
    audit["meta"] = dict(seed=SEED, n_split_half=NSH,
                         unif_order=audit["unif_order"], mix_order=mix_order,
                         existing_published=EXISTING, new_cohorts=[k[0] for k in NEW_COHORTS],
                         definition_C0="unit(t); t=age10 OLS t-stat from unified pipeline",
                         definition_C1="unit(t - mean(t)) across 5,116 genes",
                         n_unif=len(audit["unif_order"]), n_mix=len(mix_order),
                         elapsed_sec=round(time.time() - t0, 1))
    (OUT / "v12_signatures_audit.json").write_text(json.dumps(audit, indent=2))
    print("DONE", audit["meta"], flush=True)


if __name__ == "__main__":
    main()
