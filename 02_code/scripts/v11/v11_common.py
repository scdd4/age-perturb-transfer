"""Shared definitions for ProB v11 scripts (definitions_version v11.0).

All v11 scripts import from here so that axis, signatures, centering variants,
module bases, projections, anchors and metrics are computed identically.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent          # .../02_code/scripts/v11
ROOT = HERE.parents[2]                          # /home/sine/ProB
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402

D = ROOT / "01_data" / "derived"
EXT = ROOT / "01_data" / "raw_ext"
OUT = ROOT / "04_results" / "tables"
OUT11 = OUT / "v11"
AGE = pb_paths.AGE
ZHU_SUPPL = pb_paths.ZHU_SUPPL
DEFS_VERSION = "v11.0"
PREREG_SHA = "71f54b9a354044192aedf7e56aa9e1e051347f6ed8fd23ebd27406d43f7caf32"
GIT_HASH = "019d798490f789f2eca6066e8fc2122659b11d02"

AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
COHORTS = ["OneK1K/Yazar2022", "GSE78840/Kasela2017", "SoundLife", "CIMA/Yin2026"]
COHORT_OF_SIG = ["OneK1K/Yazar2022", "GSE78840/Kasela2017", "SoundLife", "SoundLife", "CIMA/Yin2026", "SoundLife"]
COHORT_ID = np.array([0, 1, 2, 2, 3, 2])        # index into COHORTS for each signature
SIG_OF_COHORT = [[0], [1], [2, 3, 5], [4]]
NON_SOUNDLIFE = [0, 1, 4]
WITHIN_PAIRS = [(2, 3), (2, 5), (3, 5)]
IU = np.triu_indices(6, 1)
PAIRS = list(zip(IU[0].tolist(), IU[1].tolist()))
BETWEEN_PAIRS = [p for p in PAIRS if p not in WITHIN_PAIRS]
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
COEF_KEY = {"Rest": "CD4T_Rest", "Stim8hr": "CD4T_Stim8hr", "Stim48hr": "CD4T_Stim48hr"}
TOPN = 200
ARCS = 6.0 / np.pi


# ----------------------------------------------------------------- file / json helpers
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def file_meta(path, max_bytes=3_000_000_000):
    """md5/sha16 of the file; files larger than max_bytes (e.g. the 16.8 GB h5ad) are hashed on the head only."""
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    size = p.stat().st_size
    partial = size > max_bytes
    lim = max_bytes if partial else None
    hm, hs = hashlib.md5(), hashlib.sha256()
    with open(p, "rb") as f:
        left = lim
        while True:
            n = 1 << 20 if left is None else min(1 << 20, left)
            if n <= 0:
                break
            chunk = f.read(n)
            if not chunk:
                break
            hm.update(chunk); hs.update(chunk)
            if left is not None:
                left -= len(chunk)
    d = {"path": str(p), "size": size, "md5": hm.hexdigest(), "sha16": hs.hexdigest()[:16]}
    if partial:
        d["partial_head_bytes"] = max_bytes
    return d


def meta_block(script, inputs, seed, t0, **extra):
    m = dict(script=script, git_hash=GIT_HASH, prereg_sha256=PREREG_SHA, seed=int(seed),
             inputs=[file_meta(x) for x in inputs], runtime_s=round(time.time() - t0, 1),
             definitions_version=DEFS_VERSION)
    m.update(extra)
    return m


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    return path


def rnd(x, k=4):
    try:
        v = float(x)
    except Exception:
        return x
    if not np.isfinite(v):
        return None
    return round(v, k)


# ----------------------------------------------------------------- data loading
def load_axis():
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    return sym, z


def _load_74():
    spec = importlib.util.spec_from_file_location("v10_74", str(ROOT / "02_code" / "scripts" / "74_loco_modules.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_signatures(sym):
    """Canonical six signatures: delegates to 74_loco_modules.build_sig (v10 frozen definition)."""
    m74 = _load_74()
    sig = m74.build_sig(sym)
    return {k: np.asarray(sig[k], dtype=float) for k in AGE6}


def load_screen():
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    return X, M


def cond_matrix(X, M, ci):
    sel = np.flatnonzero(M["cond_codes"] == ci)
    A = np.asarray(X[sel], dtype=np.float64)
    tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
    return A, tnames


def load_gse179609(sym):
    d = pd.read_csv(EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz")
    d = d.dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
    m = pd.read_csv(EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
    m["age"] = m["age"].astype(float)
    Dm = d.reindex(sym)
    out = {}
    for sub in ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]:
        mm = m[m["cell subset"] == sub].set_index("title")
        Y = Dm[mm.index].fillna(0).to_numpy(float).T
        age = mm["age"].to_numpy() / 10.0
        sex = (mm["Sex"].to_numpy() == "Male").astype(float)
        batch = pd.get_dummies(mm["library preparation group"].astype(str), drop_first=True).to_numpy(float)
        loc = (mm["sample acquisition location"].to_numpy() == "NIA").astype(float)
        Xd = np.column_stack([np.ones(len(age)), age, sex, batch, loc])
        out[sub] = np.linalg.lstsq(Xd, Y, rcond=None)[0][1]
    return out


# ----------------------------------------------------------------- weights / projections
def unit_rows(W):
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)


def weights_c0(sig):
    return unit_rows(np.stack([sig[k] for k in AGE6]))


def center_rows(W):
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return W - W.mean(axis=1, keepdims=True)


def weights_c1(sig):
    return unit_rows(center_rows(np.stack([sig[k] for k in AGE6])))


def make_basis(sets, n):
    B = np.zeros((len(sets), n))
    for i, s in enumerate(sets):
        if len(s):
            B[i, sorted(s)] = 1.0 / np.sqrt(len(s))
    return B


def strict_proj_apply(B, W):
    """Strict orthogonal projection P = B^T (B B^T)^+ B applied to rows of W."""
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def perp_basis(B):
    """B_perp = B (I - u1 u1^T): rows of B with the all-ones direction removed."""
    B = np.asarray(B, dtype=np.float64)
    n = B.shape[1]
    u1 = np.ones(n) / np.sqrt(n)
    return B - np.outer(B @ u1, u1)


def strict_proj_apply_perp(B, W):
    """Orthogonal projection onto row(B_perp); satisfies P_perp^2 = P_perp and P_perp 1 = 0."""
    return strict_proj_apply(perp_basis(B), W)


def proj_matrix(B):
    B = np.asarray(B, dtype=np.float64)
    return B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B


def v2_basis(sym):
    n = len(sym)
    sym2ix = {s: i for i, s in enumerate(sym)}
    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())
    sets = []
    for mn in mods:
        ii = {sym2ix[x] for x in set(mod[mod.module == mn].gene) if x in sym2ix}
        sets.append(ii)
    return make_basis(sets, n), [m.replace("R8R_", "") for m in mods]


def top_dir_sets(vals, topn=TOPN, mask=None):
    v = np.nan_to_num(np.asarray(vals, dtype=float).copy())
    if mask is not None:
        v = np.where(mask, v, 0.0)
    up = np.flatnonzero(v > 0)
    up = up[np.argsort(-v[up], kind="stable")][:topn]
    dn = np.flatnonzero(v < 0)
    dn = dn[np.argsort(v[dn], kind="stable")][:topn]
    return {"UP": set(up.tolist()), "DOWN": set(dn.tolist())}


def loco_bases(sym):
    """Bases exactly as in 74_loco_modules.py: per-cohort top-200 UP/DOWN modules (SoundLife = frozen V2)."""
    from scipy.stats import t as tdist
    n = len(sym)
    B_v2, _ = v2_basis(sym)
    zt = pd.read_csv(ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv")
    zt = zt.drop_duplicates("gene_name").set_index("gene_name")
    zhu_z = np.nan_to_num(zt["zscore"].reindex(sym).to_numpy(float))
    s = top_dir_sets(zhu_z)
    B_one = make_basis([s["UP"], s["DOWN"]], n)
    z = np.load(D / "arrays.npz", allow_pickle=True)
    gse_t = z["Z2"].astype(float)
    s = top_dir_sets(gse_t)
    B_gse = make_basis([s["UP"], s["DOWN"]], n)
    cim = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol").set_index("gene_symbol")
    cima_b = np.nan_to_num(cim["V2B_beta_std"].reindex(sym).to_numpy(float))
    s = top_dir_sets(cima_b)
    B_cima = make_basis([s["UP"], s["DOWN"]], n)
    B = {"OneK1K/Yazar2022": B_one, "GSE78840/Kasela2017": B_gse, "SoundLife": B_v2, "CIMA/Yin2026": B_cima}
    B_loco = {c: np.vstack([B[k] for k in COHORTS if k != c]) for c in COHORTS}
    B_all = np.vstack([B[c] for c in COHORTS])
    B_indep3 = np.vstack([B["OneK1K/Yazar2022"], B["GSE78840/Kasela2017"], B["CIMA/Yin2026"]])
    return {"cohort": B, "loco": B_loco, "all": B_all, "indep3": B_indep3}


# ----------------------------------------------------------------- scoring variants
def rho_mat(S):
    R = np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)
    return np.corrcoef(R.T)


def zscore(S):
    return (S - S.mean(0)) / np.maximum(S.std(0), 1e-12)


def metrics(M):
    M = np.asarray(M, dtype=float)
    v = np.array([M[i, j] for i, j in PAIRS])
    w = np.array([M[i, j] for i, j in WITHIN_PAIRS])
    b = np.array([M[i, j] for i, j in BETWEEN_PAIRS])
    return dict(mean15=rnd(v.mean()), within3=rnd(w.mean()), between12=rnd(b.mean()),
                pair_min=rnd(v.min()), pair_max=rnd(v.max()),
                mean15_boot=None)


def metrics_from_scores(S):
    return metrics(rho_mat(S))


def cohort_centroids(S, rank_z=True):
    """4 cohort centroid score vectors (z-scored over targets, equal weight within cohort)."""
    Z = zscore(S)
    if rank_z:
        Z = np.stack([zscore(rankdata(S[:, i])[:, None])[:, 0] for i in range(S.shape[1])], 1)
    return {c: Z[:, SIG_OF_COHORT[k]].mean(1) for k, c in enumerate(COHORTS)}


def centroid_matrix(S, rank_z=True, spearman=True):
    cents = cohort_centroids(S, rank_z=rank_z)
    Xc = np.stack([cents[c] for c in COHORTS], 1)
    if spearman:
        return rho_mat(Xc)
    return np.corrcoef(Xc.T)


def score_variants(A, W0, W1, C=None):
    """C0, C1, C3, C4a, C4b, C5, C6 score matrices for one condition (A: n x G)."""
    out = {}
    out["C0"] = A @ W0.T
    out["C1"] = A @ W1.T
    Ac = A - A.mean(0)
    rn = np.linalg.norm(Ac, axis=1, keepdims=True)
    out["C3"] = (Ac / np.maximum(rn, 1e-12)) @ W1.T
    # C4a: regress each gene column on the target row mean
    g = A.mean(1)
    gc = g - g.mean()
    beta = (gc @ A) / max(float(gc @ gc), 1e-30)
    A_perp = Ac - np.outer(gc, beta)
    out["C4a"] = A_perp @ W1.T
    # C4b: remove PC1 of centred A
    if C is None:
        C = (Ac.T @ Ac) / (A.shape[0] - 1)
    ev, V = np.linalg.eigh(C)
    v1 = V[:, -1]
    p1 = Ac @ v1
    out["C4b"] = (Ac - np.outer(p1, v1)) @ W1.T
    # C5: gene-wise Spearman
    n, G = A.shape
    RA = rankdata(A, axis=1).astype(np.float32)
    RA -= RA.mean(1, keepdims=True)
    RA /= np.maximum(np.sqrt((RA ** 2).sum(1, keepdims=True)), 1e-12)
    RW = rankdata(W1, axis=1).astype(np.float64)
    RW -= RW.mean(1, keepdims=True)
    RW /= np.maximum(np.sqrt((RW ** 2).sum(1, keepdims=True)), 1e-12)
    out["C5"] = RA @ RW.T
    # C6: top-200 UP minus top-200 DOWN mean (per signature, on the raw weight vector)
    C6w = np.zeros_like(W1)
    for i in range(W1.shape[0]):
        w = W1[i]
        up = np.argsort(-w)[:TOPN]
        dn = np.argsort(w)[:TOPN]
        C6w[i, up] = 1.0 / TOPN
        C6w[i, dn] = -1.0 / TOPN
    out["C6"] = A @ C6w.T
    return out, C, (ev[::-1].copy(), V[:, ::-1].copy())


# ----------------------------------------------------------------- anchors
def anchor_regulator(cname):
    kcoef = pd.read_csv(ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    kk = kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
    kk = kk.set_index("regulator")
    return kk["coef_mean"], kk["coef_rank"]


def anchor_corr(S, tnames, a):
    Zs = zscore(S)
    cons = Zs.mean(1)
    ti = {t: i for i, t in enumerate(tnames)}
    common = [g for g in a.index if g in ti]
    ii = np.array([ti[g] for g in common])
    cv = a.loc[common].to_numpy(float)
    if len(ii) < 5:
        return None, len(ii)
    return float(spearmanr(cons[ii], cv).statistic), len(ii)


def gse179609_anchor(S, tnames, sym2ix, b609):
    ok = np.array([t in sym2ix for t in tnames])
    gi = np.array([sym2ix[t] for t in tnames[ok]])
    cons = zscore(S).mean(1)
    vals = {sub: float(spearmanr(cons[ok], bv[gi]).statistic) for sub, bv in b609.items()}
    return float(np.mean(list(vals.values()))), vals, int(ok.sum())


# ----------------------------------------------------------------- information geometry
def erank(sv):
    s2 = np.asarray(sv, dtype=float) ** 2
    if s2.sum() <= 0:
        return 0.0, 0.0
    p = s2 / s2.sum()
    pr = float(1.0 / np.sum(p ** 2))
    ent = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))
    return pr, ent


def neff_from_corr(R):
    ev = np.linalg.eigvalsh(R)[::-1]
    ev = np.maximum(ev, 0)
    p = ev / ev.sum()
    return float(1.0 / np.sum(p ** 2)), float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))


def weight_geom(W):
    Wu = unit_rows(W)
    sv = np.linalg.svd(Wu, compute_uv=False)
    pr, ent = erank(sv)
    Cw = Wu @ Wu.T
    cos = np.clip(Cw[IU], -1, 1)
    return dict(w_erank_pr=round(pr, 3), w_erank_ent=round(ent, 3),
                w_cos_mean=round(float(cos.mean()), 4),
                w_angle_deg=round(float(np.degrees(np.arccos(cos)).mean()), 2))


def score_geom(S):
    Rs = rho_mat(S)
    Rp = np.corrcoef(S.T)
    pr_s, ent_s = neff_from_corr(Rs)
    pr_p, ent_p = neff_from_corr(Rp)
    Z = zscore(S)
    sv = np.linalg.svd(Z, compute_uv=False)
    er, ee = erank(sv)
    return dict(mean_spearman=round(float(Rs[IU].mean()), 4),
                neff_spearman_pr=round(pr_s, 3), neff_spearman_ent=round(ent_s, 3),
                neff_pearson_pr=round(pr_p, 3), neff_pearson_ent=round(ent_p, 3),
                score_erank_pr=round(er, 3), score_erank_ent=round(ee, 3))


def rho_pairs(M):
    return {f"{AGE6[i]}|{AGE6[j]}": rnd(M[i, j]) for i, j in PAIRS}
