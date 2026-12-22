"""Step 30 — extended age-signature analysis on the Freimer 22-target panel.

Builds a 6-source age signature matrix on the shared 5,116-gene axis, then computes:
  * pairwise signature correlation + coverage + direction audit
  * within-source cross-donor, cross-source-same-donor and cross-source-cross-donor
    Spearman of perturbation rankings (3 Freimer donors, 22 targets)
  * weight-scheme sensitivity for the primary two sources
    (raw, clip2/3/5, quantile-rank, sign-only, top-10% active subset)
  * non-age reference programs: Th2/Th1 polarization contrasts (Zhu suppl)
  * stratified matched-gene negative control (expression mean x SD strata, 999 draws)
Writes 04_results/tables/extensions.json + signature_audit.csv + rho_matrices.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

OUT = ROOT / "04_results" / "tables"
RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")


def rank_rows(mat):
    return mat.argsort(axis=-1).argsort(axis=-1)


def spearman(a, b):
    """a: (D, T), b: (D, T) scores; return matrix of rank corr between rows."""
    x = unit(rank_rows(a))
    y = unit(rank_rows(b))
    return x @ y.T


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Y2 = z["Y2"].astype(np.float64)        # (3 donors, 22 targets, 5116 genes)
    Z1, Z2 = z["Z1"], z["Z2"]
    sym = [str(x) for x in z["sym2"]]
    ctrl = z["ctrl"]                        # (5116, 23)
    T = Y2.shape[1]
    D = Y2.shape[0]

    # ---------------- signature construction ----------------
    sig = {}
    sig["Zhu_OneK1K"] = pd.Series(Z1, index=sym)
    sig["GSE78840"] = pd.Series(Z2, index=sym)

    d = pq.read_table(AGE / "CD4_AGE_EFFECTS.parquet").to_pandas()
    t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE275067_disc"] = t.set_index("gene")["beta_per_decade"].reindex(sym)

    r = pq.read_table(AGE / "CD4_AGE_REPLICATION.parquet").to_pandas()
    t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE271896_rep"] = t2.set_index("gene")["beta_per_decade"].reindex(sym)

    c = pq.read_table(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").to_pandas().drop_duplicates("gene_symbol")
    sig["CIMA_CD4"] = c.set_index("gene_symbol")["V2B_beta"].reindex(sym)

    f = pd.read_csv(FROZEN, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym)

    # non-age reference programs (Zhu suppl Th2 vs Th1 contrasts)
    th = pd.read_csv(RAW / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
    for con in th.contrast.unique():
        sub = th[th.contrast == con].drop_duplicates("variable")
        v = sub.set_index("variable")["zscore"].reindex(sym).astype(float)
        sig["Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")] = v

    names = list(sig.keys())
    W = np.stack([sig[n].fillna(0.0).to_numpy(float) for n in names])          # (S, G)
    obs = np.stack([sig[n].notna().to_numpy() for n in names])                # (S, G)

    # direction / coverage audit
    audit = pd.DataFrame({"source": names,
                          "n_genes": obs.sum(1),
                          "n_pos": (W > 0).sum(1), "n_neg": (W < 0).sum(1),
                          "mean": W.mean(1), "sd": W.std(1),
                          "min": W.min(1), "max": W.max(1)})
    markers = ["CDKN1A", "CDKN2A", "B2M", "GZMB", "PRF1", "GZMH", "NKG7", "TCF7", "LEF1",
               "CCR7", "CD27", "IL7R", "SELL"]
    mk = []
    for n in names:
        s = sig[n]
        mk.append({g: (round(float(s[g]), 4) if g in s.index and pd.notna(s[g]) else None)
                   for g in markers})
    audit = pd.concat([audit, pd.DataFrame(mk)], axis=1)
    audit.to_csv(OUT / "signature_audit.csv", index=False)

    # cosine similarity between signatures (on observed genes; zeros for unobserved)
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    cos = Wn @ Wn.T
    # Pearson on common observed genes
    pear = np.zeros((len(names), len(names)))
    for i in range(len(names)):
        for j in range(len(names)):
            m = obs[i] & obs[j]
            pear[i, j] = np.corrcoef(W[i, m], W[j, m])[0, 1] if m.sum() > 10 else np.nan

    # ---------------- ranking metrics ----------------
    def scores(w):
        wn = w / np.linalg.norm(w)
        return Y2 @ wn                              # (D, T)

    S_all = np.stack([scores(W[i]) for i in range(len(names))])   # (S, D, T)
    R_all = np.stack([rank_rows(S_all[i]) for i in range(len(names))])  # (S, D, T)

    def rho_mat(i, j):
        return spearman(S_all[i], S_all[j])

    # source-level summary using the 8 signatures (6 age + 2 non-age) separately
    n_age = 6
    age_names = names[:n_age]
    out = {}

    # (a) same source, different donors (6 directed pairs each)
    same_src = {}
    for i, n in enumerate(names):
        M = rho_mat(i, i)
        off = M[~np.eye(D, dtype=bool)]
        same_src[n] = dict(mean=float(off.mean()), pairs=[round(float(x), 3) for x in off])
    out["same_source_cross_donor"] = same_src
    out["same_source_cross_donor_age_mean"] = float(np.mean([same_src[n]["mean"] for n in age_names]))

    # (b) different source, same donor (3 donors)
    same_donor = {}
    for k in range(D):
        vals = [rho_mat(i, j)[k, k] for i in range(n_age) for j in range(i + 1, n_age)]
        same_donor[f"donor{k+1}"] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)),
                                          max=float(np.max(vals)))
    # but same-donor cross-source is not the primary (shared measurement) -> report as contrast

    # (c) different source, different donor (primary)
    cross_pairs = []
    for i in range(n_age):
        for j in range(i + 1, n_age):
            M = rho_mat(i, j)
            off = M[~np.eye(D, dtype=bool)]
            cross_pairs.append(dict(src1=names[i], src2=names[j], mean=float(off.mean()),
                                    per_donor_pair=[round(float(x), 3) for x in off],
                                    same_donor=[round(float(np.diag(M)[k]), 3) for k in range(D)]))
    out["cross_source_cross_donor"] = cross_pairs
    all_off = [x for p in cross_pairs for x in p["per_donor_pair"]]
    out["primary_age_mean"] = float(np.mean(all_off))
    out["primary_age_median"] = float(np.median(all_off))
    out["primary_age_range"] = [float(np.min(all_off)), float(np.max(all_off))]

    # per source average cross-source rho (with other age sources, cross donor)
    per_src = {}
    for i in range(n_age):
        vals = []
        for j in range(n_age):
            if i == j:
                continue
            M = rho_mat(i, j)[~np.eye(D, dtype=bool)]
            vals.extend(M.tolist())
        per_src[names[i]] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)))
    out["per_source_cross_source"] = per_src

    # non-age reference: Th2/Th1 vs age signatures
    nonage = {}
    for i in range(n_age, len(names)):
        rows = []
        for j in range(n_age):
            M = rho_mat(i, j)
            rows.append(float(M[~np.eye(D, dtype=bool)].mean()))
        Mself = rho_mat(i, i)[~np.eye(D, dtype=bool)].mean()
        Mn = rho_mat(n_age, n_age + 1)[~np.eye(D, dtype=bool)].mean() if n_age + 1 < len(names) else None
        nonage[names[i]] = dict(mean_vs_age=float(np.mean(rows)), vs_each=rows,
                                self_cross_donor=float(Mself), Ota_vs_Hollbacker=float(Mn) if Mn is not None else None)
    out["non_age_reference"] = nonage

    # ---------------- weight schemes (primary two sources) ----------------
    def schemes(w):
        x = w.copy()
        s = np.sign(x)
        out_ = {}
        out_["raw"] = x
        for c_ in (1, 2, 3, 5):
            out_[f"clip{c_}"] = np.clip(x, -c_, c_)
        r = pd.Series(np.abs(x)).rank(method="average").to_numpy()
        out_["quantile_rank"] = s * (r / len(r))
        out_["sign_only"] = s * (np.abs(x) > 0)
        # top 10% active genes (by |w|), signed
        k = int(np.floor((np.abs(x) > 0).sum() * 0.10))
        thr = np.sort(np.abs(x))[::-1][k - 1]
        out_["top10pct"] = np.where(np.abs(x) >= thr, x, 0.0)
        return out_

    sch_res = {}
    for idx_, nm in [(0, "Zhu_OneK1K"), (1, "GSE78840")]:
        for sn, wv in schemes(W[idx_]).items():
            v = Y2 @ (wv / np.linalg.norm(wv))
            sch_res.setdefault(sn, {})[nm] = rank_rows(v)
    scheme_summary = {}
    for sn, dd in sch_res.items():
        M = unit(sch_res[sn]["Zhu_OneK1K"]) @ unit(sch_res[sn]["GSE78840"]).T
        off = M[~np.eye(D, dtype=bool)]
        scheme_summary[sn] = dict(mean=float(off.mean()),
                                   pairs=[round(float(x), 3) for x in off])
    out["weight_schemes"] = scheme_summary

    # response-strength adjustment (remove linear relation between score and ||response||)
    strength = np.linalg.norm(Y2, axis=2)               # (D, T)
    adj = {}
    for i, n in enumerate(age_names[:2]):
        sc = S_all[i]                                   # (D, T)
        res = np.stack([s - np.c_[np.ones(T), strg] @ np.linalg.lstsq(
            np.c_[np.ones(T), strg], s, rcond=None)[0] for s, strg in zip(sc, strength)])
        adj[n] = res
    M = spearman(adj[age_names[0]], adj[age_names[1]])
    off = M[~np.eye(D, dtype=bool)]
    out["strength_adjusted"] = dict(mean=float(off.mean()), pairs=[round(float(x), 3) for x in off])

    # leave-one-target-out / leave-one-donor-out for primary metric
    def primary_on(mask_t=None, drop_donor=None):
        Wl = W[:n_age]
        vals = []
        for i in range(n_age):
            for j in range(i + 1, n_age):
                wi = Wl[i] / np.linalg.norm(Wl[i])
                wj = Wl[j] / np.linalg.norm(Wl[j])
                Y = Y2[:, mask_t, :] if mask_t is not None else Y2
                Si = Y @ wi
                Sj = Y @ wj
                Mi = unit(rank_rows(Si))
                Mj = unit(rank_rows(Sj))
                Mx = Mi @ Mj.T
                keep = np.ones(D, bool)
                if drop_donor is not None:
                    keep[drop_donor] = False
                # cross-donor only among kept donors
                mask = ~np.eye(D, dtype=bool)
                if drop_donor is not None:
                    mask = mask & keep[:, None] & keep[None, :]
                vals.extend(Mx[mask].tolist())
        return float(np.mean(vals))

    lodo = [primary_on(drop_donor=k) for k in range(D)]
    lto = [primary_on(mask_t=np.delete(np.arange(T), k)) for k in range(T)]
    out["leave_one_donor_out"] = [min(lodo), max(lodo)]
    out["leave_one_target_out"] = [min(lto), float(np.median(lto)), max(lto)]
    out["leave_one_donor_out_all"] = lodo

    # ---------------- stratified matched-gene negative control ----------------
    A = ctrl.mean(axis=1)
    B = ctrl.std(axis=1)

    def dec(x):
        return np.argsort(np.argsort(x)) * 6 // len(x)

    ids = dec(A) * 6 + dec(B)
    groups = [np.flatnonzero(ids == b) for b in np.unique(ids)]

    def perm_index(rng):
        t_ = np.arange(len(A))
        for g in groups:
            t_[g] = rng.permutation(g)
        return t_

    def primary_with_w1w2(v1, v2):
        s1 = Y2 @ (v1 / np.linalg.norm(v1))
        s2 = Y2 @ (v2 / np.linalg.norm(v2))
        Mx = unit(rank_rows(s1)) @ unit(rank_rows(s2)).T
        return float(Mx[~np.eye(D, dtype=bool)].mean())

    obs_rho = primary_with_w1w2(Z1, Z2)
    rng = np.random.default_rng(7301)
    null = []
    for _ in range(999):
        p_ = perm_index(rng)
        null.append(primary_with_w1w2(Z1[p_], Z2[p_]))
    null = np.asarray(null)
    out["matched_strata_null"] = dict(obs=obs_rho, p=float((1 + (null >= obs_rho).sum()) / 1000),
                                      q=[float(x) for x in np.quantile(null, [.025, .5, .975])])

    # target-label permutation null (same as trial, shared across donors)
    rng = np.random.default_rng(7301)
    a_obs = Y2 @ (Z1 / np.linalg.norm(Z1))
    b_obs = Y2 @ (Z2 / np.linalg.norm(Z2))
    vals = []
    for _ in range(1999):
        p_ = rng.permutation(T)
        Mx = unit(rank_rows(a_obs)) @ unit(rank_rows(b_obs[:, p_])).T
        vals.append(Mx[~np.eye(D, dtype=bool)].mean())
    vals = np.asarray(vals)
    out["target_label_perm"] = dict(p=float((1 + (vals >= obs_rho).sum()) / 2000),
                                    q=[float(x) for x in np.quantile(vals, [.025, .5, .975])])

    # ---------------- save ----------------
    out["signature_cosine"] = dict(names=names, matrix=np.round(cos, 3).tolist())
    out["signature_pearson_common"] = dict(names=names, matrix=np.round(pear, 3).tolist())
    out["primary_obs"] = obs_rho
    (OUT / "extensions.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    np.savez_compressed(OUT / "rho_matrices.npz", names=np.array(names), S=S_all, R=R_all,
                        cross=np.stack([[rho_mat(i, j) for j in range(len(names))] for i in range(len(names))]))
    print(json.dumps({k: out[k] for k in ["same_source_cross_donor_age_mean", "primary_age_mean",
                                           "primary_age_median", "primary_age_range",
                                           "weight_schemes", "strength_adjusted",
                                           "leave_one_donor_out", "leave_one_target_out",
                                           "matched_strata_null", "target_label_perm"]}, indent=2)[:3000])
    print(pd.DataFrame(pear, index=names, columns=names).round(2).to_string())


if __name__ == "__main__":
    main()
