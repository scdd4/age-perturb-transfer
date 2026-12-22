"""Step 54 — v3 upgrades: analytical metric prediction, module-basis variants,
within-screen replication strata (donor-pair & guide concordance), and an independent
second perturbation panel (GSE271788, Weinstock 2024 bulk CRISPR-KO RNA-seq, 84 TFs x 4 donors).

Reads  01_data/derived/screen_logfc_5116.npy, screen_logfc_5116_meta.npz, arrays.npz,
       oa35 CD4_AGE_MODULES_V2.parquet, AGE_MODULES_V2.parquet,
       oa35 CD4_DONOR_PAIR_CONSISTENCY.parquet, CD4_GUIDE_CONCORDANCE.parquet,
       GSE271788_dedup_counts.txt.gz, aging_prediction ... coefficients csv
Writes 04_results/tables/screen_v3.json
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))

OUT = ROOT / "04_results" / "tables"
D = ROOT / "01_data" / "derived"
AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
SCR = Path("/home/sine/oa35/07_results/R8_01R/03_CD4_SCREEN")
G271788 = Path("/home/sine/oa35/02_data/raw/GSE271788/GSE271788_dedup_counts.txt.gz")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
IU = np.triu_indices(6, 1)


def build_signatures(sym):
    z = np.load(D / "arrays.npz", allow_pickle=False)
    sig = {"Zhu_OneK1K": z["Z1"].astype(float), "GSE78840": z["Z2"].astype(float)}
    d = pd.read_parquet(AGE / "CD4_AGE_EFFECTS.parquet")
    t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE275067_disc"] = t.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    r = pd.read_parquet(AGE / "CD4_AGE_REPLICATION.parquet")
    t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE271896_rep"] = t2.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    c = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
    sig["CIMA_CD4"] = c.set_index("gene_symbol")["V2B_beta"].reindex(sym).fillna(0).to_numpy(float)
    f = pd.read_csv("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv", usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    return sig


def rank_rows(S):
    return np.stack([rankdata(S[:, i]) for i in range(S.shape[1])], 1)


def strict_proj(B):
    """Orthogonal projection onto the row space of B: P = B^T (B B^T)^+ B."""
    B = np.asarray(B, dtype=np.float64)
    return B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B


def strict_proj_apply(B, W):
    """Apply the orthogonal module projection to weight rows without forming P: returns W @ P."""
    B = np.asarray(B, dtype=np.float64)
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    return ((W @ B.T) @ np.linalg.pinv(B @ B.T, hermitian=True)) @ B


def rho_mat(S):
    R = rank_rows(S)
    return np.corrcoef(R.T)


def basis_from_sets(sets, n, min_size=5):
    rows = []
    for ii in sets:
        ii = sorted(set(int(x) for x in ii))
        if len(ii) >= min_size:
            v = np.zeros(n, dtype=np.float32)
            v[ii] = 1.0 / np.sqrt(len(ii))
            rows.append(v)
    return np.stack(rows)


def arcsin_pred(C, W):
    """Bivariate-normal closed form: Spearman rho = (6/pi) * arcsin(r/2), r = w_i' C w_j / sqrt(...)."""
    WCW = W @ C @ W.T
    d = np.sqrt(np.diag(WCW))
    P = np.clip(WCW / np.outer(d, d), -1.0, 1.0)
    return (6.0 / np.pi) * np.arcsin(P / 2.0)


def main():
    t0 = time.time()
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sym2ix = {s: i for i, s in enumerate(sym)}
    nG = len(sym)
    sig = build_signatures(sym)
    W = np.stack([sig[k] / max(np.linalg.norm(sig[k]), 1e-12) for k in AGE6])

    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mods = sorted(mod.module.unique())

    def mod_sets(df, name_col, gene_col, names=None, min_size=5):
        nm = sorted(df[name_col].unique()) if names is None else names
        sets = []
        for mn in nm:
            ii = [sym2ix[x] for x in set(df[df[name_col] == mn][gene_col]) if x in sym2ix]
            if len(ii) >= min_size:
                sets.append(ii)
        return sets

    sets_full = mod_sets(mod, "module", "gene")
    B_full = basis_from_sets(sets_full, nG)
    B_cd4 = basis_from_sets(mod_sets(mod, "module", "gene", [m for m in mods if "CD4_" in m]), nG)
    B_cd8 = basis_from_sets(mod_sets(mod, "module", "gene", [m for m in mods if "CD8_" in m]), nG)
    # continuous basis: signed discovery beta per module (zero outside module)
    Bw = np.zeros((len(mods), nG), dtype=np.float64)
    for i, mn in enumerate(mods):
        mm = mod[mod.module == mn]
        for g, b in zip(mm.gene, mm.discovery_beta_per_decade):
            if g in sym2ix:
                Bw[i, sym2ix[g]] = float(b)
    Bw = Bw / np.maximum(np.linalg.norm(Bw, axis=1, keepdims=True), 1e-12)
    # CD8/共享 panel from AGE_MODULES_V2 (8 modules: shared, CD8-specific, CIMA CD8)
    am = pd.read_parquet(AGE / "AGE_MODULES_V2.parquet")
    am8 = am[am.module_id.str.contains("CD8")]
    B_cd8panel = basis_from_sets(mod_sets(am8, "module_id", "gene_symbol"), nG)
    # sign-split top-k sets (per-source top-k positive / negative |w|)
    B_ss200 = basis_from_sets([np.argsort(-W[s])[:200] for s in range(6)] + [np.argsort(W[s])[:200] for s in range(6)], nG)
    B_ss500 = basis_from_sets([np.argsort(-W[s])[:500] for s in range(6)] + [np.argsort(W[s])[:500] for s in range(6)], nG)
    bases = {"mod_full": (B_full, None), "mod_cd4only": (B_cd4, None), "mod_cd8only": (B_cd8, None),
             "mod_cd8panel_8": (B_cd8panel, None), "mod_cont_beta": (Bw, None),
             "sign_split_top200": (B_ss200, None), "sign_split_top500": (B_ss500, None)}
    print("basis shapes", {k: v[0].shape for k, v in bases.items()}, flush=True)

    # ---- tables for replication strata ----
    dp = pd.read_parquet(SCR / "CD4_DONOR_PAIR_CONSISTENCY.parquet")
    gd = pd.read_parquet(SCR / "CD4_GUIDE_CONCORDANCE.parquet")

    res = {"conditions": {}, "module_module_tiers": {}}
    for ci, cname in enumerate(CONDS):
        tc = time.time()
        sel = np.flatnonzero(cc == ci)
        tn = [str(x) for x in M["target_cats"][M["target_codes"][sel]]]
        tset = set(tn)
        A = np.asarray(X[sel], dtype=np.float64)
        n = A.shape[0]
        r_ = {}

        # ---------- 1. analytical metric prediction ----------
        Ac = A - A.mean(0)
        C = (Ac.T @ Ac) / (n - 1)
        S = A @ W.T
        obs = rho_mat(S)
        pred = arcsin_pred(C, W)
        Wm = strict_proj_apply(B_full, W)                # strict orthogonal module projection
        Sm = A @ Wm.T
        obs_m = rho_mat(Sm)
        pred_m = arcsin_pred(C, Wm)
        Gm = W @ C @ W.T
        dg = np.sqrt(np.diag(Gm))
        P = Gm / np.outer(dg, dg)
        r_["arcsin"] = dict(
            raw_r=round(float(np.corrcoef(obs[IU], pred[IU])[0, 1]), 4),
            raw_rmse=round(float(np.sqrt(np.mean((obs[IU] - pred[IU]) ** 2))), 4),
            raw_mae=round(float(np.mean(np.abs(obs[IU] - pred[IU]))), 4),
            mod_r=round(float(np.corrcoef(obs_m[IU], pred_m[IU])[0, 1]), 4),
            mod_rmse=round(float(np.sqrt(np.mean((obs_m[IU] - pred_m[IU]) ** 2))), 4),
            obs_raw_mat=np.round(obs, 3).tolist(), pred_raw_mat=np.round(pred, 3).tolist(),
            obs_mod_mat=np.round(obs_m, 3).tolist(), pred_mod_mat=np.round(pred_m, 3).tolist(),
            mean_pred_raw=round(float(pred[IU].mean()), 4), mean_pred_mod=round(float(pred_m[IU].mean()), 4))

        # ---------- 2. module-basis variants ----------
        var = {"raw": round(float(obs[IU].mean()), 4)}
        for k, (B, _) in bases.items():
            Wv = strict_proj_apply(B, W)
            Sv = A @ Wv.T
            var[k] = round(float(rho_mat(Sv)[IU].mean()), 4)
        # 4-source held-out (exclude GSE275067_disc, GSE271896_rep = the two module-defining cohorts)
        i4 = [0, 1, 4, 5]
        iu4 = np.triu_indices(4, 1)
        var["heldout4_raw"] = round(float(obs[np.ix_(i4, i4)][iu4].mean()), 4)
        var["heldout4_mod"] = round(float(obs_m[np.ix_(i4, i4)][iu4].mean()), 4)
        r_["basis_variants"] = var
        print(cname, "variants", json.dumps(var), round(time.time() - tc, 1), flush=True)

        # ---------- 3. within-screen replication strata ----------
        d_ = dp[(dp.culture_condition == cname) & dp.target_gene_name.isin(tset)].drop_duplicates("target_gene_name").set_index("target_gene_name")
        g_ = gd[(gd.culture_condition == cname) & gd.target_gene_name.isin(tset)].drop_duplicates("target_gene_name").set_index("target_gene_name")
        dv = d_.reindex(tn)
        gv = g_.reindex(tn)
        strata = {}
        prm = dv["pair_spearman_median"].to_numpy(float)
        strata["pair_rho_hi"] = np.nan_to_num(prm, nan=-9) >= 0.47
        strata["pair_rho_lo"] = (np.nan_to_num(prm, nan=9) < 0.47) & ~np.isnan(prm)
        strata["pairs_6"] = np.nan_to_num(dv["n_pairs_estimable"].to_numpy(float), nan=0) >= 6
        strata["kd_sig"] = np.nan_to_num(dv["target_kd_n_pairs_sig_neg"].to_numpy(float), nan=0) >= 1
        strata["kd_allpairs"] = (np.nan_to_num(dv["target_kd_n_pairs_sig_neg"].to_numpy(float), nan=0) >= 1) & \
            (np.nan_to_num(dv["target_kd_n_pairs_sig_neg"].to_numpy(float), nan=0) == np.nan_to_num(dv["target_kd_n_pairs_present"].to_numpy(float), nan=-1))
        gvf = gv["guide_vs_full_spearman_all_median"].to_numpy(float)
        strata["guide_vs_full_hi"] = np.nan_to_num(gvf, nan=-9) >= 0.64
        strata["guide_vs_full_lo"] = (np.nan_to_num(gvf, nan=9) < 0.64) & ~np.isnan(gvf)
        ggl = gv["guide_gg_spearman_all_median"].to_numpy(float)
        strata["guide_gg_pos"] = np.nan_to_num(ggl, nan=-9) > 0.05
        gl = gv["guide_concordance_label"].astype(str).to_numpy()
        for lv in ["GUIDE_REPLICATED", "GUIDE_PARTIAL", "SINGLE_GUIDE"]:
            strata[lv] = gl == lv
        strata["strict"] = strata["GUIDE_REPLICATED"] & strata["pair_rho_hi"] & strata["kd_sig"]
        qc3 = {}
        for lab, mask in strata.items():
            if int(mask.sum()) < 20:
                continue
            qc3[lab] = dict(n=int(mask.sum()), raw=round(float(rho_mat(S[mask])[IU].mean()), 4),
                            mod=round(float(rho_mat(Sm[mask])[IU].mean()), 4))
        r_["replication_strata"] = qc3
        print(cname, "repl strata", json.dumps(qc3), round(time.time() - tc, 1), flush=True)
        res["conditions"][cname] = r_

    # ---------- 4. GSE271788 second panel ----------
    tp = time.time()
    with gzip.open(G271788, "rt") as f:
        f.readline()
        cols = f.readline().rstrip("\n").split("\t")
        samps = cols[6:]
        ids, rows = [], []
        for line in f:
            fs = line.rstrip("\n").split("\t")
            ids.append(fs[0].split(".")[0])
            rows.append(np.array(fs[6:], dtype=np.float64))
    Mc = np.stack(rows)
    id2ix = {g: i for i, g in enumerate(ids)}
    ens = [str(x).split(".")[0] for x in z["ens2"]]
    ax = np.array([id2ix[g] for g in ens])
    pat = re.compile(r"Donor_(\d+)_([A-Za-z0-9]+)_?(\d*)_?(\d*)\.dedup\.bam")
    meta = pd.DataFrame([(pat.search(s).group(1), pat.search(s).group(2)) for s in samps], columns=["donor", "target"])
    lib = Mc.sum(0)
    Xg = np.log2(Mc[ax] / lib[None, :] * np.median(lib) + 1.0)
    print("GSE271788", Xg.shape, meta.donor.value_counts().to_dict(), round(time.time() - tp, 1), flush=True)

    def donor_logfc(donors):
        tg_all = None
        per = {}
        for dn in donors:
            m = (meta.donor == dn).to_numpy()
            ix_c = np.flatnonzero(m & (meta.target == "AAVS1").to_numpy())
            cm = Xg[:, ix_c].mean(1)
            tg = [t for t in sorted(set(meta.target[m])) if t != "AAVS1"]
            Am = np.zeros((len(tg), nG))
            for i, t in enumerate(tg):
                ix_t = np.flatnonzero(m & (meta.target == t).to_numpy())
                Am[i] = Xg[:, ix_t].mean(1) - cm
            per[dn] = (np.array(tg), Am)
            tg_all = set(tg) if tg_all is None else (tg_all & set(tg))
        tg_all = sorted(tg_all)
        Amean = np.zeros((len(tg_all), nG))
        for dn in donors:
            tg, Am = per[dn]
            idx = [list(tg).index(x) for x in tg_all]
            Amean += Am[idx]
        Amean /= len(donors)
        return per, tg_all, Amean

    def stat_pair(Amat):
        S_ = Amat @ W.T
        Mx = rho_mat(S_)
        Sm_ = Amat @ Wm.T
        Mm = rho_mat(Sm_)
        return dict(raw_mean=round(float(Mx[IU].mean()), 4), raw_min=round(float(Mx[IU].min()), 4),
                    raw_max=round(float(Mx[IU].max()), 4), mod_mean=round(float(Mm[IU].mean()), 4),
                    mod_min=round(float(Mm[IU].min()), 4), mod_max=round(float(Mm[IU].max()), 4),
                    mat_raw=np.round(Mx, 3).tolist(), mat_mod=np.round(Mm, 3).tolist())

    g = {"per_donor": {}, "pools": {}}
    per13, tg13, A13 = donor_logfc(["1", "3"])
    for dn in ["1", "3"]:
        tg, Am = per13[dn]
        g["per_donor"][dn] = dict(n_targets=int(len(tg)), **stat_pair(Am))
        print("donor", dn, g["per_donor"][dn]["n_targets"], g["per_donor"][dn]["raw_mean"], g["per_donor"][dn]["mod_mean"], flush=True)
    g["pools"]["d1_d3"] = dict(n_targets=int(len(tg13)), **stat_pair(A13))
    per123, tg123, A123 = donor_logfc(["1", "2", "3"])
    g["pools"]["d1_d2_d3"] = dict(n_targets=int(len(tg123)), **stat_pair(A123))
    # cross-donor reliability (donor 1 vs donor 3): raw and module-projected per source
    tg1, A1 = per13["1"]; tg3, A3 = per13["3"]
    com = sorted(set(tg1) & set(tg3))
    i1 = [list(tg1).index(x) for x in com]; i3 = [list(tg3).index(x) for x in com]
    S1_ = A1[i1] @ W.T; S3_ = A3[i3] @ W.T
    S1m = A1[i1] @ Wm.T; S3m = A3[i3] @ Wm.T
    g["cross_donor_1v3"] = {"n": int(len(com)),
                            "raw": [round(float(spearmanr(S1_[:, j], S3_[:, j]).statistic), 3) for j in range(6)],
                            "mod": [round(float(spearmanr(S1m[:, j], S3m[:, j]).statistic), 3) for j in range(6)]}
    g["cross_donor_1v3"]["raw_mean"] = round(float(np.mean(g["cross_donor_1v3"]["raw"])), 3)
    g["cross_donor_1v3"]["mod_mean"] = round(float(np.mean(g["cross_donor_1v3"]["mod"])), 3)

    # cross-screen with the Zhu genome-scale screen (common target symbols)
    tix = {}
    xc = {}
    all_t = [str(x) for x in M["target_cats"]]
    for ci, cname in enumerate(CONDS):
        sel = np.flatnonzero(cc == ci)
        tn = [str(x) for x in M["target_cats"][M["target_codes"][sel]]]
        ib = {t: i for i, t in enumerate(tn)}
        common = [t for t in tg13 if t in ib]
        Ar = np.asarray(X[sel][[ib[t] for t in common]], dtype=np.float64)
        A2 = A13[[list(tg13).index(t) for t in common]]
        Sr = Ar @ W.T; S2 = A2 @ W.T
        Sr_m = Ar @ Wm.T; S2_m = A2 @ Wm.T
        Cm = np.corrcoef(np.vstack([rank_rows(Sr).T, rank_rows(S2).T]).T)
        Cmm = np.corrcoef(np.vstack([rank_rows(Sr_m).T, rank_rows(S2_m).T]).T)
        xc[cname] = dict(n_common=int(len(common)),
                         same_sig=[round(float(Cm[i, 6 + i]), 3) for i in range(6)],
                         mean_raw=round(float(Cm[:6, 6:].mean()), 3),
                         same_sig_mod=[round(float(Cmm[i, 6 + i]), 3) for i in range(6)],
                         mean_mod=round(float(Cmm[:6, 6:].mean()), 3),
                         mat_raw=np.round(Cm[:6, 6:], 3).tolist())
        print(cname, "cross-screen zhu-271788", xc[cname]["n_common"], xc[cname]["same_sig"], xc[cname]["mean_raw"],
              xc[cname]["same_sig_mod"], xc[cname]["mean_mod"], flush=True)
    g["cross_screen_zhu"] = xc
    res["gse271788"] = g

    # ---------- 5. known regulators ----------
    kcoef = pd.read_csv("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables/aging_prediction_condition_comparison_regulator_coefficients.csv")
    kr_ = {}
    for cname in CONDS:
        kk = kcoef[kcoef.dataset_key == "CD4T_" + cname].drop_duplicates("regulator")
        kr = kk[kk.known_regulators == True].regulator.tolist()
        kr_[cname] = kr
    res["known_regulators"] = kr_

    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "screen_v3.json").write_text(json.dumps(res, indent=2))
    print("saved", OUT / "screen_v3.json", res["runtime_s"])


if __name__ == "__main__":
    main()
