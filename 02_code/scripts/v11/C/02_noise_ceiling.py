"""C1 (T31-T34): perturbation-side noise ceiling, disattenuated consistency (H7), reliability dose-response,
cross-condition repeatability. All under C0 and C1.

Data: by_donors_cache.npz (6 donor-pair LFC modalities = all 2-donor subsets of the 4 Zhu donors, 3 conditions);
external panels via panel_loaders (Freimer, GSE271788, GSE218985, GSE278572 guide/donor halves, Jurkat guide splits).
Output: 04_results/tables/v11/C/screen_v11_C_ceiling.json
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import panel_loaders as PL

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)
EPS = 0.05
NBOOT = 300

sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
WS = {"C0": W0, "C1": W1}
ens = [str(x).split(".")[0] for x in z["ens2"]]
ens_ix = {e: i for i, e in enumerate(ens)}

# ---------------- 1. Zhu donor-pair split-half reliability
BYD = Path("/home/sine/oa35/02_data/cache/by_donors_cache.npz")
zb = np.load(BYD, allow_pickle=True)
PAIRS = ["CE0006864_CE0008162", "CE0006864_CE0008678", "CE0006864_CE0010866",
         "CE0008162_CE0008678", "CE0008162_CE0010866", "CE0008678_CE0010866"]
SPLITS = [("CE0006864_CE0008162", "CE0008678_CE0010866"),
          ("CE0006864_CE0008678", "CE0008162_CE0010866"),
          ("CE0006864_CE0010866", "CE0008162_CE0008678")]
D = {}
for p in PAIRS:
    lf = zb[p + "__log_fc"]
    tc = np.array([str(x) for x in zb[p + "__target_contrast"]])
    cc = np.array([str(x) for x in zb[p + "__culture_condition"]])
    gid = np.array([str(x) for x in zb[p + "__var_gene_ids"]])
    gmap = {g: i for i, g in enumerate(gid)}
    gcol = np.array([gmap.get(e, -1) for e in ens])
    okg = gcol >= 0
    print(p, "genes mapped", int(okg.sum()), flush=True)
    D[p] = {}
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        m = cc == cond
        tg = tc[m]
        E = np.zeros((len(tg), G), dtype=np.float32)
        E[:, okg] = lf[m][:, gcol[okg]].astype(np.float32)
        D[p][cond] = (tg, E)
    del lf


def sb(r):
    return 2.0 * r / (1.0 + r) if r > -1 else np.nan


def half_rel(EA, EB, tA, tB, W):
    common = np.intersect1d(tA, tB)
    ia = np.searchsorted(tA, common); ib = np.searchsorted(tB, common)
    # tA/tB may be unsorted: use index dicts
    da = {t: i for i, t in enumerate(tA)}; db = {t: i for i, t in enumerate(tB)}
    ia = np.array([da[t] for t in common]); ib = np.array([db[t] for t in common])
    SA = EA[ia].astype(np.float64) @ W.T
    SB = EB[ib].astype(np.float64) @ W.T
    out = []
    for i in range(6):
        out.append(float(spearmanr(SA[:, i], SB[:, i]).statistic))
    return np.array(out), int(len(common))


donor_rel = {"C0": {}, "C1": {}}
for cn in C.CONDS:
    for vn, W in WS.items():
        rhos = []
        for pa, pb in SPLITS:
            tA, EA = D[pa][cn]; tB, EB = D[pb][cn]
            r, n = half_rel(EA, EB, tA, tB, W)
            rhos.append(r)
        rhos = np.array(rhos)            # (3 splits, 6 sig)
        r_sb = np.array([[sb(x) for x in row] for row in rhos])
        r_mean = r_sb.mean(0)
        donor_rel[vn][cn] = dict(
            rho_half_per_split=[[C.rnd(x) for x in row] for row in rhos],
            r_sb_per_split=[[C.rnd(x) for x in row] for row in r_sb],
            r_mean_per_sig=[C.rnd(x) for x in r_mean],
            r_min_per_sig=[C.rnd(x) for x in r_sb.min(0)],
            r_max_per_sig=[C.rnd(x) for x in r_sb.max(0)],
            median_r=round(float(np.median(r_mean)), 4),
            n_targets_common=n)
        print("donor rel", vn, cn, np.round(r_mean, 3), flush=True)

# ---------------- 2. external panel reliability (one-vs-rest / guide halves)
def panel_rel_from_donors(donor_mats, W):
    """donor_mats: list of E arrays (same target order). one-vs-mean(others); returns SB mean over splits & sig."""
    nd = len(donor_mats)
    S = [E.astype(np.float64) @ W.T for E in donor_mats]
    vals = []
    for d in range(nd):
        others = np.mean([S[j] for j in range(nd) if j != d], axis=0)
        vals.append([float(spearmanr(S[d][:, i], others[:, i]).statistic) for i in range(6)])
    vals = np.array(vals)
    rsb = np.array([[sb(x) for x in row] for row in vals])
    return rsb.mean(0), rsb

ext_rel = {"C0": {}, "C1": {}}
pl = PL.load_all_small(sym, z)
# Freimer (3 donors)
for vn, W in WS.items():
    r, _ = panel_rel_from_donors([pl["Freimer 22-target"]["donors"][d] for d in range(3)], W)
    ext_rel[vn]["Freimer 22-target"] = dict(r_mean_per_sig=[C.rnd(x) for x in r], median_r=round(float(np.median(r)), 4), n_targets=22)
# GSE271788 (2 donors)
for vn, W in WS.items():
    per = pl["GSE271788 bulk KO"]["per_donor"]
    tg = pl["GSE271788 bulk KO"]["targets"]
    mats = []
    for dn in ["1", "3"]:
        t_, A_ = per[dn]
        idx = [list(t_).index(x) for x in tg]
        mats.append(A_[idx])
    r, _ = panel_rel_from_donors(mats, W)
    ext_rel[vn]["GSE271788 bulk KO"] = dict(r_mean_per_sig=[C.rnd(x) for x in r], median_r=round(float(np.median(r)), 4), n_targets=int(len(tg)))
# GSE218985 (3 donors)
for vn, W in WS.items():
    don = pl["GSE218985 CD8 CRISPRi"]["donors"]
    tg = list(pl["GSE218985 CD8 CRISPRi"]["targets"])
    mats = [don[dd].loc[tg].to_numpy() for dd in ["D1", "D2", "D3"]]
    r, _ = panel_rel_from_donors(mats, W)
    ext_rel[vn]["GSE218985 CD8 CRISPRi"] = dict(r_mean_per_sig=[C.rnd(x) for x in r], median_r=round(float(np.median(r)), 4), n_targets=int(len(tg)))
print("small panels rel done", round(time.time() - t0, 1), flush=True)

# GSE278572 guide halves and hto-channel halves (per state)
g278 = pl["GSE278572 Resting-Teff"]["cells"]
fc = g278["feature_call"]
gnum = np.array([x.split("_")[-2] if x.count("_") >= 2 else "" for x in fc])
state = g278["state"]; hto = g278["hto"]; harg = hto.argmax(1)
states = g278["states"]; targets278 = g278["targets"]
for vn, W in WS.items():
    for s_, st in enumerate(states):
        stm = state == s_
        # guide halves: guide "1" vs guide "2" cells
        cm1 = stm & (gnum == "1"); cm2 = stm & (gnum == "2")
        E1, nc1 = g278["effects"](cm1); E2, nc2 = g278["effects"](cm2)
        ok = (~np.isnan(E1).any(1)) & (~np.isnan(E2).any(1)) & (nc1 > 0) & (nc2 > 0)
        S1 = E1[ok].astype(np.float64) @ W.T; S2 = E2[ok].astype(np.float64) @ W.T
        rho_g = np.array([float(spearmanr(S1[:, i], S2[:, i]).statistic) for i in range(6)])
        r_g = np.array([sb(x) for x in rho_g])
        # hto halves: two splits {0,1}|{2,3}, {0,2}|{1,3}
        hvals = []
        for A_, B_ in [({0, 1}, {2, 3}), ({0, 2}, {1, 3})]:
            EA, nca = g278["effects"](stm & np.isin(harg, list(A_)))
            EB, ncb = g278["effects"](stm & np.isin(harg, list(B_)))
            okh = (~np.isnan(EA).any(1)) & (~np.isnan(EB).any(1)) & (nca > 0) & (ncb > 0)
            SA = EA[okh].astype(np.float64) @ W.T; SB = EB[okh].astype(np.float64) @ W.T
            hvals.append([sb(float(spearmanr(SA[:, i], SB[:, i]).statistic)) for i in range(6)])
        hvals = np.array(hvals).mean(0)
        ext_rel[vn][f"GSE278572 {st}"] = dict(r_guide_per_sig=[C.rnd(x) for x in r_g], median_r_guide=round(float(np.median(r_g)), 4),
                                               r_hto_per_sig=[C.rnd(x) for x in hvals], median_r_hto=round(float(np.median(hvals)), 4),
                                               n_targets_guide=int(ok.sum()))
print("GSE278572 rel done", round(time.time() - t0, 1), flush=True)

# Jurkat guide splits (scmageck capsule halves)
S6, J5 = PL.load_jurkat()
for vn, W in WS.items():
    for cond in ["untreated", "activated"]:
        E0 = S6[f"A_glsplit0_{cond}"].astype(np.float64); E1 = S6[f"A_glsplit1_{cond}"].astype(np.float64)
        n0 = S6[f"n_glsplit0_{cond}"]; n1 = S6[f"n_glsplit1_{cond}"]
        ok = (n0 > 0) & (n1 > 0)
        S0 = E0[ok] @ W.T; S1 = E1[ok] @ W.T
        rho = np.array([float(spearmanr(S0[:, i], S1[:, i]).statistic) for i in range(6)])
        r_sb = np.array([sb(x) for x in rho])
        ext_rel[vn][f"GSE249595 Jurkat {cond}"] = dict(r_mean_per_sig=[C.rnd(x) for x in r_sb], median_r=round(float(np.median(r_sb)), 4),
                                                     n_targets=int(ok.sum()))
print("jurkat rel done", round(time.time() - t0, 1), flush=True)

# ---------------- 3. disattenuated consistency on Zhu (H7)
X, M = C.load_screen()
dis = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    dis[cn] = {}
    for vn, W in WS.items():
        S = A @ W.T
        R = C.rho_mat(S)
        r_i = np.array(donor_rel[vn][cn]["r_mean_per_sig"])
        okp = (r_i > EPS)
        den = np.sqrt(np.maximum(r_i, EPS)[:, None] * np.maximum(r_i, EPS)[None, :])
        Rd = R / den
        bvals = [Rd[i, j] for i, j in C.BETWEEN_PAIRS if okp[i] and okp[j]]
        wvals = [Rd[i, j] for i, j in C.WITHIN_PAIRS if okp[i] and okp[j]]
        # target bootstrap CI for disattenuated between
        n = S.shape[0]
        bs = []
        for b in range(NBOOT):
            ix = rng.integers(0, n, n)
            Rb = C.rho_mat(S[ix])
            bd = [Rb[i, j] / den[i, j] for i, j in C.BETWEEN_PAIRS if okp[i] and okp[j]]
            bs.append(np.mean(bd))
        bs = np.array(bs)
        obs_b = float(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS]))
        dis[cn][vn] = dict(
            obs_mean15=C.rnd(R[C.IU].mean()), obs_within3=C.rnd(np.mean([R[i, j] for i, j in C.WITHIN_PAIRS])),
            obs_between12=C.rnd(obs_b),
            r_i=[C.rnd(x) for x in r_i], r_ok=[bool(x) for x in okp],
            disatt_within3=C.rnd(np.mean(wvals)) if wvals else None,
            disatt_between12=C.rnd(np.mean(bvals)) if bvals else None,
            disatt_between12_ci=[C.rnd(np.percentile(bs, 2.5)), C.rnd(np.percentile(bs, 97.5))],
            disatt_gain=C.rnd(float(np.mean(bvals)) - obs_b) if bvals else None,
            n_pairs_between=int(len(bvals)))
        print("disatt", cn, vn, dis[cn][vn]["obs_between12"], dis[cn][vn]["disatt_between12"], dis[cn][vn]["disatt_between12_ci"], flush=True)


def h7_verdict(rmed, gain):
    a = rmed < 0.5
    b = gain >= 0.10
    if a and b:
        return "SUPPORTED"
    if a or b:
        return "PARTIAL"
    return "NOT SUPPORTED"


h7 = {}
for vn in WS:
    rmed = float(np.median([donor_rel[vn][cn]["median_r"] for cn in C.CONDS]))
    gain = float(np.mean([dis[cn][vn]["disatt_gain"] for cn in C.CONDS]))
    h7[vn] = dict(r_median_across_cond_and_sig=round(rmed, 4), mean_disatt_gain=round(gain, 4),
                  verdict=h7_verdict(rmed, gain),
                  per_condition={cn: dict(r_median=donor_rel[vn][cn]["median_r"], disatt_gain=dis[cn][vn]["disatt_gain"]) for cn in C.CONDS})
h7["primary_C1"] = dict(h7["C1"], note="H7 prereg rule applied to C1 averaged over 3 conditions (r median over 3 cond x 6 sig; gain = mean disattenuated between - observed between)")
h7["verdict"] = h7["C1"]["verdict"]
print("H7", h7["C0"], h7["C1"], flush=True)

# ---------------- 4. reliability dose-response (Zhu target strata)
OA = Path("/home/sine/oa35/07_results/R8_01R/03_CD4_SCREEN")
pc = pd.read_parquet(OA / "CD4_DONOR_PAIR_CONSISTENCY.parquet")
gc = pd.read_parquet(OA / "CD4_GUIDE_CONCORDANCE.parquet")
dose = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    Sc = {"C0": A @ W0.T, "C1": A @ W1.T}
    entry = {}
    for axname, df_, col in [("donor_pair_consistency", pc, "pair_spearman_median"),
                             ("guide_concordance", gc, "guide_vs_full_spearman_all_median")]:
        sub = df_[df_.culture_condition == cn] if "culture_condition" in df_.columns else df_[df_.target_condition.str.endswith("_" + cn)]
        sub = sub.dropna(subset=[col]).drop_duplicates("target_gene_name")
        v = sub.set_index("target_gene_name")[col].reindex(tn)
        ok = v.notna().to_numpy()
        x = v.to_numpy()[ok]
        q = pd.qcut(pd.Series(x), 5, labels=False, duplicates="drop").to_numpy()
        rngs = []
        for qi in sorted(set(q.tolist())):
            idx = np.flatnonzero(ok)[q == qi]
            row = dict(q=int(qi), n=int(len(idx)), lo=round(float(x[q == qi].min()), 3), hi=round(float(x[q == qi].max()), 3))
            for vn in WS:
                R = C.rho_mat(Sc[vn][idx])
                row[vn] = dict(mean15=C.rnd(R[C.IU].mean()), within3=C.rnd(np.mean([R[i, j] for i, j in C.WITHIN_PAIRS])),
                               between12=C.rnd(np.mean([R[i, j] for i, j in C.BETWEEN_PAIRS])))
            rngs.append(row)
        # monotonic trend: Spearman of quantile index vs between12 / mean15
        qidx = np.array([r["q"] for r in rngs], dtype=float)
        trend = {vn: dict(spearman_mean15=round(float(spearmanr(qidx, [r[vn]["mean15"] for r in rngs]).statistic), 3),
                          spearman_between12=round(float(spearmanr(qidx, [r[vn]["between12"] for r in rngs]).statistic), 3))
                 for vn in WS}
        entry[axname] = dict(n_targets=int(ok.sum()), quantiles=rngs, trend=trend)
    dose[cn] = entry
    print("dose", cn, {ax: dose[cn][ax]["trend"] for ax in dose[cn]}, flush=True)

# ---------------- 5. cross-condition repeatability of the same signature
rep = {}
tn_all = {}
As = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    As[cn] = (A, tn)
for vn, W in WS.items():
    rep[vn] = {}
    for c1, c2 in [("Rest", "Stim8hr"), ("Rest", "Stim48hr"), ("Stim8hr", "Stim48hr")]:
        A1, t1 = As[c1]; A2, t2 = As[c2]
        d1 = {t: i for i, t in enumerate(t1)}; d2 = {t: i for i, t in enumerate(t2)}
        common = [t for t in t1 if t in d2]
        S1 = A1[[d1[t] for t in common]] @ W.T; S2 = A2[[d2[t] for t in common]] @ W.T
        rho = [float(spearmanr(S1[:, i], S2[:, i]).statistic) for i in range(6)]
        rep[vn][f"{c1}_vs_{c2}"] = dict(per_sig=[C.rnd(x) for x in rho], mean=C.rnd(np.mean(rho)), n_common=len(common))
    print("repeat", vn, {k: v["mean"] for k, v in rep[vn].items()}, flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/C/02_noise_ceiling.py",
                             [BYD, C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.D / "jurkat_scmageck_v6.npz", C.D / "gse278572_cells.npz", C.EXT / "gse278572" / "features.tsv.gz",
                              OA / "CD4_DONOR_PAIR_CONSISTENCY.parquet", OA / "CD4_GUIDE_CONCORDANCE.parquet",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="C1 noise ceiling; nboot=%d" % NBOOT, eps=EPS),
           zhu_donor_pair_reliability=donor_rel, external_panel_reliability=ext_rel,
           disattenuated=dis, H7=h7, dose_response=dose, cross_condition_repeatability=rep)
C.save_json(C.OUT11 / "C" / "screen_v11_C_ceiling.json", res)
print("H7 verdict", h7["verdict"], "done", time.time() - t0)
