"""A5 (T26): all 13 validation panels under C0 / C1 / C3 / C6 / L4 (P_perp W^c).

Effect matrices (targets x 5116 axis genes) are reconstructed from the frozen raw inputs with the
same loaders as v10 (54_v3_upgrades.py, 55_v4_panels.py, 61_gse278572_panel.py); the 6x6 matrices
are verified against the stored v10 matrices (screen_method.json / screen_v3.json / screen_v4.json / screen_v6.json).
Output: 04_results/tables/v11/A/screen_v11_A_panels13.json
"""
import glob
import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import pb_paths

t0 = time.time()
SEED = 20261223
EXT = C.EXT
OUT = C.OUT11 / "A"
OUT.mkdir(parents=True, exist_ok=True)

STUDY_OF_PANEL = {
    "Zhu 2026 Rest": "Zhu 2026 (GSE314342)", "Zhu 2026 Stim8hr": "Zhu 2026 (GSE314342)",
    "Zhu 2026 Stim48hr": "Zhu 2026 (GSE314342)", "GSE314342 bulk arrayed": "Zhu 2026 (GSE314342)",
    "Freimer 22-target": "Freimer 2022 (GSE171677/GSE171736)",
    "GSE271788 bulk KO": "Weinstock 2024 (GSE271788)",
    "GSE218985 CD8 CRISPRi": "McCutcheon 2023 (GSE218985)",
    "GSE249595 Jurkat untreated": "Song 2025 (GSE249595)", "GSE249595 Jurkat activated": "Song 2025 (GSE249595)",
    "GSE278572 Resting-Teff": "Arce 2025 (GSE278572)", "GSE278572 Resting-Treg": "Arce 2025 (GSE278572)",
    "GSE278572 Stimulated-Teff": "Arce 2025 (GSE278572)", "GSE278572 Stimulated-Treg": "Arce 2025 (GSE278572)",
}
HALF_A = [0, 2, 4]
HALF_B = [1, 3, 5]
PAIRS_A = [(i, j) for i in HALF_A for j in HALF_A if i < j]
PAIRS_B = [(i, j) for i in HALF_B for j in HALF_B if i < j]

sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig)
W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W4 = C.strict_proj_apply_perp(Bv2, W1)
C6w = np.zeros_like(W1)
for i in range(6):
    w = W1[i]
    C6w[i, np.argsort(-w)[:C.TOPN]] = 1.0 / C.TOPN
    C6w[i, np.argsort(w)[:C.TOPN]] = -1.0 / C.TOPN
WOPS = {"C0": W0, "C1": W1, "L4": W4, "C6": C6w}


def score_variant(E, v):
    """Scores for variant v; C3 row-normalised centred scores; others E @ W.T."""
    if v == "C3":
        Ac = E - E.mean(0)
        rn = np.maximum(np.linalg.norm(Ac, axis=1, keepdims=True), 1e-12)
        return (Ac / rn) @ W1.T
    return E @ WOPS[v].T


def panel_metrics(E, v):
    S = score_variant(E, v)
    R = C.rho_mat(S)
    m = C.metrics(R)
    m["mat"] = [[C.rnd(x) for x in row] for row in R]
    return m


panels = []   # list of dict(panel, study, E, donors(optional))

# ---- Zhu 3 conditions
X, M = C.load_screen()
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    panels.append(dict(panel=f"Zhu 2026 {cn}", study=STUDY_OF_PANEL[f"Zhu 2026 {cn}"], E=A, targets=tn))
    print("loaded", f"Zhu 2026 {cn}", A.shape, round(time.time() - t0, 1), flush=True)

# ---- Freimer 22-target (arrays Y2: 3 donors x 22 targets x 5116)
Y2 = z["Y2"].astype(np.float64)
panels.append(dict(panel="Freimer 22-target", study=STUDY_OF_PANEL["Freimer 22-target"], E=Y2.mean(0), donors=Y2))
print("loaded Freimer", Y2.shape, round(time.time() - t0, 1), flush=True)

# ---- GSE271788 bulk KO (logic of 54_v3_upgrades.py)
G271788 = pb_paths.GSE271788_COUNTS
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
print("GSE271788 counts", Xg.shape, round(time.time() - t0, 1), flush=True)

def donor_logfc(donors):
    tg_all = None
    per = {}
    for dn in donors:
        m = (meta.donor == dn).to_numpy()
        ix_c = np.flatnonzero(m & (meta.target == "AAVS1").to_numpy())
        cm = Xg[:, ix_c].mean(1)
        tg = [t for t in sorted(set(meta.target[m])) if t != "AAVS1"]
        Am = np.zeros((len(tg), G))
        for i, t in enumerate(tg):
            ix_t = np.flatnonzero(m & (meta.target == t).to_numpy())
            Am[i] = Xg[:, ix_t].mean(1) - cm
        per[dn] = (np.array(tg), Am)
        tg_all = set(tg) if tg_all is None else (tg_all & set(tg))
    tg_all = sorted(tg_all)
    Amean = np.zeros((len(tg_all), G))
    for dn in donors:
        tg, Am = per[dn]
        idx = [list(tg).index(x) for x in tg_all]
        Amean += Am[idx]
    Amean /= len(donors)
    return per, tg_all, Amean

per13, tg13, A13 = donor_logfc(["1", "3"])
panels.append(dict(panel="GSE271788 bulk KO", study=STUDY_OF_PANEL["GSE271788 bulk KO"], E=A13, targets=np.array(tg13)))
del Mc, Xg
print("loaded GSE271788", A13.shape, round(time.time() - t0, 1), flush=True)

# ---- GSE218985 CD8 CRISPRi pooled (logic of 55_v4_panels.py, optimised gene row map)
BASE = EXT / "gse218985"

def donor_pseudobulk(dd):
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
        if s_ not in first:
            first[s_] = i_
    rows = np.array([first.get(s_, -1) for s_ in sym])
    lib = np.asarray(Gg.sum(0)).ravel()
    P = {}
    for g in sorted(set(lab)):
        cols = np.flatnonzero(lab == g)
        if len(cols) < 5:
            continue
        v = np.asarray(Gg[:, cols].sum(1)).ravel() / lib[cols].sum() * 1e4
        vv = np.log2(v[rows.clip(0)] + 1.0); vv[rows < 0] = 0.0
        P[g] = vv
    P = pd.DataFrame(P).T
    ntg = [g for g in P.index if g.startswith("NT_")]
    base = P.loc[ntg].mean(0)
    tgts = {}
    for g in P.index:
        if g.startswith("NT_"):
            continue
        tg = g.rsplit("_", 1)[0]
        tgts.setdefault(tg, []).append(P.loc[g] - base)
    T = pd.DataFrame({tg: pd.concat(v, axis=1).mean(1) for tg, v in tgts.items()}).T
    return T

don = {dd: donor_pseudobulk(dd) for dd in ["D1", "D2", "D3"]}
common = sorted(set.intersection(*[set(T.index) for T in don.values()]))
A218 = np.stack([don[dd].loc[common].to_numpy() for dd in ["D1", "D2", "D3"]]).mean(0)
panels.append(dict(panel="GSE218985 CD8 CRISPRi", study=STUDY_OF_PANEL["GSE218985 CD8 CRISPRi"], E=A218, targets=np.array(common)))
print("loaded GSE218985", A218.shape, round(time.time() - t0, 1), flush=True)

# ---- GSE314342 bulk arrayed (logic of 55_v4_panels.py)
BULK = EXT / "gse314342_geo"

def load_bulk(f):
    df = pd.read_csv(f, usecols=lambda c: c in ("gene_id", "gene_name") or c.endswith("_cpm"))
    cols = [c for c in df.columns if c.endswith("_cpm")]
    syms = df["gene_name"].astype(str).to_numpy()
    out = {}
    for j, c in enumerate(cols):
        s = pd.Series(df[c].to_numpy(float), index=syms); s = s[~s.index.duplicated()]
        out[c[:-4]] = s.reindex(sym).fillna(0.0).to_numpy(float)
    return out

allv = {}
for f in sorted(glob.glob(str(BULK / "*.csv.gz"))):
    if "Tact_cluster" in f:
        continue
    allv.update(load_bulk(f))
lab = pd.DataFrame({"lab": list(allv.keys())})
lab["donor"] = lab.lab.str.extract(r"(Donor[A-Za-z0-9]+)")
lab["target"] = lab.lab.str.extract(r"_(NTC\d*|[A-Z0-9]+(?:-\d+)?)$")[0].str.replace(r"-\d+$", "", regex=True)
lab["is_ntc"] = lab.target.str.startswith("NTC")
L = np.stack([np.log2(allv[l] + 1.0) for l in lab.lab])
recs = {}
for dn, g in lab.groupby("donor"):
    idx = g.index.to_numpy(); ntc = idx[g.is_ntc.to_numpy()]
    if len(ntc) == 0:
        continue
    base = L[ntc].mean(0)
    for tg, gg in g[~g.is_ntc].groupby("target"):
        recs.setdefault(tg, {})[dn] = L[gg.index.to_numpy()].mean(0) - base
bt = sorted(recs)
Ab = np.stack([np.stack(list(recs[tg].values())).mean(0) for tg in bt])
panels.append(dict(panel="GSE314342 bulk arrayed", study=STUDY_OF_PANEL["GSE314342 bulk arrayed"], E=Ab, targets=np.array(bt)))
print("loaded GSE314342 bulk", Ab.shape, round(time.time() - t0, 1), flush=True)

# ---- Jurkat (scmageck_capsule primary; v5 ridge secondary)
S6 = np.load(C.D / "jurkat_scmageck_v6.npz", allow_pickle=True)
J5 = np.load(C.D / "jurkat_logfc_5116.npz", allow_pickle=True)
jt = np.array([str(x) for x in S6["targets"]])
for cond, labp in [("untreated", "GSE249595 Jurkat untreated"), ("activated", "GSE249595 Jurkat activated")]:
    panels.append(dict(panel=labp, study=STUDY_OF_PANEL[labp], E=S6[f"A_scm_{cond}"].astype(np.float64), targets=jt))
sec_panels = [dict(panel="GSE249595 Jurkat untreated (v5 ridge)", E=J5["A_untreated"].astype(np.float64)),
              dict(panel="GSE249595 Jurkat activated (v5 ridge)", E=J5["A_activated"].astype(np.float64))]
print("loaded Jurkat", S6["A_scm_untreated"].shape, round(time.time() - t0, 1), flush=True)

# ---- GSE278572 primary CD4 Perturb-CITE-seq, 4 states (logic of 61_gse278572_panel.py)
cells = np.load(C.D / "gse278572_cells.npz", allow_pickle=True)
NFEAT = 36807
feat = pd.read_csv(EXT / "gse278572" / "features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"])
col2axis = np.full(NFEAT, -1, dtype=np.int32)
for f_, (nm, ty) in enumerate(zip(feat["name"].astype(str), feat["type"].astype(str))):
    if ty == "Gene Expression" and nm in sym2ix:
        col2axis[f_] = sym2ix[nm]
Mm = csr_matrix((cells["data"], cells["indices"], cells["indptr"]), shape=tuple(cells["shape"]))
cols = col2axis[np.asarray(Mm.indices)]
ok = cols >= 0
rows_ = np.repeat(np.arange(Mm.shape[0]), np.diff(Mm.indptr))[ok]
A_ax = csr_matrix((Mm.data[ok].astype(np.float32), (rows_, cols[ok])), shape=(Mm.shape[0], G))
state = cells["state"]; tgt_ix = cells["tgt_ix"]; is_nt = cells["is_nt"].astype(bool)
targets278 = [str(x) for x in cells["targets"]]
nT = len(targets278)

def effects278(cm):
    Xt = A_ax[cm]
    ti = tgt_ix[cm]; nt_m = is_nt[cm]
    nt_sum = np.asarray(Xt[nt_m].sum(0)).ravel().astype(np.float64)
    nt_lib = max(float(np.asarray(Xt[nt_m].sum(1)).sum()), 1.0)
    nt_l = np.log2(nt_sum / nt_lib * 1e4 + 1.0)
    E = np.zeros((nT, G)); ncell = np.zeros(nT, dtype=int)
    for t in range(nT):
        mt = ti == t
        ncell[t] = int(mt.sum())
        if ncell[t] == 0:
            E[t] = np.nan
            continue
        s_ = np.asarray(Xt[mt].sum(0)).ravel().astype(np.float64)
        l_ = max(float(np.asarray(Xt[mt].sum(1)).sum()), 1.0)
        E[t] = np.log2(s_ / l_ * 1e4 + 1.0) - nt_l
    return E, ncell

for s_, st in enumerate([str(x) for x in cells["states"]]):
    E, ncell = effects278(state == s_)
    okrow = ~np.isnan(E).any(1)
    labp = f"GSE278572 {st}"
    panels.append(dict(panel=labp, study=STUDY_OF_PANEL[labp], E=E[okrow], targets=np.array(targets278)[okrow]))
    print("loaded", labp, int(okrow.sum()), round(time.time() - t0, 1), flush=True)
del A_ax, Mm, cells

# ================= evaluate all variants
VARIANTS = ["C0", "C1", "C3", "C6", "L4"]


def cross_donor_mat(S3):
    nd = S3.shape[0]
    Rm = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            v = [spearmanr(S3[d1, :, i], S3[d2, :, j]).statistic for d1 in range(nd) for d2 in range(nd) if d1 != d2]
            Rm[i, j] = float(np.mean(v))
    return Rm


rows = []
for p in panels:
    E = p["E"]
    entry = dict(panel=p["panel"], study=p["study"], n_targets=int(E.shape[0]), variants={})
    for v in VARIANTS:
        m = panel_metrics(E, v)
        if "donors" in p:
            S3 = np.stack([score_variant(p["donors"][d], v) for d in range(p["donors"].shape[0])], 0)
            Mx = cross_donor_mat(S3)
            m["cross_donor_mean"] = round(float(np.mean([Mx[i, j] for i in range(6) for j in range(6) if i != j])), 4)
            m["cross_donor_mat"] = [[C.rnd(x) for x in row] for row in Mx]
        entry["variants"][v] = m
    rows.append(entry)
    print(p["panel"], {v: entry["variants"][v]["mean15"] for v in VARIANTS},
          ("xdonor " + str({v: entry["variants"][v]["cross_donor_mean"] for v in VARIANTS}) if "donors" in p else ""), flush=True)

sec = []
for p in sec_panels:
    entry = dict(panel=p["panel"], n_targets=int(p["E"].shape[0]), variants={})
    for v in VARIANTS:
        entry["variants"][v] = panel_metrics(p["E"], v)
    sec.append(entry)
    print(p["panel"], {v: entry["variants"][v]["mean15"] for v in VARIANTS}, flush=True)

# ================= study-level summary (6 studies) and split-half ranking consistency
studies = []
for st in dict.fromkeys([r["study"] for r in rows]):
    ps = [r for r in rows if r["study"] == st]
    studies.append(dict(study=st, n_panels=len(ps), panels=[r["panel"] for r in ps],
                        mean15={v: round(float(np.mean([r["variants"][v]["mean15"] for r in ps])), 4) for v in VARIANTS},
                        within3={v: round(float(np.mean([r["variants"][v]["within3"] for r in ps])), 4) for v in VARIANTS},
                        between12={v: round(float(np.mean([r["variants"][v]["between12"] for r in ps])), 4) for v in VARIANTS}))
study_equal = {v: round(float(np.mean([s["mean15"][v] for s in studies])), 4) for v in VARIANTS}
panel_mean = {v: round(float(np.mean([r["variants"][v]["mean15"] for r in rows])), 4) for v in VARIANTS}

splithalf = {}
for v in VARIANTS:
    hA, hB = [], []
    for r in rows:
        Mk = np.array(r["variants"][v]["mat"])
        if "cross_donor_mat" in r["variants"][v]:
            Mk = np.array(r["variants"][v]["cross_donor_mat"])
        hA.append(np.mean([Mk[i, j] for i, j in PAIRS_A]))
        hB.append(np.mean([Mk[i, j] for i, j in PAIRS_B]))
    hA = np.array(hA); hB = np.array(hB)
    splithalf[v] = dict(panel_level_spearman=round(float(spearmanr(hA, hB).statistic), 4),
                        panel_level_pearson=round(float(np.corrcoef(hA, hB)[0, 1]), 4),
                        halfA_mean=round(float(hA.mean()), 4), halfB_mean=round(float(hB.mean()), 4),
                        halfA=dict(zip([r["panel"] for r in rows], hA.round(4).tolist())),
                        halfB=dict(zip([r["panel"] for r in rows], hB.round(4).tolist())))

# ================= verification against v10 stored matrices (C0 raw and C0+L2 module)
m10 = json.load(open(C.OUT / "screen_method.json"))
v3 = json.load(open(C.OUT / "screen_v3.json"))
v4 = json.load(open(C.OUT / "screen_v4.json"))
v6 = json.load(open(C.OUT / "screen_v6.json"))
ver = {}
r0 = {r["panel"]: r for r in rows}
for cn in C.CONDS:
    ver[f"Zhu 2026 {cn}"] = round(float(np.abs(np.array(r0[f"Zhu 2026 {cn}"]["variants"]["C0"]["mat"]) - np.array(m10["conditions"][cn]["raw"]["mat"])).max()), 4)
ver["Freimer 22-target"] = round(float(np.abs(np.array(r0["Freimer 22-target"]["variants"]["C0"]["mat"]) - np.array(m10["panel22"]["raw_mat"])).max()), 4)
ver["GSE271788 bulk KO"] = round(float(np.abs(np.array(r0["GSE271788 bulk KO"]["variants"]["C0"]["mat"]) - np.array(v3["gse271788"]["pools"]["d1_d3"]["mat_raw"])).max()), 4)
ver["GSE218985 CD8 CRISPRi"] = round(float(np.abs(np.array(r0["GSE218985 CD8 CRISPRi"]["variants"]["C0"]["mat"]) - np.array(v4["panels"]["GSE218985_crispri_perturbseq"]["pooled"]["mat"])).max()), 4)
ver["GSE314342 bulk arrayed"] = round(float(np.abs(np.array(r0["GSE314342 bulk arrayed"]["variants"]["C0"]["mat"]) - np.array(v4["panels"]["bulk_arrayed_GSE314342"]["mat"])).max()), 4)
for cond, labp in [("untreated", "GSE249595 Jurkat untreated"), ("activated", "GSE249595 Jurkat activated")]:
    ver[labp] = round(float(np.abs(np.array(r0[labp]["variants"]["C0"]["mat"]) - np.array(v6["jurkat_v6"][cond]["models"]["scmageck_capsule"]["mat"])).max()), 4)
for st in ["Resting-Teff", "Resting-Treg", "Stimulated-Teff", "Stimulated-Treg"]:
    labp = f"GSE278572 {st}"
    ver[labp] = round(float(np.abs(np.array(r0[labp]["variants"]["C0"]["mat"]) - np.array(v6["primary_cd4_gse278572"][st]["mat"])).max()), 4)
print("verification vs v10 stored C0 mats:", ver, flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/A/06_panels13_c0c1.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.D / "jurkat_scmageck_v6.npz", C.D / "jurkat_logfc_5116.npz", C.D / "gse278572_cells.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              pb_paths.GSE271788_COUNTS, EXT / "gse278572" / "features.tsv.gz"],
                             SEED, t0, note="A5 13 panels x 5 variants"),
           variants=VARIANTS, panels=rows, secondary_ridge=sec, studies=studies,
           study_equal_mean15=study_equal, panel_mean15=panel_mean, split_half=splithalf,
           verification_maxabs_vs_v10_C0=ver)
C.save_json(OUT / "screen_v11_A_panels13.json", res)
print("study_equal", study_equal, "panel_mean", panel_mean)
print("split_half", {v: splithalf[v]["panel_level_spearman"] for v in VARIANTS})
print("done", time.time() - t0)
