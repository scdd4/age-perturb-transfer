"""D1 (T51): positive-control biological programs vs age program (H9), under C0 and C1.

Programs (definitions frozen to FROZEN_positive_control_programs.csv + md5 before any scoring):
  Th2/Th1   : Th2Th1_Ota, Th2Th1_Hollbacker (build_sig; two independent sources)
  Activation: Hallmark IL2 STAT5 Signaling, Hallmark TNFA Signaling Via NFKB (MSigDB)
  Naive/Mem : GSE179609 Naive-vs-NonNaive mean expression difference; canonical marker set (naive - memory)
  IFN       : Hallmark Interferon Alpha Response, Interferon Gamma Response
Reference   : six age signatures (AGE6).
Output: 04_results/tables/v11/D/screen_v11_D_posctrl.json
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import panel_loaders as PL

t0 = time.time()
SEED = 20261223
sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
GMT = C.ROOT / "02_code" / "src" / "pb_paths.py"
import pb_paths
GMTDIR = pb_paths.GMT_DIR


def read_gmt(fn):
    out = {}
    for line in open(GMTDIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = fs[2:]
    return out


def find_set(d, *subs):
    for k in d:
        ku = k.upper().replace("_", " ")
        if all(s.upper() in ku for s in subs):
            return k
    return None


hall = read_gmt("MSigDB_Hallmark_2020.gmt")
k_il2 = find_set(hall, "STAT5")
k_tnfa = find_set(hall, "NF-KB")
k_ifna = find_set(hall, "INTERFERON", "ALPHA")
k_ifng = find_set(hall, "INTERFERON", "GAMMA")
print("hallmark keys", k_il2, k_tnfa, k_ifna, k_ifng, flush=True)


def set_weight(genes):
    w = np.zeros(G)
    for g in genes:
        if g in sym2ix:
            w[sym2ix[g]] = 1.0
    return w


# --- build program weight vectors (freeze)
th = pd.read_csv(C.ZHU_SUPPL / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
th2th1 = {}
for con in th.contrast.unique():
    sub = th[th.contrast == con].drop_duplicates("variable")
    key = "Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")
    th2th1[key] = sub.set_index("variable")["zscore"].reindex(sym).fillna(0).to_numpy(float)
progs = {}
for pname, srcs in [("Th2_Th1", th2th1),
                    ("Activation", {"Hallmark_IL2_STAT5": set_weight(hall[k_il2]),
                                    "Hallmark_TNFA_NFKB": set_weight(hall[k_tnfa])}),
                    ("IFN", {"Hallmark_IFN_alpha": set_weight(hall[k_ifna]),
                             "Hallmark_IFN_gamma": set_weight(hall[k_ifng])})]:
    progs[pname] = srcs

# Naive/Memory: source 1 = GSE179609 Naive - NonNaive mean expression difference
d609 = pd.read_csv(C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz").dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
m609 = pd.read_csv(C.EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
na = m609[m609["cell subset"] == "CD4_BulkNaive"]["title"].tolist()
nn = m609[m609["cell subset"] == "CD4_BulkNonNaive"]["title"].tolist()
diff = d609[na].mean(1) - d609[nn].mean(1)
w_nm1 = diff.reindex(sym).fillna(0).to_numpy(float)
NAIVE_MARK = ["CCR7", "SELL", "LEF1", "TCF7", "IL7R", "CD27", "CD28", "MAL", "LTB"]
MEM_MARK = ["GZMK", "GZMA", "NKG7", "PRF1", "GZMB", "KLRG1", "ZEB2", "CX3CR1", "FGFBP2", "TBX21", "EOMES"]
w_nm2 = set_weight(NAIVE_MARK) - set_weight(MEM_MARK)
progs["Naive_Memory"] = {"GSE179609_NaiveMinusNonNaive": w_nm1, "Markers_NaiveMinusMemory": w_nm2}
print("NM markers in axis", int((set_weight(NAIVE_MARK) > 0).sum()), int((set_weight(MEM_MARK) > 0).sum()),
      "GSE179609 genes in axis", int((w_nm1 != 0).sum()), flush=True)

# --- freeze
rows = []
for pname, srcs in progs.items():
    for sname, w in srcs.items():
        for g in np.flatnonzero(w != 0):
            rows.append(dict(program=pname, source=sname, gene=sym[g], weight=round(float(w[g]), 6)))
fr = pd.DataFrame(rows)
frp = C.OUT11 / "D" / "FROZEN_positive_control_programs.csv"
frp.parent.mkdir(parents=True, exist_ok=True)
fr.to_csv(frp, index=False)
md5_fr = hashlib.md5(frp.read_bytes()).hexdigest()
print("frozen positive-control programs", frp, len(fr), md5_fr, flush=True)

# --- scoring
age_sig = C.load_signatures(sym)
ageW = {"C0": C.weights_c0(age_sig), "C1": C.weights_c1(age_sig)}
progW = {}
for pname, srcs in progs.items():
    for cen in ["C0", "C1"]:
        Wm = np.stack([srcs[k] for k in srcs], 0)
        Wm = C.unit_rows(Wm) if cen == "C0" else C.unit_rows(C.center_rows(Wm))
        progW[(pname, cen)] = (Wm, list(srcs.keys()))

X, M = C.load_screen()
As = {}
tns = {}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    As[cn] = A; tns[cn] = tn

# external anchors
pol = pd.read_csv(C.ZHU_SUPPL / "polarization_prediction_condition_comparison_regulator_coefficients.csv")
agecoef = pd.read_csv(C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv")
pol_keys = {"Rest": "ota_Rest", "Stim8hr": "ota_Stim8hr", "Stim48hr": "ota_Stim48hr"}
act_keys = {"Rest": "activation_Rest", "Stim8hr": "activation_Stim8hr", "Stim48hr": "activation_Stim48hr"}
b609 = C.load_gse179609(sym)


def anchor_vec(df, key):
    d = df[df.dataset_key == key].dropna(subset=["coef_mean"]).drop_duplicates("regulator").set_index("regulator")
    return d["coef_mean"]


def spearman_common(score, tnames, a):
    ti = {t: i for i, t in enumerate(tnames)}
    common = [g for g in a.index if g in ti]
    if len(common) < 5:
        return None
    ii = np.array([ti[g] for g in common])
    return float(spearmanr(score[ii], a.loc[common].to_numpy(float)).statistic)


def eval_scores(S, Wm, tnames, cn):
    R = C.rho_mat(S)
    k = R.shape[0]
    off = [R[i, j] for i in range(k) for j in range(i + 1, k)]
    # arcsin prediction from Pearson
    Rp = np.corrcoef(S.T)
    pred = C.ARCS * np.arcsin(np.clip(Rp, -1, 1) / 2.0)
    err = [abs(pred[i, j] - R[i, j]) for i in range(k) for j in range(i + 1, k)]
    Zs = C.zscore(S); cons = Zs.mean(1)
    out = dict(between_mean=C.rnd(np.mean(off)) if off else None, within_mean=None,
               mean15=C.rnd(np.mean(off)) if off else None,
               pair_spearman=[[C.rnd(x) for x in row] for row in R],
               arcsin_pred=[[C.rnd(x) for x in row] for row in pred],
               arcsin_mae=C.rnd(np.mean(err)) if err else None,
               cons_vs_regulator_anchor=C.rnd(spearman_common(cons, tnames, anchor_vec(agecoef, C.COEF_KEY[cn]))),
               cons_vs_ota_anchor=C.rnd(spearman_common(cons, tnames, anchor_vec(pol, pol_keys[cn]))),
               cons_vs_activation_anchor=C.rnd(spearman_common(cons, tnames, anchor_vec(pol, act_keys[cn]))))
    out["cons_vs_gse179609"], _, _ = C.gse179609_anchor(S, tnames, sym2ix, b609)
    out["cons_vs_gse179609"] = C.rnd(out["cons_vs_gse179609"])
    out["cons_vs_rowmean"] = C.rnd(float(spearmanr(cons, As[cn].mean(1)).statistic))
    return out, cons


res = {"age": {}, "programs": {}}
for cen in ["C0", "C1"]:
    res["age"][cen] = {}
    for cn in C.CONDS:
        S = As[cn] @ ageW[cen].T
        e, _ = eval_scores(S, ageW[cen], tns[cn], cn)
        res["age"][cen][cn] = e
for pname in progs:
    res["programs"][pname] = {"C0": {}, "C1": {}}
    for cen in ["C0", "C1"]:
        Wm, snames = progW[(pname, cen)]
        for cn in C.CONDS:
            S = As[cn] @ Wm.T
            e, _ = eval_scores(S, Wm, tns[cn], cn)
            res["programs"][pname][cen][cn] = e
            print(pname, cen, cn, e["between_mean"], e["arcsin_mae"], e["cons_vs_rowmean"], flush=True)

# cross-condition repeatability of each source (Rest vs Stim8hr, Rest vs Stim48hr, Stim8hr vs Stim48hr)
def cross_cond(Wm):
    out = []
    for c1, c2 in [("Rest", "Stim8hr"), ("Rest", "Stim48hr"), ("Stim8hr", "Stim48hr")]:
        d1 = {t: i for i, t in enumerate(tns[c1])}; d2 = {t: i for i, t in enumerate(tns[c2])}
        common = [t for t in tns[c1] if t in d2]
        S1 = As[c1][[d1[t] for t in common]] @ Wm.T; S2 = As[c2][[d2[t] for t in common]] @ Wm.T
        out.append(float(np.mean([spearmanr(S1[:, i], S2[:, i]).statistic for i in range(Wm.shape[0])])))
    return round(float(np.mean(out)), 4)


res["cross_condition"] = {"age": {cen: cross_cond(ageW[cen]) for cen in ["C0", "C1"]}}
for pname in progs:
    res["cross_condition"][pname] = {cen: cross_cond(progW[(pname, cen)][0]) for cen in ["C0", "C1"]}
print("cross-condition", res["cross_condition"], flush=True)

# cross-screen transfer: Jurkat scmageck (2 cond), GSE278572 (4 states), GSE218985 (pooled)
S6, J5 = PL.load_jurkat()
pl = PL.load_all_small(sym, z)
transfer_panels = {"Jurkat_untreated": S6["A_scm_untreated"].astype(np.float64),
                   "Jurkat_activated": S6["A_scm_activated"].astype(np.float64),
                   "GSE218985": pl["GSE218985 CD8 CRISPRi"]["E"],
                   "GSE278572_RestingTeff": pl["GSE278572 Resting-Teff"]["E"],
                   "GSE278572_StimulatedTeff": pl["GSE278572 Stimulated-Teff"]["E"]}


def between_on(E, Wm):
    S = E @ Wm.T
    R = C.rho_mat(S)
    k = R.shape[0]
    return round(float(np.mean([R[i, j] for i in range(k) for j in range(i + 1, k)])), 4)


res["transfer"] = {"age": {cen: {pn: between_on(E, ageW[cen]) for pn, E in transfer_panels.items()} for cen in ["C0", "C1"]}}
for pname in progs:
    res["transfer"][pname] = {cen: {pn: between_on(E, progW[(pname, cen)][0]) for pn, E in transfer_panels.items()} for cen in ["C0", "C1"]}
print("transfer", {k: v for k, v in res["transfer"].items()}, flush=True)

# --- H9: control C1 between mean - age C1 between mean
age_b = float(np.mean([res["age"]["C1"][cn]["between_mean"] for cn in C.CONDS]))
per_prog = {}
for pname in progs:
    pb = float(np.mean([res["programs"][pname]["C1"][cn]["between_mean"] for cn in C.CONDS]))
    per_prog[pname] = dict(control_between_C1_mean3=round(pb, 4), diff_vs_age=round(pb - age_b, 4))
primary = per_prog["Th2_Th1"]["diff_vs_age"]
mean_all = float(np.mean([v["diff_vs_age"] for v in per_prog.values()]))


def verdict(d):
    if d >= 0.20:
        return "SUPPORTED"
    if d >= 0.10:
        return "PARTIAL"
    return "NOT SUPPORTED"


res["H9"] = dict(age_between_C1_mean3=round(age_b, 4), per_program=per_prog,
                 primary_program="Th2_Th1", primary_diff=primary, mean_diff_all_programs=round(mean_all, 4),
                 verdict=verdict(primary), verdict_mean_all=verdict(mean_all),
                 note="H9 evaluated on C1 mean over 3 conditions; primary control = Th2/Th1 (2 independent sources)")
print("H9", res["H9"], flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/D/02_positive_controls.py",
                             [C.D / "arrays.npz", C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz",
                              C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_REPLICATION.parquet",
                              C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv",
                              C.ZHU_SUPPL / "polarization_prediction_condition_comparison_regulator_coefficients.csv",
                              C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz", C.EXT / "gse179609" / "cd4_meta_clean.tsv",
                              GMTDIR / "MSigDB_Hallmark_2020.gmt", C.D / "jurkat_scmageck_v6.npz", C.D / "gse278572_cells.npz"],
                             SEED, t0, note="D1 positive-control programs; frozen defs md5=%s" % md5_fr),
           frozen=dict(path=str(frp), md5=md5_fr, n_rows=int(len(fr)),
                       gene_sets=dict(Hallmark_IL2_STAT5=k_il2, Hallmark_TNFA_NFKB=k_tnfa,
                                      Hallmark_IFN_alpha=k_ifna, Hallmark_IFN_gamma=k_ifng),
                       naive_markers=NAIVE_MARK, memory_markers=MEM_MARK),
           results=res)
C.save_json(C.OUT11 / "D" / "screen_v11_D_posctrl.json", res)
print("done", time.time() - t0)
