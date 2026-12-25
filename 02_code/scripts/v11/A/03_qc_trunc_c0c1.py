"""A2 (T22): QC-paradox and truncation-paradox tests under C0 vs C1 (H3, H4).

Replicates 50_screen_protocol.py strata and weight schemes; C1 = scheme weights centred then unit-normalised.
Output: 04_results/tables/v11/A/screen_v11_A_qctrunc.json
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import pb_paths

t0 = time.time()
SEED = 20261223
SCHEMES = ["raw", "clip5", "clip3", "clip2", "clip1", "quantile_rank", "sign_only", "top10pct", "top1", "top5", "top20"]
TOPS = ["top10pct", "top1", "top5", "top20"]
STRATA = ["all", "onsign", "de>=10", "de>=25", "de>=50", "de>=100", "dcorr>0.05", "dcorr>0.10", "~lowgex", "combo"]


def scheme(w, sn):
    if sn == "raw":
        return w
    if sn.startswith("clip"):
        k = float(sn[4:])
        return np.clip(w, -k, k)
    if sn == "quantile_rank":
        rk = np.argsort(np.argsort(np.abs(w), kind="stable"), kind="stable").astype(float) + 1.0  # average ranks tie-free approx
        # use scipy rankdata for exact average ties
        from scipy.stats import rankdata
        rk = rankdata(np.abs(w), method="average")
        return np.sign(w) * rk / len(w)
    if sn == "sign_only":
        return np.sign(w)
    if sn == "top10pct":
        kk = int(np.floor((np.abs(w) > 0).sum() * 0.10))
        thr = np.sort(np.abs(w))[::-1][kk - 1]
        return np.where(np.abs(w) >= thr, w, 0.0)
    if sn.startswith("top"):
        pct = float(sn[3:]) / 100.0
        kk = max(1, int(np.floor(len(w) * pct)))
        thr = np.sort(np.abs(w))[::-1][kk - 1]
        return np.where(np.abs(w) >= thr, w, 0.0)
    raise ValueError(sn)


sym, z = C.load_axis()
G = len(sym)
sig = C.load_signatures(sym)
X, M = C.load_screen()
H5 = pb_paths.H5AD
with h5py.File(H5, "r") as h:
    onsign = h["obs"]["ontarget_significant"][:]
    ndegen = h["obs"]["n_total_de_genes"][:]
    dcorr = h["obs"]["donor_correlation_all_mean"][:]
    lowgex = h["obs"]["low_target_gex"][:]

out = {"schemes": SCHEMES, "strata": STRATA, "conditions": {}}
for ci, cn in enumerate(C.CONDS):
    sel = np.flatnonzero(M["cond_codes"] == ci)
    A = np.asarray(X[sel], dtype=np.float64)
    n = A.shape[0]
    # ---- schemes C0 / C1
    sch = {}
    for sn in SCHEMES:
        Wraw = np.stack([scheme(sig[k], sn) for k in C.AGE6])
        sw_before = Wraw.sum(1)
        nnz = (Wraw != 0).sum(1)
        W0 = C.unit_rows(Wraw)
        W1 = C.unit_rows(C.center_rows(Wraw))
        R0 = C.rho_mat(A @ W0.T)
        R1 = C.rho_mat(A @ W1.T)
        sch[sn] = dict(C0=C.metrics(R0), C1=C.metrics(R1),
                       sum_w_abs_mean=round(float(np.abs(sw_before).mean()), 3),
                       sum_w_unit_abs_mean=round(float(np.abs(W0.sum(1)).mean()), 4),
                       sum_w_unit_C1_abs_max=round(float(np.abs(W1.sum(1)).max()), 8),
                       nonzero_mean=round(float(nnz.mean()), 1))
    # ---- QC strata under raw C0 / C1 weights
    W0r = C.weights_c0(sig)
    W1r = C.weights_c1(sig)
    S0 = A @ W0r.T
    S1 = A @ W1r.T
    on_s = onsign[sel].astype(bool)
    nde = ndegen[sel]
    dd = np.nan_to_num(dcorr[sel], nan=-9.0)
    lgx = lowgex[sel].astype(bool)
    masks = {"all": np.ones(n, bool), "onsign": on_s, "de>=10": nde >= 10, "de>=25": nde >= 25,
             "de>=50": nde >= 50, "de>=100": nde >= 100, "dcorr>0.05": dd > 0.05, "dcorr>0.10": dd > 0.10,
             "~lowgex": ~lgx, "combo": on_s & (nde >= 25) & (dd > 0.05)}
    qc = {}
    for lab in STRATA:
        mk = masks[lab]
        qc[lab] = dict(n=int(mk.sum()), C0=C.metrics(C.rho_mat(S0[mk])), C1=C.metrics(C.rho_mat(S1[mk])))
    # ---- H3 verdict
    base0 = qc["all"]["C0"]["mean15"]
    base1 = qc["all"]["C1"]["mean15"]
    nonbase = [s for s in STRATA if s != "all"]
    dropped = [s for s in nonbase if qc[s]["C0"]["mean15"] < base0]
    c1_changes = {s: round(qc[s]["C1"]["mean15"] - base1, 4) for s in dropped}
    c0_changes = {s: round(qc[s]["C0"]["mean15"] - base0, 4) for s in dropped}
    mean_c1_change = float(np.mean(list(c1_changes.values()))) if c1_changes else None
    n_drop = len(dropped)
    if n_drop >= 6 and mean_c1_change is not None and mean_c1_change >= -0.02:
        h3 = "SUPPORTED"
    elif n_drop >= 6 and mean_c1_change is not None and mean_c1_change >= -0.05:
        h3 = "PARTIAL"
    else:
        h3 = "NOT SUPPORTED"
    # ---- H4 verdict (per condition)
    raw0 = sch["raw"]["C0"]["mean15"]
    raw1 = sch["raw"]["C1"]["mean15"]
    gains = {s: dict(C0=round(sch[s]["C0"]["mean15"] - raw0, 4), C1=round(sch[s]["C1"]["mean15"] - raw1, 4)) for s in TOPS}
    best = max(TOPS, key=lambda s: gains[s]["C0"])
    g0, g1 = gains[best]["C0"], gains[best]["C1"]
    if g0 >= 0.05 and g1 <= 0.5 * g0:
        h4 = "SUPPORTED"
    elif g0 >= 0.05 and g1 < g0:
        h4 = "PARTIAL"
    else:
        h4 = "NOT SUPPORTED"
    out["conditions"][cn] = dict(n_targets=int(n), schemes=sch, qc=qc,
                                 H3=dict(n_dropped=n_drop, n_nonbase=len(nonbase), dropped=dropped,
                                         c0_changes=c0_changes, c1_changes=c1_changes,
                                         mean_c1_change_in_dropped=None if mean_c1_change is None else round(mean_c1_change, 4),
                                         verdict=h3),
                                 H4=dict(top_gains=gains, best_q=best, gain_C0=g0, gain_C1=g1,
                                         ratio=round(g1 / g0, 3) if g0 > 0 else None, verdict=h4))
    print(cn, "schemes mean C0", {k: sch[k]["C0"]["mean15"] for k in SCHEMES}, flush=True)
    print(cn, "schemes mean C1", {k: sch[k]["C1"]["mean15"] for k in SCHEMES}, flush=True)
    print(cn, "QC C0", {k: qc[k]["C0"]["mean15"] for k in STRATA}, flush=True)
    print(cn, "QC C1", {k: qc[k]["C1"]["mean15"] for k in STRATA}, flush=True)
    print(cn, "H3", out["conditions"][cn]["H3"]["n_dropped"], out["conditions"][cn]["H3"]["mean_c1_change_in_dropped"], h3,
          "H4", best, g0, g1, h4, flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/A/03_qc_trunc_c0c1.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              pb_paths.H5AD, C.AGE / "CD4_AGE_EFFECTS.parquet", C.AGE / "CD4_AGE_REPLICATION.parquet",
                              C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet", C.AGE / "CD4_AGE_MODULES_V2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv"],
                             SEED, t0, note="A2 QC/truncation C0 vs C1"),
           **out)
C.save_json(C.OUT11 / "A" / "screen_v11_A_qctrunc.json", res)
print("done", time.time() - t0)
