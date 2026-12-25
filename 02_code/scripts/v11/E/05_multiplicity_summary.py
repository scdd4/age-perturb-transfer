"""E4 (T72): preregistered hypothesis H1-H10 verdict summary + primary endpoints P1/P2/P3 + BH FDR table for secondary tests.

Reads the v11 result JSONs (A/B/C/D/E) directly; missing sources are marked NOT_AVAILABLE (never imputed).
BH FDR: Benjamini-Hochberg across all collected secondary-endpoint p-values (two-sided / one-sided as reported by each source).
Output: 04_results/tables/v11/E/screen_v11_E_summary.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control as fdc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223


def lj(rel):
    p = C.OUT11 / rel
    if not p.exists():
        return None
    return json.load(open(p))


g0 = lj("A/screen_v11_A_g0.json")
mech = lj("A/screen_v11_A_mech.json")
qc = lj("A/screen_v11_A_qctrunc.json")
pj = lj("A/screen_v11_A_projnull.json")
dc = lj("A/screen_v11_A_decomp.json")
eb = lj("B/screen_v11_B_eb.json")
ceil = lj("C/screen_v11_C_ceiling.json")
pos = lj("D/screen_v11_D_posctrl.json")
gold = lj("D/screen_v11_D_gold.json")
g609 = lj("D/screen_v11_D_gse179609.json")
conf = lj("D/screen_v11_D_confound.json")
e1 = lj("E/screen_v11_E_cohort.json")
e2 = lj("E/screen_v11_E_gtheory.json")
ep = lj("E/screen_v11_E_panels.json")

H = {}
H["H1"] = dict(verdict=g0["H1"]["verdict"], evidence=g0["H1"], source="A/screen_v11_A_g0.json",
               rule="delta_between mean >=0.15 & each >=0.10 -> SUPPORTED; [0.05,0.15) PARTIAL; <0.05 NOT")
H["H2"] = dict(verdict=mech["H2"]["verdict"], evidence=mech["H2"], source="A/screen_v11_A_mech.json",
               rule=">=3/6 |rho(S_C0,rowmean)|>=0.5 and mean |rho| drop >=0.2 in C1 -> SUPPORTED")
h3c = qc["conditions"]["Stim48hr"]["H3"]
H["H3"] = dict(verdict=h3c["verdict"], evidence={cn: {k: qc["conditions"][cn]["H3"][k] for k in ["n_dropped", "mean_c1_change_in_dropped", "verdict"]} for cn in C.CONDS},
               source="A/screen_v11_A_qctrunc.json", rule="C0 drops >=6/10 strata and C1 mean change >= -0.02 -> SUPPORTED; [-0.05,-0.02) PARTIAL; else NOT (operationalised)")
h4c = qc["conditions"]["Stim48hr"]["H4"]
H["H4"] = dict(verdict=h4c["verdict"], evidence={cn: {k: qc["conditions"][cn]["H4"][k] for k in ["best_q", "gain_C0", "gain_C1", "ratio", "verdict"]} for cn in C.CONDS},
               source="A/screen_v11_A_qctrunc.json", rule="best top-q gain C0 >=0.05 and C1 gain <=0.5*C0 -> SUPPORTED")
H["H5"] = dict(verdict=pj["H5"]["permutation"]["verdict_mean3"], evidence={k: {"mean_C0": pj["H5"][k].get("mean_C0"), "mean_C1": pj["H5"][k].get("mean_C1"),
                                                                              "verdict": pj["H5"][k].get("verdict_mean3", pj["H5"][k].get("verdict"))} for k in pj["H5"]},
               source="A/screen_v11_A_projnull.json", rule="projected null C0 mean >=0.15 and C1 |mean|<=0.05 -> SUPPORTED; else PARTIAL/NOT")
H["H6"] = dict(verdict=dc["H6"]["verdict"], evidence=dc["H6"], source="A/screen_v11_A_decomp.json",
               rule="C1 L4-L5 <=0.18 SUPPORTED; (0.18,0.27] PARTIAL; >0.27 NOT")
H["H7"] = dict(verdict=ceil["H7"]["verdict"], evidence={"primary_C1": ceil["H7"]["primary_C1"], "C0": ceil["H7"]["C0"]}, source="C/screen_v11_C_ceiling.json",
               rule="median split-half r<0.5 and disattenuated between gain >=0.10 -> SUPPORTED")
if eb is not None:
    H["H10"] = dict(verdict=eb.get("H10_primary", {}).get("verdict"),
                    evidence=dict(primary=eb.get("H10_primary"), all_estimators={k: v.get("verdict") for k, v in eb.get("H10", {}).items()},
                                  synthetic_pass=eb.get("synthetic_pass")),
                    source="B/screen_v11_B_eb.json",
                    rule="best lambda>0 improves anchor Spearman >=0.02 in >=2 conditions SUPPORTED; 0.005-0.02 PARTIAL (primary: split|C1|raw)")
else:
    H["H10"] = dict(verdict="NOT_AVAILABLE", evidence=None, source="B/screen_v11_B_eb.json", rule="pending")
if pos is not None:
    H["H9"] = dict(verdict=pos["results"]["H9"]["verdict"], evidence=pos["results"]["H9"], source="D/screen_v11_D_posctrl.json",
                   rule="control C1 between mean - age C1 between mean >=0.20 SUPPORTED; [0.10,0.20) PARTIAL; <0.10 NOT (primary Th2/Th1)")
else:
    H["H9"] = dict(verdict="NOT_AVAILABLE", evidence=None, source="D/screen_v11_D_posctrl.json", rule="pending")
if conf is not None:
    H["H8"] = dict(verdict=conf["H8"]["verdict"], evidence=conf["H8"], source="D/screen_v11_D_confound.json",
                   rule="any prereg axis |rho(S_C1 consensus, axis)|>=0.30 SUPPORTED; 0.20-0.30 PARTIAL; <0.20 NOT")
else:
    H["H8"] = dict(verdict="NOT_AVAILABLE", evidence=None, source="D/screen_v11_D_confound.json", rule="pending")
H = {k: H[k] for k in ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9", "H10"]}

# ---------------- primary endpoints
P1 = {}
for cn in C.CONDS:
    d = dc["P1_point_C1"][cn] if dc is not None else g0["conditions"][cn]["variants"]["C1"]["metrics"]
    e = dict(mean15=d["mean15"], within3=d["within3"], between12=d["between12"])
    if e1 is not None:
        c1 = e1["conditions"][cn]["C1"]
        e.update(cohort_centroid_mean=c1["centroid_mean"], exact_draws=c1.get("exact_draws"), loo_range=c1["loo_range"],
                 unbiased_bootstrap=c1.get("unbiased_bootstrap"))
    if e2 is not None:
        e["gtheory_C1"] = {k: e2["conditions"][cn]["C1"][k] for k in ["sigma2_T", "sigma2_TC", "sigma2_E", "shares", "rho_between", "rho_within"]}
    P1[cn] = e
P2 = {}
for cn in C.CONDS:
    d = dc["P2_point"][cn]
    t25 = dc["conditions"][cn]["T25_random_modules"]["centred_on_C1"]
    P2[cn] = dict(d, t25_p_vs_L4=t25.get("p_vs_L4"), t25_q95=t25.get("q95"), t25_mean=t25.get("mean"))
P3 = {"gold_standard": None, "gse179609": None}
if gold is not None:
    P3["gold_standard"] = {k: gold[k] for k in gold if k not in ("meta",)}
if g609 is not None:
    subs = list(g609["conditions"]["Rest"]["C1"].keys())
    P3["gse179609"] = dict(conditions={cn: {v: {s: g609["conditions"][cn][v][s]["all"] for s in subs} for v in ["C0", "C1", "C1_Pperp"]} for cn in C.CONDS},
                           power=g609["power"])

# ---------------- secondary p-values for BH FDR
tests = []


def add(tid, desc, p, src, family="other"):
    if p is None or not np.isfinite(p):
        return
    tests.append(dict(id=tid, description=desc, p=float(p), source=src, family=family))


if dc is not None:
    for cn in C.CONDS:
        t25 = dc["conditions"][cn]["T25_random_modules"]["centred_on_C1"]
        add(f"T25_random_modules|{cn}", f"C1 L4 vs {dc.get('ndraw_L5', 25)} random-module projections (one-sided)", t25.get("p_vs_L4"), "A/screen_v11_A_decomp.json", "T25_random_modules")
if ep is not None:
    for pn, pv in ep["panels"].items():
        for cen in ["C0", "C1"]:
            v = pv["variants"][cen]
            add(f"panel|{pn}|{cen}|target_perm", "independent target-label permutation mean15", v.get("target_perm_p"), "E/screen_v11_E_panels.json", "panel_permutation")
            add(f"panel|{pn}|{cen}|gene_perm", "stratified gene-label permutation mean15", v.get("gene_perm_p"), "E/screen_v11_E_panels.json", "panel_permutation")
if gold is not None:
    # collect permutation p-values in gold results
    def walk(o, pref):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, float) and k == "perm_p":
                    add(f"gold|{pref}|{k}", "gold-standard AUROC expression-matched permutation p", v, "D/screen_v11_D_gold.json", "gold_standard")
                elif isinstance(v, dict):
                    walk(v, f"{pref}|{k}")
    walk(gold.get("results", gold), "")

pvals = [t["p"] for t in tests]
if pvals:
    q = fdc(np.array(pvals))
    for t, qv in zip(tests, q):
        t["q_bh_global"] = float(round(qv, 6))
    for fam in sorted(set(t["family"] for t in tests)):
        idx = [i for i, t in enumerate(tests) if t["family"] == fam]
        qf = fdc(np.array([tests[i]["p"] for i in idx]))
        for i, qv in zip(idx, qf):
            tests[i]["q_bh_family"] = float(round(qv, 6))
            tests[i]["q_bh"] = tests[i]["q_bh_family"]
    tests_sorted = sorted(tests, key=lambda x: x["p"])
else:
    tests_sorted = []

res = dict(meta=C.meta_block("02_code/scripts/v11/E/05_multiplicity_summary.py",
                             [C.OUT11 / "A" / "screen_v11_A_g0.json", C.OUT11 / "A" / "screen_v11_A_mech.json",
                              C.OUT11 / "A" / "screen_v11_A_qctrunc.json", C.OUT11 / "A" / "screen_v11_A_projnull.json",
                              C.OUT11 / "A" / "screen_v11_A_decomp.json", C.OUT11 / "E" / "screen_v11_E_cohort.json",
                              C.OUT11 / "E" / "screen_v11_E_gtheory.json", C.OUT11 / "E" / "screen_v11_E_panels.json",
                              C.OUT11 / "C" / "screen_v11_C_ceiling.json", C.OUT11 / "D" / "screen_v11_D_posctrl.json",
                              C.OUT11 / "D" / "screen_v11_D_confound.json", C.OUT11 / "D" / "screen_v11_D_gse179609.json",
                              C.OUT11 / "D" / "screen_v11_D_gold.json", C.OUT11 / "B" / "screen_v11_B_eb.json"],
                             SEED, t0, note="E4 hypothesis verdicts + endpoints + BH FDR"),
           hypotheses=H, endpoints=dict(P1=P1, P2=P2, P3=P3),
           secondary_tests=tests_sorted, n_secondary_tests=len(tests_sorted),
           bh_fdr_method="Benjamini-Hochberg (scipy.stats.false_discovery_control); q_bh = within-family BH (T25_random_modules / panel_permutation / gold_standard); q_bh_global also reported",
           bh_by_family={fam: dict(n=sum(1 for t in tests_sorted if t["family"] == fam), min_q=min((t.get("q_bh_family") for t in tests_sorted if t["family"] == fam), default=None)) for fam in sorted(set(t["family"] for t in tests_sorted))},
           missing=[k for k in ["H8", "H9", "H10"] if H[k]["verdict"] == "NOT_AVAILABLE"])
C.save_json(C.OUT11 / "E" / "screen_v11_E_summary.json", res)
print("H verdicts", {k: H[k]["verdict"] for k in H})
print("n secondary tests", len(tests_sorted), "min q", (min(t["q_bh"] for t in tests_sorted) if tests_sorted else None))
print("done", time.time() - t0)
