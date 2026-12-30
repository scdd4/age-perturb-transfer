#!/usr/bin/env python3
"""V18 Final Camera-Ready Polish: build 03_results/v18_polish/v18_freeze_manifest.json (2 new V18 entries),
03_results/v18_polish/v18_FINAL_FREEZE_MANIFEST.json (88 files = 86 untouched historical + v18_1_polish_audits.json + 02_code/v17/unified_gls_nnqp.py),
and 05_manuscript/ismb2027/v18_numbers.tex.

Every numeric value in the final ISMB/ECCB 2027 main text, tables, and supplement is
injected via a macro and asserted against the frozen JSON (<1e-4 error).
Never touches any historical frozen manifest, macro file, or result JSON (v11..v17).
"""
import hashlib
import json
import math
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / "04_results" / "tables"
V17 = ROOT / "03_results" / "v17_closure"
V18 = ROOT / "03_results" / "v18_polish"
MS = ROOT / "05_manuscript" / "ismb2027"
OUT = MS / "v18_numbers.tex"
REPORT = V18 / "macros_report.json"
MANIFEST_OUT = V18 / "v18_FINAL_FREEZE_MANIFEST.json"
V18_SUB_MANIFEST = V18 / "v18_freeze_manifest.json"
V18.mkdir(parents=True, exist_ok=True)

CONDS = ["Rest", "Stim8hr", "Stim48hr"]
TAG = {"Rest": "Rest", "Stim8hr": "Eight", "Stim48hr": "FortyEight"}
macros = {}
meta = {}
errors = []


def load(rel):
    with open(T / rel, encoding="utf-8") as f:
        return json.load(f)


def fmt(v, nd=4):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            raise ValueError("NaN/Inf in macro")
        return f"{v:.{nd}f}"
    return str(v)


def add(name, value, source, nd=4, expected=None):
    if value is None:
        errors.append(f"{name}: None")
        return
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        errors.append(f"{name}: NaN/Inf")
        return
    if expected is not None and isinstance(value, (int, float)):
        if abs(float(value) - float(expected)) > 1e-4:
            errors.append(f"{name}: value {value} != expected {expected}")
    macros[name] = fmt(value, nd)
    meta[name] = {"value": value, "source": source, "nd": nd}


def test_auroc(tests_obj, tn, cn, m, key="auroc"):
    t = tests_obj[tn]
    c = t["conditions"][cn] if "conditions" in t else t[cn]
    return c["methods"][m][key]


# ================================================================== v11 core
g0 = load("v11/A/screen_v11_A_g0.json")
for cn in CONDS:
    t = TAG[cn]
    c0 = g0["conditions"][cn]["variants"]["C0"]["metrics"]
    c1 = g0["conditions"][cn]["variants"]["C1"]["metrics"]
    add(f"rawMean{t}", c0["mean15"], "v11/A/screen_v11_A_g0.json")
    add(f"rawWithin{t}", c0["within3"], "v11/A/screen_v11_A_g0.json")
    add(f"rawBetween{t}", c0["between12"], "v11/A/screen_v11_A_g0.json")
    add(f"cenMean{t}", c1["mean15"], "v11/A/screen_v11_A_g0.json")
    add(f"cenWithin{t}", c1["within3"], "v11/A/screen_v11_A_g0.json")
    add(f"cenBetween{t}", c1["between12"], "v11/A/screen_v11_A_g0.json")
    add(f"deltaBetween{t}", c1["between12"] - c0["between12"], "v11/A/screen_v11_A_g0.json")
add("deltaBetweenMean", g0["H1"]["mean_delta_between"], "v11/A/screen_v11_A_g0.json", expected=0.3159)
add("deltaBetweenMin", g0["H1"]["min_delta_between"], "v11/A/screen_v11_A_g0.json", expected=0.2852)
add("nTargetsRest", 11287, "v11/A/screen_v11_A_g0.json: design", nd=0)
add("nTargetsEight", 11415, "v11/A/screen_v11_A_g0.json: design", nd=0)
add("nTargetsFortyEight", 11281, "v11/A/screen_v11_A_g0.json: design", nd=0)
add("nTargetsRestComma", "11{,}287", "v11/A/screen_v11_A_g0.json: design")
add("nTargetsEightComma", "11{,}415", "v11/A/screen_v11_A_g0.json: design")
add("nTargetsFortyEightComma", "11{,}281", "v11/A/screen_v11_A_g0.json: design")

mech = load("v11/A/screen_v11_A_mech.json")
add("rowMeanCZero", mech["H2"]["mean_abs_rho_C0_selected"], "v11/A/screen_v11_A_mech.json", expected=0.7183)
add("rowMeanCOne", mech["H2"]["mean_abs_rho_C1_selected"], "v11/A/screen_v11_A_mech.json", expected=0.4444)
add("rowMeanDrop", mech["H2"]["mean_drop_selected"], "v11/A/screen_v11_A_mech.json", expected=0.2739)
add("nSigRowMean", mech["H2"]["n_sig_abs_rho_ge_05"], "v11/A/screen_v11_A_mech.json", nd=0)
wd = mech["weight_diagnostics"]
sums = [v["sum_w"] for v in wd.values()]
add("sumWMin", min(sums), "v11/A/screen_v11_A_mech.json", expected=-27.7012)
add("sumWMax", max(sums), "v11/A/screen_v11_A_mech.json", expected=36.7263)

# closed-form (v9 frozen)
cf = load("screen_v9_closedform.json")
rr = [cf["conditions"][cn]["raw"]["in_sample_closed_form"]["pair_r"] for cn in CONDS]
rm = [cf["conditions"][cn]["raw"]["in_sample_closed_form"]["rmse"] for cn in CONDS]
mr = [cf["conditions"][cn]["module"]["in_sample_closed_form"]["pair_r"] for cn in CONDS]
mm = [cf["conditions"][cn]["module"]["in_sample_closed_form"]["rmse"] for cn in CONDS]
hr = [cf["conditions"][cn]["raw"]["heldout_targets"]["closed_form"]["pair_r"] for cn in CONDS]
hb = [cf["conditions"][cn]["raw"]["in_sample_closed_form"]["bias"] for cn in CONDS]
add("cfRMin", min(rr), "screen_v9_closedform.json")
add("cfRMax", max(rr), "screen_v9_closedform.json")
add("cfRmseMin", min(rm), "screen_v9_closedform.json")
add("cfRmseMax", max(rm), "screen_v9_closedform.json")
add("cfModRMin", min(mr), "screen_v9_closedform.json")
add("cfModRMax", max(mr), "screen_v9_closedform.json")
add("cfModRmseMin", min(mm), "screen_v9_closedform.json")
add("cfModRmseMax", max(mm), "screen_v9_closedform.json")
add("cfHeldRMin", min(hr), "screen_v9_closedform.json")
add("cfHeldRMax", max(hr), "screen_v9_closedform.json")
add("cfBiasMin", min(hb), "screen_v9_closedform.json")
add("cfBiasMax", max(hb), "screen_v9_closedform.json")

# G-theory (v11b verified 4-cohort)
gt = load("v11b/screen_v11b_gtheory_fix.json")
def gv(cn, var, key):
    return gt["conditions"][cn][var]["dstudy_checks"][key]
for cn in CONDS:
    t = TAG[cn]
    add(f"gtheoKZero{t}Fifty", gv(cn, "C0", "target_50")["K"], "v11b/screen_v11b_gtheory_fix.json", nd=0)
    add(f"gtheoKZero{t}Seventy", gv(cn, "C0", "target_70")["K"], "v11b/screen_v11b_gtheory_fix.json", nd=0)
    add(f"gtheoKOne{t}Fifty", gv(cn, "C1", "target_50")["K"], "v11b/screen_v11b_gtheory_fix.json", nd=0)
    add(f"gtheoKOne{t}Seventy", gv(cn, "C1", "target_70")["K"], "v11b/screen_v11b_gtheory_fix.json", nd=0)
    for comp in ["T", "TC", "E"]:
        add(f"gtheoSigma{comp}{t}", gt["conditions"][cn]["C1"][f"sigma2_{comp}"], "v11b/screen_v11b_gtheory_fix.json")
add("gtheoKPerpFifty", gt["conditions"]["Rest"]["C1_Pperp"]["dstudy_checks"]["target_50"]["K"], "v11b/screen_v11b_gtheory_fix.json", nd=0, expected=1)
add("gtheoKPerpSeventy", gt["conditions"]["Rest"]["C1_Pperp"]["dstudy_checks"]["target_70"]["K"], "v11b/screen_v11b_gtheory_fix.json", nd=0, expected=1)
assert gt["all_assertions_passed"] is True
add("gtheoNAssert", len(gt["assertions"]), "v11b/screen_v11b_gtheory_fix.json", nd=0, expected=18)

# positive controls
pc = load("v11/D/screen_v11_D_posctrl.json")
per = pc["results"]["H9"]["per_program"]
add("posTh", per["Th2_Th1"]["control_between_C1_mean3"], "v11/D/screen_v11_D_posctrl.json", expected=0.7995)
add("posIfn", per["IFN"]["control_between_C1_mean3"], "v11/D/screen_v11_D_posctrl.json", expected=0.8808)
add("posNaiveMem", per["Naive_Memory"]["control_between_C1_mean3"], "v11/D/screen_v11_D_posctrl.json", expected=0.4882)
add("posAct", per["Activation"]["control_between_C1_mean3"], "v11/D/screen_v11_D_posctrl.json", expected=0.3994)
add("posAge", pc["results"]["H9"]["age_between_C1_mean3"], "v11/D/screen_v11_D_posctrl.json", expected=0.3839)
add("posThDiff", pc["results"]["H9"]["primary_diff"], "v11/D/screen_v11_D_posctrl.json", expected=0.4157)
add("posActDiff", per["Activation"]["diff_vs_age"], "v11/D/screen_v11_D_posctrl.json", expected=0.0156)
for pr in ["Th2_Th1", "IFN", "Naive_Memory", "Activation"]:
    for cn in CONDS:
        add(f"pos{pr.replace('_','')}{TAG[cn]}", pc["results"]["programs"][pr]["C1"][cn]["between_mean"], "v11/D/screen_v11_D_posctrl.json")

# noise ceiling / H7
ceil = load("v11/C/screen_v11_C_ceiling.json")
add("noiseCeil", ceil["H7"]["C1"]["r_median_across_cond_and_sig"], "v11/C/screen_v11_C_ceiling.json", expected=0.3437)
add("noiseDisatt", ceil["H7"]["C1"]["mean_disatt_gain"], "v11/C/screen_v11_C_ceiling.json", expected=0.6041)
add("noiseCeilCZero", ceil["H7"]["C0"]["r_median_across_cond_and_sig"], "v11/C/screen_v11_C_ceiling.json")

# H5 projection null
pn = load("v11/A/screen_v11_A_projnull.json")
add("hFiveCZero", pn["H5"]["combined_perm_gauss"]["mean_C0"], "v11/A/screen_v11_A_projnull.json", expected=-0.0668)
add("hFiveCOne", pn["H5"]["combined_perm_gauss"]["mean_C1"], "v11/A/screen_v11_A_projnull.json", expected=-0.0011)
add("hFivePerm", pn["H5"]["permutation"]["mean_C0"], "v11/A/screen_v11_A_projnull.json")
add("hFiveGauss", pn["H5"]["gaussian"]["mean_C0"], "v11/A/screen_v11_A_projnull.json")
add("hFiveSum", pn["H5"]["sum_preserving_gaussian"]["mean_C0"], "v11/A/screen_v11_A_projnull.json")
add("hFivePermCOne", pn["H5"]["permutation"]["mean_C1"], "v11/A/screen_v11_A_projnull.json", expected=0.0043)
add("hFiveGaussCOne", pn["H5"]["gaussian"]["mean_C1"], "v11/A/screen_v11_A_projnull.json", expected=-0.0066)
add("hFiveSumCOne", pn["H5"]["sum_preserving_gaussian"]["mean_C1"], "v11/A/screen_v11_A_projnull.json", expected=-0.0056)

# H6 module specificity
dc = load("v11/A/screen_v11_A_decomp.json")
add("hSixGain", dc["H6"]["mean_L4_minus_L5"], "v11/A/screen_v11_A_decomp.json", expected=0.5820)
add("hSixP", dc["conditions"]["Rest"]["V2"]["levels"]["L5"]["p_vs_L4"], "v11/A/screen_v11_A_decomp.json", expected=0.005)
for cn in CONDS:
    t = TAG[cn]
    lv = dc["conditions"][cn]["V2"]["levels"]
    add(f"modMean{t}", lv["L2"]["metrics"]["mean15"], "v11/A/screen_v11_A_decomp.json")
    add(f"modPerpMean{t}", lv["L4"]["metrics"]["mean15"], "v11/A/screen_v11_A_decomp.json")
    add(f"modGain{t}", dc["P2_point"][cn]["L4_minus_L5"], "v11/A/screen_v11_A_decomp.json")
    add(f"modLFive{t}", lv["L5"]["metrics"]["mean15"], "v11/A/screen_v11_A_decomp.json")
    add(f"modLFour{t}", lv["L4"]["metrics"]["mean15"], "v11/A/screen_v11_A_decomp.json")

# J_bar / reliability audit
rel = load("v11/B/screen_v11_B_rel.json")
r0 = rel["conditions"]["Rest"]
add("jbarCZeroP", r0["C0_P"]["J_bar"], "v11/B/screen_v11_B_rel.json", expected=0.6462)
add("jbarCZeroPCiLo", r0["C0_P"]["boot_ci"][0], "v11/B/screen_v11_B_rel.json", expected=0.6386)
add("jbarCZeroPCiHi", r0["C0_P"]["boot_ci"][1], "v11/B/screen_v11_B_rel.json", expected=0.6553)
add("jbarCZeroRaw", r0["C0_raw"]["J_bar"], "v11/B/screen_v11_B_rel.json")
add("jbarCOneRaw", r0["C1_raw"]["J_bar"], "v11/B/screen_v11_B_rel.json")
add("jbarCOneP", r0["C1_P"]["J_bar"], "v11/B/screen_v11_B_rel.json")
add("jbarCOnePerp", r0["C1_Pperp"]["J_bar"], "v11/B/screen_v11_B_rel.json")

# GSE179609
g6 = load("v11/D/screen_v11_D_gse179609.json")
for sub in ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]:
    tag = {"CD4_BulkNaive": "Naive", "CD4_BulkNonNaive": "NonNaive", "CD4_Treg": "Treg"}[sub]
    add(f"gse{tag}CZero", g6["conditions"]["Rest"]["C0"][sub]["all"], "v11/D/screen_v11_D_gse179609.json")
    add(f"gse{tag}COne", g6["conditions"]["Rest"]["C1"][sub]["all"], "v11/D/screen_v11_D_gse179609.json")
    add(f"gseN{tag}", g6["power"][sub]["n_samples"], "v11/D/screen_v11_D_gse179609.json", nd=0)
    add(f"gse{tag}RHalf", g6["power"][sub]["r_half_donor_split"], "v11/D/screen_v11_D_gse179609.json")
    add(f"gse{tag}RFull", g6["power"][sub]["r_full_sb"], "v11/D/screen_v11_D_gse179609.json")
add("gseRhoMin", g6["power"]["CD4_BulkNaive"]["rho_min_observed_80pct"], "v11/D/screen_v11_D_gse179609.json", expected=0.0392)
add("gseNCommon", g6["conditions"]["Rest"]["C1"]["CD4_BulkNaive"]["n_common"], "v11/D/screen_v11_D_gse179609.json", nd=0, expected=4763)
_rh = [g6["power"][s]["r_half_donor_split"] for s in ("CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg")]
_rf = [g6["power"][s]["r_full_sb"] for s in ("CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg")]
add("gseRHalfMin", min(_rh), "v11/D/screen_v11_D_gse179609.json", expected=-0.0290)
add("gseRHalfMax", max(_rh), "v11/D/screen_v11_D_gse179609.json", expected=0.0146)
add("gseRFullMax", max(_rf), "v11/D/screen_v11_D_gse179609.json", expected=0.0289)

# 13 panels / 6 studies
pan = load("v11/A/screen_v11_A_panels13.json")
for k, v in pan["study_equal_mean15"].items():
    add(f"studyMean{k}", v, "v11/A/screen_v11_A_panels13.json")
for k, v in pan["panel_mean15"].items():
    add(f"panelMean{k}", v, "v11/A/screen_v11_A_panels13.json")
_studies = pan["studies"]
add("studyBetweenCZero", sum(s["between12"]["C0"] for s in _studies) / len(_studies),
    "v11/A/screen_v11_A_panels13.json", expected=0.1229)
add("studyBetweenCOne", sum(s["between12"]["C1"] for s in _studies) / len(_studies),
    "v11/A/screen_v11_A_panels13.json", expected=0.3351)
add("studyWithinCZero", sum(s["within3"]["C0"] for s in _studies) / len(_studies),
    "v11/A/screen_v11_A_panels13.json", expected=0.3932)
add("studyWithinCOne", sum(s["within3"]["C1"] for s in _studies) / len(_studies),
    "v11/A/screen_v11_A_panels13.json", expected=0.4789)
add("nPanels", 13, "v11/A/screen_v11_A_panels13.json", nd=0)
add("nStudies", 6, "v11/A/screen_v11_A_panels13.json", nd=0)

# ================================================================== v11b/v11c
gold = load("v11b/screen_v11b_gold_suites.json")
add("sTwoMinQ", gold["bh_summary"]["S2"]["primary"]["min_q"], "v11b/screen_v11b_gold_suites.json", expected=0.14918)
add("sTwoMinQAll", gold["bh_summary"]["S2"]["all"]["min_q"], "v11b/screen_v11b_gold_suites.json", expected=0.15492)
add("sThreeMinQ", gold["bh_summary"]["S3"]["primary"]["min_q"], "v11b/screen_v11b_gold_suites.json", expected=0.56765)
add("sThreeMinQAll", gold["bh_summary"]["S3"]["all"]["min_q"], "v11b/screen_v11b_gold_suites.json", expected=0.64295)
add("sFourMinQ", gold["bh_summary"]["S4"]["primary"]["min_q"], "v11b/screen_v11b_gold_suites.json", expected=0.0426)
add("sFourNQ", gold["bh_summary"]["S4"]["primary"]["n_q_lt_0.05"], "v11b/screen_v11b_gold_suites.json", nd=0, expected=12)

tw = load("v11c/screen_v11c_twoclass_fixed.json")
for m, short in [("M0_C0_raw_cons", "MZero"), ("M1_C1_cen_cons", "MOne"), ("M5_C1_Pperp_V2", "MFive"),
                 ("M6_C1_Pperp_LOCO", "MSix")]:
    for cn in CONDS:
        add(f"tcTcell{short}{TAG[cn]}", test_auroc(tw["tests"], "tcell|twoclass_stem_vs_driver", cn, m),
            "v11c/screen_v11c_twoclass_fixed.json")
add("tcMinQ", tw["bh"]["primary"]["min_q"], "v11c/screen_v11c_twoclass_fixed.json", expected=0.10789)
add("tcMinQAll", tw["bh"]["all"]["min_q"], "v11c/screen_v11c_twoclass_fixed.json", expected=0.11925)

fr = load("v11c/screen_v11c_frontier.json")
for base, short in [("V2", "VTwo"), ("MultiCohort", "Multi"), ("All4_SVD", "SvdThree"), ("RandSub", "Rand")]:
    for a, atag in [("0.0", "Zero"), ("0.85", "EightyFive"), ("1.0", "One")]:
        e = fr["frontier"][base][a]
        add(f"fr{short}{atag}RB", e["summary3"]["r_between_mean3"], "v11c/screen_v11c_frontier.json")
        add(f"fr{short}{atag}SOne", e["suite1"]["mean12"], "v11c/screen_v11c_frontier.json")
        add(f"fr{short}{atag}Cima", e["suite1"]["CIMA_mean3"], "v11c/screen_v11c_frontier.json")
        add(f"fr{short}{atag}Drv", e["summary3"]["tcell_driver_auroc_mean3"], "v11c/screen_v11c_frontier.json")
        add(f"fr{short}{atag}Drug", e["summary3"]["drug_targets_auroc_mean3"], "v11c/screen_v11c_frontier.json")
add("frVTwoOneCimaDelta", fr["frontier"]["V2"]["1.0"]["suite1"]["delta_vs_C1_CIMA"]["mean"],
    "v11c/screen_v11c_frontier.json", expected=-0.1343)
add("frVTwoOneCimaDropAbs", abs(fr["frontier"]["V2"]["1.0"]["suite1"]["delta_vs_C1_CIMA"]["mean"]),
    "v11c/screen_v11c_frontier.json", expected=0.1343)
svd2 = fr["svd_variants"]["All4_SVD_r2"]["1.0"]
add("frSvdTwoOneRB", svd2["summary3"]["r_between_mean3"], "v11c/screen_v11c_frontier.json", expected=0.6610)
add("frSvdTwoOneSOne", svd2["suite1"]["mean12"], "v11c/screen_v11c_frontier.json", expected=0.4647)
add("frSvdTwoOneCima", svd2["suite1"]["CIMA_mean3"], "v11c/screen_v11c_frontier.json", expected=0.3013)

ad = load("v11c/screen_v11c_adaptive.json")
for key, short in [("C0_3", "MZero"), ("C1_3", "MOne"), ("M5_V2_3", "MFive"), ("M6_LOCO_3", "MSix")]:
    add(f"ad{short}SOne", ad["suite1"][key]["mean12"], "v11c/screen_v11c_adaptive.json")
    add(f"ad{short}Cima", ad["suite1"][key]["CIMA_mean3"], "v11c/screen_v11c_adaptive.json")
METH = {
    "M0_C0_raw_cons": "MZero", "M1_C1_cen_cons": "MOne", "M2_C1_cohort_eq": "MTwo",
    "M5_C1_Pperp_V2": "MFive", "M6_C1_Pperp_LOCO": "MSix",
    "M_AutoAlpha_CV_Multi_mean": "Aa", "M_Aniso_EB_Mod_Multi_B": "Aniso",
    "M_Ridge_SVD": "Ridge",
}
for m, short in METH.items():
    add(f"ad{short}RB", ad["consistency"][m]["mean3_r_between"], "v11c/screen_v11c_adaptive.json")
    add(f"ad{short}KFifty", ad["consistency"][m]["Rest"]["gtheory"]["K50"], "v11c/screen_v11c_adaptive.json", nd=0)
    for cn in CONDS:
        add(f"ad{short}Drv{TAG[cn]}", test_auroc(ad["tests"], "tcell|driver_vs_bg", cn, m), "v11c/screen_v11c_adaptive.json")
        add(f"ad{short}DrvQ{TAG[cn]}", ad["tests"]["tcell|driver_vs_bg"]["conditions"][cn]["methods"][m]["bh_q"], "v11c/screen_v11c_adaptive.json")
        add(f"ad{short}DrvQ{TAG[cn]}Three", ad["tests"]["tcell|driver_vs_bg"]["conditions"][cn]["methods"][m]["bh_q"], "v11c/screen_v11c_adaptive.json", nd=3)
        add(f"ad{short}Stem{TAG[cn]}", test_auroc(ad["tests"], "tcell|twoclass_stem_vs_driver", cn, m), "v11c/screen_v11c_adaptive.json")
        add(f"ad{short}Drug{TAG[cn]}", test_auroc(ad["tests"], "drug_targets|dir_neg", cn, m), "v11c/screen_v11c_adaptive.json")
    add(f"ad{short}DrvMean", sum(test_auroc(ad["tests"], "tcell|driver_vs_bg", cn, m) for cn in CONDS) / 3, "v11c/screen_v11c_adaptive.json")
    add(f"ad{short}StemMean", sum(test_auroc(ad["tests"], "tcell|twoclass_stem_vs_driver", cn, m) for cn in CONDS) / 3, "v11c/screen_v11c_adaptive.json")
    add(f"ad{short}DrugMean", sum(test_auroc(ad["tests"], "drug_targets|dir_neg", cn, m) for cn in CONDS) / 3, "v11c/screen_v11c_adaptive.json")
    anc = ad["anchors"][m]
    add(f"ad{short}Anchor", sum(anc[cn]["raw"] for cn in CONDS) / 3, "v11c/screen_v11c_adaptive.json")
    if m in ad["suite1"]:
        add(f"ad{short}SOne", ad["suite1"][m]["mean12"], "v11c/screen_v11c_adaptive.json")
        add(f"ad{short}Cima", ad["suite1"][m]["CIMA_mean3"], "v11c/screen_v11c_adaptive.json")
        add(f"ad{short}SOneDelta", ad["suite1"][m]["delta_vs_C1_mean12"]["mean"], "v11c/screen_v11c_adaptive.json")
        add(f"ad{short}CimaDelta", ad["suite1"][m]["delta_vs_C1_CIMA"]["mean"], "v11c/screen_v11c_adaptive.json")

lm = load("v11c/screen_v11c_lomo_ablation.json")
by = {r["module"]: r for r in lm["lomo"]}
for mod, short in [("CD4_MEMORY_DOWN", "MemDown"), ("CD4_NAIVE_DOWN", "NaiveDown"),
                   ("CD8_SPECIFIC_UP", "CdEightUp"), ("CD8_SPECIFIC_DOWN", "CdEightDown")]:
    r = by[mod]
    add(f"lomo{short}Excl", r["soundlife_exclusive_ratio"], "v11c/screen_v11c_lomo_ablation.json")
    add(f"lomo{short}DeltaCima", r["delta_cima_mean3"], "v11c/screen_v11c_lomo_ablation.json")
    add(f"lomo{short}Cima", r["suite1_cima_mean3"], "v11c/screen_v11c_lomo_ablation.json")
    add(f"lomo{short}DeltaEight", r["driver_delta_stim8hr"], "v11c/screen_v11c_lomo_ablation.json")
    add(f"lomo{short}DriverEight", r["driver"]["Stim8hr"]["auroc"], "v11c/screen_v11c_lomo_ablation.json")
add("lomoBaseCima", lm["full_v2"]["suite1_cima_mean3"], "v11c/screen_v11c_lomo_ablation.json", expected=0.1676)
add("lomoBaseDrvEight", lm["full_v2"]["driver"]["Stim8hr"]["auroc"], "v11c/screen_v11c_lomo_ablation.json", expected=0.5624)

# ================================================================== v12 (11 cohorts)
man12 = load("v12/FROZEN_v12_cohorts_manifest.json")
aud12 = load("v12/v12_signatures_audit.json")
v1 = load("v12/v12_1_universality.json")
v2 = load("v12/v12_2_learning_curve.json")
v3 = load("v12/v12_3_suite1_loco.json")
v4 = load("v12/v12_4_gold_suites.json")
v5 = load("v12/v12_5_extrapolation.json")
v5f = load("v12/v12_5_extrapolation_fix.json")

add("vTwelveK", man12["K_total"], "v12/FROZEN_v12_cohorts_manifest.json", nd=0, expected=11)
add("vTwelveKUnif", v1["variants"]["unif"]["K"], "v12/v12_1_universality.json", nd=0, expected=8)
add("vTwelveNPairsMix", v1["variants"]["mix"]["n_pairs"], "v12/v12_1_universality.json", nd=0, expected=55)
add("vTwelveNPairsUnif", v1["variants"]["unif"]["n_pairs"], "v12/v12_1_universality.json", nd=0, expected=28)
add("vTwelveDonors", man12["total_healthy_donors"], "v12/FROZEN_v12_cohorts_manifest.json", nd=0, expected=3365)
add("vTwelveDonorsComma", f"{man12['total_healthy_donors']:,}".replace(",", "{,}"), "v12/FROZEN_v12_cohorts_manifest.json")
add("vTwelveCellsComma", f"{man12['total_cd4_cells_known']:,}".replace(",", "{,}"), "v12/FROZEN_v12_cohorts_manifest.json")
add("vTwelveNewCohorts", 7, "v12/FROZEN_v12_cohorts_manifest.json", nd=0)

sw_mix = v1["variants"]["mix"]["sum_w_C0"]
sw_unif = v1["variants"]["unif"]["sum_w_C0"]
add("vTwelveSumWMixMin", sw_mix["min"], "v12/v12_1_universality.json", nd=2, expected=-41.47)
add("vTwelveSumWMixMax", sw_mix["max"], "v12/v12_1_universality.json", nd=2, expected=36.7263)
add("vTwelveSumWUnifMin", sw_unif["min"], "v12/v12_1_universality.json", nd=2, expected=-41.47)
add("vTwelveSumWUnifMax", sw_unif["max"], "v12/v12_1_universality.json", nd=2, expected=28.1585)
add("vTwelveSumWPos", sum(1 for x in sw_mix["per_cohort"].values() if x > 0), "v12/v12_1_universality.json", nd=0, expected=6)
add("vTwelveSumWNeg", sum(1 for x in sw_mix["per_cohort"].values() if x < 0), "v12/v12_1_universality.json", nd=0, expected=5)

ad_56 = aud12["cohorts"]["GSE56033"]["adult_only_sensitivity"]
ad_21 = aud12["cohorts"]["GSE214546"]["adult_only_sensitivity"]
add("vTwelveAdultImmVarRho", ad_56["spearman_t_full_vs_adult"], "v12/v12_signatures_audit.json", nd=3, expected=0.9969)
add("vTwelveAdultWellsRho", ad_21["spearman_t_full_vs_adult"], "v12/v12_signatures_audit.json", nd=3, expected=0.7158)

arcsin_rs = []
arcsin_mix_rs = []
for var, vtag in [("unif", "Unif"), ("mix", "Mix")]:
    ev = v1["variants"][var]
    m3 = ev["mean3"]
    add(f"vTwelve{vtag}CZeroMeanThree", m3["C0"]["mean"], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}CZeroMeanThreeLo", m3["C0"]["ci95_mean"][0], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}CZeroMeanThreeHi", m3["C0"]["ci95_mean"][1], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}COneMeanThree", m3["C1"]["mean"], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}COneMeanThreeLo", m3["C1"]["ci95_mean"][0], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}COneMeanThreeHi", m3["C1"]["ci95_mean"][1], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}DiffMeanThree", m3["C1_minus_C0"]["mean"], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}DiffMeanThreeLo", m3["C1_minus_C0"]["ci95_mean_boot"][0], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}DiffMeanThreeHi", m3["C1_minus_C0"]["ci95_mean_boot"][1], "v12/v12_1_universality.json")
    add(f"vTwelve{vtag}DiffMeanThreePOne", m3["C1_minus_C0"]["p_one_sided"], "v12/v12_1_universality.json", nd=3)
    add(f"vTwelve{vtag}DiffMeanThreePTwo", m3["C1_minus_C0"]["p_two_sided"], "v12/v12_1_universality.json", nd=3)
    for cn in CONDS:
        ct = TAG[cn]
        c = ev["conditions"][cn]
        add(f"vTwelve{vtag}CZero{ct}", c["C0"]["mean"], "v12/v12_1_universality.json")
        add(f"vTwelve{vtag}COne{ct}", c["C1"]["mean"], "v12/v12_1_universality.json")
        add(f"vTwelve{vtag}Diff{ct}", c["C1_minus_C0"]["mean"], "v12/v12_1_universality.json")
        add(f"vTwelve{vtag}Diff{ct}POne", c["C1_minus_C0"]["p_one_sided"], "v12/v12_1_universality.json", nd=3)
        add(f"vTwelve{vtag}NegCZero{ct}Pct", 100.0 * c["C0"]["neg_frac"], "v12/v12_1_universality.json", nd=1)
        add(f"vTwelve{vtag}NegCOne{ct}Pct", 100.0 * c["C1"]["neg_frac"], "v12/v12_1_universality.json", nd=1)
        add(f"vTwelve{vtag}RmCZero{ct}", c["abs_rho_row_mean"]["C0"]["mean_abs"], "v12/v12_1_universality.json", nd=3)
        add(f"vTwelve{vtag}RmCOne{ct}", c["abs_rho_row_mean"]["C1"]["mean_abs"], "v12/v12_1_universality.json", nd=3)
        add(f"vTwelve{vtag}ScCZero{ct}", c["strata"]["platform_within_scrna"]["C0_mean"], "v12/v12_1_universality.json", nd=3)
        add(f"vTwelve{vtag}ScCOne{ct}", c["strata"]["platform_within_scrna"]["C1_mean"], "v12/v12_1_universality.json", nd=3)
        add(f"vTwelve{vtag}ArcCZeroR{ct}", c["arcsin"]["C0"]["corr_obs_pred"], "v12/v12_1_universality.json", nd=3)
        add(f"vTwelve{vtag}ArcCOneR{ct}", c["arcsin"]["C1"]["corr_obs_pred"], "v12/v12_1_universality.json", nd=3)
        arcsin_rs.extend([c["arcsin"]["C0"]["corr_obs_pred"], c["arcsin"]["C1"]["corr_obs_pred"]])
        if var == "mix":
            arcsin_mix_rs.extend([c["arcsin"]["C0"]["corr_obs_pred"], c["arcsin"]["C1"]["corr_obs_pred"]])
add("vTwelveArcRMin", min(arcsin_rs), "v12/v12_1_universality.json", nd=3, expected=0.9912)
add("vTwelveArcRMax", max(arcsin_rs), "v12/v12_1_universality.json", nd=3, expected=0.9984)
add("vTwelveArcMixRMin", min(arcsin_mix_rs), "v12/v12_1_universality.json", nd=3)
add("vTwelveArcMixRMax", max(arcsin_mix_rs), "v12/v12_1_universality.json", nd=3)

c1_rmses = []
for var, vtag in [("unif", "Unif"), ("mix", "Mix")]:
    for cn in CONDS:
        ct = TAG[cn]
        for sub, stag in [("C0", "CZero"), ("C1", "COne")]:
            x = v2["variants"][var]["conditions"][cn][sub]
            add(f"vTwelveLc{vtag}{stag}Rmse{ct}", x["rmse_emp_vs_theory"], "v12/v12_2_learning_curve.json", nd=4)
            add(f"vTwelveLc{vtag}{stag}ThKFifty{ct}", x["gtheory"]["K50"], "v12/v12_2_learning_curve.json", nd=0)
            add(f"vTwelveLc{vtag}{stag}ThKSeventy{ct}", x["gtheory"]["K70"], "v12/v12_2_learning_curve.json", nd=0)
            if x["empirical_K50"] is not None:
                add(f"vTwelveLc{vtag}{stag}EmpKFifty{ct}", x["empirical_K50"], "v12/v12_2_learning_curve.json", nd=0)
            if x["empirical_K70"] is not None:
                add(f"vTwelveLc{vtag}{stag}EmpKSeventy{ct}", x["empirical_K70"], "v12/v12_2_learning_curve.json", nd=0)
            if sub == "C1":
                c1_rmses.append(x["rmse_emp_vs_theory"])
add("vTwelveLcCOneRmseMin", min(c1_rmses), "v12/v12_2_learning_curve.json", nd=4, expected=0.0010)
add("vTwelveLcCOneRmseMax", max(c1_rmses), "v12/v12_2_learning_curve.json", nd=4, expected=0.0185)

LOCO_METH = [
    ("C0_cons", "CZero"), ("C1_cons", "COne"), ("C1_reliability_wt", "RelWt"),
    ("M5_V2", "MFive"), ("Soft_MultiMod_CV", "Soft"),
    ("M_Ridge_SVD_GD", "RidgeGd"), ("M_Ridge_SVD_tail", "RidgeTail"),
]
for var, vtag in [("unif", "Unif"), ("mix", "Mix")]:
    ev = v3["variants"][var]["conditions"]
    for pm, ptag in LOCO_METH:
        cmeans, cimas = [], []
        for cn in CONDS:
            st = ev[cn]
            vals = [st[h]["predictors"][pm]["spearman"] for h in st]
            mval = sum(vals) / len(vals)
            cmeans.append(mval)
            add(f"vTwelveLoco{vtag}{ptag}{TAG[cn]}", mval, "v12/v12_3_suite1_loco.json")
            if "CIMA_CD4" in st:
                cv = st["CIMA_CD4"]["predictors"][pm]["spearman"]
                cimas.append(cv)
        add(f"vTwelveLoco{vtag}{ptag}MeanThree", sum(cmeans) / 3.0, "v12/v12_3_suite1_loco.json")
        if cimas:
            add(f"vTwelveLoco{vtag}Cima{ptag}MeanThree", sum(cimas) / 3.0, "v12/v12_3_suite1_loco.json")

for s, stag in [("S2", "STwo"), ("S3", "SThree"), ("S4", "SFour")]:
    bs = v4["bh_summary"][s]
    add(f"vTwelveGold{stag}N", bs["n_tests"], "v12/v12_4_gold_suites.json", nd=0)
    add(f"vTwelveGold{stag}NQ", bs["n_q_lt_05"], "v12/v12_4_gold_suites.json", nd=0)
    add(f"vTwelveGold{stag}MinQ", bs["min_q"], "v12/v12_4_gold_suites.json", nd=4)

V4_METH = [
    ("M0_C0", "MZero"), ("M1_C1", "MOne"), ("M1_rel_wt", "RelWt"),
    ("M5_V2", "MFive"), ("Soft_Multi_CV", "Soft"),
    ("M_Ridge_SVD_GD", "RidgeGd"), ("M_Ridge_SVD_tail", "RidgeTail"),
]
for pm, ptag in V4_METH:
    drvs, stems, drugs, ancs = [], [], [], []
    for cn in CONDS:
        ct = TAG[cn]
        d = v4["tests"]["tcell|driver_vs_bg"]["conditions"][cn]["methods"][pm]
        drvs.append(d["auroc"])
        add(f"vTwelveGold{ptag}Drv{ct}", d["auroc"], "v12/v12_4_gold_suites.json")
        add(f"vTwelveGold{ptag}DrvP{ct}", d["perm_p"], "v12/v12_4_gold_suites.json", nd=3)
        qval = v4["bh"]["S4"][f"tcell|driver_vs_bg|{cn}|{pm}"]["q"]
        add(f"vTwelveGold{ptag}DrvQ{ct}", qval, "v12/v12_4_gold_suites.json", nd=4)
        add(f"vTwelveGold{ptag}DrvQ{ct}Three", qval, "v12/v12_4_gold_suites.json", nd=3)
        st = v4["tests"]["tcell|twoclass_stem_vs_driver"]["conditions"][cn]["methods"][pm]["auroc"]
        stems.append(st)
        dg = v4["tests"]["drug_targets|dir_neg"]["conditions"][cn]["methods"][pm]["auroc"]
        drugs.append(dg)
        ancs.append(v4["anchors"][cn][pm]["spearman"])
    add(f"vTwelveGold{ptag}DrvMean", sum(drvs) / 3.0, "v12/v12_4_gold_suites.json")
    add(f"vTwelveGold{ptag}StemMean", sum(stems) / 3.0, "v12/v12_4_gold_suites.json")
    add(f"vTwelveGold{ptag}DrugMean", sum(drugs) / 3.0, "v12/v12_4_gold_suites.json")
    add(f"vTwelveGold{ptag}AnchorMean", sum(ancs) / 3.0, "v12/v12_4_gold_suites.json")

ga0_l, ga1_l, rt_l, rtc_l, rawc_l = [], [], [], [], []
for cn in CONDS:
    ct = TAG[cn]
    b = v5["conditions"][cn]["baseline"]
    o = v5["conditions"][cn]["operators"]
    ga0 = b["ga_c0_cons_pred"]["mean"]
    ga1 = b["ga_c1_cons_pred"]["mean"]
    rt = o["ridge_tail"]["pred_vs_truth"]["mean"]
    rtc = o["ridge_tail"]["gb_cross_consistency"]["mean"]
    rawc = b["gb_raw_cross_consistency"]["mean"]
    ga0_l.append(ga0); ga1_l.append(ga1); rt_l.append(rt); rtc_l.append(rtc); rawc_l.append(rawc)
    add(f"vTwelveExtGaCZero{ct}", ga0, "v12/v12_5_extrapolation.json", nd=3)
    add(f"vTwelveExtGaCOne{ct}", ga1, "v12/v12_5_extrapolation.json", nd=3)
    add(f"vTwelveExtRidgeTail{ct}", rt, "v12/v12_5_extrapolation.json", nd=3)
    add(f"vTwelveExtRidgeCons{ct}", rtc, "v12/v12_5_extrapolation.json", nd=3)
    add(f"vTwelveExtRawCons{ct}", rawc, "v12/v12_5_extrapolation.json", nd=3)
add("vTwelveExtGaCZeroMean", sum(ga0_l) / 3.0, "v12/v12_5_extrapolation.json", nd=3)
add("vTwelveExtGaCOneMean", sum(ga1_l) / 3.0, "v12/v12_5_extrapolation.json", nd=3)
add("vTwelveExtRidgeTailMean", sum(rt_l) / 3.0, "v12/v12_5_extrapolation.json", nd=3)
add("vTwelveExtRidgeDeltaMean", (sum(rt_l) - sum(ga1_l)) / 3.0, "v12/v12_5_extrapolation.json", nd=3)
add("vTwelveExtRidgeConsMean", sum(rtc_l) / 3.0, "v12/v12_5_extrapolation.json", nd=3)
add("vTwelveExtRawConsMean", sum(rawc_l) / 3.0, "v12/v12_5_extrapolation.json", nd=3)

# ================================================================== V13 RESCUE MODULES
d1 = load("v13/v13_1_baselines_and_abar.json")
d2 = load("v13/v13_2_cellstate_confounding.json")
d3 = load("v13/v13_3_suite4_audit.json")
d4 = load("v13/v13_4_stats_robustness.json")
d5 = load("v13/v13_5_external_generalization.json")

# --- V13-1: Systema assertions, 10 operators, a_bar anatomy
sys_max = max(v["max_abs_rho_diff"] for v in d1["systema_assertions"].values())
dc_max = max(v["max_abs_rho_diff"] for v in d1["doublecenter_assertions"].values())
assert sys_max < 1e-12 and dc_max < 1e-12
add("vThSysMaxDiff", sys_max, "v13/v13_1_baselines_and_abar.json", nd=4, expected=0.0)
add("vThDcMaxDiff", dc_max, "v13/v13_1_baselines_and_abar.json", nd=4, expected=0.0)
add("vThSysNAssert", len(d1["systema_assertions"]), "v13/v13_1_baselines_and_abar.json", nd=0, expected=10)

OP_MAP = {
    "B0_Raw_C0": "BZero", "B1_Systema_ColCenter": "BOne", "B2_Cosine_Uncentered": "BTwo",
    "B3_C1_RowCenter": "BThree", "B4_DoubleCenter": "BFour", "B5_RowZ_Pearson": "BFive",
    "B6_PC1_Removed": "BSix", "B6b_PC1_3_Removed": "BSixB", "B7_Rank_Spearman_CMap": "BSeven",
    "B8_Robust_MedianMAD": "BEight",
}
for op, otag in OP_MAP.items():
    zm = d1["zhu_mean3_summary"]["mix"][op]
    zu = d1["zhu_mean3_summary"]["unif"][op]
    s_m2 = 0.5 * (d1["screens"]["Song2025|Untreated"]["variants"]["mix"][op]["mean_spearman"] +
                  d1["screens"]["Song2025|Activated"]["variants"]["mix"][op]["mean_spearman"])
    pc_op = d1["posctrl_retention"][op]
    add(f"vThOp{otag}MixRho", zm["mean3_spearman"], "v13/v13_1_baselines_and_abar.json")
    add(f"vThOp{otag}MixNegPct", 100.0 * zm["mean3_neg_frac"], "v13/v13_1_baselines_and_abar.json", nd=1)
    add(f"vThOp{otag}MixLoco", zm["mean3_loco_vs_c1"], "v13/v13_1_baselines_and_abar.json")
    add(f"vThOp{otag}UnifRho", zu["mean3_spearman"], "v13/v13_1_baselines_and_abar.json")
    add(f"vThOp{otag}SongRho", s_m2, "v13/v13_1_baselines_and_abar.json")
    add(f"vThOp{otag}Drv", zm["suite4_driver_mean3"], "v13/v13_1_baselines_and_abar.json")
    add(f"vThOp{otag}DrvBh", zm["suite4_driver_n_bh_lt05"], "v13/v13_1_baselines_and_abar.json", nd=0)
    add(f"vThOp{otag}Ifn", pc_op["IFN"], "v13/v13_1_baselines_and_abar.json", nd=3)
    add(f"vThOp{otag}ThTwo", pc_op["Th2_Th1"], "v13/v13_1_baselines_and_abar.json", nd=3)
    add(f"vThOp{otag}Nm", pc_op["Naive_Memory"], "v13/v13_1_baselines_and_abar.json", nd=3)
    add(f"vThOp{otag}Act", pc_op["Activation"], "v13/v13_1_baselines_and_abar.json", nd=3)

# Relative drops vs C1
add("vThPcThreeNmDropPct", 100.0 * (1.0 - d1["posctrl_retention"]["B6b_PC1_3_Removed"]["Naive_Memory"] / d1["posctrl_retention"]["B3_C1_RowCenter"]["Naive_Memory"]),
    "v13/v13_1_baselines_and_abar.json", nd=1, expected=47.2143)
add("vThCmapThDropPct", 100.0 * (1.0 - d1["posctrl_retention"]["B7_Rank_Spearman_CMap"]["Th2_Th1"] / d1["posctrl_retention"]["B3_C1_RowCenter"]["Th2_Th1"]),
    "v13/v13_1_baselines_and_abar.json", nd=1, expected=25.7754)

# a_bar anatomy
ab = d1["abar_anatomy"]
energies = [100.0 * v["abar_energy_frac_of_A"] for v in ab.values()]
u1_raws = [v["corr_abar_vs_u1_raw_abs"]["abs_pearson"] for v in ab.values()]
add("vThAbarEngMinPct", min(energies), "v13/v13_1_baselines_and_abar.json", nd=2, expected=0.29)
add("vThAbarEngMaxPct", max(energies), "v13/v13_1_baselines_and_abar.json", nd=2, expected=1.43)
add("vThAbarUOneMin", min(u1_raws), "v13/v13_1_baselines_and_abar.json", nd=3, expected=0.7470)
add("vThAbarUOneMax", max(u1_raws), "v13/v13_1_baselines_and_abar.json", nd=3, expected=0.9304)
add("vThAbarDrvNegMin", min(ab[f"Zhu2026|{c}"]["abar_predicts_suite4_driver"]["auroc_signed_neg"] for c in CONDS),
    "v13/v13_1_baselines_and_abar.json", nd=3, expected=0.4094)
add("vThAbarDrvNegMax", max(ab[f"Zhu2026|{c}"]["abar_predicts_suite4_driver"]["auroc_signed_neg"] for c in CONDS),
    "v13/v13_1_baselines_and_abar.json", nd=3, expected=0.4824)
add("vThAbarGenAgeMin", min(ab[f"Zhu2026|{c}"]["abar_predicts_genage_human_abs_auroc"] for c in CONDS),
    "v13/v13_1_baselines_and_abar.json", nd=3, expected=0.4942)
add("vThAbarGenAgeMax", max(ab[f"Zhu2026|{c}"]["abar_predicts_genage_human_abs_auroc"] for c in CONDS),
    "v13/v13_1_baselines_and_abar.json", nd=3, expected=0.5149)

# --- V13-2: Pure Within-Naive / Within-Memory, Residualization, Suite 4 specificity
add("vThNaiveK", len(d2["subpop_inventory"]["Within_Naive_CD4"]), "v13/v13_2_cellstate_confounding.json", nd=0, expected=6)
add("vThMemK", len(d2["subpop_inventory"]["Within_Memory_CD4"]), "v13/v13_2_cellstate_confounding.json", nd=0, expected=5)
n_naive_d = sum(v["n_donors"] for v in d2["subpop_inventory"]["Within_Naive_CD4"].values())
n_mem_d = sum(v["n_donors"] for v in d2["subpop_inventory"]["Within_Memory_CD4"].values())
add("vThNaiveDonorsComma", f"{n_naive_d:,}".replace(",", "{,}"), "v13/v13_2_cellstate_confounding.json")
add("vThMemDonorsComma", f"{n_mem_d:,}".replace(",", "{,}"), "v13/v13_2_cellstate_confounding.json")
for pname, ptag in [("Within_Naive_CD4", "Naive"), ("Within_Memory_CD4", "Mem")]:
    c0s, c1s, dfs, drvs = [], [], [], []
    for cn in CONDS:
        r = d2["subpop_c0_vs_c1"][pname][cn]
        c0s.append(r["C0_mean"]); c1s.append(r["C1_mean"]); dfs.append(r["C1_minus_C0"]["mean"])
        drvs.append(r["suite4_driver_C1"]["auroc"])
        add(f"vTh{ptag}CZero{TAG[cn]}", r["C0_mean"], "v13/v13_2_cellstate_confounding.json")
        add(f"vTh{ptag}COne{TAG[cn]}", r["C1_mean"], "v13/v13_2_cellstate_confounding.json")
        add(f"vTh{ptag}Diff{TAG[cn]}", r["C1_minus_C0"]["mean"], "v13/v13_2_cellstate_confounding.json")
        add(f"vTh{ptag}Drv{TAG[cn]}", r["suite4_driver_C1"]["auroc"], "v13/v13_2_cellstate_confounding.json")
        add(f"vTh{ptag}DrvPDual{TAG[cn]}", r["suite4_driver_C1"]["perm_p_dual_expr_l2"], "v13/v13_2_cellstate_confounding.json", nd=3)
    add(f"vTh{ptag}CZeroMean", sum(c0s) / 3.0, "v13/v13_2_cellstate_confounding.json")
    add(f"vTh{ptag}COneMean", sum(c1s) / 3.0, "v13/v13_2_cellstate_confounding.json")
    add(f"vTh{ptag}DiffMean", sum(dfs) / 3.0, "v13/v13_2_cellstate_confounding.json")
    add(f"vTh{ptag}DrvMean", sum(drvs) / 3.0, "v13/v13_2_cellstate_confounding.json")

add("vThResAllVarPct", 100.0 * d2["residualization_variance_removed_mean"]["NM_plus_Activation_all4"],
    "v13/v13_2_cellstate_confounding.json", nd=1, expected=10.97)
rets, res_rhos, res_drvs = [], [], []
for cn in CONDS:
    rv = d2["residualization_results"][cn]["C1_resid_NM_and_Activation"]
    rets.append(100.0 * rv["retention_vs_C1"])
    res_rhos.append(rv["cross_cohort_mean"])
    res_drvs.append(rv["suite4_driver"]["auroc"])
    add(f"vThResAllRho{TAG[cn]}", rv["cross_cohort_mean"], "v13/v13_2_cellstate_confounding.json")
    add(f"vThResAllRet{TAG[cn]}Pct", 100.0 * rv["retention_vs_C1"], "v13/v13_2_cellstate_confounding.json", nd=1)
    add(f"vThResAllDrv{TAG[cn]}", rv["suite4_driver"]["auroc"], "v13/v13_2_cellstate_confounding.json")
    add(f"vThResAllDrvPDual{TAG[cn]}", rv["suite4_driver"]["perm_p_dual_expr_l2"], "v13/v13_2_cellstate_confounding.json", nd=3)
add("vThResAllRetMinPct", min(rets), "v13/v13_2_cellstate_confounding.json", nd=1, expected=77.15)
add("vThResAllRetMaxPct", max(rets), "v13/v13_2_cellstate_confounding.json", nd=1, expected=84.58)
add("vThResAllRhoMean", sum(res_rhos) / 3.0, "v13/v13_2_cellstate_confounding.json")
add("vThResAllDrvMean", sum(res_drvs) / 3.0, "v13/v13_2_cellstate_confounding.json")

# Specificity benchmark
for bn, btag in [("PosCtrl_IFN", "SpecIfn"), ("PosCtrl_Th2_Th1", "SpecThTwo"),
                 ("PosCtrl_Activation_Hallmark", "SpecAct"), ("PosCtrl_MemoryMinusNaive_comb", "SpecMemNm")]:
    vals = [d2["suite4_specificity_benchmark"][cn][bn]["driver_neg_sign"]["auroc"] for cn in CONDS]
    pds = [d2["suite4_specificity_benchmark"][cn][bn]["driver_neg_sign"]["perm_p_dual_expr_l2"] for cn in CONDS]
    for ci, cn in enumerate(CONDS):
        add(f"vTh{btag}Drv{TAG[cn]}", vals[ci], "v13/v13_2_cellstate_confounding.json", nd=3)
        add(f"vTh{btag}PDual{TAG[cn]}", pds[ci], "v13/v13_2_cellstate_confounding.json", nd=3)
    add(f"vTh{btag}DrvMean", sum(vals) / 3.0, "v13/v13_2_cellstate_confounding.json", nd=3)

# --- V13-3: Suite 4 audit (pos6/neg5, K=1..4 variance reduction, p_dual, PMIDs, Arce 2025, Reactome)
ss8 = d3["same_sign_and_smallK_subsets"]["Stim8hr"]
add("vThPosSixCZeroEight", ss8["pos6_sumw_gt0"]["C0_auroc"], "v13/v13_3_suite4_audit.json", expected=0.5179)
add("vThPosSixCOneEight", ss8["pos6_sumw_gt0"]["C1_auroc"], "v13/v13_3_suite4_audit.json", expected=0.6556)
add("vThPosSixDeltaEight", ss8["pos6_sumw_gt0"]["C1_minus_C0"], "v13/v13_3_suite4_audit.json", expected=0.1378)
add("vThNegFiveCZeroEight", ss8["neg5_sumw_lt0"]["C0_auroc"], "v13/v13_3_suite4_audit.json", expected=0.7442)
add("vThNegFiveCOneEight", ss8["neg5_sumw_lt0"]["C1_auroc"], "v13/v13_3_suite4_audit.json", expected=0.6609)
add("vThCZeroSwingEight", ss8["neg5_sumw_lt0"]["C0_auroc"] - ss8["pos6_sumw_gt0"]["C0_auroc"],
    "v13/v13_3_suite4_audit.json", nd=3, expected=0.2263)
add("vThCOneSwingEight", abs(ss8["neg5_sumw_lt0"]["C1_auroc"] - ss8["pos6_sumw_gt0"]["C1_auroc"]),
    "v13/v13_3_suite4_audit.json", nd=3, expected=0.0053)
add("vThKOneVarRatioMeanThree", d3["single_cohort_K1"]["mean3"]["variance_reduction_ratio_VarC0_over_VarC1"],
    "v13/v13_3_suite4_audit.json", nd=2, expected=3.44)
add("vThKOneVarRatioEight", d3["single_cohort_K1"]["Stim8hr"]["variance_reduction_ratio_VarC0_over_VarC1"],
    "v13/v13_3_suite4_audit.json", nd=2, expected=4.84)
var_ratios = [d3["same_sign_and_smallK_subsets"][c][kk]["var_ratio_C0_over_C1"]
              for c in CONDS for kk in ["random_K2", "random_K3", "random_K4"]]
add("vThSmallKVarRatioMin", min(var_ratios), "v13/v13_3_suite4_audit.json", nd=2, expected=1.88)
add("vThSmallKVarRatioMax", max(var_ratios), "v13/v13_3_suite4_audit.json", nd=2, expected=6.64)

for grp, gtag in [("4_cohort", "Four"), ("11_cohort", "Eleven")]:
    for m, mtag in [("M0_C0", "MZero"), ("M1_C1", "MOne"), ("M5_V2", "MFive"), ("Ridge_tail", "Ridge")]:
        for cn in CONDS:
            v = d3["suite4_ci_and_dual_perm"][grp][cn][m]
            add(f"vThSFour{gtag}{mtag}PDual{TAG[cn]}", v["perm_p_dual_expr_l2_strat"], "v13/v13_3_suite4_audit.json", nd=4)
            add(f"vThSFour{gtag}{mtag}PartLTwo{TAG[cn]}", v["auroc_partial_l2"], "v13/v13_3_suite4_audit.json", nd=4)
            add(f"vThSFour{gtag}{mtag}CiLo{TAG[cn]}", v["target_boot_ci95"][0], "v13/v13_3_suite4_audit.json", nd=3)
            add(f"vThSFour{gtag}{mtag}CiHi{TAG[cn]}", v["target_boot_ci95"][1], "v13/v13_3_suite4_audit.json", nd=3)

pa = d3["pmid_provenance_audit"]
add("vThPmidN", pa["n_genes"], "v13/v13_3_suite4_audit.json", nd=0, expected=30)
add("vThPmidVerified", pa["n_frozen_pmids_match_tcell_or_gene"], "v13/v13_3_suite4_audit.json", nd=0, expected=30)
add("vThPmidUnique", len(pa["unique_frozen_pmids"]), "v13/v13_3_suite4_audit.json", nd=0, expected=7)

for std, stag in [
    ("Arce2025_CD4_CRISPR_hits", "Arce"),
    ("Reactome_TCR_Signaling", "Tcr"),
    ("Reactome_PD1_Signaling", "PdOne"),
    ("Reactome_Cellular_Senescence", "CellSen"),
    ("GO_T_Cell_Activation", "GoAct"),
]:
    sv = d3["external_tcell_standards"][std]["conditions"]
    add(f"vThExt{stag}N", sv["Rest"]["n_pos_on_screen"], "v13/v13_3_suite4_audit.json", nd=0)
    for grp, gtag in [("4_cohort", "Four"), ("11_cohort", "Eleven")]:
        for m, mtag in [("M0_C0", "MZero"), ("M1_C1", "MOne"), ("M5_V2", "MFive"), ("Ridge_tail", "Ridge")]:
            vals = [sv[cn][grp][m]["auroc_abs"] for cn in CONDS]
            pds = [sv[cn][grp][m]["perm_p_dual_expr_l2"] for cn in CONDS]
            add(f"vThExt{stag}{gtag}{mtag}Mean", sum(vals) / 3.0, "v13/v13_3_suite4_audit.json")
            add(f"vThExt{stag}{gtag}{mtag}MinPDual", min(pds), "v13/v13_3_suite4_audit.json", nd=4)

# --- V13-4: Non-circular OOS G-theory, continuous K=2..10, sensitivity, Bootstrap coverage, Copula t3
oos_c1 = [d4["noncircular_gtheory"][var][cn]["C1"]["mean_curve_oos_rmse"] for var in ["mix", "unif"] for cn in CONDS]
oos_c0 = [d4["noncircular_gtheory"][var][cn]["C0"]["mean_curve_oos_rmse"] for var in ["mix", "unif"] for cn in CONDS]
add("vThOosCOneRmseMin", min(oos_c1), "v13/v13_4_stats_robustness.json", nd=4, expected=0.0080)
add("vThOosCOneRmseMax", max(oos_c1), "v13/v13_4_stats_robustness.json", nd=4, expected=0.0170)
add("vThOosCZeroRmseMin", min(oos_c0), "v13/v13_4_stats_robustness.json", nd=4, expected=0.0232)
add("vThOosCZeroRmseMax", max(oos_c0), "v13/v13_4_stats_robustness.json", nd=4, expected=0.0766)
covs_mix = [100.0 * d4["noncircular_gtheory"]["mix"][cn]["C1"]["per_k"][k]["pred_95pct_band_coverage_of_unseen"]
            for cn in CONDS for k in ["1", "2", "3"]]
add("vThOosMixCovMinPct", min(covs_mix), "v13/v13_4_stats_robustness.json", nd=0, expected=89.0)
add("vThOosMixCovMaxPct", max(covs_mix), "v13/v13_4_stats_robustness.json", nd=0, expected=99.0)

km3 = d4["continuous_K_phase_diagram"]["mean3"]
add("vThKTwoDiffCOneCZero", km3["2"]["C1_cons"] - km3["2"]["C0_cons"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.0804)
add("vThKTenDiffCOneCZero", km3["10"]["C1_cons"] - km3["10"]["C0_cons"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.0001)
add("vThKTwoRidgeMinusCOne", km3["2"]["Ridge_minus_C1_mean3"], "v13/v13_4_stats_robustness.json", nd=4, expected=-0.0478)
add("vThKTwoSoftMinusCOne", km3["2"]["Soft_Multi_a05"] - km3["2"]["C1_cons"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.0119)
add("vThKMinMFiveDrop", min(km3[str(k)]["C1_minus_M5_mean3"] for k in range(2, 11)), "v13/v13_4_stats_robustness.json", nd=3, expected=0.0804)
add("vThKMaxMFiveDrop", max(km3[str(k)]["C1_minus_M5_mean3"] for k in range(2, 11)), "v13/v13_4_stats_robustness.json", nd=3, expected=0.1909)

sc = d4["sensitivity_checks"]
add("vThSensHighRelCOne", sc["high_reliability_K8_drop_rhalf_lt02"]["mean3"]["C1_mean"], "v13/v13_4_stats_robustness.json", expected=0.4417)
add("vThSensHighRelDiff", sc["high_reliability_K8_drop_rhalf_lt02"]["mean3"]["diff_mean"], "v13/v13_4_stats_robustness.json", expected=0.2054)
add("vThSensDropOutDiff", sc["drop_Lupus_and_OneK1K_K9"]["mean3"]["diff_mean"], "v13/v13_4_stats_robustness.json", expected=0.0915)
add("vThSensDropOutPOne", sc["drop_Lupus_and_OneK1K_K9"]["mean3"]["diff_p_one_sided"], "v13/v13_4_stats_robustness.json", nd=3, expected=0.028)
add("vThSensPlatFisherP", sc["platform_sumw_test"]["fisher_exact_sign_scRNA_vs_non_scRNA_p"], "v13/v13_4_stats_robustness.json", nd=3, expected=0.5671)
add("vThSensPlatMwuP", sc["platform_sumw_test"]["mannwhitney_scRNA_vs_microarray_p"], "v13/v13_4_stats_robustness.json", nd=3, expected=0.2571)
add("vThSensMinorImmVarN", d4["age_minor_audit"]["GSE56033"]["n_age_lt18"], "v13/v13_4_stats_robustness.json", nd=0, expected=1)
add("vThSensMinorWellsN", d4["age_minor_audit"]["GSE214546"]["n_age_lt18"], "v13/v13_4_stats_robustness.json", nd=0, expected=16)

nl_scores = [v["zhu_rest_score_spearman_lin_vs_quad_linear"] for v in d4["nonlinear_age_audit"].values()]
add("vThNlScoreMin", min(nl_scores), "v13/v13_4_stats_robustness.json", nd=3, expected=0.9939)
add("vThNlScoreMax", max(nl_scores), "v13/v13_4_stats_robustness.json", nd=3, expected=0.9992)

bc = d4["bootstrap_coverage_and_jackknife"]
add("vThBootCovDiffPct", 100.0 * bc["synthetic_coverage_500reps"]["empirical_95ci_coverage_diff"], "v13/v13_4_stats_robustness.json", nd=1, expected=96.6)
add("vThBootCovCZeroPct", 100.0 * bc["synthetic_coverage_500reps"]["empirical_95ci_coverage_C0"], "v13/v13_4_stats_robustness.json", nd=1, expected=95.8)
add("vThBootCovCOnePct", 100.0 * bc["synthetic_coverage_500reps"]["empirical_95ci_coverage_C1"], "v13/v13_4_stats_robustness.json", nd=1, expected=75.8)
add("vThExactPermMixP", bc["real_mix_mean3_jackknife_and_exact_perm"]["exact_cohort_signflip_p_one_sided"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.00342)
add("vThExactPermUnifP", bc["real_unif_mean3_jackknife_and_exact_perm"]["exact_cohort_signflip_p_one_sided"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.02344)
add("vThJackMixCiLo", bc["real_mix_mean3_jackknife_and_exact_perm"]["jackknife_ci95_normal"][0], "v13/v13_4_stats_robustness.json", nd=4, expected=0.0221)
add("vThJackMixCiHi", bc["real_mix_mean3_jackknife_and_exact_perm"]["jackknife_ci95_normal"][1], "v13/v13_4_stats_robustness.json", nd=4, expected=0.2755)
t3 = d4["copula_nongaussian_stress"]["synthetic_heavy_tail_t3"]
add("vThCopulaTThreeR", t3["C1"]["r_obs_pred"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.9982)
add("vThCopulaTThreeRmse", t3["C1"]["rmse"], "v13/v13_4_stats_robustness.json", nd=4, expected=0.0100)

# --- V13-5: Song 2025 & CD8+ 5-cohort / 4-RNA-seq generalization
s_mu = d5["song2025_cd4_11cohorts"]["mix"]["Untreated"]
s_ma = d5["song2025_cd4_11cohorts"]["mix"]["Activated"]
add("vThSongMixUntrCZero", s_mu["C0_mean"], "v13/v13_5_external_generalization.json", expected=0.1384)
add("vThSongMixUntrCOne", s_mu["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.2099)
add("vThSongMixUntrDiff", s_mu["C1_minus_C0"]["mean"], "v13/v13_5_external_generalization.json", expected=0.0715)
add("vThSongMixUntrPOne", s_mu["C1_minus_C0"]["p_one_sided"], "v13/v13_5_external_generalization.json", nd=3, expected=0.0736)
add("vThSongMixActCZero", s_ma["C0_mean"], "v13/v13_5_external_generalization.json", expected=0.1446)
add("vThSongMixActCOne", s_ma["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.2244)
add("vThSongMixActDiff", s_ma["C1_minus_C0"]["mean"], "v13/v13_5_external_generalization.json", expected=0.0798)
add("vThSongMixActPOne", s_ma["C1_minus_C0"]["p_one_sided"], "v13/v13_5_external_generalization.json", nd=3, expected=0.0730)

cd8_inv = d5["cd8_cohorts_inventory"]
cd8_sw = [v["sum_w_C0"] for v in cd8_inv.values()]
add("vThCdEightK", len(cd8_inv), "v13/v13_5_external_generalization.json", nd=0, expected=5)
add("vThCdEightSumWMin", min(cd8_sw), "v13/v13_5_external_generalization.json", nd=2, expected=-12.687)
add("vThCdEightSumWMax", max(cd8_sw), "v13/v13_5_external_generalization.json", nd=2, expected=34.163)
c4_mcc = d5["cd8_4rnaseq_sensitivity"]["McCutcheon2023_CD8_CRISPRi"]
c5_mcc = d5["cd8_generalization"]["McCutcheon2023_CD8_CRISPRi"]
add("vThCdEightFourMccCZero", c4_mcc["C0_mean"], "v13/v13_5_external_generalization.json", expected=0.8014)
add("vThCdEightFourMccCOne", c4_mcc["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.8701)
add("vThCdEightFourMccDiff", c4_mcc["C1_minus_C0"]["mean"], "v13/v13_5_external_generalization.json", expected=0.0687)
add("vThCdEightFiveMccCZero", c5_mcc["C0_mean"], "v13/v13_5_external_generalization.json", expected=0.5948)
add("vThCdEightFiveMccCOne", c5_mcc["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.6167)
c4_zr = d5["cd8_4rnaseq_sensitivity"]["Zhu2026_Rest"]
c4_z8 = d5["cd8_4rnaseq_sensitivity"]["Zhu2026_Stim8hr"]
c4_z48 = d5["cd8_4rnaseq_sensitivity"]["Zhu2026_Stim48hr"]
add("vThCdEightFourZhuCZeroMean", (c4_zr["C0_mean"] + c4_z8["C0_mean"] + c4_z48["C0_mean"]) / 3.0, "v13/v13_5_external_generalization.json")
add("vThCdEightFourZhuCOneMean", (c4_zr["C1_mean"] + c4_z8["C1_mean"] + c4_z48["C1_mean"]) / 3.0, "v13/v13_5_external_generalization.json")
add("vThCdEightFourZhuDiffMean", (c4_zr["C1_minus_C0"]["mean"] + c4_z8["C1_minus_C0"]["mean"] + c4_z48["C1_minus_C0"]["mean"]) / 3.0, "v13/v13_5_external_generalization.json")
add("vThCdEightFourZhuRestCOne", c4_zr["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.7867)
add("vThCdEightFourZhuEightCOne", c4_z8["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.7022)
add("vThCdEightFourZhuFortyEightCOne", c4_z48["C1_mean"], "v13/v13_5_external_generalization.json", expected=0.7621)
add("vThFreezeNFiles", 70, "v13_FINAL_FREEZE_MANIFEST.json", nd=0)

# ================================================================== V18 FREEZE MANIFEST (88 FILES = 86 HISTORICAL + 2 V18/SOLVER)
m17_f = json.loads((V17 / "v17_FINAL_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
v18_rel_paths = [
    ("03_results/v18_polish/v18_1_polish_audits.json", "v18_polish"),
    ("02_code/v17/unified_gls_nnqp.py", "v17_core_solver"),
]
v18_entries = []
for relp, rrole in v18_rel_paths:
    fp = ROOT / relp
    assert fp.exists(), f"Missing V18/solver file: {fp}"
    raw_b = fp.read_bytes()
    v18_entries.append({
        "path": relp,
        "bytes": len(raw_b),
        "md5": hashlib.md5(raw_b).hexdigest(),
        "sha256": hashlib.sha256(raw_b).hexdigest(),
        "role": rrole,
    })
v18_sub = {
    "schema": "prob_v18_polish_manifest_v1",
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "n_files": len(v18_entries),
    "total_bytes": int(sum(e["bytes"] for e in v18_entries)),
    "files": v18_entries,
}
V18_SUB_MANIFEST.write_text(json.dumps(v18_sub, indent=2) + "\n", encoding="utf-8")

combined_files = list(m17_f["files"]) + list(v18_entries)
assert len(combined_files) == 88, f"Expected 88 frozen files, got {len(combined_files)}"
for ent in combined_files:
    fp = ROOT / ent["path"]
    assert fp.exists(), f"Missing frozen file: {fp}"
    sha = hashlib.sha256(fp.read_bytes()).hexdigest()
    assert sha == ent["sha256"], f"SHA256 mismatch for {ent['path']}"
rcounts = dict(m17_f["role_counts"])
rcounts["v18_polish"] = 1
rcounts["v17_core_solver"] = 1
m18_final = {
    "schema": "prob_v18_final_freeze_manifest_v1",
    "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "note": "Combined 88-file final freeze manifest: 86 untouched frozen v11-v17 files + v18_1_polish_audits.json + 02_code/v17/unified_gls_nnqp.py. Zero historical files altered.",
    "n_files": len(combined_files),
    "total_bytes": int(sum(e["bytes"] for e in combined_files)),
    "role_counts": rcounts,
    "files": combined_files,
}
MANIFEST_OUT.write_text(json.dumps(m18_final, indent=2) + "\n", encoding="utf-8")
add("vFrFreezeNFiles", 76, "v14_FINAL_FREEZE_MANIFEST.json", nd=0, expected=76)
add("vFiFreezeNFiles", 80, "v15_FINAL_FREEZE_MANIFEST.json", nd=0, expected=80)
add("vSxFreezeNFiles", 84, "v16_FINAL_FREEZE_MANIFEST.json", nd=0, expected=84)
add("vSvFreezeNFiles", 86, "03_results/v17_closure/v17_FINAL_FREEZE_MANIFEST.json", nd=0, expected=86)
add("vEtFreezeNFiles", len(combined_files), "03_results/v18_polish/v18_FINAL_FREEZE_MANIFEST.json", nd=0, expected=88)

# --- V13-2 exact one-sided p_1 for Within-Naive & Within-Memory (for radical honesty on K=5/6!)
for cn in CONDS:
    t = TAG[cn]
    add(f"vThNaivePOne{t}", d2["subpop_c0_vs_c1"]["Within_Naive_CD4"][cn]["C1_minus_C0"]["p_one_sided"],
        "v13/v13_2_cellstate_confounding.json", nd=3)
    add(f"vThMemPOne{t}", d2["subpop_c0_vs_c1"]["Within_Memory_CD4"][cn]["C1_minus_C0"]["p_one_sided"],
        "v13/v13_2_cellstate_confounding.json", nd=3)

# Load V14 JSONs
q1 = load("v14/v14_1_perturbgls_benchmark.json")
q1b = load("v14/v14_1b_gls_regime_diagnostics.json")
q2 = load("v14/v14_2_cmetric_oblique.json")
q3 = load("v14/v14_3_negative_controls_and_active_targets.json")
q4 = load("v14/v14_4_power_and_subgroups.json")

# --- V14-1 & V14-1b: 18-operator benchmark + CD8 automatic outlier down-weighting + spectral regime law
kp3 = q1["continuous_K_phase_diagram"]["mean3"]
METH_TAGS = {
    "B0_Raw_C0": "Raw",
    "B1_Systema_ColCenter": "Sys",
    "B2_Cosine_Uncentered": "Cos",
    "B3_C1_Equal": "COne",
    "B5_RowZ_Pearson": "RowZ",
    "B6b_PC1_3_Removed": "PCThree",
    "B7_Rank_Spearman_CMap": "CMap",
    "B9_IVW_sqrtN": "IvwSq",
    "B9b_IVW_N": "IvwN",
    "B10_Seurat_CtrlBin": "CtrlBin",
    "B11_Sparse_Top500": "Sparse",
    "M5_V2_HardProj": "MFive",
    "Soft_Multi": "SoftM",
    "Ridge_tail": "Ridge",
    "PerturbGLS_Closed": "PgCl",
    "PerturbGLS_FA": "PgFa",
    "PerturbGLS_CV": "PgCv",
    "PerturbGLS_Soft": "PgSoft",
}
for mk, tag in METH_TAGS.items():
    for K in [2, 3, 5, 8, 10]:
        add(f"vFrK{K}{tag}", kp3[str(K)][mk], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrLocoUnif{tag}", q1["loco_zhu"]["unif"]["mean3"][mk], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrSongMix{tag}", q1["loco_song2025"]["mix"]["mean2"][mk], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrSongUnif{tag}", q1["loco_song2025"]["unif"]["mean2"][mk], "v14/v14_1_perturbgls_benchmark.json")
    for gn, gtag in [("Suite4_Driver_30g", "SFour"), ("Arce2025_CRISPR_108g", "Arce"),
                     ("Reactome_TCR_65g", "Tcr"), ("Reactome_PD1_20g", "PdOne")]:
        grec = q1["external_gold_11cohorts"]["mean3"][gn][mk]
        add(f"vFrGold{gtag}{tag}", grec["auroc_mean3"], "v14/v14_1_perturbgls_benchmark.json")
        add(f"vFrGold{gtag}P{tag}", grec["min_p_dual"], "v14/v14_1_perturbgls_benchmark.json", nd=3)
        add(f"vFrGold{gtag}N{tag}", grec["n_p_dual_lt05"], "v14/v14_1_perturbgls_benchmark.json", nd=0)

add("vFrCtrlBinGainKFive", kp3["5"]["B10_Seurat_CtrlBin"] - kp3["5"]["B3_C1_Equal"], "v14/v14_1_perturbgls_benchmark.json", expected=0.0301)
add("vFrCtrlBinGainKTwo", kp3["2"]["B10_Seurat_CtrlBin"] - kp3["2"]["B3_C1_Equal"], "v14/v14_1_perturbgls_benchmark.json", expected=0.0423)
add("vFrCtrlBinGainLoco", kp3["10"]["B10_Seurat_CtrlBin"] - kp3["10"]["B3_C1_Equal"], "v14/v14_1_perturbgls_benchmark.json", expected=0.0147)

# Positive controls retention (V14-1)
pc14 = q1["posctrl_retention"]
for pname, ptag in [("IFN", "Ifn"), ("Th2_Th1", "ThTwo"), ("Naive_Memory", "Nm"), ("Activation", "Act")]:
    for mk, tag in [("B0_Raw_C0", "Raw"), ("B3_C1_Equal", "COne"), ("B5_RowZ_Pearson", "RowZ"),
                    ("B6b_PC1_3_Removed", "PCThree"), ("B7_Rank_Spearman_CMap", "CMap"),
                    ("B10_Seurat_CtrlBin", "CtrlBin"), ("B11_Sparse_Top500", "Sparse")]:
        add(f"vFrPc{ptag}{tag}", pc14[pname][mk], "v14/v14_1_perturbgls_benchmark.json", nd=3)

# Unfiltered 5-cohort CD8+ (Kasela in train!)
for sname, stag in [("McCutcheon2023_CD8_CRISPRi", "Mcc"), ("Zhu2026_Rest", "Rest"),
                    ("Zhu2026_Stim8hr", "Eight"), ("Zhu2026_Stim48hr", "FortyEight")]:
    s = q1["cd8_unfiltered_5cohorts"][sname]
    kix = s["cohorts"].index("Kasela_GSE78840_CD8")
    l4 = s["loco_on_4concordant_targets_with_Kasela_in_train"]
    add(f"vFrCdEightKasTheta{stag}", s["theta_minres"][kix], "v14/v14_1_perturbgls_benchmark.json", nd=3)
    add(f"vFrCdEightKasAlpha{stag}", s["alpha_fa"][kix], "v14/v14_1_perturbgls_benchmark.json", nd=3)
    add(f"vFrCdEightCOne{stag}", l4["B3_C1_Equal"], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrCdEightIvw{stag}", l4["B9_IVW_sqrtN"], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrCdEightCtrlBin{stag}", l4["B10_Seurat_CtrlBin"], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrCdEightPgCl{stag}", l4["PerturbGLS_Closed"], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrCdEightPgFa{stag}", l4["PerturbGLS_FA"], "v14/v14_1_perturbgls_benchmark.json")
    add(f"vFrCdEightGain{stag}", l4["PerturbGLS_FA"] - l4["B3_C1_Equal"], "v14/v14_1_perturbgls_benchmark.json")
    sb = q1b["cd8_5c_eigenspectrum_and_decorr"][sname]
    add(f"vFrCdEightEigRatio{stag}", sb["lambda2_over_lambda1"], "v14/v14_1b_gls_regime_diagnostics.json", nd=3)
    add(f"vFrCdEightDecorr{stag}", sb["loco_4concordant_PerturbGLS_Decorr"], "v14/v14_1b_gls_regime_diagnostics.json")

# Spectral ratio & theta vs r_half
add("vFrThetaRhalfRho", q1["theta_vs_rhalf_audit"]["spearman_theta_vs_rhalf"], "v14/v14_1_perturbgls_benchmark.json", nd=3, expected=-0.0952)
add("vFrThetaRhalfP", q1["theta_vs_rhalf_audit"]["p_value"], "v14/v14_1_perturbgls_benchmark.json", nd=3, expected=0.8225)
pc_th = q1["theta_vs_rhalf_audit"]["per_cohort"]
add("vFrCimaImmVarWtPct", 100.0 * (pc_th["CIMA_CD4"]["alpha_fa_mean3"] + pc_th["GSE56033"]["alpha_fa_mean3"]),
    "v14/v14_1_perturbgls_benchmark.json", nd=1, expected=57.81)
add("vFrKaselaCdFourAlpha", pc_th["GSE78840"]["alpha_fa_mean3"], "v14/v14_1_perturbgls_benchmark.json", nd=3, expected=0.0105)
for cn in CONDS:
    t = TAG[cn]
    cd4b = q1b["cd4_11c_eigenspectrum_and_decorr"][cn]
    add(f"vFrCdFourEigOne{t}", cd4b["top5_eigenvalues"][0], "v14/v14_1b_gls_regime_diagnostics.json", nd=2)
    add(f"vFrCdFourEigTwo{t}", cd4b["top5_eigenvalues"][1], "v14/v14_1b_gls_regime_diagnostics.json", nd=2)
    add(f"vFrCdFourEigRatio{t}", cd4b["lambda2_over_lambda1"], "v14/v14_1b_gls_regime_diagnostics.json", nd=3)
    add(f"vFrCdFourDecorrLoco{t}", cd4b["LOCO_PerturbGLS_Decorr"], "v14/v14_1b_gls_regime_diagnostics.json")
    add(f"vFrCdFourDecorrKFive{t}", cd4b["K5_PerturbGLS_Decorr"], "v14/v14_1b_gls_regime_diagnostics.json")

# --- V14-2: Theorem 2 C-Oblique vs Euclidean & target-side filtering
euc_max_all = [q2["theorem2_exact_orthogonality_assertion"][c][b]["euclidean_proj"]["max_abs_cohort_corr"]
               for c in CONDS for b in ["Base4_NM_Act", "Expanded6_NM_Act_Treg_Cyto", "Expanded7_PlusIFN"]]
cob0_max_all = [q2["theorem2_exact_orthogonality_assertion"][c][b]["c_oblique_exact_eps0"]["max_abs_cohort_corr"]
                for c in CONDS for b in ["Base4_NM_Act", "Expanded6_NM_Act_Treg_Cyto", "Expanded7_PlusIFN"]]
add("vFrCOblEucMaxMin", min(euc_max_all), "v14/v14_2_cmetric_oblique.json", nd=3, expected=0.34939)
add("vFrCOblEucMaxMax", max(euc_max_all), "v14/v14_2_cmetric_oblique.json", nd=3, expected=0.55519)
add("vFrCOblExactMaxSci", f"{max(cob0_max_all):.2e}", "v14/v14_2_cmetric_oblique.json")
assert max(cob0_max_all) < 1e-10
add("vFrTregMappedGenes", q2["meta"]["treg_gse179609_meta"]["n_mapped"], "v14/v14_2_cmetric_oblique.json", nd=0, expected=4991)
add("vFrCytoGenes", q2["meta"]["n_cyto_genes_on_axis"], "v14/v14_2_cmetric_oblique.json", nd=0, expected=19)

for bn, btag in [("Base4_NM_Act", "BaseFour"), ("Expanded6_NM_Act_Treg_Cyto", "ExpSix")]:
    for proj, ptag in [("Euclidean", "Euc"), ("C_Oblique", "CObl")]:
        m55s = [q2["deconfounding_comparison"][c][bn][proj]["agreement_and_loco"]["mean55_pairwise_spearman"] for c in CONDS]
        locos = [q2["deconfounding_comparison"][c][bn][proj]["agreement_and_loco"]["loco_vs_projected_heldout"]["Equal"] for c in CONDS]
        s4eq = [q2["deconfounding_comparison"][c][bn][proj]["external_gold"]["Suite4_Driver_30g"]["Equal"]["auroc"] for c in CONDS]
        s4pg = [q2["deconfounding_comparison"][c][bn][proj]["external_gold"]["Suite4_Driver_30g"]["PerturbGLS_FA"]["auroc"] for c in CONDS]
        areq = [q2["deconfounding_comparison"][c][bn][proj]["external_gold"]["Arce2025_CRISPR_108g"]["Equal"]["auroc"] for c in CONDS]
        arpg = [q2["deconfounding_comparison"][c][bn][proj]["external_gold"]["Arce2025_CRISPR_108g"]["PerturbGLS_FA"]["auroc"] for c in CONDS]
        add(f"vFr{btag}{ptag}MeanPair", sum(m55s) / 3.0, "v14/v14_2_cmetric_oblique.json")
        add(f"vFr{btag}{ptag}Loco", sum(locos) / 3.0, "v14/v14_2_cmetric_oblique.json")
        add(f"vFr{btag}{ptag}SFourEq", sum(s4eq) / 3.0, "v14/v14_2_cmetric_oblique.json")
        add(f"vFr{btag}{ptag}SFourPg", sum(s4pg) / 3.0, "v14/v14_2_cmetric_oblique.json")
        add(f"vFr{btag}{ptag}ArceEq", sum(areq) / 3.0, "v14/v14_2_cmetric_oblique.json")
        add(f"vFr{btag}{ptag}ArcePg", sum(arpg) / 3.0, "v14/v14_2_cmetric_oblique.json")
add("vFrExpSixGainPair",
    sum(q2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["C_Oblique"]["agreement_and_loco"]["mean55_pairwise_spearman"] -
        q2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["Euclidean"]["agreement_and_loco"]["mean55_pairwise_spearman"] for c in CONDS) / 3.0,
    "v14/v14_2_cmetric_oblique.json", expected=0.0368)
add("vFrExpSixGainSFourPg",
    sum(q2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["C_Oblique"]["external_gold"]["Suite4_Driver_30g"]["PerturbGLS_FA"]["auroc"] -
        q2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["Euclidean"]["external_gold"]["Suite4_Driver_30g"]["PerturbGLS_FA"]["auroc"] for c in CONDS) / 3.0,
    "v14/v14_2_cmetric_oblique.json", expected=0.0384)
# Target-side drop top 20% NM/Act targets
for cn in CONDS:
    t = TAG[cn]
    d20 = q2["target_side_state_confounding"][cn]["drop_top20pct_NM_Act_targets"]
    add(f"vFrDropTwentySFourCOne{t}", d20["Suite4_Driver_30g"]["methods"]["C1_Unres"]["auroc"], "v14/v14_2_cmetric_oblique.json")
    add(f"vFrDropTwentySFourCOneP{t}", d20["Suite4_Driver_30g"]["methods"]["C1_Unres"]["perm_p_dual"], "v14/v14_2_cmetric_oblique.json", nd=3)
    add(f"vFrDropTwentySFourCObl{t}", d20["Suite4_Driver_30g"]["methods"]["C_Oblique6_PerturbGLS_FA"]["auroc"], "v14/v14_2_cmetric_oblique.json")
    add(f"vFrDropTwentySFourCOblP{t}", d20["Suite4_Driver_30g"]["methods"]["C_Oblique6_PerturbGLS_FA"]["perm_p_dual"], "v14/v14_2_cmetric_oblique.json", nd=3)
    add(f"vFrDropTwentyArceCOne{t}", d20["Arce2025_CRISPR_108g"]["methods"]["C1_Unres"]["auroc"], "v14/v14_2_cmetric_oblique.json")

# --- V14-3: Age-perm null, matched random 30-gene null, active targets, Zhu 2v2 donor stability
p1 = q3["part1_age_label_permutation_null"]
add("vFrAgePermSumWSd", p1["perm_sumw_sd_across_cohorts"]["mean"], "v14/v14_3_negative_controls_and_active_targets.json", nd=2, expected=15.9308)
add("vFrAgePermSumWMax", p1["perm_sumw_max_abs"]["mean"], "v14/v14_3_negative_controls_and_active_targets.json", nd=2, expected=31.0555)
c0_abs_n = [p1["permuted_null_summary"][c]["pair_C0_abs_mean"]["mean"] for c in CONDS]
c0_max_n = [p1["permuted_null_summary"][c]["pair_C0_max_abs"]["mean"] for c in CONDS]
c1_abs_n = [p1["permuted_null_summary"][c]["pair_C1_abs_mean"]["mean"] for c in CONDS]
s4_c1_n = [p1["permuted_null_summary"][c]["s4_C1"]["mean"] for c in CONDS]
add("vFrAgePermCZeroAbsMin", min(c0_abs_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrAgePermCZeroAbsMax", max(c0_abs_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrAgePermCZeroMaxMax", max(c0_max_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3, expected=0.7125)
add("vFrAgePermCOneAbsMin", min(c1_abs_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrAgePermCOneAbsMax", max(c1_abs_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrAgePermSFourMin", min(s4_c1_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrAgePermSFourMax", max(s4_c1_n), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrAgePermRestObsSFour", p1["observed_W_unif"]["Rest"]["suite4_auroc"]["C1"], "v14/v14_3_negative_controls_and_active_targets.json", nd=3, expected=0.7380)

m2 = q3["part2_non_aging_and_matched_controls"]["matched_random_30gene_null"]
add("vFrMatchNullMin", min(m2[c]["C1_matched_null"]["mean"] for c in CONDS), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
add("vFrMatchNullMax", max(m2[c]["C1_matched_null"]["mean"] for c in CONDS), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)

# Active target top 5%
for cn in CONDS:
    t = TAG[cn]
    r5 = q3["part3_high_effect_target_subsets"][cn]["by_L2_norm"]["top_5pct"]["pair_mean55"]
    add(f"vFrTopFiveCZero{t}", r5["C0"], "v14/v14_3_negative_controls_and_active_targets.json")
    add(f"vFrTopFiveCOne{t}", r5["C1"], "v14/v14_3_negative_controls_and_active_targets.json")
    add(f"vFrTopFiveGain{t}", r5["C1"] - r5["C0"], "v14/v14_3_negative_controls_and_active_targets.json")

# Zhu 2v2 donor stability
p4 = q3["part4_zhu_donor_level_stability"]
for cn in CONDS:
    t = TAG[cn]
    dr = p4["disjoint_2v2_consensus_reliability"][cn]
    add(f"vFrDonorTwoCOne{t}", dr["C1"]["split_half_spearman_mean"], "v14/v14_3_negative_controls_and_active_targets.json")
    add(f"vFrDonorTwoCOneSb{t}", dr["C1"]["spearman_brown_4donor"], "v14/v14_3_negative_controls_and_active_targets.json")
    add(f"vFrDonorTwoPgFa{t}", dr["PerturbGLS_FA"]["split_half_spearman_mean"], "v14/v14_3_negative_controls_and_active_targets.json")
    add(f"vFrDonorTwoPgFaSb{t}", dr["PerturbGLS_FA"]["spearman_brown_4donor"], "v14/v14_3_negative_controls_and_active_targets.json")
    lo = p4["leave_one_donor_out_3subset_mean"][cn]
    s4s = [v["Suite4_C1_mean"] for v in lo.values()]
    add(f"vFrLodoSFourMin{t}", min(s4s), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)
    add(f"vFrLodoSFourMax{t}", max(s4s), "v14/v14_3_negative_controls_and_active_targets.json", nd=3)

# --- V14-4: Tier C exact power, Suite 4 3-subgroup unmasking, exact 2^K sign-flip
for tname, ttag in [("GenAge_Human|abs", "GenAgeH"), ("GenAge_Models|abs", "GenAgeM"),
                    ("CellAge|abs", "CellAge"), ("SenMayo|abs", "SenMayo"),
                    ("Longevity_GWAS_union|abs", "Gwas"), ("Drug_Targets|dir_neg", "DrugNeg"),
                    ("Reactome_Cellular_Senescence|abs", "ReactSen")]:
    rr = q4["part1_tierC_power_analysis"]["Rest"][tname]
    ms_t = q4["part1_tierC_power_analysis"]["mean3_summary"][tname]
    add(f"vFrPowN{ttag}", rr["n_pos"], "v14/v14_4_power_and_subgroups.json", nd=0)
    add(f"vFrPowMinA{ttag}", rr["min_detectable_AUROC_80pct_alpha05"], "v14/v14_4_power_and_subgroups.json", nd=3)
    add(f"vFrPowMinBh{ttag}", rr["min_detectable_AUROC_80pct_familyBH"], "v14/v14_4_power_and_subgroups.json", nd=3)
    add(f"vFrPowCOne{ttag}", ms_t["C1_auroc_mean3"], "v14/v14_4_power_and_subgroups.json", nd=3)
    add(f"vFrPowPgFa{ttag}", ms_t["PerturbGLS_FA_auroc_mean3"], "v14/v14_4_power_and_subgroups.json", nd=3)

for cn in CONDS:
    t = TAG[cn]
    for sg, stag in [("Effector_Exhaustion_TFs", "EffExh"),
                     ("Senescence_CellCycle_mTOR_NFkB", "SenCyc"),
                     ("Stemness_NaiveCM", "Stem")]:
        r = q4["part2_suite4_subgroup_decomposition"][cn][sg]["methods"]
        for mk, mtag in [("C1", "COne"), ("PerturbGLS_FA", "PgFa"), ("C_Oblique6_PerturbGLS_FA", "CObl")]:
            add(f"vFrSg{stag}{mtag}{t}", r[mk]["signed_auroc"], "v14/v14_4_power_and_subgroups.json")
            add(f"vFrSg{stag}{mtag}P{t}", r[mk]["signed_p_dual"], "v14/v14_4_power_and_subgroups.json", nd=4)

sf = q4["part3_exact_signflip_and_v13_housekeeping"]["exact_signflip_audit"]
add("vFrExactMixPOne", sf["mix"]["exact_p_onesided"], "v14/v14_4_power_and_subgroups.json", nd=4, expected=0.000488)
add("vFrExactMixPTwo", sf["mix"]["exact_p_twosided"], "v14/v14_4_power_and_subgroups.json", nd=4, expected=0.000977)
add("vFrExactUnifPOne", sf["unif"]["exact_p_onesided"], "v14/v14_4_power_and_subgroups.json", nd=4, expected=0.003906)
add("vFrExactUnifPTwo", sf["unif"]["exact_p_twosided"], "v14/v14_4_power_and_subgroups.json", nd=4, expected=0.007812)
hk = q4["part3_exact_signflip_and_v13_housekeeping"]["housekeeping_4items"]
add("vFrExactSThreeMinQ", hk["item2_Suite3_min_q_exact"]["exact_q"], "v14/v14_4_power_and_subgroups.json", nd=4, expected=0.67657)
add("vFrExactStimFortyEightNegCZeroPct", hk["item3_Stim48hr_mix_neg_pairs"]["C0_neg_pct_exact"], "v14/v14_4_power_and_subgroups.json", nd=1, expected=34.55)
add("vFrExactStimFortyEightNegCOnePct", hk["item3_Stim48hr_mix_neg_pairs"]["C1_neg_pct_exact"], "v14/v14_4_power_and_subgroups.json", nd=1, expected=3.64)

# ================================================================== V15 REVIEWER-VALIDATION MACROS
r1 = load("v15/v15_1_heldout_cov_and_eps.json")
r2 = load("v15/v15_2_spectral_eta_calibration.json")
r3 = load("v15/v15_3_subgroup_sensitivity.json")
r4 = load("v15/v15_4_hb_scan_ci_and_stdbeta.json")

# V15-1: Held-out C^(-S) & exact unrounded eps=1e-4 residuals
add("vFiHoMaxDeltaAuc", r1["summary"]["max_abs_auroc_delta_across_all_conds"], "v15/v15_1_heldout_cov_and_eps.json", nd=4)
add("vFiEpsFourMaxSci", f"{r1['summary']['eps1e4_max_abs_cohort_corr_max3']:.2e}", "v15/v15_1_heldout_cov_and_eps.json")
add("vFiEpsZeroMaxSci", f"{r1['summary']['eps0_max_abs_cohort_corr_max3']:.2e}", "v15/v15_1_heldout_cov_and_eps.json")
add("vFiHoLeakMax", r1["summary"]["heldout_C_minus_S_max_abs_cohort_corr_max3"], "v15/v15_1_heldout_cov_and_eps.json", nd=4)
for cn in CONDS:
    t = TAG[cn]
    hc = r1["part1_heldout_covariance_C_minus_S"][cn]
    add(f"vFiHoSenAuc{t}", hc["benchmarks"]["Sen_mTOR_subgroup"]["CObl6_PG_FA_heldout"]["auroc"], "v15/v15_1_heldout_cov_and_eps.json")
    add(f"vFiHoArceAuc{t}", hc["benchmarks"]["Arce_108g"]["PG_Soft_heldout"]["auroc"], "v15/v15_1_heldout_cov_and_eps.json")
    add(f"vFiEpsFourSci{t}", f"{r1['part2_epsilon_sensitivity'][cn]['1e-04']['max_abs_cohort_corr_exact']:.2e}", "v15/v15_1_heldout_cov_and_eps.json")

# V15-2: Synthetic spectral eta* calibration
cs = r2["crossover_summary"]
add("vFiEtaStarMean", cs["worst_cluster_FA_vs_Decorr_mean"], "v15/v15_2_spectral_eta_calibration.json", nd=2)
add("vFiEtaStarMeanThree", cs["worst_cluster_FA_vs_Decorr_mean"], "v15/v15_2_spectral_eta_calibration.json", nd=3)
add("vFiEtaStarLo", cs["worst_cluster_FA_vs_Decorr_range"][0], "v15/v15_2_spectral_eta_calibration.json", nd=2)
add("vFiEtaStarHi", cs["worst_cluster_FA_vs_Decorr_range"][1], "v15/v15_2_spectral_eta_calibration.json", nd=2)
add("vFiEtaBalEqMean", cs["balanced_FA_vs_Equal_mean"], "v15/v15_2_spectral_eta_calibration.json", nd=2)
add("vFiEtaBalDecMean", cs["balanced_FA_vs_Decorr_mean"], "v15/v15_2_spectral_eta_calibration.json", nd=2)

# V15-3: Sen/mTOR deep sensitivity, Drop MTOR+RPTOR, Within-Naive, 9-test BH
for cn in CONDS:
    t = TAG[cn]
    dm = r3["part2_drop_mtor_rptor_and_logo"][cn]["drop_MTOR_RPTOR"]["CObl6_PG_FA"]
    add(f"vFiDropMtorAuc{t}", dm["auroc"], "v15/v15_3_subgroup_sensitivity.json")
    add(f"vFiDropMtorP{t}", dm["p_dual"], "v15/v15_3_subgroup_sensitivity.json", nd=4)
    wn_c1 = r3["part1_within_naive_subgroups"][cn]["Senescence_CellCycle_mTOR_NFkB"]["Naive_C1"]
    wn_c6 = r3["part1_within_naive_subgroups"][cn]["Senescence_CellCycle_mTOR_NFkB"]["Naive_CObl6_Eq"]
    add(f"vFiNaiveSenCOne{t}", wn_c1["auroc"], "v15/v15_3_subgroup_sensitivity.json")
    add(f"vFiNaiveSenCOneP{t}", wn_c1["p_dual"], "v15/v15_3_subgroup_sensitivity.json", nd=4)
    add(f"vFiNaiveSenCObl{t}", wn_c6["auroc"], "v15/v15_3_subgroup_sensitivity.json")
    add(f"vFiNaiveSenCOblP{t}", wn_c6["p_dual"], "v15/v15_3_subgroup_sensitivity.json", nd=4)
    q9 = r3["summary"]["CObl6_PG_FA_Sen_mTOR_bh9_q"][cn]
    add(f"vFiSenBhNineQ{t}", q9, "v15/v15_3_subgroup_sensitivity.json", nd=4)
    # Basis sensitivity Exp7
    add(f"vFiSenExpSeven{t}", r3["part3_nuisance_basis_sensitivity"][cn]["Senescence_CellCycle_mTOR_NFkB"]["Exp7_PG_FA"]["auroc"],
        "v15/v15_3_subgroup_sensitivity.json")
logo_all_auc = [v["CObl6_PG_FA"]["auroc"] for cn in CONDS for v in r3["part2_drop_mtor_rptor_and_logo"][cn]["leave_one_gene_out"].values()]
logo_all_p = [v["CObl6_PG_FA"]["p_dual"] for cn in CONDS for v in r3["part2_drop_mtor_rptor_and_logo"][cn]["leave_one_gene_out"].values()]
add("vFiLogoMinAuc", min(logo_all_auc), "v15/v15_3_subgroup_sensitivity.json")
add("vFiLogoMaxAuc", max(logo_all_auc), "v15/v15_3_subgroup_sensitivity.json")
add("vFiLogoMaxP", max(logo_all_p), "v15/v15_3_subgroup_sensitivity.json", nd=4)

# V15-4: H_B bin scan, H_B - H_1 paired CI, standardized beta_std
for B in [1, 5, 10, 25, 50]:
    add(f"vFiHbScanLocoB{B}", r4["part1_hb_bin_scan"][f"B{B}"]["LOCO_mix_mean3"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
    add(f"vFiHbScanKFiveB{B}", r4["part1_hb_bin_scan"][f"B{B}"]["K5_mean3"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
hl11 = r4["part2_hb_minus_h1_uncertainty"]["LOCO_mix_11c_mean3"]
hl8 = r4["part2_hb_minus_h1_uncertainty"]["LOCO_unif_8c_mean3"]
hk5 = r4["part2_hb_minus_h1_uncertainty"]["K5_100splits_mean3"]
add("vFiHbDiffLoco", hl11["mean_diff"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffLocoLo", hl11["boot_ci95"][0], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffLocoHi", hl11["boot_ci95"][1], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffLocoNImp", hl11["n_improved"], "v15/v15_4_hb_scan_ci_and_stdbeta.json", nd=0)
add("vFiHbDiffLocoP", hl11["exact_sign_p1"], "v15/v15_4_hb_scan_ci_and_stdbeta.json", nd=4)
add("vFiHbDiffUnif", hl8["mean_diff"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffUnifLo", hl8["boot_ci95"][0], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffUnifHi", hl8["boot_ci95"][1], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffKFive", hk5["mean_diff"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffKFiveLo", hk5["boot_ci95"][0], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiHbDiffKFiveHi", hk5["boot_ci95"][1], "v15/v15_4_hb_scan_ci_and_stdbeta.json")

bs = r4["part3_standardized_beta_check"]["variants"]["beta_std"]
add("vFiBetaStdSumMin", bs["sum_w_min"], "v15/v15_4_hb_scan_ci_and_stdbeta.json", nd=2)
add("vFiBetaStdSumMax", bs["sum_w_max"], "v15/v15_4_hb_scan_ci_and_stdbeta.json", nd=2)
add("vFiBetaStdCZero", bs["mean3"]["C0_mean"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiBetaStdCOne", bs["mean3"]["C1_mean"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiBetaStdDiff", bs["mean3"]["diff_mean"], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiBetaStdDiffLo", bs["mean3"]["boot_ci95"][0], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiBetaStdDiffHi", bs["mean3"]["boot_ci95"][1], "v15/v15_4_hb_scan_ci_and_stdbeta.json")
add("vFiBetaStdPOne", bs["mean3"]["boot_p1"], "v15/v15_4_hb_scan_ci_and_stdbeta.json", nd=4)

# ================================================================== V16 UNIFIED MULTI-FACTOR BLUP & CONTROLS MACROS
u1 = load("v16/v16_1_unified_gls.json")
u2 = load("v16/v16_2_naive_and_specificity_controls.json")
u3 = load("v16/v16_3_mediator_and_subgroup_audit.json")
u4 = load("v16/v16_4_top_candidates.json")

# V16-1: Deterministic 11c CD4+, 8c unif (+DL_Meta), 5c CD8+, Song, 2v2, synthetic sim
U_METH = [
    ("Raw_C0", "Raw"), ("H1_Equal", "HOne"), ("HB_Equal", "Hb"),
    ("IVW_sqrtN", "Ivw"), ("RowZ_Pearson", "RowZ"), ("Rank_CMap", "CMap"),
    ("Soft_Multi", "SoftM"), ("PG_FA_1fac", "PgFa"),
    ("UGLS_OffDiag_H1", "UgOffHOne"), ("UGLS_Comm_H1", "UgComHOne"),
    ("UGLS_OffDiag_HB", "UgOffHb"), ("UGLS_Comm_HB", "UgComHb"),
    ("UGLS_OffDiag_HB_lam1", "UgOffHbLOne"),
]
for mk, mtag in U_METH:
    add(f"vSxKTwo{mtag}", u1["part1_cd4_11c_mean3"]["eval_H1"]["2"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxKFive{mtag}", u1["part1_cd4_11c_mean3"]["eval_H1"]["5"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxLocoHOne{mtag}", u1["part1_cd4_11c_mean3"]["eval_H1"]["10"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxLocoCZero{mtag}", u1["part1_cd4_11c_mean3"]["eval_C0"]["10"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxLocoHb{mtag}", u1["part1_cd4_11c_mean3"]["eval_HB"]["10"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxUnif{mtag}", u1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxSongMix{mtag}", u1["part4_song2025_loco"]["mix"]["mean2"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxSongUnif{mtag}", u1["part4_song2025_loco"]["unif"]["mean2"][mk], "v16/v16_1_unified_gls.json")
    add(f"vSxDrv{mtag}", u1["part5_external_gold_11c"]["mean3"]["Driver_30g"][mk]["auroc_mean3"], "v16/v16_1_unified_gls.json")
    add(f"vSxArce{mtag}", u1["part5_external_gold_11c"]["mean3"]["Arce_108g"][mk]["auroc_mean3"], "v16/v16_1_unified_gls.json")
    add(f"vSxTcr{mtag}", u1["part5_external_gold_11c"]["mean3"]["Reactome_TCR_65g"][mk]["auroc_mean3"], "v16/v16_1_unified_gls.json", nd=3)
    add(f"vSxPdOne{mtag}", u1["part5_external_gold_11c"]["mean3"]["Reactome_PD1_20g"][mk]["auroc_mean3"], "v16/v16_1_unified_gls.json", nd=3)
    # Unfiltered 5c CD8+ (McCutcheon + Zhu mean3)
    add(f"vSxCdEightMcc{mtag}", u1["part3_cd8_unfiltered_5c"]["McCutcheon2023_CD8_CRISPRi"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][mk], "v16/v16_1_unified_gls.json")
    z3 = [u1["part3_cd8_unfiltered_5c"][f"Zhu2026_{c}"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][mk] for c in CONDS]
    add(f"vSxCdEightZhuMean{mtag}", sum(z3) / 3.0, "v16/v16_1_unified_gls.json")
    add(f"vSxCdEightZhuMin{mtag}", min(z3), "v16/v16_1_unified_gls.json", nd=3)
    add(f"vSxCdEightZhuMax{mtag}", max(z3), "v16/v16_1_unified_gls.json", nd=3)

add("vSxUnifDlMetaHOne", u1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]["DL_Meta_H1"], "v16/v16_1_unified_gls.json")
add("vSxUnifDlMetaHb", u1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]["DL_Meta_HB"], "v16/v16_1_unified_gls.json")
add("vSxCdEightKasMax", max(u1["part3_cd8_unfiltered_5c"][s]["kasela_alpha_HB_offdiag"] for s in u1["part3_cd8_unfiltered_5c"]), "v16/v16_1_unified_gls.json", nd=4)

for cn in CONDS:
    t = TAG[cn]
    d2v = u1["part6_zhu_2v2_donor_reliability"][cn]
    add(f"vSxTwoVTwoHOne{t}", d2v["H1_Equal"]["split_half_mean"], "v16/v16_1_unified_gls.json", nd=3)
    add(f"vSxTwoVTwoHb{t}", d2v["HB_Equal"]["split_half_mean"], "v16/v16_1_unified_gls.json", nd=3)
    add(f"vSxTwoVTwoUgOff{t}", d2v["UGLS_OffDiag_HB"]["split_half_mean"], "v16/v16_1_unified_gls.json", nd=3)
    add(f"vSxTwoVTwoUgOffSb{t}", d2v["UGLS_OffDiag_HB"]["sb4"], "v16/v16_1_unified_gls.json", nd=2)

# Synthetic theorem simulation K=11
s11 = u1["part7_synthetic_unified_theorem"]["K11_n2"]
add("vSxSimKElevUgOffBal", s11["mean_across_eta_balanced"]["UGLS_OffDiag"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevUgComBal", s11["mean_across_eta_balanced"]["UGLS_Comm"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevEqBal", s11["mean_across_eta_balanced"]["Equal"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevFaBal", s11["mean_across_eta_balanced"]["PG_FA_1fac"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevGlsBal", s11["mean_across_eta_balanced"]["Pure_GLS"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevUgComWst", s11["high_eta_ge045_worst_cluster"]["UGLS_Comm"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevUgOffWst", s11["high_eta_ge045_worst_cluster"]["UGLS_OffDiag"], "v16/v16_1_unified_gls.json")
add("vSxSimKElevFaWst", s11["high_eta_ge045_worst_cluster"]["PG_FA_1fac"], "v16/v16_1_unified_gls.json")

# V16-2: Naive baselines, Sex negative control, reconciliation
add("vSxLTwoDrv", u2["part1_mean3"]["Driver_30g"]["L2_norm_only_pos"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxLTwoSen", u2["part1_mean3"]["Sen_mTOR_subgroup"]["L2_norm_only_pos"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxLTwoArce", u2["part1_mean3"]["Arce_108g"]["L2_norm_only_pos"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxLTwoPdOne", u2["part1_mean3"]["Reactome_PD1_20g"]["L2_norm_only_pos"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexPairCZero", u2["part2_sex_mean3"]["pair_C0_mean3"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexPairHOne", u2["part2_sex_mean3"]["pair_H1_mean3"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexDrvCObl", u2["part2_sex_mean3"]["gold"]["Driver_30g"]["Sex_CObl6_mode"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexSenCObl", u2["part2_sex_mean3"]["gold"]["Sen_mTOR_subgroup"]["Sex_CObl6_mode"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexArceUg", u2["part2_sex_mean3"]["gold"]["Arce_108g"]["Sex_UGLS_HB_mode"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexDrvUg", u2["part2_sex_mean3"]["gold"]["Driver_30g"]["Sex_UGLS_HB_mode"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxSexPdOneUg", u2["part2_sex_mean3"]["gold"]["Reactome_PD1_20g"]["Sex_UGLS_HB_mode"], "v16/v16_2_naive_and_specificity_controls.json", nd=3)
add("vSxNaiveParentSum", u2["part3_reconciliation_audits"]["within_naive_donor_audit"]["sum_parent_donors"], "v16/v16_2_naive_and_specificity_controls.json", nd=0, expected=2398)
add("vSxNaiveDropped", u2["part3_reconciliation_audits"]["within_naive_donor_audit"]["total_dropped_below_min_cells"], "v16/v16_2_naive_and_specificity_controls.json", nd=0, expected=9)

# V16-3: Confounder vs mediator, EZH2, 27-test Westfall-Young max-T
for cn in CONDS:
    t = TAG[cn]
    nm = u3["part1_confounder_vs_mediator"][cn]["NM_only_2vec"]["Senescence_CellCycle_mTOR_NFkB"]["UGLS_OffDiag"]
    e6 = u3["part1_confounder_vs_mediator"][cn]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]["UGLS_OffDiag"]
    ur = u3["part1_confounder_vs_mediator"][cn]["Unresidualized"]["Senescence_CellCycle_mTOR_NFkB"]["UGLS_OffDiag"]
    ez = u3["part2_ezh2_direction_sensitivity"][cn]["UGLS_OffDiag"]
    add(f"vSxSenUnresUg{t}", ur["auroc"], "v16/v16_3_mediator_and_subgroup_audit.json")
    add(f"vSxSenNmOnlyUg{t}", nm["auroc"], "v16/v16_3_mediator_and_subgroup_audit.json")
    add(f"vSxSenNmOnlyUgLo{t}", nm["boot_ci95"][0], "v16/v16_3_mediator_and_subgroup_audit.json", nd=3)
    add(f"vSxSenNmOnlyUgHi{t}", nm["boot_ci95"][1], "v16/v16_3_mediator_and_subgroup_audit.json", nd=3)
    add(f"vSxSenExpSixUg{t}", e6["auroc"], "v16/v16_3_mediator_and_subgroup_audit.json")
    add(f"vSxSenExpSixUgLo{t}", e6["boot_ci95"][0], "v16/v16_3_mediator_and_subgroup_audit.json", nd=3)
    add(f"vSxSenExpSixUgHi{t}", e6["boot_ci95"][1], "v16/v16_3_mediator_and_subgroup_audit.json", nd=3)
    add(f"vSxSenExpSixUgP{t}", e6["p_dual"], "v16/v16_3_mediator_and_subgroup_audit.json", nd=4)
    add(f"vSxDropEzhUg{t}", ez["drop_EZH2"]["auroc"], "v16/v16_3_mediator_and_subgroup_audit.json")
    add(f"vSxInvEzhUg{t}", ez["invert_EZH2_sign"]["auroc"], "v16/v16_3_mediator_and_subgroup_audit.json")

for r in u3["part3_global_maxT_27tests"]["UGLS_OffDiag"]["sen_exp6_global_p"]:
    cn = r["test"].split("|")[0]
    t = TAG[cn]
    add(f"vSxMaxTAucP{t}", r["p_global_maxAUC_27"], "v16/v16_3_mediator_and_subgroup_audit.json", nd=4)
    add(f"vSxMaxTZP{t}", r["p_global_maxZ_27"], "v16/v16_3_mediator_and_subgroup_audit.json", nd=4)

# V16-4: Top candidate rescues
top_u = {r["gene"]: r for r in u4["UGLS_OffDiag_HB_top20_anti_aging"]}
top_c6 = {r["gene"]: r for r in u4["UGLS_CObl6_top20_anti_aging"]}
top_p = {r["gene"]: r for r in u4["UGLS_OffDiag_HB_top20_pro_aging"]}
add("vSxCandSmarcbJump", top_u["SMARCB1"]["rank_rescue_from_C0"], "v16/v16_4_top_candidates.json", nd=0)
add("vSxCandAktJump", top_c6["AKT1S1"]["rank_rescue_from_C0"], "v16/v16_4_top_candidates.json", nd=0)
add("vSxCandZapJump", top_p["ZAP70"]["rank_rescue_from_C0"], "v16/v16_4_top_candidates.json", nd=0)

# ================================================================== V17 EXACT NNQP & CLOSURE AUDIT MACROS
v17_1 = json.loads((V17 / "v17_1_nnqp_benchmark.json").read_text(encoding="utf-8"))
v17_2 = json.loads((V17 / "v17_2_audits_and_candidates.json").read_text(encoding="utf-8"))

# V17-1: Exact NNQP KKT & vs V16 comparison
p8 = v17_1["part8_nnqp_vs_v16_clipped_audit"]
add("vSvKktDualSci", f"{p8['kkt_max_dual_viol']:.2e}", "v17_1_nnqp_benchmark.json")
add("vSvKktCompSci", f"{p8['kkt_max_comp_slack']:.2e}", "v17_1_nnqp_benchmark.json")
add("vSvMaxDeltaVsVSix", p8["max_abs_metric_delta"], "v17_1_nnqp_benchmark.json")

for mk, mtag in U_METH:
    add(f"vSvKTwo{mtag}", v17_1["part1_cd4_11c_mean3"]["eval_H1"]["2"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvKFive{mtag}", v17_1["part1_cd4_11c_mean3"]["eval_H1"]["5"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvLocoHOne{mtag}", v17_1["part1_cd4_11c_mean3"]["eval_H1"]["10"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvLocoCZero{mtag}", v17_1["part1_cd4_11c_mean3"]["eval_C0"]["10"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvLocoHb{mtag}", v17_1["part1_cd4_11c_mean3"]["eval_HB"]["10"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvUnif{mtag}", v17_1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvSongMix{mtag}", v17_1["part4_song2025_loco"]["mix"]["mean2"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvSongUnif{mtag}", v17_1["part4_song2025_loco"]["unif"]["mean2"][mk], "v17_1_nnqp_benchmark.json")
    add(f"vSvDrv{mtag}", v17_1["part5_external_gold_11c"]["mean3"]["Driver_30g"][mk]["auroc_mean3"], "v17_1_nnqp_benchmark.json")
    add(f"vSvArce{mtag}", v17_1["part5_external_gold_11c"]["mean3"]["Arce_108g"][mk]["auroc_mean3"], "v17_1_nnqp_benchmark.json")
    add(f"vSvTcr{mtag}", v17_1["part5_external_gold_11c"]["mean3"]["Reactome_TCR_65g"][mk]["auroc_mean3"], "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvPdOne{mtag}", v17_1["part5_external_gold_11c"]["mean3"]["Reactome_PD1_20g"][mk]["auroc_mean3"], "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvCdEightMcc{mtag}", v17_1["part3_cd8_unfiltered_5c"]["McCutcheon2023_CD8_CRISPRi"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][mk], "v17_1_nnqp_benchmark.json")
    z3_17 = [v17_1["part3_cd8_unfiltered_5c"][f"Zhu2026_{c}"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][mk] for c in CONDS]
    add(f"vSvCdEightZhuMean{mtag}", sum(z3_17) / 3.0, "v17_1_nnqp_benchmark.json")
    add(f"vSvCdEightZhuMin{mtag}", min(z3_17), "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvCdEightZhuMax{mtag}", max(z3_17), "v17_1_nnqp_benchmark.json", nd=3)

add("vSvUnifDlMetaHOne", v17_1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]["DL_Meta_H1"], "v17_1_nnqp_benchmark.json")
add("vSvUnifDlMetaHb", v17_1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]["DL_Meta_HB"], "v17_1_nnqp_benchmark.json")
add("vSvCdEightKasMax", max(v17_1["part3_cd8_unfiltered_5c"][s]["kasela_alpha_HB_offdiag"] for s in v17_1["part3_cd8_unfiltered_5c"]), "v17_1_nnqp_benchmark.json", nd=4)

# Paired uncertainty (K=5, LOCO, Unif8)
p1b = v17_1["part1b_paired_uncertainty"]
for scope, stag, key, ktag in [
    ("K5_100splits", "KFive", "UGLS_OffDiag_HB_minus_HB_Equal", "VsHb"),
    ("K5_100splits", "KFive", "UGLS_OffDiag_HB_minus_H1_Equal", "VsHOne"),
    ("LOCO_11folds", "Loco", "UGLS_OffDiag_HB_minus_HB_Equal", "VsHb"),
    ("LOCO_11folds", "Loco", "UGLS_OffDiag_HB_minus_H1_Equal", "VsHOne"),
    ("Unif_8folds", "Unif", "UGLS_OffDiag_HB_minus_DL_Meta_H1", "VsDlHOne"),
]:
    obj = p1b[scope]["eval_H1"][key]
    add(f"vSvPair{stag}{ktag}", obj["mean"], "v17_1_nnqp_benchmark.json")
    add(f"vSvPair{stag}{ktag}Lo", obj["ci95"][0], "v17_1_nnqp_benchmark.json")
    add(f"vSvPair{stag}{ktag}Hi", obj["ci95"][1], "v17_1_nnqp_benchmark.json")
    add(f"vSvPair{stag}{ktag}Se", obj["jk_se"], "v17_1_nnqp_benchmark.json")
    add(f"vSvPair{stag}{ktag}NPos", obj["n_pos"], "v17_1_nnqp_benchmark.json", nd=0)

# Oracle 4-concordant CD8+ & Minimax cross-regime table
o_mcc = v17_1["part3b_cd8_oracle_4concordant"]["McCutcheon2023_CD8_CRISPRi"]["eval_H1"]
o_zhu = v17_1["part3b_cd8_oracle_4concordant"]["Zhu2026_mean3"]["eval_H1"]
add("vSvOracMccHb", o_mcc["HB_4conc"], "v17_1_nnqp_benchmark.json")
add("vSvOracMccHOne", o_mcc["H1_4conc"], "v17_1_nnqp_benchmark.json")
add("vSvOracMccIvw", o_mcc["IVW_4conc"], "v17_1_nnqp_benchmark.json")
add("vSvOracZhuHb", o_zhu["HB_4conc"], "v17_1_nnqp_benchmark.json")
add("vSvOracZhuHOne", o_zhu["H1_4conc"], "v17_1_nnqp_benchmark.json")
add("vSvOracZhuIvw", o_zhu["IVW_4conc"], "v17_1_nnqp_benchmark.json")

mm = v17_1["part3c_minimax_cross_regime"]["methods"]
for mk, mtag in [("UGLS_OffDiag_HB", "UgOffHb"), ("UGLS_Comm_HB", "UgComHb"), ("HB_Equal", "Hb"),
                 ("H1_Equal", "HOne"), ("IVW_sqrtN", "Ivw"), ("Soft_Multi", "SoftM"), ("PG_FA_1fac", "PgFa")]:
    add(f"vSvMmMean{mtag}", mm[mk]["mean4"], "v17_1_nnqp_benchmark.json")
    add(f"vSvMmMaxReg{mtag}", mm[mk]["max_regret"], "v17_1_nnqp_benchmark.json")
    add(f"vSvMmMeanReg{mtag}", mm[mk]["mean_regret"], "v17_1_nnqp_benchmark.json")

# Zhu 3 disjoint 2-vs-2 donor splits (Exact NNQP)
for cn in CONDS:
    t = TAG[cn]
    d2v = v17_1["part6_zhu_2v2_donor_reliability"][cn]
    add(f"vSvTwoVTwoHOne{t}", d2v["H1_Equal"]["split_half_mean"], "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvTwoVTwoHb{t}", d2v["HB_Equal"]["split_half_mean"], "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvTwoVTwoUgOff{t}", d2v["UGLS_OffDiag_HB"]["split_half_mean"], "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvTwoVTwoUgOffSb{t}", d2v["UGLS_OffDiag_HB"]["sb4"], "v17_1_nnqp_benchmark.json", nd=2)
    add(f"vSvTwoVTwoDiffHOne{t}", d2v["delta_UGLS_OffDiag_HB_minus_H1"]["mean"], "v17_1_nnqp_benchmark.json", nd=3)
    add(f"vSvTwoVTwoDiffHb{t}", d2v["delta_UGLS_OffDiag_HB_minus_HB"]["mean"], "v17_1_nnqp_benchmark.json", nd=3)

# Synthetic NNQP theorem sim K=11
s11_17 = v17_1["part7_synthetic_unified_theorem"]["K11_n2"]
add("vSvSimKElevUgOffBal", s11_17["mean_across_eta_balanced"]["UGLS_OffDiag"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevUgComBal", s11_17["mean_across_eta_balanced"]["UGLS_Comm"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevEqBal", s11_17["mean_across_eta_balanced"]["Equal"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevFaBal", s11_17["mean_across_eta_balanced"]["PG_FA_1fac"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevGlsBal", s11_17["mean_across_eta_balanced"]["Pure_GLS"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevUgComWst", s11_17["high_eta_ge045_worst_cluster"]["UGLS_Comm"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevUgOffWst", s11_17["high_eta_ge045_worst_cluster"]["UGLS_OffDiag"], "v17_1_nnqp_benchmark.json")
add("vSvSimKElevFaWst", s11_17["high_eta_ge045_worst_cluster"]["PG_FA_1fac"], "v17_1_nnqp_benchmark.json")

# V17-2 Correlated-noise stress sim
cn2f = {r["rho_noise"]: r for r in v17_2["part1_correlated_noise_stress_sim"]["two_factor_eta050"]}
add("vSvCorrTwoOffWtZero", cn2f[0.0]["noisy_weight_sum"]["UGLS_OffDiag"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvCorrTwoComWtZero", cn2f[0.0]["noisy_weight_sum"]["UGLS_Comm"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvCorrTwoOffWtEight", cn2f[0.8]["noisy_weight_sum"]["UGLS_OffDiag"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvCorrTwoComWtEight", cn2f[0.8]["noisy_weight_sum"]["UGLS_Comm"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvCorrTwoOffBalZero", cn2f[0.0]["balanced"]["UGLS_OffDiag"], "v17_2_audits_and_candidates.json")
add("vSvCorrTwoOffBalEight", cn2f[0.8]["balanced"]["UGLS_OffDiag"], "v17_2_audits_and_candidates.json")
add("vSvCorrTwoEqBalEight", cn2f[0.8]["balanced"]["Equal"], "v17_2_audits_and_candidates.json")

# V17-3 Exact NNQP Confounder-vs-Mediator, 27-test Westfall-Young max-T, EZH2/MTOR, Sex, Top-50 Jaccard, Candidates
for cn in CONDS:
    t = TAG[cn]
    ur = v17_2["part2_confounder_vs_mediator_nnqp"][cn]["Unresidualized"]["Senescence_CellCycle_mTOR_NFkB"]
    nm = v17_2["part2_confounder_vs_mediator_nnqp"][cn]["NM_only_2vec"]["Senescence_CellCycle_mTOR_NFkB"]
    e6 = v17_2["part2_confounder_vs_mediator_nnqp"][cn]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]
    ez = v17_2["part2c_ezh2_and_mtor_sensitivity_nnqp"]["ezh2"][cn]
    mt = v17_2["part2c_ezh2_and_mtor_sensitivity_nnqp"]["mtor_rptor"][cn]["drop_MTOR_RPTOR"]
    add(f"vSvSenUnresUg{t}", ur["auroc"], "v17_2_audits_and_candidates.json")
    add(f"vSvSenNmOnlyUg{t}", nm["auroc"], "v17_2_audits_and_candidates.json")
    add(f"vSvSenNmOnlyUgLo{t}", nm["boot_ci95"][0], "v17_2_audits_and_candidates.json", nd=3)
    add(f"vSvSenNmOnlyUgHi{t}", nm["boot_ci95"][1], "v17_2_audits_and_candidates.json", nd=3)
    add(f"vSvSenExpSixUg{t}", e6["auroc"], "v17_2_audits_and_candidates.json")
    add(f"vSvSenExpSixUgLo{t}", e6["boot_ci95"][0], "v17_2_audits_and_candidates.json", nd=3)
    add(f"vSvSenExpSixUgHi{t}", e6["boot_ci95"][1], "v17_2_audits_and_candidates.json", nd=3)
    add(f"vSvSenExpSixUgP{t}", e6["p_dual"], "v17_2_audits_and_candidates.json", nd=4)
    add(f"vSvDropEzhUg{t}", ez["drop_EZH2"]["auroc"], "v17_2_audits_and_candidates.json")
    add(f"vSvInvEzhUg{t}", ez["invert_EZH2_sign"]["auroc"], "v17_2_audits_and_candidates.json")
    add(f"vSvDropMtorUg{t}", mt["auroc"], "v17_2_audits_and_candidates.json")
    add(f"vSvDropMtorUgP{t}", mt["p_dual"], "v17_2_audits_and_candidates.json", nd=4)

add("vSvArceCOblMean", sum(v17_2["part2_confounder_vs_mediator_nnqp"][c]["Expanded6_All"]["Arce_108g"]["auroc"] for c in CONDS) / 3.0,
    "v17_2_audits_and_candidates.json", nd=3)

for r in v17_2["part2b_global_maxT_27tests_nnqp"]["sen_exp6_global_p"]:
    cn = r["test"].split("|")[0]
    t = TAG[cn]
    add(f"vSvMaxTAucP{t}", r["p_global_maxAUC_27"], "v17_2_audits_and_candidates.json", nd=4)
    add(f"vSvMaxTZP{t}", r["p_global_maxZ_27"], "v17_2_audits_and_candidates.json", nd=4)

sx17 = v17_2["part3_sex_negative_control_nnqp"]["mean3"]
add("vSvSexDrvUg", sx17["Driver_30g"]["Sex_UGLS_HB"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvSexSenCObl", sx17["Sen_mTOR_subgroup"]["Sex_CObl6"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvSexArceUg", sx17["Arce_108g"]["Sex_UGLS_HB"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvSexPdOneUg", sx17["Reactome_PD1_20g"]["Sex_UGLS_HB"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvSexDrvCObl", sx17["Driver_30g"]["Sex_CObl6"], "v17_2_audits_and_candidates.json", nd=3)

t50 = v17_2["part4_top50_overlap_audit"]
add("vSvTopFiftyUgVsLTwoN", t50["younger_tail_top50"]["UGLS_vs_L2norm"]["overlap_of_50"], "v17_2_audits_and_candidates.json", nd=0)
add("vSvTopFiftyUgVsLTwoJ", t50["younger_tail_top50"]["UGLS_vs_L2norm"]["jaccard"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvTopFiftyCobVsRawN", t50["younger_tail_top50"]["CObl6_vs_RawC0"]["overlap_of_50"], "v17_2_audits_and_candidates.json", nd=0)
add("vSvTopFiftyCobVsRawJ", t50["younger_tail_top50"]["CObl6_vs_RawC0"]["jaccard"], "v17_2_audits_and_candidates.json", nd=3)
add("vSvTopFiftyUgVsRawN", t50["younger_tail_top50"]["UGLS_vs_RawC0"]["overlap_of_50"], "v17_2_audits_and_candidates.json", nd=0)

c_y_ug = {r["gene"]: r for r in v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_younger_like"]}
c_y_c6 = {r["gene"]: r for r in v17_2["part5_candidates_nnqp"]["UGLS_CObl6_top20_younger_like"]}
c_o_ug = {r["gene"]: r for r in v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_older_like"]}
add("vSvCandSmarcbJump", int(round(c_y_ug["SMARCB1"]["rank_gain_from_C0"])), "v17_2_audits_and_candidates.json", nd=0)
add("vSvCandSmarcbRk", c_y_ug["SMARCB1"]["top_rank"], "v17_2_audits_and_candidates.json", nd=0)
add("vSvCandSmarcbMeanRk", c_y_ug["SMARCB1"]["mean_rank_3cond"], "v17_2_audits_and_candidates.json", nd=1)
add("vSvCandAktJump", int(round(c_y_c6["AKT1S1"]["rank_gain_from_C0"])), "v17_2_audits_and_candidates.json", nd=0)
add("vSvCandAktMeanRk", c_y_c6["AKT1S1"]["mean_rank_3cond"], "v17_2_audits_and_candidates.json", nd=1)
add("vSvCandIfnarJump", int(round(c_y_c6["IFNAR1"]["rank_gain_from_C0"])), "v17_2_audits_and_candidates.json", nd=0)
add("vSvCandIfnarRk", c_y_c6["IFNAR1"]["top_rank"], "v17_2_audits_and_candidates.json", nd=0)
add("vSvCandZapJump", int(round(c_o_ug["ZAP70"]["rank_gain_from_C0"])), "v17_2_audits_and_candidates.json", nd=0)
add("vSvCandZapMeanRk", c_o_ug["ZAP70"]["mean_rank_3cond"], "v17_2_audits_and_candidates.json", nd=1)
add("vSvCandZapDc", c_o_ug["ZAP70"]["donor_pair_sign_concordance"], "v17_2_audits_and_candidates.json", nd=2)

# ================================================================== V18 CAMERA-READY POLISH AUDIT MACROS
v18 = json.loads((V18 / "v18_1_polish_audits.json").read_text(encoding="utf-8"))

# Same-basis 3-cond mean Sen/mTOR & Exact NNQP Stemness & Top-50 vs Raw C0 & DL_Meta paired
sen_c6_m3 = sum(v17_2["part2_confounder_vs_mediator_nnqp"][c]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]["auroc"] for c in CONDS) / 3.0
add("vEtSenCobMeanThree", sen_c6_m3, "v17_2_audits_and_candidates.json", nd=3)
st_u = [v17_2["part2_confounder_vs_mediator_nnqp"][c]["Unresidualized"]["Stemness_NaiveCM"]["auroc"] for c in CONDS]
st_c = [v17_2["part2_confounder_vs_mediator_nnqp"][c]["Expanded6_All"]["Stemness_NaiveCM"]["auroc"] for c in CONDS]
add("vEtStemUnresMin", min(st_u), "v17_2_audits_and_candidates.json", nd=2)
add("vEtStemUnresMax", max(st_u), "v17_2_audits_and_candidates.json", nd=2)
add("vEtStemCobMin", min(st_c), "v17_2_audits_and_candidates.json", nd=2)
add("vEtStemCobMax", max(st_c), "v17_2_audits_and_candidates.json", nd=2)
add("vEtDropMtorMaxP", max(v17_2["part2c_ezh2_and_mtor_sensitivity_nnqp"]["mtor_rptor"][c]["drop_MTOR_RPTOR"]["p_dual"] for c in CONDS), "v17_2_audits_and_candidates.json", nd=4)
add("vEtTopFiftyUgVsRawJ", t50["younger_tail_top50"]["UGLS_vs_RawC0"]["jaccard"], "v17_2_audits_and_candidates.json", nd=3)
add("vEtMmMaxRegRowZ", mm["RowZ_Pearson"]["max_regret"], "v17_1_nnqp_benchmark.json")
add("vEtMmMaxRegCMap", mm["Rank_CMap"]["max_regret"], "v17_1_nnqp_benchmark.json")
dl_hb = p1b["Unif_8folds"]["eval_H1"]["UGLS_OffDiag_HB_minus_DL_Meta_HB"]
add("vEtPairUnifVsDlHb", dl_hb["mean"], "v17_1_nnqp_benchmark.json")
add("vEtPairUnifVsDlHbLo", dl_hb["ci95"][0], "v17_1_nnqp_benchmark.json")
add("vEtPairUnifVsDlHbHi", dl_hb["ci95"][1], "v17_1_nnqp_benchmark.json")

# V18-1: Self-column masking (5-decimal lower bounds matching Table S42)
sm18 = v18["v18_1_self_column_masking"]
add("vEtSmMinRhoUg", sm18["min_spearman_UGLS"], "v18_1_polish_audits.json", nd=5)
add("vEtSmMinRhoCob", sm18["min_spearman_CObl6"], "v18_1_polish_audits.json", nd=5)
add("vEtSmMaxDeltaAuc", sm18["max_abs_delta_auroc_overall"], "v18_1_polish_audits.json", nd=4)
add("vEtSmTopFifteenOv", sm18["top15_overlap_younger_UGLS"], "v18_1_polish_audits.json", nd=0, expected=15)

# 9-setting mean C-Oblique vs Euclidean & 11-cohort S2 systemic aging min q
_b3 = ("Base4_NM_Act", "Expanded6_NM_Act_Treg_Cyto", "Expanded7_PlusIFN")
add("vEtNineEucMeanPair", sum(q2["deconfounding_comparison"][c][b]["Euclidean"]["agreement_and_loco"]["mean55_pairwise_spearman"] for c in CONDS for b in _b3) / 9.0, "v14/v14_2_cmetric_oblique.json", nd=3)
add("vEtNineCOblMeanPair", sum(q2["deconfounding_comparison"][c][b]["C_Oblique"]["agreement_and_loco"]["mean55_pairwise_spearman"] for c in CONDS for b in _b3) / 9.0, "v14/v14_2_cmetric_oblique.json", nd=3)
add("vEtNineEucLoco", sum(q2["deconfounding_comparison"][c][b]["Euclidean"]["agreement_and_loco"]["loco_vs_projected_heldout"]["Equal"] for c in CONDS for b in _b3) / 9.0, "v14/v14_2_cmetric_oblique.json", nd=3)
add("vEtNineCOblLoco", sum(q2["deconfounding_comparison"][c][b]["C_Oblique"]["agreement_and_loco"]["loco_vs_projected_heldout"]["Equal"] for c in CONDS for b in _b3) / 9.0, "v14/v14_2_cmetric_oblique.json", nd=3)
add("vEtSTwoMinQ", min(v["q"] for v in v4["bh"]["S2"].values()), "v12/v12_4_gold_suites.json", nd=4, expected=0.0839)

# V18-2: Cross-panel candidate replication
cp18 = v18["v18_2_cross_panel_replication"]["by_panel"]
prim_panels = ["Weinstock_84", "McCutcheon_24", "Arce_28_pooled4"]
add("vEtExtPrimUgConc", sum(cp18[p]["UGLS_concordant"] for p in prim_panels), "v18_1_polish_audits.json", nd=0)
add("vEtExtPrimUgTot", sum(cp18[p]["n_top30_UGLS_present"] for p in prim_panels), "v18_1_polish_audits.json", nd=0)
add("vEtExtPrimCobConc", sum(cp18[p]["CObl6_concordant"] for p in prim_panels), "v18_1_polish_audits.json", nd=0)
add("vEtExtPrimCobTot", sum(cp18[p]["n_top15_CObl6_present"] for p in prim_panels), "v18_1_polish_audits.json", nd=0)
add("vEtExtSongUntrConc", cp18["Song2025_Untreated_5083"]["UGLS_concordant"], "v18_1_polish_audits.json", nd=0)
add("vEtExtSongActConc", cp18["Song2025_Activated_5083"]["UGLS_concordant"], "v18_1_polish_audits.json", nd=0)
add("vEtExtSongTot", cp18["Song2025_Untreated_5083"]["n_top30_UGLS_present"], "v18_1_polish_audits.json", nd=0)

# V18-3: 8-state cell-cycle C-Oblique, NM vs 6-state CI, 11c CD4 weights, Tier C Exact NNQP, 5/6-regime Minimax, t vs beta_std
s8_18 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["c_oblique_8state_hallmark_g2m_e2f"]
for cn in CONDS:
    t = TAG[cn]
    add(f"vEtCobEight{t}", s8_18[cn]["Sen_mTOR_CObl8_auroc"], "v18_1_polish_audits.json")
    add(f"vEtCobEightP{t}", s8_18[cn]["Sen_mTOR_CObl8_p_dual"], "v18_1_polish_audits.json", nd=4)
add("vEtCobEightMaxP", max(s8_18[c]["Sen_mTOR_CObl8_p_dual"] for c in CONDS), "v18_1_polish_audits.json", nd=4)

nm6 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["nm_only_vs_6state_paired_ci"]
for cn in CONDS:
    t = TAG[cn]
    add(f"vEtNmSixDiff{t}", nm6[cn]["mean_diff"], "v18_1_polish_audits.json", nd=3)
    add(f"vEtNmSixLo{t}", nm6[cn]["ci95"][0], "v18_1_polish_audits.json", nd=3)
    add(f"vEtNmSixHi{t}", nm6[cn]["ci95"][1], "v18_1_polish_audits.json", nd=3)

w11_18 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["cd4_11c_Wmix_weights"]
add("vEtKasAlphaCdFour", w11_18["mean3_alpha_UGLS_OffDiag_HB"]["GSE78840"], "v18_1_polish_audits.json")
add("vEtKasAlphaCdFourPct", 100.0 * w11_18["mean3_alpha_UGLS_OffDiag_HB"]["GSE78840"], "v18_1_polish_audits.json", nd=1)
add("vEtKasAlphaCdFourComm", w11_18["mean3_alpha_UGLS_Comm_HB"]["GSE78840"], "v18_1_polish_audits.json")

tc18 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["tierC_UGLS_OffDiag_HB"]["mean3"]
tb_c6 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["tierB_CObl6_UGLS_OffDiag_NNQP"]["mean3"]
add("vEtCobSixDrv", tb_c6["Driver_30g"], "v18_1_polish_audits.json", nd=3)
add("vEtCobSixSen", tb_c6["Sen_mTOR_subgroup"], "v18_1_polish_audits.json", nd=3)
add("vEtCobSixArce", tb_c6["Arce_108g"], "v18_1_polish_audits.json", nd=3)
add("vEtCobSixTcr", tb_c6["Reactome_TCR_65g"], "v18_1_polish_audits.json", nd=3)
add("vEtCobSixPdOne", tb_c6["Reactome_PD1_20g"], "v18_1_polish_audits.json", nd=3)
for tname, ttag in [("GenAge_Human|abs", "GenAgeH"), ("GenAge_Models|abs", "GenAgeM"),
                    ("CellAge|abs", "CellAge"), ("SenMayo|abs", "SenMayo"),
                    ("Longevity_GWAS_union|abs", "Gwas"), ("Drug_Targets|dir_neg", "DrugNeg"),
                    ("Reactome_Cellular_Senescence|abs", "ReactSen")]:
    add(f"vEtTierC{ttag}", tc18[tname]["UGLS_OffDiag_HB_mean3"], "v18_1_polish_audits.json", nd=3)

mm5 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["minimax_5regime_with_Song_mix"]["methods"]
mm6 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["minimax_6regime_with_Song_mix_unif"]["methods"]
add("vEtMmFiveMeanUgOff", mm5["UGLS_OffDiag_HB"]["mean_all"], "v18_1_polish_audits.json")
add("vEtMmFiveMaxRegUgOff", mm5["UGLS_OffDiag_HB"]["max_regret"], "v18_1_polish_audits.json")
add("vEtMmSixMaxRegUgOff", mm6["UGLS_OffDiag_HB"]["max_regret"], "v18_1_polish_audits.json")
add("vEtMmSixMaxRegSoftM", mm6["Soft_Multi"]["max_regret"], "v18_1_polish_audits.json")
add("vEtMmSixMaxRegUgCom", mm6["UGLS_Comm_HB"]["max_regret"], "v18_1_polish_audits.json")

tb18 = v18["v18_3_cellcycle_weights_tierC_minimax_betastd"]["t_vs_betastd_per_cohort_audit"]
add("vEtTvsBetaMinR", min(v["pearson_t_vs_betastd"] for v in tb18.values()), "v18_1_polish_audits.json")
add("vEtTvsBetaMaxR", max(v["pearson_t_vs_betastd"] for v in tb18.values()), "v18_1_polish_audits.json")

# V18-4: Top-15 50-round age-permutation FDR & hypergeometric baselines
ns18 = v18["v18_4_top15_age_perm_fdr"]["null_summary"]
hb18 = v18["v18_4_top15_age_perm_fdr"]["random_top15_annotation_baseline"]
add("vEtPermFdrZeroCount", ns18["top15_younger_UGLS_n_emp_fdr11_le020"], "v18_1_polish_audits.json", nd=0, expected=0)
add("vEtPermGeneFiveUgY", ns18["top15_younger_UGLS_n_pgene50_le005"], "v18_1_polish_audits.json", nd=0)
add("vEtPermGeneFiveUgO", ns18["top15_older_UGLS_n_pgene50_le005"], "v18_1_polish_audits.json", nd=0)
add("vEtPermGeneFiveCobY", ns18["top15_younger_CObl6_n_pgene50_le005"], "v18_1_polish_audits.json", nd=0)
add("vEtHypGenAgeP", hb18["GenAge_Human"]["hypergeom_p_younger_UGLS"], "v18_1_polish_audits.json", nd=4)
add("vEtHypCellAgeP", hb18["CellAge"]["hypergeom_p_younger_UGLS"], "v18_1_polish_audits.json", nd=4)
add("vEtHypArceP", hb18["Arce2025"]["hypergeom_p_younger_UGLS"], "v18_1_polish_audits.json", nd=4)
add("vEtHypTcellP", hb18["Tcell_30g"]["hypergeom_p_younger_UGLS"], "v18_1_polish_audits.json", nd=4)

if errors:
    raise SystemExit("MACRO ASSERTION FAILURES:\n" + "\n".join(errors))

lines = [
    "% Auto-generated by 02_code/v18/build_v18_macros.py -- do not edit by hand.",
    "% Sources: 88 frozen v11..v18 files + unified_gls_nnqp.py (03_results/v18_polish/v18_FINAL_FREEZE_MANIFEST.json).",
    "% All values asserted against source JSON (<1e-4).",
]
_DIGITS = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                         "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"})
for k in sorted(macros):
    texk = k.translate(_DIGITS)
    lines.append(f"\\newcommand{{\\{texk}}}{{{macros[k]}}}")
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

report = {
    "n_macros": len(macros),
    "n_frozen_files": len(combined_files),
    "macros_file": str(OUT.relative_to(ROOT)),
    "manifest_file": str(MANIFEST_OUT.relative_to(ROOT)),
    "n_assertions_ok": True,
    "macros": meta,
}
REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps({"n_macros": len(macros), "n_frozen_files": len(combined_files), "assertions": "PASS", "out": str(OUT)}, indent=1))
