#!/usr/bin/env python3
"""V18 Final Camera-Ready Polish: build the two-part ISMB/ECCB 2027 Supplementary Material.

Structure: Part I: Supplementary Notes S1-S22, followed by Part II: Supplementary Tables S1-S42.
Reads only frozen v11..v18 files (03_results/v18_polish/v18_FINAL_FREEZE_MANIFEST.json, 87 files).
Writes 05_manuscript/ismb2027/supp_tables.tex and ismb2027_supplement.tex.
Zero TAB or control characters; CLI options use \\texttt{-{}-...}; ridge_svd cites Note S8 (Eq. S1).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "04_results" / "tables"
V17 = ROOT / "03_results" / "v17_closure"
V18 = ROOT / "03_results" / "v18_polish"
OUT_TABLES = ROOT / "05_manuscript" / "ismb2027" / "supp_tables.tex"
OUT_SUPP = ROOT / "05_manuscript" / "ismb2027" / "ismb2027_supplement.tex"
CONDS = ("Rest", "Stim8hr", "Stim48hr")


def J(rel):
    return json.loads((T / rel).read_text(encoding="utf-8"))


def J17(name):
    return json.loads((V17 / name).read_text(encoding="utf-8"))


def J18(name):
    return json.loads((V18 / name).read_text(encoding="utf-8"))


def f(x, nd=4):
    if x is None:
        return "--"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return f"{float(x):.{nd}f}"


def esc(s):
    s = str(s)
    s = s.replace("\\_", "\x00")
    for a, b in [("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_")]:
        s = s.replace(a, b)
    s = s.replace("\x00", "\\_")
    return s


def t(s):
    parts = str(s).split("$")
    out = []
    for i, p in enumerate(parts):
        out.append(p if i % 2 else esc(p))
    return "$".join(out)


def table(label, caption, headers, rows, align=None, size="scriptsize",
          resize=True, note=None):
    colspec = align or ("l" + "c" * (len(headers) - 1))
    lines = [r"\begin{table}[htbp]", r"\centering", f"\\{size}",
             f"\\caption{{{t(caption)}}}", f"\\label{{{label}}}"]
    if resize:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{colspec}}}")
    lines.append(r"\toprule")
    lines.append(" & ".join(t(h) for h in headers) + r" \\")
    lines.append(r"\midrule")
    for r in rows:
        lines.append(" & ".join(t(x) for x in r) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if resize:
        lines.append("}")
    if note:
        lines.append(f"\\par\\vspace{{2pt}}\\parbox{{0.96\\textwidth}}{{\\scriptsize {t(note)}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def mean3_methods(test, method, key="auroc"):
    return sum(float(test["conditions"][c]["methods"][method][key]) for c in CONDS) / 3.0


# Load all frozen JSON sources
mech = J("v11/A/screen_v11_A_mech.json")
g0 = J("v11/A/screen_v11_A_g0.json")
panels13 = J("v11/A/screen_v11_A_panels13.json")
projnull = J("v11/A/screen_v11_A_projnull.json")
decomp = J("v11/A/screen_v11_A_decomp.json")
eb = J("v11/B/screen_v11_B_eb.json")
rel = J("v11/B/screen_v11_B_rel.json")
ceiling = J("v11/C/screen_v11_C_ceiling.json")
sigqc = J("v11/C/screen_v11_C_sigqc.json")
posctrl = J("v11/D/screen_v11_D_posctrl.json")
gse = J("v11/D/screen_v11_D_gse179609.json")
closed = J("screen_v9_closedform.json")
manifest_std = J("v11b/FROZEN_v11b_standards/FROZEN_MANIFEST.json")
gfix = J("v11b/screen_v11b_gtheory_fix.json")
suite1 = J("v11b/screen_v11b_suite1.json")
frontier = J("v11c/screen_v11c_frontier.json")
adaptive = J("v11c/screen_v11c_adaptive.json")
lomo = J("v11c/screen_v11c_lomo_ablation.json")
twoclass = J("v11c/screen_v11c_twoclass_fixed.json")
man12 = J("v12/FROZEN_v12_cohorts_manifest.json")
aud12 = J("v12/v12_signatures_audit.json")
v12_1 = J("v12/v12_1_universality.json")
v12_2 = J("v12/v12_2_learning_curve.json")
v12_3 = J("v12/v12_3_suite1_loco.json")
v12_4 = J("v12/v12_4_gold_suites.json")
v12_5 = J("v12/v12_5_extrapolation.json")
v12_5f = J("v12/v12_5_extrapolation_fix.json")
v13_1 = J("v13/v13_1_baselines_and_abar.json")
v13_2 = J("v13/v13_2_cellstate_confounding.json")
v13_3 = J("v13/v13_3_suite4_audit.json")
v13_4 = J("v13/v13_4_stats_robustness.json")
v13_5 = J("v13/v13_5_external_generalization.json")
with open(T / "v13/verified_tcell_regulators_provenance.csv", encoding="utf-8") as _f:
    pmid_rows = list(csv.DictReader(_f))
freeze = J18("v18_FINAL_FREEZE_MANIFEST.json")
v14_1 = J("v14/v14_1_perturbgls_benchmark.json")
v14_1b = J("v14/v14_1b_gls_regime_diagnostics.json")
v14_2 = J("v14/v14_2_cmetric_oblique.json")
v14_3 = J("v14/v14_3_negative_controls_and_active_targets.json")
v14_4 = J("v14/v14_4_power_and_subgroups.json")
v15_1 = J("v15/v15_1_heldout_cov_and_eps.json")
v15_2 = J("v15/v15_2_spectral_eta_calibration.json")
v15_3 = J("v15/v15_3_subgroup_sensitivity.json")
v15_4 = J("v15/v15_4_hb_scan_ci_and_stdbeta.json")
v16_1 = J("v16/v16_1_unified_gls.json")
v16_2 = J("v16/v16_2_naive_and_specificity_controls.json")
v16_3 = J("v16/v16_3_mediator_and_subgroup_audit.json")
v16_4 = J("v16/v16_4_top_candidates.json")
v17_1 = J17("v17_1_nnqp_benchmark.json")
v17_2 = J17("v17_2_audits_and_candidates.json")
v18_1 = J18("v18_1_polish_audits.json")

# Verified DOIs & 12-marker concordance for the 11 cohorts (from Crossref API + SUMMARY_V12_MULTICOHORT)
VERIFIED_DOI = {
    "AIDA": "10.1016/j.cell.2025.02.017",
    "Lupus_HC": "10.1126/science.abf1970",
    "GSE56033": "10.1126/science.1249547",
    "GSE56580": "10.1038/ncomms6366",
    "GSE131407": "10.18632/aging.102438",
    "ImmuNexUT": "10.1016/j.cell.2021.03.056",
    "GSE214546": "10.1038/s41590-025-02241-4",
    "Zhu_OneK1K": "10.1126/science.abf3041",
    "GSE78840": "10.1371/journal.pgen.1006643",
    "SoundLife": "10.1038/s41586-025-09686-5",
    "CIMA_CD4": "10.1126/science.adt3130",
}
sum12 = json.loads((ROOT / "00_admin/v11/reports/SUMMARY_V12_MULTICOHORT.json").read_text(encoding="utf-8"))
m12_map = {r["cohort_id"]: r.get("marker12_match") for r in sum12["tables"]["table1_cohorts"]}

tables = []

# S1 -- 13 perturbation panels from 6 studies
rows = []
for p in panels13["panels"]:
    v0 = p["variants"]["C0"]
    v1 = p["variants"]["C1"]
    rows.append([esc(p["study"]), esc(p["panel"]), str(p["n_targets"]),
                 f(v0["mean15"]), f(v1["mean15"]), f(v1["within3"]), f(v1["between12"])])
tables.append(table("tabS1",
    "Thirteen perturbation panels from six studies. Columns: targets on the 5,116-gene axis, raw $C_0$ mean15, gene-centered $C_1$ mean15, $C_1$ within3, and $C_1$ between12. Study-equal means are in Table S5.",
    ["Study", "Panel", "$n$", "$C_0$ mean15", "$C_1$ mean15", "$C_1$ within3", "$C_1$ between12"],
    rows, align="llccccc",
    note="Panels come from six studies, not 13 independent cohorts. Kasela 2017 (GSE78840) is a CD4 microarray signature; Tserel 2015 (GSE59065) is a CD4/CD8 T-cell methylation and expression cohort deduplicated against GSE78840 and not counted as an independent source. Jurkat uses the ridge estimator."))

# S2 -- 11 independent human CD4+ aging cohorts (v12 complete manifest)
sw_mix_map = v12_1["variants"]["mix"]["sum_w_C0"]["per_cohort"]
rows = []
for c in man12["cohorts"]:
    cid = c["cohort_id"]
    a = aud12["cohorts"].get(cid, {})
    rh = a.get("r_donor_half")
    rval = rh.get("spearman_mean") if isinstance(rh, dict) else None
    ncell = f"{c['n_cells_total']:,}" if c.get("n_cells_total") else "--"
    age_s = f"{int(round(c['age_min']))}-{int(round(c['age_max']))}"
    plat = c.get("platform_group", c.get("platform", ""))
    anc = c.get("ancestry", "").split("(")[0].strip()
    md5_s = (c.get("files", {}).get("npz_md5") or "published")[:10]
    rows.append([
        cid, VERIFIED_DOI.get(cid, "--"), plat, anc, str(c["n_donors"]), age_s, ncell,
        str(c.get("gene_coverage", "--")), f(sw_mix_map.get(cid), 2),
        f(rval, 3) if rval is not None else "--",
        f(m12_map.get(cid), 3) if m12_map.get(cid) is not None else "--", md5_s,
    ])
tables.append(table("tabS2",
    "Eleven independent human CD4$^+$ aging cohorts ($K=11$, 3,365 healthy donors, 1,588,903 CD4$^+$ cells across the four scRNA-seq cohorts with published cell counts, three platforms, three ancestries). Columns: cohort ID, verified DOI, platform, ancestry, donors, age range, CD4$^+$ cells, genes on 5,116-gene axis, unit-normalized $C_0$ weight sum $\\sum_g w_g$, 20-split donor split-half reliability $r_{\\mathrm{half}}$, 12-marker concordance, and pseudobulk npz MD5 prefix.",
    ["Cohort", "DOI", "Platform", "Ancestry", "Donors", "Age", "CD4 cells", "Genes", "$\\sum w$ ($C_0$)", "$r_{\\mathrm{half}}$", "12-mk", "MD5"],
    rows, align="llllrrcrrccc",
    note="Legacy cohort ID Zhu\\_OneK1K refers to the OneK1K population cohort (Yazar et al., Science 2022, n=981), independent of the Zhu 2026 Perturb-seq screen. Unit-normalized weight sums ($-41.47$ to $+36.73$; 6 positive, 5 negative) differ from pre-normalization raw weight sums. Adult-only (age $\\ge 18$) sensitivity: GSE56033 ($n=486$, 1 minor removed) Spearman $t=0.9969$, sign agreement 0.9734; GSE214546 ($n=32$, 16 minors removed) Spearman $t=0.7158$, sign agreement 0.7502. AIDA uses v2 exclusively. Full MD5/SHA256 are in FROZEN\\_v12\\_cohorts\\_manifest.json."))

# S3 -- Centering variants C0-C6 (4-cohort Zhu screen)
rows = []
for v in ("C0", "C1", "C3", "C4a", "C4b", "C5", "C6"):
    row = [v]
    for c in CONDS:
        m = g0["conditions"][c]["variants"][v]["metrics"]
        row += [f(m["mean15"]), f(m["between12"])]
    rows.append(row)
tables.append(table("tabS3",
    "Centering variants $C_0$--$C_6$ on the four-cohort six-signature Zhu screen: mean15 and between12 Spearman per condition. Four signatures have $|\\rho(S,\\mathrm{row\\ mean})|\\ge0.5$; mean $|\\rho|$ drops from 0.7183 ($C_0$) to 0.4444 ($C_1$), mean drop 0.2739. Within-cohort agreement adjusts modestly from 0.6947/0.6224/0.5997 ($C_0$) to 0.5755/0.5191/0.5271 ($C_1$).",
    ["Variant", "Rest mean15", "Rest between", "Stim8hr mean15", "Stim8hr between", "Stim48hr mean15", "Stim48hr between"],
    rows, align="lcccccc"))

# S4 -- V12-1 universality across 11 cohorts (mix) and 8 uniform-OLS cohorts (unif)
rows = []
for var, vlab in (("unif", "Unif (K=8, 28p)"), ("mix", "Mix (K=11, 55p)")):
    ev = v12_1["variants"][var]
    for cn in CONDS:
        c = ev["conditions"][cn]
        d = c["C1_minus_C0"]
        sc = c["strata"]["platform_within_scrna"]
        rows.append([
            vlab, cn,
            f"{f(c['C0']['mean'],3)} [{f(c['C0']['ci95_mean'][0],3)},{f(c['C0']['ci95_mean'][1],3)}]",
            f"{f(c['C1']['mean'],3)} [{f(c['C1']['ci95_mean'][0],3)},{f(c['C1']['ci95_mean'][1],3)}]",
            f"{f(d['mean'],3)} [{f(d['ci95_mean_boot'][0],3)},{f(d['ci95_mean_boot'][1],3)}]",
            f(d["p_one_sided"], 3),
            f"{100*c['C0']['neg_frac']:.1f}%$\\rightarrow${100*c['C1']['neg_frac']:.1f}%",
            f"{c['abs_rho_row_mean']['C0']['mean_abs']:.2f}$\\rightarrow${c['abs_rho_row_mean']['C1']['mean_abs']:.2f}",
            f"{sc['C0_mean']:.3f}$\\rightarrow${sc['C1_mean']:.3f}",
        ])
    m3 = ev["mean3"]
    dm3 = m3["C1_minus_C0"]
    rows.append([
        vlab, "Mean3",
        f"{f(m3['C0']['mean'],3)} [{f(m3['C0']['ci95_mean'][0],3)},{f(m3['C0']['ci95_mean'][1],3)}]",
        f"{f(m3['C1']['mean'],3)} [{f(m3['C1']['ci95_mean'][0],3)},{f(m3['C1']['ci95_mean'][1],3)}]",
        f"{f(dm3['mean'],3)} [{f(dm3['ci95_mean_boot'][0],3)},{f(dm3['ci95_mean_boot'][1],3)}]",
        f(dm3["p_one_sided"], 3), "--", "--", "--",
    ])
tables.append(table("tabS4",
    "V12-1 universality across eight uniform-OLS cohorts ($W_{\\mathrm{unif}}$) and eleven mixed-pipeline cohorts ($W_{\\mathrm{mix}}$). All 95% CIs are paired cohort-level bootstrap (10,000 resamples drawing $K$ cohorts with replacement as primary sampling units and averaging all off-diagonal pairs with distinct original cohort indices, $\\mathrm{idx}_i\\neq\\mathrm{idx}_j$). Columns: $C_0$, $C_1$, paired $C_1-C_0$, one-sided bootstrap $p$, negative-pair share, mean $|\\rho(S,\\mathrm{row\\ mean})|$, and within-scRNA mean Spearman.",
    ["Variant", "Cond", "$C_0$ [95% CI]", "$C_1$ [95% CI]", "$C_1-C_0$ [95% CI]", "$p_1$", "Neg pairs", "$|\\rho_{\\mathrm{row}}|$", "scRNA $C_0\\to C_1$"],
    rows, align="llccccccc",
    note="Paired cohort bootstrap 95% CIs strictly exclude zero for Rest, Stim48hr and Mean3 in both variants ($p_1=0.015$--$0.022$). Under uniform OLS, within-scRNA agreement flips from negative ($-0.102/-0.175/-0.113$) to positive ($+0.245/+0.317/+0.415$)."))

# S5 -- Closed-form copula audit (4-cohort + 11-cohort 55 pairs) & 13-panel study summary
rows = []
for c in CONDS:
    d4 = closed["conditions"][c]
    a12 = v12_1["variants"]["mix"]["conditions"][c]["arcsin"]
    rows.append([
        c, f(d4["raw"]["in_sample_closed_form"]["pair_r"]), f(d4["raw"]["in_sample_closed_form"]["rmse"]),
        f(d4["raw"]["heldout_targets"]["closed_form"]["pair_r"]),
        f(a12["C0"]["corr_obs_pred"]), f(a12["C0"]["rmse"]),
        f(a12["C1"]["corr_obs_pred"]), f(a12["C1"]["rmse"]),
    ])
for s in panels13["studies"]:
    rows.append([
        f"Study: {s['study']} ({s['n_panels']}p)",
        f(s["mean15"]["C0"]), f(s["mean15"]["C1"]), f(s["between12"]["C0"]),
        f(s["between12"]["C1"]), f(s["within3"]["C1"]), "--", "--",
    ])
rows.append([
    "Study-equal mean (6 studies, 13p)",
    f(panels13["study_equal_mean15"]["C0"]), f(panels13["study_equal_mean15"]["C1"]),
    f(sum(s["between12"]["C0"] for s in panels13["studies"]) / len(panels13["studies"])),
    f(sum(s["between12"]["C1"] for s in panels13["studies"]) / len(panels13["studies"])),
    f(sum(s["within3"]["C1"] for s in panels13["studies"]) / len(panels13["studies"])),
    "--", "--",
])
tables.append(table("tabS5",
    "Closed-form copula prediction audit (top 3 rows: 4-cohort in-sample/held-out and 11-cohort 55-pair $C_0$/$C_1$ $r$ and RMSE) and 13-panel six-study summary (bottom 7 rows: columns 2--6 report $C_0$ mean15, $C_1$ mean15, $C_0$ between12, $C_1$ between12, and $C_1$ within3).",
    ["Condition / Study", "4c $r$ / $C_0$m15", "4c RMSE / $C_1$m15", "4c held $r$ / $C_0$b12", "11c $C_0$ $r$ / $C_1$b12", "11c $C_0$ RMSE / $C_1$w3", "11c $C_1$ $r$", "11c $C_1$ RMSE"],
    rows, align="lccccccc",
    note="Top block: parameter-free $(6/\\pi)\\arcsin(r_{ij}/2)$ achieves $r=0.994$--$0.999$ (4 cohorts) and $r=0.991$--$0.998$ (11 cohorts, 55 pairs; 8 uniform cohorts $r=0.991$--$0.998$). Bottom block: study-equal 13-panel between12 rises from 0.1229 ($C_0$) to 0.3351 ($C_1$), and study-equal mean15 rises from 0.1770 to 0.3639."))

# S6 -- Empirical learning curve vs G-theory (v12 11-cohort + v11b 4-cohort worst-case)
rows = []
for var in ("unif", "mix"):
    Kvar = int(v12_2["variants"][var]["K"])
    for cn in CONDS:
        for sub in ("C0", "C1"):
            x = v12_2["variants"][var]["conditions"][cn][sub]
            emp = x["empirical"]; gt = x["gtheory"]
            k5 = f"{emp['5']['mean']:.3f}/{gt['dstudy']['5']:.3f}" if "5" in emp else "--"
            k70e = f">{Kvar//2}" if x["empirical_K70"] is None else str(x["empirical_K70"])
            rows.append([
                f"v12 {var}", cn, sub,
                f"{emp['1']['mean']:.3f}/{gt['dstudy']['1']:.3f}",
                f"{emp['2']['mean']:.3f}/{gt['dstudy']['2']:.3f}",
                f"{emp['4']['mean']:.3f}/{gt['dstudy']['4']:.3f}",
                k5,
                f"{x['empirical_K50']} / {k70e}",
                f"{gt['K50']} [{gt['K50_ci'][0]},{gt['K50_ci'][1]}] / {gt['K70']} [{gt['K70_ci'][0]},{gt['K70_ci'][1]}]",
                f(x["rmse_emp_vs_theory"], 4),
            ])
for cn in CONDS:
    for sub in ("C0", "C1"):
        g = gfix["conditions"][cn][sub]
        d = g["dstudy_checks"]
        rows.append([
            "v11b 4-coh", cn, sub, "--", "--", "--", "--", "--",
            f"{d['target_50']['K']} / {d['target_70']['K']}", "18/18 pass",
        ])
tables.append(table("tabS6",
    "Empirical learning curves (500 disjoint half-splits) versus G-theory predictions across 11 cohorts ($W_{\\mathrm{mix}}$) and 8 uniform cohorts ($W_{\\mathrm{unif}}$), with 4-cohort worst-case G-theory reference (bottom 6 rows; 18/18 assertions pass). Cells show empirical/theory at $k=1,2,4,5$, empirical $K_{50}/K_{70}$, theory $K_{50}/K_{70}$ [95% CI], and RMSE.",
    ["Panel", "Cond", "Def", "$k=1$", "$k=2$", "$k=4$", "$k=5$", "Emp $K_{50}/K_{70}$", "Theory $K_{50}/K_{70}$", "RMSE"],
    rows, align="lllccccccc",
    note="In 11 cohorts, $C_1$ matches G-theory with RMSE 0.0010--0.0185 and empirically reaches 0.50 in 2--3 cohorts and 0.70 in 4--5 cohorts ($W_{\\mathrm{unif}}$: 2 / 3--4), whereas $C_0$ never reaches 0.70 empirically at $k\\le5$ (theory 7--11). The 4-cohort $C_0$ extrapolation (16--88 / 37--204) reflects a small-sample sign-cancellation worst case; $C_1$ $P_\\perp$ requires 1 cohort at both thresholds."))

# S7 -- J_bar and EB audit
rows = []
for c in CONDS:
    for v in ("C0_raw", "C1_raw", "C0_P", "C1_P", "C1_Pperp"):
        x = rel["conditions"][c][v]
        rows.append([c, v, f(x["J_bar"]), f"[{x['boot_ci'][0]:.4f}, {x['boot_ci'][1]:.4f}]", f(x["obs_mean"]), "yes" if x["inside_ci"] else "no"])
tables.append(table("tabS7",
    "Folded-mean reliability audit $\\bar J$ with 95% bootstrap intervals. All 15 condition-variant cells place $\\bar J$ inside its bootstrap CI; the legacy Fisher-$z$ artifact is eliminated. Fixed EB improvement over $\\lambda=0$: Rest 0.0237, Stim8hr 0.0151, Stim48hr 0.0174.",
    ["Condition", "Variant", "$\\bar J$", "95% CI", "obs mean", "inside"],
    rows, align="llcccc"))

# S8 -- Noise ceiling
rows = []
for c in CONDS:
    h = ceiling["H7"]["C1"]["per_condition"][c]
    d = ceiling["disattenuated"][c]["C1"]
    rows.append([c, f(h["r_median"]), f(d["obs_between12"]), f(d["disatt_between12"]), f(h["disatt_gain"])])
tables.append(table("tabS8",
    "Split-half donor/guide noise ceiling. Overall $C_1$ median split-half reliability is 0.3437 (mean disattenuation gain 0.6041); $C_0$ median is 0.3529 (gain 0.0616). The centered aging plateau ($\\sim$0.35) sits near the Perturb-seq assay reliability ceiling.",
    ["Condition", "median $r$", "obs between12", "disatt between12", "gain"],
    rows, align="ccccc"))

# S9 -- Positive controls
rows = []
age = posctrl["results"]["age"]
for label, key in (("CD4 aging C0", "C0"), ("CD4 aging C1", "C1")):
    vals = [age[key][c]["between_mean"] for c in CONDS]
    rows.append([label, f(sum(vals) / 3), f(vals[0]), f(vals[1]), f(vals[2]), "--"])
age_c1_m3 = sum(age["C1"][c]["between_mean"] for c in CONDS) / 3
for name, lab in (("Th2_Th1", "Th2/Th1"), ("IFN", "IFN"), ("Naive_Memory", "Naive/Memory"), ("Activation", "Activation")):
    p = posctrl["results"]["programs"][name]["C1"]
    vals = [p[c]["between_mean"] for c in CONDS]
    rows.append([lab, f(sum(vals) / 3), f(vals[0]), f(vals[1]), f(vals[2]), f(sum(vals) / 3 - age_c1_m3)])
tables.append(table("tabS9",
    "Positive-control programs and CD4 aging under $C_1$. Th2/Th1 (0.7995), IFN (0.8808), Naive/Memory (0.4882) and Activation (0.3994) bound the achievable cross-cohort correlation on the same Perturb-seq screen.",
    ["Program", "mean3", "Rest", "Stim8hr", "Stim48hr", "diff vs aging"],
    rows, align="lccccc"))

# S10 -- Pure-noise projection null
rows = []
for k in ("permutation", "gaussian", "sum_preserving_gaussian"):
    h = projnull["H5"][k]
    pc = h["per_condition"]
    rows.append([k.replace("_", " "), f(h["mean_C0"]), f(h["mean_C1"]),
                 f(pc["Rest"]["C1_mean"]), f(pc["Stim8hr"]["C1_mean"]), f(pc["Stim48hr"]["C1_mean"])])
tables.append(table("tabS10",
    "Pure-noise projection null. Under $C_1$, all three nulls are near zero (permutation $+0.0043$, Gaussian $-0.0066$, sum-preserving $-0.0056$; overall $-0.0011$). Projection idempotency errors: $2.8\\times10^{-17}$ ($P$), $5.3\\times10^{-16}$ ($P_\\perp$); $P_\\perp \\mathbf{1}$ error $3.5\\times10^{-15}$.",
    ["Null", "$C_0$ mean3", "$C_1$ mean3", "Rest $C_1$", "Stim8hr $C_1$", "Stim48hr $C_1$"],
    rows, align="lccccc"))

# S11 -- Module-specificity ladder
rows = []
for lv in decomp["levels"]:
    vals = []
    for c in CONDS:
        m = decomp["conditions"][c]["V2"]["levels"][lv]["metrics"]
        vals += [m["mean15"], m["between12"]]
    rows.append([lv] + [f(x) for x in vals])
tables.append(table("tabS11",
    "Module-specificity ladder $L_0$--$L_7$. $L_4-L_5=+0.5873$ (Rest), $+0.5832$ (Stim8hr), $+0.5755$ (Stim48hr); mean $+0.5820$ ($p=0.005$), demonstrating strong module specificity above random 10D subspaces ($L_5$).",
    ["Level", "Rest mean15", "Rest between", "Stim8hr mean15", "Stim8hr between", "Stim48hr mean15", "Stim48hr between"],
    rows, align="ccccccc"))

# S12 -- Frozen external gold standards manifest
std_rows = [
    ("GenAge Human", manifest_std["genage_human"]["n"], manifest_std["genage_human"]["n_on_axis"], "FROZEN_genage_human.csv", "Tacutu 2018"),
    ("GenAge Models", manifest_std["genage_models_human"]["n_total"], manifest_std["genage_models_human"]["n_on_axis"], "FROZEN_genage_models_human.csv", "277 non-conflict on axis"),
    ("CellAge", manifest_std["cellage"]["n"], manifest_std["cellage"]["n_on_axis"], "FROZEN_cellage.csv", "Avelar 2020; 370 ind / 475 inh"),
    ("SenMayo", manifest_std["senmayo"]["n"], manifest_std["senmayo"]["n_on_axis"], "FROZEN_senmayo.csv", "Saul 2022"),
    ("Longevity GWAS union", manifest_std["longevity_gwas"]["union"]["n_genes"], manifest_std["longevity_gwas"]["union"]["n_on_axis"], "FROZEN_longevity_gwas_union.csv", "Timmers/Deelen/Zenin"),
    ("Drug targets", manifest_std["drug_targets"]["n_targets"], manifest_std["drug_targets"]["n_on_axis"], "FROZEN_drug_targets.csv", "12 drugs, 21 targets"),
    ("T-cell regulators", manifest_std["tcell_regulators"]["n"], manifest_std["tcell_regulators"]["n_on_axis"], "FROZEN_tcell_regulators.csv", "10 stem, 20 driver"),
]
rows = [[name, str(ntot), str(nonax), esc(fn), manifest_std["frozen_files"].get(fn, {}).get("md5", "--"), note]
        for name, ntot, nonax, fn, note in std_rows]
tables.append(table("tabS12",
    "External gold standards MD5-frozen prior to blind evaluation (reused identically for 4-cohort and 11-cohort blind tests). Nine frozen CSVs, axis $p=5{,}116$.",
    ["Standard", "Total", "On axis", "Frozen file", "MD5", "Note"],
    rows, align="lccccc"))

# S13-S15 -- Suites 2, 3, 4 side-by-side 4-cohort (v11c) and 11-cohort (v12)
def suite_dual_table(label, caption, suite, tests):
    rows = []
    for tname in tests:
        t4 = adaptive["tests"][tname]
        t12 = v12_4["tests"][tname]
        row = [tname.replace("|", " / ")]
        for m4 in ("M0_C0_raw_cons", "M1_C1_cen_cons", "M5_C1_Pperp_V2", "M_AutoAlpha_CV_Multi_mean", "M_Ridge_SVD"):
            row.append(f(mean3_methods(t4, m4)))
        for m12 in ("M0_C0", "M1_C1", "M5_V2", "M_Ridge_SVD_tail"):
            row.append(f(mean3_methods(t12, m12)))
        q4_r = min(t4["conditions"][c]["methods"]["M_Ridge_SVD"]["bh_q"] for c in CONDS)
        q12_c1 = min(v12_4["bh"][suite][f"{tname}|{c}|M1_C1"]["q"] for c in CONDS)
        row += [f(q4_r, 4), f(q12_c1, 4)]
        rows.append(row)
    tables.append(table(label, caption,
        ["Test", "4c $M_0$", "4c $M_1$", "4c $M_5$", "4c AA", "4c Ridge", "11c $M_0$", "11c $M_1$", "11c $M_5$", "11c Ridge", "4c min $q$", "11c min $q$"],
        rows, align="lccccccccccc"))

suite_dual_table("tabS13",
    "Suite 2 frozen systemic aging standards: mean3 AUROC side-by-side for 4-cohort (v11c) and 11-cohort (v12). Both are completely null under BH FDR: 4-cohort primary 0/192 (min $q=0.1492$), 11-cohort 0/168 (min $q=0.0839$).",
    "S2", ["genage_human|abs", "genage_models|twoclass_pro_vs_anti", "genage_models|pro_vs_bg", "genage_models|anti_vs_bg",
           "cellage|twoclass_inhibits_vs_induces", "cellage|inhibits_vs_bg", "cellage|induces_vs_bg", "senmayo|abs"])
suite_dual_table("tabS14",
    "Suite 3 longevity GWAS and drug-target standards: mean3 AUROC for 4-cohort (v11c) and 11-cohort (v12). Both are completely null under BH FDR: 4-cohort primary 0/144 (min $q=0.5677$), 11-cohort 0/126 (min $q=0.6766$).",
    "S3", ["gwas_union|abs", "gwas_timmers|abs", "gwas_deelen|abs", "gwas_zenin|abs", "drug_targets|dir_neg", "drug_targets|abs"])
suite_dual_table("tabS15",
    "T-cell-specific regulator standards (Suite 4): 3-condition mean AUROC for 4-cohort and 11-cohort panels. In 4 cohorts, M\\_Ridge\\_SVD clears driver family-level BH $q<0.05$ in all 3 conditions ($q=0.0353/0.0353/0.0490$) while M\\_AutoAlpha\\_CV\\_Multi\\_mean sits at the boundary ($0.0353/0.0353/0.0522$). In 11 cohorts (22/84 tests $q<0.05$, min $q=0.0140$), equal-weight $C_1$ passes all 3 conditions (Rest 0.7196 $q=0.0140$, Stim8hr 0.6698 $q=0.0395$, Stim48hr 0.6483 $q=0.0496$), whereas single-source hard projection $M_5$ collapses at Stim8hr (0.5861, $q=0.2246$).",
    "S4", ["tcell|driver_vs_bg", "tcell|stem_vs_bg", "tcell|twoclass_stem_vs_driver", "tcell|abs"])

# S16 -- Corrected two-class universe (pos U neg) across 4-cohort and 11-cohort
rows = []
for tname in ("tcell|twoclass_stem_vs_driver", "genage_models|twoclass_pro_vs_anti", "cellage|twoclass_inhibits_vs_induces"):
    t4 = adaptive["tests"][tname]; t12 = v12_4["tests"][tname]
    suite = t12["suite"]
    q4_min = min(t4["conditions"][c]["methods"][m]["bh_q"] for c in CONDS for m in t4["conditions"]["Rest"]["methods"])
    q12_min = min(v12_4["bh"][suite][f"{tname}|{c}|{m}"]["q"] for c in CONDS for m in t12["conditions"]["Rest"]["methods"])
    rows.append([
        tname.replace("|", " / "),
        f(mean3_methods(t4, "M1_C1_cen_cons")), f(mean3_methods(t4, "M5_C1_Pperp_V2")),
        f(mean3_methods(t4, "M_AutoAlpha_CV_Multi_mean")), f(mean3_methods(t4, "M_Ridge_SVD")), f(q4_min, 4),
        f(mean3_methods(t12, "M1_C1")), f(mean3_methods(t12, "M5_V2")), f(mean3_methods(t12, "M_Ridge_SVD_tail")), f(q12_min, 4),
    ])
tables.append(table("tabS16",
    "Corrected two-class universe (positive $\\cup$ negative, not the full target universe) for 4-cohort and 11-cohort analyses. No two-class test passes BH $q<0.05$ (4-cohort primary min $q=0.1079$, 0/72). Representative 4-cohort T-cell stem-vs-driver AUROCs: $C_1$ 0.5359/0.7056/0.6722 vs $M_5$ Stim8hr 0.5167.",
    ["Test", "4c $C_1$", "4c $M_5$", "4c AA", "4c Ridge", "4c min $q$", "11c $C_1$", "11c $M_5$", "11c Ridge", "11c min $q$"],
    rows, align="lccccccccc"))

# S17 -- Suite 1 (4-cohort 12 settings)
rows = []
for setting in sorted(suite1["settings"].keys()):
    d = suite1["settings"][setting]
    pr = d["predictors"]
    rows.append([
        setting.replace("|", " / "), str(d["n_targets"]),
        f(pr["C0_3"]["spearman"]), f(pr["C1_3"]["spearman"]),
        f(pr["shrink_0.5"]["spearman"]), f(pr["randsub_ens"]["spearman"]),
        f(adaptive["suite1"]["M_AutoAlpha_CV_Multi_mean"]["per_setting"].get(setting)),
        f(adaptive["suite1"]["M_Ridge_SVD"]["per_setting"].get(setting)),
    ])
tables.append(table("tabS17",
    "Suite 1 asymmetric held-out prediction (4 cohorts, 12 settings). Mean12: $C_0$ 0.3357, $C_1$ 0.4586, AutoAlpha 0.4944, Ridge 0.4626 ($+0.0040$ vs $C_1$). Held-out CIMA mean3: $C_1$ 0.3020, $M_5$ 0.1676 ($-0.1343$), Ridge 0.3044 ($+0.0024$).",
    ["Setting", "$n$", "$C_0$", "$C_1$", "shrink0.5", "RandSub", "AutoAlpha", "Ridge"],
    rows, align="lccccccc"))

# S18 -- 11-cohort LOCO (V12-3) + V12-5 split-half out-of-sample extrapolation
rows = []
for var in ("unif", "mix"):
    ev = v12_3["variants"][var]["conditions"]
    for pm, plab in (("C0_cons", "$C_0$ cons"), ("C1_cons", "$C_1$ cons"), ("C1_reliability_wt", "$C_1$ rel-wt"),
                     ("Soft_MultiMod_CV", "Soft_CV"), ("M_Ridge_SVD_tail", "Ridge_tail"), ("M5_V2", "$M_5$ (V2)")):
        vals = [sum(ev[cn][h]["predictors"][pm]["spearman"] for h in ev[cn]) / len(ev[cn]) for cn in CONDS]
        cima = (sum(ev[cn]["CIMA_CD4"]["predictors"][pm]["spearman"] for cn in CONDS) / 3.0) if var == "mix" else None
        rows.append([f"LOCO {var}", plab, f(vals[0]), f(vals[1]), f(vals[2]), f(sum(vals)/3), f(cima)])
for cn in CONDS:
    b = v12_5["conditions"][cn]["baseline"]; o = v12_5["conditions"][cn]["operators"]; fx = v12_5f["conditions"][cn]
    rows.append([
        f"V12-5 {cn}", "Extrapolation",
        f(b["ga_c0_cons_pred"]["mean"], 3), f(b["ga_c1_cons_pred"]["mean"], 3),
        f(o["ridge_tail"]["pred_vs_truth"]["mean"], 3), f(o["ridge_tail"]["gb_cross_consistency"]["mean"], 3),
        f"{fx['soft_proj_alpha1']['pred_vs_truth']['mean']:.3f}/{fx['soft_proj_alpha1']['gb_cross_consistency']['mean']:.3f}",
    ])
tables.append(table("tabS18",
    "Large-scale LOCO (V12-3, top 12 rows: Rest/Stim8hr/Stim48hr/mean3 and held-out CIMA) and truly out-of-sample V12-5 split-half extrapolation (bottom 3 rows, 100 random $K_A=5\\to K_B=6$ splits: columns 3--7 show $G_A$ $C_0$ pred, $G_A$ $C_1$ pred, Ridge\\_tail pred, Ridge\\_tail $G_B$ consistency, and Soft pure-proj $\\alpha=1$ pred/consistency).",
    ["Block", "Method", "Rest / $G_A C_0$", "8hr / $G_A C_1$", "48hr / Ridge", "Mean3 / $G_B$ cons", "CIMA / Soft($\\alpha=1$)"],
    rows, align="llccccc",
    note="In 11-fold LOCO ($K=11$), $C_1$ consensus reaches 0.5267--0.6122 (CIMA 0.8144--0.8431), whereas $M_5$ collapses to 0.2899--0.4290 (CIMA 0.3462--0.4718). In V12-5 ($K_A=5\\to K_B=6$), Ridge\\_tail outperforms $G_A$ $C_1$ on unseen $G_B$ (+0.035 Rest, +0.036 Stim8hr, +0.027 Stim48hr) while raising $G_B$ consistency from 0.330--0.399 to 0.928--0.945; GD zero-$\\lambda$ degeneracy occurs in 22%--31% of $K_A=5$ splits."))

# S19 -- v11c 10-level Pareto frontier
rows = []
for a in ("0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.85", "1.0"):
    v = frontier["frontier"]["V2"][a]; m = frontier["frontier"]["MultiCohort"][a]
    rows.append([a,
                 f(v["summary3"]["r_between_mean3"]), f(v["suite1"]["mean12"]), f(v["suite1"]["CIMA_mean3"]), f(v["summary3"]["tcell_driver_auroc_mean3"]),
                 f(m["summary3"]["r_between_mean3"]), f(m["suite1"]["mean12"]), f(m["suite1"]["CIMA_mean3"]), f(m["summary3"]["tcell_driver_auroc_mean3"])])
tables.append(table("tabS19",
    "Ten-level compression--fidelity Pareto frontier (v11c, 4 cohorts) for single-source V2 and multi-cohort MultiCohort bases. All4\\_SVD ($r=3$): $r=0.5182$, Suite1 0.4586, CIMA 0.3020, driver 0.6887; All4\\_SVD ($r=2$): $r=0.6610$, Suite1 0.4647, CIMA 0.3013, driver 0.6893; RandSub: $r=0.2057$, Suite1 0.2377, CIMA 0.2866, driver 0.5133.",
    ["$\\alpha$", "V2 $r$", "V2 S1", "V2 CIMA", "V2 driver", "Multi $r$", "Multi S1", "Multi CIMA", "Multi driver"],
    rows, align="ccccccccc"))

# S20 -- v11c leakage-free adaptive shrinkage full blind test (all 14 methods + params note)
rows = []
for m in adaptive["consistency"].keys():
    cons = adaptive["consistency"][m]
    s1 = adaptive["suite1"].get(m, {})
    anc = adaptive["anchors"].get(m, {})
    anc_mean = sum(float(anc[c]["raw"]) for c in CONDS) / 3 if anc else None
    drv = adaptive["tests"]["tcell|driver_vs_bg"]
    drv_vals = [drv["conditions"][c]["methods"][m]["auroc"] for c in CONDS]
    drv_q = [drv["conditions"][c]["methods"][m]["bh_q"] for c in CONDS]
    tc_mean = mean3_methods(adaptive["tests"]["tcell|twoclass_stem_vs_driver"], m)
    drug_mean = mean3_methods(adaptive["tests"]["drug_targets|dir_neg"], m)
    rows.append([m, f(cons["mean3_r_between"]), str(cons["Rest"]["gtheory"]["K50"]),
                 f(s1.get("mean12")), f(s1.get("CIMA_mean3")), f(anc_mean),
                 f(sum(drv_vals)/3), "/".join(f(q, 3) for q in drv_q), f(tc_mean), f(drug_mean)])
tables.append(table("tabS20",
    "Leakage-free adaptive blind test (v11c, 4 cohorts, all 14 methods). Ridge parameters from training SVD: $r=3$ (Suite 1 folds $r=2$), $\\sigma^2_{\\mathrm{noise}}=0.467504$, $\\lambda=[0.7624,0.4971,0.2637]$, $\\lambda_\\perp=0$. M\\_Ridge\\_SVD clears driver BH $q<0.05$ in all 3 conditions (0.035/0.035/0.049) with zero CIMA loss while M\\_AutoAlpha\\_CV\\_Multi\\_mean sits right at the boundary (0.035/0.035/0.052); its $r_{\\mathrm{between}}=0.7848$ includes in-sample rank reduction (leakage-free evidence: Suite 1, Suite 4 and V12-5).",
    ["Method", "$r_{\\mathrm{between}}$", "$K_{50}$", "Suite1", "CIMA", "Anchor", "Driver", "Driver BH $q$", "Twoclass", "Drug"],
    rows, align="llcccccccc"))

# S21 -- LOMO attribution
rows = []
for mod, lo in zip(lomo["modules"], lomo["lomo"]):
    rows.append([esc(mod["module"]), str(mod["n_genes"]), f(mod["soundlife_exclusive_ratio"]),
                 f(mod["rbar_stability"]), f(lo["delta_cima_mean3"]), f(lo["driver_delta_stim8hr"]),
                 f(lo["delta_cima_by_condition"]["Rest"]), f(lo["delta_cima_by_condition"]["Stim8hr"]), f(lo["delta_cima_by_condition"]["Stim48hr"])])
tables.append(table("tabS21",
    "V2 ten-module provenance and leave-one-module-out (LOMO) attribution ($\\Delta$Rest, $\\Delta$Stim8c, $\\Delta$Stim48 denote condition-specific CIMA deltas; $\\Delta$Stim8 denotes Stim8hr T-cell driver AUROC delta). Removing CD4\\_MEMORY\\_DOWN restores CIMA ($+0.0765$) with negligible Stim8hr driver effect ($-0.0006$); removing CD4\\_NAIVE\\_DOWN improves both CIMA ($+0.0310$) and Stim8hr driver ($+0.0226$, 0.5624 to 0.5850); CD8\\_SPECIFIC\\_UP is protective ($-0.0762$ / $-0.0256$). Full V2: CIMA 0.1676, Stim8hr driver 0.5624.",
    ["Module", "Genes", "SL excl.", "$\\bar r$ stab.", "$\\Delta$CIMA", "$\\Delta$Stim8", "$\\Delta$Rest", "$\\Delta$Stim8c", "$\\Delta$Stim48"],
    rows, align="lcccccccc"))

# S22 -- GSE179609 underpowered negative control
rows = []
power = gse["power"]
for sub in ("CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"):
    p = power[sub]
    vals = [gse["conditions"]["Rest"][v][sub]["all"] for v in ("C0", "C1", "C1_Pperp")]
    rows.append([sub, str(p["n_donors"]), f(p["r_half_donor_split"]), f(p["r_full_sb"]),
                 f(vals[0]), f(vals[1]), f(vals[2]), f(p["rho_min_observed_80pct"]),
                 f(p["observed_C1_all"]), f(p["observed_C1_tf"])])
tables.append(table("tabS22",
    "Underpowered negative cohort GSE179609 ($n=17/18/17$ donors). Although the 4,763-gene axis gives an observed detection threshold of $\\rho=0.0392$ at 80% power, donor split-half reliability is near zero ($r_{\\mathrm{half}}=-0.0290$ to $+0.0146$; full-cohort Spearman--Brown $r_{\\mathrm{full}}\\le 0.0289$), severely attenuating any true correlation.",
    ["Subset", "Donors", "$r_{\\mathrm{half}}$", "$r_{\\mathrm{full}}$", "$C_0$ Rest", "$C_1$ Rest", "$C_1P_\\perp$", "min $\\rho$", "obs $C_1$ all", "obs $C_1$ TF"],
    rows, align="lccccccccc"))

# S23 -- apt v0.6.0 CLI
OPT = r"\texttt{-{}-"
cli_rows = [
    ("fit-ols", "donor-level OLS age-effect signature (age10 + sex [+ batch]) from expression + metadata", OPT + "counts}, " + OPT + "age-col}, " + OPT + "sex-col}, " + OPT + "out}"),
    ("ctrl-bin", "$B$-bin expression-stratified shift-invariance projection ($H_B$; $B=25$ default)", OPT + "expr-axis}, " + OPT + "n-bins}, " + OPT + "out}"),
    ("c-oblique", "FWL $C$-metric oblique deconfounding (zero linear score-space covariance vs Euclidean)", OPT + "eps}, " + OPT + "out}"),
    ("perturb-gls", "Theorem 1 Unified-PerturbGLS (Exact strictly convex NNQP via Cholesky + NNLS, zero-leakage internal LOO-CV $\\lambda$)", OPT + "mode} offdiag/comm, " + OPT + "bins} 25, " + OPT + "nuisance}, " + OPT + "out}"),
    ("matrix", "raw vs module-projected cross-source Spearman; " + OPT + "modules}, " + OPT + "center} none/weights/rows", OPT + "center}, " + OPT + "modules}, " + OPT + "out}"),
    ("arcsin", "closed-form $(6/\\pi)\\arcsin(r/2)$ prediction from $C=\\mathrm{cov}(A)$ (Main Eq. (4))", OPT + "center}, " + OPT + "out}"),
    ("module", "strict $P$ and zero-mean $P_\\perp$ projection plus prediction", "modules, " + OPT + "center}, " + OPT + "out}"),
    ("null", "shared gene-permutation null", OPT + "n}, " + OPT + "seed}, " + OPT + "center}"),
    ("audit", "per-signature $\\sum w$, pos share, $u_1$ energy, row-mean Spearman, $C_0$ vs $C_1$, $P$ vs $P_\\perp$, null", OPT + "modules}, " + OPT + "n-perm}, " + OPT + "center}, " + OPT + "out}"),
    ("reliability", "fold-mean reliability $\\bar J$ + bootstrap CI", OPT + "splits}, " + OPT + "n-boot}, " + OPT + "center}"),
    ("eb", "empirical-Bayes consensus with anchor", OPT + "anchor}, " + OPT + "se2-method}, " + OPT + "center}"),
    ("envelope", "design-envelope simulation", "spectrum, " + OPT + "n-rep}"),
    ("selftest", "built-in toy check", "none"),
]
tables.append(table("tabS23",
    "apt v0.6.0 (age-perturb-transfer / apt-transfer) command-line interface and verification summary. All subcommands are implemented in apt.py, unified\\_gls\\_nnqp.py and perturb\\_gls.py; gene-level centering is available via \\texttt{-{}-center}; the ridge\\_svd helper implements Supplementary Note S8 (Eq. S1). Package version 0.6.0; Python $\\ge 3.9$ (numpy, scipy, pandas); all 14 unit and end-to-end CLI tests (incl. KKT $<10^{-12}$, non-expansive bound and exact noise zeroing) pass.",
    ["Subcommand", "Purpose", "Key options"],
    [[esc(a), t(b), t(c)] for a, b, c in cli_rows], align="lll", resize=True))

# S24 -- v18_FINAL_FREEZE_MANIFEST.json (88 files)
v18_entries = [e for e in freeze["files"] if e["role"] in ("v18_polish", "v17_core_solver")]
v17_entries = [e for e in freeze["files"] if e["role"] == "v17_closure"]
v16_entries = [e for e in freeze["files"] if e["role"] == "v16_unified"]
v15_entries = [e for e in freeze["files"] if e["role"] == "v15_validation"]
v14_entries = [e for e in freeze["files"] if e["role"] == "v14_method"]
v13_entries = [e for e in freeze["files"] if e["role"] == "v13_rescue"]
v12_entries = [e for e in freeze["files"] if e["role"] == "v12_frozen"]
rows = [[esc(e["path"]), str(e["bytes"]), e["md5"], esc(e["role"].replace("v13_rescue", "v13_validation"))]
        for e in (v18_entries + v17_entries + v16_entries + v15_entries + v14_entries + v13_entries + v12_entries)]
tables.append(table("tabS24",
    f"Final freeze manifest (1 v18\\_polish, 1 v17\\_core\\_solver, 2 v17\\_closure, 4 v16\\_unified, 4 v15\\_validation, 6 v14\\_method, 8 v13\\_validation and 8 v12\\_frozen files out of {freeze['n_files']} total frozen files, {freeze['total_bytes']:,} bytes; remaining 54 files cover background\\_panel [7], v11\\_frozen [30], v11b\\_frozen [13], v11c\\_frozen [4]; schema {freeze['schema']}). Printed column displays MD5 hashes; complete MD5 and SHA256 checksums for all {freeze['n_files']} files are stored in 03\\_results/v18\\_polish/v18\\_FINAL\\_FREEZE\\_MANIFEST.json and SHA256SUMS.txt.",
    ["Path", "Bytes", "MD5", "Role"],
    rows, align="lrlc"))

# S25 -- V13-1: 10-operator benchmark + a_bar physical/biological anatomy
rows = []
for op in v13_1["zhu_mean3_summary"]["mix"]:
    zm = v13_1["zhu_mean3_summary"]["mix"][op]
    zu = v13_1["zhu_mean3_summary"]["unif"][op]
    su = v13_1["screens"]["Song2025|Untreated"]["variants"]["mix"][op]["mean_spearman"]
    sa = v13_1["screens"]["Song2025|Activated"]["variants"]["mix"][op]["mean_spearman"]
    pc = v13_1["posctrl_retention"][op]
    rows.append([op, f(zm["mean3_spearman"]), f"{100*zm['mean3_neg_frac']:.1f}%", f(zm["mean3_loco_vs_c1"]),
                 f(zu["mean3_spearman"]), f(0.5*(su+sa)),
                 f"{zm['suite4_driver_mean3']:.4f} ({zm['suite4_driver_n_bh_lt05']}/3)",
                 f"{pc['IFN']:.3f}/{pc['Th2_Th1']:.3f}/{pc['Naive_Memory']:.3f}/{pc['Activation']:.3f}"])
# Append compact a_bar anatomy rows at bottom of S25
for sk, cv in v13_1["abar_anatomy"].items():
    s4 = cv.get("abar_predicts_suite4_driver")
    s4s = f"{s4['auroc_signed_neg']:.3f}/{s4['auroc_abs']:.3f}" if s4 else "--"
    ga = cv.get("abar_predicts_genage_human_abs_auroc")
    gas = f"{ga:.3f}" if ga is not None else "--"
    rows.append([f"a_bar: {sk}", f"E={100*cv['abar_energy_frac_of_A']:.2f}%",
                 f"u1={cv['corr_abar_vs_u1_raw_abs']['abs_pearson']:.3f}",
                 f"pca={cv['corr_abar_vs_u1_pca_abs']['abs_pearson']:.3f}",
                 f"L2={cv['corr_abs_abar_vs_l2']['pearson']:.3f}",
                 f"NM={cv['corr_abar_vs_posctrl_C1']['Naive_Memory']['spearman']:+.3f}",
                 f"S4={s4s}", f"GenAge={gas}"])
tables.append(table("tabS25",
    "V13-1 ten-operator benchmark (top) and $\\bar a_t$ physical/biological anatomy (bottom). Built-in assertions confirm Systema column centering (B1 vs B0) and double centering (B4 vs B3) are strictly rank-identical across all 10 Zhu/Song screen $\\times$ pipeline settings ($\\max|\\Delta\\rho|=0.0<10^{-12}$).",
    ["Operator / Panel", "Zhu mix / E", "neg% / |r(a,u1)|", "LOCO / u1_pca", "Unif / r(|a|,L2)", "Song / rho(a,NM)", "S4 drv (BH)", "PosCtrl (IFN/Th2/NM/Act) / GenAge"],
    rows, align="lccccccc"))

# S26 -- V13-2: Pure Within-Naive / Within-Memory panels, 4-vector residualization & Suite 4 specificity
rows = []
for pname, pshort in [("Within_Naive_CD4", "Within-Naive"), ("Within_Memory_CD4", "Within-Memory")]:
    for cn in CONDS:
        r = v13_2["subpop_c0_vs_c1"][pname][cn]
        d = r["suite4_driver_C1"]
        rows.append([f"{pshort} (K={r['K']}) {cn}", f(r["C0_mean"]), f(r["C1_mean"]),
                     f"{r['C1_minus_C0']['mean']:+.4f} (p1={r['C1_minus_C0']['p_one_sided']:.3f})",
                     f"{100*r['C0_neg_frac']:.0f}%->{100*r['C1_neg_frac']:.0f}%",
                     f"{d['auroc']:.4f} (pD={d['perm_p_dual_expr_l2']:.4f})", f(r["score_spearman_vs_11c_CD4all_C1"])])
for rn in ["C1_unresidualized", "C1_resid_NM_dense", "C1_resid_Activation", "C1_resid_NM_and_Activation"]:
    r0, r8, r48 = [v13_2["residualization_results"][c][rn] for c in CONDS]
    rows.append([rn, "--", f"{r0['cross_cohort_mean']:.3f}/{r8['cross_cohort_mean']:.3f}/{r48['cross_cohort_mean']:.3f}",
                 f"ret {100*r0['retention_vs_C1']:.0f}-{100*r48['retention_vs_C1']:.0f}%", "--",
                 f"{r0['suite4_driver']['auroc']:.3f}/{r8['suite4_driver']['auroc']:.3f}/{r48['suite4_driver']['auroc']:.3f} (8h pD={r8['suite4_driver']['perm_p_dual_expr_l2']:.3f})",
                 f(r8["score_spearman_vs_C1"])])
for bn, blab in [("PosCtrl_IFN", "Spec: PosCtrl IFN"), ("PosCtrl_Th2_Th1", "Spec: PosCtrl Th2/Th1"),
                 ("PosCtrl_Activation_Hallmark", "Spec: PosCtrl Activation"),
                 ("PosCtrl_MemoryMinusNaive_comb", "Spec: PosCtrl Memory-Naive")]:
    b0, b8, b48 = [v13_2["suite4_specificity_benchmark"][c][bn] for c in CONDS]
    rows.append([blab, "--", "--", "--", "--",
                 f"{b0['driver_neg_sign']['auroc']:.3f}/{b8['driver_neg_sign']['auroc']:.3f}/{b48['driver_neg_sign']['auroc']:.3f} (pD={b0['driver_neg_sign']['perm_p_dual_expr_l2']:.3f}/{b8['driver_neg_sign']['perm_p_dual_expr_l2']:.3f}/{b48['driver_neg_sign']['perm_p_dual_expr_l2']:.3f})",
                 f"{b8['score_spearman_vs_CD4_aging_11c']:+.3f}"])
tables.append(table("tabS26",
    "V13-2 cell-state composition confounding audit: pure Within-Naive CD4+ ($K=6$, 2,389 donors: ImmVar, SoundLife, ImmuNexUT, Wells, AIDA, OneK1K) and Within-Memory CD4+ ($K=5$, 1,910 donors) panels, four-vector orthogonal residualization (10.97% variance removed), and Suite 4 positive-control specificity benchmark (pD = 25-bin dual expr $\\times$ $\\|a_t\\|_2$ permutation $p$).",
    ["Panel / Analysis", "C0", "C1 (or R/8/48)", "Delta / Retention", "neg%", "Suite 4 driver (p_dual)", "rho vs 11c"],
    rows, align="lcccccc"))

# S27 -- V13-3: Breaking 11c C0≈C1 paradox, 25-bin dual perm + Boot CI, and 7 external T-cell gold standards
rows = []
for cn in CONDS:
    k1 = v13_3["single_cohort_K1"][cn]
    ss = v13_3["same_sign_and_smallK_subsets"][cn]
    rows.append([f"K=1 (11 coh) {cn}", f"{k1['C0_mean']:.4f}+/-{k1['C0_sd']:.4f}", f"{k1['C1_mean']:.4f}+/-{k1['C1_sd']:.4f}",
                 f"VarRatio={k1['variance_reduction_ratio_VarC0_over_VarC1']:.2f}x",
                 f"flips {k1['C0_n_sign_flip_lt050']}->{k1['C1_n_sign_flip_lt050']}",
                 f"pos6 {ss['pos6_sumw_gt0']['C0_auroc']:.3f}->{ss['pos6_sumw_gt0']['C1_auroc']:.3f}",
                 f"neg5 {ss['neg5_sumw_lt0']['C0_auroc']:.3f}->{ss['neg5_sumw_lt0']['C1_auroc']:.3f}"])
for kk in ["random_K2", "random_K3", "random_K4"]:
    e8 = v13_3["same_sign_and_smallK_subsets"]["Stim8hr"][kk]
    rows.append([f"Stim8hr {kk} (200x)", f"{e8['C0_mean']:.4f} (q05={e8['C0_q05_worst']:.3f})",
                 f"{e8['C1_mean']:.4f} (q05={e8['C1_q05_worst']:.3f})",
                 f"VarRatio={e8['var_ratio_C0_over_C1']:.2f}x",
                 f"flips {100*e8['C0_frac_lt050']:.1f}%->0.0%", "--", "--"])
for std, sv in v13_3["external_tcell_standards"].items():
    cs = sv["conditions"]; npos = cs["Rest"]["n_pos_on_screen"]
    def _em(grp, m):
        vs = [cs[c][grp][m]["auroc_abs"] for c in CONDS]
        p = min(cs[c][grp][m]["perm_p_dual_expr_l2"] for c in CONDS)
        return sum(vs)/3.0, p
    m0, p0 = _em("11_cohort", "M0_C0"); m1, p1 = _em("11_cohort", "M1_C1")
    m5, p5 = _em("11_cohort", "M5_V2"); mr, pr = _em("11_cohort", "Ridge_tail")
    m1_4, _ = _em("4_cohort", "M1_C1")
    rows.append([f"Ext: {std} (n={npos})", f"11c C0={m0:.4f}", f"11c C1={m1:.4f} (pD={p1:.4f})",
                 f"11c M5={m5:.4f} (pD={p5:.4f})", f"11c Ridge={mr:.4f} (pD={pr:.4f})",
                 f"4c C1={m1_4:.4f}", "independent"])
tables.append(table("tabS27",
    "V13-3 Suite 4 paradox resolution (single-cohort K=1, pos6/neg5 same-sign subsets, random K=2..4 draws) and seven independent external T-cell functional standards (11-cohort and 4-cohort mean3 AUROC with 25-bin dual expr $\\times$ $\\|a_t\\|_2$ permutation $p$). Full 2,000-draw target bootstrap 95% CIs for 30-gene Suite 4 are in v13\\_3\\_suite4\\_audit.json (11c C1 Rest 0.7196 [0.561, 0.848], pD=0.0005; Stim8hr 0.6698 [0.535, 0.798], pD=0.0060; Stim48hr 0.6483 [0.512, 0.796], pD=0.0075).",
    ["Audit / External Standard", "C0 / 11c C0", "C1 / 11c C1", "VarRatio / 11c M5", "Flips / 11c Ridge", "pos6 / 4c C1", "neg5 / Scope"],
    rows, align="lcccccc"))

# S28 -- V13-3: 30/30 Live PubMed API verified PMID provenance table (grouped by the 7 unique PMIDs)
by_pmid = {}
for r in pmid_rows:
    pm = r["frozen_pmid"]
    by_pmid.setdefault(pm, []).append(r)
rows = []
for pm, grp in sorted(by_pmid.items()):
    r0 = grp[0]
    genes_str = ", ".join(x["gene"] for x in grp)
    cls_str = ", ".join(sorted(set(x["class"].replace("_", " ") for x in grp)))
    title_s = r0["frozen_pmid_title"]
    if len(title_s) > 78:
        title_s = title_s[:75] + "..."
    rows.append([pm, f"{r0['frozen_pmid_journal']} ({r0['frozen_pmid_pubdate']})", title_s,
                 str(len(grp)), genes_str, "Verified (0 Zhu)"])
tables.append(table("tabS28",
    "Live NCBI PubMed API (esummary) provenance verification of all 30/30 frozen Suite 4 T-cell regulator genes across 7 unique PMIDs (verified\\_tcell\\_regulators\\_provenance.csv). Every PMID exists in PubMed and directly supports T-cell stemness, exhaustion or senescence biology; zero genes originate from Zhu 2026.",
    ["PMID", "Journal (Date)", "Verified PubMed Title", "Genes", "Gene List", "Status"],
    rows, align="lllcll"))

# S29 -- V13-4: Non-circular OOS G-theory, continuous K=2..10 phase diagram, 9 sensitivity checks, Bootstrap coverage & t3 Copula
rows = []
for var in ["mix", "unif"]:
    for cn in CONDS:
        v0 = v13_4["noncircular_gtheory"][var][cn]["C0"]
        v1 = v13_4["noncircular_gtheory"][var][cn]["C1"]
        ks_ = sorted(v1["per_k"].keys(), key=int)
        covs = "/".join(f"{100*v1['per_k'][k]['pred_95pct_band_coverage_of_unseen']:.0f}%" for k in ks_)
        rows.append([f"OOS G-theory {var} {cn} ({v1['K_fit']}->{v1['K_eval']})", f"C0={v0['mean_curve_oos_rmse']:.4f}",
                     f"C1={v1['mean_curve_oos_rmse']:.4f}", f"cov95={covs}", "--", "--"])
km3 = v13_4["continuous_K_phase_diagram"]["mean3"]
for k in range(2, 11):
    v = km3[str(k)]
    rows.append([f"K-phase K={k} (test {11-k})", f"C0={v['C0_cons']:.4f}", f"C1={v['C1_cons']:.4f}",
                 f"Soft={v['Soft_Multi_a05']:.4f}", f"Ridge={v['Ridge_tail']:.4f} ({v['Ridge_minus_C1_mean3']:+.4f})",
                 f"M5={v['M5_V2']:.4f} (-{v['C1_minus_M5_mean3']:.3f})"])
sc = v13_4["sensitivity_checks"]
for lbl, obj in [
    ("Sens: High-rel K=8 (drop r_half<0.2)", sc["high_reliability_K8_drop_rhalf_lt02"]["mean3"]),
    ("Sens: Drop Lupus+OneK1K K=9", sc["drop_Lupus_and_OneK1K_K9"]["mean3"]),
    ("Sens: Drop scRNA (K=5)", sc["leave_one_platform_out"]["drop_scRNA-seq"]["mean3"]),
    ("Sens: Drop microarray (K=7)", sc["leave_one_platform_out"]["drop_microarray"]["mean3"]),
    ("Sens: Drop European / Asian / Mixed", sc["leave_one_ancestry_out"]["drop_Asian"]["mean3"]),
]:
    rows.append([lbl, f"C0={obj['C0_mean']:.4f}", f"C1={obj['C1_mean']:.4f}",
                 f"diff={obj['diff_mean']:+.4f} (p1={obj['diff_p_one_sided']:.3f})",
                 f"neg {100*obj['C0_neg_frac']:.0f}%->{100*obj['C1_neg_frac']:.0f}%", "robust"])
bc = v13_4["bootstrap_coverage_and_jackknife"]
t3 = v13_4["copula_nongaussian_stress"]["synthetic_heavy_tail_t3"]
rows.append(["Stat: 500-rep Boot cov & Exact perm",
             f"cov_diff={100*bc['synthetic_coverage_500reps']['empirical_95ci_coverage_diff']:.1f}%",
             f"cov_C1={100*bc['synthetic_coverage_500reps']['empirical_95ci_coverage_C1']:.1f}%",
             f"exact mix p={bc['real_mix_mean3_jackknife_and_exact_perm']['exact_cohort_signflip_p_one_sided']:.4f}",
             f"unif p={bc['real_unif_mean3_jackknife_and_exact_perm']['exact_cohort_signflip_p_one_sided']:.4f}",
             f"t3 r={t3['C1']['r_obs_pred']:.4f}/RMSE={t3['C1']['rmse']:.4f}"])
tables.append(table("tabS29",
    "V13-4 statistical robustness: non-circular out-of-sample G-theory (200 disjoint splits), continuous $K=2$--10 phase diagram (mean3), cohort/platform/ancestry sensitivity audits, 500-replicate paired distinct-pair bootstrap coverage, exact $2^K$ cohort sign-flip permutation, and heavy-tailed $t_3$ copula stress test. Platform $\\sum w_g$ independence: Fisher $p=0.5671$, Mann--Whitney $p=0.2571$; nonlinear vs linear age Zhu Rest score $r=0.994$--0.999; GSE56033 has exactly 1 donor $<18$ (age 9) and GSE214546 has 16 pediatric donors (ages 11--12).",
    ["Audit / Regime", "C0 / Metric 1", "C1 / Metric 2", "Soft / Delta / p", "Ridge / Perm", "M5 / Stress"],
    rows, align="lccccc"))

# S30 -- V13-5: Song 2025 (5,083 targets) & 5 independent CD8+ T-cell aging cohorts
rows = []
for var in ["mix", "unif"]:
    for cl in ["Untreated", "Activated"]:
        r = v13_5["song2025_cd4_11cohorts"][var][cl]
        rows.append([f"Song 2025 {var} (K={r['K']}) {cl}", f(r["C0_mean"]), f(r["C1_mean"]),
                     f"{r['C1_minus_C0']['mean']:+.4f} (p1={r['C1_minus_C0']['p_one_sided']:.3f})",
                     f"{100*r['C0_neg_frac']:.0f}%->{100*r['C1_neg_frac']:.0f}%",
                     f"{r['abs_rho_row_mean']['C0']:.3f}->{r['abs_rho_row_mean']['C1']:.3f}",
                     f"r={r['arcsin']['C1_r']:.4f}"])
for sk in ["McCutcheon2023_CD8_CRISPRi", "Zhu2026_Rest", "Zhu2026_Stim8hr", "Zhu2026_Stim48hr", "Song2025_Untreated", "Song2025_Activated"]:
    v5 = v13_5["cd8_generalization"][sk]
    v4 = v13_5["cd8_4rnaseq_sensitivity"][sk]
    rows.append([f"CD8+ on {sk}", f"5c:{v5['C0_mean']:.3f} / 4R:{v4['C0_mean']:.3f}",
                 f"5c:{v5['C1_mean']:.3f} / 4R:{v4['C1_mean']:.3f}",
                 f"4R:{v4['C1_minus_C0']['mean']:+.4f} (p1={v4['C1_minus_C0']['p_one_sided']:.3f})",
                 f"4R neg:{100*v4['C0_neg_frac']:.0f}%->{100*v4['C1_neg_frac']:.0f}%",
                 f"{v4['abs_rho_row_mean']['C0']:.3f}->{v4['abs_rho_row_mean']['C1']:.3f}",
                 f"n={v5['n_targets']}"])
tables.append(table("tabS30",
    "V13-5 external screen (Song 2025 Jurkat, 5,083 targets) and second-lineage CD8+ T-cell generalization (5 cohorts: CIMA +34.16 [14/14 mk], SoundLife -10.57 [14/14], Kasela microarray +2.50 [7/14], ImmuNexUT -12.69 [14/14], Wells +14.89 [14/14]; 4R excludes the low-concordance Kasela microarray).",
    ["External Panel", "C0", "C1", "C1 - C0 (p1)", "neg%", "|rho_row|", "Copula / n"],
    rows, align="lcccccc"))

# S31 -- V14-1: Complete 18-operator benchmark across K=2,5,10, Zhu unif, Song mix/unif, External Gold
kp3 = v14_1["continuous_K_phase_diagram"]["mean3"]
ms18 = [m for m in kp3["2"] if "minus" not in m]
rows = []
for m in ms18:
    s4 = v14_1["external_gold_11cohorts"]["mean3"]["Suite4_Driver_30g"][m]
    ar = v14_1["external_gold_11cohorts"]["mean3"]["Arce2025_CRISPR_108g"][m]
    tc = v14_1["external_gold_11cohorts"]["mean3"]["Reactome_TCR_65g"][m]
    pd1 = v14_1["external_gold_11cohorts"]["mean3"]["Reactome_PD1_20g"][m]
    rows.append([
        m, f(kp3["2"][m]), f(kp3["5"][m]), f(kp3["10"][m]),
        f(v14_1["loco_zhu"]["unif"]["mean3"][m]),
        f(v14_1["loco_song2025"]["mix"]["mean2"][m]),
        f(v14_1["loco_song2025"]["unif"]["mean2"][m]),
        f"{s4['auroc_mean3']:.4f} ({s4['n_p_dual_lt05']}/3)",
        f"{ar['auroc_mean3']:.4f} ({ar['n_p_dual_lt05']}/3)",
        f"{tc['auroc_mean3']:.3f}/{pd1['auroc_mean3']:.3f}",
    ])
tables.append(table("tabS31",
    "V14-1 complete 18-operator benchmark across continuous $K$ unseen prediction (Zhu 3-cond mean), 8-cohort uniform LOCO, Song 2025 LOCO, and 11-cohort external T-cell standards (25-bin dual-stratified permutation). $H_B$ (B10\\_Seurat\\_CtrlBin) leads all 18 methods across every $K=2$--10; PerturbGLS\\_Soft ranks #1 on Arce 2025 (0.6381, 3/3 $p_{\\mathrm{dual}}\\le 0.001$).",
    ["Operator", "$K{=}2$", "$K{=}5$", "LOCO", "Zhu unif", "Song mix", "Song unif", "30g Drv", "Arce 108g", "TCR/PD1"],
    rows, align="lccccccccc"))

# S32 -- V14-1 & V14-1b: Unfiltered 5-cohort CD8+ automatic outlier down-weighting & CD4+ 2-factor eigenspectrum
rows = []
for sname in ["McCutcheon2023_CD8_CRISPRi", "Zhu2026_Rest", "Zhu2026_Stim8hr", "Zhu2026_Stim48hr"]:
    s = v14_1["cd8_unfiltered_5cohorts"][sname]
    kix = s["cohorts"].index("Kasela_GSE78840_CD8")
    l4 = s["loco_on_4concordant_targets_with_Kasela_in_train"]
    sb = v14_1b["cd8_5c_eigenspectrum_and_decorr"][sname]
    rows.append([
        f"CD8: {sname}", f(sb["lambda2_over_lambda1"], 3),
        f"th={s['theta_minres'][kix]:.3f}, a={s['alpha_fa'][kix]:.3f}",
        f(l4["B3_C1_Equal"]), f(l4["B9_IVW_sqrtN"]), f(l4["B10_Seurat_CtrlBin"]),
        f(l4["PerturbGLS_Closed"]), f(l4["PerturbGLS_FA"]), f(sb["loco_4concordant_PerturbGLS_Decorr"]),
    ])
for cn in CONDS:
    cd4b = v14_1b["cd4_11c_eigenspectrum_and_decorr"][cn]
    rows.append([
        f"CD4 11c: {cn}", f(cd4b["lambda2_over_lambda1"], 3),
        f"e1={cd4b['top5_eigenvalues'][0]:.2f}, e2={cd4b['top5_eigenvalues'][1]:.2f}",
        f(cd4b["LOCO_C1_Equal"]), "--", f(v14_1["loco_zhu"]["mix"][cn]["B10_Seurat_CtrlBin"]),
        f(v14_1["loco_zhu"]["mix"][cn]["PerturbGLS_Closed"]), f(v14_1["loco_zhu"]["mix"][cn]["PerturbGLS_FA"]),
        f(cd4b["LOCO_PerturbGLS_Decorr"]),
    ])
tables.append(table("tabS32",
    "Historical single-factor ablation (V14-1/1b, superseded by switch-free Exact NNQP Unified-PerturbGLS in Table S38): eigenspectrum $\\eta=\\lambda_2/\\lambda_1$ on unfiltered 5-cohort CD8$^+$ ($\\eta\\le 0.318$, Kasela\\_CD8 retained) vs 11-cohort CD4$^+$ ($\\eta=0.425$--0.692; $\\mathrm{Spearman}(\\hat\\theta,r_{\\mathrm{half}})=-0.0952$, $p=0.8225$; single-factor MINRES puts 57.8% weight on CIMA+ImmVar, illustrating why multi-factor Exact NNQP Theorem 1 is required).",
    ["Panel / Screen", "$\\lambda_2/\\lambda_1$", "Diagnostic", "$C_1$ Eq", "IVW", "$H_B$ Ctrl", "PG\\_Cl", "PG\\_FA", "PG\\_Dec"],
    rows, align="lcccccccc"))

# S33 -- V14-2: Theorem 2 C-Oblique vs Euclidean across all 9 condition x basis settings + target-side top-20% filtering
rows = []
for cn in CONDS:
    for bn, blab in [("Base4_NM_Act", "Base4"), ("Expanded6_NM_Act_Treg_Cyto", "Exp6"), ("Expanded7_PlusIFN", "Exp7")]:
        t2 = v14_2["theorem2_exact_orthogonality_assertion"][cn][bn]
        de = v14_2["deconfounding_comparison"][cn][bn]["Euclidean"]
        dc = v14_2["deconfounding_comparison"][cn][bn]["C_Oblique"]
        rows.append([
            f"{cn} | {blab}",
            f(t2["unresidualized"]["max_abs_cohort_corr"], 3),
            f(t2["euclidean_proj"]["max_abs_cohort_corr"], 3),
            f"{t2['c_oblique_exact_eps0']['max_abs_cohort_corr']:.2e}",
            f"{de['agreement_and_loco']['mean55_pairwise_spearman']:.3f}->{dc['agreement_and_loco']['mean55_pairwise_spearman']:.3f}",
            f"{de['agreement_and_loco']['loco_vs_projected_heldout']['Equal']:.3f}->{dc['agreement_and_loco']['loco_vs_projected_heldout']['Equal']:.3f}",
            f"{de['external_gold']['Suite4_Driver_30g']['PerturbGLS_FA']['auroc']:.3f}->{dc['external_gold']['Suite4_Driver_30g']['PerturbGLS_FA']['auroc']:.3f}",
            f"{de['external_gold']['Arce2025_CRISPR_108g']['PerturbGLS_FA']['auroc']:.3f}->{dc['external_gold']['Arce2025_CRISPR_108g']['PerturbGLS_FA']['auroc']:.3f}",
        ])
for cn in CONDS:
    d20 = v14_2["target_side_state_confounding"][cn]["drop_top20pct_NM_Act_targets"]
    s4c = d20["Suite4_Driver_30g"]["methods"]["C1_Unres"]
    s4o = d20["Suite4_Driver_30g"]["methods"]["C_Oblique6_PerturbGLS_FA"]
    arc = d20["Arce2025_CRISPR_108g"]["methods"]["C1_Unres"]
    rows.append([
        f"Drop top20% {cn}", f"n={d20['n_targets']}", "--", "--", "--",
        f"C1 S4={s4c['auroc']:.3f} (p={s4c['perm_p_dual']:.3f})",
        f"CObl6 S4={s4o['auroc']:.3f} (p={s4o['perm_p_dual']:.3f})",
        f"C1 Arce={arc['auroc']:.3f} (p={arc['perm_p_dual']:.3f})",
    ])
tables.append(table("tabS33",
    "V14-2 FWL C-Oblique vs Euclidean residualization across all 9 condition $\\times$ nuisance-basis settings (top; Base4: NM+Act; Exp6: +GSE179609 Treg [4,991 genes]+GO Cytotoxicity [19 genes]; Exp7: +IFN) and Perturb-seq target-side filtering dropping the top 20% strongest NM/Activation shift targets (bottom).",
    ["Setting", "Unres |r|", "Euc |r|", "CObl(0)", "mean55 E->C", "LOCO E->C / C1", "S4(PG) E->C / CObl", "Arce(PG) E->C"],
    rows, align="lccccccc"))

# S34 -- V14-3: 50-round age-label permutation null, 200 matched random 30g, top-5% active targets, Zhu 6 donor-pair splits
rows = []
p1n = v14_3["part1_age_label_permutation_null"]["permuted_null_summary"]
p1o = v14_3["part1_age_label_permutation_null"]["observed_W_unif"]
m2 = v14_3["part2_non_aging_and_matched_controls"]["matched_random_30gene_null"]
dr = v14_3["part4_zhu_donor_level_stability"]["disjoint_2v2_consensus_reliability"]
lo = v14_3["part4_zhu_donor_level_stability"]["leave_one_donor_out_3subset_mean"]
for cn in CONDS:
    r5 = v14_3["part3_high_effect_target_subsets"][cn]["by_L2_norm"]["top_5pct"]["pair_mean55"]
    r100 = v14_3["part3_high_effect_target_subsets"][cn]["by_L2_norm"]["top_100pct"]["pair_mean55"]
    lodo_s4 = [v["Suite4_C1_mean"] for v in lo[cn].values()]
    rows.append([
        cn,
        f"{p1n[cn]['pair_C0_abs_mean']['mean']:.3f} ({p1n[cn]['pair_C0_max_abs']['mean']:.3f})",
        f"{p1n[cn]['pair_C1_mean']['mean']:+.3f} / {p1o[cn]['pair_C1_mean']:+.3f}",
        f"{p1n[cn]['s4_C1']['mean']:.3f} / {p1o[cn]['suite4_auroc']['C1']:.3f}",
        f"{m2[cn]['C1_matched_null']['mean']:.3f} ({m2[cn]['C1_matched_null']['sd']:.3f})",
        f"{r100['C1']:.3f}->{r5['C1']:.3f} (d={r5['C1']-r5['C0']:+.3f})",
        f"{dr[cn]['C1']['split_half_spearman_mean']:.3f}->{dr[cn]['PerturbGLS_FA']['split_half_spearman_mean']:.3f}",
        f"{min(lodo_s4):.3f}-{max(lodo_s4):.3f}",
    ])
tables.append(table("tabS34",
    "V14-3 end-to-end negative controls, high-effect target stratification (100% vs top 5% by $\\|a_t\\|_2$) and Zhu 2026 donor-level stability across all 6 two-donor subsets (null age-perm $\\sum w_g$ SD 15.93, max 31.06).",
    ["Cond", "Null C0 |r| (max)", "Null/Obs C1", "Null/Obs S4", "200x Match Null", "Top5% C1 (C1-C0)", "2v2 C1->PG\\_FA", "LODO S4 range"],
    rows, align="lccccccc"))

# S35 -- V14-4: Tier C exact 80% power analysis + Suite 4 3-subgroup unmasking + exact 2^K sign-flip audit
rows = []
for tn, ms_t in v14_4["part1_tierC_power_analysis"]["mean3_summary"].items():
    rr = v14_4["part1_tierC_power_analysis"]["Rest"][tn]
    c1r = rr["methods"]["C1"]; pgr = rr["methods"]["PerturbGLS_FA"]
    rows.append([
        f"TierC: {tn}", str(rr["n_pos"]), f(rr["null_SE_A05"], 4),
        f"{rr['min_detectable_AUROC_80pct_alpha05']:.3f}/{rr['min_detectable_AUROC_80pct_familyBH']:.3f}",
        f"{c1r['auroc']:.3f} [{c1r['boot_ci95'][0]:.3f},{c1r['boot_ci95'][1]:.3f}]",
        f(ms_t["C1_auroc_mean3"], 3), f(ms_t["PerturbGLS_FA_auroc_mean3"], 3),
    ])
for cn in CONDS:
    for sg, sgl in [("Effector_Exhaustion_TFs", "Eff/Exh"), ("Senescence_CellCycle_mTOR_NFkB", "Sen/mTOR"), ("Stemness_NaiveCM", "Stem")]:
        m = v14_4["part2_suite4_subgroup_decomposition"][cn][sg]["methods"]
        rows.append([
            f"Subgrp {cn}: {sgl}", str(v14_4["part2_suite4_subgroup_decomposition"][cn][sg]["n_pos"]),
            f"sign={v14_4['part2_suite4_subgroup_decomposition'][cn][sg]['expected_sign']:+d}",
            f"C1={m['C1']['signed_auroc']:.3f} (p={m['C1']['signed_p_dual']:.4f})",
            f"PG={m['PerturbGLS_FA']['signed_auroc']:.3f} (p={m['PerturbGLS_FA']['signed_p_dual']:.4f})",
            f"CObl6={m['C_Oblique6_PerturbGLS_FA']['signed_auroc']:.3f}",
            f"p={m['C_Oblique6_PerturbGLS_FA']['signed_p_dual']:.4f}",
        ])
sf = v14_4["part3_exact_signflip_and_v13_housekeeping"]["exact_signflip_audit"]
for var in ["mix", "unif"]:
    sv = sf[var]
    rows.append([
        f"Exact sign-flip ({var})", f"K={sv['K']} ({sv['n_exact_sign_vectors']})",
        f"{sv['n_cohorts_positive_d_k']}/{sv['K']} pos",
        f"d={sv['obs_delta_mean3']:+.4f}",
        f"p1={sv['exact_p_onesided']:.6f}", f"p2={sv['exact_p_twosided']:.6f}", f"JK_SE={sv['jackknife_se']:.4f}",
    ])
tables.append(table("tabS35",
    "V14-4 Tier C exact 80%-power thresholds (Hanley--McNeil $\\mathrm{AUROC}_{\\min,80}$ at $\\alpha=0.05$ and BH family $\\alpha$), 30-gene T-cell regulator 3-subgroup decomposition before vs after 6-state C-Oblique deconfounding, and formal $2^K$ one-sided sign-flip permutation audit on per-cohort marginal gains $d_k$ (distinct from Table S29's two-sided exact permutation on full-condition paired differences, $p=0.0034/0.0234$). Full 30-gene per-gene percentile ranks are frozen in v14\\_4\\_power\\_and\\_subgroups.json.",
    ["Standard / Subgroup / Audit", "$n$ / $K$", "SE / Sign", "80% Pow / C1", "Rest CI / PG\\_FA", "C1 m3 / CObl6", "PG m3 / p\\_dual"],
    rows, align="lcccccc"))

# S36 -- V15-1 target-held-out C^(-S) + epsilon sweep + V15-2 synthetic factor-mixture eta* calibration
rows = []
for cn in CONDS:
    hc = v15_1["part1_heldout_covariance_C_minus_S"][cn]
    bm = hc["benchmarks"]
    es = v15_1["part2_epsilon_sensitivity"][cn]
    rows.append([
        f"Held-out $C^{{(-S)}}$: {cn}",
        f"{hc['n_kept_for_C_minus_S']} (excl {hc['n_excluded_targets']})",
        f"{hc['score_spearman_full_vs_heldout']['CObl6_PG_FA']:.6f}",
        f"{bm['Sen_mTOR_subgroup']['CObl6_PG_FA_full']['auroc']:.4f} / {bm['Sen_mTOR_subgroup']['CObl6_PG_FA_heldout']['auroc']:.4f}",
        f"{bm['Arce_108g']['PG_Soft_full']['auroc']:.4f} / {bm['Arce_108g']['PG_Soft_heldout']['auroc']:.4f}",
        f"{hc['max_abs_auroc_delta_full_vs_heldout']:.4f}",
        f"e0={es['0']['max_abs_cohort_corr_exact']:.1e}; e-4={es['1e-04']['max_abs_cohort_corr_exact']:.1e}; e-2={es['1e-02']['max_abs_cohort_corr_exact']:.1e}",
    ])
for rk, rlab in [("K5", "Sim K=5 (1 noisy)"), ("K8", "Sim K=8 (1 noisy)"),
                 ("K11_1noisy", "Sim K=11 (1 noisy)"), ("K11", "Sim K=11 (2 noisy)")]:
    rg = v15_2["regimes"][rk]
    rows.append([
        rlab, f"K={rg['K']}, n_noisy={rg['n_noisy']}",
        f"$\\eta^*$-worst={rg['eta_star_worst_cluster_FA_vs_Decorr']:.3f}",
        f"$\\eta^*$-bal\\_dec={rg['eta_star_balanced_FA_vs_Decorr']:.3f}",
        f"$\\eta^*$-bal\\_eq={rg['eta_star_balanced_FA_vs_Equal']:.3f}",
        "20 grid x 200 rep",
        f"Hist. abl. $\\eta^*$={v15_2['crossover_summary']['worst_cluster_FA_vs_Decorr_mean']:.3f} [{v15_2['crossover_summary']['worst_cluster_FA_vs_Decorr_range'][0]:.2f}-{v15_2['crossover_summary']['worst_cluster_FA_vs_Decorr_range'][1]:.2f}]",
    ])
tables.append(table("tabS36",
    "V15-1 strict target-held-out covariance $C^{(-S)}$ (excluding all 30 T-cell regulators + all 108 Arce hits prior to estimating $C$; top) and unrounded $\\epsilon\\in\\{0,10^{-5},10^{-4},10^{-3},10^{-2}\\}$ score-space residual sweep, plus historical single-factor PG\\_FA ablation (V15-2, 20 $\\eta$-grid points $\\times$ 200 reps; superseded by switch-free Exact NNQP Unified-PerturbGLS in Table S38 using 15 $\\eta$-grid points $\\times$ 200 reps; bottom).",
    ["Check / Regime", "Targets / Setup", "rho / eta*_worst", "Sen full/ho / bal_dec", "Arce full/ho / bal_eq", "max|dAUC| / Reps", "Unrounded eps sweep / Ablation"],
    rows, align="lcccccc"))

# S37 -- V15-3 Sen/mTOR sensitivity (drop MTOR+RPTOR, LOGO, Within-Naive, Exp7, 9-test BH) + V15-4 B-scan, H_B-H_1 CI & beta_std
rows = []
for cn in CONDS:
    inv = v15_3["part0_onscreen_gene_inventory"][cn]
    dm = v15_3["part2_drop_mtor_rptor_and_logo"][cn]["drop_MTOR_RPTOR"]["CObl6_PG_FA"]
    logo = v15_3["part2_drop_mtor_rptor_and_logo"][cn]["leave_one_gene_out"]
    la = [v["CObl6_PG_FA"]["auroc"] for v in logo.values()]
    lp = [v["CObl6_PG_FA"]["p_dual"] for v in logo.values()]
    wn = v15_3["part1_within_naive_subgroups"][cn]["Senescence_CellCycle_mTOR_NFkB"]
    bs = v15_3["part3_nuisance_basis_sensitivity"][cn]["Senescence_CellCycle_mTOR_NFkB"]
    q9 = v15_3["summary"]["CObl6_PG_FA_Sen_mTOR_bh9_q"][cn]
    rows.append([
        f"Sen/mTOR: {cn} ({inv['total_present']}/30)",
        f"q_BH9={q9:.4f}",
        f"drop2={dm['auroc']:.4f} (p={dm['p_dual']:.4f})",
        f"LOGO={min(la):.3f}-{max(la):.3f} (p<={max(lp):.4f})",
        f"Naive C1={wn['Naive_C1']['auroc']:.3f} (p={wn['Naive_C1']['p_dual']:.3f})",
        f"Naive CObl6={wn['Naive_CObl6_Eq']['auroc']:.3f} (p={wn['Naive_CObl6_Eq']['p_dual']:.3f})",
        f"B4/E6/E7={bs['Base4_PG_FA']['auroc']:.3f}/{bs['Exp6_PG_FA']['auroc']:.3f}/{bs['Exp7_PG_FA']['auroc']:.3f}",
    ])
for B in [1, 5, 10, 25, 50]:
    sb = v15_4["part1_hb_bin_scan"][f"B{B}"]
    rows.append([
        f"H_B scan: B={B}",
        f"K2={sb['K2_mean3']:.4f}",
        f"K5={sb['K5_mean3']:.4f}",
        f"LOCO11={sb['LOCO_mix_mean3']:.4f}",
        f"LOCO8={sb['LOCO_unif_mean3']:.4f}",
        f"30g={sb['Driver_30g_mean3']:.4f} ({sb['Driver_30g_n_sig']}/3)",
        f"Arce={sb['Arce_108g_mean3']:.4f} ({sb['Arce_108g_n_sig']}/3)",
    ])
for k_u, lab_u in [("LOCO_mix_11c_mean3", "Paired H_B(25)-H_1 LOCO11"),
                   ("LOCO_unif_8c_mean3", "Paired H_B(25)-H_1 LOCO8"),
                   ("K5_100splits_mean3", "Paired H_B(25)-H_1 K=5")]:
    hu = v15_4["part2_hb_minus_h1_uncertainty"][k_u]
    rows.append([
        lab_u, f"K={hu['K']}", f"d={hu['mean_diff']:+.4f}",
        f"CI95=[{hu['boot_ci95'][0]:+.4f},{hu['boot_ci95'][1]:+.4f}]",
        f"JK_SE={hu['jackknife_se']:.4f}",
        f"imp={hu['n_improved']}/{hu['K']}",
        f"p_sign={hu['exact_sign_p1']:.5f}",
    ])
for wn_k, wlab in [("t_stat", "W_unif weight: t-stat"), ("beta_std", "W_unif weight: beta_std"), ("beta_raw", "W_unif weight: beta_raw")]:
    wv = v15_4["part3_standardized_beta_check"]["variants"][wn_k]
    m3 = wv["mean3"]
    rows.append([
        wlab, f"sum=[{wv['sum_w_min']:.1f},{wv['sum_w_max']:+.1f}]",
        f"{wv['n_pos']}p/{wv['n_neg']}n",
        f"C0={m3['C0_mean']:.4f}->C1={m3['C1_mean']:.4f}",
        f"d={m3['diff_mean']:+.4f} [{m3['boot_ci95'][0]:+.4f},{m3['boot_ci95'][1]:+.4f}]",
        f"p1={m3['boot_p1']:.4f}",
        f"neg% {100*m3['neg_frac_C0']:.1f}%->{100*m3['neg_frac_C1']:.1f}%",
    ])
tables.append(table("tabS37",
    "V15-3 exploratory Senescence/Cell-Cycle/mTOR--NF$\\kappa$B sensitivity (9-test BH FDR, dropping MTOR+RPTOR [n=6], all 23 leave-one-gene-out drops, Within-Naive $K=6$, and Base4/Exp6/Exp7 bases; top) and V15-4 $H_B$ bin-count scan ($B=1..50$), paired $H_B(25)-H_1$ uncertainty, and standardized slope $\\beta_{\\mathrm{std}}$ verification across 8 uniform-OLS cohorts (bottom). Note: $K=5$ splits here used an earlier seed; Table S38 gives the unified deterministic split table.",
    ["Audit / Variant", "Col 1", "Col 2", "Col 3", "Col 4", "Col 5", "Col 6"],
    rows, align="lcccccc"))

# S38 -- V17-1: Exact NNQP Unified-PerturbGLS deterministic grand benchmark (with Song 2025 mix/unif!)
rows = []
p1_h1 = v17_1["part1_cd4_11c_mean3"]["eval_H1"]
p1_c0 = v17_1["part1_cd4_11c_mean3"]["eval_C0"]
p1_hb = v17_1["part1_cd4_11c_mean3"]["eval_HB"]
p2_u = v17_1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]
p4_sm = v17_1["part4_song2025_loco"]["mix"]["mean2"]
p4_su = v17_1["part4_song2025_loco"]["unif"]["mean2"]
p5_g = v17_1["part5_external_gold_11c"]["mean3"]
cd8_mc = v17_1["part3_cd8_unfiltered_5c"]["McCutcheon2023_CD8_CRISPRi"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"]
for m in ["Raw_C0", "H1_Equal", "HB_Equal", "IVW_sqrtN", "RowZ_Pearson", "Rank_CMap",
          "Soft_Multi", "PG_FA_1fac", "UGLS_OffDiag_H1", "UGLS_Comm_H1",
          "UGLS_OffDiag_HB", "UGLS_Comm_HB", "UGLS_OffDiag_HB_lam1"]:
    z3 = [v17_1["part3_cd8_unfiltered_5c"][f"Zhu2026_{c}"]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][m] for c in CONDS]
    rows.append([
        m, f(p1_h1["2"][m]), f(p1_h1["5"][m]),
        f"{p1_h1['10'][m]:.4f}/{p1_c0['10'][m]:.4f}/{p1_hb['10'][m]:.4f}",
        f"{p2_u[m]:.4f} | {p4_sm[m]:.4f}/{p4_su[m]:.4f}",
        f"{cd8_mc[m]:.4f} / {sum(z3)/3:.4f}" if m != "Raw_C0" else "--",
        f"{p5_g['Driver_30g'][m]['auroc_mean3']:.4f} / {p5_g['Arce_108g'][m]['auroc_mean3']:.4f}",
    ])
rows.append(["DL_Meta (H1 / HB, 8c)", "--", "--", "--",
             f"{p2_u['DL_Meta_H1']:.4f} / {p2_u['DL_Meta_HB']:.4f}", "--", "--"])
o_mcc = v17_1["part3b_cd8_oracle_4concordant"]["McCutcheon2023_CD8_CRISPRi"]["eval_H1"]
o_zhu = v17_1["part3b_cd8_oracle_4concordant"]["Zhu2026_mean3"]["eval_H1"]
rows.append(["Oracle 4c CD8 (H1/HB/IVW)", "--", "--", "--", "--",
             f"{o_mcc['H1_4conc']:.4f}/{o_mcc['HB_4conc']:.4f}/{o_mcc['IVW_4conc']:.4f} | Zhu {o_zhu['H1_4conc']:.4f}/{o_zhu['HB_4conc']:.4f}/{o_zhu['IVW_4conc']:.4f}", "--"])
for rk in ["K5_n1", "K8_n1", "K11_n2"]:
    sv = v17_1["part7_synthetic_unified_theorem"][rk]
    mb = sv["mean_across_eta_balanced"]; hw = sv["high_eta_ge045_worst_cluster"]
    rows.append([
        f"Thm1 NNQP Sim {rk}", f"Eq={mb['Equal']:.4f}", f"GLS={mb['Pure_GLS']:.4f}",
        f"FA={mb['PG_FA_1fac']:.4f} (2f {hw['PG_FA_1fac']:.4f})",
        f"Off={mb['UGLS_OffDiag']:.4f}", f"Com={mb['UGLS_Comm']:.4f}",
        f"2f Off/Com={hw['UGLS_OffDiag']:.4f}/{hw['UGLS_Comm']:.4f}",
    ])
tables.append(table("tabS38",
    "Exact NNQP Unified-PerturbGLS deterministic grand benchmark (top; KKT dual $<8\\times 10^{-16}$, comp. slack $<6\\times 10^{-16}$): 11-cohort CD4$^+$ across $K=2$, $K=5$, and 11-fold LOCO under all three held-out scoring conventions (eval $H_1$/$C_0$/$H_B$), 8-cohort uniform LOCO (incl. random-effects DerSimonian--Laird DL\\_Meta) alongside Song 2025 Jurkat LOCO (mix/unif), unfiltered 5-cohort CD8$^+$ (Kasela retained, auto $\\alpha\\le 0.0037$) vs oracle 4-concordant manual Kasela removal, and 11-cohort external standards; plus Exact NNQP Theorem 1 synthetic multi-factor + noisy simulation (15 $\\eta$-grid points $\\times$ 200 reps, zero switch; bottom).",
    ["Method / Sim", "$K{=}2$ / Eq", "$K{=}5$ / GLS", "LOCO (H1/C0/HB) / FA", "Unif 8c | Song (m/u) / Off", "CD8 McC/Zhu / Com", "30g/Arce / 2f-worst"],
    rows, align="lcccccc", size="tiny"))

# S39 -- Exact NNQP specificity controls + confounder vs mediator + EZH2/MTOR + 27-test Westfall-Young max-T
rows = []
sx17 = v17_2["part3_sex_negative_control_nnqp"]["mean3"]
sx_p = v16_2["part2_sex_mean3"]
rows.append([
    "Sex cross-cohort (7c)", f"C0={sx_p['pair_C0_mean3']:.3f}", f"H1={sx_p['pair_H1_mean3']:.3f}",
    f"d={sx_p['pair_H1_mean3']-sx_p['pair_C0_mean3']:+.3f}", "7 W_unif cohorts",
    "All 5 ext. null", "Sex non-aging ctrl",
])
tb_c6_18 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["tierB_CObl6_UGLS_OffDiag_NNQP"]["mean3"]
sen_ug_nnqp_m3 = sum(v17_2["part2_confounder_vs_mediator_nnqp"][c]["Unresidualized"]["Senescence_CellCycle_mTOR_NFkB"]["auroc"] for c in CONDS) / 3.0
ug_nnqp_map = {
    "Driver_30g": p5_g["Driver_30g"]["UGLS_OffDiag_HB"]["auroc_mean3"],
    "Sen_mTOR_subgroup": sen_ug_nnqp_m3,
    "Arce_108g": p5_g["Arce_108g"]["UGLS_OffDiag_HB"]["auroc_mean3"],
    "Reactome_TCR_65g": p5_g["Reactome_TCR_65g"]["UGLS_OffDiag_HB"]["auroc_mean3"],
    "Reactome_PD1_20g": p5_g["Reactome_PD1_20g"]["UGLS_OffDiag_HB"]["auroc_mean3"],
}
for gn in ["Driver_30g", "Sen_mTOR_subgroup", "Arce_108g", "Reactome_TCR_65g", "Reactome_PD1_20g"]:
    a = v16_2["part1_mean3"][gn]
    rows.append([
        f"Ctrl: {gn}", f"L2={a['L2_norm_only_pos']:.3f}", f"Expr={a['Baseline_expr_only_pos']:.3f}",
        f"Sex_UG={sx17[gn]['Sex_UGLS_HB']:.3f}", f"Sex_C6={sx17[gn]['Sex_CObl6']:.3f}",
        f"Age_UG={ug_nnqp_map[gn]:.3f}", f"Age_C6={tb_c6_18[gn]:.3f}",
    ])
nm6_18 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["nm_only_vs_6state_paired_ci"]
for cn in CONDS:
    u_r = v17_2["part2_confounder_vs_mediator_nnqp"][cn]["Unresidualized"]["Senescence_CellCycle_mTOR_NFkB"]
    nm_r = v17_2["part2_confounder_vs_mediator_nnqp"][cn]["NM_only_2vec"]["Senescence_CellCycle_mTOR_NFkB"]
    e6_r = v17_2["part2_confounder_vs_mediator_nnqp"][cn]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]
    ez_r = v17_2["part2c_ezh2_and_mtor_sensitivity_nnqp"]["ezh2"][cn]
    mt_r = v17_2["part2c_ezh2_and_mtor_sensitivity_nnqp"]["mtor_rptor"][cn]["drop_MTOR_RPTOR"]
    gt_r = [r for r in v17_2["part2b_global_maxT_27tests_nnqp"]["sen_exp6_global_p"] if r["test"].startswith(cn + "|")][0]
    nd_r = nm6_18[cn]
    rows.append([
        f"Sen NNQP: {cn}", f"Unres={u_r['auroc']:.4f}",
        f"NM={nm_r['auroc']:.4f} [{nm_r['boot_ci95'][0]:.2f},{nm_r['boot_ci95'][1]:.2f}]",
        f"E6={e6_r['auroc']:.4f} [{e6_r['boot_ci95'][0]:.2f},{e6_r['boot_ci95'][1]:.2f}] (E6-NM={nd_r['mean_diff']:+.3f} [{nd_r['ci95'][0]:+.3f},{nd_r['ci95'][1]:+.3f}])",
        f"drop2={mt_r['auroc']:.4f} (p={mt_r['p_dual']:.4f})",
        f"dEZ={ez_r['drop_EZH2']['auroc']:.4f}/inv={ez_r['invert_EZH2_sign']['auroc']:.4f}",
        f"maxT pA/pZ={gt_r['p_global_maxAUC_27']:.4f}/{gt_r['p_global_maxZ_27']:.4f}",
    ])
rec_n = v16_2["part3_reconciliation_audits"]["within_naive_donor_audit"]
rec_6 = v16_2["part3_reconciliation_audits"]["tstat_vs_betastd_6dec"]
rows.append(["Audit: t vs beta_std", f"t={rec_6['t_stat']['diff_mean3_6dec']:+.6f}", f"bstd={rec_6['beta_std']['diff_mean3_6dec']:+.6f}",
             "Within-Naive QC:", f"Parent={rec_n['sum_parent_donors']}", f"Naive={rec_n['sum_within_naive_donors']}",
             f"Drop={rec_n['total_dropped_below_min_cells']} (7+1+1)"])
tables.append(table("tabS39",
    "Exact NNQP specificity controls (non-aging Sex cross-cohort agreement 0.090$\\to$0.109 and external benchmarks across 7 $W_{\\mathrm{unif}}$ cohorts, naive $\\|a_t\\|_2$-only and baseline expression; top), Exact NNQP confounder-vs-mediator decomposition (Unres vs NM-only keeping activation/cytotoxicity mediators vs 6-state C-Oblique with 95% bootstrap CIs, paired E6$-$NM CIs, drop MTOR+RPTOR AUROC and $p_{\\mathrm{dual}}$, drop/invert EZH2, and joint 27-test Westfall--Young max-T global permutation $p$; middle), and 6-decimal / Within-Naive 9-donor QC reconciliation (bottom).",
    ["Check / Condition", "Col 1", "Col 2", "Col 3", "Col 4", "Col 5", "Col 6"],
    rows, align="lcccccc", size="tiny"))

# S40 -- Complete Exact NNQP Top Concrete Candidate T-Cell Perturbation Signatures
rows = []
s40_genes_present = set()
cand_blocks = [
    ("Younger-UGLS", v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_younger_like"], 15),
    ("Younger-CObl6", v17_2["part5_candidates_nnqp"]["UGLS_CObl6_top20_younger_like"], 15),
    ("Older-UGLS", v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_older_like"], 10),
]
for tag, lst, kmax in cand_blocks:
    for r in lst[:kmax]:
        s40_genes_present.add(r["gene"])
        dc = f"{r['donor_pair_sign_concordance']:.2f}" if r["donor_pair_sign_concordance"] is not None else "--"
        ann = ", ".join(r["annotations"]) if r["annotations"] else "--"
        rows.append([
            f"{tag} #{r['top_rank']}", r["gene"], f"{r['mean_rank_3cond']:.1f}", f"{r['raw_C0_mean_rank_3cond']:.1f}",
            f"{r['rank_gain_from_C0']:+.1f}",
            f"{r['z_Rest_8hr_48hr'][0]:+.2f}/{r['z_Rest_8hr_48hr'][1]:+.2f}/{r['z_Rest_8hr_48hr'][2]:+.2f}",
            f"{dc} | {ann}",
        ])
REQUIRED_PAPER_GENES = {"SMARCE1", "STAT5B", "BHLHE40", "CREBBP", "KLF2", "SMARCB1", "AKT1S1", "IFNAR1", "UBA2", "ZAP70", "RB1CC1"}
missing_s40 = sorted(REQUIRED_PAPER_GENES - s40_genes_present)
assert not missing_s40, f"Table S40 missing paper-cited genes: {missing_s40}"
tables.append(table("tabS40",
    "Complete Exact NNQP top concrete candidate T-cell perturbation hypotheses prioritized by 3-condition geometric rank-product across Zhu 2026 Rest, Stim8hr and Stim48hr: Top-15 Younger-like (UGLS\\_OffDiag $H_B$), Top-15 Younger-like (6-state C-Oblique) and Top-10 Older-like (UGLS\\_OffDiag $H_B$). Ordering follows the 3-condition geometric rank-product, so a target ranked near the top in two conditions can precede one with a lower arithmetic mean rank. Column $z$ reports the genome-wide standardized perturbation score within each Zhu condition; 50-round age-permutation FDR and external panel replication are in Table S42. Every candidate gene named in the main text and Table 2C appears verbatim here.",
    ["Rank / Set", "Gene", "Mean rk", "Raw C0 rk", "Shift vs C0", "z (Rest/8h/48h)", "Donor conc. | Annotations"],
    rows, align="llrrrcl", size="tiny"))

# S41 -- V17/V18 Closure Audits: KKT & V16 comparison, Paired CI (+DL_HB), 4/5/6-regime Minimax (+RowZ/CMap), Per-split 2v2, Correlated-Noise Stress, Top-50 Jaccard
rows = []
p8 = v17_1["part8_nnqp_vs_v16_clipped_audit"]
rows.append([
    "Exact NNQP KKT & vs V16",
    f"primal={p8['kkt_max_primal_viol']:.1e}",
    f"dual={p8['kkt_max_dual_viol']:.2e}",
    f"comp={p8['kkt_max_comp_slack']:.2e}",
    f"max|dM|={p8['max_abs_metric_delta']:.4f}",
    f"K5={p8['metric_comparison']['cd4_K5_UGLS_OffDiag_HB']['v17_nnqp']:.4f}",
    f"LOCO={p8['metric_comparison']['cd4_LOCO_H1_UGLS_OffDiag_HB']['v17_nnqp']:.4f}",
])
p1b = v17_1["part1b_paired_uncertainty"]
for lbl, sc, k in [
    ("Paired K=5: UGLS - H_B", "K5_100splits", "UGLS_OffDiag_HB_minus_HB_Equal"),
    ("Paired K=5: UGLS - H_1", "K5_100splits", "UGLS_OffDiag_HB_minus_H1_Equal"),
    ("Paired LOCO11: UGLS - H_B", "LOCO_11folds", "UGLS_OffDiag_HB_minus_HB_Equal"),
    ("Paired LOCO11: UGLS - H_1", "LOCO_11folds", "UGLS_OffDiag_HB_minus_H1_Equal"),
    ("Paired Unif8: UGLS - DL_H1", "Unif_8folds", "UGLS_OffDiag_HB_minus_DL_Meta_H1"),
    ("Paired Unif8: UGLS - DL_HB", "Unif_8folds", "UGLS_OffDiag_HB_minus_DL_Meta_HB"),
]:
    o = p1b[sc]["eval_H1"][k]
    rows.append([lbl, f"n={o['n']}", f"d={o['mean']:+.4f}",
                 f"CI=[{o['ci95'][0]:+.4f},{o['ci95'][1]:+.4f}]",
                 f"JK_SE={o['jk_se']:.4f}", f"pos={o['n_pos']}/{o['n']}", "--"])
mm = v17_1["part3c_minimax_cross_regime"]["methods"]
mm5 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["minimax_5regime_with_Song_mix"]["methods"]
mm6 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["minimax_6regime_with_Song_mix_unif"]["methods"]
for m in ["UGLS_OffDiag_HB", "Soft_Multi", "IVW_sqrtN", "UGLS_Comm_HB", "PG_FA_1fac", "H1_Equal", "HB_Equal", "RowZ_Pearson", "Rank_CMap"]:
    r = mm[m]
    rows.append([f"Minimax: {m}", f"K5={r['cd4_K5']:.4f}", f"LOCO={r['cd4_LOCO']:.4f}",
                 f"McC={r['cd8_McC']:.4f}", f"Zhu={r['cd8_Zhu_mean3']:.4f}",
                 f"m4={r['mean4']:.4f} | R4={r['max_regret']:.4f}",
                 f"R5={mm5[m]['max_regret']:.4f} | R6={mm6[m]['max_regret']:.4f}"])
for cn in CONDS:
    d2 = v17_1["part6_zhu_2v2_donor_reliability"][cn]
    rows.append([f"2v2 (3 splits): {cn}",
                 f"H1={d2['H1_Equal']['split_half_mean']:.4f}",
                 f"HB={d2['HB_Equal']['split_half_mean']:.4f}",
                 f"UG={d2['UGLS_OffDiag_HB']['split_half_mean']:.4f}",
                 f"dH1={d2['delta_UGLS_OffDiag_HB_minus_H1']['mean']:+.4f} ({d2['delta_UGLS_OffDiag_HB_minus_H1']['n_pos_of_3']}/3)",
                 f"dHB={d2['delta_UGLS_OffDiag_HB_minus_HB']['mean']:+.4f} ({d2['delta_UGLS_OffDiag_HB_minus_HB']['n_pos_of_3']}/3)",
                 f"SB4={d2['UGLS_OffDiag_HB']['sb4']:.3f}"])
for r in v17_2["part1_correlated_noise_stress_sim"]["two_factor_eta050"]:
    rows.append([f"CorrNoise 2f rho={r['rho_noise']:.1f}",
                 f"Off={r['balanced']['UGLS_OffDiag']:.4f}",
                 f"Com={r['balanced']['UGLS_Comm']:.4f}",
                 f"Eq={r['balanced']['Equal']:.4f}",
                 f"wN_Off={r['noisy_weight_sum']['UGLS_OffDiag']:.4f}",
                 f"wN_Com={r['noisy_weight_sum']['UGLS_Comm']:.4f}",
                 f"wN_GLS={r['noisy_weight_sum']['Pure_GLS']:.4f}"])
t50 = v17_2["part4_top50_overlap_audit"]
rows.append(["Top-50 Younger Overlap",
             f"UG/C0={t50['younger_tail_top50']['UGLS_vs_RawC0']['overlap_of_50']} ({t50['younger_tail_top50']['UGLS_vs_RawC0']['jaccard']:.3f})",
             f"UG/C6={t50['younger_tail_top50']['UGLS_vs_CObl6']['overlap_of_50']} ({t50['younger_tail_top50']['UGLS_vs_CObl6']['jaccard']:.3f})",
             f"UG/L2={t50['younger_tail_top50']['UGLS_vs_L2norm']['overlap_of_50']} ({t50['younger_tail_top50']['UGLS_vs_L2norm']['jaccard']:.3f})",
             f"C6/C0={t50['younger_tail_top50']['CObl6_vs_RawC0']['overlap_of_50']} ({t50['younger_tail_top50']['CObl6_vs_RawC0']['jaccard']:.3f})",
             f"Older UG/L2={t50['older_tail_top50']['UGLS_vs_L2norm']['overlap_of_50']} ({t50['older_tail_top50']['UGLS_vs_L2norm']['jaccard']:.3f})",
             f"C6/L2={t50['younger_tail_top50']['CObl6_vs_L2norm']['overlap_of_50']}"])
tables.append(table("tabS41",
    "Closure verification audits: Exact NNQP KKT residuals and vs V16 clipped delta (row 1), paired bootstrap 95% CIs and jackknife SEs incl. DL\\_Meta $H_1$/$H_B$ (rows 2--7), 4-regime (primary T-cell), 5-regime (+Song mix) and 6-regime (+Song mix/unif) minimax regret across all 9 methods incl. RowZ and Rank\\_CMap (rows 8--16), exact per-split Zhu 3 disjoint 2-vs-2 donor deltas (rows 17--19; 4 donors, 9/9 positive), Proposition 1 correlated-noise stress simulation (rows 20--24), and Top-50 candidate Jaccard overlap (row 25).",
    ["Closure Audit", "Col 1", "Col 2", "Col 3", "Col 4", "Col 5", "Col 6"],
    rows, align="lcccccc", size="tiny"))

# S42 -- V18 Camera-Ready Polish Audits (V18-1..4): Self-column masking, Cross-panel candidate replication, 8-state G2M/E2F, 11c CD4 weights, Tier C Exact NNQP, t vs beta_std, Top-15 age-perm FDR & Hypergeometric baselines
rows = []
sm18 = v18_1["v18_1_self_column_masking"]
for cn in CONDS:
    sc = sm18["by_cond"][cn]
    rows.append([
        f"Self-mask {cn}", f"n={sc['n_targets_on_axis_masked']}",
        f"rho_UG={sc['spearman_UGLS_OffDiag_HB']:.5f}",
        f"rho_C6={sc['spearman_CObl6']:.5f}",
        f"30g d={sc['Driver_30g_UGLS']['delta']:+.4f}",
        f"Sen d={sc['Sen_mTOR_CObl6']['delta']:+.4f}",
        f"Top15={sm18['top15_overlap_younger_UGLS']}/15",
    ])
cp18 = v18_1["v18_2_cross_panel_replication"]["by_panel"]
for pname, plab in [("Weinstock_84", "Ext: Weinstock (84)"), ("McCutcheon_24", "Ext: McCutcheon (24)"),
                    ("Arce_28_pooled4", "Ext: Arce 4-state (28)"), ("Song2025_Untreated_5083", "Ext: Song Untr (5083)"),
                    ("Song2025_Activated_5083", "Ext: Song Act (5083)")]:
    pc = cp18[pname]
    hits_s = ", ".join(f"{r['gene']}({r['z_score']:+.2f})" for r in pc["UGLS_hits"] if r["is_named11"]) or "--"
    rows.append([
        plab, f"n={pc['n_targets']}", f"UGLS={pc['UGLS_concordant']}/{pc['n_top30_UGLS_present']}",
        f"CObl6={pc['CObl6_concordant']}/{pc['n_top15_CObl6_present']}",
        hits_s, "--", "primary T" if "Song" not in pname else "Jurkat line",
    ])
s8_18 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["c_oblique_8state_hallmark_g2m_e2f"]
for cn in CONDS:
    r8 = s8_18[cn]
    rows.append([
        f"8-state +G2M/E2F {cn}", f"88+87g", f"Sen={r8['Sen_mTOR_CObl8_auroc']:.4f}",
        f"CI=[{r8['Sen_mTOR_CObl8_boot_ci95'][0]:.2f},{r8['Sen_mTOR_CObl8_boot_ci95'][1]:.2f}]",
        f"pD={r8['Sen_mTOR_CObl8_p_dual']:.4f}", f"Arce={r8['Arce_108g_CObl8_auroc']:.4f}",
        f"|r|<={r8['max_abs_consensus_nuisance_corr']:.1e}",
    ])
w11_18 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["cd4_11c_Wmix_weights"]
a_off = w11_18["mean3_alpha_UGLS_OffDiag_HB"]
a_com = w11_18["mean3_alpha_UGLS_Comm_HB"]
top6_w = ", ".join(f"{k.replace('Zhu_','').replace('_CD4','')}:{v:.3f}" for k, v in sorted(a_off.items(), key=lambda kv: -kv[1])[:6])
bot5_w = ", ".join(f"{k.replace('Zhu_','').replace('_CD4','')}:{v:.3f}" for k, v in sorted(a_off.items(), key=lambda kv: -kv[1])[6:])
rows.append(["CD4 W_mix alpha (top6)", "OffDiag m3", top6_w, "--", "--", "--", f"Kasela_Comm={a_com['GSE78840']:.4f}"])
rows.append(["CD4 W_mix alpha (bot5)", "OffDiag m3", bot5_w, "--", "--", "--", f"Kasela_Off={a_off['GSE78840']:.4f}"])
tc18 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["tierC_UGLS_OffDiag_HB"]["mean3"]
rows.append([
    "TierC UGLS_OffDiag_HB",
    f"CellAge={tc18['CellAge|abs']['UGLS_OffDiag_HB_mean3']:.3f}",
    f"GenM={tc18['GenAge_Models|abs']['UGLS_OffDiag_HB_mean3']:.3f}",
    f"GenH={tc18['GenAge_Human|abs']['UGLS_OffDiag_HB_mean3']:.3f}",
    f"SenR={tc18['Reactome_Cellular_Senescence|abs']['UGLS_OffDiag_HB_mean3']:.3f}",
    f"GWAS={tc18['Longevity_GWAS_union|abs']['UGLS_OffDiag_HB_mean3']:.3f}",
    f"SM/Drg={tc18['SenMayo|abs']['UGLS_OffDiag_HB_mean3']:.3f}/{tc18['Drug_Targets|dir_neg']['UGLS_OffDiag_HB_mean3']:.3f}",
])
tb18 = v18_1["v18_3_cellcycle_weights_tierC_minimax_betastd"]["t_vs_betastd_per_cohort_audit"]
rows.append([
    "t vs beta_std (8c W_unif)",
    f"r_min={min(v['pearson_t_vs_betastd'] for v in tb18.values()):.4f}",
    f"r_max={max(v['pearson_t_vs_betastd'] for v in tb18.values()):.4f}",
    f"rho_min={min(v['spearman_t_vs_betastd'] for v in tb18.values()):.4f}",
    f"L2d={min(v['exact_diff_l2_unit'] for v in tb18.values()):.3f}-{max(v['exact_diff_l2_unit'] for v in tb18.values()):.3f}",
    "near-linear $t/\\sqrt{\\mathrm{df}+t^2}$", "0 mix-up",
])
ns18 = v18_1["v18_4_top15_age_perm_fdr"]["null_summary"]
hb18 = v18_1["v18_4_top15_age_perm_fdr"]["random_top15_annotation_baseline"]
rows.append([
    "50x Age-Perm Top-15 FDR", f"FDR<=0.20: {ns18['top15_younger_UGLS_n_emp_fdr11_le020']}/15",
    f"p<=0.05 yUG:{ns18['top15_younger_UGLS_n_pgene50_le005']}/15",
    f"oUG:{ns18['top15_older_UGLS_n_pgene50_le005']}/15",
    f"yC6:{ns18['top15_younger_CObl6_n_pgene50_le005']}/15",
    f"null q99 |z|={ns18['null_UGLS_abs_meanz_q99']:.2f}/{ns18['null_CObl6_abs_meanz_q99']:.2f}",
    "hypotheses only",
])
rows.append([
    "Hypergeom Random Top-15",
    f"GenH: {hb18['GenAge_Human']['observed_top15_younger_UGLS']}/15 (exp {hb18['GenAge_Human']['expected_in_random_top15']:.2f}, p={hb18['GenAge_Human']['hypergeom_p_younger_UGLS']:.4f})",
    f"CellA: {hb18['CellAge']['observed_top15_younger_UGLS']}/15 (exp {hb18['CellAge']['expected_in_random_top15']:.2f}, p={hb18['CellAge']['hypergeom_p_younger_UGLS']:.4f})",
    f"Arce: {hb18['Arce2025']['observed_top15_younger_UGLS']}/15 (exp {hb18['Arce2025']['expected_in_random_top15']:.2f}, p={hb18['Arce2025']['hypergeom_p_younger_UGLS']:.4f})",
    f"30g: {hb18['Tcell_30g']['observed_top15_younger_UGLS']}/15 (exp {hb18['Tcell_30g']['expected_in_random_top15']:.2f}, p={hb18['Tcell_30g']['hypergeom_p_younger_UGLS']:.4f})",
    "n_univ=11,086", "set-level sig.",
])
tables.append(table("tabS42",
    "Camera-ready polish audits (V18-1 to V18-4): self-column masking ($A_{t,g=t}=0$ across 4,741--4,791 on-axis targets; $\\rho\\ge 0.99918$, $\\max|\\Delta\\mathrm{AUROC}|=0.0068$, 15/15 Top-15 overlap), external local cross-panel candidate replication (5/6 UGLS and 3/3 C-Oblique concordant in primary T-cell screens Weinstock/McCutcheon/Arce with KLF2 3/3; Song Jurkat near chance 7/14 and 6/14), 8-state cell-cycle C-Oblique (+Hallmark G2M Checkpoint and E2F Targets; Sen/mTOR 3/3 $p_{\\mathrm{dual}}\\le 0.0045$), exact 11-cohort CD4$^+$ $W_{\\mathrm{mix}}$ weights (Kasela downweighted to 0.0385), Exact NNQP UGLS\\_OffDiag ($H_B$) across all 7 Tier C systemic libraries, per-cohort $t$ vs $\\beta_{\\mathrm{std}}$ numerical diagnostic, and 50-round age-permutation Top-15 FDR plus hypergeometric random Top-15 annotation baselines.",
    ["Polish Audit", "Col 1", "Col 2", "Col 3", "Col 4", "Col 5", "Col 6"],
    rows, align="lcccccc", size="tiny"))

OUT_TABLES.write_text("\n\n".join(tables) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- Two-part supplement text
supp = r"""%% ISMB/ECCB 2027 -- Supplementary Material (v18 final: 88 frozen files, Notes S1-S22, Tables S1-S42)
%% Compile: pdflatex ismb2027_supplement.tex (twice; no bibtex needed)
\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.50cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{caption}
\usepackage{float}
\usepackage[hidelinks]{hyperref}
\usepackage{url}

\setlength{\emergencystretch}{10em}
\captionsetup{font=footnotesize,labelfont=bf,skip=2pt}
\setlength{\parskip}{1.3pt}
\setlength{\parindent}{0pt}
\setlength{\textfloatsep}{5pt plus 2pt minus 2pt}
\setlength{\floatsep}{5pt plus 2pt minus 2pt}
\setlength{\intextsep}{5pt plus 2pt minus 2pt}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thesubsection}{\thesection.\arabic{subsection}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\theequation}{S\arabic{equation}}

\title{\textbf{Supplementary Material for:\\[2pt]
Unified response-metric factor consensus and oblique deconfounding for cross-cohort T-cell age-program perturbation scoring}}
\author{Zhengxian Yang}
\date{ISMB/ECCB 2027 Proceedings Submission}

\begin{document}
\maketitle
\footnotesize

\noindent This supplement accompanies the main manuscript and is organized strictly in two parts: \textbf{Part I: Supplementary Notes S1--S22} followed sequentially by \textbf{Part II: Supplementary Tables S1--S42}. All numerical values are extracted programmatically from the 88-file frozen bundle (\texttt{v18\_FINAL\_FREEZE\_MANIFEST.json}, including the core Exact NNQP solver \texttt{unified\_gls\_nnqp.py}). Throughout, $C_0$ is the raw linear score, $C_1$ is the 1-DoF gene-centered score ($H_1$, eliminating $\mathcal{N}_1=\mathrm{span}(\mathbf{1})$), $H_B$ is the $B$-bin expression-stratified projector (eliminating $\mathcal{N}_1\subset\mathcal{N}_B=\mathrm{col}(E)$), $C=\mathrm{Cov}(\tilde A)$ is the perturbation response covariance matrix, $P=B^\top(BB^\top)^+B$, and $P_\perp=B_\perp^\top(B_\perp B_\perp^\top)^+B_\perp$ with $B_\perp=BH_1$.

\noindent\fbox{\parbox{0.98\textwidth}{\textbf{Authoritative Reader Guide.} \textbf{Notes S20--S22 and Tables S38--S42} provide the authoritative unified Exact NNQP (\texttt{Unified-PerturbGLS}) deterministic benchmarks, specificity controls, complete candidate hypotheses and camera-ready polish audits referenced in the main manuscript. \textbf{Notes S17--S19 and Tables S31--S37} preserve historical single-factor ablations and earlier sensitivity sweeps (using earlier split seeds where explicitly noted). \textbf{Notes S1--S16 and Tables S1--S30} document foundational data inventories, centering diagnostics, G-theory learning curves, external gold standards and robustness checks.}}

\section*{Part I: Supplementary Notes}

\section{Data, eleven independent cohorts and thirteen perturbation panels}

The primary screen is the Zhu 2026 genome-scale primary human CD4$^+$ T-cell Perturb-seq dataset across three conditions: Rest (11,287 targets), Stim8hr (11,415) and Stim48hr (11,281) on the shared 5,116-gene axis. Table S1 lists all 13 perturbation panels across six studies. Table S2 documents the complete frozen multi-cohort panel of 11 independent human CD4$^+$ aging cohorts (3,365 healthy donors; 1,588,903 known CD4$^+$ cells; six scRNA-seq, four microarray and one bulk RNA-seq cohorts spanning European, Asian and Mixed ancestries). Seven cohorts (AIDA, Lupus\_HC, ImmVar/GSE56033, MESA/GSE56580, BLSA/GSE131407, ImmuNexUT/E-GEAD-397 and Wells/GSE214546) were processed under an identical donor-level OLS aging pipeline alongside a uniformly re-extracted GSE78840 cohort ($W_{\mathrm{unif}}$, $K=8$), and combined with the four original published signatures (OneK1K, Kasela/GSE78840, SoundLife, CIMA) to form the full 11-cohort set ($W_{\mathrm{mix}}$, $K=11$, 55 independent cohort pairs). Tserel 2015 (GSE59065) is a CD4/CD8 T-cell methylation and expression cohort deduplicated against GSE78840 and is not counted as an independent source; AIDA v1 was deduplicated against AIDA v2; DICE was excluded prior to scoring because its TPM matrix columns are independently row-sorted. Canonical 12-marker concordance across the seven new cohorts is 66.7\%--100\%, and adult-only (age $\ge 18$) sensitivity for the two cohorts containing minors gives t-statistic Spearman 0.9969 (GSE56033, $n=486$) and 0.7158 (GSE214546, $n=32$).

\section{DC-offset $\times$ row-mean confounding, centering and 11-cohort universality}

For perturbation response matrix $A\in\mathbb{R}^{n\times p}$ ($p=5{,}116$), target-wise row mean $\bar a=\frac{1}{p}A\mathbf{1}\in\mathbb{R}^n$ and row-centered matrix $\tilde A=A-\bar a\mathbf{1}^\top=AH$, the raw score decomposes exactly as $S_0=Aw=(\sum_{g=1}^p w_g)\bar a+\tilde A w$. Because $\bar a_t$ varies across targets $t$ and $\sum_g w_g$ spans $-41.47$ to $+36.73$ across the 11 cohorts (6 positive, 5 negative; $-41.47$ to $+28.16$ even under the identical uniform OLS pipeline), their product flips cross-cohort target rankings. Gene-level signature centering $w^{\mathrm{C1}}=Hw/\|Hw\|_2$ satisfies $A(Hw)=\tilde A w=\tilde A(Hw)$ and eliminates $(\sum_g w_g)\bar a$ identically. Table S3 summarizes variants $C_0$--$C_6$ on the four-cohort six-signature panel (between12 rises from 0.0155/0.0113/0.0597 to 0.3612/0.3281/0.3449; within3 adjusts modestly from 0.6947/0.6224/0.5997 to 0.5755/0.5191/0.5271; row-mean $|\rho|$ drops from 0.7183 to 0.4444). Table S4 documents 11-cohort ($W_{\mathrm{mix}}$) and 8-cohort ($W_{\mathrm{unif}}$) universality with paired cohort-level bootstrap 95\% CIs (10,000 resamples drawing $K$ cohorts with replacement as primary sampling units and averaging all off-diagonal pairs with distinct original cohort indices, $\mathrm{idx}_i\neq\mathrm{idx}_j$): $C_1$ improves agreement by $+0.121$ to $+0.197$ in all six variant $\times$ condition cells (three-condition mean gain $+0.1715$ [0.0125, 0.3570], $p_1=0.018$ in $W_{\mathrm{unif}}$; $+0.1488$ [0.0159, 0.2981], $p_1=0.017$ in $W_{\mathrm{mix}}$), flips within-scRNA agreement from negative ($-0.102/-0.175/-0.113$) to positive ($+0.245/+0.317/+0.415$), slashes negative pairs ($W_{\mathrm{unif}}$ Stim8hr/48hr $28.6\%\to0.0\%$; $W_{\mathrm{mix}}$ Stim48hr $34.5\%\to3.6\%$), and halves row-mean confounding ($0.46$--$0.52\to0.21$--$0.31$). Table S5 audits the closed-form copula formula $(6/\pi)\arcsin(r_{ij}/2)$ ($r=0.994$--$0.999$ in 4 cohorts; $r=0.991$--$0.998$ across 55 independent cohort pairs) alongside the 13-panel six-study summary (study-equal between12 $0.1229\to0.3351$; mean15 $0.1770\to0.3639$).

\section{Empirical learning curves, G-theory, noise ceiling and positive controls}

To test generalizability theory (G-theory) empirically without parametric extrapolation, we drew 500 disjoint half-splits of size $k=1,\dots,\lfloor K/2\rfloor$ from the 11-cohort ($W_{\mathrm{mix}}$) and 8-cohort ($W_{\mathrm{unif}}$) panels (Table S6). Under $C_1$, empirical split-half agreement $r_{\mathrm{emp}}(k)$ closely tracks G-theory $E\rho^2(k)$ (RMSE 0.0010--0.0185 across all six cells): $W_{\mathrm{mix}}$ $C_1$ reaches 0.50 in 2--3 cohorts and empirically crosses 0.70 in 4--5 cohorts ($W_{\mathrm{unif}}$ $C_1$: 2 / 3--4 cohorts), whereas $C_0$ requires 3--5 cohorts for 0.50 and never empirically reaches 0.70 at $k\le5$ (theory 7--11). Table S6 also retains the four-cohort G-theory D-study (18/18 assertions passing), showing that the four-cohort $C_0$ estimate ($K_{50}=16$--88, $K_{70}=37$--204) reflects a small-sample sign-cancellation worst case. Table S7 audits folded-mean reliability $\bar J$ (all 15 cells inside their 95\% bootstrap CI) and empirical-Bayes calibration. Table S8 reports the Perturb-seq donor/guide split-half noise ceiling (median 0.3437, disattenuation gain 0.6041), and Table S9 reports the four positive-control programs (Th2/Th1 0.7995, IFN 0.8808, Naive/Memory 0.4882, Activation 0.3994 vs CD4 aging 0.3839).

\section{Module specificity, pure-noise projection null and subspace decomposition}

Table S10 reports the pure-noise projection null: under $C_1$, permutation ($+0.0043$), Gaussian ($-0.0066$) and sum-preserving Gaussian ($-0.0056$) nulls all remain near zero (overall $-0.0011$), and projection idempotency holds to machine precision ($<10^{-15}$). Table S11 reports the module-specificity ladder $L_0$--$L_7$: zero-mean module projection exceeds matched random 10D subspaces by $L_4-L_5=+0.5820$ ($p=0.005$), proving genuine CD4 module specificity rather than generic low-dimensional smoothing.

\section{Frozen external gold standards and Suites 2--4 (4-cohort vs 11-cohort)}

Table S12 lists the external gold standards MD5-frozen prior to blind evaluation (GenAge Human, GenAge Models, CellAge, SenMayo, three longevity GWAS sets, drug targets and T-cell stem/driver regulators) with axis coverage and MD5 hashes. Tables S13--S15 present Suites 2--4 side-by-side for the 4-cohort (v11c) and 11-cohort (v12) panels. Systemic aging libraries (Suite 2: 4-cohort 0/192, min $q=0.1492$; 11-cohort 0/168, min $q=0.0839$) and human longevity GWAS / drug targets (Suite 3: 4-cohort 0/144, min $q=0.5677$; 11-cohort 0/126, min $q=0.6766$) remain completely null even at $K=11$ (3,365 donors). Only cell-type-matched T-cell regulators (Suite 4, \texttt{tcell|driver\_vs\_bg}) survive family-level BH FDR: in 4 cohorts, \texttt{M\_Ridge\_SVD} clears all three conditions ($q=0.0353/0.0353/0.0490$) while \texttt{M\_AutoAlpha\_CV\_Multi\_mean} sits at the boundary ($0.0353/0.0353/0.0522$); in 11 cohorts (22/84 tests $q<0.05$, min $q=0.0140$), simple equal-weight $C_1$ consensus reaches Rest AUROC 0.7196 ($p=0.001$, $q=0.0140$) and clears all three conditions ($q=0.0140/0.0395/0.0496$), whereas single-source hard projection $M_5$ still collapses at Stim8hr (0.5861, $q=0.2246$). Table S16 reports the corrected two-class universe (positive $\cup$ negative) across both cohort scales (no test reaches BH $q<0.05$).

\section{Suite 1 held-out prediction, 11-cohort LOCO and V12-5 split-half extrapolation}

Table S17 gives all 12 settings of the four-cohort Suite 1 asymmetric held-out prediction task ($C_0$ 0.3357, $C_1$ 0.4586, AutoAlpha 0.4944, Ridge 0.4626 with zero CIMA loss). Table S18 presents both the large-scale LOCO evaluation (V12-3: 11-fold $W_{\mathrm{mix}}$ and 8-fold $W_{\mathrm{unif}}$) and the truly leakage-free split-half extrapolation experiment (V12-5: 100 random $K_A=5\to K_B=6$ splits where operators are fit exclusively on $G_A$ and evaluated on unseen $G_B$). Together they define a clear sample-size phase diagram: at $K=4$--5, spectral ridge shrinkage (\texttt{Ridge\_tail}) outperforms $G_A$ $C_1$ consensus on unseen $G_B$ targets (0.489/0.496/0.555 $\to$ 0.524/0.532/0.582; mean gain $+0.033$, $+0.035$ at Rest/Stim8hr) while raising out-of-sample $G_B$ cross-consistency to 0.928--0.945 (whereas Gavish--Donoho thresholding exhibits 22\%--31\% zero-$\lambda$ degeneracy at $K_A=5$); at $K\ge10$, parameter-free $C_1$ consensus already exceeds 0.80 reliability and matches heavier operators on LOCO (0.5267--0.6122; CIMA 0.8144--0.8431), while single-source $M_5$ collapses by $-0.15$ to $-0.27$ (0.2899--0.4290; CIMA 0.3462--0.4718).

\section{Compression--fidelity Pareto frontier}

Table S19 details the 10-level shrinkage frontier ($\alpha\in[0,1]$) comparing the single-source V2 basis and multi-cohort MultiCohort basis, with \texttt{All4\_SVD} ($r=3$ and $r=2$) and \texttt{RandSub} anchors noted in the caption. Multi-cohort soft shrinkage flips the biological fidelity curve from negative (V2 $\alpha=1$: CIMA 0.1676, driver 0.6181) to positive (MultiCohort $\alpha=1$: driver 0.6840, CIMA 0.2086).

\section{Leakage-free adaptive shrinkage}

Euclidean spectral ridge shrinkage applies singular-value shrinkage to the training weight matrix $W=U\operatorname{diag}(s)V^\top$ with noise floor $\sigma_{\mathrm{noise}}^2 = s_{\min}^2$:
\begin{equation}
\lambda_k = \max\!\left(0,\, 1 - \frac{\sigma_{\mathrm{noise}}^2}{s_k^2}\right), \qquad \lambda_\perp = 0 .
\label{eq:s_ridge}
\end{equation}
Table S20 compiles the complete 14-method blind test on the four-cohort panel alongside training-only SVD parameters for \texttt{M\_Ridge\_SVD} ($r=3$ in full 4-cohort fit, $r=2$ in 3-cohort Suite 1 folds, $\sigma^2_{\mathrm{noise}}=0.467504$, $\lambda=[0.7624,0.4971,0.2637]$, $\lambda_\perp=0$). \texttt{M\_AutoAlpha\_CV\_Multi\_mean} achieves the highest 4-cohort biological scores (driver 0.6970, stem/driver 0.6600, drug 0.5958; BH $q=0.035/0.035/0.052$), while \texttt{M\_Ridge\_SVD} clears 3/3 driver BH $q<0.05$ ($0.035/0.035/0.049$) with zero CIMA loss ($+0.0024$). Its 4-cohort $r_{\mathrm{between}}=0.7848$ includes in-sample spectral rank reduction; truly leakage-free out-of-sample evidence comes from Suite 1, Suite 4 and V12-5 ($K_A=5\to K_B=6$).

\section{Leave-one-module-out (LOMO) attribution}

Table S21 traces the V2 over-compression penalty to specific modules. Removing the most SoundLife-exclusive module \texttt{CD4\_MEMORY\_DOWN} (exclusivity ratio 2.4405) substantially restores CIMA ($+0.0765$) with virtually no effect on Stim8hr driver ($-0.0006$). Removing \texttt{CD4\_NAIVE\_DOWN} (1.7999) improves both CIMA ($+0.0310$) and Stim8hr driver ($+0.0226$, raising AUROC from 0.5624 to 0.5850). Conversely, \texttt{CD8\_SPECIFIC\_UP} (lowest exclusivity 0.9603) is protective: removing it degrades both CIMA ($-0.0762$) and Stim8hr driver ($-0.0256$).

\section{Underpowered negative external cohort GSE179609}

Table S22 documents GSE179609 ($n=17/18/17$ donors across naive, non-naive and Treg CD4$^+$ subsets). Although the 4,763-gene overlap yields an observed-correlation detection threshold of $\rho=0.0392$ at 80\% power, the small donor count produces near-zero donor split-half reliability of the age slope ($r_{\mathrm{half}}=-0.0290$ to $+0.0146$; full-cohort Spearman--Brown $r_{\mathrm{full}}\le0.0289$), severely attenuating any true correlation and explaining why GSE179609 cannot serve as an informative positive anchor (contrast with the 7 well-powered cohorts in Table S2).

\section{The \texttt{apt} v0.6.0 toolkit}

Table S23 documents the \texttt{apt} v0.6.0 (\texttt{age-perturb-transfer} / \texttt{apt-transfer}) command-line interface (Python $\ge 3.9$; dependencies \texttt{numpy}, \texttt{scipy}, \texttt{pandas}), implementing end-to-end donor OLS signature fitting (\texttt{fit-ols}), $B$-bin shift invariance (\texttt{ctrl-bin}), FWL \texttt{c-oblique} deconfounding, switch-free Theorem~1 Exact NNQP \texttt{Unified-PerturbGLS} (\texttt{perturb-gls --mode offdiag|comm --bins 25}, solved via Cholesky + Lawson--Hanson active-set NNLS in \texttt{unified\_gls\_nnqp.py}), centering diagnostics (\texttt{audit}, \texttt{-{}-center}), and the \texttt{ridge\_svd} helper implementing Supplementary Note S8 (Eq.~\ref{eq:s_ridge}). All 14 unit and end-to-end CLI tests (including KKT $<10^{-12}$, non-expansive perturbation bound, and exact noise-cohort zeroing) pass; code is hosted at \url{https://github.com/scdd4/age-perturb-transfer}.

\section{Reproducibility and final 88-file freeze manifest}

Table S24 lists the frozen V18 polish file, the core Exact NNQP solver (\texttt{02\_code/v17/unified\_gls\_nnqp.py}), two V17 closure files, four V16 unified files, four V15 validation files, six V14 method files, eight V13 validation files and eight V12 multi-cohort files from \texttt{v18\_FINAL\_FREEZE\_MANIFEST.json} (88 files total, covering background panels and v11--v18). Every numerical value in the main manuscript is injected programmatically from these frozen files via \texttt{v18\_numbers.tex} with $<10^{-4}$ assertions. Table S24 prints MD5 hashes, while complete MD5 and SHA256 checksums are recorded in the manifest and submission \texttt{SHA256SUMS.txt}.

\section{Ten-operator baseline benchmark, Systema orthogonality and $\bar a_t$ anatomy (V13-1)}

Table S25 compiles the ten-operator benchmark ($B_0$--$B_8$ plus $B_{6b}$) across Zhu 2026 ($W_{\mathrm{mix}},W_{\mathrm{unif}}$) and Song 2025 alongside the physical and biological anatomy of target row means $\bar a_t$. Built-in assertions confirm that Systema column centering ($B_1$: $A_{\mathrm{col}}w = Aw - (\mu_{\mathrm{col}}^\top w)\mathbf{1}$) is strictly rank-identical to $C_0$ ($\max|\Delta\rho|=0.0<10^{-12}$ across all 10 settings) and double centering ($B_4$) is strictly rank-identical to $C_1$. Row-shift-invariant operators ($C_1$ 0.3566, Row-Z/Pearson 0.3678, Median/MAD 0.3498) recover cross-cohort agreement together, whereas PC1--3 removal degrades Naive/Memory positive controls by 47.2\% (while elevating 11-cohort Suite 4 driver AUROC to 0.7370, noted as an intriguing trade-off) and CMap rank correlation degrades Th2/Th1 by 25.8\% and drops Suite 4 to 0.6335 (1/3 BH). Although $\bar a_t$ carries just 0.29\%--1.43\% of matrix Frobenius energy, it aligns with uncentered $u_1$ ($|r|=0.747$--0.930), correlates with perturbation amplitude ($r=0.51$--0.55), and predicts Suite 4 drivers in the wrong/null direction (0.409--0.482) and GenAge at chance (0.494--0.515).

\section{Cell-state composition confounding and Suite 4 specificity controls (V13-2)}

Table S26 documents pure subpopulation aging panels (Within-Naive CD4$^+$, $K=6$, 2,389 donors: $C_0\to C_1$ 0.2422/0.2516/0.3283 $\to$ 0.4829/0.4978/0.5652, 3/3 dual-stratified Suite 4 $p\le0.044$; Within-Memory CD4$^+$, $K=5$, 1,910 donors: $-0.0555/-0.0534/-0.0007 \to +0.0826/+0.1332/+0.1997$, Stim8hr/48hr Suite 4 $p_{\mathrm{dual}}\le0.013$), four-vector orthogonal residualization (removing independent dense/marker Naive/Memory and two Hallmark Activation vectors removes 10.97\% variance, retains 77.1\%--84.6\% cross-cohort agreement and raises Stim8hr/48hr Suite 4 driver AUROC to 0.6921/0.6758, $p_{\mathrm{dual}}\le0.002$), and Suite 4 positive-control specificity (IFN, Th2/Th1 and Activation null 0/3; Memory$-$Naive significant only at Rest 0.641, $p=0.022$, null at Stim8hr/48hr).

\section{Suite 4 paradox resolution, dual-stratified permutation, PMID provenance and independent T-cell standards (V13-3)}

Table S27 resolves why 11-cohort $C_0\approx C_1$ on Suite 4: splitting by DC sign shows \texttt{pos6} collapses under $C_0$ (Stim8hr 0.5179 $\to$ 0.6556) while \texttt{neg5} rides $-\bar a_t$ to 0.7442 ($\to$ 0.6609), and across $K=1$--4 draws $C_1$ cuts variance 1.88$\times$--6.64$\times$ with 0/1,800 flips $<0.50$. Under 25-bin dual-stratified (expression $\times$ $\|a_t\|_2$, 2,000 draws) permutation, 11-cohort $C_1$ clears all three conditions ($p_{\mathrm{dual}}=0.0005/0.0060/0.0075$), and replicates on 108 independent primary CD4$^+$ CRISPR hits from Arce et al.\ 2025 ($C_1$ 0.6291, Ridge 0.6360, $p_{\mathrm{dual}}=0.0020$ vs $M_5$ 0.5953), Reactome TCR ($0.6138$, $p=0.001$) and Reactome PD-1 ($0.6207$, $p=0.001$), while Reactome Cellular Senescence ($n=126$) is null (0.4883, $p=0.737$). Table S28 reports live NCBI PubMed API verification for all 30/30 frozen Suite 4 genes across 7 unique PMIDs (zero genes from Zhu 2026).

\section{Non-circular G-theory, continuous $K=2$--10 phase diagram, robustness and external generalization (V13-4 \& V13-5)}

Table S29 details non-circular out-of-sample G-theory (200 disjoint $5\to6$ / $4\to4$ splits; $C_1$ mean-curve OOS RMSE 0.0080--0.0170 vs $C_0$ 0.0232--0.0766; 89\%--99\% band coverage on $W_{\mathrm{mix}}$ and 84\%--94\% on $W_{\mathrm{unif}}$), the continuous $K=2$--10 phase diagram (note: Table S29 used an initial random split seed; Main Table 1 and Table S38 use our unified deterministic split table), nine sensitivity audits (high-reliability $K=8$, drop extreme DC $K=9$, platform/ancestry leave-one-out, platform Fisher $p=0.5671$, nonlinear vs linear age $r=0.994$--0.999, exact minor counts), 500-replicate bootstrap coverage (96.6\% for $C_1-C_0$, 95.8\% for $C_0$, 75.8\% for $C_1$ level), jackknife, exact $2^K$ permutation ($p=0.0034$ mix / $0.0234$ unif) and heavy-tailed $t_3$ copula stress tests ($r=0.9982$, RMSE 0.0100). Table S30 reports full 11-cohort and 8-cohort Song 2025 (5,083 targets) generalization and 5-cohort / 4-RNA-seq CD8$^+$ T-cell generalization (McCutcheon 2023 CD8$^+$ CRISPRi 4-RNA $0.8014\to0.8701$; Zhu 3-condition $0.6218\to0.7503$).

\section{Response-metric 18-operator benchmark, FWL \texttt{C-Oblique} and historical single-factor ablation (V14-1, V14-1b \& V14-2)}

Table S31 presents the full 18-operator benchmark across continuous cohort sizes $K=2$--10 (Zhu 3-condition mean), 8-cohort uniform LOCO, Song 2025 LOCO and 11-cohort external T-cell standards: $H_B$ (25-bin expression-stratified centering, \texttt{B10\_Seurat\_CtrlBin}) leads all 18 operators across every $K=2$--10 ($K=5$: 0.7735 vs 0.7434 $H_1$; LOCO: 0.5592 vs 0.5445) without harming positive controls, while \texttt{PerturbGLS\_Soft} ranks first of 18 methods on the 108-gene Arce 2025 primary CD4$^+$ CRISPR screen (0.6381, 3/3 $p_{\mathrm{dual}}\le 0.001$). Table S32 documents the historical single-factor ablation comparing single-factor MINRES (\texttt{PerturbGLS\_FA}) on unfiltered 5-cohort CD8$^+$ ($\eta\le 0.318$, auto-zeroing Kasela to $\alpha=0.000$--0.014) versus two-factor 11-cohort CD4$^+$ ($\eta=0.425$--0.692, where single-factor MINRES over-concentrates 57.8\% weight on CIMA+ImmVar, $\mathrm{Spearman}(\hat\theta,r_{\mathrm{half}})=-0.0952$); this single-factor limitation is superseded by the unified switch-free Exact NNQP estimator (Theorem~1, Note S20, Table S38). Table S33 documents FWL \texttt{C-Oblique} across all nine condition $\times$ basis settings (\texttt{Base4}, \texttt{Expanded6} adding GSE179609 Treg-vs-Conv [4,991 genes] and GO Cytotoxicity [19 genes], and \texttt{Expanded7} adding IFN): Euclidean residualization leaks $|r|=0.349$--0.555 in score space, whereas \texttt{C-Oblique} achieves $<5.3\times 10^{-15}$ ($\epsilon=0$) / $\le 1.11\times 10^{-5}$ ($\epsilon=10^{-4}$) and outperforms Euclidean residualization in 9/9 settings, while target-side filtering dropping the top 20\% NM/Activation shift targets preserves 30-gene driver enrichment at Stim8hr/48hr ($p_{\mathrm{dual}}=0.037/0.015$; Rest $p_{\mathrm{dual}}=0.101$, non-significant).

\section{End-to-end age-label permutation null, donor stability, Tier C 80\% power and 30-gene subgroup decomposition (V14-3 \& V14-4)}

Table S34 summarizes the 50-round end-to-end age-label permutation null across all 8 uniform-OLS donor cohorts ($\sum w_g$ SD 15.93, max 31.06; $C_0$ fabricates spurious $|\rho|$ up to 0.7125 while $C_1$ collapses signed agreement to $\approx 0.00$ and 30-gene AUROC to 0.487--0.506), 200 dual-matched random 30-gene controls (0.473--0.488), high-effect target stratification (top 5\% $\|a_t\|_2$: Stim8hr $C_1-C_0$ widens to $+0.220$), and Zhu 2026 donor-level stability across all six two-donor subsets (zero single-donor dominance; Rest disjoint 2-vs-2 reliability rises from $C_1$ 0.3444 to \texttt{PerturbGLS\_FA} 0.4277, SB4 0.5991). Table S35 reports exact Hanley--McNeil 80\%-power thresholds for all seven Tier~C libraries (CellAge $n=620$ and GenAge Models $n=530$ exclude effects $\ge 0.534$--0.537 while flat at 0.50--0.52; SenMayo $n=78$ and Drug targets $n=17$ only exclude effects $\ge 0.595/0.700$), the 3-subgroup decomposition of the 30 T-cell regulators showing 6-state \texttt{C-Oblique} enriches Senescence/Cell-Cycle/mTOR--NF$\kappa$B to 0.7622/0.8100/0.7647 (3/3 $p_{\mathrm{dual}}\le 0.0075$) while attenuating Effector/Exhaustion at Rest/Stim8hr (0.580/0.604; Stim48hr flat at 0.595$\to$0.611), and the descriptive $2^K$ one-sided sign-flip permutation audit on paired per-cohort marginal gains $d_k$ ($K=11$: 11/11 positive, $p_1=0.000488$, jackknife SE 0.0647, $z=2.30$; $K=8$: 8/8 positive, $p_1=0.003906$; distinct from Table S29's two-sided exact permutation on full-condition paired differences, $p=0.0034$ mix / $0.0234$ unif).

\section{Sensitivity audits for covariance holdout, bin counts and effect-size scaling (V15-1 to V15-4)}

Table S36 presents two targeted methodological audits. First (V15-1), estimating response covariance strictly on target-held-out matrices $C^{(-S)}$ that exclude all 124--130 evaluated targets (all 30 T-cell regulators plus all 108 Arce 2025 hits) yields scores correlated at $\rho>0.9999$ with full-$C$ scores and $\max|\Delta\mathrm{AUROC}|=0.0015$ across all conditions and benchmarks (Sen/mTOR held-out 0.7623/0.8087/0.7651; Arce \texttt{PerturbGLS\_Soft} held-out 0.6637/0.6291/0.6231), ruling out transductive leakage. Unrounded $\epsilon$-sensitivity sweeps ($\epsilon\in\{0,10^{-5},10^{-4},10^{-3},10^{-2}\}$) confirm exact machine-precision orthogonality at $\epsilon=0$ ($4.2\text{--}5.2\times 10^{-15}$) and smooth linear scaling to $\le 1.11\times 10^{-5}$ at $\epsilon=10^{-4}$ and $\le 1.10\times 10^{-3}$ at $\epsilon=10^{-2}$. Second (V15-2, historical single-factor ablation), synthetic factor-mixture simulations ($K\in\{5,8,11\}$, 20 grid points of $\eta=\lambda_2/\lambda_1\in[0.05,0.80]\times 200$ replicates) characterize where single-factor \texttt{PG\_FA} breaks down against multi-factor decorrelation; this single-factor ablation is superseded without any threshold switch by Exact NNQP Theorem~1 (15 grid points $\times$ 200 replicates) in Note S20 and Table S38.

Table S37 presents two biological and statistical robustness audits. First (V15-3), exact on-screen coverage of the 30 T-cell regulators is 26/30 at Rest (10 Eff/Exh, 7 Sen/mTOR, 9 Stem; absent: \texttt{IL7R, PRDM1, MTOR, CDKN2B}) and 28/30 at Stim8hr/48hr (10/8/10; absent: \texttt{PRDM1, CDKN2B}). Across all 9 subgroup $\times$ condition tests, Senescence/Cell-Cycle/mTOR--NF$\kappa$B under 6-state \texttt{C-Oblique} passes 3/3 BH FDR ($q_{\mathrm{BH9}}=0.0240/0.0158/0.0158$; equal-weighted $q_{\mathrm{BH9}}\le 0.0270$). Dropping both \texttt{MTOR} and \texttt{RPTOR} (retaining 6 genes: \texttt{TP53, CDKN2A, CDKN1A, NFKB1, RELA, EZH2}) still yields 3/3 significant enrichment (0.7446/0.8296/0.7525, $p_{\mathrm{dual}}=0.0185/0.0035/0.0140$), and all 23 leave-one-gene-out drops stay within AUROC 0.723--0.853 ($p_{\max}=0.0245$). Pure Within-Naive CD4$^+$ ($K=6$) reproduces Sen/mTOR enrichment under both $C_1$ (0.658/0.727/0.677) and 6-state \texttt{C-Oblique} (0.680/0.775/0.723, 3/3 $p_{\mathrm{dual}}\le 0.050$), while adding IFN (\texttt{Expanded7}) modestly attenuates it (0.706--0.734). Second (V15-4), scanning $H_B$ bin counts $B\in\{1,5,10,25,50\}$ shows a flat plateau from $B=5$ to $50$ (LOCO 0.5578--0.5593 vs 0.5445 at $B=1$); paired $H_B(25)-H_1$ reaches $+0.0147$ on 11-fold LOCO (10/11 cohorts improved, bootstrap 95\% CI [$+0.0084,+0.0207$], sign-flip $p=0.00098$) and $+0.0314$ at $K=5$ (CI [$+0.0240,+0.0394$]); and replacing $t$-statistics with standardized regression slopes $\beta_{\mathrm{std}}$ across all 8 uniform-OLS cohorts preserves both $\sum_g w_g$ sign flips ($-42.18$ to $+29.85$, 4 pos / 4 neg) and the $H_1$ gain ($0.2212\to 0.3927$, $+0.1715$, 95\% CI [$+0.0103,+0.3682$], $p_1=0.0197$; raw $\beta$ $0.3107\to 0.4318$, non-significant $p_1=0.146$).

\section{Exact NNQP \texttt{Unified-PerturbGLS}, specificity controls and complete candidate targets (Authoritative)}

Table S38 compiles the deterministic Exact NNQP \texttt{Unified-PerturbGLS} grand benchmark (Theorem~1, Cholesky + Lawson--Hanson active-set NNLS, zero threshold switch, KKT dual $<8\times 10^{-16}$, complementary slackness $<6\times 10^{-16}$). On 11-cohort CD4$^+$ ($K=5$: \texttt{UGLS\_OffDiag} 0.7672, \texttt{UGLS\_Comm} 0.7718 vs single-factor \texttt{PG\_FA} 0.6523), rankings hold identically under all three held-out scoring conventions (\texttt{eval\_H1}, \texttt{eval\_C0}, \texttt{eval\_HB}); on 8-cohort $W_{\mathrm{unif}}$ LOCO, \texttt{UGLS\_OffDiag} ($H_B$, 0.5819) edges random-effects DerSimonian--Laird meta-analysis (\texttt{DL\_Meta} 0.5643 $H_1$ / 0.5759 $H_B$, both paired CIs crossing zero); on Song 2025 Jurkat LOCO, \texttt{UGLS\_OffDiag} reaches 0.4045 (\texttt{mix}) and 0.2563 (\texttt{unif}); on unfiltered 5-cohort CD8$^+$ (Kasela retained), \texttt{UGLS\_OffDiag} ($H_B$) auto-zeroes Kasela ($\alpha=0.0000$--0.0037), reaches 0.8915 on McCutcheon (matching manual oracle 4-concordant $H_B$ 0.8915) and 0.8009--0.8534 on Zhu CD8$^+$ (mean 0.8305, exceeding oracle 4-concordant $H_B$ 0.8281, $H_1$ 0.8218 and \texttt{IVW} 0.8219). \textit{Theorem~1 synthetic DGP:} In each of 200 replicates across 15 $\eta$-grid points ($K\in\{5,8,11\}$ with $n_{\mathrm{noisy}}\in\{1,2\}$ noise cohorts and two orthogonal latent biological factors $f_1,f_2\in\mathbb{R}^d$, $d=400$), cluster-1 signal cohorts draw $s_k=\sqrt{\rho_1}f_1+\sqrt{1-\rho_1}\varepsilon_k$, cluster-2 cohorts draw $s_k=\sqrt{\rho_2}(\cos\phi\,f_1+\sin\phi\,f_2)+\sqrt{1-\rho_2}\varepsilon_k$ sweeping $\eta=\lambda_2(G)/\lambda_1(G)\in[0.10,0.78]$, noise cohorts draw pure isotropic Gaussian vectors $\varepsilon_k$, and each estimator is evaluated by its balanced correlation to $(f_1+f_2)/\sqrt{2}$ and its worst-cluster correlation $\min(\mathrm{corr}(\hat s,f_1),\mathrm{corr}(\hat s,f_2))$.

Table S39 documents Exact NNQP specificity controls and confounder-vs-mediator decomposition: (i) non-aging donor \textbf{Sex} (7 $W_{\mathrm{unif}}$ cohorts) gives near-noise cross-cohort agreement ($0.090\to 0.109$) and null enrichment across all five external T-cell benchmarks (0.503--0.599); (ii) naive perturbation-magnitude ($\|a_t\|_2$-only) reaches 0.656--0.722 on 30g/Sen/Arce yet falls to 0.455 on PD-1, confirming why 25-bin dual-stratified permutation is essential; (iii) Exact NNQP Sen/mTOR enrichment holds both when adjusting solely for Naive/Memory (0.8083/0.8023/0.7265) and under 6-state \texttt{C-Oblique} (0.7867/0.8135/0.7646; paired 6-state minus NM-only 95\% CIs overlap zero at Stim8hr/48hr, supporting robustness across mediator choices; clearing 3/3 joint 27-test Westfall--Young max-T on $\max\mathrm{AUROC}$, $p_{\mathrm{maxAUC}}=0.0265/0.0100/0.0490$, and 2/3 on standardized $\max Z$, $p_{\mathrm{maxZ}}=0.0290/0.0320$ with Rest borderline 0.0630), remaining robust to dropping \texttt{MTOR+RPTOR} (0.7597/0.7990/0.7388, $p_{\mathrm{dual}}=0.0130/0.0050/0.0230$), dropping \texttt{EZH2} (0.8434/0.7947/0.7758) or inverting \texttt{EZH2}'s sign (0.8322/0.7065/0.7432); and (iv) exact 6-decimal ($+0.171517$ vs $+0.171510$, explained by the near-linear mapping $\beta_{\mathrm{std}}\propto t/\sqrt{\mathrm{df}+t^2}$ under identical OLS covariate designs, per-cohort Pearson $r=0.9886$--$0.9999$ in Table S42) and Within-Naive 9-donor QC reconciliation.

Table S40 lists the complete Exact NNQP candidate T-cell perturbation hypotheses (Top-15 Younger-like \texttt{UGLS\_OffDiag}, Top-15 Younger-like 6-state \texttt{C-Oblique}, and Top-10 Older-like \texttt{UGLS\_OffDiag}), where $z$ denotes the genome-wide standardized perturbation score within each Zhu condition; every candidate gene cited in the main text and Table 2C appears verbatim here.

\section{Closure audits: KKT precision, paired uncertainty, 4/5/6-regime minimax, correlated-noise boundary and Top-50 overlap}

Table S41 compiles all closure verification audits: (i) Exact NNQP KKT verification ($\max$ primal 0.0, dual $7.77\times 10^{-16}$, complementary slackness $5.64\times 10^{-16}$) and max metric delta $0.0023$ vs post-hoc clipping; (ii) paired bootstrap 95\% CIs and jackknife SEs confirming \texttt{UGLS\_OffDiag} ($H_B$) is statistically indistinguishable from unweighted $H_B$ on 11-fold CD4$^+$ LOCO ($\Delta=-0.0030$, CI [$-0.0159,+0.0081$], 7/11 positive) while strictly outperforming $H_1$ ($+0.0117$, CI [$+0.0013,+0.0210$], 9/11 positive) and edging \texttt{DL\_Meta} on $W_{\mathrm{unif}}$ ($+0.0177$ vs $H_1$, $+0.0060$ vs $H_B$, both CIs crossing zero); (iii) 4-regime (primary T-cell), 5-regime (+Song \texttt{mix}) and 6-regime (+Song \texttt{mix}/\texttt{unif}) minimax regret across all 9 methods incl.\ \texttt{RowZ} (0.2302) and \texttt{Rank\_CMap} (0.2483), establishing \texttt{UGLS\_OffDiag} ($H_B$) as \#1 across both 4 primary T-cell regimes (mean 0.7613, max regret 0.0233) and 5 regimes (mean 0.6900, max regret 0.0233), while honestly noting 6-regime max regret 0.0543 when low-SNR Song Jurkat \texttt{unif} is added; (iv) exact per-split Zhu 3 disjoint 2-vs-2 donor deltas (4 donors, positive in 9/9 splits vs $H_1$ and $H_B$, modest $+0.0036$ to $+0.0136$); (v) Proposition~1 correlated-noise stress simulation ($\rho_{\mathrm{noise}}=0.0$--0.8); and (vi) Top-50 candidate Jaccard overlap (\texttt{UGLS} vs raw $C_0$ 40/50 [Jaccard 0.667], \texttt{C-Oblique6} vs raw $C_0$ 9/50 [0.099], \texttt{UGLS} vs $\|a_t\|_2$-only 1/50 [0.010]).

\section{Camera-ready polish audits: self-column masking, cross-panel replication, 8-state cell cycle, CD4 weights and permutation FDR (V18-1 to V18-4)}

Table S42 compiles four targeted zero-download audits: (i) \textbf{Self-column masking} ($A_{t,g=t}=0$ for all 4,741--4,791 on-axis targets) leaves full-target scores virtually identical ($\rho\ge 0.99918$ \texttt{UGLS}, $\ge 0.99893$ \texttt{C-Oblique6}; $\max|\Delta\mathrm{AUROC}|=0.0068$; 15/15 Top-15 overlap across all three candidate lists); (ii) \textbf{Cross-panel candidate replication} across local external screens shows 5/6 \texttt{UGLS} (83.3\%) and 3/3 \texttt{C-Oblique6} (100\%) directional concordance in primary human T-cell screens (Weinstock, McCutcheon, Arce; \texttt{KLF2} replicates younger-like 3/3 at $z=-1.96,-1.08,-1.01$), whereas leukemic Song 2025 Jurkat is near chance (7/14 Untreated, 6/14 Activated for \texttt{UGLS}; \texttt{RB1CC1} $z=+1.81$ in Untreated and \texttt{CREBBP} $z=-2.20$ in Activated); (iii) \textbf{8-state cell-cycle \texttt{C-Oblique}} adding MSigDB Hallmark \texttt{G2-M Checkpoint} (88 genes) and \texttt{E2F Targets} (87 genes) keeps Sen/mTOR enrichment 3/3 strongly significant (0.7823/0.7872/0.7483, $p_{\mathrm{dual}}=0.0015/0.0035/0.0045$, $|r|\le 7.1\times 10^{-6}$), while 11-cohort CD4$^+$ $W_{\mathrm{mix}}$ weights downweight Kasela to 0.0385 (3.9\%, lowest of 11 cohorts vs 0.0850 under \texttt{UGLS\_Comm}), Exact NNQP \texttt{UGLS\_OffDiag} ($H_B$) confirms null enrichment across all 7 Tier~C libraries (0.468--0.570), and per-cohort $t$ vs $\beta_{\mathrm{std}}$ correlations ($r=0.9886$--$0.9999$, unit-$L_2$ diff 0.013--0.151) verify zero code mix-up; and (iv) \textbf{50-round age-label permutation FDR} confirms that under genome-wide $z$-standardization, 0/15 individual Top-15 targets clear strict genome-wide empirical FDR $\le 0.20$ (per-gene $p\le 0.05$ holds for 6/15 younger \texttt{UGLS}, 10/15 older \texttt{UGLS}, and 14/15 younger \texttt{C-Oblique6}), whereas Top-15 younger \texttt{UGLS} set-level annotation counts significantly exceed hypergeometric random expectation across GenAge Human (2/15 vs 0.29, $p=0.0342$), CellAge (4/15 vs 0.82, $p=0.0074$), Arce 2025 (3/15 vs 0.14, $p=0.0004$) and 30g regulators (2/15 vs 0.04, $p=0.0005$), framing Top-15 targets strictly as computational prioritization hypotheses.

\normalsize
\clearpage
\section*{Part II: Supplementary Tables}

\input{supp_tables.tex}

\end{document}
"""
OUT_SUPP.write_text(supp, encoding="utf-8")

raw = OUT_TABLES.read_bytes()
bad = [b for b in raw if b < 32 and b not in (10, 13)]
raw_s = OUT_SUPP.read_bytes()
bad_s = [b for b in raw_s if b < 32 and b not in (10, 13)]
print(json.dumps({
    "tables": len(tables),
    "tables_file": str(OUT_TABLES),
    "supp_file": str(OUT_SUPP),
    "control_chars_tables": len(bad),
    "control_chars_supp": len(bad_s),
    "table_bytes": len(raw),
}, indent=1))
