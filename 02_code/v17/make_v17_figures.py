#!/usr/bin/env python3
"""V17 Final Closure: redraw the 3 unified ISMB/ECCB 2027 main figures from all 86 frozen files
(v11..v16 + v17 Exact NNQP closure JSONs), featuring:
  - Fig 1b: Exact NNQP Theorem 1 synthetic curves (UGLS_OffDiag primary, KKT < 1e-15)
  - Fig 1c: Exact NNQP 11-cohort CD4+ deterministic benchmark (UGLS_OffDiag minimax #1)
  - Fig 2a: Unfiltered 5c CD8+ vs Oracle 4-concordant HB markers (blind UGLS matches/beats oracle!)
  - Fig 2c: Exact NNQP Confounder-vs-Mediator + 95% CIs + 27-test Westfall-Young max-T (3/3 p_maxAUC <= 0.049)
  - Fig 3a: Exact NNQP specificity controls (Sex negative control & ||a_t||_2-only)
  - Fig 3b: Enlarged-font 5-column external validation heatmap (Exact NNQP)
  - Fig 3c: Exact NNQP Zhu 3 disjoint 2-vs-2 donor splits (9/9 splits positive vs H1 & HB)
  - Fig 3d: Exact NNQP Top-10 concrete candidates (100% matching Table S40; Younger-like / Older-like labels only)

Outputs 100% vector PDF + 300 DPI PNG under 05_manuscript/ismb2027/figures/.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / "04_results" / "tables"
V17 = ROOT / "03_results" / "v17_closure"
OUT = ROOT / "05_manuscript" / "ismb2027" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
    "grey": "#7F7F7F", "dark": "#2B2B2B",
}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.0,
    "axes.labelsize": 8.3,
    "axes.titlesize": 8.9,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.78,
    "xtick.major.width": 0.68,
    "ytick.major.width": 0.68,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def load(rel):
    with open(T / rel, encoding="utf-8") as f:
        return json.load(f)


def load17(name):
    with open(V17 / name, encoding="utf-8") as f:
        return json.load(f)


def panel_label(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.8, fontweight="bold",
            va="bottom", ha="left")


CONDS = ["Rest", "Stim8hr", "Stim48hr"]

v12_1 = load("v12/v12_1_universality.json")
v12_2 = load("v12/v12_2_learning_curve.json")
v12_4 = load("v12/v12_4_gold_suites.json")
v13_3 = load("v13/v13_3_suite4_audit.json")
v13_4 = load("v13/v13_4_stats_robustness.json")
v14_1 = load("v14/v14_1_perturbgls_benchmark.json")
v14_2 = load("v14/v14_2_cmetric_oblique.json")
v14_4 = load("v14/v14_4_power_and_subgroups.json")
v15_1 = load("v15/v15_1_heldout_cov_and_eps.json")
v16_2 = load("v16/v16_2_naive_and_specificity_controls.json")
v17_1 = load17("v17_1_nnqp_benchmark.json")
v17_2 = load17("v17_2_audits_and_candidates.json")

# ===================================================================== FIGURE 1
fig = plt.figure(figsize=(7.5, 6.4))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.40,
                       left=0.175, right=0.985, top=0.945, bottom=0.095)

# ---- (a) 11 cohorts sum_w with platform tags
ax = fig.add_subplot(gs[0, 0])
sw_map = v12_1["variants"]["mix"]["sum_w_C0"]["per_cohort"]
cohort_short = {
    "Zhu_OneK1K": "OneK1K [sc, 981]",
    "GSE214546": "Wells [sc, 48]",
    "AIDA": "AIDA [sc, 592]",
    "CIMA_CD4": "CIMA [sc, 421]",
    "GSE78840": "Kasela [ma, 200]",
    "GSE56580": "MESA [ma, 214]",
    "ImmuNexUT": "ImmuNexUT [bk, 79]",
    "GSE56033": "ImmVar [ma, 487]",
    "GSE131407": "BLSA [ma, 33]",
    "SoundLife": "SoundLife [sc, 211]",
    "Lupus_HC": "Lupus HC [sc, 99]",
}
items = sorted(sw_map.items(), key=lambda kv: kv[1])
yp = np.arange(len(items))
vals = [kv[1] for kv in items]
cols = [OI["vermillion"] if v < 0 else OI["blue"] for v in vals]
ax.barh(yp, vals, color=cols, height=0.72, edgecolor="none")
ax.axvline(0, color=OI["black"], lw=0.75)
ax.set_yticks(yp)
ax.set_yticklabels([cohort_short[kv[0]] for kv in items], fontsize=7.0)
ax.set_xlabel(r"Signature gene sum $\sum_g w_g$")
ax.set_title("Global DC-offset sign flips (11 cohorts)")
ax.set_xlim(-50, 46)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.text(0.02, 0.97, "6 pos / 5 neg\n"
                    r"$\beta_{\mathrm{std}}$: $-42.2$ to $+29.8$" + "\n"
                    r"Age-perm $C_0$ max $|\rho|=0.71$",
        transform=ax.transAxes, fontsize=6.1, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.5))
panel_label(ax, "a", x=-0.46)

# ---- (b) Exact NNQP Theorem 1 Synthetic Multi-Factor + Noisy Simulation (15 eta x 200 reps)
ax = fig.add_subplot(gs[0, 1])
sim_grid = v17_1["part7_synthetic_unified_theorem"]["K11_n2"]["grid"]
etas = [r["eta_emp"] for r in sim_grid]
for mk, lbl, col, ls, mkr, lw in [
    ("UGLS_OffDiag", "UGLS_OffDiag (NNQP)", OI["blue"], "-", "s", 2.0),
    ("UGLS_Comm", "UGLS_Comm (NNQP)", OI["green"], "-", "o", 1.7),
    ("Equal", "Equal consensus", OI["sky"], "--", "^", 1.3),
    ("Pure_GLS", r"Pure GLS ($G^{-1}\mathbf{1}$)", OI["grey"], ":", "d", 1.3),
    ("PG_FA_1fac", "1-factor PG_FA", OI["vermillion"], "-.", "v", 1.6),
]:
    ys = [r["worst_cluster"][mk] for r in sim_grid]
    ax.plot(etas, ys, color=col, ls=ls, marker=mkr, ms=3.5, lw=lw, label=lbl)
ax.set_xlabel(r"Panel spectral ratio $\eta = \lambda_2(G)/\lambda_1(G)$")
ax.set_ylabel("Worst-cluster unseen correlation")
ax.set_title(r"Theorem 1 Exact NNQP ($K=11$, 2 noisy)")
ax.set_xlim(0.10, 0.78); ax.set_ylim(0.28, 0.80)
ax.text(0.98, 0.97, "Exact KKT $<10^{-15}$\nZero switch; 15$\\times$200",
        transform=ax.transAxes, fontsize=5.8, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF8F4", ec=OI["green"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=5.9, handlelength=1.4, labelspacing=0.22)
panel_label(ax, "b", x=-0.22)

# ---- (c) 11-Cohort CD4+ Unified Benchmark (Exact NNQP)
ax = fig.add_subplot(gs[1, 0])
ops = [
    ("Rank_CMap", "Rank CMap", OI["grey"]),
    ("PG_FA_1fac", "1-fac PG_FA (abl.)", OI["vermillion"]),
    ("Raw_C0", "Raw C0 (= Systema)", OI["orange"]),
    ("H1_Equal", r"$H_1$ 1-DoF C1", OI["sky"]),
    ("RowZ_Pearson", "RowZ / Pearson", OI["sky"]),
    ("Soft_Multi", "Soft multi-cohort", OI["purple"]),
    ("IVW_sqrtN", r"IVW ($\sqrt{N}$)", OI["blue"]),
    ("UGLS_OffDiag_HB", "UGLS_OffDiag ($H_B$)", OI["green"]),
    ("UGLS_Comm_HB", "UGLS_Comm ($H_B$)", OI["green"]),
    ("HB_Equal", r"$H_B$ 25-bin Equal", OI["dark"]),
]
p1_h1 = v17_1["part1_cd4_11c_mean3"]["eval_H1"]
p1_c0 = v17_1["part1_cd4_11c_mean3"]["eval_C0"]
yp_c = np.arange(len(ops))
v_k5 = [p1_h1["5"][o[0]] for o in ops]
v_l1 = [p1_h1["10"][o[0]] for o in ops]
v_l0 = [p1_c0["10"][o[0]] for o in ops]
c_op = [o[2] for o in ops]
ax.barh(yp_c + 0.22, v_k5, height=0.28, color=c_op, alpha=0.92, label=r"$K=5$ unseen ($H_1$)")
ax.barh(yp_c - 0.06, v_l1, height=0.24, color=c_op, alpha=0.50, hatch="//", edgecolor="#333333", lw=0.4, label="LOCO (eval $H_1$)")
ax.barh(yp_c - 0.28, v_l0, height=0.18, color=c_op, alpha=0.28, edgecolor="#333333", lw=0.35, label="LOCO (eval $C_0$)")
ax.set_yticks(yp_c)
ax.set_yticklabels([o[1] for o in ops], fontsize=6.6)
ax.set_xlabel("Out-of-sample Spearman (3-cond mean)")
ax.set_title("11-cohort CD4+ benchmark (Exact NNQP)")
ax.set_xlim(0.35, 0.87)
ax.set_ylim(-1.35, 9.7)
for i, v in enumerate(v_k5):
    ax.text(v + 0.006, i + 0.22, f"{v:.3f}", va="center", ha="left", fontsize=6.1,
            fontweight="bold" if ops[i][0] in ("UGLS_OffDiag_HB", "UGLS_Comm_HB", "HB_Equal") else "normal")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=5.7, handlelength=1.1, labelspacing=0.18)
panel_label(ax, "c", x=-0.46)

# ---- (d) Non-circular OOS G-theory scaling (5->6)
ax = fig.add_subplot(gs[1, 1])
ks_cont = np.linspace(1, 12, 120)
ks_emp = np.array([1, 2, 3, 4, 5], dtype=float)
for sub, color, lab, dx in [("C0", OI["vermillion"], r"$C_0$", -0.08), ("C1", OI["blue"], r"$C_1$", 0.08)]:
    th_curves, emp_means = [], []
    for cn in CONDS:
        d = v12_2["variants"]["mix"]["conditions"][cn][sub]
        sT, sTC = d["gtheory"]["sigma2_T"], d["gtheory"]["sigma2_TC"]
        th_curves.append(ks_cont * sT / (ks_cont * sT + sTC))
        emp_means.append([d["empirical"][str(int(k))]["mean"] for k in ks_emp])
    th_curves = np.array(th_curves); emp_means = np.array(emp_means)
    ax.fill_between(ks_cont, th_curves.min(0), th_curves.max(0), color=color, alpha=0.14, lw=0)
    ax.plot(ks_cont, th_curves.mean(0), color=color, lw=1.7, ls="--" if sub == "C0" else "-", label=f"{lab} G-theory")
    em_m = emp_means.mean(0)
    ax.errorbar(ks_emp + dx, em_m, yerr=[em_m - emp_means.min(0), emp_means.max(0) - em_m],
                fmt="o" if sub == "C1" else "s", ms=3.8, color=color, ecolor=color, elinewidth=0.95, capsize=2.0, zorder=5,
                label=f"{lab} emp.")
ax.axhline(0.70, color="#666666", ls=":", lw=0.75)
ax.text(11.6, 0.715, "0.70", fontsize=6.4, ha="right", color="#555555")
ax.set_xlabel("Cohort count $k$ per consensus")
ax.set_ylabel(r"Reliability $E\rho^2(k)$ / $r_{\mathrm{emp}}(k)$")
ax.set_title("Non-circular OOS G-theory scaling")
ax.set_xlim(0.5, 12.1); ax.set_ylim(0.14, 0.94)
oos_c1 = [v13_4["noncircular_gtheory"]["mix"][c]["C1"]["mean_curve_oos_rmse"] for c in CONDS]
ax.text(0.03, 0.96, f"OOS 5→6 RMSE: {min(oos_c1):.3f}–{max(oos_c1):.3f}\n"
                    r"$K_{50}/K_{70}$: 2–3 / 4–5 ($C_1$)" + "\n"
                    r"vs 3–5 / 7–11 ($C_0$)",
        transform=ax.transAxes, fontsize=6.1, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F2F7FB", ec=OI["blue"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.90, fontsize=5.9, ncol=2, columnspacing=0.6)
panel_label(ax, "d", x=-0.22)

fig.savefig(OUT / "ismb_fig1.pdf")
fig.savefig(OUT / "ismb_fig1.png", dpi=300)
plt.close(fig)

# ===================================================================== FIGURE 2
fig = plt.figure(figsize=(7.5, 6.4))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
                       left=0.105, right=0.985, top=0.945, bottom=0.095)

# ---- (a) Unfiltered 5-cohort CD8+ vs Oracle 4-concordant HB markers!
ax = fig.add_subplot(gs[0, 0])
cd8_sc = [
    ("McCutcheon2023_CD8_CRISPRi", "McCutcheon\nCD8 CRISPRi"),
    ("Zhu2026_Rest", "Zhu\nRest"),
    ("Zhu2026_Stim8hr", "Zhu\nStim8hr"),
    ("Zhu2026_Stim48hr", "Zhu\nStim48hr"),
]
x8 = np.arange(4); w8 = 0.19
for j, (mk, lbl, col) in enumerate([
    ("H1_Equal", r"$H_1$ Equal (5c)", OI["sky"]),
    ("HB_Equal", r"$H_B$ Equal (5c)", OI["purple"]),
    ("IVW_sqrtN", r"IVW (5c)", OI["orange"]),
    ("UGLS_OffDiag_HB", "UGLS_OffDiag (5c)", OI["green"]),
]):
    vs = [v17_1["part3_cd8_unfiltered_5c"][sn]["loco_4concordant_with_Kasela_in_train"]["eval_H1"][mk] for sn, _ in cd8_sc]
    ax.bar(x8 + (j - 1.5) * w8, vs, width=w8, color=col, alpha=0.92, label=lbl,
           edgecolor=OI["black"] if mk == "UGLS_OffDiag_HB" else "none", lw=0.6)
    if mk == "UGLS_OffDiag_HB":
        for i, v in enumerate(vs):
            ax.text(i + (j - 1.5) * w8, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold", color=OI["green"])
# Overlay Oracle 4-concordant HB diamond markers!
orac_hb = [v17_1["part3b_cd8_oracle_4concordant"][sn]["eval_H1"]["HB_4conc"] for sn, _ in cd8_sc]
ax.scatter(x8 + 1.5 * w8, orac_hb, marker="D", s=22, color=OI["black"], facecolors="white",
           linewidths=1.0, zorder=6, label="Oracle 4c $H_B$")
ax.set_xticks(x8); ax.set_xticklabels([l for _, l in cd8_sc], fontsize=6.9)
ax.set_ylabel("Held-out LOCO Spearman (4 concordant)")
ax.set_ylim(0.60, 1.11)
ax.set_title(r"Cross-lineage CD8$^+$ (5c unfiltered vs 4c oracle)")
ax.text(0.02, 0.97, "Auto Kasela $\\alpha$: 0.000–0.004\nMatches/beats 4c oracle",
        transform=ax.transAxes, fontsize=5.7, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF8F4", ec=OI["green"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.2, ncol=2, columnspacing=0.40, handlelength=0.90)
panel_label(ax, "a", x=-0.17)

# ---- (b) Score-space leakage: Euclidean vs C-Oblique (FWL)
ax = fig.add_subplot(gs[0, 1])
xb = np.arange(3); wb = 0.25
unres_m = [v14_2["theorem2_exact_orthogonality_assertion"][c]["Expanded6_NM_Act_Treg_Cyto"]["unresidualized"]["max_abs_cohort_corr"] for c in CONDS]
euc_m = [v14_2["theorem2_exact_orthogonality_assertion"][c]["Expanded6_NM_Act_Treg_Cyto"]["euclidean_proj"]["max_abs_cohort_corr"] for c in CONDS]
eps4_lbls = [f"{v15_1['part2_epsilon_sensitivity'][c]['1e-04']['max_abs_cohort_corr_exact']:.1e}" for c in CONDS]
ax.bar(xb - wb, unres_m, width=wb, color=OI["grey"], alpha=0.75, label="Unres.")
ax.bar(xb, euc_m, width=wb, color=OI["vermillion"], alpha=0.88, label="Euclidean")
ax.bar(xb + wb, [0.008] * 3, width=wb, color=OI["green"], alpha=0.95, label=r"C-Obl ($\epsilon{=}0$: $<10^{-14}$)")
for i in range(3):
    ax.text(i, euc_m[i] + 0.02, f"{euc_m[i]:.2f}", ha="center", va="bottom", fontsize=6.8, color=OI["vermillion"], fontweight="bold")
    ax.text(i + wb, 0.03, eps4_lbls[i], ha="center", va="bottom", fontsize=6.2, color=OI["green"], fontweight="bold", rotation=90)
ax.set_xticks(xb); ax.set_xticklabels(CONDS)
ax.set_ylabel(r"Max score-space nuisance $|r|$")
ax.set_ylim(0, 1.24)
ax.set_title("Score-space deconfounding (6 cell states)")
ax.text(0.98, 0.83, "9/9 clean sweep vs Euc.\n"
                    r"$\epsilon=10^{-4}$: $\leq 1.1\times 10^{-5}$" + "\n"
                    r"$C^{(-S)}$ $\max|\Delta\mathrm{AUC}|=0.0015$",
        transform=ax.transAxes, fontsize=5.9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF8F4", ec=OI["green"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8, ncol=3, columnspacing=0.55, handlelength=0.95)
panel_label(ax, "b", x=-0.17)

# ---- (c) Exact NNQP Confounder vs Mediator + 95% CI + 27-test Westfall-Young max-T
ax = fig.add_subplot(gs[1, 0])
xs = np.arange(3); ws = 0.24
p3 = v17_2["part2_confounder_vs_mediator_nnqp"]
for j, (bk, lbl, col) in enumerate([
    ("Unresidualized", "Unadjusted", OI["orange"]),
    ("NM_only_2vec", "NM-only (mediators kept)", OI["sky"]),
    ("Expanded6_All", "6-state C-Oblique", OI["green"]),
]):
    aucs = [p3[c][bk]["Senescence_CellCycle_mTOR_NFkB"]["auroc"] for c in CONDS]
    los = [aucs[i] - p3[CONDS[i]][bk]["Senescence_CellCycle_mTOR_NFkB"]["boot_ci95"][0] for i in range(3)]
    his = [p3[CONDS[i]][bk]["Senescence_CellCycle_mTOR_NFkB"]["boot_ci95"][1] - aucs[i] for i in range(3)]
    ax.bar(xs + (j - 1) * ws, aucs, width=ws, color=col, alpha=0.90, label=lbl,
           edgecolor=OI["black"] if bk == "Expanded6_All" else "none", lw=0.6)
    ax.errorbar(xs + (j - 1) * ws, aucs, yerr=[los, his], fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, zorder=5)
    if bk == "Expanded6_All":
        for i in range(3):
            ax.text(i + (j - 1) * ws, aucs[i] + his[i] + 0.015, f"{aucs[i]:.2f}*", ha="center", va="bottom",
                    fontsize=6.4, fontweight="bold", color=OI["green"])
ax.axhline(0.5, color="#888888", ls="--", lw=0.75)
ax.set_xticks(xs); ax.set_xticklabels(CONDS)
ax.set_ylabel("Sen/mTOR signed AUROC (95% CI)")
ax.set_ylim(0.38, 1.25)
ax.set_title("Confounder vs mediator & 27-test max-T")
ax.text(0.02, 0.97, "3/3 Westfall–Young 27-test\n"
                    r"$p_{\mathrm{maxAUC}}\leq 0.049$ (*); robust to" + "\n"
                    "drop MTOR/RPTOR & EZH2",
        transform=ax.transAxes, fontsize=5.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF8F4", ec=OI["green"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93, fontsize=5.4, labelspacing=0.18, handlelength=1.0)
panel_label(ax, "c", x=-0.17)

# ---- (d) Why 11-cohort C0 ~ C1: accidental sign cancellation
ax = fig.add_subplot(gs[1, 1])
ss8 = v13_3["same_sign_and_smallK_subsets"]["Stim8hr"]
k1_8 = v13_3["single_cohort_K1"]["Stim8hr"]
cats2 = ["Pos-6\n(sum>0)", "Neg-5\n(sum<0)", "K=1\n(11c)", "K=2\n(200x)", "K=3\n(200x)", "K=4\n(200x)"]
c0_v = [ss8["pos6_sumw_gt0"]["C0_auroc"], ss8["neg5_sumw_lt0"]["C0_auroc"],
        k1_8["C0_mean"], ss8["random_K2"]["C0_mean"], ss8["random_K3"]["C0_mean"], ss8["random_K4"]["C0_mean"]]
c1_v = [ss8["pos6_sumw_gt0"]["C1_auroc"], ss8["neg5_sumw_lt0"]["C1_auroc"],
        k1_8["C1_mean"], ss8["random_K2"]["C1_mean"], ss8["random_K3"]["C1_mean"], ss8["random_K4"]["C1_mean"]]
c0_sd = [0, 0, k1_8["C0_sd"], ss8["random_K2"]["C0_sd"], ss8["random_K3"]["C0_sd"], ss8["random_K4"]["C0_sd"]]
c1_sd = [0, 0, k1_8["C1_sd"], ss8["random_K2"]["C1_sd"], ss8["random_K3"]["C1_sd"], ss8["random_K4"]["C1_sd"]]
c0_lo = [np.nan, np.nan, k1_8["C0_min"], ss8["random_K2"]["C0_q05_worst"], ss8["random_K3"]["C0_q05_worst"], ss8["random_K4"]["C0_q05_worst"]]
c1_lo = [np.nan, np.nan, k1_8["C1_min"], ss8["random_K2"]["C1_q05_worst"], ss8["random_K3"]["C1_q05_worst"], ss8["random_K4"]["C1_q05_worst"]]
xp2 = np.arange(len(cats2))
ax.bar(xp2 - 0.18, c0_v, width=0.34, color=OI["vermillion"], alpha=0.85, label=r"Raw $C_0$ ($\pm$SD)")
ax.bar(xp2 + 0.18, c1_v, width=0.34, color=OI["blue"], alpha=0.90, label=r"$H_1$ $C_1$ ($\pm$SD)")
for i in range(2, len(cats2)):
    ax.errorbar(xp2[i] - 0.18, c0_v[i], yerr=c0_sd[i], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=1.8)
    ax.errorbar(xp2[i] + 0.18, c1_v[i], yerr=c1_sd[i], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=1.8)
    ax.scatter([xp2[i] - 0.18], [c0_lo[i]], marker="v", s=16, color=OI["vermillion"], zorder=6, label="worst / 5th %ile" if i == 2 else None)
    ax.scatter([xp2[i] + 0.18], [c1_lo[i]], marker="v", s=16, color=OI["black"], zorder=6)
ax.axhline(0.5, color="#777777", ls="--", lw=0.7)
ax.axvline(1.5, color="#CCCCCC", ls=":", lw=0.6)
for i in [0, 1]:
    ax.text(i - 0.18, c0_v[i] + 0.012, f"{c0_v[i]:.2f}", ha="center", va="bottom", fontsize=6.1, color=OI["vermillion"], fontweight="bold")
    ax.text(i + 0.18, c1_v[i] + 0.012, f"{c1_v[i]:.2f}", ha="center", va="bottom", fontsize=6.1, color=OI["blue"], fontweight="bold")
ax.set_xticks(xp2); ax.set_xticklabels(cats2, fontsize=6.4)
ax.set_ylabel("30-gene T-cell driver AUROC (Stim8hr)")
ax.set_ylim(0.36, 0.96)
ax.set_title(r"Why 11-cohort $C_0 \approx C_1$: accidental cancellation")
ax.text(0.02, 0.96, r"Var($C_0$)/Var($C_1$): $4.8\text{–}6.6\times$" + "\n0/1,800 sign flips ($C_1$)",
        transform=ax.transAxes, fontsize=5.8, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F2F7FB", ec=OI["blue"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.5, labelspacing=0.20)
panel_label(ax, "d", x=-0.17)

fig.savefig(OUT / "ismb_fig2.pdf")
fig.savefig(OUT / "ismb_fig2.png", dpi=300)
plt.close(fig)

# ===================================================================== FIGURE 3
fig = plt.figure(figsize=(7.6, 6.8))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.46, wspace=0.48,
                       left=0.14, right=0.985, top=0.945, bottom=0.085)

# ---- (a) Specificity Control Ladder (Exact NNQP Sex negative control + ||a_t||_2-only)
ax = fig.add_subplot(gs[0, 0])
g_keys = ["Driver_30g", "Sen_mTOR_subgroup", "Arce_108g", "Reactome_TCR_65g", "Reactome_PD1_20g"]
g_lbls = ["30g\nDrv", "Sen/\nmTOR", "Arce\n108g", "TCR\n65g", "PD-1\n20g"]
xg = np.arange(5); wg = 0.20
p2m1 = v16_2["part1_mean3"]
sex17 = v17_2["part3_sex_negative_control_nnqp"]["mean3"]
g3_17 = v17_1["part5_external_gold_11c"]["mean3"]
sen_ug_m3 = float(np.mean([p3[c]["Unresidualized"]["Senescence_CellCycle_mTOR_NFkB"]["auroc"] for c in CONDS]))
sen_c6_m3 = float(np.mean([p3[c]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"]["auroc"] for c in CONDS]))
arce_c6_m3 = float(np.mean([p3[c]["Expanded6_All"]["Arce_108g"]["auroc"] for c in CONDS]))
sex_v = [sex17[k]["Sex_UGLS_HB"] for k in g_keys]
l2_v = [p2m1[k]["L2_norm_only_pos"] for k in g_keys]
ag_u = [g3_17["Driver_30g"]["UGLS_OffDiag_HB"]["auroc_mean3"], sen_ug_m3,
        g3_17["Arce_108g"]["UGLS_OffDiag_HB"]["auroc_mean3"],
        g3_17["Reactome_TCR_65g"]["UGLS_OffDiag_HB"]["auroc_mean3"],
        g3_17["Reactome_PD1_20g"]["UGLS_OffDiag_HB"]["auroc_mean3"]]
ag_c = [p2m1["Driver_30g"]["Aging_CObl6_PG_FA"], sen_c6_m3, arce_c6_m3,
        p2m1["Reactome_TCR_65g"]["Aging_CObl6_PG_FA"], p2m1["Reactome_PD1_20g"]["Aging_CObl6_PG_FA"]]
ax.bar(xg - 1.5 * wg, sex_v, width=wg, color=OI["grey"], alpha=0.78, label="Sex ctrl (7c)")
ax.bar(xg - 0.5 * wg, l2_v, width=wg, color=OI["orange"], alpha=0.80, label=r"$\|a_t\|_2$-only")
ax.bar(xg + 0.5 * wg, ag_u, width=wg, color=OI["blue"], alpha=0.92, label="Aging UGLS ($H_B$)")
ax.bar(xg + 1.5 * wg, ag_c, width=wg, color=OI["green"], alpha=0.95, edgecolor=OI["black"], lw=0.5, label="Aging + C-Obl6")
ax.axhline(0.50, color="#666666", ls="--", lw=0.75)
ax.set_xticks(xg); ax.set_xticklabels(g_lbls, fontsize=6.9)
ax.set_ylabel("AUROC (3-cond mean)")
ax.set_ylim(0.38, 0.94)
ax.set_title(r"Specificity controls (Sex & $\|a_t\|_2$)")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.6, ncol=2, columnspacing=0.45, handlelength=0.95)
panel_label(ax, "a", x=-0.22)

# ---- (b) Enlarged-Font 5-Column External Validation Heatmap (Exact NNQP)
ax = fig.add_subplot(gs[0, 1])
col_labels = [r"$C_0$", r"$H_1$", "UGLS\n($H_B$)", "UGLS+\nC-Obl6", "1-src\nproj"]
cob_s4 = np.mean([v14_2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["C_Oblique"]["external_gold"]["Suite4_Driver_30g"]["Equal"]["auroc"] for c in CONDS])
cob_tc = np.mean([v14_2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["C_Oblique"]["external_gold"]["Reactome_TCR_65g"]["Equal"]["auroc"] for c in CONDS])
cob_pd = np.mean([v14_2["deconfounding_comparison"][c]["Expanded6_NM_Act_Treg_Cyto"]["C_Oblique"]["external_gold"]["Reactome_PD1_20g"]["Equal"]["auroc"] for c in CONDS])
m5_14 = v14_1["external_gold_11cohorts"]["mean3"]


def t12_mean3(tname, mname):
    t = v12_4["tests"][tname]
    tc = t["conditions"] if "conditions" in t else t
    return float(np.mean([tc[c]["methods"][mname]["auroc"] for c in CONDS]))


t4p = v14_4["part1_tierC_power_analysis"]["mean3_summary"]
row_labels = [
    "30g T-cell driv.",
    "Arce 2025 (108g)",
    "TCR sig. (65g)",
    "PD-1 sig. (20g)",
    f"GenAge-H (≥{t4p['GenAge_Human|abs']['min_detectable_AUROC_80pct_alpha05']:.2f})",
    f"GenAge-M (≥{t4p['GenAge_Models|abs']['min_detectable_AUROC_80pct_alpha05']:.2f})",
    f"CellAge (≥{t4p['CellAge|abs']['min_detectable_AUROC_80pct_alpha05']:.2f})",
    f"SenMayo (≥{t4p['SenMayo|abs']['min_detectable_AUROC_80pct_alpha05']:.2f})",
    f"GWAS (≥{t4p['Longevity_GWAS_union|abs']['min_detectable_AUROC_80pct_alpha05']:.2f})",
    f"Drugs (≥{t4p['Drug_Targets|dir_neg']['min_detectable_AUROC_80pct_alpha05']:.2f})",
]
mat = np.array([
    [g3_17["Driver_30g"]["Raw_C0"]["auroc_mean3"], g3_17["Driver_30g"]["H1_Equal"]["auroc_mean3"],
     g3_17["Driver_30g"]["UGLS_OffDiag_HB"]["auroc_mean3"], cob_s4, m5_14["Suite4_Driver_30g"]["M5_V2_HardProj"]["auroc_mean3"]],
    [g3_17["Arce_108g"]["Raw_C0"]["auroc_mean3"], g3_17["Arce_108g"]["H1_Equal"]["auroc_mean3"],
     g3_17["Arce_108g"]["UGLS_OffDiag_HB"]["auroc_mean3"], arce_c6_m3, m5_14["Arce2025_CRISPR_108g"]["M5_V2_HardProj"]["auroc_mean3"]],
    [g3_17["Reactome_TCR_65g"]["Raw_C0"]["auroc_mean3"], g3_17["Reactome_TCR_65g"]["H1_Equal"]["auroc_mean3"],
     g3_17["Reactome_TCR_65g"]["UGLS_OffDiag_HB"]["auroc_mean3"], cob_tc, m5_14["Reactome_TCR_65g"]["M5_V2_HardProj"]["auroc_mean3"]],
    [g3_17["Reactome_PD1_20g"]["Raw_C0"]["auroc_mean3"], g3_17["Reactome_PD1_20g"]["H1_Equal"]["auroc_mean3"],
     g3_17["Reactome_PD1_20g"]["UGLS_OffDiag_HB"]["auroc_mean3"], cob_pd, m5_14["Reactome_PD1_20g"]["M5_V2_HardProj"]["auroc_mean3"]],
    [t12_mean3("genage_human|abs", "M0_C0"), t4p["GenAge_Human|abs"]["C1_auroc_mean3"], t4p["GenAge_Human|abs"]["PerturbGLS_FA_auroc_mean3"], np.nan, t12_mean3("genage_human|abs", "M5_V2")],
    [t12_mean3("genage_models|pro_vs_bg", "M0_C0"), t4p["GenAge_Models|abs"]["C1_auroc_mean3"], t4p["GenAge_Models|abs"]["PerturbGLS_FA_auroc_mean3"], np.nan, t12_mean3("genage_models|pro_vs_bg", "M5_V2")],
    [t12_mean3("cellage|induces_vs_bg", "M0_C0"), t4p["CellAge|abs"]["C1_auroc_mean3"], t4p["CellAge|abs"]["PerturbGLS_FA_auroc_mean3"], np.nan, t12_mean3("cellage|induces_vs_bg", "M5_V2")],
    [t12_mean3("senmayo|abs", "M0_C0"), t4p["SenMayo|abs"]["C1_auroc_mean3"], t4p["SenMayo|abs"]["PerturbGLS_FA_auroc_mean3"], np.nan, t12_mean3("senmayo|abs", "M5_V2")],
    [t12_mean3("gwas_union|abs", "M0_C0"), t4p["Longevity_GWAS_union|abs"]["C1_auroc_mean3"], t4p["Longevity_GWAS_union|abs"]["PerturbGLS_FA_auroc_mean3"], np.nan, t12_mean3("gwas_union|abs", "M5_V2")],
    [t12_mean3("drug_targets|dir_neg", "M0_C0"), t4p["Drug_Targets|dir_neg"]["C1_auroc_mean3"], t4p["Drug_Targets|dir_neg"]["PerturbGLS_FA_auroc_mean3"], np.nan, t12_mean3("drug_targets|dir_neg", "M5_V2")],
])
cmap = LinearSegmentedColormap.from_list("oi_div", ["#D55E00", "#F7F7F7", "#0072B2"])
cmap.set_bad(color="#EFEFEF")
ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0.45, vmax=0.72, aspect="auto")
ax.axhline(3.5, color="white", lw=2.6)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(col_labels, fontsize=7.0)
ax.set_yticks(np.arange(10)); ax.set_yticklabels(row_labels, fontsize=6.7)
for i in range(10):
    for j in range(5):
        val = mat[i, j]
        if np.isnan(val):
            ax.text(j, i, "—", ha="center", va="center", fontsize=6.8, color="#999999")
        else:
            txt_c = "white" if (val >= 0.65 or val <= 0.47) else "black"
            fw = "bold" if (i in (0, 1) and j == 2) else "normal"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=txt_c, fontweight=fw)
ax.set_title("External validation & Tier C 80% power")
panel_label(ax, "b", x=-0.42)

# ---- (c) Zhu 3 disjoint 2-vs-2 donor splits (Exact NNQP)
ax = fig.add_subplot(gs[1, 0])
dr = v17_1["part6_zhu_2v2_donor_reliability"]
xd = np.arange(3); wd = 0.23
for j, (mk, lbl, col) in enumerate([
    ("H1_Equal", r"$H_1$ Equal", OI["sky"]),
    ("HB_Equal", r"$H_B$ Equal", OI["blue"]),
    ("UGLS_OffDiag_HB", "UGLS_OffDiag ($H_B$)", OI["green"]),
]):
    vs = [dr[c][mk]["split_half_mean"] for c in CONDS]
    ax.bar(xd + (j - 1) * wd, vs, width=wd, color=col, alpha=0.92, label=lbl,
           edgecolor=OI["black"] if mk == "UGLS_OffDiag_HB" else "none", lw=0.6)
    if mk == "UGLS_OffDiag_HB":
        for i, v in enumerate(vs):
            sb = dr[CONDS[i]][mk]["sb4"]
            ax.text(i + (j - 1) * wd, v + 0.008, f"{v:.3f}\n(SB4 {sb:.2f})", ha="center", va="bottom",
                    fontsize=5.9, fontweight="bold", color=OI["green"])
ax.set_xticks(xd); ax.set_xticklabels(CONDS)
ax.set_ylabel("Disjoint 2-vs-2 donor Spearman")
ax.set_ylim(0.0, 0.48)
ax.set_title("Zhu 2026 donor stability (3 disjoint 2v2 splits)")
ax.text(0.98, 0.96, "UGLS > H1 & HB in 9/9 splits\nModest +0.004 to +0.014\nZero 1-donor bias",
        transform=ax.transAxes, fontsize=5.6, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.20", fc="#EEF8F4", ec=OI["green"], lw=0.5))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=5.8)
panel_label(ax, "c", x=-0.22)

# ---- (d) Exact NNQP Top-10 Concrete T-Cell Regulators (100% matching Table S40; Younger-like / Older-like only!)
ax = fig.add_subplot(gs[1, 1])
u_y = {r["gene"]: r for r in v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_younger_like"]}
c_y = {r["gene"]: r for r in v17_2["part5_candidates_nnqp"]["UGLS_CObl6_top20_younger_like"]}
u_o = {r["gene"]: r for r in v17_2["part5_candidates_nnqp"]["UGLS_OffDiag_HB_top20_older_like"]}
cands = [
    ("SMARCE1", np.mean(u_y["SMARCE1"]["z_Rest_8hr_48hr"]), "100% dc", OI["blue"]),
    ("STAT5B", np.mean(u_y["STAT5B"]["z_Rest_8hr_48hr"]), "Arce/GenAge", OI["blue"]),
    ("BHLHE40", np.mean(u_y["BHLHE40"]["z_Rest_8hr_48hr"]), "30g/CellAge", OI["blue"]),
    ("CREBBP", np.mean(u_y["CREBBP"]["z_Rest_8hr_48hr"]), "GenAge", OI["blue"]),
    ("KLF2", np.mean(u_y["KLF2"]["z_Rest_8hr_48hr"]), "30g/Arce", OI["blue"]),
    ("SMARCB1", np.mean(u_y["SMARCB1"]["z_Rest_8hr_48hr"]), f"+{int(round(u_y['SMARCB1']['rank_gain_from_C0']))} vs C0", OI["sky"]),
    ("AKT1S1*", np.mean(c_y["AKT1S1"]["z_Rest_8hr_48hr"]), f"+{int(round(c_y['AKT1S1']['rank_gain_from_C0']))} (C-Obl)", OI["green"]),
    ("RB1CC1", np.mean(u_o["RB1CC1"]["z_Rest_8hr_48hr"]), "Autophagy", OI["orange"]),
    ("UBA2", np.mean(u_o["UBA2"]["z_Rest_8hr_48hr"]), "SUMOyl.", OI["vermillion"]),
    ("ZAP70", np.mean(u_o["ZAP70"]["z_Rest_8hr_48hr"]), f"TCR (+{int(round(u_o['ZAP70']['rank_gain_from_C0']))})", OI["vermillion"]),
]
yc = np.arange(len(cands))[::-1]
zv = [c[1] for c in cands]
cc = [c[3] for c in cands]
ax.barh(yc, zv, color=cc, height=0.68, alpha=0.90)
ax.axvline(0, color=OI["black"], lw=0.75)
ax.set_yticks(yc)
ax.set_yticklabels([c[0] for c in cands], fontsize=7.0, fontweight="bold")
ax.set_xlabel("3-condition mean perturbation z-score")
ax.set_title("Top candidate T-cell regulators (Exact NNQP)")
ax.set_xlim(-10.5, 11.4)
ax.set_ylim(-1.25, 9.7)
for y_i, (_, z_val, tag, _) in zip(yc, cands):
    if z_val < 0:
        ax.text(z_val - 0.22, y_i, tag, va="center", ha="right", fontsize=5.8, color="#222222")
    else:
        ax.text(z_val + 0.22, y_i, tag, va="center", ha="left", fontsize=5.8, color="#222222")
ax.text(0.02, 0.02, "← Younger-like KO", transform=ax.transAxes, fontsize=5.8, color=OI["blue"], fontweight="bold")
ax.text(0.98, 0.02, "Older-like KO →", transform=ax.transAxes, fontsize=5.8, ha="right", color=OI["vermillion"], fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
panel_label(ax, "d", x=-0.30)

fig.savefig(OUT / "ismb_fig3.pdf")
fig.savefig(OUT / "ismb_fig3.png", dpi=300)
plt.close(fig)

print("ALL 3 V17 FIGURES GENERATED ->", OUT)
