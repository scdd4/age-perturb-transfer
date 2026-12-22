"""Figure 4 — genome-scale evaluation protocol: null controls, weight schemes, QC strata, metric alignment.

Panels
  a  observed cross-source agreement vs null controls (gene-strata permutation, target-label permutation),
     bars per condition with null mean / 95th percentile markers and bootstrap CI error bars
  b  weight-scheme benchmark: mean cross-source Spearman across 11 schemes, 3 conditions
  c  QC strata: mean cross-source Spearman (and Zhu–GSE78840 pair) vs target filter
  d  metric alignment: observed source-pair Spearman vs covariance-metric predicted correlation
     (C = cov(A)) and vs plain weight Pearson, per condition (15 pairs each)

Reads 04_results/tables/screen_protocol.json.
Writes 04_results/figures/fig4_protocol.png/.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB = ROOT / "04_results" / "tables"
FIG = ROOT / "04_results" / "figures"

OK = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
          purple="#CC79A7", sky="#56B4E9", grey="#8C8C8C", dark="#222222", yellow="#F0E442")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
CCOL = {"Rest": OK["dark"], "Stim8hr": OK["sky"], "Stim48hr": OK["purple"]}
SCHEMES = ["raw", "clip5", "clip3", "clip2", "clip1", "quantile_rank", "sign_only",
           "top10pct", "top1", "top5", "top20"]
SLAB = ["raw", "clip ±5", "clip ±3", "clip ±2", "clip ±1", "quantile\nrank", "sign\nonly",
        "top 10%\n|w|", "top 1%", "top 5%", "top 20%"]
QCS = ["all", "onsign", "de>=10", "de>=25", "de>=50", "de>=100", "dcorr>0.05", "dcorr>0.10", "~lowgex", "combo"]
QLAB = ["all", "on-target\nsignif.", "DE≥10", "DE≥25", "DE≥50", "DE≥100", "dcorr\n>0.05", "dcorr\n>0.10", "not low\nexpr.", "combo"]


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.6,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def main():
    style()
    P = json.loads((TAB / "screen_protocol.json").read_text())
    fig = plt.figure(figsize=(7.2, 6.7))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.34, left=0.085, right=0.975, top=0.935, bottom=0.085)

    # ---------------- a: observed vs null controls -------------------------
    axa = fig.add_subplot(gs[0, 0])
    x = np.arange(3)
    w = 0.34
    obs = [P["conditions"][c]["baseline6"]["mean"] for c in CONDS]
    lo = [P["conditions"][c]["baseline6"]["mean"] - P["conditions"][c]["boot_ci95"][0] for c in CONDS]
    hi = [P["conditions"][c]["boot_ci95"][1] - P["conditions"][c]["baseline6"]["mean"] for c in CONDS]
    ng_m = [P["conditions"][c]["null_genestrata"]["mean"] for c in CONDS]
    ng_q = [P["conditions"][c]["null_genestrata"]["q95"] for c in CONDS]
    nt_m = [P["conditions"][c]["null_targetlabel"]["mean"] for c in CONDS]
    nt_q = [P["conditions"][c]["null_targetlabel"]["q95"] for c in CONDS]
    axa.bar(x - w / 2, obs, w, color=[CCOL[c] for c in CONDS], yerr=[lo, hi], capsize=2.0, error_kw=dict(lw=0.7))
    axa.bar(x + w / 2, ng_m, w, color=OK["grey"], alpha=0.8, label="gene-strata permutation (mean)")
    axa.plot(x + w / 2, ng_q, "_", color=OK["dark"], ms=8, mew=1.0, label="gene-strata null 95th pct")
    axa.plot(x - w / 2, nt_q, "_", color=OK["red"], ms=8, mew=1.0, label="target-label null 95th pct")
    for k in range(3):
        axa.text(k - w / 2, obs[k] + 0.012, f"{obs[k]:.3f}", ha="center", fontsize=5.0)
    axa.set_xticks(x)
    axa.set_xticklabels(CONDS)
    axa.set_ylim(0, 0.24)
    axa.set_ylabel("mean cross-source Spearman")
    axa.set_title("a  Observed agreement vs null controls", loc="left", fontsize=7.0, fontweight="bold")
    axa.legend(fontsize=4.4, frameon=False, loc="upper left", handlelength=1.2, labelspacing=0.25)

    # ---------------- b: scheme benchmark --------------------------------
    axb = fig.add_subplot(gs[0, 1])
    xs = np.arange(len(SCHEMES))
    ww = 0.27
    for k, c in enumerate(CONDS):
        vals = [P["conditions"][c]["schemes"][s]["mean"] for s in SCHEMES]
        axb.plot(xs + (k - 1) * ww, vals, "o", ms=2.6, color=CCOL[c], label=c)
    axb.set_xticks(xs)
    axb.set_xticklabels(SLAB, rotation=55, ha="right", fontsize=4.9)
    axb.axhline(0, color=OK["dark"], lw=0.4)
    axb.set_ylim(0, 0.33)
    axb.set_ylabel("mean cross-source Spearman")
    axb.set_title("b  Weight-scheme benchmark", loc="left", fontsize=7.0, fontweight="bold")
    axb.legend(fontsize=4.6, frameon=False, loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.8)

    # ---------------- c: QC strata ---------------------------------------
    axc = fig.add_subplot(gs[1, 0])
    xq = np.arange(len(QCS))
    for k, c in enumerate(CONDS):
        q = P["conditions"][c]["qc"]
        vals = [q[s]["mean"] for s in QCS]
        axc.plot(xq + (k - 1) * 0.14, vals, "o-", ms=2.4, lw=0.6, color=CCOL[c], label=c)
    axc.set_xticks(xq)
    axc.set_xticklabels(QLAB, rotation=55, ha="right", fontsize=4.7)
    axc.axhline(0, color=OK["dark"], lw=0.4)
    axc.set_ylim(0, 0.20)
    axc.set_ylabel("mean cross-source Spearman")
    axc.set_title("c  Target QC strata", loc="left", fontsize=7.0, fontweight="bold")
    axc.legend(fontsize=4.8, frameon=False, loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.8)

    # ---------------- d: metric alignment -------------------------------
    axd = fig.add_subplot(gs[1, 1])
    iu = np.triu_indices(6, 1)
    for c in CONDS:
        r = P["conditions"][c]
        obs_m = np.array(r["baseline6"]["mat"])[iu]
        ml = np.array(r["metric_alignment"]["mat_metric"])[iu]
        mp = np.array(r["metric_alignment"]["mat_weight_pearson"])[iu]
        axd.scatter(ml, obs_m, s=11, color=CCOL[c], alpha=0.9, edgecolor="white", linewidth=0.3,
                    label=f"{c}: C-metric r={r['metric_alignment']['corr_metric_vs_obs']:.3f}")
        axd.scatter(mp, obs_m, s=8, facecolor="none", edgecolor=CCOL[c], linewidth=0.5, alpha=0.7,
                    marker="s", label=f"{c}: weight r={r['metric_alignment']['corr_weightpearson_vs_obs']:.3f}")
    lim = (-0.65, 1.02)
    axd.plot(lim, lim, color=OK["dark"], lw=0.5, ls=(0, (2, 1.5)))
    axd.axhline(0, color=OK["grey"], lw=0.3)
    axd.axvline(0, color=OK["grey"], lw=0.3)
    axd.set_xlim(lim); axd.set_ylim(lim)
    axd.set_xlabel("pairwise agreement predicted by weight vectors")
    axd.set_ylabel("observed source-pair Spearman")
    axd.set_title("d  Covariance metric predicts source-pair agreement", loc="left", fontsize=7.0, fontweight="bold")
    axd.legend(fontsize=3.9, frameon=False, loc="upper left", handlelength=1.0, labelspacing=0.2, ncol=1)
    # closed-form prediction (arcsin) points are overlaid from screen_v3.json
    V_ = json.loads((TAB / "screen_v3.json").read_text())
    for k, c in enumerate(CONDS):
        a = V_["conditions"][c]["arcsin"]
        ob = np.array(a["obs_raw_mat"])[iu]
        pr = np.array(a["pred_raw_mat"])[iu]
        axd.scatter(pr, ob, s=9, facecolor="none", edgecolor=CCOL[c], linewidth=0.5, marker="o", alpha=0.75,
                    label=(f"{c}: arcsin r={a['raw_r']:.3f}" if k == 0 else None))
    axd.legend(fontsize=3.9, frameon=False, loc="upper left", handlelength=1.0, labelspacing=0.2, ncol=1)

    fig.text(0.005, 0.992, "Genome-scale evaluation protocol (Zhu 2026 screen, 5,116-gene axis, 6 age signatures)",
             fontsize=7.4, fontweight="bold", ha="left", va="top")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig4_protocol.png", bbox_inches="tight")
    fig.savefig(FIG / "fig4_protocol.pdf", bbox_inches="tight")
    print("saved", FIG / "fig4_protocol.png")


if __name__ == "__main__":
    main()
