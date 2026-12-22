"""Figure 3 — external Zhu RNA conditions (fixed 12 targets) and genome-scale screen.

Panels
  a  cross-combination 8x8 Spearman matrices (shared 12 targets) for Rest / Stim8hr / Stim48hr
  b  same-combination vs cross-combination Spearman for Zhu vs GSE78840 and the non-age
     reference (Th2/Th1) across the three conditions
  c  genome-scale screen (Zhu DE_stats, ~11.3k targets per condition, 5,116-gene axis):
     Spearman of perturbation scores for Zhu vs each other signature
  d  top-k overlap curve for Zhu vs GSE78840 / CIMA / SoundLife / GSE275067 in the screen

Reads external_ext.json, screen_summary.json, screen_scores.npz.
Writes 04_results/figures/fig3_external.png/.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB = ROOT / "04_results" / "tables"
FIG = ROOT / "04_results" / "figures"

OK = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
          purple="#CC79A7", sky="#56B4E9", grey="#8C8C8C", dark="#222222", yellow="#F0E442")


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.6,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def main():
    style()
    ext = json.loads((TAB / "external_ext.json").read_text())
    scr = json.loads((TAB / "screen_summary.json").read_text())
    names = ext["names"]
    short = ["Zhu", "GSE78840", "GSE275067", "GSE271896", "CIMA", "SoundLife", "Th2Th1 Ota", "Th2Th1 Holl"]
    conds = ["Rest", "Stim8hr", "Stim48hr"]
    cmap = LinearSegmentedColormap.from_list("pb", ["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"])

    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.42, left=0.085, right=0.975,
                          top=0.905, bottom=0.065, height_ratios=[1.0, 0.95, 0.95])

    # ---------------- a: three matrices --------------------------------------
    gs_a = gs[0, :].subgridspec(1, 3, wspace=0.22)
    for k, c in enumerate(conds):
        M = np.array(ext["condition"][c]["cross_combination"], dtype=float)
        axm = fig.add_subplot(gs_a[0, k])
        im = axm.imshow(M, cmap=cmap, vmin=-0.9, vmax=0.9)
        for i in range(8):
            for j in range(8):
                if i == j:
                    continue
                v = M[i, j]
                if j < i:
                    axm.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−").replace("-0", "−"),
                             ha="center", va="center", fontsize=3.9,
                             color="white" if abs(v) > 0.52 else "#222222")
        axm.set_xticks(range(8)); axm.set_yticks(range(8))
        axm.set_xticklabels(["Zhu", "78840", "275067", "271896", "CIMA", "SoundL", "Ota", "Holl"], rotation=55, ha="right", fontsize=4.3)
        axm.set_yticklabels(["Zhu", "78840", "275067", "271896", "CIMA", "SoundL", "Ota", "Holl"] if k == 0 else [],
                            fontsize=4.3)
        axm.set_title(c, fontsize=6.2, pad=2)
        axm.tick_params(length=0, pad=1)
        for s_ in axm.spines.values():
            s_.set_visible(False)
        if k == 2:
            cb = fig.colorbar(im, ax=axm, fraction=0.05, pad=0.02, shrink=0.80)
            cb.ax.tick_params(labelsize=4.2, width=0.3)
            cb.outline.set_visible(False)
            cb.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])
    fig.text(0.005, 0.988, "a  Cross-donor-combination Spearman between signatures (12 common targets; lower triangle)",
             fontsize=7.2, fontweight="bold", ha="left", va="top")
    fig.text(0.005, 0.962, "   diagonal = same signature across the two donor-pair combinations; upper triangle omitted",
             fontsize=5.0, color="#666666", ha="left", va="top")

    # ---------------- b: same vs cross combination ----------------------------
    axb = fig.add_subplot(gs[1, 0])
    x = np.arange(3)
    w = 0.34
    same_zg = [ext["condition"][c]["same_combination"][0][1] for c in conds]
    cross_zg = [ext["condition"][c]["cross_combination"][0][1] for c in conds]
    same_oh = [ext["condition"][c]["same_combination"][6][7] for c in conds]
    cross_oh = [ext["condition"][c]["cross_combination"][6][7] for c in conds]
    axb.bar(x - w / 2, same_zg, w, color=OK["sky"], label="Zhu vs GSE78840 · same combination")
    axb.bar(x + w / 2, cross_zg, w, color=OK["blue"], label="Zhu vs GSE78840 · cross combination")
    axb.plot(x - w / 2, same_oh, "o", color=OK["orange"], ms=3.5, label="Th2/Th1 · same combination")
    axb.plot(x + w / 2, cross_oh, "o", color=OK["red"], ms=3.5, label="Th2/Th1 · cross combination")
    for k in range(3):
        axb.text(k - w / 2, same_zg[k] + (0.03 if same_zg[k] >= 0 else -0.09), f"{same_zg[k]:.2f}", ha="center", fontsize=4.6)
        axb.text(k + w / 2, cross_zg[k] + (0.03 if cross_zg[k] >= 0 else -0.09), f"{cross_zg[k]:.2f}", ha="center", fontsize=4.6)
    axb.axhline(0, color=OK["dark"], lw=0.4)
    axb.set_xticks(x)
    axb.set_xticklabels(conds, fontsize=5.8)
    axb.set_ylim(-0.35, 1.28)
    axb.set_ylabel("Spearman (12 targets)")
    axb.set_title("b  Shared donor-pair inflates agreement", loc="left", fontsize=7.0, fontweight="bold")
    axb.legend(fontsize=4.0, frameon=False, loc="upper left", ncol=1, handlelength=1.0, labelspacing=0.25)

    # ---------------- c: genome-scale screen ---------------------------------
    axc = fig.add_subplot(gs[1, 1])
    snames = scr["signature_names"]
    others = ["GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen", "Th2Th1_Ota", "Th2Th1_Hollbacker"]
    oshort = ["GSE78840", "GSE275067", "GSE271896", "CIMA", "SoundLife", "Th2/Th1 Ota", "Th2/Th1 Holl"]
    colors = [OK["blue"], OK["orange"], OK["green"], OK["red"], OK["purple"], OK["grey"], "#444444"]
    xx = np.arange(len(others))
    for ci, c in enumerate(conds):
        M = np.array(scr[c]["corr"], dtype=float)
        vals = [M[0, snames.index(o)] for o in others]
        axc.plot(xx + (ci - 1) * 0.16, vals, "o-", ms=2.6, lw=0.6, color=[OK["dark"], OK["sky"], OK["purple"]][ci], label=c,
                 alpha=0.9)
    axc.axhline(0, color=OK["dark"], lw=0.4)
    axc.set_xticks(xx)
    axc.set_xticklabels(oshort, rotation=35, ha="right", fontsize=4.9)
    axc.set_ylim(-1.05, 1.05)
    axc.set_ylabel("screen Spearman with Zhu score")
    axc.set_title("c  Genome-scale screen (~11.3k targets)", loc="left", fontsize=7.0, fontweight="bold")
    axc.legend(fontsize=4.5, frameon=False, loc="lower left", ncol=3, handlelength=1.0, columnspacing=0.8)

    # ---------------- d: top-k overlap curve ---------------------------------
    axd = fig.add_subplot(gs[2, 0])
    sc = np.load(TAB / "screen_scores.npz", allow_pickle=True)
    sn = [str(s) for s in sc["names"]]
    ks = [20, 50, 100, 200, 500, 1000, 2000]
    for c, ls in zip(conds, ["-", "--", ":"]):
        S = sc[c + "_score"].astype(np.float64)
        i1 = sn.index("Zhu_OneK1K")
        for nm, col in [("GSE78840", OK["blue"]), ("CIMA_CD4", OK["red"]), ("SoundLife_frozen", OK["purple"]),
                        ("GSE275067_disc", OK["orange"])]:
            i2 = sn.index(nm)
            frac = []
            for k in ks:
                a = set(np.argsort(-S[i1])[:k]); b = set(np.argsort(-S[i2])[:k])
                frac.append(len(a & b) / k)
            axd.plot(ks, frac, ls=ls, color=col, lw=0.8,
                     label=nm if c == "Rest" else None, alpha=0.9)
    n = S.shape[1]
    axd.plot(ks, [k / n for k in ks], color=OK["dark"], lw=0.6, ls=(0, (1, 1)))
    axd.text(ks[-1], ks[-1] / n * 1.4, "chance", fontsize=4.4, ha="right", color=OK["dark"])
    axd.set_xscale("log")
    axd.set_xticks(ks); axd.set_xticklabels([str(k) for k in ks], fontsize=5.2)
    axd.set_ylim(0, 0.85)
    axd.set_xlabel("top-k targets in screen")
    axd.set_ylabel("overlap fraction with Zhu top-k")
    axd.set_title("d  Top-k overlap in screen (line: Rest/Stim8hr/Stim48hr)", loc="left", fontsize=7.0, fontweight="bold")
    axd.legend(fontsize=4.4, frameon=False, loc="upper right", handlelength=1.3, labelspacing=0.25)

    # ---------------- e: non-age reference across all three conditions --------
    axe = fig.add_subplot(gs[2, 1])
    # mean age-source pair rho vs reference pair in external conditions
    vals_age = [np.mean(np.array(ext["condition"][c]["cross_combination"])[:6, :6][~np.eye(6, dtype=bool)])
                for c in conds]
    vals_pair = [ext["condition"][c]["zhu_vs_gse78840_cross"] for c in conds]
    vals_ref = [ext["condition"][c]["ota_vs_hollbacker_cross"] for c in conds]
    x = np.arange(3)
    w = 0.26
    axe.bar(x - w, vals_age, w, color=OK["blue"], label="mean of 15 age pairs")
    axe.bar(x, vals_pair, w, color=OK["sky"], label="Zhu–GSE78840")
    axe.bar(x + w, vals_ref, w, color=OK["orange"], label="Th2/Th1 reference")
    for k in range(3):
        axe.text(k - w, vals_age[k] + (0.03 if vals_age[k] >= 0 else -0.09), f"{vals_age[k]:.2f}", ha="center", fontsize=4.5)
        axe.text(k, vals_pair[k] + (0.03 if vals_pair[k] >= 0 else -0.09), f"{vals_pair[k]:.2f}", ha="center", fontsize=4.5)
        axe.text(k + w, vals_ref[k] + 0.03, f"{vals_ref[k]:.2f}", ha="center", fontsize=4.5)
    axe.axhline(0, color=OK["dark"], lw=0.4)
    axe.set_xticks(x); axe.set_xticklabels(conds, fontsize=5.8)
    axe.set_ylim(-0.28, 1.0)
    axe.set_ylabel("cross-combination Spearman (12 targets)")
    axe.set_title("e  Age vs non-age reference programs", loc="left", fontsize=7.0, fontweight="bold")
    axe.legend(fontsize=4.4, frameon=False, loc="upper left", handlelength=1.1, labelspacing=0.25)

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig3_external.png", bbox_inches="tight")
    fig.savefig(FIG / "fig3_external.pdf", bbox_inches="tight")
    print("saved", FIG / "fig3_external.png")


if __name__ == "__main__":
    main()
