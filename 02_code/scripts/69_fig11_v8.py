"""Figure 11 (v8) — robustness of the cross-source mean to source subsets, weight truncation and gene subsets.
Compact four-panel figure for the ISMB/ECCB 2027 main text (ismb_fig3).

Panels
  a  leave-one-source-out mean agreement on the Zhu screen (raw weights): filled diamond = full six-source mean,
     open circles = mean after dropping each source; one row per condition.
  b  the same for module-projected weights.
  c  weight truncation: keep only the top-q fraction of |w| genes per source (q = 0.5% ... 100%); open circles =
     raw, filled squares = module-projected; one colour per condition.
  d  split-half sources: for each of the 13 panels, mean agreement within half A (Zhu, GSE275067, CIMA) versus
     half B (GSE78840, GSE271896, SoundLife frozen); raw (grey) and module-projected (blue).

Reads 04_results/tables/screen_v8.json, screen_v7.json.
Writes 04_results/figures/ismb_fig3.png/.pdf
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
          purple="#CC79A7", sky="#56B4E9", grey="#8C8C8C", dark="#222222")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
COL = {"Rest": OK["blue"], "Stim8hr": OK["orange"], "Stim48hr": OK["green"]}
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.4,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel(ax, letter, title, pad=2.5):
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=5.9, pad=pad)


def loss_panel(ax, v7, v8, key, fullkey, xlim, xlabel, letter, title):
    # rows: condition (bottom to top), within each: 6 dropped sources
    y = 0.0
    centers, labels, colors = [], [], []
    for c in CONDS:
        full = v7["conditions"][c]["agreement"][fullkey]
        lo = v8["conditions"][c][key]["loss_out"]
        ax.plot([full], [y + 2.5], marker="D", ms=3.4, color=COL[c], mec="k", mew=0.3, zorder=3)
        for k in AGE6:
            ax.plot([lo[k]], [y], marker="o", ms=3.1, mfc="white", mec=COL[c], mew=0.8, zorder=3)
            y += 1
        centers.append(y - 3.0); labels.append(c); colors.append(COL[c])
        y += 1.0
    ax.axvline(0, color="#999999", lw=0.4, ls=":", zorder=0)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    for lab, col in zip(ax.get_yticklabels(), colors):
        lab.set_color(col)
        lab.set_fontsize(5.6)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_ylim(-1, y - 0.5)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, fontsize=5.6, labelpad=1.5)
    panel(ax, letter, title)


def threshold_panel(ax, v8):
    for c in CONDS:
        wt = v8["conditions"][c]["weight_threshold"]
        q = np.array([float(k) for k in wt])
        raw = np.array([wt[k]["raw"] for k in wt])
        mod = np.array([wt[k]["mod"] for k in wt])
        o = np.argsort(q)
        ax.plot(q[o] * 100, raw[o], "-o", ms=2.3, lw=0.8, color=COL[c], mfc="white", mew=0.6, label=c)
        ax.plot(q[o] * 100, mod[o], "-s", ms=2.3, lw=0.9, color=COL[c])
    ax.set_xscale("log")
    ax.set_xlabel("genes kept per source, top $q$ of $|w|$ (%)", fontsize=5.6, labelpad=1.5)
    ax.set_ylabel("mean cross-source Spearman", fontsize=5.6, labelpad=1.5)
    ax.set_ylim(0, 0.86)
    ax.axhline(0.15, color="#999999", lw=0.4, ls=":")
    ax.legend(fontsize=4.8, ncol=3, frameon=False, loc="lower right", handlelength=1.4, columnspacing=0.7,
              handletextpad=0.35, borderaxespad=0.15)
    ax.text(0.02, 0.965, "open: raw   filled: module", transform=ax.transAxes, fontsize=4.4, color="#444444", va="top")
    panel(ax, "c", "weight truncation")


def splithalf_panel(ax, v8):
    sr, sm = v8["split_half_raw"], v8["split_half_mod"]
    xr = [sr["halfA"][p] for p in sr["halfA"]]
    yr = [sr["halfB"][p] for p in sr["halfA"]]
    xm = [sm["halfA"][p] for p in sm["halfA"]]
    ym = [sm["halfB"][p] for p in sm["halfA"]]
    ax.plot([-0.1, 1], [-0.1, 1], color="#999999", lw=0.4, ls=":")
    ax.axhline(0, color="#bbbbbb", lw=0.3); ax.axvline(0, color="#bbbbbb", lw=0.3)
    ax.plot(xr, yr, "o", ms=3.0, mfc="white", mec=OK["grey"], mew=0.8, label="raw")
    ax.plot(xm, ym, "s", ms=3.0, color=OK["blue"], alpha=0.85, label="module")
    ax.set_xlabel("mean agreement, half A", fontsize=5.6, labelpad=1.5)
    ax.set_ylabel("mean agreement, half B", fontsize=5.6, labelpad=1.5)
    ax.set_xlim(-0.12, 1.0); ax.set_ylim(-0.12, 1.0)
    ax.legend(fontsize=4.8, frameon=False, loc="upper left", handlelength=1.2, handletextpad=0.3, borderaxespad=0.2)
    ax.text(0.97, 0.03, f"panel rank $r_s$: raw {sr['panel_level_spearman']:.2f}\nmodule {sm['panel_level_spearman']:.2f}",
            transform=ax.transAxes, fontsize=4.5, color="#444444", ha="right", va="bottom", linespacing=1.1, bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    panel(ax, "d", "split-half sources (13 panels)")


def main():
    style()
    v7 = json.loads((TAB / "screen_v7.json").read_text(encoding="utf-8"))
    v8 = json.loads((TAB / "screen_v8.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(7.1, 2.30))
    gs = fig.add_gridspec(1, 4, wspace=0.36, left=0.062, right=0.988, top=0.90, bottom=0.195,
                          width_ratios=[1.0, 1.0, 1.32, 1.0])
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[0, 2]); axd = fig.add_subplot(gs[0, 3])
    loss_panel(axa, v7, v8, "loss_raw", "obs_raw", (0.0, 0.34), "mean $\\rho$ after dropping one source", "a", "raw: leave-one-source-out")
    loss_panel(axb, v7, v8, "loss_mod", "obs_mod", (0.55, 0.90), "mean $\\rho$ after dropping one source", "b", "module: leave-one-source-out")
    threshold_panel(axc, v8)
    splithalf_panel(axd, v8)
    fig.savefig(FIG / "ismb_fig3.png", dpi=400)
    fig.savefig(FIG / "ismb_fig3.pdf")
    print("wrote", FIG / "ismb_fig3.png")


if __name__ == "__main__":
    main()
