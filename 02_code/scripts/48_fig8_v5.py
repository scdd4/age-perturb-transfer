"""Figure 8 — v5 genome-scale independent replication (GSE249595 Jurkat) + external age-cohort anchor.

Panels
  a  GSE249595 (Song 2025 Nat Cell Biol; Jurkat CRISPRi CROP-seq, high-MOI, 16 channels): untreated
     raw and module-projected source-pair matrices (5,083 targets x 5,116 genes)
  b  same, anti-TCR/anti-CD28 activated condition
  c  cross-platform summary: raw vs module-projected cross-source mean on eight perturbation panels
     (Zhu screen x3 conditions, GSE271788, GSE218985, bulk arrayed, Jurkat untreated, Jurkat activated)
  d  cross-screen Zhu vs Jurkat same-source target-ranking correlation (3 conditions x untreated/activated)
  e  convergence: GSE218985 (24 TF) vs Zhu-screen consensus on the 11 shared TF targets (Rest; rho annotated
     for Rest / Stim8hr / Stim48hr)
  f  Jurkat activated: top / bottom consensus targets (z-mean of six sources)
  g  independent age cohorts (GSE143214 naive CD4 scRNA, GSE181005 TCM bulk) vs the six signatures and Th2/Th1 refs
  h  panel-22 augmentation: module-projected cross-source mean with 6 sources, 7 (+ one cohort), 8 sources

Reads 04_results/tables/screen_v5.json (+ screen_v3.json, screen_v4.json for reference panels).
Writes 04_results/figures/fig8_v5.png/.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB = ROOT / "04_results" / "tables"
FIG = ROOT / "04_results" / "figures"

OK = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
          purple="#CC79A7", sky="#56B4E9", grey="#8C8C8C", dark="#222222")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
CCOL = {"Rest": OK["dark"], "Stim8hr": OK["sky"], "Stim48hr": OK["purple"]}
SHORT = ["Zhu", "78840", "275067", "271896", "CIMA", "SoundL"]
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.6,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def matplot(ax, mm, title, ylab=True):
    cmap = LinearSegmentedColormap.from_list("pb", ["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"])
    im = ax.imshow(mm, cmap=cmap, vmin=-1, vmax=1)
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            v = mm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.2,
                    color="white" if abs(v) > 0.72 else "#222222")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(SHORT, rotation=40, ha="right", fontsize=5.0)
    ax.set_yticklabels(SHORT if ylab else [""] * 6, fontsize=5.0)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=6.2, pad=3)
    return im


def main():
    style()
    v5 = json.loads((TAB / "screen_v5.json").read_text(encoding="utf-8"))
    v4 = json.loads((TAB / "screen_v4.json").read_text(encoding="utf-8"))
    v3 = json.loads((TAB / "screen_v3.json").read_text(encoding="utf-8"))
    JU = v5["jurkat"]
    u, a = JU["untreated"], JU["activated"]
    cs = v5["cross_screen"]
    conv = v5["convergence"]["GSE218985_x_Zhu"]
    anc = v5["anchor"]
    p22 = anc["as_extra_source_panel22"]

    fig = plt.figure(figsize=(7.2, 11.2))
    gs = fig.add_gridspec(4, 2, hspace=0.72, wspace=0.36, left=0.085, right=0.955, top=0.95, bottom=0.05)

    # ---- a: Jurkat untreated matrices ----
    ssa = gs[0, 0].subgridspec(1, 2, wspace=0.06)
    ax1 = fig.add_subplot(ssa[0, 0]); matplot(ax1, np.array(u["mat"]), "Jurkat untreated raw")
    ax2 = fig.add_subplot(ssa[0, 1]); im = matplot(ax2, np.array(u["mod_mat"]), "Jurkat untreated module", ylab=False)
    fig.text(0.075, 0.992, f"a  Jurkat untreated (N={u['N']:,}): raw {u['mean']:.2f}, module {u['mod_mean']:.2f}",
             fontsize=6.4, fontweight="bold", va="top")

    # ---- b: Jurkat activated matrices ----
    ssb = gs[0, 1].subgridspec(1, 2, wspace=0.06)
    ax3 = fig.add_subplot(ssb[0, 0]); matplot(ax3, np.array(a["mat"]), "Jurkat activated raw")
    ax4 = fig.add_subplot(ssb[0, 1]); matplot(ax4, np.array(a["mod_mat"]), "Jurkat activated module", ylab=False)
    fig.text(0.535, 0.992, f"b  Jurkat activated (N={a['N']:,}): raw {a['mean']:.2f}, module {a['mod_mean']:.2f}",
             fontsize=6.4, fontweight="bold", va="top")
    cax = fig.add_axes([0.962, 0.80, 0.008, 0.10])
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=5)

    # ---- c: cross-platform summary (8 panels) ----
    axc = fig.add_subplot(gs[1, 0])
    g271 = v3["gse271788"]["pools"]["d1_d3"]
    g218 = v4["panels"]["GSE218985_crispri_perturbseq"]["pooled"]
    gb = v4["panels"]["bulk_arrayed_GSE314342"]
    labels = ["Zhu R", "Zhu 8h", "Zhu 48h", "271788", "218985", "314342", "Jurkat U", "Jurkat A"]
    raw = [0.1514, 0.1335, 0.1677, g271["raw_mean"], g218["mean"], gb["mean"], u["mean"], a["mean"]]
    mod = [0.736, 0.6647, 0.6726, g271["mod_mean"], g218["mod_mean"], gb["mod_mean"], u["mod_mean"], a["mod_mean"]]
    nraw = ["11,287", "11,415", "11,281", "84", "24", "9", f"{JU['meta']['n_targets']:,}", f"{JU['meta']['n_targets']:,}"]
    x = np.arange(len(labels))
    axc.bar(x - 0.19, raw, 0.36, color=OK["grey"], label="raw")
    axc.bar(x + 0.19, mod, 0.36, color=OK["blue"], label="module-projected")
    for i, (r_, m_) in enumerate(zip(raw, mod)):
        axc.text(i - 0.19, r_ + (0.025 if r_ >= 0 else -0.07), f"{r_:.2f}", ha="center", fontsize=4.4)
        axc.text(i + 0.19, m_ + 0.025, f"{m_:.2f}", ha="center", fontsize=4.4)
        axc.text(i, -0.27, f"n={nraw[i]}", ha="center", fontsize=3.8, color="#555555")
    axc.axhline(0, color="#888888", lw=0.5)
    axc.set_xticks(x); axc.set_xticklabels(labels, fontsize=4.8, rotation=25, ha="right")
    axc.set_ylim(-0.34, 1.05); axc.set_ylabel("mean cross-source Spearman")
    axc.legend(fontsize=4.8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, columnspacing=0.8, handlelength=1.1)
    axc.set_title("Cross-source agreement (8 panels; U/A = Jurkat untreated/activated)", fontsize=5.8, pad=3)

    # ---- d: cross-screen Zhu vs Jurkat same-source target ranking ----
    axd = fig.add_subplot(gs[1, 1])
    keys = [("zhu_vs_jurkat_untreated", "untreated"), ("zhu_vs_jurkat_activated", "activated")]
    x = np.arange(3); w = 0.2
    for gi, (kk, lab) in enumerate(keys):
        sraw = [cs[kk][c]["same_source_raw_mean"] for c in CONDS]
        smod = [cs[kk][c]["same_source_mod_mean"] for c in CONDS]
        axd.bar(x + (gi - 0.5) * 2 * w - 0.5 * w, sraw, w * 0.9, color=OK["grey"], alpha=0.6 + 0.4 * gi, label=f"Jurkat {lab} raw")
        axd.bar(x + (gi - 0.5) * 2 * w + 0.5 * w, smod, w * 0.9, color=OK["blue"], alpha=0.6 + 0.4 * gi, label=f"Jurkat {lab} module")
        for ci, c in enumerate(CONDS):
            vals = list(cs[kk][c]["same_source_raw"].values())
            axd.scatter(np.full(6, ci + (gi - 0.5) * 2 * w - 0.5 * w) + np.linspace(-0.05, 0.05, 6), vals, s=4, color="#333333", zorder=3)
    axd.axhline(0, color="#888888", lw=0.5)
    axd.set_xticks(x); axd.set_xticklabels(CONDS, fontsize=5.6)
    axd.set_ylim(-0.14, 0.14)
    axd.set_ylabel("same-source Spearman across screens\n(Zhu screen vs Jurkat)")
    axd.legend(fontsize=4.0, frameon=False, loc="lower center", ncol=4, columnspacing=0.5, handlelength=0.8, bbox_to_anchor=(0.5, 1.06))
    axd.set_title("Target ranking does not transfer (n≈4.7k shared targets)", fontsize=6.0, pad=16)
    axd.text(-0.48, -0.133, "consensus raw: -0.01 / 0.01 / -0.01 (untreated), -0.00 / -0.00 / 0.00 (activated); top-10 overlap 0",
             fontsize=3.8, ha="left", color="#555555")

    # ---- e: convergence GSE218985 x Zhu ----
    axe = fig.add_subplot(gs[2, 0])
    r = conv["Rest"]
    tg = r["targets"]
    xv = np.array([r["gse218985_z"][g] for g in tg]); yv = np.array([r["zhu_cons_z"][g] for g in tg])
    axe.axhline(0, color="#cccccc", lw=0.4); axe.axvline(0, color="#cccccc", lw=0.4)
    axe.scatter(xv, yv, s=14, color=OK["blue"], zorder=3, edgecolor="white", linewidth=0.4)
    offs = {"MYB": (-0.05, 0.0, "right"), "BHLHE40": (0.05, -0.02, "left"), "KLF2": (0.05, -0.03, "left"), "JUN": (-0.05, 0.02, "right"),
            "BATF": (-0.05, -0.07, "right"), "FOXD2": (0.05, 0.0, "left"), "HIC1": (0.05, -0.05, "left"), "BATF3": (0.05, 0.0, "left"),
            "NFATC3": (0.05, 0.0, "left"), "GABPA": (0.05, 0.05, "left"), "NR1D1": (0.05, 0.0, "left")}
    for g, xx, yy in zip(tg, xv, yv):
        dx, dy, ha = offs.get(g, (0.04, 0.0, "left"))
        axe.text(xx + dx, yy + dy, g, fontsize=4.6, ha=ha, va="center")
    axe.set_xlabel("GSE218985 consensus z (24 TF, CD8+)")
    axe.set_ylabel("Zhu-screen consensus z (11,287 targets)")
    axe.set_xlim(-1.15, 0.9); axe.set_ylim(-1.75, 1.35)
    rs = [conv[c]["spearman"] for c in CONDS]; ps = [conv[c]["p"] for c in CONDS]
    axe.set_title("Convergence on 11 shared TFs", fontsize=6.4, pad=3)
    axe.text(-1.10, 1.12, f"Spearman: Rest {rs[0]:.2f} (p={ps[0]:.3f})\nStim8hr {rs[1]:.2f} (p={ps[1]:.3f})\nStim48hr {rs[2]:.2f} (p={ps[2]:.3f})",
             fontsize=4.5, va="top", color="#333333")
    axe.text(-1.10, -1.48, "bottom-3 in both platforms: KLF2, BHLHE40, BATF", fontsize=4.4, color=OK["red"])

    # ---- f: Jurkat activated top/bottom consensus targets ----
    axf = fig.add_subplot(gs[2, 1])
    tt = a["top_targets"]
    items = sorted(list(tt["top"])[:12] + list(tt["bottom"])[:12], key=lambda kv: kv[1])
    names = [k for k, _ in items]; vals = [v for _, v in items]
    cols = [OK["blue"] if v > 0 else OK["red"] for v in vals]
    axf.barh(range(len(items)), vals, color=cols, height=0.72)
    axf.set_yticks(range(len(items))); axf.set_yticklabels(names, fontsize=4.8)
    axf.axvline(0, color="#888888", lw=0.5)
    axf.set_xlabel("consensus age-program score (z-mean of 6 sources)")
    for i, v in enumerate(vals):
        axf.text(v + (0.08 if v >= 0 else -0.08), i, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=4.2)
    axf.set_xlim(-2.9, 3.1)
    axf.set_title("Jurkat activated: top / bottom consensus targets", fontsize=6.4, pad=3)

    # ---- g: independent age cohorts vs signatures ----
    axg = fig.add_subplot(gs[3, 0])
    sig_names = AGE6 + ["Th2Th1_Ota"]
    sl = ["Zhu", "78840", "275067", "271896", "CIMA", "SoundL", "Th2/Th1"]
    x = np.arange(len(sig_names)); w = 0.38
    for gi, (ck, lab, col) in enumerate([("GSE143214_naive", "GSE143214 naive (4v4)", OK["green"]),
                                         ("GSE181005_TCM", "GSE181005 TCM (3v3)", OK["orange"])]):
        vals = [anc["vs_signatures"][ck][k] for k in sig_names]
        axg.bar(x + (gi - 0.5) * w, vals, w * 0.9, color=col, label=lab)
    axg.axhline(0, color="#888888", lw=0.5)
    axg.set_xticks(x); axg.set_xticklabels(sl, fontsize=4.8, rotation=30, ha="right")
    axg.set_ylim(-0.32, 0.30)
    axg.set_ylabel("Spearman(age-cohort coefficient, signature)")
    axg.legend(fontsize=4.3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=0.6, handlelength=1.0)
    axg.set_title("External age cohorts: no alignment", fontsize=6.2, pad=12)
    axg.text(-0.55, -0.25, "vs screen consensus (cons6; R/8h/48h): GSE143214 -0.01/0.01/-0.01\nGSE181005 0.00/0.02/0.02; vs anchor coef |r|<=0.04",
             fontsize=3.7, ha="left", color="#555555", va="top")

    # ---- h: panel-22 augmentation ----
    axh = fig.add_subplot(gs[3, 1])
    sets = ["6", "7+GSE143214", "7+GSE181005", "8"]
    slab = ["6 sources", "+GSE143214", "+GSE181005", "8 sources"]
    gcol = {"6": OK["dark"], "7+GSE143214": OK["green"], "7+GSE181005": OK["orange"], "8": OK["red"]}
    x = np.arange(3); w = 0.2
    for si, sk in enumerate(sets):
        vals = [p22[sk][c]["mod_mean"] for c in CONDS]
        axh.bar(x + (si - 1.5) * w, vals, w * 0.9, color=gcol[sk], label=slab[si])
    for ci, c in enumerate(CONDS):
        ob = [p22["6"][c]["mod_mean"], p22["7+GSE143214"][c]["mod_mean"], p22["7+GSE181005"][c]["mod_mean"], p22["8"][c]["mod_mean"]]
        for si, v in enumerate(ob):
            axh.text(ci + (si - 1.5) * w, v + 0.015, f"{v:.2f}", ha="center", fontsize=3.8)
    axh.axhline(0, color="#888888", lw=0.5)
    axh.set_xticks(x); axh.set_xticklabels(CONDS, fontsize=5.6)
    axh.set_ylim(0, 0.92)
    axh.set_ylabel("module-projected cross-source mean\n(22-target panel)")
    axh.legend(fontsize=4.2, frameon=False, loc="upper right", ncol=2, columnspacing=0.5, handlelength=0.9, bbox_to_anchor=(1.02, 1.03))
    axh.set_title("Cohorts as extra sources degrade agreement", fontsize=6.2, pad=3)

    fig.savefig(FIG / "fig8_v5.png")
    fig.savefig(FIG / "fig8_v5.pdf")
    plt.close(fig)
    print("wrote", FIG / "fig8_v5.png")


if __name__ == "__main__":
    main()
