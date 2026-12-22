"""Figure 5 — constructive methods: module-basis projection, whitening, consensus, external anchor.

Panels
  a  module-projected source-pair Spearman matrix (Rest), annotated
  b  module shrinkage continuum alpha (0 -> 1) for 3 conditions + random-basis null 95th pct;
     annotation: leave-one-module-out range and tier sensitivity
  c  basis controls: mean cross-source Spearman for module basis vs Hallmark / Reactome / GO-BP
  d  whitening: ridge tau in-sample (3 conditions) with raw baseline; cross-condition transfer markers;
     text: low-rank SVD curve (control)
  e  external anchor (Zhu 2026 aging-prediction regulator coefficients): single-source bars,
     module-projected single-source (open triangles), z-mean / module-projected / reliability-weighted consensus
  f  consensus leave-one-source-out: consensus-vs-held-out source

Reads 04_results/tables/screen_method.json, screen_reliability.json.
Writes 04_results/figures/fig5_method.png/.pdf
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
          purple="#CC79A7", sky="#56B4E9", grey="#8C8C8C", dark="#222222", yellow="#F0E442")
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
CCOL = {"Rest": OK["dark"], "Stim8hr": OK["sky"], "Stim48hr": OK["purple"]}
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
SHORT = ["Zhu", "78840", "275067", "271896", "CIMA", "SoundL"]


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
    M = json.loads((TAB / "screen_method.json").read_text())
    fig = plt.figure(figsize=(7.2, 9.0))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.36, left=0.085, right=0.975, top=0.945, bottom=0.075)

    # ---------------- a: module-projected matrix (Rest) -------------------
    axa = fig.add_subplot(gs[0, 0])
    mm = np.array(M["conditions"]["Rest"]["module_proj"]["mat"])
    cmap = LinearSegmentedColormap.from_list("pb", ["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"])
    im = axa.imshow(mm, cmap=cmap, vmin=-1, vmax=1)
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            v = mm[i, j]
            axa.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.6,
                     color="white" if abs(v) > 0.72 else "#222222")
    axa.set_xticks(range(6)); axa.set_yticks(range(6))
    axa.set_xticklabels(SHORT, rotation=40, ha="right", fontsize=5.2)
    axa.set_yticklabels(SHORT, fontsize=5.2)
    axa.tick_params(length=0)
    for s_ in axa.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=axa, fraction=0.046, pad=0.03, shrink=0.85)
    cb.ax.tick_params(labelsize=4.5, width=0.3); cb.outline.set_visible(False)
    axa.set_title("a  Module-basis projection (Rest): all pairs 0.38–1.00", loc="left", fontsize=7.0, fontweight="bold")

    # ---------------- b: shrinkage continuum + null ------------------------
    axb = fig.add_subplot(gs[0, 1])
    al = [0.0, 0.25, 0.5, 0.75, 1.0]
    for c in CONDS:
        sh = M["conditions"][c]["shrinkage"]
        axb.plot(al, [sh[str(a)] for a in al], "o-", ms=2.8, lw=0.8, color=CCOL[c], label=c)
    axb.plot(al, [M["conditions"]["Rest"]["raw"]["mean"]] * 5, color=OK["grey"], lw=0.5, ls=":", zorder=0)
    axb.text(0.02, 0.60, "random-basis null: mean −0.12, q95 −0.06 to −0.07 (all below 0)\ndotted: raw gene-level baseline (Rest 0.151)",
             fontsize=4.5, color="#555555")
    lb = M["conditions"]["Rest"]["leave_one_module_out"]
    axb.text(0.02, 0.80, f"leave-one-module-out: {min(lb.values()):.2f}–{max(lb.values()):.2f} (Rest)\n"
             f"tier: replicated {M['conditions']['Rest']['tier_sensitivity']['replicated']:.2f} / discovery {M['conditions']['Rest']['tier_sensitivity']['discovery']:.2f}",
             fontsize=4.5, color="#555555")
    axb.set_xlabel("shrinkage alpha toward module basis")
    axb.set_ylabel("mean cross-source Spearman")
    axb.set_ylim(0, 0.92)
    axb.set_title("b  Module shrinkage continuum", loc="left", fontsize=7.0, fontweight="bold")
    axb.legend(fontsize=4.8, frameon=False, loc="lower right", handlelength=1.0)

    # ---------------- c: basis controls ------------------------------------
    axc = fig.add_subplot(gs[1, 0])
    labs = ["module\n(CD4 age)", "Hallmark", "Reactome", "GO BP"]
    xs = np.arange(len(labs))
    w = 0.26
    for k, c in enumerate(CONDS):
        r = M["conditions"][c]
        vals = [r["module_proj"]["mean"], r["library_proj"]["hallmark"]["mean"],
                r["library_proj"]["reactome"]["mean"], r["library_proj"]["gobp"]["mean"]]
        axc.bar(xs + (k - 1) * w, vals, w, color=CCOL[c], label=c)
    axc.axhline(M["conditions"]["Rest"]["random_basis_null"]["q95"], color=OK["red"], lw=0.6, ls=(0, (2, 1.5)))
    axc.text(0.02, 0.97, "dashed red: random-basis null 95th pct (Rest) = −0.060", fontsize=4.4, color=OK["red"],
             transform=axc.transAxes, va="top")
    axc.axhline(0, color=OK["dark"], lw=0.4)
    axc.set_xticks(xs); axc.set_xticklabels(labs, fontsize=5.4)
    axc.set_ylim(-0.15, 0.90)
    axc.set_ylabel("mean cross-source Spearman")
    axc.set_title("c  Only the CD4 age-module basis repairs agreement", loc="left", fontsize=7.0, fontweight="bold")
    axc.legend(fontsize=4.8, frameon=False, loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.7,
               bbox_to_anchor=(1.0, 0.90))

    # ---------------- d: whitening + low-rank control ----------------------
    axd = fig.add_subplot(gs[1, 1])
    taus = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    for c in CONDS:
        w_ = M["conditions"][c]["whiten_insample"]
        axd.plot(taus, [w_[str(t)]["mean"] for t in taus], "o-", ms=2.6, lw=0.8, color=CCOL[c], label=f"{c} (in-sample)")
        raw = M["conditions"][c]["raw"]["mean"]
        axd.axhline(raw, color=CCOL[c], lw=0.45, ls=(0, (2, 1.5)), alpha=0.7)
    trv = []
    for c in CONDS:
        tr = M["conditions"][c]["whiten_transfer"]
        for k, v in tr.items():
            tau = float(k.split("tau")[1]); trv.append(v)
            axd.plot([tau], [v], "_", ms=7, color=CCOL[c], mew=1.0)
    lr = []
    for c in CONDS:
        lr += [v for k, v in M["conditions"][c]["lowrank"].items() if int(k) >= 10]
    axd.set_xscale("log")
    axd.set_xticks(taus); axd.set_xticklabels([str(t) for t in taus], fontsize=5.2)
    axd.set_ylim(0, 0.33)
    axd.set_xlabel("ridge tau (× mean diag of C)")
    axd.set_ylabel("mean cross-source Spearman")
    axd.set_title("d  Whitening on response covariance C", loc="left", fontsize=7.0, fontweight="bold")
    axd.legend(fontsize=4.5, frameon=False, loc="upper left", handlelength=1.0)
    axd.text(0.36, 0.03, f"dashed: raw baseline (per condition)\nunderscores: C transferred from other conditions ({min(trv):.2f}–{max(trv):.2f})\nlow-rank SVD k≥10: {min(lr):.2f}–{max(lr):.2f} (no gain)",
             fontsize=4.2, color="#555555", transform=axd.transAxes)

    # ---------------- e: external anchor ----------------------------------
    axe = fig.add_subplot(gs[2, 0])
    xa = np.arange(6)
    w = 0.26
    for k, c in enumerate(CONDS):
        a = M["conditions"][c]["anchor"]
        axe.bar(xa + (k - 1) * w, [a["single"][n] for n in AGE6], w, color=CCOL[c], label=c)
    axe.axvline(5.62, color=OK["grey"], lw=0.4, ls=(0, (2, 1.5)))
    for k, c in enumerate(CONDS):
        a = M["conditions"][c]["anchor"]
        off = (k - 1) * 0.24
        axe.plot([6.5 + off], [np.mean(list(a["module_proj_single"].values()))], "^", ms=3.2, mfc="none", mec=CCOL[c], mew=0.6)
        axe.plot([6.5 + off], [a["cons_z"]], "o", ms=3.4, color=CCOL[c])
        axe.plot([7.5 + off], [a["module_proj_cons_z"]], "D", ms=3.0, color=CCOL[c])
        axe.plot([8.5 + off], [a["reliability_weighted_cons"]], "s", ms=3.0, color=CCOL[c])
    axe.axhline(0, color=OK["dark"], lw=0.4)
    axe.set_xticks(list(xa) + [6.5, 7.5, 8.5])
    axe.set_xticklabels(SHORT + ["module-mean\n/ z-cons", "module\ncons", "rel.\ncons"], fontsize=4.3, rotation=38, ha="right")
    axe.set_xlim(-0.6, 9.15)
    axe.set_ylim(0, 0.52)
    axe.set_ylabel("Spearman with Zhu age-prediction coef")
    axe.set_title("e  External anchor: single-source vs consensus scores", loc="left", fontsize=7.0, fontweight="bold")
    axe.legend(fontsize=4.5, frameon=False, loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.7)
    axe.text(0.02, 0.80, "open △ = module-projected single-source mean", fontsize=4.0, color="#555555", transform=axe.transAxes, va="top")

    # ---------------- f: consensus LOSO ------------------------------------
    axf = fig.add_subplot(gs[2, 1])
    xs = np.arange(6)
    w = 0.26
    for k, c in enumerate(CONDS):
        lo = M["conditions"][c]["loso_z"]
        axf.bar(xs + (k - 1) * w, [lo[n]["cons_vs_src"] for n in AGE6], w, color=CCOL[c], label=c)
    axf.axhline(0, color=OK["dark"], lw=0.4)
    axf.set_xticks(xs); axf.set_xticklabels(SHORT, rotation=30, ha="right", fontsize=5.2)
    axf.set_ylim(-0.35, 0.72)
    axf.set_ylabel("consensus vs held-out source Spearman")
    axf.set_title("f  Leave-one-source-out z-mean consensus", loc="left", fontsize=7.0, fontweight="bold")
    axf.legend(fontsize=4.6, frameon=False, loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.7)

    fig.text(0.005, 0.992, "Constructive methods on the genome-scale screen (5,116-gene axis, 6 age signatures)",
             fontsize=7.4, fontweight="bold", ha="left", va="top")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig5_method.png", bbox_inches="tight")
    fig.savefig(FIG / "fig5_method.pdf", bbox_inches="tight")
    print("saved", FIG / "fig5_method.png")


if __name__ == "__main__":
    main()
