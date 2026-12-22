"""Figure 6 — v3 upgrades: analytical metric prediction, basis variants, replication strata,
and the independent GSE271788 perturbation panel.

Panels
  a  observed vs arcsin closed-form predicted Spearman (raw gene-level weights), 15 pairs x 3 conditions; y=x
  b  module-basis variants: mean cross-source Spearman (3 conditions), raw / full 10 modules / CD4-only /
     CD8-only / CD8-panel / continuous discovery-beta / sign-split top-200 / held-out 4-source (raw & module)
  c  within-screen replication strata (Rest): raw vs module-projected mean cross-source Spearman
  d  GSE271788 (84 TFs x 4 donors bulk CRISPR-KO): raw vs module-projected source-pair matrices (donor 1+3 pooled)
  e  cross-screen transfer: Zhu screen raw and module-projected scores vs GSE271788 scores (same-target Spearman)

Reads 04_results/tables/screen_v3.json.
Writes 04_results/figures/fig6_v3.png/.pdf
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


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.6,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def matplot(ax, mm, title):
    cmap = LinearSegmentedColormap.from_list("pb", ["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"])
    im = ax.imshow(mm, cmap=cmap, vmin=-1, vmax=1)
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            v = mm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=4.4,
                    color="white" if abs(v) > 0.72 else "#222222")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(SHORT, rotation=40, ha="right", fontsize=5.0)
    ax.set_yticklabels(SHORT, fontsize=5.0)
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_title(title, loc="left", fontsize=6.8, fontweight="bold")
    return im


def main():
    style()
    V = json.loads((TAB / "screen_v3.json").read_text())
    fig = plt.figure(figsize=(7.2, 9.4))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.42, left=0.085, right=0.975, top=0.945, bottom=0.075)

    # ---------------- a: arcsin prediction --------------------------------
    axa = fig.add_subplot(gs[0, 0])
    lim = 0.9
    axa.plot([-lim, lim], [-lim, lim], color=OK["grey"], lw=0.6, ls=(0, (3, 2)), zorder=0)
    axa.axhline(0, color=OK["dark"], lw=0.3); axa.axvline(0, color=OK["dark"], lw=0.3)
    for c in CONDS:
        a = V["conditions"][c]["arcsin"]
        obs = np.array(a["obs_raw_mat"])[np.triu_indices(6, 1)]
        pred = np.array(a["pred_raw_mat"])[np.triu_indices(6, 1)]
        axa.scatter(pred, obs, s=9, color=CCOL[c], alpha=0.85, edgecolors="none",
                    label=f"{c}: r={a['raw_r']:.3f}, RMSE={a['raw_rmse']:.3f}")
    axa.set_xlim(-lim, lim); axa.set_ylim(-lim, lim)
    axa.set_xlabel("predicted Spearman  (6/pi) arcsin(r/2),  r = w$_i^\\top C_k w_j$")
    axa.set_ylabel("observed source-pair Spearman")
    axa.set_title("a  Covariance metric predicts agreement (closed form)", loc="left", fontsize=7.0, fontweight="bold")
    axa.legend(fontsize=4.5, frameon=False, loc="upper left", handlelength=1.0, labelspacing=0.25)

    # ---------------- b: basis variants ------------------------------------
    axb = fig.add_subplot(gs[0, 1])
    keys = ["raw", "mod_full", "mod_cd4only", "mod_cd8only", "mod_cd8panel_8", "mod_cont_beta",
            "sign_split_top200", "heldout4_raw", "heldout4_mod"]
    labs = ["raw", "10-mod\nbasis", "CD4-only\n8 mod", "CD8-only\n4 mod", "CD8 panel\n8 mod", "cont. beta\n10 mod",
            "sign-split\ntop200", "4-src\nraw", "4-src\nmodule"]
    xs = np.arange(len(keys)); w = 0.26
    for k, c in enumerate(CONDS):
        vals = [V["conditions"][c]["basis_variants"][kk] for kk in keys]
        axb.bar(xs + (k - 1) * w, vals, w, color=CCOL[c], label=c)
    axb.axhline(0, color=OK["dark"], lw=0.4)
    axb.set_xticks(xs); axb.set_xticklabels(labs, fontsize=4.4, rotation=38, ha="right")
    axb.set_ylim(0, 0.95)
    axb.set_ylabel("mean cross-source Spearman")
    axb.set_title("b  Module-basis variants and held-out sources", loc="left", fontsize=7.0, fontweight="bold")
    axb.legend(fontsize=4.5, frameon=False, loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.7,
               bbox_to_anchor=(1.0, 0.90))

    # ---------------- c: replication strata (Rest) ------------------------
    axc = fig.add_subplot(gs[1, 0])
    rs = V["conditions"]["Rest"]["replication_strata"]
    order = ["pair_rho_hi", "pair_rho_lo", "pairs_6", "kd_sig", "kd_allpairs", "guide_vs_full_hi",
             "guide_vs_full_lo", "guide_gg_pos", "GUIDE_REPLICATED", "GUIDE_PARTIAL", "SINGLE_GUIDE", "strict"]
    rl = ["pair ρ\nhi", "pair ρ\nlo", "6/6\npairs", "KD\n≥1", "KD\nall", "g/f\nhi", "g/f\nlo", "gg\n>0.05",
          "GUIDE\nREPL", "GUIDE\nPART", "SINGLE\nGUIDE", "strict"]
    xs = np.arange(len(order)); w = 0.38
    rawv = [rs[k]["raw"] for k in order]; modv = [rs[k]["mod"] for k in order]
    axc.bar(xs - w / 2, rawv, w, color=OK["grey"], label="raw gene-level")
    axc.bar(xs + w / 2, modv, w, color=OK["blue"], label="module-projected")
    for k in range(len(order)):
        axc.text(k - w / 2, rawv[k] + 0.01, f"{rs[order[k]]['n']}", ha="center", fontsize=3.8, rotation=90, va="bottom")
    axc.set_xticks(xs); axc.set_xticklabels(rl, fontsize=4.1)
    axc.set_ylim(0, 0.95)
    axc.set_ylabel("mean cross-source Spearman")
    axc.set_title("c  Within-screen replication strata (Rest; n above bars)", loc="left", fontsize=7.0, fontweight="bold")
    axc.legend(fontsize=4.6, frameon=False, loc="upper right", handlelength=1.0)

    # ---------------- d: GSE271788 matrices -------------------------------
    g = V["gse271788"]["pools"]["d1_d3"]
    sub = gs[1, 1].subgridspec(1, 2, wspace=0.16)
    ax1 = fig.add_subplot(sub[0, 0])
    matplot(ax1, np.array(g["mat_raw"]), "d  GSE271788 raw")
    ax1.set_xlabel(f"donors 1+3, 84 TFs; mean {g['raw_mean']:.3f}", fontsize=4.8, labelpad=1)
    ax2 = fig.add_subplot(sub[0, 1])
    matplot(ax2, np.array(g["mat_mod"]), "GSE271788 module-projected")
    ax2.set_yticklabels([])
    ax2.set_xlabel(f"same weights, module basis; mean {g['mod_mean']:.3f}", fontsize=4.8, labelpad=1)

    # ---------------- e: cross-screen transfer ----------------------------
    axe = fig.add_subplot(gs[2, 0])
    xs = np.arange(6); w = 0.38
    for k, c in enumerate(CONDS):
        xc = V["gse271788"]["cross_screen_zhu"][c]
        off = (k - 1) * 0.25
        axe.bar(xs + off, xc["same_sig"], 0.24, color=CCOL[c], label=f"{c} raw")
    for k, c in enumerate(CONDS):
        xc = V["gse271788"]["cross_screen_zhu"][c]
        off = (k - 1) * 0.25
        axe.plot(xs + off, xc["same_sig_mod"], "o", ms=2.6, mfc="none", mec=CCOL[c], mew=0.6)
    axe.axhline(0, color=OK["dark"], lw=0.4)
    axe.set_xticks(xs); axe.set_xticklabels(SHORT, rotation=30, ha="right", fontsize=5.2)
    axe.set_ylim(-0.95, 1.12)
    axe.set_ylabel("same-source Spearman across screens")
    axe.set_title("e  Zhu screen vs GSE271788 panel (n ≈ 76–79 targets)", loc="left", fontsize=7.0, fontweight="bold")
    axe.legend(fontsize=4.3, frameon=False, loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.6)
    axe.text(0.98, 0.03, "bars: raw; open circles: module-projected", fontsize=4.2, color="#555555",
             transform=axe.transAxes, ha="right")

    # ---------------- f: cross-donor reliability GSE271788 ----------------
    axf = fig.add_subplot(gs[2, 1])
    cd = V["gse271788"]["cross_donor_1v3"]
    xs = np.arange(6); w = 0.38
    axf.bar(xs - w / 2, cd["raw"], w, color=OK["orange"], label="raw gene-level")
    axf.bar(xs + w / 2, cd["mod"], w, color=OK["green"], label="module-projected")
    axf.axhline(0, color=OK["dark"], lw=0.4)
    axf.set_xticks(xs); axf.set_xticklabels(SHORT, rotation=30, ha="right", fontsize=5.2)
    axf.set_ylim(-0.3, 0.85)
    axf.set_ylabel("donor 1 vs donor 3 Spearman (n=84 targets)")
    axf.set_title("f  GSE271788 cross-donor reliability by source", loc="left", fontsize=7.0, fontweight="bold")
    axf.legend(fontsize=4.6, frameon=False, loc="upper left", handlelength=1.0)

    fig.text(0.005, 0.992, "v3 upgrades: analytical metric prediction, basis variants, replication strata, independent GSE271788 panel",
             fontsize=7.4, fontweight="bold", ha="left", va="top")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig6_v3.png", bbox_inches="tight")
    fig.savefig(FIG / "fig6_v3.pdf", bbox_inches="tight")
    print("saved", FIG / "fig6_v3.png")


if __name__ == "__main__":
    main()
