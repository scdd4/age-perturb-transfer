"""Figure 7 — v4 additional perturbation platforms.

Panels
  a  GSE218985 (McCutcheon 2023, CRISPRi TF Perturb-seq in CD8+CCR7+ T cells, 3 donors, 24 TF targets):
     raw and module-projected source-pair matrices (3-donor pooled logFC)
  b  bulk arrayed CRISPRi validation (GSE314342 GEO suppl, 9 targets, 3-7 donors): raw and module matrices
  c  cross-platform summary: raw vs module-projected cross-source mean on six perturbation panels
     (Zhu screen x3 conditions, GSE271788, GSE218985, bulk arrayed)
  d  FACS phenotypes vs Zhu-screen age consensus (GSE276097 IL2RA: 3 contexts; GSE241933 CCR7: 4 screens)
  e  cross-screen same-source transfer (Zhu screen vs GSE218985, Zhu vs bulk arrayed; GSE271788 reference)
  f  GSE218985 consensus age score per target (pooled), top/bottom annotated

Reads 04_results/tables/screen_v4.json (+ screen_v3.json for GSE271788 reference).
Writes 04_results/figures/fig7_v4.png/.pdf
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
    v4 = json.loads((TAB / "screen_v4.json").read_text(encoding="utf-8"))
    v3 = json.loads((TAB / "screen_v3.json").read_text(encoding="utf-8"))
    P = v4["panels"]
    cs = v4["cross_screen"]

    fig = plt.figure(figsize=(7.2, 9.6))
    gs = fig.add_gridspec(3, 2, hspace=0.66, wspace=0.34, left=0.075, right=0.955, top=0.925, bottom=0.055)

    # ---- a: GSE218985 matrices ----
    ssa = gs[0, 0].subgridspec(1, 2, wspace=0.06)
    g218 = P["GSE218985_crispri_perturbseq"]["pooled"]
    ax1 = fig.add_subplot(ssa[0, 0]); matplot(ax1, np.array(g218["mat"]), "GSE218985 raw")
    ax2 = fig.add_subplot(ssa[0, 1]); im = matplot(ax2, np.array(g218["mod_mat"]), "GSE218985 module", ylab=False)
    fig.text(0.075, 0.985, "a  GSE218985 Perturb-seq (24 TFs): raw 0.27, module 0.80",
             fontsize=6.4, fontweight="bold", va="top")

    # ---- b: bulk matrices ----
    ssb = gs[0, 1].subgridspec(1, 2, wspace=0.06)
    gb = P["bulk_arrayed_GSE314342"]
    ax3 = fig.add_subplot(ssb[0, 0]); matplot(ax3, np.array(gb["mat"]), "bulk arrayed raw")
    ax4 = fig.add_subplot(ssb[0, 1]); matplot(ax4, np.array(gb["mod_mat"]), "bulk arrayed module", ylab=False)
    fig.text(0.535, 0.985, "b  Bulk arrayed (9 targets): raw -0.03, module 0.55",
             fontsize=6.4, fontweight="bold", va="top")
    cax = fig.add_axes([0.962, 0.70, 0.008, 0.14])
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=5)

    # ---- c: cross-platform summary ----
    axc = fig.add_subplot(gs[1, 0])
    g271 = v3["gse271788"]["pools"]["d1_d3"]
    labels = ["Zhu\nRest", "Zhu\n8hr", "Zhu\n48hr", "GSE271788\nbulk KO", "GSE218985\nPerturb-seq", "bulk arrayed\nvalidation"]
    raw = [0.1514, 0.1335, 0.1677, g271["raw_mean"], g218["mean"], gb["mean"]]
    mod = [0.736, 0.6647, 0.6726, g271["mod_mean"], g218["mod_mean"], gb["mod_mean"]]
    nraw = ["11,287", "11,415", "11,281", "84", "24", "9"]
    x = np.arange(len(labels))
    axc.bar(x - 0.19, raw, 0.36, color=OK["grey"], label="raw")
    axc.bar(x + 0.19, mod, 0.36, color=OK["blue"], label="module-projected")
    for i, (r_, m_) in enumerate(zip(raw, mod)):
        axc.text(i - 0.19, r_ + (0.025 if r_ >= 0 else -0.06), f"{r_:.2f}", ha="center", fontsize=4.8)
        axc.text(i + 0.19, m_ + 0.025, f"{m_:.2f}", ha="center", fontsize=4.8)
        axc.text(i, -0.22, f"n={nraw[i]}", ha="center", fontsize=4.2, color="#555555")
    axc.axhline(0, color="#888888", lw=0.5)
    axc.set_xticks(x); axc.set_xticklabels(labels, fontsize=4.9)
    axc.set_ylim(-0.3, 1.0); axc.set_ylabel("mean cross-source Spearman")
    axc.legend(fontsize=5.2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    axc.set_title("Cross-source agreement by platform", fontsize=6.4, pad=3)

    # ---- d: FACS phenotypes vs Zhu consensus ----
    axd = fig.add_subplot(gs[1, 1])
    facs = P["GSE241933_facs_ccr7"]["screens"]
    contexts = P["GSE276097_facs_il2ra"]["contexts"]
    groups = [
        ("IL2RA\nRest", [contexts["Resting_Teff"][c]["cons"] for c in CONDS]),
        ("IL2RA\nStim", [contexts["Stimulated_Teff"][c]["cons"] for c in CONDS]),
        ("IL2RA\nTreg", [contexts["Resting_Treg"][c]["cons"] for c in CONDS]),
        ("CCR7\nKO-BATF3", [facs["TFomeKO_noBATF3_CCR7"][c]["cons"] for c in CONDS]),
        ("CCR7\nKO+BATF3", [facs["TFomeKO_withBATF3_CCR7"][c]["cons"] for c in CONDS]),
        ("CCR7\niTF", [facs["CRISPRi_TF_CCR7"][c]["cons"] for c in CONDS]),
        ("CCR7\naTF", [facs["CRISPRa_TF_CCR7"][c]["cons"] for c in CONDS]),
    ]
    pvals = [
        [contexts["Resting_Teff"][c]["p_cons"] for c in CONDS],
        [contexts["Stimulated_Teff"][c]["p_cons"] for c in CONDS],
        [contexts["Resting_Treg"][c]["p_cons"] for c in CONDS],
        [facs["TFomeKO_noBATF3_CCR7"][c]["p_cons"] for c in CONDS],
        [facs["TFomeKO_withBATF3_CCR7"][c]["p_cons"] for c in CONDS],
        [facs["CRISPRi_TF_CCR7"][c]["p_cons"] for c in CONDS],
        [facs["CRISPRa_TF_CCR7"][c]["p_cons"] for c in CONDS],
    ]
    x = np.arange(len(groups)); w = 0.26
    for k, c in enumerate(CONDS):
        vals = [g[1][k] for g in groups]
        axd.bar(x + (k - 1) * w, vals, w * 0.92, color=CCOL[c], label=c)
        for i, (v, pv) in enumerate(zip(vals, [p[k] for p in pvals])):
            if pv < 0.05:
                axd.text(i + (k - 1) * w, v + (0.008 if v >= 0 else -0.022), "*", ha="center", fontsize=7, color="#222222")
    axd.axhline(0, color="#888888", lw=0.5)
    axd.set_xticks(x); axd.set_xticklabels([g[0] for g in groups], fontsize=4.6)
    axd.text(0.5, -0.33, "GSE276097: IL2RA FACS   |   GSE241933: CCR7 FACS", transform=axd.transAxes, ha="center", fontsize=4.6, color="#555555")
    axd.set_ylim(-0.27, 0.24)
    axd.set_ylabel("Spearman(Zhu-screen age consensus, FACS phenotype)")
    axd.legend(fontsize=5.0, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(-0.01, 1.06), columnspacing=0.8, handlelength=1.2)
    axd.set_title("FACS phenotype readouts (* permutation p<0.05)", fontsize=6.4, pad=10)

    # ---- e: cross-screen same-source transfer ----
    axe = fig.add_subplot(gs[2, 0])
    x = np.arange(3)
    z218_raw = [np.mean(list(cs["zhu_vs_GSE218985"][c]["same_source_raw"].values())) for c in CONDS]
    z218_mod = [np.mean(list(cs["zhu_vs_GSE218985"][c]["same_source_mod"].values())) for c in CONDS]
    zbulk_raw = [np.mean(list(cs["zhu_vs_bulk_arrayed"][c]["same_source_raw"].values())) for c in CONDS]
    zbulk_mod = [np.mean(list(cs["zhu_vs_bulk_arrayed"][c]["same_source_mod"].values())) for c in CONDS]
    z271 = v3["gse271788"]["cross_screen_zhu"]
    z271_raw = [np.mean(z271[c]["same_sig"]) for c in CONDS]
    z271_mod = [np.mean(z271[c]["same_sig_mod"]) for c in CONDS]
    w = 0.2
    axe.bar(x - 1.5 * w, z271_raw, w * 0.9, color=OK["grey"], alpha=0.55, label="Zhu vs GSE271788 raw")
    axe.bar(x - 0.5 * w, z271_mod, w * 0.9, color=OK["blue"], alpha=0.55, label="Zhu vs GSE271788 module")
    axe.bar(x + 0.5 * w, z218_raw, w * 0.9, color=OK["grey"], label="Zhu vs GSE218985 raw")
    axe.bar(x + 1.5 * w, z218_mod, w * 0.9, color=OK["blue"], label="Zhu vs GSE218985 module")
    # per-source points for GSE218985 raw
    for ci, c in enumerate(CONDS):
        vals = list(cs["zhu_vs_GSE218985"][c]["same_source_raw"].values())
        axe.scatter(np.full(6, ci + 0.5 * w) + np.linspace(-0.06, 0.06, 6), vals, s=5, color="#333333", zorder=3)
    axe.axhline(0, color="#888888", lw=0.5)
    axe.set_xticks(x); axe.set_xticklabels(CONDS, fontsize=5.6)
    axe.set_ylim(-0.6, 0.85)
    axe.set_ylabel("same-source Spearman across screens")
    axe.legend(fontsize=4.6, frameon=False, loc="lower right", ncol=1, columnspacing=0.6, handlelength=1.0, bbox_to_anchor=(1.01, 0.02))
    axe.set_title("Cross-screen same-source target ranking (Zhu vs others)", fontsize=6.4, pad=4)
    axe.text(-0.42, -0.56, f"Zhu vs bulk arrayed (9 targets): raw {np.mean(zbulk_raw):.2f}, module {np.mean(zbulk_mod):.2f}", fontsize=4.6, ha="left", color="#555555")

    # ---- f: GSE218985 consensus per target ----
    axf = fig.add_subplot(gs[2, 1])
    top = dict((k, v) for k, v in P["GSE218985_crispri_perturbseq"]["top_targets"]["top"])
    bot = dict((k, v) for k, v in P["GSE218985_crispri_perturbseq"]["top_targets"]["bottom"])
    items = sorted(list(top.items()) + list(bot.items()), key=lambda kv: kv[1])
    names = [k for k, _ in items]; vals = [v for _, v in items]
    cols = [OK["blue"] if v > 0 else OK["red"] for v in vals]
    axf.barh(range(len(items)), vals, color=cols, height=0.72)
    axf.set_yticks(range(len(items))); axf.set_yticklabels(names, fontsize=5.2)
    axf.axvline(0, color="#888888", lw=0.5)
    axf.set_xlabel("consensus age-program score (z-mean of 6 sources)")
    for i, v in enumerate(vals):
        axf.text(v + (0.08 if v >= 0 else -0.08), i, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=4.6)
    axf.set_xlim(-1.6, 4.2)
    axf.set_title("GSE218985: top / bottom consensus targets", fontsize=6.4, pad=3)

    fig.savefig(FIG / "fig7_v4.png")
    fig.savefig(FIG / "fig7_v4.pdf")
    plt.close(fig)
    print("wrote", FIG / "fig7_v4.png")


if __name__ == "__main__":
    main()
