"""ISMB 2027 proceedings figures (compact, two-column width).

Writes 04_results/figures/ismb_fig1.{png,pdf} (overview: cross-panel agreement, closed-form
prediction, variance decomposition, covariance spectrum) and ismb_fig2.{png,pdf}
(reliability, empirical-Bayes path, external anchor, design envelope).

Reads screen_v7.json, screen_v3.json, screen_v4.json, screen_v6.json, screen_method.json.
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
MARK = {"Rest": "o", "Stim8hr": "s", "Stim48hr": "^"}
COL = {"Rest": OK["blue"], "Stim8hr": OK["orange"], "Stim48hr": OK["green"]}
SUBS = ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]
SUBL = {"CD4_BulkNaive": "Naive", "CD4_BulkNonNaive": "NonNaive", "CD4_Treg": "Treg"}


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


def panel_summary(v7, v3, v4, v6, m):
    rows = []
    for c in CONDS:
        a = v7["conditions"][c]["agreement"]
        rows.append((f"Zhu 2026 · {c}", a["obs_raw"], a["obs_mod"], OK["blue"]))
    g = v3["gse271788"]["pools"]["d1_d3"]
    rows.append(("GSE271788 bulk KO (84)", g["raw_mean"], g["mod_mean"], OK["purple"]))
    p = v4["panels"]["GSE218985_crispri_perturbseq"]["pooled"]
    rows.append(("GSE218985 CD8 CRISPRi (24)", p["mean"], p["mod_mean"], OK["purple"]))
    b = v4["panels"]["bulk_arrayed_GSE314342"]
    rows.append(("GSE314342 bulk arrayed (9)", b["mean"], b["mod_mean"], OK["purple"]))
    j = v6["jurkat_v6"]
    rows.append(("GSE249595 Jurkat untreated", j["untreated"]["models"]["v5_ridge_lam1_uncapped"]["mean"],
                 j["untreated"]["models"]["v5_ridge_lam1_uncapped"]["mod_mean"], OK["orange"]))
    rows.append(("GSE249595 Jurkat activated", j["activated"]["models"]["v5_ridge_lam1_uncapped"]["mean"],
                 j["activated"]["models"]["v5_ridge_lam1_uncapped"]["mod_mean"], OK["orange"]))
    pc = v6["primary_cd4_gse278572"]
    for s, lab in [("Resting-Teff", "GSE278572 Resting Teff"), ("Resting-Treg", "GSE278572 Resting Treg"),
                   ("Stimulated-Teff", "GSE278572 Stimulated Teff"), ("Stimulated-Treg", "GSE278572 Stimulated Treg")]:
        rows.append((lab, pc[s]["raw_mean"], pc[s]["mod_mean"], OK["green"]))
    rows.append(("Freimer 22-target panel", m["panel22"]["raw_cross_donor_cross_source"],
                 m["panel22"]["module_proj_cross_donor_cross_source"], OK["grey"]))
    return rows


def fig1(v7, v3, v4, v6, m):
    style()
    fig = plt.figure(figsize=(7.1, 3.5))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.30, left=0.20, right=0.985, top=0.94, bottom=0.10,
                          width_ratios=[1.15, 1.0])

    # a: cross-panel summary
    axa = fig.add_subplot(gs[:, 0])
    rows = panel_summary(v7, v3, v4, v6, m)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, raw, mod, col) in zip(y, rows):
        axa.plot([raw, mod], [yi, yi], color="#bbbbbb", lw=0.8, zorder=1)
        axa.scatter([raw], [yi], s=13, color=OK["grey"], zorder=3, edgecolor="white", linewidth=0.3)
        axa.scatter([mod], [yi], s=15, marker="s", color=col, zorder=3, edgecolor="white", linewidth=0.3)
    axa.set_yticks(y)
    axa.set_yticklabels([r[0] for r in rows], fontsize=5.1)
    axa.set_xlim(-0.12, 1.0)
    axa.axvline(0, color="#999999", lw=0.5, ls=":")
    axa.set_xlabel("mean cross-source Spearman")
    axa.scatter([], [], s=13, color=OK["grey"], label="raw signatures")
    axa.scatter([], [], s=15, marker="s", color=OK["blue"], label="module-projected")
    axa.legend(fontsize=5.0, frameon=False, loc="lower right", handletextpad=0.1, borderpad=0.1)
    panel(axa, "a", "weak raw agreement, module-basis repair on every panel")

    # b: observed vs predicted pairs
    axb = fig.add_subplot(gs[0, 1])
    for c in CONDS:
        a = v7["conditions"][c]["agreement"]
        R = np.array(a["r_obs_mat"]); P = np.array(a["r_pred_mat"])
        iu = np.triu_indices(6, 1)
        axb.scatter(P[iu], R[iu], s=7, marker=MARK[c], color=COL[c], alpha=0.85,
                    label=f"{c} r={a['r_pairs_raw']:.3f}")
    axb.plot([-0.65, 0.9], [-0.65, 0.9], color="#888888", lw=0.5, ls="--")
    axb.set_xlabel("predicted (6/π) arcsin(r/2)", fontsize=5.8)
    axb.set_ylabel("observed Spearman", fontsize=5.8)
    axb.legend(fontsize=4.4, frameon=False, loc="upper left", handletextpad=0.15, borderpad=0.1, labelspacing=0.2)
    axb.set_xlim(-0.68, 0.9); axb.set_ylim(-0.68, 0.9)
    axb.tick_params(labelsize=5.3)
    panel(axb, "b", "closed-form prediction of 15 source pairs (raw)")

    # c: variance decomposition (Rest)
    axc = fig.add_subplot(gs[1, 1])
    vd = v7["conditions"]["Rest"]["variance_decomposition"]
    kk = sorted(int(k) for k in vd["raw"]["r2k"])
    for j in range(6):
        axc.plot(kk, [vd["raw"]["r2k"][str(k)][j] for k in kk], color=OK["grey"], lw=0.7)
        axc.plot(kk, [vd["module"]["r2k"][str(k)][j] for k in kk], color=OK["blue"], lw=0.7)
    axc.plot([], [], color=OK["grey"], lw=0.8, label="raw")
    axc.plot([], [], color=OK["blue"], lw=0.8, label="module-proj.")
    axc.set_xscale("log")
    axc.set_xticks([1, 10, 50, 300, 1000]); axc.set_xticklabels(["1", "10", "50", "300", "1000"])
    axc.set_xlabel("leading PCs k of C", fontsize=5.8)
    axc.set_ylabel("share of Var(Aw) in top-k", fontsize=5.8)
    axc.set_ylim(0, 1.03)
    axc.legend(fontsize=4.4, frameon=False, loc="lower right", handletextpad=0.3, borderpad=0.1)
    axc.tick_params(labelsize=5.3)
    panel(axc, "c", "age-program score sits on the leading PCs (Rest)")
    # inset: spectrum
    axi = axc.inset_axes([0.10, 0.52, 0.40, 0.40])
    for c in CONDS:
        s_ = v7["conditions"][c]["spectrum"]
        axi.plot([1, 10, 50, 300], [s_["top1_share"], s_["top10_share"], s_["top50_share"], s_["top300_share"]],
                 marker=MARK[c], ms=1.6, lw=0.7, color=COL[c])
    axi.set_xscale("log")
    axi.set_xticks([1, 10, 300]); axi.set_xticklabels(["1", "10", "300"], fontsize=3.6)
    axi.tick_params(labelsize=3.6, length=1.5, width=0.4, pad=0.5)
    axi.set_ylim(0, 0.65)
    axi.set_title("spectrum of C (top-300 = 54-55%)", fontsize=4.0, pad=1)
    for sp in axi.spines.values():
        sp.set_linewidth(0.4)

    fig.savefig(FIG / "ismb_fig1.png", dpi=400)
    fig.savefig(FIG / "ismb_fig1.pdf")
    print("wrote", FIG / "ismb_fig1.png")


def fig2(v7):
    style()
    C = v7["conditions"]
    fig = plt.figure(figsize=(7.1, 4.35))
    gs = fig.add_gridspec(2, 3, hspace=0.66, wspace=0.40, left=0.065, right=0.985, top=0.935, bottom=0.10)

    # a: singles vs consensus vs module
    axa = fig.add_subplot(gs[0, 0])
    x = np.arange(3); w = 0.26
    for j, (key, lab, col) in enumerate([("pred_mean_single_raw", "single raw", OK["grey"]),
                                          ("pred_mean_cons_raw", "z-consensus raw", OK["blue"])]):
        axa.bar(x + (j - 0.5) * w, [C[c]["eb"]["lam"]["0.0"][key] for c in CONDS], w * 0.92, color=col, label=lab)
    axa.bar(x + 1.5 * w, [C[c]["agreement"]["obs_mod"] for c in CONDS], w * 0.92, color=OK["green"], label="single module (obs)")
    for i, c in enumerate(CONDS):
        axa.plot([i - 0.5 * w - 0.06, i - 0.5 * w + 0.06], [C[c]["eb"]["lam"]["0.0"]["obs_cons_vs_single_raw"]] * 2,
                 color=OK["dark"], lw=0.9)
    axa.plot([], [], color=OK["dark"], lw=0.9, label="consensus vs single (obs)")
    axa.set_xticks(x); axa.set_xticklabels(["Rest", "8 h", "48 h"])
    axa.set_ylabel("mean Spearman")
    axa.set_ylim(0, 1.0)
    axa.legend(fontsize=4.3, frameon=False, loc="upper left", handletextpad=0.3, borderpad=0.1, labelspacing=0.2)
    panel(axa, "a", "consensus lifts agreement")

    # b: reliability
    axb = fig.add_subplot(gs[0, 1])
    for i, c in enumerate(CONDS):
        r = C[c]["reliability"]
        axb.errorbar([i - 0.14], [r["J_fisher_hat"]], yerr=[r["se_fisher"]], fmt="o", ms=3.0, color=OK["blue"],
                     capsize=1.5, elinewidth=0.7, label="raw (Fisher-z, 24 folds)" if i == 0 else None)
        axb.errorbar([i + 0.14], [r["J_fisher_hat"] + r["J_mod_fisher_hat"] - r["J_fisher_hat"]], yerr=[r["se_mod"]],
                     fmt="s", ms=3.0, color=OK["green"], capsize=1.5, elinewidth=0.7,
                     label="module-projected" if i == 0 else None)
        axb.plot([i - 0.14, i - 0.14], r["boot_ci_raw"], color=OK["dark"], lw=0.7)
        axb.plot([i + 0.14, i + 0.14], r["boot_ci_mod"], color=OK["dark"], lw=0.7)
    axb.set_xticks(range(3)); axb.set_xticklabels(["Rest", "8 h", "48 h"])
    axb.set_ylabel("cross-source mean Spearman")
    axb.set_ylim(0.05, 1.0)
    axb.legend(fontsize=4.3, frameon=False, loc="center left", handletextpad=0.3, borderpad=0.1)
    panel(axb, "b", "target-sampling reliability (SE 0.004-0.009)")

    # c: EB lambda path
    axc = fig.add_subplot(gs[0, 2])
    lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for c in CONDS:
        eb = C[c]["eb"]["lam"]
        axc.plot(lams, [eb[str(l)]["anchor_cons"] for l in lams], marker=MARK[c], ms=1.8, lw=0.8, color=COL[c], label=c)
        axc.plot(lams, [eb[str(l)]["anchor_mod_cons"] for l in lams], marker=MARK[c], ms=1.8, lw=0.8, ls="--",
                 color=COL[c], alpha=0.8)
    axc.plot([], [], color="#555555", lw=0.7, ls="--", label="module-proj.")
    axc.set_xlabel("empirical-Bayes shrinkage λ", fontsize=5.8)
    axc.set_ylabel("Spearman with anchor", fontsize=5.8)
    axc.set_ylim(0.34, 0.44)
    axc.legend(fontsize=4.2, frameon=False, loc="lower left", ncol=2, columnspacing=0.4, handlelength=0.9, handletextpad=0.3,
               borderpad=0.1, labelspacing=0.2)
    panel(axc, "c", "reliability weights do not help (λ=0 best)")

    # d: GSE179609 anchor
    axd = fig.add_subplot(gs[1, 0])
    x = np.arange(3); w = 0.27
    sig_mean = [np.mean(C["Rest"]["gse179609_anchor"][s]["sig_vs_b"]) for s in SUBS]
    axd.bar(x - w, sig_mean, w * 0.92, color=OK["grey"], label="age signature (mean of 6)")
    axd.bar(x, [C["Rest"]["gse179609_anchor"][s]["cons_z"] for s in SUBS], w * 0.92, color=OK["blue"], label="screen z-consensus")
    axd.bar(x + w, [C["Rest"]["gse179609_anchor"][s]["cons_mod_z"] for s in SUBS], w * 0.92, color=OK["green"], label="consensus (module-proj.)")
    axd.axhline(0, color="#888888", lw=0.4)
    axd.set_xticks(x); axd.set_xticklabels([SUBL[s] for s in SUBS])
    axd.set_ylabel("Spearman with GSE179609 age coef.", fontsize=5.6)
    axd.set_ylim(-0.12, 0.34)
    axd.legend(fontsize=4.0, frameon=False, loc="upper right", handletextpad=0.3, borderpad=0.1)
    panel(axd, "d", "independent age cohort: no alignment (|ρ| ≤ 0.04)")

    # e: design envelope
    axe = fig.add_subplot(gs[1, 1])
    rows = v7["simulation"]["rows"]
    ACL = {0.0: OK["grey"], 0.5: OK["orange"], 0.8: OK["blue"]}
    for al in [0.0, 0.5, 0.8]:
        sub = sorted([r for r in rows if r["align"] == al and r["het"] == 0.0], key=lambda r: r["tau0"])
        axe.plot([r["tau0"] for r in sub], [r["J_true"] for r in sub], color=ACL[al], lw=0.8, ls="--")
        axe.plot([r["tau0"] for r in sub], [r["J_pop"] for r in sub], color=ACL[al], lw=0.8, marker="o", ms=2.0,
                 label=f"align {al}")
    axe.plot([], [], color="#555555", lw=0.7, ls="--", label="noiseless J")
    axe.set_xlabel("per-source quality τ₀", fontsize=5.8)
    axe.set_ylabel("cross-source mean agreement", fontsize=5.6)
    axe.set_ylim(-0.05, 1.05)
    axe.legend(fontsize=4.2, frameon=False, loc="upper left", handlelength=1.0, handletextpad=0.3, borderpad=0.1,
               labelspacing=0.2)
    panel(axe, "e", "design envelope: J (solid) vs latent J (dashed)")

    # f: correlation with latent truth
    axf = fig.add_subplot(gs[1, 2])
    sub = sorted([r for r in rows if r["align"] == 0.8 and r["het"] == 0.4], key=lambda r: r["tau0"])
    t = [r["tau0"] for r in sub]
    axf.plot(t, [r["corr_truth_single"] for r in sub], marker="o", ms=2.2, lw=0.9, color=OK["grey"], label="single source")
    axf.plot(t, [r["corr_truth_zmean"] for r in sub], marker="s", ms=2.2, lw=0.9, color=OK["blue"], label="z-consensus")
    axf.plot(t, [r["corr_truth_eb"] for r in sub], marker="^", ms=2.2, lw=0.9, color=OK["green"], label="EB consensus")
    axf.plot(t, [r["corr_truth_oracle"] for r in sub], marker="D", ms=2.0, lw=0.9, ls=":", color=OK["red"], label="oracle inv.-var.")
    axf.set_xlabel("per-source quality τ₀", fontsize=5.8)
    axf.set_ylabel("corr. with latent truth", fontsize=5.6)
    axf.set_ylim(0, 1.0)
    axf.set_xlim(0.3, 0.85)
    axf.legend(fontsize=4.0, frameon=False, loc="upper left", handlelength=1.0, handletextpad=0.3, borderpad=0.1,
               labelspacing=0.2)
    panel(axf, "f", "consensus vs latent truth (align 0.8)", pad=2.0)

    fig.savefig(FIG / "ismb_fig2.png", dpi=400)
    fig.savefig(FIG / "ismb_fig2.pdf")
    print("wrote", FIG / "ismb_fig2.png")


def main():
    v7 = json.loads((TAB / "screen_v7.json").read_text(encoding="utf-8"))
    v3 = json.loads((TAB / "screen_v3.json").read_text(encoding="utf-8"))
    v4 = json.loads((TAB / "screen_v4.json").read_text(encoding="utf-8"))
    v6 = json.loads((TAB / "screen_v6.json").read_text(encoding="utf-8"))
    m = json.loads((TAB / "screen_method.json").read_text(encoding="utf-8"))
    fig1(v7, v3, v4, v6, m)
    fig2(v7)


if __name__ == "__main__":
    main()
