"""Figure 10 — v7 (ISMB submission): mechanism, consensus and design envelope. 2 x 4 compact panels.

Panels
  a  covariance spectrum of the perturbation-response matrix A: cumulative share of variance in the top-k PCs
     for the three Zhu conditions (top-10 15.3-16.2%, top-50 27.4-27.8%, top-300 54.1-55.1%; participation ratio 203-236)
  b  variance decomposition of the age-program score s = A w (Rest): share of Var(s) carried by the top-k PCs for
     the six raw signatures (grey) and the six module-projected signatures (blue)
  c  observed vs predicted source-pair Spearman (six age signatures; 15 pairs per condition, three conditions)
     with the (6/pi) arcsin(r/2) prediction from C = cov(A); pair r 0.994-0.999
  d  predicted mean agreement of single scores, z-consensus and module-projected consensus for the three conditions
     (arcsin prediction; observed raw-consensus-vs-single mean in black)
  e  target-sampling reliability: Fisher-z fold estimate +/- fold SE (24 folds) for raw and module-projected means
  f  empirical-Bayes consensus: Spearman with the Zhu 2026 anchor coefficients as a function of lambda
     (raw = solid, module-projected = dashed; lambda = 0 is the plain z-mean)
  g  GSE179609 independent age cohort: gene-level signature correlation vs screen z-consensus agreement
  h  design envelope simulation: latent (true) agreement J_true (dashed) and population observed agreement J_pop
     (solid) vs per-source quality tau0 for shared-direction fractions 0 / 0.5 / 0.8 (het = 0)

Reads 04_results/tables/screen_v7.json.
Writes 04_results/figures/fig10_v7.png/.pdf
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
CL = ["Rest", "Stim8hr", "Stim48hr"]
MARK = {"Rest": "o", "Stim8hr": "s", "Stim48hr": "^"}
COL = {"Rest": OK["blue"], "Stim8hr": OK["orange"], "Stim48hr": OK["green"]}
SUBS = ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]
SUBL = {"CD4_BulkNaive": "Naive", "CD4_BulkNonNaive": "NonNaive", "CD4_Treg": "Treg"}


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.6,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=5.8, pad=3)


def main():
    style()
    v7 = json.loads((TAB / "screen_v7.json").read_text(encoding="utf-8"))
    C = v7["conditions"]
    fig = plt.figure(figsize=(7.2, 9.6))
    gs = fig.add_gridspec(4, 2, hspace=0.80, wspace=0.36, left=0.085, right=0.975, top=0.975, bottom=0.035)

    # a: spectrum
    axa = fig.add_subplot(gs[0, 0])
    for c in CONDS:
        s_ = C[c]["spectrum"]
        axa.plot([1, 10, 50, 300], [s_["top1_share"], s_["top10_share"], s_["top50_share"], s_["top300_share"]],
                 marker=MARK[c], ms=3, lw=1.1, color=COL[c], label=c)
    axa.set_xscale("log")
    axa.set_xticks([1, 10, 50, 300]); axa.set_xticklabels(["1", "10", "50", "300"])
    axa.set_xlabel("leading PCs of C = cov(A)")
    axa.set_ylabel("cumulative variance share")
    axa.legend(fontsize=3.9, frameon=False, loc="upper left", handlelength=1.0, borderpad=0.1)
    axa.set_ylim(0, 0.72)
    panel(axa, "a", "covariance spectrum of A (Rest; PR 203 of 5,116 genes)")

    # b: variance decomposition (Rest)
    axb = fig.add_subplot(gs[0, 1])
    vd = C["Rest"]["variance_decomposition"]
    kk = sorted(int(k) for k in vd["raw"]["r2k"])
    for j in range(6):
        axb.plot(kk, [vd["raw"]["r2k"][str(k)][j] for k in kk], color=OK["grey"], lw=0.8)
        axb.plot(kk, [vd["module"]["r2k"][str(k)][j] for k in kk], color=OK["blue"], lw=0.8)
    axb.plot([], [], color=OK["grey"], lw=0.9, label="raw (6)")
    axb.plot([], [], color=OK["blue"], lw=0.9, label="module-projected (6)")
    axb.set_xscale("log")
    axb.set_xlabel("leading PCs k")
    axb.set_ylabel("share of Var(A w) in top-k PCs")
    axb.set_ylim(0, 1.02)
    axb.set_xticks([1, 10, 50, 300, 1000]); axb.set_xticklabels(["1", "10", "50", "300", "1000"])
    axb.legend(fontsize=3.9, frameon=False, loc="lower right", handlelength=1.0, borderpad=0.1)
    r10 = vd["raw"]["share"]["top10"]; m10 = vd["module"]["share"]["top10"]
    axb.text(1.1, 0.08, f"top-10 share: raw {min(r10):.2f}-{max(r10):.2f}, module {min(m10):.2f}-{max(m10):.2f}",
             fontsize=4.2, color="#555555")
    panel(axb, "b", "variance of the age-program score in top-k PCs (Rest)")

    # c: observed vs predicted pairs
    axc = fig.add_subplot(gs[1, 0])
    for c in CONDS:
        a = C[c]["agreement"]
        R = np.array(a["r_obs_mat"]); P = np.array(a["r_pred_mat"])
        iu = np.triu_indices(6, 1)
        axc.scatter(P[iu], R[iu], s=10, marker=MARK[c], color=COL[c], alpha=0.85, label=f"{c} (r = {a['r_pairs_raw']:.3f})")
    axc.plot([-0.65, 0.9], [-0.65, 0.9], color="#888888", lw=0.6, ls="--")
    axc.set_xlabel("predicted  (6/π) arcsin(r/2)")
    axc.set_ylabel("observed Spearman")
    axc.legend(fontsize=3.9, frameon=False, loc="upper left", handletextpad=0.2, borderpad=0.1)
    axc.set_xlim(-0.68, 0.92); axc.set_ylim(-0.68, 0.92)
    panel(axc, "c", "observed vs predicted source-pair agreement (raw; 15 pairs)")

    # d: singles vs consensus (predicted), plus observed consensus vs single (black ticks)
    axd = fig.add_subplot(gs[1, 1])
    x = np.arange(3); w = 0.2
    labs = ["single raw (pred.)", "single module (pred.)", "consensus raw (pred.)"]
    cols = [OK["grey"], OK["sky"], OK["blue"]]
    vals = {k: [] for k in labs}
    for c in CONDS:
        e = C[c]["eb"]["lam"]["0.0"]
        et = C[c]["eb"]
        # observed mean of the consensus-vs-single correlations at lam 0
        obs_cons_single_raw = et["lam"]["0.0"]["obs_cons_vs_single_raw"]
        vals["single raw (pred.)"].append(e["pred_mean_single_raw"])
        vals["single module (pred.)"].append(e["pred_mean_mod"])
        vals["consensus raw (pred.)"].append(e["pred_mean_cons_raw"])
        ci = CONDS.index(c)
        axd.plot([ci - 1.45 * w - 0.06, ci - 1.45 * w + 0.06], [obs_cons_single_raw] * 2, color=OK["dark"], lw=1.0)
    for j, (lab, col) in enumerate(zip(labs, cols)):
        axd.bar(x + (j - 1.0) * w, vals[lab], w * 0.92, color=col, label=lab)
    axd.plot([], [], color=OK["dark"], lw=1.0, label="observed raw consensus vs single (left tick)")
    axd.set_xticks(x); axd.set_xticklabels(CL)
    axd.set_ylabel("mean Spearman")
    axd.set_ylim(0, 1.0)
    axd.legend(fontsize=3.8, frameon=False, loc="upper left", ncol=2, columnspacing=0.5, handlelength=0.9, borderpad=0.1)
    panel(axd, "d", "single sources vs equal-weight z-consensus (arcsin prediction)")

    # e: reliability
    axe = fig.add_subplot(gs[2, 0])
    for i, c in enumerate(CONDS):
        r = C[c]["reliability"]
        axe.errorbar([i - 0.12], [r["J_fisher_hat"]], yerr=[r["se_fisher"]], fmt="o", ms=3.4, color=OK["blue"], capsize=2,
                     label="raw (Fisher-z folds)" if i == 0 else None)
        axe.errorbar([i + 0.12], [r["J_mod_fisher_hat"]], yerr=[r["se_mod"]], fmt="s", ms=3.4, color=OK["green"], capsize=2,
                     label="module (Fisher-z folds)" if i == 0 else None)
        axe.plot([i - 0.12, i - 0.12], r["boot_ci_raw"], color=OK["dark"], lw=0.9)
    axe.set_xticks(range(3)); axe.set_xticklabels(CL)
    axe.set_ylabel("cross-source mean Spearman")
    axe.legend(fontsize=3.9, frameon=False, loc="upper left", handlelength=1.0, borderpad=0.1)
    axe.set_ylim(0, 1.0)
    txt = "; ".join(f"{c}: {C[c]['reliability']['J_fisher_hat']:.3f}±{C[c]['reliability']['se_fisher']:.3f}" for c in CONDS)
    axe.text(-0.3, 0.03, txt + "\nblack bars = target-bootstrap 95% CI (SD 0.0035-0.0040)", fontsize=4.1, color="#555555", va="bottom")
    panel(axe, "e", "target-sampling reliability (24 folds, Fisher-z)")

    # f: EB lambda path
    axf = fig.add_subplot(gs[2, 1])
    lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for c in CONDS:
        eb = C[c]["eb"]["lam"]
        axf.plot(lams, [eb[str(l)]["anchor_cons"] for l in lams], marker=MARK[c], ms=2.4, lw=1.0, color=COL[c], label=f"{c} raw")
        axf.plot(lams, [eb[str(l)]["anchor_mod_cons"] for l in lams], marker=MARK[c], ms=2.4, lw=1.0, ls="--", color=COL[c], alpha=0.85)
    axf.plot([], [], color="#555555", lw=0.9, ls="--", label="module-projected")
    axf.set_xlabel("empirical-Bayes shrinkage λ (0 = plain z-mean)")
    axf.set_ylabel("Spearman with anchor coefficients")
    axf.set_ylim(0.33, 0.45)
    axf.legend(fontsize=3.8, frameon=False, loc="lower left", ncol=2, columnspacing=0.5, handlelength=1.0, borderpad=0.1)
    panel(axf, "f", "EB consensus on the Zhu 2026 anchor (λ = 0 optimal)")

    # g: GSE179609
    axg = fig.add_subplot(gs[3, 0])
    x = np.arange(3); w = 0.27
    axg.bar(x - w, [C["Rest"]["gse179609_anchor"][s]["sig_vs_b"][0] for s in SUBS], w * 0.92, color=OK["grey"], label="Zhu signature vs age10 adj")
    axg.bar(x, [C["Rest"]["gse179609_anchor"][s]["cons_z"] for s in SUBS], w * 0.92, color=OK["blue"], label="screen z-consensus (raw)")
    axg.bar(x + w, [C["Rest"]["gse179609_anchor"][s]["cons_mod_z"] for s in SUBS], w * 0.92, color=OK["green"], label="screen z-consensus (module)")
    axg.axhline(0, color="#888888", lw=0.5)
    axg.set_xticks(x); axg.set_xticklabels([SUBL[s] for s in SUBS])
    axg.set_ylabel("Spearman with age10 adj. coef.")
    axg.set_ylim(-0.10, 0.32)
    axg.legend(fontsize=3.8, frameon=False, loc="upper right", handlelength=1.0, borderpad=0.1)
    panel(axg, "g", "GSE179609 age cohort vs screen scores (Rest; consensus |ρ| ≤ 0.04)")

    # h: design envelope
    axh = fig.add_subplot(gs[3, 1])
    rows = v7["simulation"]["rows"]
    aligns = sorted(set(r["align"] for r in rows))
    ACL = {0.0: OK["grey"], 0.5: OK["orange"], 0.8: OK["blue"]}
    for al in aligns:
        sub = sorted([r for r in rows if r["align"] == al and r["het"] == 0.0], key=lambda r: r["tau0"])
        axh.plot([r["tau0"] for r in sub], [r["J_true"] for r in sub], color=ACL[al], lw=1.0, ls="--")
        axh.plot([r["tau0"] for r in sub], [r["J_pop"] for r in sub], color=ACL[al], lw=1.0, marker="o", ms=2.8,
                 label=f"shared-direction fraction {al}")
    axh.plot([], [], color="#555555", lw=0.9, ls="--", label="noiseless J_true")
    axh.set_xlabel("per-source quality τ₀")
    axh.set_ylabel("cross-source mean agreement")
    axh.set_ylim(-0.05, 0.92)
    axh.legend(fontsize=3.8, frameon=False, loc="lower right", handlelength=1.2, borderpad=0.1)
    panel(axh, "h", "design envelope: true J (dashed) vs population J (solid)")

    fig.savefig(FIG / "fig10_v7.png", dpi=400)
    fig.savefig(FIG / "fig10_v7.pdf")
    print("wrote", FIG / "fig10_v7.png")


if __name__ == "__main__":
    main()
