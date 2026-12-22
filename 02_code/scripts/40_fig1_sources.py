"""Figure 1 — age weight sources: coverage, pairwise correlation, and target-ranking agreement.

Panels
  a  weight distribution (mean ± SD, min–max) per signature source
  b  lower triangle: Spearman of the 22-target perturbation rankings (cross-donor mean);
     upper triangle: Pearson of signature weights on the shared 5,116-gene axis
  c  same-source cross-donor vs cross-source mean (cross-donor) stability per source
  d  weight-scheme sensitivity for the primary pair (Zhu vs GSE78840)

Writes 04_results/figures/fig1_sources.png/.pdf at 400 dpi.
"""
from __future__ import annotations

import json
import sys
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
          purple="#CC79A7", sky="#56B4E9", grey="#8C8C8C", dark="#222222")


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
    age_names = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
    ref_names = ["Th2Th1_Ota", "Th2Th1_Hollbacker"]
    names = age_names + ref_names
    ext = json.loads((TAB / "extensions.json").read_text())
    audit = pd.read_csv(TAB / "signature_audit.csv")
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Y2 = z["Y2"].astype(float)
    Z1, Z2 = z["Z1"].astype(float), z["Z2"].astype(float)

    # rebuild the other six signature vectors exactly as in 30_extensions.py
    sig = {"Zhu_OneK1K": Z1, "GSE78840": Z2}
    AGE = Path("/home/sine/oa35/07_results/R8_01R/05_AGE")
    FROZEN = Path("/home/sine/oa34/out/OPENAGE_FROZEN_AGE_GENE_SET.csv")
    RAW = Path("/home/sine/oa35/02_data/raw/GSE314342_czi/suppl_tables")
    sym = [str(x) for x in z["sym2"]]
    d = pd.read_parquet(AGE / "CD4_AGE_EFFECTS.parquet")
    t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE275067_disc"] = t.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    r = pd.read_parquet(AGE / "CD4_AGE_REPLICATION.parquet")
    t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE271896_rep"] = t2.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    c = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
    sig["CIMA_CD4"] = c.set_index("gene_symbol")["V2B_beta"].reindex(sym).fillna(0).to_numpy(float)
    f = pd.read_csv(FROZEN, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    th = pd.read_csv(RAW / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv")
    for con in th.contrast.unique():
        sub = th[th.contrast == con].drop_duplicates("variable")
        sig["Th2Th1_" + ("Ota" if "Ota" in con else "Hollbacker")] = sub.set_index("variable")["zscore"].reindex(sym).fillna(0).to_numpy(float)

    def rank_rows(v):
        return v.argsort(axis=-1).argsort(axis=-1)

    def unit(a):
        b = a - a.mean(axis=-1, keepdims=True)
        return b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-14)

    rho_rank = np.zeros((8, 8))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if j < i:
                continue
            si = Y2 @ (sig[ni] / np.linalg.norm(sig[ni]))
            sj = Y2 @ (sig[nj] / np.linalg.norm(sig[nj]))
            M = unit(rank_rows(si)) @ unit(rank_rows(sj)).T
            v = float(M[~np.eye(3, dtype=bool)].mean())
            rho_rank[i, j] = rho_rank[j, i] = v
    # cross-check diagonal with extensions.json
    for n in names[:6]:
        assert abs(rho_rank[names.index(n), names.index(n)] - ext["same_source_cross_donor"][n]["mean"]) < 1e-6
    assert abs(rho_rank[0, 1] - ext["primary_obs"]) < 1e-6
    pear = np.array(ext["signature_pearson_common"]["matrix"], dtype=float)

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.52,
                          left=0.085, right=0.975, top=0.94, bottom=0.10)

    # ---------------- a: weight energy concentration curve -------------------
    ax = fig.add_subplot(gs[0, 0])
    short_age = ["Zhu", "GSE78840", "GSE275067", "GSE271896", "CIMA", "SoundLife"]
    lab_items = []
    for k, n in enumerate(names):
        w = np.abs(sig[n])
        e = np.sort(w ** 2)[::-1]
        cs = np.cumsum(e) / e.sum()
        x = np.arange(1, len(e) + 1) / len(e)
        col = OK["blue"] if k < 6 else OK["grey"]
        ax.plot(x * 100, cs * 100, color=col, lw=0.9,
                ls="-" if k < 6 else "--", alpha=0.9)
        if k < 6:
            lab_items.append([cs[int(0.45 * len(e)) - 1] * 100, short_age[k], col])
    # greedy vertical de-overlap of direct labels at x = 45%
    lab_items.sort(key=lambda t: t[0])
    ylim_top = 99.0
    for j in range(len(lab_items) - 1, -1, -1):
        if lab_items[j][0] > ylim_top:
            lab_items[j][0] = ylim_top
        ylim_top = lab_items[j][0] - 6.5
    for yy, txt, col in lab_items:
        ax.text(45, yy, " " + txt, fontsize=4.6, color=col, va="center", ha="left")
    ax.axvline(10, color=OK["dark"], lw=0.35, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 102)
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("% of signature genes (ranked by |w|)")
    ax.set_ylabel("cumulative share of squared weight (%)")
    ax.set_title("a  Weight concentration by source", loc="left", fontsize=7.2, fontweight="bold")
    ax.text(0.985, 0.04, "solid: age  ·  dashed: reference\nat 10% of genes: share of sum w²", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=4.8, color=OK["grey"])

    # ---------------- b: correlation matrices --------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    cmap = LinearSegmentedColormap.from_list("pb", ["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"])
    im = ax2.imshow(rho_rank, cmap=cmap, vmin=-1, vmax=1)
    for i in range(8):
        for j in range(8):
            ax2.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=0.5))
    for i in range(8):
        for j in range(8):
            if j <= i:
                val = rho_rank[i, j]
                ax2.text(j, i, f"{val:.2f}".replace("0.", ".").replace("-.", "−").replace("-0", "−"),
                         ha="center", va="center", fontsize=5.0,
                         color="white" if abs(val) > 0.58 else "#222222")
    for i in range(8):
        for j in range(8):
            if j > i:
                val = pear[i, j]
                ax2.text(j, i, f"{val:.2f}".replace("0.", ".").replace("-.", "−").replace("-0", "−"),
                         ha="center", va="center", fontsize=4.8, color="#444444")
    short = ["Zhu", "GSE78840", "GSE275067", "GSE271896", "CIMA", "SoundLife", "Th2Th1 Ota", "Th2Th1 Holl"]
    ax2.set_xticks(range(8))
    ax2.set_yticks(range(8))
    ax2.set_xticklabels(short, rotation=45, ha="right", fontsize=4.9)
    ax2.set_yticklabels(short, fontsize=4.9)
    ax2.set_title("b  Weight Pearson (upper) · ranking Spearman (lower)",
                  loc="left", fontsize=7.2, fontweight="bold")
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(length=0, pad=1.5)
    cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.02, shrink=0.78)
    cb.ax.tick_params(labelsize=4.8, width=0.4)
    cb.outline.set_visible(False)
    cb.set_label("target-ranking Spearman", fontsize=5.2)

    # ---------------- c: same-source vs cross-source bars --------------------
    ax3 = fig.add_subplot(gs[1, 0])
    same = [ext["same_source_cross_donor"][n]["mean"] for n in age_names]
    y = np.arange(len(age_names))
    ax3.barh(y, same, height=0.56, color=OK["blue"], alpha=0.85, label="same-source")
    for k, v in enumerate(same):
        ax3.text(v - 0.02, k, f"{v:.2f}", va="center", ha="right", fontsize=5.4, color="white")
    ps = ext["per_source_cross_source"]
    cs = [ps[n]["mean"] for n in age_names]
    ax3.scatter(cs, y, s=20, color=OK["red"], zorder=3, label="cross-source")
    for k, v in enumerate(cs):
        ax3.text(v + (0.025 if v >= 0 else -0.025), k, f"{v:.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=5.4, color=OK["red"])
    ax3.axvline(0, color=OK["dark"], lw=0.4)
    ax3.axvline(ext["primary_obs"], color=OK["dark"], lw=0.6, ls="--")
    ax3.text(ext["primary_obs"], -0.70, "primary 0.455", fontsize=4.6,
             color=OK["dark"], va="center", ha="center")
    ax3.set_yticks(y)
    ax3.set_yticklabels(age_names, fontsize=5.5)
    ax3.invert_yaxis()
    ax3.set_xlim(-0.42, 1.30)
    ax3.set_xlabel("cross-donor Spearman of 22-target ranking")
    ax3.set_title("c  Same-source vs cross-source stability", loc="left", fontsize=7.2, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=4.5, frameon=False, handlelength=1.0,
               bbox_to_anchor=(1.0, 0.78), labelspacing=0.4,
               title="cross-donor mean", title_fontsize=4.5)

    # ---------------- d: weight-scheme sensitivity ---------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ws = ext["weight_schemes"]
    order = ["raw", "clip5", "clip3", "clip2", "clip1", "quantile_rank", "top10pct", "sign_only"]
    labels = ["raw z-score", "clip ±5", "clip ±3", "clip ±2", "clip ±1", "quantile rank", "top 10% |w|", "sign only"]
    vals = np.array([ws[o]["mean"] for o in order])
    se = np.array([np.std(ws[o]["pairs"], ddof=1) / np.sqrt(6) for o in order])
    cols = [OK["blue"]] + [OK["sky"]] * 4 + [OK["orange"]] * 2 + [OK["red"]]
    ax4.barh(np.arange(len(order)), vals, height=0.6, color=cols, alpha=0.9)
    ax4.errorbar(vals, np.arange(len(order)), xerr=1.96 * se, fmt="none",
                 ecolor=OK["dark"], elinewidth=0.6, capsize=1.5)
    for k, v in enumerate(vals):
        ax4.text(v + 0.025 + (0.02 if 1.96 * se[k] > 0.08 else 0), k, f"{v:.2f}", va="center", fontsize=5.4)
    ax4.axvline(0, color=OK["dark"], lw=0.4)
    ax4.set_yticks(np.arange(len(order)))
    ax4.set_yticklabels(labels, fontsize=5.5)
    ax4.invert_yaxis()
    ax4.set_xlim(-0.08, 0.68)
    ax4.set_xlabel("cross-donor Spearman (Zhu vs GSE78840)")
    ax4.set_title("d  Weight-scheme sensitivity", loc="left", fontsize=7.2, fontweight="bold")
    ax4.text(0.985, 0.03, "bars: mean over 6 donor pairs; error: ±1.96 SE", transform=ax4.transAxes,
             ha="right", va="bottom", fontsize=4.8, color=OK["grey"])

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig1_sources.png", bbox_inches="tight")
    fig.savefig(FIG / "fig1_sources.pdf", bbox_inches="tight")
    print("saved", FIG / "fig1_sources.png")


if __name__ == "__main__":
    main()
