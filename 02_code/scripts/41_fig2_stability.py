"""Figure 2 — stability of age-program target rankings (Freimer 22 targets, 3 donors).

Panels
  a  donor-by-donor Spearman matrices: Zhu score, GSE78840 score, and cross-source
  b  leave-one-donor-out and leave-one-target-out distributions (2-source and 6-source)
  c  six-source age pairs: mean cross-donor Spearman (15 source pairs, 6 donor pairs each)
  d  negative controls: target-label permutation and matched-strata gene permutation nulls
  e  target rank instability: mean rank of each of the 22 targets under each source
  f  GSE78840 construction audit: split-half cross-source rho distribution and covariate variants

Reads arrays.npz, trial_repro.json, extensions.json, extra_summary.json, nulls.npz, gse78840_audit.json.
Writes 04_results/figures/fig2_stability.png/.pdf at 400 dpi.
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
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402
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


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def unit(a):
    b = a - a.mean(axis=-1, keepdims=True)
    return b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-14)


def build_sigs(z):
    sym = [str(x) for x in z["sym2"]]
    Z1, Z2 = z["Z1"].astype(float), z["Z2"].astype(float)
    sig = {"Zhu_OneK1K": Z1, "GSE78840": Z2}
    AGE = pb_paths.AGE
    FROZEN = pb_paths.FROZEN_CSV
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
    return sig


def main():
    style()
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    Y2 = z["Y2"].astype(np.float64)
    common = [str(x) for x in z["common"]]
    D, T = 3, 22
    off = ~np.eye(D, dtype=bool)
    sig = build_sigs(z)
    names = list(sig.keys())
    rep = json.loads((TAB / "trial_repro.json").read_text())
    ext = json.loads((TAB / "extensions.json").read_text())
    extra = json.loads((TAB / "extra_summary.json").read_text())
    nl = np.load(TAB / "nulls.npz")
    ga = json.loads((TAB / "gse78840_audit.json").read_text())

    def score_mat(w):
        s = Y2 @ (w / np.linalg.norm(w))
        return unit(rank_rows(s))

    def rho_mat(w1, w2):
        return score_mat(w1) @ score_mat(w2).T

    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.42, left=0.085, right=0.975,
                          top=0.955, bottom=0.06, height_ratios=[1.0, 1.0, 1.05],
                          width_ratios=[1.15, 1.0])

    # ---------------- a: three donor x donor matrices ------------------------
    gs_a = gs[0, 0].subgridspec(1, 3, wspace=0.16)
    mats = [("Zhu–Zhu", rep["age"]["matrix"]), ("GSE78840–GSE78840", None), ("Zhu vs GSE78840", None)]
    M_z = np.array(rep["age"]["matrix"])
    m_g = rho_mat(sig["GSE78840"], sig["GSE78840"])
    m_c = rho_mat(sig["Zhu_OneK1K"], sig["GSE78840"])
    cmap = LinearSegmentedColormap.from_list("pb", ["#B2182B", "#EF8A62", "#F7F7F7", "#67A9CF", "#2166AC"])
    for k, (ttl, M, colname) in enumerate([("same source\nZhu", M_z, "Zhu"), ("same source\nGSE78840", m_g, "GSE78840"),
                                           ("cross source\nZhu → GSE78840", m_c, "cross")]):
        axm = fig.add_subplot(gs_a[0, k])
        im = axm.imshow(M, cmap=cmap, vmin=-0.1, vmax=1.0)
        for i in range(3):
            for j in range(3):
                v = M[i, j]
                axm.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−"),
                         ha="center", va="center", fontsize=5.2,
                         color="white" if v > 0.62 else "#222222")
        axm.set_xticks(range(3)); axm.set_yticks(range(3))
        axm.set_xticklabels(["d1", "d3", "d4"], fontsize=5.2)
        axm.set_yticklabels(["d1", "d3", "d4"] if k == 0 else [], fontsize=5.2)
        axm.set_title(ttl, fontsize=5.2, pad=2, linespacing=1.1)
        axm.tick_params(length=0, pad=1)
        for s_ in axm.spines.values():
            s_.set_visible(False)
        if k == 2:
            cb = fig.colorbar(im, ax=axm, fraction=0.05, pad=0.03, shrink=0.72)
            cb.ax.tick_params(labelsize=4.4, width=0.3)
            cb.outline.set_visible(False)
            cb.set_ticks([0, 0.5, 1.0])
            cb.ax.set_title("ρ", fontsize=5, pad=1)
    fig.text(0.005, 0.985, "a  Donor × donor Spearman (rows: scoring donor, columns: reference donor)",
             fontsize=7.2, fontweight="bold", ha="left", va="top")

    # ---------------- b: leave-one-out ---------------------------------------
    axb = fig.add_subplot(gs[0, 1])
    # two-source LODO / LTO (recompute full lists from arrays)
    Z1, Z2 = sig["Zhu_OneK1K"], sig["GSE78840"]
    def rho_off_2(y):
        s1 = y @ (Z1 / np.linalg.norm(Z1)); s2 = y @ (Z2 / np.linalg.norm(Z2))
        M = unit(rank_rows(s1)) @ unit(rank_rows(s2)).T
        o = ~np.eye(len(M), dtype=bool)
        return float(M[o].mean())
    lodo2 = [rho_off_2(np.delete(Y2, k, 0)) for k in range(D)]
    lto2 = [rho_off_2(np.delete(Y2, k, 1)) for k in range(T)]
    # six-source LODO/LTO
    def six_off(y):
        vals = []
        for i in range(6):
            for j in range(i + 1, 6):
                si = y @ (sig[names[i]] / np.linalg.norm(sig[names[i]]))
                sj = y @ (sig[names[j]] / np.linalg.norm(sig[names[j]]))
                M = unit(rank_rows(si)) @ unit(rank_rows(sj)).T
                vals.extend(M[~np.eye(len(M), dtype=bool)].tolist())
        return float(np.mean(vals))
    lodo6 = [six_off(np.delete(Y2, k, 0)) for k in range(D)]
    lto6 = [six_off(np.delete(Y2, k, 1)) for k in range(T)]
    rng = np.random.default_rng(3)
    rows = [("2-src", "drop donor", lodo2, OK["blue"]), ("2-src", "drop target", lto2, OK["sky"]),
            ("6-src", "drop donor", lodo6, OK["red"]), ("6-src", "drop target", lto6, OK["orange"])]
    for k, (grp, kind, vals, col) in enumerate(rows):
        yy = 3 - k + rng.uniform(-0.08, 0.08, len(vals))
        axb.scatter(vals, yy, s=7 if kind == "drop target" else 22, color=col,
                    alpha=0.45 if kind == "drop target" else 0.95,
                    marker="o" if kind == "drop target" else "D", edgecolors="none", zorder=3)
        axb.plot([min(vals), max(vals)], [3 - k, 3 - k], color=col, lw=0.6, alpha=0.6, zorder=1)
        axb.text(1.02, 3 - k, f"{min(vals):.2f}–{max(vals):.2f}", transform=axb.get_yaxis_transform(),
                 va="center", fontsize=4.8, color=col)
    axb.axvline(0, color=OK["dark"], lw=0.35)
    axb.axvline(ext["primary_obs"], color=OK["dark"], lw=0.5, ls="--")
    axb.set_yticks([3, 2, 1, 0])
    axb.set_yticklabels(["2-src\ndrop donor", "2-src\ndrop target (22)", "6-src\ndrop donor", "6-src\ndrop target (22)"], fontsize=5.2)
    axb.set_ylim(-0.6, 3.7)
    axb.set_xlim(-0.05, 0.78)
    axb.set_xlabel("cross-donor Spearman (leave-one-out)")
    axb.set_title("b  Leave-one-out stability", loc="left", fontsize=7.0, fontweight="bold")
    axb.text(ext["primary_obs"] + 0.01, 3.55, "0.455", fontsize=4.6, color=OK["dark"])

    # ---------------- c: six-source pair distribution -------------------------
    axc = fig.add_subplot(gs[1, 0])
    pv = nl["pair_vals"]
    pairs = [(names[i], names[j]) for i in range(6) for j in range(i + 1, 6)]
    order = np.argsort(pv)
    short = {"Zhu_OneK1K": "Zhu", "GSE78840": "GSE78840", "GSE275067_disc": "GSE275067", "GSE271896_rep": "GSE271896",
             "CIMA_CD4": "CIMA", "SoundLife_frozen": "SoundLife"}
    cols = [OK["red"] if pv[k] < 0 else OK["blue"] for k in order]
    axc.barh(np.arange(15), pv[order], height=0.68, color=cols, alpha=0.85)
    axc.axvline(0, color=OK["dark"], lw=0.4)
    axc.axvline(pv.mean(), color=OK["dark"], lw=0.6, ls="--")
    for r_, k in enumerate(order):
        lab = f"{short[pairs[k][0]]}–{short[pairs[k][1]]}"
        if abs(pv[k] - pv.mean()) < 0.03:
            pass
    axc.set_yticks(np.arange(15))
    axc.set_yticklabels([f"{short[pairs[k][0]]}–{short[pairs[k][1]]}" for k in order], fontsize=4.9)
    axc.set_xlim(-0.62, 0.78)
    axc.set_xlabel("mean cross-donor Spearman (6 directed donor pairs)")
    axc.set_title("c  All 15 age-source pairs (6 sources)", loc="left", fontsize=7.0, fontweight="bold")
    axc.text(0.985, 0.04, f"mean = {pv.mean():.3f}  ·  range {pv.min():.2f} to {pv.max():.2f}",
             transform=axc.transAxes, ha="right", va="bottom", fontsize=4.8, color=OK["grey"])
    # highlight primary pair value on its bar
    kp = pairs.index(("Zhu_OneK1K", "GSE78840"))
    rp = int(np.where(order == kp)[0][0])
    axc.text(pv[kp] - 0.02, rp, f"{pv[kp]:.2f}", va="center", ha="right", fontsize=4.8, color="white", fontweight="bold")

    # ---------------- d: negative controls -----------------------------------
    axd = fig.add_subplot(gs[1, 1])
    tp = nl["null_targetperm"]
    ns2 = nl["null_strata_2src"]
    ns6 = nl["null_strata_6src"]
    axd.hist(tp, bins=40, color=OK["grey"], alpha=0.55, density=True, label="target-label perm (2-src)")
    axd.hist(ns2, bins=40, histtype="step", color=OK["blue"], lw=0.8, density=True, label="matched strata (2-src)")
    axd.hist(ns6, bins=40, histtype="step", color=OK["red"], lw=0.8, density=True, label="matched strata (6-src)")
    axd.axvline(nl["obs_2src"], color=OK["dark"], lw=0.8)
    axd.axvline(nl["obs_6src"], color=OK["red"], lw=0.8, ls="--")
    axd.text(nl["obs_2src"] - 0.02, axd.get_ylim()[1] * 0.92, "obs 2-src\n0.455\np = 0.002 / 0.012",
             ha="right", va="top", fontsize=4.6, color=OK["dark"])
    axd.text(nl["obs_6src"] + 0.02, axd.get_ylim()[1] * 0.55, "obs 6-src\n0.138\np = 0.032",
             ha="left", va="top", fontsize=4.6, color=OK["red"])
    axd.set_xlabel("cross-donor Spearman")
    axd.set_ylabel("density")
    axd.set_title("d  Negative controls (shuffled gene weights)", loc="left", fontsize=7.0, fontweight="bold")
    axd.legend(fontsize=4.3, frameon=False, loc="upper left", handlelength=1.2)

    # ---------------- e: target rank instability -----------------------------
    axe = fig.add_subplot(gs[2, 0])
    ranks = {}
    for n in names[:6]:
        s = Y2 @ (sig[n] / np.linalg.norm(sig[n]))
        ranks[n] = rank_rows(s).mean(0) + 1
    rk = pd.DataFrame(ranks, index=common)
    rk = rk.loc[rk.mean(1).sort_values().index]
    im = axe.imshow(rk.to_numpy(), cmap="viridis_r", aspect="auto", vmin=1, vmax=22)
    for i in range(len(rk)):
        for j in range(6):
            v = rk.iloc[i, j]
            axe.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=4.4,
                     color="white" if v > 14 else "#111111")
    axe.set_xticks(range(6))
    axe.set_xticklabels(["Zhu", "GSE78840", "GSE275067", "GSE271896", "CIMA", "SoundLife"], rotation=35, ha="right", fontsize=4.9)
    axe.set_yticks(range(len(rk)))
    axe.set_yticklabels(rk.index, fontsize=4.6)
    axe.tick_params(length=0)
    for s_ in axe.spines.values():
        s_.set_visible(False)
    axe.set_title("e  Target rank under each source (mean rank, 1 = top)", loc="left", fontsize=7.0, fontweight="bold")
    cb = fig.colorbar(im, ax=axe, fraction=0.035, pad=0.02, shrink=0.85)
    cb.ax.tick_params(labelsize=4.4, width=0.3)
    cb.outline.set_visible(False)
    cb.set_label("mean rank", fontsize=4.8)

    # ---------------- f: GSE78840 construction audit ---------------------------
    axf = fig.add_subplot(gs[2, 1])
    sh = ga["split_half"]
    var = ga["variants"]
    items = [("full signature\n(baseline)", ga["baseline"]["cross_rho_with_zhu"], OK["blue"]),
             ("age + gender", var["age_gender_only"]["cross_rho_with_zhu"], OK["sky"]),
             ("age + gender\n+ chip", var["age_gender_chip"]["cross_rho_with_zhu"], OK["sky"]),
             ("age + gender\n+ section", var["age_gender_section"]["cross_rho_with_zhu"], OK["sky"]),
             ("trim top 5%\nleverage", var["trim_leverage_top5"]["cross_rho_with_zhu"], OK["sky"])]
    yy = np.arange(len(items))[::-1]
    for k, (lab, v, col) in enumerate(items):
        axf.barh(yy[k], v, height=0.62, color=col, alpha=0.9)
        axf.text(v + 0.015, yy[k], f"{v:.2f}", va="center", fontsize=5.0)
    # split-half band
    q = sh["cross_rho_zhu_vs_half_q"]
    axf.barh(-1, sh["cross_rho_zhu_vs_half_mean"], height=0.62, color=OK["grey"], alpha=0.9)
    axf.errorbar(sh["cross_rho_zhu_vs_half_mean"], -1,
                 xerr=[[sh["cross_rho_zhu_vs_half_mean"] - q[0]], [q[2] - sh["cross_rho_zhu_vs_half_mean"]]],
                 fmt="none", ecolor=OK["dark"], elinewidth=0.6, capsize=1.5)
    axf.barh(-2, sh["spearman_between_halves_mean"], height=0.62, color="#BBBBBB", alpha=0.9)
    axf.text(sh["spearman_between_halves_mean"] + 0.015, -2,
             f"{sh['spearman_between_halves_mean']:.2f} (half vs half)", va="center", fontsize=4.8)
    axf.set_yticks(list(yy) + [-1, -2])
    axf.set_yticklabels([it[0] for it in items] + ["half signature\nvs Zhu", "half vs half\n(weight ρ)"], fontsize=4.8)
    axf.axvline(0, color=OK["dark"], lw=0.4)
    axf.set_xlim(-0.05, 0.62)
    axf.set_xlabel("cross-donor Spearman (Zhu vs GSE78840 variant)")
    axf.set_title("f  GSE78840 signature construction audit", loc="left", fontsize=7.0, fontweight="bold")
    axf.text(0.985, 0.02, "n = 200 donors; 100/100 splits (30 draws)", transform=axf.transAxes,
             ha="right", va="bottom", fontsize=4.6, color=OK["grey"])

    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2_stability.png", bbox_inches="tight")
    fig.savefig(FIG / "fig2_stability.pdf", bbox_inches="tight")
    print("saved", FIG / "fig2_stability.png")
    print("LODO2", lodo2, "LTO2", [round(x, 3) for x in lto2])
    print("LODO6", [round(x, 4) for x in lodo6], "LTO6", [round(x, 4) for x in lto6])


if __name__ == "__main__":
    main()
