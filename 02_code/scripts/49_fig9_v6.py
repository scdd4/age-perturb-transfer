"""Figure 9 — v6: method alignment (exact scMAGeCK capsule + guide-level deconvolution on Jurkat),
larger independent age cohort (GSE179609), and single-target orthogonal perturbation checks.

Panels
  a  Jurkat untreated: cross-source mean (raw / module) for v5 ridge, exact scMAGeCK capsule (capped Y, NegCtrl
     column of ones penalised, lambda=0.01), ablation (unpenalised baseline) and guide-level ridge (lambda=1),
     with gene-strata permutation null (capsule / guide-level) and guide / channel split-half reproducibility
  b  same for Jurkat activated
  c  named targets (Jurkat untreated & activated): guide-level consensus z and scMAGeCK capsule z
  d  GSE179609 (larger independent cohort, sorted CD4 subsets) age coefficient vs six signatures + Th2/Th1 ref:
     unadjusted old-young, adjusted age10 (sex + batch + location), UPenn-only, gene-level Spearman (Naive subset)
  e  GSE179609 all three subsets, adjusted age10 coefficient vs six signatures
  f  GSE179609 as 7th source on the Zhu screen (full genome) and on the 22-target panel: module-projected
     cross-source mean with 6 vs 7 sources (3 conditions x 3 subsets)
  g  single-target checks: GSE218986 BATF3-OE (CD8), GSE174809 BATF-KD (Th17, 24h/72h) and Arce S7 activation
     scores vs six signatures (and Th2/Th1 refs); vs Zhu screen consensus (inset text)
  h  Arce S7 activation scores (4 states, 28 targets) vs Zhu-screen consensus: Spearman per state (all |rho|<=0.22)
  i  GSE278572 primary human CD4 Perturb-CITE-seq (Arce et al.; 28 targets x 2 guides, 4 states): cross-source mean
     Spearman (raw / module) with gene-permutation null (black bars), on-target knockdown and guide 1 vs guide 2 reproducibility
  j  GSE278572: module-projected cross-source mean (raw in parentheses, gene-perm p) across the four states

Reads 04_results/tables/screen_v6.json (+ screen_v4.json for the GSE218985 panel row).
Writes 04_results/figures/fig9_v6.png/.pdf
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
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
SHORT = ["Zhu", "78840", "275067", "271896", "CIMA", "SoundL"]
SUBS = ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]
SUBL = {"CD4_BulkNaive": "Naive", "CD4_BulkNonNaive": "NonNaive", "CD4_Treg": "Treg"}
MODELS = [("v5_ridge_lam1_uncapped", "v5 ridge\n(uncapped)", OK["grey"]),
          ("scmageck_capsule", "scMAGeCK exact\n(capped, lam .01)", OK["blue"]),
          ("guide_level_lam1", "guide-level\nridge (lam 1)", OK["green"])]


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 6.6,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_methods(ax, J, cn, tag, ylab=True):
    r = J[cn]
    ms = r["models"]
    x = np.arange(len(MODELS)); w = 0.36
    for mi, (mk, ml, col) in enumerate(MODELS):
        m = ms[mk]
        ax.bar(mi - w / 2, m["mean"], w * 0.92, color=OK["grey"], alpha=0.55 if mi else 0.8, label="raw" if mi == 0 else None)
        ax.bar(mi + w / 2, m["mod_mean"], w * 0.92, color=col, label="module-projected" if mi == 0 else None)
        ax.text(mi - w / 2, m["mean"] + 0.03, f"{m['mean']:.3f}", ha="center", fontsize=4.4)
        ax.text(mi + w / 2, m["mod_mean"] + 0.03, f"{m['mod_mean']:.3f}", ha="center", fontsize=4.4)
        ax.errorbar(mi - w / 2, m["mean"], yerr=[[m["mean"] - m["boot_ci_raw"][0]], [m["boot_ci_raw"][1] - m["mean"]]],
                    fmt="none", ecolor="#333333", elinewidth=0.5, capsize=1.2, capthick=0.5)
        ax.errorbar(mi + w / 2, m["mod_mean"], yerr=[[m["mod_mean"] - m["boot_ci_mod"][0]], [m["boot_ci_mod"][1] - m["mod_mean"]]],
                    fmt="none", ecolor="#333333", elinewidth=0.5, capsize=1.2, capthick=0.5)
    # nulls + split-half as text block
    ns = ms["scmageck_capsule"].get("null_genestrata"); ng = ms["guide_level_lam1"].get("null_genestrata")
    ntl = ms["guide_level_lam1"].get("null_targetlabel")
    gs = r["guide_split_half"]; cs = r["channel_split_half"]
    txt = (f"gene-strata null: capsule {ns['mean']:.3f} (p={ns['p']:.3f}), guide {ng['mean']:.3f} (p={ng['p']:.3f}); "
           f"target-label null p={ntl['p']:.3f}\n"
           f"split-half mean: guide raw {gs['raw_mean']:.3f} / mod {gs['mod_mean']:.3f}; "
           f"channel raw {cs['raw_mean']:.3f} / mod {cs['mod_mean']:.3f}\n"
           f"corr vs v5 ridge: capsule {r['corr_vs_v5']['scmageck_capsule']['raw']:.3f}, "
           f"guide {r['corr_vs_v5']['guide_level_lam1']['raw']:.3f};  on-target median "
           f"{ms['scmageck_capsule']['ontarget_target']['median']:.4f} (capsule), "
           f"{r['guide_ontarget']['median']:.4f} (guide)")
    ax.text(-0.42, -0.80, txt, fontsize=3.9, ha="left", va="top", color="#444444")
    ax.axhline(0, color="#888888", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels([m[1] for m in MODELS], fontsize=4.9)
    ax.set_ylim(-1.12, 1.02)
    if ylab:
        ax.set_ylabel("cross-source mean Spearman\n(raw / module-projected)")
    ax.legend(fontsize=4.3, frameon=False, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.0, bbox_to_anchor=(0.0, 1.03))
    ax.set_title(tag, fontsize=6.2, pad=3)


def main():
    style()
    v6 = json.loads((TAB / "screen_v6.json").read_text(encoding="utf-8"))
    v4 = json.loads((TAB / "screen_v4.json").read_text(encoding="utf-8"))
    J = v6["jurkat_v6"]
    AN = v6["anchor_gse179609"]
    ST = v6["single_target"]

    fig = plt.figure(figsize=(7.2, 14.2))
    gs = fig.add_gridspec(5, 2, hspace=0.80, wspace=0.34, left=0.085, right=0.96, top=0.968, bottom=0.035, height_ratios=[1.0, 1.0, 1.0, 1.0, 1.05])

    # ---- a, b: method alignment ----
    axa = fig.add_subplot(gs[0, 0]); panel_methods(axa, J, "untreated", "a  Jurkat untreated: method alignment (5,083 targets)")
    axb = fig.add_subplot(gs[0, 1]); panel_methods(axb, J, "activated", "b  Jurkat activated: method alignment", ylab=False)

    # ---- c: named targets ----
    axc = fig.add_subplot(gs[1, 0])
    names = list(J["untreated"]["named_guide_level"].keys())
    x = np.arange(len(names)); w = 0.2
    series = [("untreated", "guide_level", OK["blue"], "guide-level U"),
              ("activated", "guide_level", OK["sky"], "guide-level A"),
              ("untreated", "scm", OK["dark"], "scMAGeCK U"),
              ("activated", "scm", OK["grey"], "scMAGeCK A")]
    for si, (cn, mk, col, lab) in enumerate(series):
        key = "named_guide_level" if mk == "guide_level" else "named_scm"
        vals = [J[cn][key][g]["z"] for g in names]
        axc.bar(x + (si - 1.5) * w, vals, w * 0.9, color=col, label=lab, alpha=0.75 if mk == "guide_level" else 0.55)
    axc.axhline(0, color="#888888", lw=0.5)
    axc.set_xticks(x); axc.set_xticklabels(names, fontsize=5.0, rotation=30, ha="right")
    axc.set_ylabel("consensus z of named target\n(age-program score)")
    axc.set_ylim(-1.15, 1.25)
    axc.legend(fontsize=4.1, frameon=False, loc="lower center", ncol=4, columnspacing=0.5, handlelength=0.8, bbox_to_anchor=(0.5, 1.0))
    axc.set_title("Named targets: model-to-model agreement", fontsize=6.2, pad=12)
    axc.text(-0.55, -1.02, "DNMT1 module z: guide-level -1.84 (U) / -0.78 (A); capsule -3.00 / -0.51. BATF +1.00 (U) / -0.54 (A) guide-level.",
             fontsize=3.8, color="#555555")

    # ---- d: GSE179609 Naive, four coefficient variants ----
    axd = fig.add_subplot(gs[1, 1])
    c = AN["CD4_BulkNaive"]["corr_vs_signatures"]
    sig = AGE6 + ["Th2Th1_Ota"]
    sl = SHORT + ["Th2/Th1"]
    x = np.arange(len(sig)); w = 0.2
    variants = [("old_minus_young", "old - young", OK["grey"]),
                ("age10_adj", "age10 adj (sex+batch+loc)", OK["blue"]),
                ("old_minus_young_UPenn_only", "UPenn only", OK["green"]),
                ("gene_age_spearman", "gene-level Spearman", OK["orange"])]
    for vi, (vk, vl, col) in enumerate(variants):
        vals = [c[vk][k] for k in sig]
        axd.bar(x + (vi - 1.5) * w, vals, w * 0.9, color=col, label=vl)
    axd.axhline(0, color="#888888", lw=0.5)
    axd.set_xticks(x); axd.set_xticklabels(sl, fontsize=4.9, rotation=30, ha="right")
    axd.set_ylim(-0.20, 0.47)
    axd.set_ylabel("Spearman(GSE179609 age coefficient, signature)")
    axd.legend(fontsize=3.9, frameon=False, loc="lower center", ncol=2, columnspacing=0.6, handlelength=0.9, bbox_to_anchor=(0.5, 1.0))
    axd.set_title("GSE179609 Naive (9 Y vs 8 O): four age models", fontsize=6.2, pad=15)
    axd.text(-0.55, -0.175, "age10 adj vs anchor coef: |rho|<=0.044 (p>0.10); vs screen cons6: -0.027 / -0.017 / -0.016 (p>0.05)",
             fontsize=3.7, color="#555555")

    # ---- e: all subsets, adjusted age10 ----
    axe = fig.add_subplot(gs[2, 0])
    x = np.arange(len(sig)); w = 0.26
    for si, sub in enumerate(SUBS):
        vals = [AN[sub]["corr_vs_signatures"]["age10_adj"][k] for k in sig]
        axe.bar(x + (si - 1) * w, vals, w * 0.9, color=[OK["blue"], OK["green"], OK["orange"]][si],
                label=f"{SUBL[sub]} ({AN[sub]['n_young']}Y vs {AN[sub]['n_old']}O)")
    axe.axhline(0, color="#888888", lw=0.5)
    axe.set_xticks(x); axe.set_xticklabels(sl, fontsize=4.9, rotation=30, ha="right")
    axe.set_ylim(-0.12, 0.50)
    axe.set_ylabel("Spearman(adjusted age10 coefficient, signature)")
    axe.legend(fontsize=4.1, frameon=False, loc="upper left", ncol=1, handlelength=0.9)
    axe.set_title("GSE179609: adjusted age alignment across subsets", fontsize=6.2, pad=3)
    axe.text(-0.55, -0.105, "Naive/NonNaive/Treg vs Zhu screen cons6: |rho|<=0.027 (p>0.05); markers KLRG1 age10 adj +0.31/+0.29/+0.21",
             fontsize=3.7, color="#555555")

    # ---- f: GSE179609 as 7th source ----
    axf = fig.add_subplot(gs[2, 1])
    x = np.arange(9); w = 0.38
    labels = []; m6 = []; m7 = []; p6 = []; p7 = []
    for sub in SUBS:
        for cnd in CONDS:
            e = AN["as_extra_source_screen"][sub][cnd]
            labels.append(f"{SUBL[sub]}\n{cnd}")
            m6.append(e["mod_mean_6"]); m7.append(e["mod_mean_7"])
            p6.append(e["panel22_mod_mean_6"]); p7.append(e["panel22_mod_mean_7"])
    axf.bar(x - w / 2, m6, w * 0.92, color=OK["grey"], alpha=0.7, label="6 sources")
    axf.bar(x + w / 2, m7, w * 0.92, color=OK["blue"], label="7 (+GSE179609)")
    axf.plot(x, p6, "o", ms=2.6, color=OK["dark"], label="panel22, 6")
    axf.plot(x, p7, "o", ms=2.6, mfc="white", mec=OK["dark"], label="panel22, 7")
    for i in range(9):
        axf.text(i + w / 2, m7[i] + 0.012, f"{m7[i]:.2f}", ha="center", fontsize=3.8)
    axf.set_xticks(x); axf.set_xticklabels(labels, fontsize=3.9)
    axf.set_ylim(0, 0.95); axf.axhline(0, color="#888888", lw=0.5)
    axf.set_ylabel("module-projected cross-source mean\n(Zhu screen; dots = 22-target panel)")
    axf.legend(fontsize=4.0, frameon=False, loc="upper right", ncol=2, columnspacing=0.5, handlelength=0.9, bbox_to_anchor=(1.02, 1.04))
    axf.set_title("GSE179609 as 7th source: Naive/NonNaive up, Treg down", fontsize=6.2, pad=3)

    # ---- g: single-target checks vs signatures ----
    axg = fig.add_subplot(gs[3, 0])
    oe = ST["GSE218986_BATF3_OE"]; kd24 = ST["GSE174809_BATF_KD"]["24h"]; kd72 = ST["GSE174809_BATF_KD"]["72h"]
    x = np.arange(len(sig)); w = 0.2
    for gi, (vals, lab, col) in enumerate([
            ([oe["vs_signatures"][k] for k in sig], "GSE218986 BATF3-OE (CD8)", OK["purple"]),
            ([kd24["vs_signatures"][k] for k in sig], "GSE174809 BATF-KD 24h (Th17)", OK["red"]),
            ([kd72["vs_signatures"][k] for k in sig], "GSE174809 BATF-KD 72h (Th17)", OK["orange"])]):
        axg.bar(x + (gi - 1) * w, vals, w * 0.9, color=col, label=lab)
    axg.axhline(0, color="#888888", lw=0.5)
    axg.set_xticks(x); axg.set_xticklabels(sl, fontsize=4.9, rotation=30, ha="right")
    axg.set_ylim(-0.16, 0.24)
    axg.set_ylabel("Spearman(perturbation response, signature)")
    axg.legend(fontsize=4.0, frameon=False, loc="lower center", ncol=1, columnspacing=0.6, handlelength=0.9, bbox_to_anchor=(0.5, 1.0))
    axg.set_title("Single-target orthogonal perturbations: no alignment", fontsize=6.2, pad=30)
    axg.text(-0.55, -0.115, f"vs Zhu screen consensus: BATF3-OE 0.013/-0.006/0.000; BATF-KD 24h 0.000/-0.001/-0.006; 72h -0.011/-0.004/-0.029\n"
             f"self log2FC: BATF3 +2.55 (1,138 DE genes p<0.05); BATF -1.07 (24h, 954 DE) / -0.47 (72h, 471 DE)",
             fontsize=3.6, color="#555555", va="top")

    # ---- h: Arce S7 activation scores vs Zhu consensus ----
    axh = fig.add_subplot(gs[3, 1])
    s7 = ST["Arce_S7_activation"]
    states = s7["states"]
    cnds = CONDS
    mm = np.full((len(cnds), len(states)), np.nan)
    pp = np.full_like(mm, np.nan)
    for i, cnd in enumerate(cnds):
        for j, st in enumerate(states):
            mm[i, j] = s7["vs_screen"][cnd]["per_state"][st]["rho"]
            pp[i, j] = s7["vs_screen"][cnd]["per_state"][st]["p"]
    im = axh.imshow(mm, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
    for i in range(len(cnds)):
        for j in range(len(states)):
            axh.text(j, i, f"{mm[i, j]:.2f}\np={pp[i, j]:.2f}", ha="center", va="center", fontsize=4.2)
    axh.set_xticks(range(len(states))); axh.set_xticklabels([s.replace("-", "\n") for s in states], fontsize=4.4)
    axh.set_yticks(range(len(cnds))); axh.set_yticklabels(cnds, fontsize=5.0)
    axh.tick_params(length=0)
    for sp in axh.spines.values():
        sp.set_visible(False)
    axh.set_title("Arce S7 activation scores (28 targets) vs Zhu consensus", fontsize=6.0, pad=3)
    cb = fig.colorbar(im, ax=axh, fraction=0.035, pad=0.02, ticks=[-0.4, 0, 0.4])
    cb.ax.tick_params(labelsize=4.5)
    axh.text(-0.55, 3.75, "Arce S1 gene_summary identical to GSE276097 S1 (already in v4) -> deduplicated, not an extra dataset",
             fontsize=3.6, color="#555555", va="top")

    # ---- i, j: GSE278572 primary CD4 Perturb-CITE-seq ----
    PR = v6.get("primary_cd4_gse278572")
    if PR:
        ST4 = ["Resting-Teff", "Resting-Treg", "Stimulated-Teff", "Stimulated-Treg"]
        SL4 = ["Rest-Teff", "Rest-Treg", "Stim-Teff", "Stim-Treg"]
        axi = fig.add_subplot(gs[4, 0])
        x = np.arange(4); w = 0.36
        raw = [PR[st]["raw_mean"] for st in ST4]; md = [PR[st]["mod_mean"] for st in ST4]
        axi.bar(x - w / 2, raw, w * 0.92, color=OK["grey"], label="raw")
        axi.bar(x + w / 2, md, w * 0.92, color=OK["blue"], label="module-projected")
        for i, st in enumerate(ST4):
            nr = PR[st]["null_gene_perm"]["raw_mean"]; nm = PR[st]["null_gene_perm"]["mod_mean"]
            axi.plot([i - w / 2 - 0.13, i - w / 2 + 0.13], [nr, nr], color=OK["dark"], lw=0.9)
            axi.plot([i + w / 2 - 0.13, i + w / 2 + 0.13], [nm, nm], color=OK["dark"], lw=0.9)
            axi.text(i - w / 2, raw[i] + 0.03, f"{raw[i]:.2f}", ha="center", fontsize=4.2)
            axi.text(i + w / 2, md[i] + 0.03, f"{md[i]:.2f}", ha="center", fontsize=4.2)
        axi.axhline(0, color="#888888", lw=0.5)
        axi.set_xticks(x); axi.set_xticklabels(SL4, fontsize=5.0)
        axi.set_ylim(-0.30, 1.02)
        axi.set_ylabel("cross-source mean Spearman\n(raw / module-projected)")
        axi.legend(fontsize=4.2, frameon=False, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.0)
        axi.set_title("i  GSE278572 primary CD4 Perturb-CITE-seq (28 targets; black = gene-perm null)", fontsize=5.7, pad=3)
        on = [PR[st]["ontarget"]["median"] for st in ST4]; fr = [PR[st]["ontarget"]["frac_negative"] for st in ST4]
        gp = [PR[st]["guide_repro"]["raw_mean"] for st in ST4]; gpm = [PR[st]["guide_repro"]["mod_mean"] for st in ST4]
        pv = [PR[st]["null_gene_perm"]["raw_p"] for st in ST4]; pvm = [PR[st]["null_gene_perm"]["mod_p"] for st in ST4]
        axi.text(-0.45, -0.13, "on-target median: " + " / ".join(f"{v:.2f}" for v in on) + f"  (negative frac {fr[0]:.2f}-{fr[-1]:.2f})" + "\n"
                 + "guide1-vs-guide2 mean: raw " + "/".join(f"{v:.2f}" for v in gp) + "; mod " + "/".join(f"{v:.2f}" for v in gpm) + "\n"
                 + "gene-perm p raw: " + "/".join(f"{v:.3f}" for v in pv) + "; mod: " + "/".join(f"{v:.3f}" for v in pvm),
                 fontsize=3.5, color="#555555", va="top")
        axj = fig.add_subplot(gs[4, 1])
        mm2 = np.array([[PR[st]["mod_mean"] for st in ST4]]); nn = np.array([[PR[st]["raw_mean"] for st in ST4]])
        im2 = axj.imshow(mm2, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        for j in range(4):
            pm = PR[ST4[j]]["null_gene_perm"]["mod_p"]
            axj.text(j, 0, f"{mm2[0, j]:.2f} (raw {nn[0, j]:.2f})\np={pm:.3f}", ha="center", va="center", fontsize=4.2)
        axj.set_xticks(range(4)); axj.set_xticklabels(SL4, fontsize=5.0); axj.set_yticks([])
        axj.tick_params(length=0)
        for sp in axj.spines.values():
            sp.set_visible(False)
        axj.set_title("j  GSE278572 module-projected cross-source mean (raw), gene-perm p", fontsize=5.7, pad=3)
        cb2 = fig.colorbar(im2, ax=axj, fraction=0.035, pad=0.02, ticks=[0, 0.5, 1.0])
        cb2.ax.tick_params(labelsize=4.5)
        axj.text(-0.55, 1.35, "resting: Zhu vs others raw -0.69..+0.69 (cluster split); stimulated Treg raw 0.46 (CI 0.30-0.60); mod 0.60-0.79" + "\n"
                 + "vs Zhu screen cons (24 shared): -0.16..+0.41; vs Arce S7: -0.80..+0.45; module repair holds; small panel (28 targets)",
                 fontsize=3.5, color="#555555", va="top")

    fig.savefig(FIG / "fig9_v6.png")
    fig.savefig(FIG / "fig9_v6.pdf")
    plt.close(fig)
    print("wrote", FIG / "fig9_v6.png")


if __name__ == "__main__":
    main()
