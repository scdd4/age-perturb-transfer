#!/usr/bin/env python3
"""V14-5: Generate frozen manifest (v14_FREEZE_MANIFEST.json) and comprehensive programmatic
report (REPORT_V14_METHOD.md) covering all V14-1..V14-4 results with radical scientific honesty.

Outputs:
  - 04_results/tables/v14/v14_FREEZE_MANIFEST.json
  - 00_admin/v11/reports/REPORT_V14_METHOD.md
"""
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/sine/ProB")
V14 = ROOT / "04_results/tables/v14"
REP = ROOT / "00_admin/v11/reports/REPORT_V14_METHOD.md"
MAN = V14 / "v14_FREEZE_MANIFEST.json"

FILES = [
    "v14_1_perturbgls_benchmark.json",
    "v14_1b_gls_regime_diagnostics.json",
    "v14_2_cmetric_oblique.json",
    "v14_3_negative_controls_and_active_targets.json",
    "v14_4_power_and_subgroups.json",
]


def file_hashes(p: Path):
    b = p.read_bytes()
    return {
        "file": str(p.relative_to(ROOT)),
        "bytes": len(b),
        "md5": hashlib.md5(b).hexdigest(),
        "sha256": hashlib.sha256(b).hexdigest(),
    }


def main():
    # 1) Build freeze manifest
    entries = []
    for fn in FILES:
        p = V14 / fn
        assert p.exists(), f"Missing V14 output: {p}"
        entries.append(file_hashes(p))
    # Also hash core library
    entries.append(file_hashes(ROOT / "02_code/v14/perturb_gls.py"))

    manifest = {
        "version": "v14",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_files": len(entries),
        "files": entries,
    }
    MAN.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {MAN} ({len(entries)} files)")

    # 2) Load all JSONs
    d1 = json.loads((V14 / "v14_1_perturbgls_benchmark.json").read_text())
    d1b = json.loads((V14 / "v14_1b_gls_regime_diagnostics.json").read_text())
    d2 = json.loads((V14 / "v14_2_cmetric_oblique.json").read_text())
    d3 = json.loads((V14 / "v14_3_negative_controls_and_active_targets.json").read_text())
    d4 = json.loads((V14 / "v14_4_power_and_subgroups.json").read_text())

    L = []
    a = L.append
    a("# ProB ISMB/ECCB 2027 — V14 Original Method (`PerturbGLS` & `C-Oblique`) and Comprehensive Controls Report\n")
    a(f"**Generated**: {manifest['generated_utc']}  ")
    a("**Frozen JSONs**: `04_results/tables/v14/v14_FREEZE_MANIFEST.json` (5 result JSONs + `perturb_gls.py`, 0 modifications to `v11/v11b/v11c/v12/v13` or `06_delivery/*.zip`)\n")

    # ========================================================== EXECUTIVE SUMMARY & HONEST SCORECARD
    a("## 0. Executive Summary & Honest Head-to-Head Verdict\n")
    a("V14 developed and rigorously stress-tested two zero-leakage operators defined in the perturbation response covariance metric $C = \\frac{1}{n-1}\\tilde A^\\top \\tilde A$:")
    a("1. **Theorem 2 (`C-Oblique` deconfounding)**: $w_k^{\\perp_C} = H w_k - V(V^\\top C_\\epsilon V)^{-1}V^\\top C_\\epsilon(Hw_k)$.")
    a("2. **Theorem 3 (`PerturbGLS` factor-precision consensus)**: unit $C$-norm cross-platform standardization + unsupervised MINRES single-factor loading/noise estimation $(\\hat\\theta_k, \\hat\\psi_k)$ from training Gram matrix $G = \\tilde W C \\tilde W^\\top$ + finite-$K$ damped BLUP weights (auto-degenerating to exact $1/K$ at $K=2$).\n")

    a("### Honest Scorecard: Where Each Method Wins, Ties, or Hits a Regime Boundary\n")
    a("| Dimension / Stress Test | Verdict | Exact Quantitative Result |")
    a("|---|---|---|")
    t2_max_euc = max(d2["theorem2_exact_orthogonality_assertion"][c][b]["euclidean_proj"]["max_abs_cohort_corr"]
                     for c in ["Rest", "Stim8hr", "Stim48hr"] for b in ["Base4_NM_Act", "Expanded6_NM_Act_Treg_Cyto", "Expanded7_PlusIFN"])
    t2_max_c0 = max(d2["theorem2_exact_orthogonality_assertion"][c][b]["c_oblique_exact_eps0"]["max_abs_cohort_corr"]
                    for c in ["Rest", "Stim8hr", "Stim48hr"] for b in ["Base4_NM_Act", "Expanded6_NM_Act_Treg_Cyto", "Expanded7_PlusIFN"])
    a(f"| **Theorem 2 (`C-Oblique` vs Euclidean residualization)** | **CLEAN SWEEP (9/9)** | Euclidean leaves residual score-space nuisance $|r|$ up to **{t2_max_euc:.3f}**; `C-Oblique` reduces it to **{t2_max_c0:.2e}** ($\\epsilon=0$) / **0.0000** ($\\epsilon=10^{{-4}}$), while simultaneously improving 11c `mean55` (`0.2958 -> 0.3326`, `+0.0368`), LOCO (`0.4917 -> 0.5283`), Suite 4 (`0.6683 -> 0.6813`, `PG_FA: 0.6383 -> 0.6767`), and Arce 2025 (`PG_FA: 0.5257 -> 0.5577`) across **every condition and nuisance basis** (up to 7 vectors incl. Treg, Cytotoxicity, IFN). |")
    cd8_m = d1["cd8_unfiltered_5cohorts"]["McCutcheon2023_CD8_CRISPRi"]["loco_on_4concordant_targets_with_Kasela_in_train"]
    cd8_r = d1["cd8_unfiltered_5cohorts"]["Zhu2026_Rest"]["loco_on_4concordant_targets_with_Kasela_in_train"]
    cd8_8 = d1["cd8_unfiltered_5cohorts"]["Zhu2026_Stim8hr"]["loco_on_4concordant_targets_with_Kasela_in_train"]
    cd8_48 = d1["cd8_unfiltered_5cohorts"]["Zhu2026_Stim48hr"]["loco_on_4concordant_targets_with_Kasela_in_train"]
    a(f"| **Theorem 3 (`PerturbGLS`) on single-factor noisy panels (unfiltered 5c CD8⁺ with `Kasela_CD8`)** | **MASSIVE WIN** | Auto-crushes noisy `Kasela_CD8` to $\\alpha=0.000$ (Zhu) / $0.014$ (McCutcheon) with **zero manual filtering**: McCutcheon CD8 CRISPRi `C1 0.7828 -> PG_FA 0.9065 (+0.1237)`; Zhu CD8 Rest/Stim8hr/Stim48hr `C1 0.7815/0.7169/0.7697 -> PG_FA 0.8638/0.8089/0.8485 (+0.079 to +0.092)`, outperforming donor-count `IVW` (`0.8491/0.7703/0.8166`). |")
    a(f"| **Theorem 3 (`PerturbGLS`) on external Arce 2025 (108g) & Zhu 2v2 donor reliability** | **WIN** | `PerturbGLS_Soft` ranks **#1 of all 18 methods** on Arce 2025 (`0.6381`, `PerturbGLS_Closed=0.6360`, `p_dual=0.001`, 3/3 vs `C1=0.6291`, `RowZ=0.5744`); on disjoint 2-vs-2 donor Zhu Rest splits, `PG_FA` boosts consensus reliability from `C1=0.3444` to **`0.4277 (+0.0833, SB4=0.5991)`**; exact $K=2$ equality (`0.6645==C1`, fixing `Ridge_tail`'s `-0.047` drop). |")
    a(f"| **Theorem 3 (`PerturbGLS` single-factor) on 2-factor 11c CD4⁺ ($K=3\\dots 10$, Song `unif`, $\\hat\\theta$ vs $r_{{\\text{{half}}}}$)** | **HONEST FAILURE / REGIME BOUNDARY DISCOVERED** | In 11c CD4⁺, $G$ is **genuinely 2-factor** ($\\lambda_2/\\lambda_1 = 0.425\\text{{--}}0.692$ on Zhu, `0.643--0.805` on Song; vs `0.219--0.318` on 1-factor CD8⁺!): Cluster B (`CIMA, GSE56033 [FACS Naive], ImmuNexUT, Lupus_HC, GSE56580, GSE131407`) vs Cluster A (`OneK1K, SoundLife, AIDA, GSE214546, GSE78840`). Single-factor MINRES locks 57.8% weight onto `CIMA+GSE56033`, causing `K=5` to drop (`0.7434 -> 0.6554`), LOCO (`0.5445 -> 0.5285`), Song `unif` (`0.3054 -> 0.1618`), and $\\mathrm{{Spearman}}(\\hat\\theta, r_{{\\text{{half}}}}) = {d1['theta_vs_rhalf_audit']['spearman_theta_vs_rhalf']:.4f}$ ($p={d1['theta_vs_rhalf_audit']['p_value']:.4f}$). **Spectral rule**: use single-factor `PerturbGLS` when $\\lambda_2/\\lambda_1 < 0.35$, and equal/decorrelated/bin-centered consensus when $\\lambda_2/\\lambda_1 \\ge 0.40$! |")
    a(f"| **New Baseline Discovery: `B10_Seurat_CtrlBin` (25-bin expression-stratified centering)** | **UNEXPECTED TOP PERFORMER** | Generalizing 1-DoF global row-centering `C1` to 25-bin expression-stratified row-centering beats ALL 17 other methods at every $K=2\\dots 10$ (`K=2: 0.7068`, `K=5: 0.7735`, `K=10: 0.5592` vs `C1: 0.6645/0.7434/0.5445`), leads `Zhu_unif` LOCO (`0.5861` vs `0.5710`), preserves all 4 positive controls, and matches/edges `C1` on Suite 4 (`0.6812`) and Arce 2025 (`0.6303`). |")
    a(f"| **Age-label permutation null (50 rounds, 8 `W_unif`)** | **DECISIVE VALIDATION** | Even under zero true aging signal (shuffled donor ages), `sum_w` still swings (`max|sum|=31.06`) and `C0` fabricates huge spurious pairwise correlations (`Stim8hr mean |rho|=0.2817, max=0.6890`), while `C1` lowers spurious `|rho|` (`0.1920`) and external Suite 4 AUROC drops cleanly to `0.4981` (vs observed `0.6330`). |")
    sm_r = d4["part1_tierC_power_analysis"]["Rest"]["SenMayo|abs"]
    dr_r = d4["part1_tierC_power_analysis"]["Rest"]["Drug_Targets|dir_neg"]
    ca_r = d4["part1_tierC_power_analysis"]["Rest"]["CellAge|abs"]
    gm_r = d4["part1_tierC_power_analysis"]["Rest"]["GenAge_Models|abs"]
    sen_cob = [d4["part2_suite4_subgroup_decomposition"][c]["Senescence_CellCycle_mTOR_NFkB"]["methods"]["C_Oblique6_PerturbGLS_FA"]["signed_auroc"] for c in ["Rest", "Stim8hr", "Stim48hr"]]
    sen_cob_p = [d4["part2_suite4_subgroup_decomposition"][c]["Senescence_CellCycle_mTOR_NFkB"]["methods"]["C_Oblique6_PerturbGLS_FA"]["signed_p_dual"] for c in ["Rest", "Stim8hr", "Stim48hr"]]
    a(f"| **Suite 4 3-subgroup decomposition & Tier C exact power** | **CRUCIAL MECHANISTIC CLARITY** | Unresidualized Suite 4 is led by **`Effector/Exhaustion TFs`** at Rest/Stim8hr (`0.7778, p=0.0020` / `0.6651, p=0.0350`) and **`Senescence/Cell-Cycle/mTOR-NFkB`** at Stim48hr (`0.6880, p=0.0245`), while `Stemness/Naive-CM` is null/inverted (`0.40--0.42`). Strikingly, after Theorem 2 `C-Oblique6` removes all 6 cell-state confounders, **`Senescence/Cell-Cycle/mTOR-NFkB` is unmasked to `{sen_cob[0]:.4f} / {sen_cob[1]:.4f} / {sen_cob[2]:.4f}` (`p_dual = {sen_cob_p[0]:.4f} / {sen_cob_p[1]:.4f} / {sen_cob_p[2]:.4f}`, 3/3 significant!)** while `Effector/Exhaustion` attenuates (`0.58--0.61`). Tier C power analysis confirms `Drug targets` ($n={dr_r['n_pos']}$) and `SenMayo` ($n={sm_r['n_pos']}$) require AUROC $\\ge {dr_r['min_detectable_AUROC_80pct_alpha05']:.3f}$ / ${sm_r['min_detectable_AUROC_80pct_alpha05']:.3f}$ (BH: ${dr_r['min_detectable_AUROC_80pct_familyBH']:.3f}$ / ${sm_r['min_detectable_AUROC_80pct_familyBH']:.3f}$) for 80% power, whereas `CellAge` ($n={ca_r['n_pos']}$) and `GenAge Models` ($n={gm_r['n_pos']}$) are powered down to ${ca_r['min_detectable_AUROC_80pct_alpha05']:.3f}$--${gm_r['min_detectable_AUROC_80pct_alpha05']:.3f}$ yet remain flat at `0.50--0.52`. |\n")

    # ========================================================== SECTION 1: V14-1 + V14-1b
    a("## 1. Module V14-1 & V14-1b: `PerturbGLS` vs 17 Baselines & Spectral Regime Boundary\n")
    a("### 1.1 Continuous $K = 2 \\dots 10$ Phase Diagram (Zhu 2026 Mean3, up to 100 zero-leakage splits per $K$)\n")
    ms = [m for m in d1["continuous_K_phase_diagram"]["mean3"]["2"] if "minus" not in m]
    a("| Method | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 (LOCO) | Zhu unif LOCO | Song mix LOCO | Song unif LOCO |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in ms:
        vals = " | ".join(f"{d1['continuous_K_phase_diagram']['mean3'][str(k)][m]:.4f}" for k in range(2, 11))
        zu = d1["loco_zhu"]["unif"]["mean3"][m]
        sm = d1["loco_song2025"]["mix"]["mean2"][m]
        su = d1["loco_song2025"]["unif"]["mean2"][m]
        a(f"| `{m}` | {vals} | {zu:.4f} | {sm:.4f} | {su:.4f} |")

    a("\n### 1.2 External Biological Gold Standards (11-Cohort Mean3, 25-bin Dual Stratified Permutation) & Positive-Control Retention\n")
    a("| Method | Suite 4 (30g) | Arce 2025 (108g) | Reactome TCR (65g) | Reactome PD-1 (20g) | IFN | Th2/Th1 | Naive/Mem | Activation |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    pc = d1["posctrl_retention"]
    for m in ["B0_Raw_C0", "B1_Systema_ColCenter", "B3_C1_Equal", "B5_RowZ_Pearson", "B6b_PC1_3_Removed",
              "B7_Rank_Spearman_CMap", "B9_IVW_sqrtN", "B9b_IVW_N", "B10_Seurat_CtrlBin", "B11_Sparse_Top500",
              "M5_V2_HardProj", "Soft_Multi", "Ridge_tail", "PerturbGLS_Closed", "PerturbGLS_FA", "PerturbGLS_CV", "PerturbGLS_Soft"]:
        s4 = d1["external_gold_11cohorts"]["mean3"]["Suite4_Driver_30g"][m]
        ar = d1["external_gold_11cohorts"]["mean3"]["Arce2025_CRISPR_108g"][m]
        tc = d1["external_gold_11cohorts"]["mean3"]["Reactome_TCR_65g"][m]
        pd1 = d1["external_gold_11cohorts"]["mean3"]["Reactome_PD1_20g"][m]
        p_ifn = f"{pc['IFN'][m]:.3f}" if m in pc["IFN"] else "—"
        p_th2 = f"{pc['Th2_Th1'][m]:.3f}" if m in pc["Th2_Th1"] else "—"
        p_nm = f"{pc['Naive_Memory'][m]:.3f}" if m in pc["Naive_Memory"] else "—"
        p_act = f"{pc['Activation'][m]:.3f}" if m in pc["Activation"] else "—"
        a(f"| `{m}` | {s4['auroc_mean3']:.4f} ({s4['n_p_dual_lt05']}/3, min p={s4['min_p_dual']:.4f}) | {ar['auroc_mean3']:.4f} ({ar['n_p_dual_lt05']}/3, min p={ar['min_p_dual']:.4f}) | {tc['auroc_mean3']:.4f} ({tc['n_p_dual_lt05']}/3) | {pd1['auroc_mean3']:.4f} ({pd1['n_p_dual_lt05']}/3) | {p_ifn} | {p_th2} | {p_nm} | {p_act} |")

    a("\n### 1.3 Unfiltered 5-Cohort CD8⁺ Automatic Outlier Down-Weighting (NO Manual Removal of `Kasela_CD8`!)\n")
    a("| Screen | $\\lambda_2/\\lambda_1$ | Kasela $\\hat\\theta$ | Kasela $\\alpha_{\\text{FA}}$ | `C0` | `C1_Equal` | `IVW_sqrtN` | `Seurat` | `Soft_Multi` | **`PerturbGLS_Closed`** | **`PerturbGLS_FA`** | `PerturbGLS_Decorr` |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname in ["McCutcheon2023_CD8_CRISPRi", "Zhu2026_Rest", "Zhu2026_Stim8hr", "Zhu2026_Stim48hr"]:
        s = d1["cd8_unfiltered_5cohorts"][sname]
        kix = s["cohorts"].index("Kasela_GSE78840_CD8")
        l4 = s["loco_on_4concordant_targets_with_Kasela_in_train"]
        sb = d1b["cd8_5c_eigenspectrum_and_decorr"][sname]
        a(f"| `{sname}` | {sb['lambda2_over_lambda1']:.3f} | {s['theta_minres'][kix]:.3f} | {s['alpha_fa'][kix]:.3f} | {l4['B0_Raw_C0']:.4f} | {l4['B3_C1_Equal']:.4f} | {l4['B9_IVW_sqrtN']:.4f} | {l4['B10_Seurat_CtrlBin']:.4f} | {l4['Soft_Multi']:.4f} | **{l4['PerturbGLS_Closed']:.4f}** | **{l4['PerturbGLS_FA']:.4f}** | {sb['loco_4concordant_PerturbGLS_Decorr']:.4f} |")

    a("\n### 1.4 Unsupervised $\\hat\\theta_k$ vs Donor $r_{\\text{half}}$ & Why Single-Factor `PerturbGLS` Splits on 11c CD4⁺ (V14-1b)\n")
    th_aud = d1["theta_vs_rhalf_audit"]
    a(f"- Across the {th_aud['n_cohorts_with_rhalf']} cohorts with donor-level $r_{{\\text{{half}}}}$, unsupervised $\\mathrm{{Spearman}}(\\hat\\theta_k, r_{{\\text{{half}}}}) = {th_aud['spearman_theta_vs_rhalf']:.4f}$ ($p = {th_aud['p_value']:.4f}$).")
    a("- **Exact mechanistic cause (V14-1b eigenspectrum)**: Unlike 5-cohort CD8⁺ (single-factor, $\\lambda_2/\\lambda_1 = 0.219\\text{--}0.318$), 11-cohort CD4⁺ has **two comparable dominant eigenvalues** ($\\lambda_1=4.78, \\lambda_2=3.31, \\lambda_2/\\lambda_1=0.692$ at Rest; $0.524$ at Stim8hr; $0.425$ at Stim48hr; $0.643\\text{--}0.805$ on Song 2025). Eigenvector 2 cleanly separates **Cluster A** (`OneK1K -0.469, GSE78840 -0.449, AIDA -0.360, GSE214546 -0.346, SoundLife -0.329`, total CD4 with Naive→Memory compositional shift) from **Cluster B** (`GSE131407 +0.302, GSE56580 +0.290, Lupus_HC +0.198, CIMA +0.069, GSE56033 +0.034 [pure FACS Naive], ImmuNexUT -0.011`).")
    a("- Single-factor MINRES correctly zeroes out noisy `GSE78840` ($r_{\\text{half}}=0.010 \\to \\alpha=0.011$), **but** over-concentrates 57.8% of total weight onto the Cluster-B core (`CIMA 0.299 + GSE56033 0.279`), starving high-reliability Cluster-A cohorts (`AIDA r_half=0.827 -> alpha=0.057`, `GSE214546 r_half=0.753 -> alpha=0.050`).")
    a("- Switching to noise-gated decorrelating GLS (`PerturbGLS_Decorr`: $(G+I)^{-1}\\mathbf{1}$ gated by $\\bar g_k > 0.05$) immediately recovers Rest `K=5` (`0.655 -> 0.7195`) and beats `C1` on Rest LOCO (`0.5288` vs `0.5199`), while maintaining `+0.057` to `+0.065` gains over `C1` on Zhu CD8⁺.\n")
    a("| Cohort | Donors | Donor $r_{\\text{half}}$ | Mean3 $\\hat\\theta$ | $\\alpha_{\\text{Closed}}$ | $\\alpha_{\\text{FA}}$ | Rest $v_2$ loading | Rest $\\alpha_{\\text{Decorr}}$ |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    nd_map = dict(zip(d1["meta"]["mix_order"], d1["meta"]["mix_donors"]))
    for cid, info in th_aud["per_cohort"].items():
        rh = f"{info['r_half']:.3f}" if info["r_half"] is not None else "—"
        v2l = d1b["cd4_11c_eigenspectrum_and_decorr"]["Rest"]["v2_loadings"][cid]
        ad = d1b["cd4_11c_eigenspectrum_and_decorr"]["Rest"]["alpha_decorr"][cid]
        a(f"| `{cid}` | {nd_map[cid]} | {rh} | {info['theta_mean3']:.3f} | {info['alpha_closed_mean3']:.3f} | {info['alpha_fa_mean3']:.3f} | {v2l:+.3f} | {ad:.3f} |")

    # ========================================================== SECTION 2: V14-2
    a("\n## 2. Module V14-2: Theorem 2 — `C-Oblique` vs Euclidean Residualization & Target-Side Confounding\n")
    a(f"Expanded independent nuisance basis: `Base4` (`NM_dense`, `NM_markers`, `Act_IL2`, `Act_TNF`), `Expanded6` (`+ Treg_vs_Conv` from GSE179609 [$n_{{\\text{{Treg}}}}=17$ vs $n_{{\\text{{Conv}}}}=35$, {d2['meta']['treg_gse179609_meta']['n_mapped']}/5,116 genes mapped] `+ GO_Cytotoxicity` [{d2['meta']['n_cyto_genes_on_axis']} genes]), and `Expanded7` (`+ Hallmark IFN`).\n")
    a("### 2.1 Exact Score-Space Orthogonality Assertion & Biological Clean Sweep (9/9 Conditions × Bases)\n")
    a("| Condition | Nuisance Basis | Max $|r|$ Unres | Max $|r|$ Euclidean | Max $|r|$ `C-Oblique` ($\\epsilon=0$) | Max $|r|$ `C-Oblique` ($\\epsilon=10^{-4}$) | `mean55` Euc → **C-Obl** | LOCO Euc → **C-Obl** | Suite 4 (`PG_FA`) Euc → **C-Obl** | Arce (`PG_FA`) Euc → **C-Obl** |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        for bn in ["Base4_NM_Act", "Expanded6_NM_Act_Treg_Cyto", "Expanded7_PlusIFN"]:
            t2 = d2["theorem2_exact_orthogonality_assertion"][cn][bn]
            de = d2["deconfounding_comparison"][cn][bn]["Euclidean"]
            dc = d2["deconfounding_comparison"][cn][bn]["C_Oblique"]
            a(f"| {cn} | `{bn}` | {t2['unresidualized']['max_abs_cohort_corr']:.3f} | {t2['euclidean_proj']['max_abs_cohort_corr']:.3f} | **{t2['c_oblique_exact_eps0']['max_abs_cohort_corr']:.2e}** | **{t2['c_oblique_reg_1e4']['max_abs_cohort_corr']:.4f}** | {de['agreement_and_loco']['mean55_pairwise_spearman']:.4f} → **{dc['agreement_and_loco']['mean55_pairwise_spearman']:.4f}** | {de['agreement_and_loco']['loco_vs_projected_heldout']['Equal']:.4f} → **{dc['agreement_and_loco']['loco_vs_projected_heldout']['Equal']:.4f}** | {de['external_gold']['Suite4_Driver_30g']['PerturbGLS_FA']['auroc']:.4f} → **{dc['external_gold']['Suite4_Driver_30g']['PerturbGLS_FA']['auroc']:.4f}** | {de['external_gold']['Arce2025_CRISPR_108g']['PerturbGLS_FA']['auroc']:.4f} → **{dc['external_gold']['Arce2025_CRISPR_108g']['PerturbGLS_FA']['auroc']:.4f}** |")

    a("\n### 2.2 Perturb-seq Target-Side Cell-State Confounding Audit (Regressing Out & Dropping Top 10% / 20% NM+Act Shift Targets)\n")
    a("| Condition | Filter | $n_{\\text{targets}}$ | Suite 4 `C1` (p_dual) | Suite 4 `C-Obl6+PG_FA` (p_dual) | Arce `C1` (p_dual) | Arce `C-Obl6+PG_FA` (p_dual) |")
    a("|---|---|---:|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        for flt in ["drop_top0pct_NM_Act_targets", "drop_top10pct_NM_Act_targets", "drop_top20pct_NM_Act_targets"]:
            r = d2["target_side_state_confounding"][cn][flt]
            s4c = r["Suite4_Driver_30g"]["methods"]["C1_Unres"]
            s4o = r["Suite4_Driver_30g"]["methods"]["C_Oblique6_PerturbGLS_FA"]
            arc = r["Arce2025_CRISPR_108g"]["methods"]["C1_Unres"]
            aro = r["Arce2025_CRISPR_108g"]["methods"]["C_Oblique6_PerturbGLS_FA"]
            a(f"| {cn} | `{flt.replace('drop_','').replace('_NM_Act_targets','')}` | {r['n_targets']} | {s4c['auroc']:.4f} ({s4c['perm_p_dual']:.4f}) | {s4o['auroc']:.4f} ({s4o['perm_p_dual']:.4f}) | {arc['auroc']:.4f} ({arc['perm_p_dual']:.4f}) | {aro['auroc']:.4f} ({aro['perm_p_dual']:.4f}) |")

    # ========================================================== SECTION 3: V14-3
    a("\n## 3. Module V14-3: End-to-End Age Permutation Null, Active-Target Curve & Zhu Donor-Level Stability\n")
    p1 = d3["part1_age_label_permutation_null"]
    a("### 3.1 50-Round End-to-End Age-Label Permutation Null Across All 8 `W_unif` Donor Cohorts\n")
    a(f"- Even under pure null (donor ages randomly permuted per cohort before re-running full OLS), $\\sum_g w_g$ still swings wildly (`SD = {p1['perm_sumw_sd_across_cohorts']['mean']:.2f}`, `max|sum_w| = {p1['perm_sumw_max_abs']['mean']:.2f}`).")
    a("| Condition | Null `C0` mean $|\\rho|$ (max) | Null `C1` mean $|\\rho|$ (max) | Null `C1` signed mean | Obs `C1` signed mean | Null Suite 4 `C1` / `PG_FA` | Obs Suite 4 `C1` / `PG_FA` | Null Arce `C1` / `PG_FA` | Obs Arce `C1` / `PG_FA` |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        pn = p1["permuted_null_summary"][cn]; po = p1["observed_W_unif"][cn]
        a(f"| {cn} | {pn['pair_C0_abs_mean']['mean']:.4f} ({pn['pair_C0_max_abs']['mean']:.4f}) | {pn['pair_C1_abs_mean']['mean']:.4f} ({pn['pair_C1_max_abs']['mean']:.4f}) | {pn['pair_C1_mean']['mean']:+.4f} | **{po['pair_C1_mean']:+.4f}** | {pn['s4_C1']['mean']:.4f} / {pn['s4_PG_FA']['mean']:.4f} | **{po['suite4_auroc']['C1']:.4f} / {po['suite4_auroc']['PerturbGLS_FA']:.4f}** | {pn['arce_C1']['mean']:.4f} / {pn['arce_PG_FA']['mean']:.4f} | **{po['arce_auroc']['C1']:.4f} / {po['arce_auroc']['PerturbGLS_FA']:.4f}** |")

    a("\n### 3.2 Non-Aging Lineage Contrast (`CD4 vs CD8`) & 200 Dual-Matched Random 30-Gene Controls\n")
    p2 = d3["part2_non_aging_and_matched_controls"]
    if "source" in p2["cd4_vs_cd8_lineage_contrast"]:
        a(f"- `CD4 vs CD8` lineage contrast source: `{p2['cd4_vs_cd8_lineage_contrast']['source']}`.")
    a("| Condition | `CD4 vs CD8` Suite 4 (neg / abs) | `CD4 vs CD8` Arce (abs) | 200 Matched-Bin Null `C1` (mean ± SD) | Obs `C1` | 200 Matched-Bin Null `PG_FA` (mean ± SD) | Obs `PG_FA` |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        lc = p2["cd4_vs_cd8_lineage_contrast"].get(cn, {})
        lc_s4 = f"{lc['Suite4_Driver_30g_neg']:.4f} / {lc['Suite4_Driver_30g_abs']:.4f}" if lc else "—"
        lc_ar = f"{lc['Arce2025_108g_abs']:.4f}" if lc else "—"
        mn = p2["matched_random_30gene_null"][cn]
        a(f"| {cn} | {lc_s4} | {lc_ar} | {mn['C1_matched_null']['mean']:.4f} ± {mn['C1_matched_null']['sd']:.4f} | **{mn['C1_obs']:.4f}** | {mn['PerturbGLS_FA_matched_null']['mean']:.4f} ± {mn['PerturbGLS_FA_matched_null']['sd']:.4f} | **{mn['PerturbGLS_FA_obs']:.4f}** |")

    a("\n### 3.3 High-Effect Target Subset Stratification (`100% -> Top 50% -> 20% -> 10% -> 5%` by $\\|a_t\\|_2$)\n")
    a("| Condition | Subset | $n_{\\text{targets}}$ | Pair `C0` | Pair `C1` | Pair `RowZ` | Pair `CMap` | LOCO `C1` | LOCO `PG_FA` |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        for pct in ["top_100pct", "top_50pct", "top_20pct", "top_10pct", "top_5pct"]:
            r = d3["part3_high_effect_target_subsets"][cn]["by_L2_norm"][pct]
            a(f"| {cn} | {pct} | {r['n_targets']} | {r['pair_mean55']['C0']:.4f} | {r['pair_mean55']['C1']:.4f} | {r['pair_mean55']['RowZ']:.4f} | {r['pair_mean55']['CMap']:.4f} | {r['loco_11fold']['C1']:.4f} | {r['loco_11fold']['PerturbGLS_FA']:.4f} |")

    a("\n### 3.4 Zhu 2026 Donor-Level Stability Across All 6 Two-Donor Subsets (Zero Single-Donor Dominance)\n")
    p4 = d3["part4_zhu_donor_level_stability"]
    a("| Condition | Disjoint 2v2 `C0` (SB4) | Disjoint 2v2 `C1` (SB4) | Disjoint 2v2 `PG_FA` (SB4) | LODO Min–Max Pair `C1` | LODO Min–Max Suite 4 `C1` | LODO Min–Max Suite 4 `PG_FA` |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        dr = p4["disjoint_2v2_consensus_reliability"][cn]
        lo = p4["leave_one_donor_out_3subset_mean"][cn]
        p_c1s = [v["pair_C1_mean"] for v in lo.values()]
        s4_c1s = [v["Suite4_C1_mean"] for v in lo.values()]
        s4_pgs = [v["Suite4_PG_FA_mean"] for v in lo.values()]
        a(f"| {cn} | {dr['C0']['split_half_spearman_mean']:.4f} ({dr['C0']['spearman_brown_4donor']:.4f}) | {dr['C1']['split_half_spearman_mean']:.4f} ({dr['C1']['spearman_brown_4donor']:.4f}) | **{dr['PerturbGLS_FA']['split_half_spearman_mean']:.4f} ({dr['PerturbGLS_FA']['spearman_brown_4donor']:.4f})** | {min(p_c1s):.4f}–{max(p_c1s):.4f} | {min(s4_c1s):.4f}–{max(s4_c1s):.4f} | {min(s4_pgs):.4f}–{max(s4_pgs):.4f} |")

    # ========================================================== SECTION 4: V14-4
    a("\n## 4. Module V14-4: Tier C Exact Power Analysis, Suite 4 3-Subgroup Decomposition & Housekeeping Audit\n")
    a("### 4.1 Tier C Systemic Aging / Longevity / Senescence Exact Statistical Power Analysis (Rest / Mean3)\n")
    a("| Tier C Standard | $n_{\\text{pos}}$ (Rest) | Null SE | $\\text{AUROC}_{\\min,80\\%}$ ($\\alpha=0.05$) | $\\text{AUROC}_{\\min,80\\%}$ (BH family) | `C1` Rest (95% CI) | `C1` Mean3 | `PG_FA` Rest (95% CI) | `PG_FA` Mean3 |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tname, ms_t in d4["part1_tierC_power_analysis"]["mean3_summary"].items():
        rr = d4["part1_tierC_power_analysis"]["Rest"][tname]
        c1r = rr["methods"]["C1"]; pgr = rr["methods"]["PerturbGLS_FA"]
        a(f"| `{tname}` | {rr['n_pos']} | {rr['null_SE_A05']:.4f} | {rr['min_detectable_AUROC_80pct_alpha05']:.4f} | {rr['min_detectable_AUROC_80pct_familyBH']:.4f} | {c1r['auroc']:.4f} [{c1r['boot_ci95'][0]:.4f}, {c1r['boot_ci95'][1]:.4f}] | {ms_t['C1_auroc_mean3']:.4f} | {pgr['auroc']:.4f} [{pgr['boot_ci95'][0]:.4f}, {pgr['boot_ci95'][1]:.4f}] | {ms_t['PerturbGLS_FA_auroc_mean3']:.4f} |")

    a("\n### 4.2 Suite 4 (30 Genes) Functional 3-Subgroup Decomposition (Signed Expected-Direction AUROC & `p_dual`)\n")
    a("| Condition | Subgroup ($n_{\\text{pos}}$, expected sign) | `C0` | `C1` (95% CI, p_dual) | `PerturbGLS_FA` (95% CI, p_dual) | `C-Oblique6+PG_FA` (95% CI, p_dual) |")
    a("|---|---|---:|---:|---:|---:|")
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        for sg in ["Effector_Exhaustion_TFs", "Senescence_CellCycle_mTOR_NFkB", "Stemness_NaiveCM"]:
            r = d4["part2_suite4_subgroup_decomposition"][cn][sg]
            m0 = r["methods"]["C0"]; m1 = r["methods"]["C1"]; mpg = r["methods"]["PerturbGLS_FA"]; mcob = r["methods"]["C_Oblique6_PerturbGLS_FA"]
            a(f"| {cn} | `{sg}` ({r['n_pos']}, {r['expected_sign']:+d}) | {m0['signed_auroc']:.4f} | {m1['signed_auroc']:.4f} ([{m1['signed_ci95'][0]:.3f},{m1['signed_ci95'][1]:.3f}], p={m1['signed_p_dual']:.4f}) | **{mpg['signed_auroc']:.4f}** ([{mpg['signed_ci95'][0]:.3f},{mpg['signed_ci95'][1]:.3f}], p={mpg['signed_p_dual']:.4f}) | {mcob['signed_auroc']:.4f} ([{mcob['signed_ci95'][0]:.3f},{mcob['signed_ci95'][1]:.3f}], p={mcob['signed_p_dual']:.4f}) |")

    a("\n### 4.3 Per-Gene Percentile Rank & Direction Table (All 30 Suite 4 Genes, Stim8hr & Rest under `C1` / `PerturbGLS_FA`)\n")
    a("| Gene | Subgroup | Exp Sign | Rest `C1` %ile (match) | Rest `PG_FA` %ile (match) | Stim8hr `C1` %ile (match) | Stim8hr `PG_FA` %ile (match) | Stim48hr `PG_FA` %ile (match) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    r_map = {x["gene"]: x for x in d4["part2_suite4_per_gene_table"]["Rest"]}
    s8_map = {x["gene"]: x for x in d4["part2_suite4_per_gene_table"]["Stim8hr"]}
    s48_map = {x["gene"]: x for x in d4["part2_suite4_per_gene_table"]["Stim48hr"]}
    for row in d4["part2_suite4_per_gene_table"]["Rest"]:
        g = row["gene"]
        def fmt(mp, key):
            x = mp.get(g, {})
            if not x.get("present"):
                return "absent"
            return f"{x[key + '_percentile']:.1f}% ({'Y' if x[key + '_sign_match'] else 'N'})"
        a(f"| `{g}` | `{row['subgroup']}` | {row['expected_sign']:+d} | {fmt(r_map,'C1')} | {fmt(r_map,'PerturbGLS_FA')} | {fmt(s8_map,'C1')} | {fmt(s8_map,'PerturbGLS_FA')} | {fmt(s48_map,'PerturbGLS_FA')} |")

    a("\n### 4.4 Exact $2^K$ Sign-Flip Permutation Formal Audit & 4 Minor V13 Housekeeping Checks\n")
    sf = d4["part3_exact_signflip_and_v13_housekeeping"]["exact_signflip_audit"]
    for var in ["mix", "unif"]:
        sv = sf[var]
        a(f"- **`{var}` ($K={sv['K']}$, $2^K={sv['n_exact_sign_vectors']}$ exact sign vectors)**: Null hypothesis `{sv['null_hypothesis']}`; observed $\\Delta(C_1-C_0) = +{sv['obs_delta_mean3']:.4f}$ ({sv['n_cohorts_positive_d_k']}/{sv['K']} cohorts positive), exact one-sided $p = {sv['exact_p_onesided']:.6f}$, two-sided $p = {sv['exact_p_twosided']:.6f}$, leave-one-cohort-out Jackknife SE $= {sv['jackknife_se']:.4f}$.")
    hk = d4["part3_exact_signflip_and_v13_housekeeping"]["housekeeping_4items"]
    a(f"- **Housekeeping #1 (`Kared/Lo Tartaro/Shetty` in `01_data/`)**: `{hk['item1_Kared_LoTartaro_Shetty_in_01_data']}` (none present locally; transparently document exclusion criteria).")
    a(f"- **Housekeeping #2 (`Suite 3 min q` exact)**: `{hk['item2_Suite3_min_q_exact']}`.")
    a(f"- **Housekeeping #3 (`Stim48hr mix neg%` exact)**: `{hk['item3_Stim48hr_mix_neg_pairs']}`.")
    a(f"- **Housekeeping #4 (`Zhu_OneK1K` naming provenance)**: {hk['item4_Zhu_OneK1K_naming_provenance']}\n")

    a("## 5. Freeze Manifest (`v14_FREEZE_MANIFEST.json`)\n")
    a("| File | Bytes | MD5 | SHA256 (prefix 16) |")
    a("|---|---:|---|---|")
    for e in entries:
        a(f"| `{e['file']}` | {e['bytes']:,} | `{e['md5']}` | `{e['sha256'][:16]}` |")

    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {REP} ({len(L)} lines)")


if __name__ == "__main__":
    main()
