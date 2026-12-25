#!/usr/bin/env python3
"""V16-5: Freeze 04_results/tables/v16/v16_FREEZE_MANIFEST.json and generate comprehensive
honest decision report 00_admin/v11/reports/REPORT_V16_UNIFIED.md.
"""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path("/home/sine/ProB")
V16 = ROOT / "04_results/tables/v16"
MANIFEST = V16 / "v16_FREEZE_MANIFEST.json"
REPORT = ROOT / "00_admin/v11/reports/REPORT_V16_UNIFIED.md"

FILES = [
    "04_results/tables/v16/v16_1_unified_gls.json",
    "04_results/tables/v16/v16_2_naive_and_specificity_controls.json",
    "04_results/tables/v16/v16_3_mediator_and_subgroup_audit.json",
    "04_results/tables/v16/v16_4_top_candidates.json",
]


def main():
    entries = []
    for rel in FILES:
        p = ROOT / rel
        assert p.exists(), f"Missing {p}"
        b = p.read_bytes()
        entries.append({
            "path": rel,
            "bytes": len(b),
            "md5": hashlib.md5(b).hexdigest(),
            "sha256": hashlib.sha256(b).hexdigest(),
        })
    MANIFEST.write_text(json.dumps({
        "schema": "projB.v16.freeze_manifest.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_files": len(entries),
        "files": entries,
    }, indent=2) + "\n", encoding="utf-8")

    v1 = json.loads((V16 / "v16_1_unified_gls.json").read_text())
    v2 = json.loads((V16 / "v16_2_naive_and_specificity_controls.json").read_text())
    v3 = json.loads((V16 / "v16_3_mediator_and_subgroup_audit.json").read_text())
    v4 = json.loads((V16 / "v16_4_top_candidates.json").read_text())

    lines = [
        "# ProB ISMB/ECCB 2027 — V16 Unified-PerturbGLS & Reviewer Controls Report\n",
        f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} | Frozen manifest: `04_results/tables/v16/v16_FREEZE_MANIFEST.json` (4 files)\n",
        "## 1. Unified Multi-Factor Response-Metric BLUP (`Unified-PerturbGLS`) Grand Benchmark (V16-1)\n",
        "Single closed-form estimator $\\alpha^*_\\lambda \\propto \\max(0, (G + \\lambda I_K)^{-1}\\hat\\theta)$ with $\\lambda$ chosen strictly via internal analytic LOO-CV on training $G$ (**zero $\\eta^*$ switch**).\n",
        "### 1.1 11-Cohort CD4+ (Zhu 3-cond mean, deterministic split table) across ALL 3 held-out targets (`eval_H1`, `eval_C0`, `eval_HB`)\n",
        "| Method | K=2 (H1) | K=5 (H1) | LOCO (H1) | LOCO (C0) | LOCO (HB) | Unif 8c (H1) | Song mix | 30g Drv | Arce 108g | TCR / PD1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    p1 = v1["part1_cd4_11c_mean3"]
    p2 = v1["part2_cd4_8c_unif_loco"]["mean3"]["eval_H1"]
    p4s = v1["part4_song2025_loco"]["mix"]["mean2"]
    p5 = v1["part5_external_gold_11c"]["mean3"]
    for m in ["Raw_C0", "H1_Equal", "HB_Equal", "IVW_sqrtN", "RowZ_Pearson", "Rank_CMap",
              "Soft_Multi", "PG_FA_1fac", "UGLS_OffDiag_H1", "UGLS_Comm_H1",
              "UGLS_OffDiag_HB", "UGLS_Comm_HB", "UGLS_OffDiag_HB_lam1"]:
        lines.append(
            f"| `{m}` | {p1['eval_H1']['2'][m]:.4f} | {p1['eval_H1']['5'][m]:.4f} | "
            f"{p1['eval_H1']['10'][m]:.4f} | {p1['eval_C0']['10'][m]:.4f} | {p1['eval_HB']['10'][m]:.4f} | "
            f"{p2[m]:.4f} | {p4s[m]:.4f} | {p5['Driver_30g'][m]['auroc_mean3']:.4f} ({p5['Driver_30g'][m]['n_sig']}/3) | "
            f"{p5['Arce_108g'][m]['auroc_mean3']:.4f} ({p5['Arce_108g'][m]['n_sig']}/3) | "
            f"{p5['Reactome_TCR_65g'][m]['auroc_mean3']:.3f} / {p5['Reactome_PD1_20g'][m]['auroc_mean3']:.3f} |"
        )
    lines.append(f"\n- **True DerSimonian-Laird random-effects meta-analysis (`DL_Meta`, 8 `W_unif` cohorts with raw SEs)**: "
                 f"`DL_Meta_H1` LOCO = `{p2['DL_Meta_H1']:.4f}` (vs `H1_Equal` `{p2['H1_Equal']:.4f}`), "
                 f"`DL_Meta_HB` LOCO = `{p2['DL_Meta_HB']:.4f}` (vs `HB_Equal` `{p2['HB_Equal']:.4f}`, `UGLS_OffDiag_HB` `{p2['UGLS_OffDiag_HB']:.4f}`, `UGLS_Comm_HB` `{p2['UGLS_Comm_HB']:.4f}`).\n")

    lines += [
        "### 1.2 Unfiltered 5-Cohort CD8+ (Kasela_CD8 RETAINED — zero manual filtering, zero $\\eta^*$ switch)\n",
        "| Screen | Kasela $\\alpha$ (Off/Com) | H1 Equal | HB Equal | IVW ($\\sqrt{N}$) | PG_FA (1-fac) | UGLS_Off_H1 | UGLS_Off_HB | UGLS_Comm_HB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sn, sv in v1["part3_cd8_unfiltered_5c"].items():
        r = sv["loco_4concordant_with_Kasela_in_train"]["eval_H1"]
        lines.append(
            f"| {sn} | {sv['kasela_alpha_HB_offdiag']:.4f} / {sv['kasela_alpha_HB_comm']:.4f} | "
            f"{r['H1_Equal']:.4f} | {r['HB_Equal']:.4f} | {r['IVW_sqrtN']:.4f} | {r['PG_FA_1fac']:.4f} | "
            f"{r['UGLS_OffDiag_H1']:.4f} | **{r['UGLS_OffDiag_HB']:.4f}** | **{r['UGLS_Comm_HB']:.4f}** |"
        )

    lines += [
        "\n### 1.3 Zhu 2026 Disjoint 2-vs-2 Donor Reliability (ALL 3 conditions)\n",
        "| Condition | Raw C0 | H1 Equal | HB Equal | PG_FA | UGLS_Off_H1 | UGLS_Off_HB | UGLS_Comm_HB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        d = v1["part6_zhu_2v2_donor_reliability"][cn]
        lines.append(
            f"| {cn} | {d['Raw_C0']['split_half_mean']:.4f} | {d['H1_Equal']['split_half_mean']:.4f} | "
            f"{d['HB_Equal']['split_half_mean']:.4f} | {d['PG_FA_1fac']['split_half_mean']:.4f} | "
            f"{d['UGLS_OffDiag_H1']['split_half_mean']:.4f} | {d['UGLS_OffDiag_HB']['split_half_mean']:.4f} | "
            f"{d['UGLS_Comm_HB']['split_half_mean']:.4f} |"
        )

    lines += [
        "\n### 1.4 Synthetic Multi-Factor + Noisy Theorem Simulation (ZERO $\\eta^*$ switch)\n",
        "| Regime | Metric | Equal | Pure GLS | PG_FA (1-fac) | UGLS_OffDiag | UGLS_Comm |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rk, rv in v1["part7_synthetic_unified_theorem"].items():
        for mk, mlab in [("mean_across_eta_balanced", "All-$\\eta$ balanced"),
                         ("low_eta_lt030_balanced", "1-factor ($\\eta<0.35$)"),
                         ("high_eta_ge045_worst_cluster", "2-factor worst-cluster ($\\eta\\ge 0.45$)")]:
            d = rv[mk]
            lines.append(f"| {rk} | {mlab} | {d['Equal']:.4f} | {d['Pure_GLS']:.4f} | {d['PG_FA_1fac']:.4f} | "
                         f"**{d['UGLS_OffDiag']:.4f}** | **{d['UGLS_Comm']:.4f}** |")

    lines += [
        "\n## 2. Naive Baselines & Non-Aging Sex Phenotype Negative Control (V16-2)\n",
        "| Benchmark (3-cond mean) | $\\|a_t\\|_2$-only (+ / -) | Expr-only (+ / -) | Sex H1 (mode / abs) | Sex UGLS_HB (mode / abs) | Sex CObl6 (mode) | Aging H1 C1 | Aging UGLS_HB | Aging CObl6 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for gn in ["Driver_30g", "Sen_mTOR_subgroup", "Arce_108g", "Reactome_TCR_65g", "Reactome_PD1_20g"]:
        a = v2["part1_mean3"][gn]
        s = v2["part2_sex_mean3"]["gold"][gn]
        lines.append(
            f"| {gn} | {a['L2_norm_only_pos']:.3f} / {a['L2_norm_only_neg']:.3f} | "
            f"{a['Baseline_expr_only_pos']:.3f} / {a['Baseline_expr_only_neg']:.3f} | "
            f"{s['Sex_H1_mode']:.3f} / {s['Sex_H1_abs']:.3f} | "
            f"{s['Sex_UGLS_HB_mode']:.3f} / {s['Sex_UGLS_HB_abs']:.3f} | "
            f"{s['Sex_CObl6_mode']:.3f} | {a['Aging_H1_C1']:.3f} | {a['Aging_UGLS_HB']:.3f} | {a['Aging_CObl6_PG_FA']:.3f} |"
        )
    rec = v2["part3_reconciliation_audits"]
    lines.append(f"\n- **Sex cross-cohort agreement ($K={v2['part2_sex_phenotype_negative_control']['K_cohorts_with_sex']}$ `W_unif` cohorts)**: "
                 f"C0 mean3 = `{v2['part2_sex_mean3']['pair_C0_mean3']:.4f}` -> H1 = `{v2['part2_sex_mean3']['pair_H1_mean3']:.4f}`.")
    lines.append(f"- **Exact 6-decimal `t-stat` vs `beta_std` reconciliation**: "
                 f"`t_stat` diff = `{rec['tstat_vs_betastd_6dec']['t_stat']['diff_mean3_6dec']:+.6f}` vs "
                 f"`beta_std` diff = `{rec['tstat_vs_betastd_6dec']['beta_std']['diff_mean3_6dec']:+.6f}` (genuine near-coincidence to 4 decimals!).")
    lines.append(f"- **Within-Naive donor reconciliation**: sum of parent cohort totals = `{rec['within_naive_donor_audit']['sum_parent_donors']}`, "
                 f"sum of Within-Naive donors passing min-cells QC = `{rec['within_naive_donor_audit']['sum_within_naive_donors']}` "
                 f"(dropped `{rec['within_naive_donor_audit']['total_dropped_below_min_cells']}` donors across: "
                 + ", ".join(f"{r['subpop_cohort']}: {r['parent_donors']}->{r['within_naive_donors']}" for r in rec["within_naive_donor_audit"]["per_cohort"]) + ").\n")

    lines += [
        "## 3. Confounder vs Mediator Split, EZH2 Sensitivity & 27-Test Max-T Global Correction (V16-3)\n",
        "### 3.1 Sen/mTOR & Eff/Exh across Unres -> NM-only (mediators kept) -> Base4 -> Expanded6 (with Bootstrap 95% CI)\n",
        "| Condition | Baseline | Unres Sen/mTOR | NM-only (2v) Sen/mTOR | Base4 Sen/mTOR | Expanded6 Sen/mTOR [95% CI] | p_dual | Drop EZH2 | Invert EZH2 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cn in ["Rest", "Stim8hr", "Stim48hr"]:
        for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
            u = v3["part1_confounder_vs_mediator"][cn]["Unresidualized"]["Senescence_CellCycle_mTOR_NFkB"][bl]
            nm = v3["part1_confounder_vs_mediator"][cn]["NM_only_2vec"]["Senescence_CellCycle_mTOR_NFkB"][bl]
            b4 = v3["part1_confounder_vs_mediator"][cn]["Base4_NM_Act"]["Senescence_CellCycle_mTOR_NFkB"][bl]
            e6 = v3["part1_confounder_vs_mediator"][cn]["Expanded6_All"]["Senescence_CellCycle_mTOR_NFkB"][bl]
            ez = v3["part2_ezh2_direction_sensitivity"][cn][bl]
            lines.append(
                f"| {cn} | `{bl}` | {u['auroc']:.4f} | {nm['auroc']:.4f} | {b4['auroc']:.4f} | "
                f"**{e6['auroc']:.4f}** [{e6['boot_ci95'][0]:.3f}, {e6['boot_ci95'][1]:.3f}] | {e6['p_dual']:.4f} | "
                f"{ez['drop_EZH2']['auroc']:.4f} (p={ez['drop_EZH2']['p_dual']:.4f}) | "
                f"{ez['invert_EZH2_sign']['auroc']:.4f} (p={ez['invert_EZH2_sign']['p_dual']:.4f}) |"
            )
    lines.append("\n### 3.2 Joint 27-Test Westfall-Young Max-T Global Permutation Correction (3 subgroups x 3 conds x 3 bases)\n")
    for bl in ["Equal_C1", "UGLS_OffDiag", "PG_FA"]:
        gt = v3["part3_global_maxT_27tests"][bl]
        lines.append(f"- **`{bl}`** (null 95% max-AUROC = `{gt['null_max_auroc_q95']}`, null 95% max-Z = `{gt['null_max_z_q95']}`):")
        for r in gt["sen_exp6_global_p"]:
            lines.append(f"  - `{r['test']}`: AUROC = `{r['auroc']:.4f}`, Z = `{r['z_stat']}`, `p_global_maxAUC_27` = `{r['p_global_maxAUC_27']:.4f}`, `p_global_maxZ_27` = `{r['p_global_maxZ_27']:.4f}`")

    lines += [
        "\n## 4. Concrete Top-20 Candidate T-Cell Perturbation Regulators (V16-4)\n",
        "### 4.1 Top-15 Anti-Aging Direction (`UGLS_OffDiag_HB`, score < 0 across Rest/Stim8hr/Stim48hr)\n",
        "| Rank | Gene | Mean Rank (3c) | Raw C0 Rank | Rank Rescue | z (Rest/8h/48h) | Donor Conc. | Annotations |",
        "|---:|---|---:|---:|---:|---|---:|---|",
    ]
    for r in v4["UGLS_OffDiag_HB_top20_anti_aging"][:15]:
        lines.append(
            f"| {r['top_rank']} | `{r['gene']}` | {r['mean_rank_3cond']:.1f} | {r['raw_C0_mean_rank_3cond']:.1f} | "
            f"{r['rank_rescue_from_C0']:+.1f} | {r['z_Rest_8hr_48hr'][0]:+.2f}/{r['z_Rest_8hr_48hr'][1]:+.2f}/{r['z_Rest_8hr_48hr'][2]:+.2f} | "
            f"{r['donor_pair_sign_concordance']} | {', '.join(r['annotations']) if r['annotations'] else '--'} |"
        )
    lines += [
        "\n### 4.2 Top-15 Anti-Aging Direction (`UGLS_CObl6`, post 6-state cell-state deconfounding)\n",
        "| Rank | Gene | Mean Rank (3c) | Raw C0 Rank | Rank Rescue | z (Rest/8h/48h) | Donor Conc. | Annotations |",
        "|---:|---|---:|---:|---:|---|---:|---|",
    ]
    for r in v4["UGLS_CObl6_top20_anti_aging"][:15]:
        lines.append(
            f"| {r['top_rank']} | `{r['gene']}` | {r['mean_rank_3cond']:.1f} | {r['raw_C0_mean_rank_3cond']:.1f} | "
            f"{r['rank_rescue_from_C0']:+.1f} | {r['z_Rest_8hr_48hr'][0]:+.2f}/{r['z_Rest_8hr_48hr'][1]:+.2f}/{r['z_Rest_8hr_48hr'][2]:+.2f} | "
            f"{r['donor_pair_sign_concordance']} | {', '.join(r['annotations']) if r['annotations'] else '--'} |"
        )
    lines += [
        "\n### 4.3 Top-10 Pro-Aging Direction (`UGLS_OffDiag_HB`, score > 0 across Rest/Stim8hr/Stim48hr)\n",
        "| Rank | Gene | Mean Rank (3c) | Raw C0 Rank | Rank Rescue | z (Rest/8h/48h) | Donor Conc. | Annotations |",
        "|---:|---|---:|---:|---:|---|---:|---|",
    ]
    for r in v4["UGLS_OffDiag_HB_top20_pro_aging"][:10]:
        lines.append(
            f"| {r['top_rank']} | `{r['gene']}` | {r['mean_rank_3cond']:.1f} | {r['raw_C0_mean_rank_3cond']:.1f} | "
            f"{r['rank_rescue_from_C0']:+.1f} | {r['z_Rest_8hr_48hr'][0]:+.2f}/{r['z_Rest_8hr_48hr'][1]:+.2f}/{r['z_Rest_8hr_48hr'][2]:+.2f} | "
            f"{r['donor_pair_sign_concordance']} | {', '.join(r['annotations']) if r['annotations'] else '--'} |"
        )

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"V16-5 DONE: manifest={MANIFEST}, report={REPORT}")


if __name__ == "__main__":
    main()
