# ProB — 汇总结果工作簿（04_results/tables/ProB_summary_tables.xlsx）
# 读取 04_results/tables/*.json，不重算任何数值，仅整理成多 sheet 的 xlsx 便于查阅。
import json
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "04_results" / "tables"
OUT = T / "ProB_summary_tables.xlsx"


def load(name):
    return json.loads((T / name).read_text(encoding="utf-8"))


def sheet(wb, name, header, rows, widths=None, freeze="A2"):
    ws = wb.create_sheet(name)
    ws.append(header)
    def cell(v):
        if isinstance(v, (dict, list, tuple)):
            return str(v)
        return v
    for r in rows:
        ws.append([cell(v) for v in r])
    bold = Font(bold=True, size=10)
    fill = PatternFill("solid", fgColor="E8EEF7")
    for c in ws[1]:
        c.font = bold
        c.fill = fill
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = freeze
    for i, h in enumerate(header, 1):
        w = (widths or {}).get(h, max(12, min(42, len(str(h)) + 4)))
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            if isinstance(c.value, float):
                c.number_format = "0.000"
    return ws


def main():
    wb = Workbook()
    wb.remove(wb.active)

    # ---- sheet 1: pilot reproduction -------------------------------------
    tr = load("trial_repro.json")
    rows = []
    for k in ["Freimer", "predict", "filters", "depth", "without_targets"]:
        v = tr[k]
        if isinstance(v, dict):
            for kk, vv in v.items():
                if not isinstance(vv, (list, dict)):
                    rows.append([k, kk, vv, "pilot/trial"])
        else:
            rows.append([k, "", v, "pilot/trial"])
    for k, v in tr["age"].items():
        if k in ("matrix",):
            continue
        if isinstance(v, list):
            v = str(v)
        rows.append(["age", k, v, "primary"])
    for k in ["Rest", "Stim8hr", "Stim48hr"]:
        v = tr[k]
        if isinstance(v, dict):
            for kk, vv in v.items():
                rows.append([f"external_{k}", kk, vv, "external 12 targets"])
        else:
            rows.append([f"external_{k}", "rho", v, "external 12 targets"])
    sheet(wb, "S1_pilot_repro", ["block", "quantity", "value", "note"], rows,
          {"block": 18, "quantity": 30, "value": 22, "note": 18})

    # ---- sheet 2: signatures ---------------------------------------------
    ex = load("extensions.json")
    sa = (T / "signature_audit.csv").read_text(encoding="utf-8").strip().splitlines()
    aud = {}
    hdr = sa[0].split(",")
    for line in sa[1:]:
        p = line.split(",")
        aud[p[0]] = dict(zip(hdr, p))
    names = ex["signature_pearson_common"]["names"]
    rows = []
    for i, nm in enumerate(names):
        rows.append([
            nm,
            aud.get(nm, {}).get("n_genes", ""),
            aud.get(nm, {}).get("mean", ""),
            aud.get(nm, {}).get("sd", ""),
            ex["same_source_cross_donor"][nm]["mean"],
            ex["signature_pearson_common"]["matrix"][0][i],
            ex["same_source_cross_donor"][nm]["pairs"],
        ])
    sheet(wb, "S2_signatures", ["signature", "n_genes", "weight_mean", "weight_sd",
                                 "same_source_cross_donor", "pearson_with_Zhu", "6_directed_donor_pairs"],
          rows, {"signature": 20})

    # ---- sheet 3: 15 cross-source pairs ----------------------------------
    rows = []
    for d in ex["cross_source_cross_donor"]:
        rows.append([d["src1"], d["src2"], d["mean"]] + list(d["per_donor_pair"]) + list(d["same_donor"]))
    rows.append(["MEAN_15", "", ex["primary_age_mean"], "", "", "", "", "", "", "", "", ""])
    rows.append(["MEDIAN_15", "", ex["primary_age_median"], "", "", "", "", "", "", "", "", ""])
    sheet(wb, "S3_source_pairs", ["src1", "src2", "cross_donor_mean",
                                  "dp1", "dp2", "dp3", "dp4", "dp5", "dp6",
                                  "same_donor_1", "same_donor_2", "same_donor_3"], rows,
          {"src1": 20, "src2": 20})

    # ---- sheet 4: weight schemes -----------------------------------------
    rows = []
    for k, v in ex["weight_schemes"].items():
        rows.append([k, v["mean"], v["pairs"]])
    rows.append(["strength_adjusted", ex["strength_adjusted"]["mean"], ex["strength_adjusted"]["pairs"]])
    sheet(wb, "S4_weight_schemes", ["scheme", "primary_mean", "6_donor_pairs"], rows,
          {"scheme": 16})

    # ---- sheet 5: weight Pearson matrix ----------------------------------
    M = ex["signature_pearson_common"]["matrix"]
    rows = [[names[i]] + list(M[i]) for i in range(len(names))]
    sheet(wb, "S5_weight_pearson", ["signature"] + names, rows)

    # ---- sheet 6: target mean rank ---------------------------------------
    xs = load("extra_summary.json")
    srcs = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep",
            "CIMA_CD4", "SoundLife_frozen", "Th2Th1_Ota", "Th2Th1_Hollbacker"]
    rows = []
    for r in xs["target_rank_table"]:
        rows.append([r["target"]] + [r.get(s, "") for s in srcs] + [r.get("range", ""), r.get("mean", "")])
    sheet(wb, "S6_target_ranks", ["target"] + srcs + ["range", "mean_age6"], rows)

    # ---- sheet 7: external 12 targets ------------------------------------
    ext = load("external_ext.json")
    rows = []
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        c = ext["condition"][cond]
        for i, a in enumerate(ext["names"]):
            for j, b in enumerate(ext["names"]):
                if j < i:
                    rows.append([cond, a, b, c["cross_combination"][i][j], c["same_combination"][i][j]])
    sheet(wb, "S7_external_12", ["condition", "src1", "src2", "cross_combination", "same_combination"], rows,
          {"condition": 10, "src1": 20, "src2": 20})

    # ---- sheet 8: genome-scale screen ------------------------------------
    ss = load("screen_summary.json")
    rows = []
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        M = ss[cond]["corr"]
        rows.append([cond, "n_targets", ss[cond]["n_targets"]])
        for i, a in enumerate(ss["signature_names"]):
            for j, b in enumerate(ss["signature_names"]):
                if j <= i:
                    rows.append([cond, a, b, M[i][j]])
    sheet(wb, "S8_screen", ["condition", "sig1", "sig2", "spearman"], rows,
          {"condition": 10, "sig1": 20, "sig2": 20})

    rows = []
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        for pair, d in xs["screen_top_overlap"][cond]["pairs"].items():
            rows.append([cond, pair, d.get("top50"), d.get("top100"), d.get("top500")])
    sheet(wb, "S8b_top_overlap", ["condition", "pair", "top50", "top100", "top500"], rows,
          {"pair": 40})

    # ---- sheet 9: GSE78840 audit -----------------------------------------
    ga = load("gse78840_audit.json")
    gd = load("gse78840_design.json")
    rows = []
    for k, v in ga["variants"].items():
        rows.append(["variant", k, v.get("pearson_with_baseline"), v.get("spearman_with_baseline"),
                     v.get("cross_rho_with_zhu"), v.get("same_source_cross_donor")])
    sh = ga["split_half"]
    for k in ["spearman_between_halves_mean", "pearson_between_halves_mean",
              "sign_agreement_between_halves", "cross_rho_zhu_vs_half_mean"]:
        rows.append(["split_half", k, sh[k], "", "", ""])
    rows.append(["split_half", "spearman_between_halves_q", str(sh["spearman_between_halves_q"]), "", "", ""])
    rows.append(["split_half", "cross_rho_zhu_vs_half_q", str(sh["cross_rho_zhu_vs_half_q"]), "", "", ""])
    for scope in ["full", "halves_mean"]:
        for k, v in gd[scope].items():
            rows.append(["design_" + scope, k, v, "", "", ""])
    for k, v in gd["halves_range"].items():
        rows.append(["design_halves_range", k, str(v), "", "", ""])
    rows.append(["baseline", "max_abs_diff_vs_stored", ga["baseline_vs_stored_maxabs"], "", "", ""])
    rows.append(["baseline", "pearson_vs_stored", ga["baseline_pearson_stored"], "", "", ""])
    rows.append(["design", "n_chips", ga["design"]["n_chips"], "", "", ""])
    rows.append(["design", "n_sections", ga["design"]["n_sections"], "", "", ""])
    rows.append(["design", "n_singleton_chips", ga["design"]["n_singleton_chips"], "", "", ""])
    rows.append(["design", "n_used", ga["n_used"], "", "", ""])
    sheet(wb, "S9_gse78840_audit", ["block", "item", "v1", "v2", "v3", "v4"], rows,
          {"block": 22, "item": 34})

    # ---- sheet 10: nulls / stability -------------------------------------
    rows = [
        ["two_source_target_perm", "p", ex["target_label_perm"]["p"]],
        ["two_source_target_perm", "q05/50/95", str(ex["target_label_perm"]["q"])],
        ["two_source_strata_perm", "p", ex["matched_strata_null"]["p"]],
        ["two_source_strata_perm", "q05/50/95", str(ex["matched_strata_null"]["q"])],
        ["six_source_strata_perm", "p", xs["six_source_matched_null"]["p"]],
        ["six_source_strata_perm", "q05/50/95", str(xs["six_source_matched_null"]["q"])],
        ["six_source_dist", "n", xs["six_source_dist"]["n"]],
        ["six_source_dist", "mean", xs["six_source_dist"]["mean"]],
        ["six_source_dist", "median", xs["six_source_dist"]["median"]],
        ["six_source_dist", "positive_share", xs["six_source_dist"]["positive_share"]],
        ["six_source_dist", "q05/25/75/95", str(xs["six_source_dist"]["q"])],
        ["six_source_lodo", "values", str(ex["leave_one_donor_out_all"])],
        ["six_source_lto", "min/med/max", str(xs["two_source_lto"])],
        ["two_source_lodo", "values", str(xs["two_source_lodo"])],
        ["non_age_ref", "Th2Th1_Ota vs age", str(ex["non_age_reference"]["Th2Th1_Ota"])],
        ["non_age_ref", "Th2Th1_Hollbacker vs age", str(ex["non_age_reference"]["Th2Th1_Hollbacker"])],
        ["external_summary", "Rest", str(xs["external_summary"]["Rest"])],
        ["external_summary", "Stim8hr", str(xs["external_summary"]["Stim8hr"])],
        ["external_summary", "Stim48hr", str(xs["external_summary"]["Stim48hr"])],
    ]
    sheet(wb, "S10_stability_nulls", ["block", "item", "value"], rows,
          {"block": 24, "item": 26, "value": 60})

    # ---- sheets 11-15: genome-scale protocol + constructive methods -----
    sp = load("screen_protocol.json")
    sm = load("screen_method.json")
    sr = load("screen_reliability.json")
    conds = ["Rest", "Stim8hr", "Stim48hr"]
    sig6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]

    rows = []
    for c in conds:
        r = sp["conditions"][c]
        rows.append([c, "n_targets", r["n_targets"], "", "", ""])
        rows.append([c, "cross-source mean (6 age)", r["baseline6"]["mean"], r["baseline6"]["min"], r["baseline6"]["max"], "15 pairs"])
        rows.append([c, "bootstrap 95% CI", str(r["boot_ci95"]), "", "", ""])
        rows.append([c, "gene-strata null mean", r["null_genestrata"]["mean"], r["null_genestrata"]["q95"], r["null_genestrata"]["p"], "600 draws"])
        rows.append([c, "target-label null mean", r["null_targetlabel"]["mean"], r["null_targetlabel"]["q95"], r["null_targetlabel"]["p"], "200 draws"])
        rows.append([c, "metric-alignment corr vs obs", r["metric_alignment"]["corr_metric_vs_obs"], "", "", "C = cov(A)"])
        rows.append([c, "weight-Pearson corr vs obs", r["metric_alignment"]["corr_weightpearson_vs_obs"], "", "", "plain Pearson"])
    sheet(wb, "S11_protocol", ["condition", "quantity", "value", "v2", "v3", "note"], rows,
          {"condition": 10, "quantity": 28, "value": 16, "v2": 12, "v3": 12, "note": 18})

    rows = []
    for c in conds:
        for sn, v in sp["conditions"][c]["schemes"].items():
            rows.append([c, sn, v["mean"], v["min"], v["max"], v["z78"], v["zcima"], v["z275"], v["z271"], v["zSL"]])
    sheet(wb, "S12_screen_schemes", ["condition", "scheme", "mean", "min", "max", "Zhu-78840", "Zhu-CIMA", "Zhu-275067", "Zhu-271896", "Zhu-SoundL"], rows,
          {"condition": 10, "scheme": 14})

    rows = []
    for c in conds:
        for lab, v in sp["conditions"][c]["qc"].items():
            rows.append([c, lab, v["n"], v["mean"], v["min"], v["max"], v["z78"], v["zcima"], v["z275"], v["z271"], v["zSL"]])
    sheet(wb, "S13_screen_qc", ["condition", "stratum", "n_targets", "mean", "min", "max", "Zhu-78840", "Zhu-CIMA", "Zhu-275067", "Zhu-271896", "Zhu-SoundL"], rows,
          {"condition": 10, "stratum": 14})

    rows = []
    for c in conds:
        r = sm["conditions"][c]
        rows.append([c, "raw gene-level", r["raw"]["mean"], r["raw"]["min"], r["raw"]["max"], ""])
        rows.append([c, "module basis", r["module_proj"]["mean"], r["module_proj"]["min"], r["module_proj"]["max"], "10 CD4 age modules"])
        rows.append([c, "random-basis null (mean)", r["random_basis_null"]["mean"], r["random_basis_null"]["q95"], r["random_basis_null"]["p"], "200 matched-size draws"])
        rows.append([c, "Hallmark projection", r["library_proj"]["hallmark"]["mean"], r["library_proj"]["hallmark"]["min"], r["library_proj"]["hallmark"]["max"], "49 sets"])
        rows.append([c, "Reactome projection", r["library_proj"]["reactome"]["mean"], r["library_proj"]["reactome"]["min"], r["library_proj"]["reactome"]["max"], "1347 sets"])
        rows.append([c, "GO BP projection", r["library_proj"]["gobp"]["mean"], r["library_proj"]["gobp"]["min"], r["library_proj"]["gobp"]["max"], "2747 sets"])
        for al, v in r["shrinkage"].items():
            rows.append([c, f"shrinkage alpha={al}", v, "", "", ""])
        rows.append([c, "tier replicated", r["tier_sensitivity"]["replicated"], "", "", "10 modules"])
        rows.append([c, "tier discovery", r["tier_sensitivity"]["discovery"], "", "", "9 modules"])
        rows.append([c, "LOMO min/max", min(r["leave_one_module_out"].values()), max(r["leave_one_module_out"].values()), "", "leave-one-module-out"])
        for tau, v in r["whiten_insample"].items():
            rows.append([c, f"whiten in-sample tau={tau}", v["mean"], v["min"], v["max"], ""])
        for k, v in r["whiten_transfer"].items():
            rows.append([c, "whiten transfer " + k, v, "", "", "C from other condition"])
        for k, v in r["lowrank"].items():
            rows.append([c, f"low-rank SVD k={k}", v, "", "", ""])
        for n in sig6:
            lo = r["loso_z"][n]
            rows.append([c, f"LOSO consensus vs {n}", lo["cons_vs_src"], lo["mean_single"], lo["max_single"], "consensus / mean single / max single"])
            rows.append([c, f"reliability {n}", r["reliability_cross_cond"][n], r["reliability_weights"][sig6.index(n)], "", "cross-condition rho / weight"])
        rows.append([c, "sign agreement share", r["sign_agreement_share"], "", "", "all 6 same sign"])
    sheet(wb, "S14_method", ["condition", "quantity", "value", "v2", "v3", "note"], rows,
          {"condition": 10, "quantity": 30, "value": 14, "v2": 12, "v3": 12, "note": 22})

    rows = []
    for c in conds:
        a = sm["conditions"][c]["anchor"]
        rows.append([c, "n_common", a["n_common"], "", "", ""])
        for n in sig6:
            rows.append([c, f"single {n}", a["single"][n], a["module_proj_single"][n], a["top50_overlap"][n], ""])
        rows.append([c, "consensus z-mean", a["cons_z"], "", a["top50_overlap"]["cons_z"], ""])
        rows.append([c, "consensus rank-mean", a["cons_rank"], "", "", ""])
        rows.append([c, "module-proj consensus", a["module_proj_cons_z"], "", a["top50_overlap"]["module_proj_cons_z"], ""])
        rows.append([c, "reliability-weighted consensus", a["reliability_weighted_cons"], "", a["top50_overlap"].get("reliability_weighted_cons", ""), ""])
        for n, v in a["polarization_anchor"].items():
            rows.append([c, f"polarization anchor {n}", v, "", "", "ota_* coefficients"])
    sheet(wb, "S15_anchor", ["condition", "score", "spearman_with_age_coef", "module_proj_single", "top50_overlap", "note"], rows,
          {"condition": 10, "score": 32, "note": 20})

    # ---- sheets 16-19: v3 upgrades ---------------------------------------
    v3 = load("screen_v3.json")
    rows = []
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        a = v3["conditions"][c]["arcsin"]
        rows.append([c, "raw_r", a["raw_r"], "arcsin closed-form vs observed, 15 pairs"])
        rows.append([c, "raw_rmse", a["raw_rmse"], ""])
        rows.append([c, "raw_mae", a["raw_mae"], ""])
        rows.append([c, "mod_r", a["mod_r"], "module-projected weights"])
        rows.append([c, "mod_rmse", a["mod_rmse"], ""])
        rows.append([c, "mean_pred_raw", a["mean_pred_raw"], "predicted mean"])
        rows.append([c, "mean_pred_mod", a["mean_pred_mod"], "predicted mean (module)"])
    sheet(wb, "S16_arcsin_metric", ["condition", "quantity", "value", "note"], rows,
          {"note": 40})
    rows = []
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        bv = v3["conditions"][c]["basis_variants"]
        for k, v in bv.items():
            rows.append([c, k, v])
    sheet(wb, "S17_basis_variants", ["condition", "variant", "mean_cross_source_spearman"], rows,
          {"variant": 22})
    rows = []
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        for k, v in v3["conditions"][c]["replication_strata"].items():
            rows.append([c, k, v["n"], v["raw"], v["mod"]])
    sheet(wb, "S18_replication_strata", ["condition", "stratum", "n_targets", "raw_mean", "module_proj_mean"], rows,
          {"stratum": 22})
    g = v3["gse271788"]
    rows = []
    for k, v in g["per_donor"].items():
        rows.append(["per_donor_" + k, v["n_targets"], v["raw_mean"], v["raw_min"], v["raw_max"], v["mod_mean"], v["mod_min"], v["mod_max"]])
    for k, v in g["pools"].items():
        rows.append(["pool_" + k, v["n_targets"], v["raw_mean"], v["raw_min"], v["raw_max"], v["mod_mean"], v["mod_min"], v["mod_max"]])
    sheet(wb, "S19_gse271788_panel", ["panel", "n_targets", "raw_mean", "raw_min", "raw_max", "mod_mean", "mod_min", "mod_max"], rows,
          {"panel": 20})
    rows = []
    cd = g["cross_donor_1v3"]
    for j, nm in enumerate(["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]):
        rows.append(["donor1_vs_donor3", nm, cd["raw"][j], cd["mod"][j]])
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        x = g["cross_screen_zhu"][c]
        for j, nm in enumerate(["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]):
            rows.append(["zhu_" + c + "_vs_271788", nm, x["same_sig"][j], x["same_sig_mod"][j]])
    sheet(wb, "S20_gse271788_transfer", ["block", "source", "raw", "module_proj"], rows,
          {"block": 34})

    # ---- sheets 21-24: v4 additional platforms ---------------------------
    v4 = load("screen_v4.json")
    P4 = v4["panels"]
    rows = []
    g218 = P4["GSE218985_crispri_perturbseq"]
    for k, v in g218["per_donor"].items():
        rows.append(["GSE218985_" + k, v["n_targets"], v["n_cells_assigned"], v["mean"], v["min"], v["max"], v["mod_mean"], v["mod_min"], v["mod_max"]])
    v = g218["pooled"]
    rows.append(["GSE218985_pooled", v["n_targets"], "", v["mean"], v["min"], v["max"], v["mod_mean"], v["mod_min"], v["mod_max"]])
    gb = P4["bulk_arrayed_GSE314342"]
    rows.append(["bulk_arrayed_pooled", gb["n_targets"], "", gb["mean"], gb["min"], gb["max"], gb["mod_mean"], gb["mod_min"], gb["mod_max"]])
    for k, v in gb["per_donor_pooled"].items():
        rows.append(["bulk_arrayed_" + k, v["n_targets"], "", v["raw"], "", "", v["mod"], "", ""])
    for k, v in P4["GSE241933_facs_ccr7"]["screens"].items():
        rows.append(["GSE241933_" + k, v["n_genes"], "", v["Rest"]["cons"], "", "", v["Rest"]["cons_mod"], "", ""])
    sheet(wb, "S21_v4_panels", ["panel", "n_targets", "n_cells", "raw_mean", "raw_min", "raw_max", "mod_mean", "mod_min", "mod_max"], rows,
          {"panel": 26})

    rows = []
    for gc, e in P4["GSE276097_facs_il2ra"]["contexts"].items():
        for c in ["Rest", "Stim8hr", "Stim48hr"]:
            rows.append(["GSE276097", gc, c, e[c]["n"], e[c]["cons"], e[c]["cons_mod"], e[c]["p_cons"], e[c]["p_cons_mod"]])
    for nm, e in P4["GSE241933_facs_ccr7"]["screens"].items():
        for c in ["Rest", "Stim8hr", "Stim48hr"]:
            rows.append(["GSE241933", nm, c, e[c]["n"], e[c]["cons"], e[c]["cons_mod"], e[c]["p_cons"], e[c]["p_cons_mod"]])
    sheet(wb, "S22_v4_facs", ["dataset", "context_or_screen", "zhu_condition", "n", "cons_raw", "cons_mod", "p_cons", "p_cons_mod"], rows,
          {"context_or_screen": 30})

    rows = []
    for blk, d in v4["cross_screen"].items():
        for c, e in d.items():
            rows.append([blk, c, e["n"], e.get("consensus_raw", e.get("consensus_raw")), e.get("consensus_mod", ""),
                         e.get("p_consensus_raw", ""), e.get("p_consensus_mod", ""), e.get("top10_overlap", ""),
                         e.get("cross_source_mean_raw", ""), e.get("cross_source_mean_mod", "")])
    sheet(wb, "S23_v4_transfer", ["block", "zhu_condition", "n_shared", "consensus_raw", "consensus_mod", "p_raw", "p_mod", "top10_overlap", "xsource_raw", "xsource_mod"], rows,
          {"block": 24})

    rows = []
    for k, v in g218["top_targets"]["top"]:
        rows.append(["GSE218985_top", k, v])
    for k, v in g218["top_targets"]["bottom"]:
        rows.append(["GSE218985_bottom", k, v])
    for k, v in g218["top_targets"]["top_mod"]:
        rows.append(["GSE218985_top_mod", k, v])
    dd = g218["donor_donor"]
    for j, nm in enumerate(sig6):
        rows.append(["donor_donor_mean_" + nm, "raw", dd["raw_mean_by_source"][j], "mod", dd["mod_mean_by_source"][j]])
    sheet(wb, "S24_v4_gse218985_targets", ["block", "item", "value", "block2", "value2"], rows,
          {"block": 30, "item": 18})

    # ---- sheets 25-31: v5 Jurkat genome-scale replication + independent age anchors ----
    v5 = load("screen_v5.json")
    JU = v5["jurkat"]
    rows = []
    for q in JU["meta"]["qc"]:
        rows.append([q])
    sheet(wb, "S25_v5_jurkat_qc", ["per-channel QC (16 10x channels; single-label hashed cells, guide calls, sig entries)"], rows,
          {"per-channel QC (16 10x channels; single-label hashed cells, guide calls, sig entries)": 120})

    rows = []
    for cn in ["untreated", "activated"]:
        e = JU[cn]
        rows.append([cn, "N_cells", e["N"], "", ""])
        rows.append([cn, "n_targets", JU["meta"]["n_targets"], "", ""])
        rows.append([cn, "median_cells_per_target", e["ncell_median"], "", ""])
        rows.append([cn, "targets_ge10_cells", e["ncell_ge10"], "", ""])
        rows.append([cn, "raw_mean", e["mean"], e["min"], e["max"]])
        rows.append([cn, "raw_boot_ci_lo", e["boot_ci_raw"][0], "", ""])
        rows.append([cn, "raw_boot_ci_hi", e["boot_ci_raw"][1], "", ""])
        rows.append([cn, "mod_mean", e["mod_mean"], e["mod_min"], e["mod_max"]])
        rows.append([cn, "mod_boot_ci_lo", e["boot_ci_mod"][0], "", ""])
        rows.append([cn, "mod_boot_ci_hi", e["boot_ci_mod"][1], "", ""])
        aa = e["arcsin"]
        for k in ["raw_r", "raw_rmse", "mod_r", "mod_rmse", "pred_mean", "pred_mean_mod"]:
            rows.append([cn, "arcsin_" + k, aa[k], "", ""])
        for nk in ["null_genestrata", "null_targetlabel"]:
            nn = e[nk]
            rows.append([cn, nk + "_mean", nn["mean"], nn["q95"], nn["p"]])
        sh = e["split_half"]
        rows.append([cn, "split_half_raw_mean", sh["raw_mean"], "", ""])
        rows.append([cn, "split_half_mod_mean", sh["mod_mean"], "", ""])
        rows.append([cn, "split_half_h1_raw", sh["h1_raw_mean"], "h2_raw", sh["h2_raw_mean"]])
        rows.append([cn, "split_half_h1_mod", sh["h1_mod_mean"], "h2_mod", sh["h2_mod_mean"]])
        for lm, lv in e["lambda_sensitivity"].items():
            rows.append([cn, "lambda_" + lm, lv["mean"], lv["corr_vs_lam1_raw"], lv["corr_vs_lam1_all"]])
        ot = e["ontarget"]
        rows.append([cn, "ontarget_median", ot["median"], ot["median_z"], ot["frac_p05"]])
        rows.append([cn, "ontarget_frac_negative", ot["frac_negative"], ot["n"], ""])
        rows.append([cn, "th2th1_ref_corr", e["th2th1_ref_corr"], "", ""])
    sheet(wb, "S26_v5_jurkat_panel", ["condition", "quantity", "value", "value2", "value3"], rows,
          {"quantity": 30})

    rows = []
    for cn in ["untreated", "activated"]:
        for blk in ["mat", "mod_mat"]:
            M = JU[cn][blk]
            for i in range(6):
                rows.append([cn, blk, sig6[i]] + [M[i][j] for j in range(6)])
    sheet(wb, "S27_v5_jurkat_matrices", ["condition", "matrix", "source"] + sig6, rows,
          {"condition": 12, "matrix": 10})

    rows = []
    for cn in ["untreated", "activated"]:
        tt = JU[cn]["top_targets"]
        for k in ["top", "bottom", "top_mod", "bottom_mod"]:
            for g, v in tt[k]:
                rows.append([cn, k, g, v])
    sheet(wb, "S28_v5_jurkat_targets", ["condition", "list", "target", "consensus_z"], rows,
          {"condition": 12, "list": 10})

    rows = []
    for blk, d in v5["cross_screen"].items():
        for c in ["Rest", "Stim8hr", "Stim48hr"]:
            e = d[c]
            rows.append([blk, c, e["n"], e["same_source_raw_mean"], e["same_source_mod_mean"], e["cross_source_mean_raw"],
                         e["cross_source_mean_mod"], e["consensus_raw"], e["consensus_mod"], e.get("p_consensus_raw", ""),
                         e.get("p_consensus_mod", ""), e.get("top10_overlap", ""), e.get("top10_expected", "")])
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        ct = JU["cond_transfer"]
        rows.append(["jurkat_untreated_vs_activated", c, "", ct["consensus_raw"], ct["consensus_mod"], "", "", "", "", "", "", "", ""])
    sheet(wb, "S29_v5_cross_screen",
          ["block", "zhu_condition", "n_shared", "same_source_raw_mean", "same_source_mod_mean", "xsource_raw", "xsource_mod",
           "consensus_raw", "consensus_mod", "p_raw", "p_mod", "top10_overlap", "top10_expected"], rows,
          {"block": 28})

    rows = []
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        e = v5["convergence"]["GSE218985_x_Zhu"][c]
        for g in e["targets"]:
            rows.append([c, g, e["gse218985_z"][g], e["zhu_cons_z"][g], e["zhu_pct"][g]])
    for c in ["Rest", "Stim8hr", "Stim48hr"]:
        e = v5["convergence"]["GSE218985_x_Zhu"][c]
        rows.append([c, "_spearman_", e["spearman"], e["p"], e["n"]])
        rows.append([c, "_bottom3_shared_", ",".join(e["bottom3_shared"]), "", ""])
        rows.append([c, "_top3_shared_", ",".join(e["top3_shared"]), "", ""])
    sheet(wb, "S30_v5_convergence", ["zhu_condition", "target", "gse218985_cons_z", "zhu_cons_z", "zhu_percentile"], rows,
          {"target": 22})

    rows = []
    for ck, d in v5["anchor"]["vs_signatures"].items():
        for k, v in d.items():
            rows.append(["cohort_vs_signature", ck, k, v])
    for blk, d in v5["anchor"]["vs_anchor_coef"].items():
        for k, v in d.items():
            if k != "n":
                rows.append(["anchor_coef_" + blk, k, "n=" + str(d["n"]), v])
    for c, d in v5["anchor"]["vs_screen_scores"].items():
        for ck, e in d.items():
            if not isinstance(e, dict):
                rows.append(["screen_scores_" + c, ck, "", e])
                continue
            rows.append(["screen_scores_" + c, ck, "cons6", e["cons6"]])
            for k, v in e["single"].items():
                rows.append(["screen_scores_" + c, ck, k, v])
    for c, d in v5["anchor"]["as_extra_source_screen"].items():
        rows.append(["extra_source_screen_" + c, "raw_mean_6", "raw_mean_8", (d["raw_mean_6"], d["raw_mean_8"])])
        rows.append(["extra_source_screen_" + c, "mod_mean_6", "mod_mean_8", (d["mod_mean_6"], d["mod_mean_8"])])
        for k, v in d["new_vs_6_raw"].items():
            rows.append(["extra_source_screen_" + c, k, "new_vs_6_raw", v])
        for k, v in d["new_vs_6_mod"].items():
            rows.append(["extra_source_screen_" + c, k, "new_vs_6_mod", v])
    for sk, d in v5["anchor"]["as_extra_source_panel22"].items():
        for c in ["Rest", "Stim8hr", "Stim48hr"]:
            rows.append(["panel22_" + sk, c, "raw_mean", d[c]["raw_mean"]])
            rows.append(["panel22_" + sk, c, "mod_mean", d[c]["mod_mean"]])
    sheet(wb, "S31_v5_anchor", ["block", "cohort_or_condition", "item", "value"], rows,
          {"block": 30, "cohort_or_condition": 24, "item": 22})

    # ---- sheets 32-37: v6 method alignment (Jurkat), GSE179609 anchor, single-target checks ----
    if (T / "screen_v6.json").exists():
        v6 = load("screen_v6.json")
        J6 = v6["jurkat_v6"]
        rows = []
        for cn in ["untreated", "activated"]:
            r = J6[cn]
            for mk, m in r["models"].items():
                rows.append([cn, mk, "raw_mean", m["mean"], m["boot_ci_raw"][0], m["boot_ci_raw"][1], m["min"], m["max"]])
                rows.append([cn, mk, "mod_mean", m["mod_mean"], m["boot_ci_mod"][0], m["boot_ci_mod"][1], m["mod_min"], m["mod_max"]])
                aa = m["arcsin"]
                rows.append([cn, mk, "arcsin_r", aa["raw_r"], aa["mod_r"], "", aa["raw_rmse"], aa["mod_rmse"]])
                rows.append([cn, mk, "arcsin_pred_mean", aa["pred_mean"], aa["pred_mean_mod"], "", "", ""])
                rows.append([cn, mk, "ontarget_target_median", m["ontarget_target"]["median"], m["ontarget_target"]["frac_negative"], "", "", ""])
                for nk in ["null_genestrata", "null_targetlabel"]:
                    if nk in m:
                        rows.append([cn, mk, nk, m[nk]["mean"], m[nk]["q95"], m[nk]["p"], m[nk]["n"], ""])
            rows.append([cn, "ablation", "max_abs_diff_nopenbase", r["ablation_diff"]["max_abs"], r["ablation_diff"]["mean_abs"], "", "", ""])
            for mk, d in r["corr_vs_v5"].items():
                rows.append([cn, "corr_vs_v5_" + mk, "raw", d["raw"], "mod", d["mod"], "", ""])
            go = r["guide_ontarget"]
            rows.append([cn, "guide_ontarget", "median", go["median"], go["frac_negative"], go["n"], go["iqr"][0], go["iqr"][1]])
            for blk in ["guide_split_half", "channel_split_half"]:
                d = r[blk]
                rows.append([cn, blk, "raw_mean", d["raw_mean"], "mod_mean", d["mod_mean"], d["consensus_raw"], d["consensus_mod"]])
                for k in range(6):
                    rows.append([cn, blk, "raw_" + sig6[k], d["raw"][k], "mod_" + sig6[k], d["mod"][k], "", ""])
                if "half_mean_raw" in d:
                    rows.append([cn, blk, "half_means_raw", d["half_mean_raw"][0], d["half_mean_raw"][1], d["half_mean_mod"][0], d["half_mean_mod"][1], ""])
            rows.append([cn, "th2th1_ref_corr", "", r["th2th1_ref_corr"], "", "", "", ""])
            for g, d in r["named_scm"].items():
                rows.append([cn, "named_scm_" + g, "z", d["z"], "z_mod", d["z_mod"], "", ""])
                dg = r["named_guide_level"][g]
                rows.append([cn, "named_guide_" + g, "z", dg["z"], "pct", dg["pct"], "z_mod", dg["z_mod"]])
            for k in ["top", "bottom"]:
                for g, v in r["top_targets_guide_level"][k]:
                    rows.append([cn, "guide_level_" + k, g, v, "", "", "", ""])
        sheet(wb, "S32_v6_jurkat_methods",
              ["condition", "model_or_block", "quantity", "value", "value2", "value3", "value4", "value5"], rows,
              {"model_or_block": 28, "quantity": 26})

        rows = []
        for cn in ["untreated", "activated"]:
            for mk in ["scmageck_capsule", "guide_level_lam1"]:
                for blk in ["mat", "mod_mat"]:
                    M = J6[cn]["models"][mk][blk]
                    for i in range(6):
                        rows.append([cn, mk, blk, sig6[i]] + [M[i][j] for j in range(6)])
        sheet(wb, "S33_v6_jurkat_matrices", ["condition", "model", "matrix", "source"] + sig6, rows,
              {"condition": 12, "model": 20, "matrix": 10})

        rows = []
        for mk, d in J6["cond_transfer"].items():
            for c in d["same_source_raw"]:
                rows.append(["cond_transfer_" + mk, c, "same_source_raw", "same_source_mod", d["same_source_raw"][c], d["same_source_mod"][c]])
            rows.append(["cond_transfer_" + mk, "consensus", "raw", "mod", d["consensus_raw"], d["consensus_mod"]])
        sheet(wb, "S34_v6_jurkat_transfer", ["block", "condition_or_item", "metric", "metric2", "value", "value2"], rows,
              {"block": 34})

        AN = v6["anchor_gse179609"]
        rows = [[k, v] for k, v in AN["meta"].items()]
        sheet(wb, "S35_v6_gse179609_meta", ["item", "value"], rows, {"item": 20, "value": 110})

        rows = []
        for sub in ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]:
            s = AN[sub]
            rows.append([sub, "_design_", f"{s['n_young']} young vs {s['n_old']} old; UPenn n={s['n_UPenn']}; ages young {s['age_range_young']} old {s['age_range_old']}", "", ""])
            c = s["corr_vs_signatures"]
            for vk in ["old_minus_young", "age10", "age10_adj", "old_minus_young_UPenn_only", "gene_age_spearman"]:
                for k, v in c[vk].items():
                    rows.append([sub, "vs_signature_" + vk, k, v])
            for vk, d in c["vs_anchor_coef"].items():
                for k, v in d.items():
                    rows.append([sub, "vs_anchor_coef_" + vk, k, f"rho={v['rho']} p={v['p']} n={v['n']}"])
            for cnd, d in c["vs_screen_scores"].items():
                for vk, e in d.items():
                    if not isinstance(e, dict):
                        continue
                    rows.append([sub, f"vs_screen_{cnd}_{vk}", "cons6", f"{e['cons6']} (p={e['p_cons6']})"])
                    for k, v in e["single"].items():
                        rows.append([sub, f"vs_screen_{cnd}_{vk}", k, v])
            for g, d in c["markers"].items():
                rows.append([sub, "marker", g, f"old-young={d['old_minus_young']} adj={d['age10_adj']} rho_age={d['rho_age']}"])
        sheet(wb, "S36_v6_gse179609", ["subset", "block", "item", "value"], rows,
              {"subset": 16, "block": 32, "item": 20, "value": 46})

        rows = []
        for sub, d in AN["as_extra_source_screen"].items():
            for cnd in ["Rest", "Stim8hr", "Stim48hr"]:
                e = d[cnd]
                rows.append([sub, cnd, e["raw_mean_6"], e["raw_mean_7"], e["mod_mean_6"], e["mod_mean_7"],
                             e["panel22_raw_mean_6"], e["panel22_raw_mean_7"], e["panel22_mod_mean_6"], e["panel22_mod_mean_7"],
                             e["new_vs_6_raw"].get("GSE179609_" + sub, ""), e["new_vs_6_mod"].get("GSE179609_" + sub, "")])
        sheet(wb, "S37_v6_gse179609_extra",
              ["subset", "zhu_condition", "raw6", "raw7", "mod6", "mod7", "p22_raw6", "p22_raw7", "p22_mod6", "p22_mod7", "new_vs_6_raw", "new_vs_6_mod"],
              rows, {"subset": 18})

        ST = v6["single_target"]
        rows = []
        oe = ST["GSE218986_BATF3_OE"]
        for k in ["n_genes", "n_donors", "batf3_self_log2fc", "donor_consistent_frac", "n_de_p05", "n_de_p05_expected"]:
            rows.append(["GSE218986_BATF3_OE", "_meta_", k, oe[k], ""])
        for k, v in oe["vs_signatures"].items():
            rows.append(["GSE218986_BATF3_OE", "vs_signature", k, v, oe["p_vs_sig"].get(k, "")])
        for cnd, d in oe["vs_screen"].items():
            rows.append(["GSE218986_BATF3_OE", "vs_screen_consensus", cnd, d["cons"], d["p"]])
        for k in ["top_up", "top_down"]:
            for g, v in oe[k]:
                rows.append(["GSE218986_BATF3_OE", k, g, v, ""])
        for tp in ["24h", "72h"]:
            d = ST["GSE174809_BATF_KD"][tp]
            rows.append(["GSE174809_BATF_KD", tp, "batf_self_log2fc", d["batf_self_log2fc"], ""])
            rows.append(["GSE174809_BATF_KD", tp, "n_de_p05", d["n_de_p05"], d["n_de_p05_expected"]])
            for k, v in d["vs_signatures"].items():
                rows.append(["GSE174809_BATF_KD", tp + "_vs_signature", k, v, d["p_vs_Zhu"] if k == "Zhu_OneK1K" else ""])
            for cnd, e in d["vs_screen"].items():
                rows.append(["GSE174809_BATF_KD", tp + "_vs_screen_consensus", cnd, e["cons"], e["p"]])
            for k in ["top_up", "top_down"]:
                for g, v in d[k]:
                    rows.append(["GSE174809_BATF_KD", tp + "_" + k, g, v, ""])
        s7 = ST["Arce_S7_activation"]
        for cnd, d in s7["vs_screen"].items():
            for st, e in d["per_state"].items():
                rows.append(["Arce_S7_activation", cnd, st, e["rho"], e["p"]])
        for g, d in s7["deltas"].items():
            rows.append(["Arce_S7_activation_delta_vs_NT", "deltas", g, str(d), ""])
        rows.append(["Arce_S7_vs_GSE218985_shared4", "targets", ",".join(s7["vs_GSE218985_shared4"]["targets"]),
                     str(s7["vs_GSE218985_shared4"]["spearman"]), ""])
        rows.append(["Arce_S1_equals_GSE276097", "n_shared", ST["Arce_S1_equals_GSE276097"]["n_shared"],
                     ST["Arce_S1_equals_GSE276097"]["identical_values"], ST["Arce_S1_equals_GSE276097"]["note"]])
        sheet(wb, "S38_v6_single_target", ["dataset", "block", "item", "value", "value2"], rows,
              {"dataset": 30, "block": 26, "item": 22, "value": 40, "value2": 30})

        PR = json.loads((T / "screen_v6_gse278572.json").read_text(encoding="utf-8"))
        rows = []
        for st in PR["meta"]["states"]:
            e = PR[st]
            rows.append(["summary", st, "n_cells", e["n_cells"], ""])
            rows.append(["summary", st, "n_targets", e["n_targets"], ""])
            rows.append(["summary", st, "ncell_min", e["ncell_min"], ""])
            rows.append(["summary", st, "ncell_median", e["ncell_median"], ""])
            rows.append(["summary", st, "raw_mean", e["raw_mean"], e["boot_ci_raw"]])
            rows.append(["summary", st, "raw_min_max", e["raw_min"], e["raw_max"]])
            rows.append(["summary", st, "mod_mean", e["mod_mean"], e["boot_ci_mod"]])
            rows.append(["summary", st, "mod_min_max", e["mod_min"], e["mod_max"]])
            rows.append(["summary", st, "th2th1_ref_corr", e["th2th1_ref_corr"], ""])
            for k, v in e["per_source_raw"].items():
                rows.append(["per_source_raw", st, k, v, ""])
            for k, v in e["per_source_mod"].items():
                rows.append(["per_source_mod", st, k, v, ""])
            for k, v in e["ontarget"]["values"].items():
                rows.append(["ontarget", st, k, v, ""])
            rows.append(["ontarget_summary", st, "median", e["ontarget"]["median"], e["ontarget"]["frac_negative"]])
            for k, v in e["null_gene_perm"].items():
                rows.append(["null_gene_perm", st, k, v, ""])
            for k, v in e["arcsin"].items():
                rows.append(["arcsin", st, k, v, ""])
            for k, v in e.get("guide_repro", {}).items():
                rows.append(["guide_repro", st, k, str(v), ""])
            for cn, d in e["vs_zhu_screen"].items():
                rows.append(["vs_zhu_screen", st, cn + "_cons_raw", d["cons_raw"], d["p_raw"]])
                rows.append(["vs_zhu_screen", st, cn + "_cons_mod", d["cons_mod"], d["p_mod"]])
                rows.append(["vs_zhu_screen", st, cn + "_n", d["n"], ""])
                for k, v in d["per_source_raw"].items():
                    rows.append(["vs_zhu_screen_per_source_raw", st, cn, k, v])
                for k, v in d["per_source_mod"].items():
                    rows.append(["vs_zhu_screen_per_source_mod", st, cn, k, v])
            rows.append(["vs_gse218985", st, "n", e["vs_gse218985"]["n"], ""])
            rows.append(["vs_gse218985", st, "raw", e["vs_gse218985"]["raw"], e["vs_gse218985"]["mod"]])
            rows.append(["vs_arce_S7_same_state", st, "n", e["vs_arce_S7_same_state"]["n"], ""])
            rows.append(["vs_arce_S7_same_state", st, "raw", e["vs_arce_S7_same_state"]["raw"], e["vs_arce_S7_same_state"]["mod"]])
            for g, v in e["consensus_z_mean"].items():
                rows.append(["consensus_z_mean", st, g, v, ""])
            for g, v in e["consensus_z_mod_mean"].items():
                rows.append(["consensus_z_mod_mean", st, g, v, ""])
            for g, d in e["target_effect_vs_sig"].items():
                rows.append(["target_effect_sd", st, g, d["effect_sd"], d["z_mean_six"]])
                for k, v in d["rho"].items():
                    rows.append(["target_effect_vs_sig", st, g, k, v])
                for k, v in d["rho_th2th1"].items():
                    rows.append(["target_effect_vs_th2th1", st, g, k, v])
            for g, v in e["top_targets"]:
                rows.append(["top_targets", st, g, v, ""])
            for g, v in e["bottom_targets"]:
                rows.append(["bottom_targets", st, g, v, ""])
        for k, v in PR["cross_state_transfer"].items():
            rows.append(["cross_state_transfer", k, "raw_mean", v["raw_mean"], v["mod_mean"]])
            for i, s_ in enumerate(v["raw"]):
                rows.append(["cross_state_transfer_raw", k, sig6[i] if i < len(sig6) else str(i), s_, v["mod"][i]])
        sheet(wb, "S39_v6_gse278572_primary_cd4", ["block", "state_or_item", "item", "value", "value2"], rows,
              {"block": 30, "state_or_item": 30, "item": 30, "value": 34, "value2": 34})

    wb.save(OUT)
    print("wrote", OUT, "sheets:", wb.sheetnames)

    # ---- sheet 40: v7 hierarchy / reliability / EB / simulation (appended in place) ----
    if (T / "screen_v7.json").exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "67_xlsx_v7.py")], check=True)

    # ---- sheet 41: v8 robustness / sensitivity (appended in place) ----
    if (T / "screen_v8.json").exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "70_xlsx_v8.py")], check=True)


if __name__ == "__main__":
    main()
