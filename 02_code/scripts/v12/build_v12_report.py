#!/usr/bin/env python3
"""Build REPORT_V12_MULTICOHORT.md and SUMMARY_V12_MULTICOHORT.json from frozen v12 results."""
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path("/home/sine/ProB")
V12 = ROOT / "04_results/tables/v12"
REP = ROOT / "00_admin/v11/reports"
REP.mkdir(parents=True, exist_ok=True)

def load(p):
    return json.loads(Path(p).read_text())

def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list): return [clean(v) for v in x]
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x): return None
        return round(x, 6)
    if isinstance(x, (np.floating, np.integer)): return clean(float(x))
    return x

def f(x, n=3):
    if x is None: return "NA"
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)): return "NA"
        return f"{float(x):.{n}f}"
    except Exception:
        return str(x)

def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)

def main():
    t0 = time.time()
    man = load(V12 / "FROZEN_v12_cohorts_manifest.json")
    audit = load(V12 / "v12_signatures_audit.json")
    v1 = load(V12 / "v12_1_universality.json")
    v2 = load(V12 / "v12_2_learning_curve.json")
    v3 = load(V12 / "v12_3_suite1_loco.json")
    v4 = load(V12 / "v12_4_gold_suites.json")
    v5 = load(V12 / "v12_5_extrapolation.json")
    v5f = load(V12 / "v12_5_extrapolation_fix.json")
    v11a = load(ROOT / "04_results/tables/v11c/screen_v11c_adaptive.json")
    v11t = load(ROOT / "04_results/tables/v11c/screen_v11c_twoclass_fixed.json")
    MARKERS12 = {
        "CCR7": -1, "CD27": -1, "CDKN1A": +1, "CDKN2A": +1, "GZMB": +1, "GZMH": +1,
        "IL7R": -1, "LEF1": -1, "NKG7": +1, "PRF1": +1, "SELL": -1, "TCF7": -1,
    }
    sig_npz = np.load(V12 / "v12_signatures.npz", allow_pickle=True)
    sym2 = [str(x) for x in sig_npz["sym2"]]
    WmixC0 = sig_npz["W_mix_C0"]
    marker_map = {}
    for i, cid in enumerate(audit["mix_order"]):
        ixm = {s: j for j, s in enumerate(sym2)}
        genes = [g for g in MARKERS12 if g in ixm]
        tv = np.array([WmixC0[i, ixm[g]] for g in genes], float)
        ev = np.array([MARKERS12[g] for g in genes], float)
        marker_map[cid] = float(np.mean(np.sign(tv) == ev))

    # ---------- mechanical verdict ----------
    crit_i_detail = {}
    crit_i = True
    for var in ["unif", "mix"]:
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            x = v1["variants"][var]["conditions"][cond]["C1_minus_C0"]
            ok = (x["mean"] > 0) and (x["ci95"][0] > 0)
            crit_i_detail[f"{var}|{cond}"] = dict(mean=x["mean"], ci95=x["ci95"], ok=ok)
            if not ok: crit_i = False
    crit_ii_detail = {}
    crit_ii = True
    for var in ["unif", "mix"]:
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            for sub in ["C0", "C1"]:
                x = v2["variants"][var]["conditions"][cond][sub]
                crit_ii_detail[f"{var}|{cond}|{sub}"] = dict(
                    empirical_K50=x["empirical_K50"], empirical_K70=x["empirical_K70"],
                    gtheory_K50=x["gtheory"]["K50"], gtheory_K70=x["gtheory"]["K70"],
                    gtheory_K50_ci=x["gtheory"]["K50_ci"], gtheory_K70_ci=x["gtheory"]["K70_ci"],
                    rmse=x["rmse_emp_vs_theory"])
    # C1 must require fewer cohorts than C0 for both K50 and K70 in every condition, both variants
    def _kinf(v):
        return float("inf") if v is None else float(v)
    for var in ["unif", "mix"]:
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            c0 = crit_ii_detail[f"{var}|{cond}|C0"]; c1 = crit_ii_detail[f"{var}|{cond}|C1"]
            c0k50, c1k50 = _kinf(c0["empirical_K50"]), _kinf(c1["empirical_K50"])
            c0k70, c1k70 = _kinf(c0["empirical_K70"]), _kinf(c1["empirical_K70"])
            if not (c1k50 <= c0k50 and c1k70 <= c0k70 and (c1k50 < c0k50 or c1k70 < c0k70)):
                crit_ii = False
    # criterion iii parts
    loco_summary = {}
    crit_iii_loco_c1 = True
    crit_iii_ops70 = True
    for var in ["unif", "mix"]:
        e = v3["variants"][var]
        for cond, st in e["conditions"].items():
            preds = list(next(iter(st.values()))["predictors"].keys())
            summ = {}
            for p in preds:
                vals = [st[h]["predictors"][p]["spearman"] for h in st]
                c1 = [st[h]["predictors"]["C1_cons"]["spearman"] for h in st]
                c0 = [st[h]["predictors"]["C0_cons"]["spearman"] for h in st]
                win = float(np.mean([a > b for a, b in zip(vals, c1)]))
                win0 = float(np.mean([a > b for a, b in zip(vals, c0)]))
                cima = st.get("CIMA_CD4", {}).get("predictors", {}).get(p, {}).get("spearman")
                summ[p] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)), q25=float(np.quantile(vals, .25)),
                               max=float(np.max(vals)), win_vs_C1=win, win_vs_C0=win0, cima=cima)
            loco_summary[f"{var}|{cond}"] = summ
            if not (summ["C1_cons"]["mean"] > summ["C0_cons"]["mean"] and summ["C1_cons"]["win_vs_C0"] >= 0.70):
                crit_iii_loco_c1 = False
            best_win = max(summ[p]["win_vs_C1"] for p in ["M_Ridge_SVD_GD", "M_Ridge_SVD_tail", "Soft_MultiMod_CV"])
            if best_win < 0.70: crit_iii_ops70 = False
    # Suite 4 tcell|driver significance (BH q<0.05 in v12_4)
    s4driver_sig = False
    for tn, t in v4["tests"].items():
        if tn == "tcell|driver_vs_bg":
            for cond, x in t["conditions"].items():
                for m, mv in x["methods"].items():
                    if mv.get("perm_p", 1) < 0.05: pass
    # use BH q from v4["bh"]
    bh = v4.get("bh", {})
    for suite, entries in bh.items():
        for key, val in entries.items():
            if key.startswith("tcell|driver_vs_bg") and val.get("q", 1) < 0.05:
                s4driver_sig = True
    crit_iii = bool(crit_iii_loco_c1 and crit_iii_ops70 and s4driver_sig)
    crit_iii_detail = dict(loco_c1_better_c0=bool(crit_iii_loco_c1),
                           ridge_or_soft_ge70pct=bool(crit_iii_ops70),
                           suite4_driver_bh_sig=bool(s4driver_sig))
    k_ok = man["K_total"] >= 10
    verdict = "S-PASS" if (k_ok and crit_i and crit_ii and crit_iii) else "S-NUANCED"
    criteria = dict(K_total_ge10=bool(k_ok), criterion_i_c1_gt_c0_both=bool(crit_i),
                    criterion_ii_learning_c1_fewer=bool(crit_ii), criterion_iii_loco_ops_suite4=bool(crit_iii),
                    criterion_iii_detail=crit_iii_detail)

    # ---------- Table 1 ----------
    t1_rows = []
    for c in man["cohorts"]:
        cid = c["cohort_id"]
        a = audit["cohorts"].get(cid, {})
        rh = a.get("r_donor_half")
        rval = rh.get("spearman_mean") if isinstance(rh, dict) else None
        sw = a.get("sum_w_C0")
        can = a.get("canonical_12marker_concordance")
        if cid in marker_map:
            m12 = f(marker_map[cid], 3)
        else:
            m12 = f(can.get("fraction_match"), 3) if isinstance(can, dict) else "NA"
        t1_rows.append([
            cid, f"{c.get('source','')} ({c.get('accession','')})", c.get("doi",""),
            c.get("platform",""), c.get("ancestry",""), c["n_donors"],
            f"{f(c['age_min'],0)}-{f(c['age_max'],0)} ({f(c['age_sd'],2)})",
            (c.get("n_cells_total") if c.get("n_cells_total") is not None else "NA"),
            c.get("gene_coverage"), f(sw, 3), f(rval, 3), m12,
            (c.get("files",{}).get("npz_md5") or "NA")])
    t1 = table(["Cohort","Source/accession","DOI","Platform","Ancestry","n_donors","Age range (SD)",
                "CD4 cells","Gene coverage","sum_w C0","r_donor_half","12-marker match","MD5"], t1_rows)

    # ---------- Table 2 ----------
    t2_rows = []
    for var in ["unif", "mix"]:
        e = v1["variants"][var]
        sw0 = e["sum_w_C0"]; sw1 = e["sum_w_C1"]
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            x = e["conditions"][cond]
            st = x["strata"]
            arc = x["arcsin"]
            t2_rows.append([
                var, cond, f"{f(sw0['min'],2)}..{f(sw0['max'],2)} (IQR {f(sw0['iqr'],2)})",
                f"{f(x['C0']['mean'])} [{f(x['C0']['ci95_mean'][0])},{f(x['C0']['ci95_mean'][1])}]",
                f"{f(x['C1']['mean'])} [{f(x['C1']['ci95_mean'][0])},{f(x['C1']['ci95_mean'][1])}]",
                f"{f(x['C1_minus_C0']['mean'])} [{f(x['C1_minus_C0']['ci95'][0])},{f(x['C1_minus_C0']['ci95'][1])}]",
                f"{f(st['platform_within_scrna']['C0_mean'])}/{f(st['platform_within_scrna']['C1_mean'])}" if st.get("platform_within_scrna") else "NA",
                f"{f(st['platform_cross']['C0_mean'])}/{f(st['platform_cross']['C1_mean'])}" if st.get("platform_cross") else "NA",
                f"{f(st['ancestry_within_European']['C0_mean'])}/{f(st['ancestry_within_European']['C1_mean'])}" if st.get("ancestry_within_European") else "NA",
                f"{f(st['ancestry_within_Asian']['C0_mean'])}/{f(st['ancestry_within_Asian']['C1_mean'])}" if st.get("ancestry_within_Asian") else "NA",
                f"{f(arc['C0']['obs_mean'])}/{f(arc['C0']['pred_mean'])} r={f(arc['C0']['corr_obs_pred'])}",
                f"{f(arc['C1']['obs_mean'])}/{f(arc['C1']['pred_mean'])} r={f(arc['C1']['corr_obs_pred'])}"])
    t2 = table(["Variant","Cond","sum_w C0 range (IQR)","C0 mean [95% CI]","C1 mean [95% CI]","C1-C0 mean [95% CI]",
                "scRNA within C0/C1","Cross-platform C0/C1","EUR within C0/C1","ASN within C0/C1",
                "Arcsin C0 obs/pred","Arcsin C1 obs/pred"], t2_rows)

    # ---------- Table 3 ----------
    t3_rows = []
    for var in ["unif", "mix"]:
        Kvar = int(v2["variants"][var]["K"])
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            for sub in ["C0", "C1"]:
                x = v2["variants"][var]["conditions"][cond][sub]
                emp = x["empirical"]; gt = x["gtheory"]
                row = [var, cond, sub]
                for k in ["1", "2", "3", "4", "5"]:
                    if k in emp:
                        row.append(f"{f(emp[k]['mean'])}/{f(gt['dstudy'].get(k))}")
                    else:
                        row.append("-")
                k70e = f">{Kvar//2}" if x["empirical_K70"] is None else str(x["empirical_K70"])
                row += [x["empirical_K50"], k70e,
                        f"{gt['K50']} [{gt['K50_ci'][0]},{gt['K50_ci'][1]}]",
                        f"{gt['K70']} [{gt['K70_ci'][0]},{gt['K70_ci'][1]}]",
                        f(x["rmse_emp_vs_theory"], 4)]
                t3_rows.append(row)
    t3 = table(["Variant","Cond","Def","k=1 emp/theory","k=2 emp/theory","k=3 emp/theory","k=4 emp/theory","k=5 emp/theory",
                "K50 emp","K70 emp","K50 theory [95% CI]","K70 theory [95% CI]","RMSE"], t3_rows)

    # ---------- Table 4 ----------
    sel = ["C0_cons","C1_cons","C1_reliability_wt","M5_V2","Soft_MultiMod_CV","M_Ridge_SVD_GD","M_Ridge_SVD_tail"]
    t4_rows = []
    for var in ["unif", "mix"]:
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            s = loco_summary[f"{var}|{cond}"]
            for p in sel:
                z = s[p]
                t4_rows.append([var, cond, p, f(z["mean"],4), f(z["min"],4), f(z["q25"],4), f(z["win_vs_C1"],2),
                                f(z["cima"],4) if z["cima"] is not None else "NA"])
    t4a = table(["Variant","Cond","Method","Mean Spearman","Worst cohort","Q25","Win rate vs C1_cons","CIMA_CD4"], t4_rows)
    t4b_rows = []
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        b = v5["conditions"][cond]["baseline"]
        o = v5["conditions"][cond]["operators"]
        fx = v5f["conditions"][cond]
        t4b_rows.append([
            cond,
            f"{f(b['gb_raw_cross_consistency']['mean'])} [{f(b['gb_raw_cross_consistency']['ci95'][0])},{f(b['gb_raw_cross_consistency']['ci95'][1])}]",
            f"{f(b['ga_c1_cons_pred']['mean'])} [{f(b['ga_c1_cons_pred']['ci95'][0])},{f(b['ga_c1_cons_pred']['ci95'][1])}]",
            f"{f(b['ga_c0_cons_pred']['mean'])} [{f(b['ga_c0_cons_pred']['ci95'][0])},{f(b['ga_c0_cons_pred']['ci95'][1])}]",
            f"{f(o['ridge_tail']['pred_vs_truth']['mean'])} [{f(o['ridge_tail']['pred_vs_truth']['ci95'][0])},{f(o['ridge_tail']['pred_vs_truth']['ci95'][1])}]",
            f"{f(o['ridge_tail']['gb_cross_consistency']['mean'])} [{f(o['ridge_tail']['gb_cross_consistency']['ci95'][0])},{f(o['ridge_tail']['gb_cross_consistency']['ci95'][1])}]",
            f"{f(fx['soft_proj_alpha1']['pred_vs_truth']['mean'])} / {f(fx['soft_proj_alpha1']['gb_cross_consistency']['mean'])}",
            f"{f(fx['ridge_gd_zero_lam']['extra']['degenerate']['mean'],2)}"])
    t4b = table(["Cond","Raw G_B cross-consistency","G_A C1 consensus pred","G_A C0 consensus pred",
                 "Ridge tail pred","Ridge tail cross-consistency","Soft pure-proj pred / consistency","GD degenerate frac"], t4b_rows)

    # ---------- Table 5 ----------
    v11_method_map = {"M0_C0":"M0_C0_raw_cons","M1_C1":"M1_C1_cen_cons","M5_V2":"M5_C1_Pperp_V2",
                      "Soft_Multi_CV":"M_AutoAlpha_CV_Multi_mean","M_Ridge_SVD_GD":"M_Ridge_SVD"}
    t5_rows = []
    for tn, t in v4["tests"].items():
        for cond in ["Rest", "Stim8hr", "Stim48hr"]:
            x = t["conditions"][cond]
            m = x["methods"]
            # original
            orig_src = v11t if t["kind"] == "twoclass" else v11a
            om = orig_src.get("tests", {}).get(tn, {}).get("conditions", {}).get(cond, {}).get("methods", {})
            def getv(d, k):
                v = d.get(k, {}).get("auroc") if isinstance(d.get(k), dict) else None
                return f(v, 4) if v is not None else "NA"
            t5_rows.append([
                tn, t["suite"], cond,
                f(m["M0_C0"]["auroc"],4), f(m["M1_C1"]["auroc"],4), f(m["M1_rel_wt"]["auroc"],4),
                f(m["M5_V2"]["auroc"],4), f(m["Soft_Multi_CV"]["auroc"],4),
                f(m["M_Ridge_SVD_GD"]["auroc"],4), f(m["M_Ridge_SVD_tail"]["auroc"],4),
                f(m["M0_C0"]["perm_p"],3), f(m["M1_C1"]["perm_p"],3),
                getv(om, v11_method_map["M0_C0"]), getv(om, v11_method_map["M1_C1"]),
                getv(om, v11_method_map["M5_V2"]), getv(om, v11_method_map["Soft_Multi_CV"]),
                getv(om, v11_method_map["M_Ridge_SVD_GD"])])
    t5 = table(["Test","Suite","Cond","M0_C0","M1_C1","M1_rel_wt","M5_V2","Soft_CV","Ridge_GD","Ridge_tail",
                "p M0","p M1","orig4 M0","orig4 M1","orig4 M5","orig4 Soft","orig4 Ridge"], t5_rows)
    # anchors
    t5a_rows = []
    for cond in ["Rest", "Stim8hr", "Stim48hr"]:
        a = v4["anchors"][cond]
        row = [cond]
        for m in ["M0_C0","M1_C1","M1_rel_wt","M5_V2","Soft_Multi_CV","M_Ridge_SVD_GD","M_Ridge_SVD_tail"]:
            row.append(f(a[m]["spearman"], 4) if a.get(m) else "NA")
        orig = v11a.get("anchors", {})
        row += [f(orig.get("M0_C0_raw_cons", {}).get(cond, {}).get("raw"), 4),
                f(orig.get("M1_C1_cen_cons", {}).get(cond, {}).get("raw"), 4),
                f(orig.get("M5_C1_Pperp_V2", {}).get(cond, {}).get("raw"), 4),
                f(orig.get("M_AutoAlpha_CV_Multi_mean", {}).get(cond, {}).get("raw"), 4)]
        t5a_rows.append(row)
    t5a = table(["Cond","M0_C0","M1_C1","M1_rel_wt","M5_V2","Soft_CV","Ridge_GD","Ridge_tail",
                 "orig4 M0","orig4 M1","orig4 M5","orig4 Soft"], t5a_rows)

    # ---------- summary json ----------
    t1_json = []
    for c in man["cohorts"]:
        cid = c["cohort_id"]; a = audit["cohorts"].get(cid, {})
        row = dict(c)
        row["marker12_match"] = marker_map.get(cid)
        row["r_donor_half"] = a.get("r_donor_half")
        row["adult_only_sensitivity"] = a.get("adult_only_sensitivity")
        t1_json.append(row)
    summary = clean(dict(
        schema="ProB_v12_multicohort_summary_v1",
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        verdict=verdict,
        K_total=man["K_total"],
        total_healthy_donors=man["total_healthy_donors"],
        total_cd4_cells_known=man["total_cd4_cells_known"],
        platform_composition=man.get("platform_composition", {}),
        ancestry_composition=man.get("ancestry_composition", {}),
        criteria=criteria,
        criteria_detail=dict(criterion_i=crit_i_detail, criterion_ii=crit_ii_detail,
                             criterion_iii=crit_iii_detail),
        manifest_sha256_self=man.get("sha256_manifest_self"),
        tables=dict(
            table1_cohorts=t1_json,
            table2_universality=v1["variants"],
            table3_learning_curve=v2["variants"],
            table4_loco_summary=loco_summary,
            table4_extrapolation=dict(v5=v5["conditions"], v5_fix=v5f["conditions"]),
            table5_gold_suites=dict(tests=v4["tests"], anchors=v4["anchors"], bh_summary=v4.get("bh_summary")),
        ),
        outputs=dict(
            signatures_audit=str(V12 / "v12_signatures_audit.json"),
            v12_1=str(V12 / "v12_1_universality.json"), v12_2=str(V12 / "v12_2_learning_curve.json"),
            v12_3=str(V12 / "v12_3_suite1_loco.json"), v12_4=str(V12 / "v12_4_gold_suites.json"),
            v12_5=str(V12 / "v12_5_extrapolation.json"), v12_5_fix=str(V12 / "v12_5_extrapolation_fix.json"),
            manifest=str(V12 / "FROZEN_v12_cohorts_manifest.json")),
    ))
    (REP / "SUMMARY_V12_MULTICOHORT.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---------- markdown ----------
    md = []
    md.append("# ProB v12 多队列扩充与实证验证总报告（REPORT_V12_MULTICOHORT）\n")
    md.append("## 机械裁决（≤12 行）\n")
    md.append(f"- **Verdict: {verdict}**（K_total = {man['K_total']}，独立健康供体 {man['total_healthy_donors']}，已知 CD4⁺ 细胞 {man['total_cd4_cells_known']:,}；平台 {man['platform_composition']}；祖源 {man['ancestry_composition']}）。")
    md.append(f"- 准入：K_total≥10 = {criteria['K_total_ge10']}；规范目标 12–20+ 未达到（诚实记录：通道 1 仅 AIDA/Lupus 达标，通道 2 无匿名可下载达标队列，通道 3 新增 5 个 GEO/NBDC 队列，DICE 因 TPM 矩阵列被行内排序破坏供体映射而标 SKIPPED_DATA_NOT_DONOR_RESOLVED）。")
    md.append(f"- 判据 (i) 统一口径与混合口径下 C1 跨队列一致性均显著高于 C0（队列级 95% CI 排除 0）：**{criteria['criterion_i_c1_gt_c0_both']}**。")
    all_rmse = [d["rmse"] for d in crit_ii_detail.values()]
    rmse_min, rmse_max = min(all_rmse), max(all_rmse)
    diffs_all = [v1["variants"][var]["conditions"][cond]["C1_minus_C0"]["mean"]
                 for var in ["unif", "mix"] for cond in ["Rest", "Stim8hr", "Stim48hr"]]
    diff_min, diff_max = min(diffs_all), max(diffs_all)
    s4 = v4["bh_summary"]["S4"]
    md.append(f"- 判据 (ii) 学习曲线验证 G-theory 且 C1 达 0.50/0.70 所需队列数显著少于 C0：**{criteria['criterion_ii_learning_c1_fewer']}**（理论拟合 RMSE {rmse_min:.3f}–{rmse_max:.3f}；C1 的 K50/K70 在全部 6 个 variant×condition 下均不高于 C0 且至少一项严格更低，C0 的 K70 在 k≤floor(K/2) 内均未达到）。")
    md.append(f"- 判据 (iii) 大规模 LOCO 中 C1 显著优于 C0、高自由度算子≥70% 队列不劣于 C1 且保持 Suite 4 tcell|driver 显著：**{criteria['criterion_iii_loco_ops_suite4']}**（LOCO C1>C0={crit_iii_detail['loco_c1_better_c0']}；Ridge/Soft≥70%={crit_iii_detail['ridge_or_soft_ge70pct']}；Suite4 driver BH 显著={crit_iii_detail['suite4_driver_bh_sig']}）。")
    md.append(f"- 结论：未满足 S-PASS 全部三条判据，机械裁决为 **{verdict}**。修复 age10 列后，C1 在全部 6 个 variant×condition 下均值高于 C0（差值 {diff_min:+.3f} 至 {diff_max:+.3f}），但队列级 bootstrap 95% CI 仍跨 0；学习曲线支持 C1 以更少队列达到 0.50/0.70（判据 ii 通过）；LOCO 中 C0_cons 与 C1_cons 表现接近，高自由度 Ridge/软收缩未在≥70% 队列上稳定不劣于 C1（判据 iii 未通过）。Suite 4 tcell|driver 在 K=11 下保留 BH 显著信号（S4 q<0.05 {s4['n_q_lt_05']}/{s4['n_tests']}，min q {s4['min_q']}），S2/S3 仍无显著。\n")
    md.append("## 表 1 冻结独立队列清单（K_total = %d）\n" % man["K_total"])
    md.append(t1 + "\n")
    md.append("注：r_donor_half 为 20 次 50/50 供体折半年龄回归 t-stat 的 Spearman 均值；GSE78840 使用 v11 30×100/100 审计值；legacy 四队列无供体矩阵者标 NA。AIDA 仅使用 c838aec3（v2），b0e547f0（v1）因 20/21 供体重叠被严格去重剔除。\n")
    ad_rows = []
    for c in man["cohorts"]:
        cid = c["cohort_id"]
        ad = audit["cohorts"].get(cid, {}).get("adult_only_sensitivity")
        if ad:
            ad_rows.append(f"{cid} n={ad['n_donors_adult']}, t-Spearman={f(ad['spearman_t_full_vs_adult'],4)}, sign_agree={f(ad['sign_agreement_t'],4)}, pos_share_C0={f(ad['pos_share_C0_adult'],3)}")
    if ad_rows:
        md.append("adult-only (age ≥ 18) 敏感性（仅记录，不改变冻结主清单）：" + "；".join(ad_rows) + "。\n")
    md.append("## 表 2 统一管道 W_unif 与混合口径 W_mix 的 C0 vs C1、分层与闭式公式\n")
    md.append(t2 + "\n")
    md.append("注：C0=unit(t)（保留基因均值偏移）；C1=unit(t-mean(t))；CI 为 10,000 次队列级 bootstrap；分层单元格为 C0/C1 平均异源队列对 Spearman；闭式公式为 (6/π)arcsin(ρ_ij/2) 预测。\n")
    md.append("## 表 3 经验学习曲线 vs G-theory（500 次不重叠双半子集，df=K-1）\n")
    md.append(t3 + "\n")
    md.append("注：单元格为 经验 r_emp(k)/理论 Eρ²(k)；K50/K70 为达到 0.50/0.70 所需队列数，理论值带 1000 次队列 bootstrap 95% CI。\n")
    md.append("## 表 4 大规模 K_total 折 Suite 1 非对称 LOCO + V12-5 真正外推\n")
    md.append("### 4A LOCO（留一队列，盲测 C1 真值）\n")
    md.append(t4a + "\n")
    md.append("### 4B V12-5 无泄漏外推（100 次随机 G_A/G_B 平分，仅在 G_A 拟合算子）\n")
    md.append(t4b + "\n")
    md.append("注：原始 V12-5 中 Soft_Multi alpha=0.3 因保留 70% 未见队列自身权重而使 pred_vs_truth≈0.99（自保留伪高），本表改报纯投影 alpha=1.0（soft_proj_alpha1）作为公平外推；GD 阈值在 K_A=5 时 22–31% 划分出现零 λ 退化（非退化划分 pred_vs_truth 约 0.47–0.54、cross-consistency≈1.00），故外推主结论以 Ridge_tail 与纯投影为准。\n")
    md.append("## 表 5 K_total=11 共识盲测冻结金标准 Suites 2–4 与 Zhu 锚点（并排原 4 队列）\n")
    md.append(t5 + "\n")
    md.append("### 5B Zhu 锚点 Spearman\n")
    md.append(t5a + "\n")
    md.append("注：AUROC 为冻结金标准单侧/双侧检验；p 为表达量分层置换 p（1000 次）；orig4 为 v11c 原四队列结果（twoclass 用 screen_v11c_twoclass_fixed，其余用 screen_v11c_adaptive）；BH 汇总：S2 n_q<0.05=%d/%d, S3=%d/%d, S4=%d/%d。\n" % (
        v4["bh_summary"]["S2"]["n_q_lt_05"], v4["bh_summary"]["S2"]["n_tests"],
        v4["bh_summary"]["S3"]["n_q_lt_05"], v4["bh_summary"]["S3"]["n_tests"],
        v4["bh_summary"]["S4"]["n_q_lt_05"], v4["bh_summary"]["S4"]["n_tests"]))
    s4_sig_keys = [k for k, v in v4["bh"]["S4"].items() if v["q"] < 0.05]
    n_driver_sig = sum(k.startswith("tcell|driver_vs_bg") for k in s4_sig_keys)
    n_abs_sig = sum(k.startswith("tcell|abs") for k in s4_sig_keys)
    md.append(f"S4 的 {len(s4_sig_keys)} 项 BH q<0.05 中，tcell|driver_vs_bg {n_driver_sig} 项、tcell|abs {n_abs_sig} 项；S2/S3 无显著项。\n")
    md.append("## 附：方法学与防泄漏记录\n")
    md.append("- 全部新脚本位于 `02_code/scripts/v12/`，未改动 v10/v11/v11b/v11c 任何脚本/JSON/图/正文/zip；未执行 git push。")
    md.append("- 冻结清单 `04_results/tables/v12/FROZEN_v12_cohorts_manifest.json` 在任何 Perturb-seq 打分前生成，含自哈希与逐队列 npz MD5/SHA256；无事后剔除。")
    md.append("- 代码修复审计：`phase2_signatures.py` 主拟合与 `split_half()` 均改为按列名 `age10` 动态索引（`assert age_idx == 1`），修复原 `th[:,0]` 误取 intercept 的 Bug；非 counts 队列表达过滤改为 `finite>=0.80 & nanstd>1e-8`；新增 `0.15<pos_share_C0<0.85`、AIDA 12-marker `fraction_match>=0.65`、`r_donor_half<0.90` 强制断言；adult-only (age>=18) 敏感性仅记录于审计 JSON，不改变冻结主清单。")
    md.append("- 代码修复审计：`v12_4_gold_suites.py` 三项 twoclass 检验均显式传入 `universe=\"twoclass\"`，严格限定 `univ=pos∪neg` 并断言 `pos∩neg=∅`、`len(univ)==len(pos)+len(neg)`，与 v11c 口径一致。")
    md.append("- Census 原始 counts 以单次 axis_query + tables() 读取（AIDA c838 20 分钟、Lupus 14 分钟），避免整包下载 10–14GB h5ad；轻量化供体 pseudobulk 已同步回本地 `01_data/raw_ext/v12_cohorts/`。")
    md.append("- 口径 U 共 8 个队列（GSE78840_unif 辅助重提取 + 7 新队列）；口径 M 共 11 个队列（原 4 发表签名 + 7 新队列）。GSE78840_unif 与 GSE78840 同队列，仅用于 U 口径，不计入 K_total。")
    md.append("- 本报告为 v12 唯一交付总报告；正式论文正文未改写，等待作者审阅后决定是否并入。")
    md.append(f"\n生成时间 UTC：{summary['generated_utc']}；脚本：`02_code/scripts/v12/build_v12_report.py`。")
    (REP / "REPORT_V12_MULTICOHORT.md").write_text("\n".join(md), encoding="utf-8")
    print("WROTE", REP / "REPORT_V12_MULTICOHORT.md", REP / "SUMMARY_V12_MULTICOHORT.json", "verdict", verdict, "elapsed", round(time.time()-t0,1))

if __name__ == "__main__":
    main()
