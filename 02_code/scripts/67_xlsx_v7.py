# ProB — v7 结果表追加脚本（S40_v7_hierarchy_consensus）
# 读取 04_results/tables/screen_v7.json，不重算任何数值；由 43_tables_xlsx.py 末尾调用。
import json
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "04_results" / "tables"
OUT = T / "ProB_summary_tables.xlsx"
C = ["Rest", "Stim8hr", "Stim48hr"]


def main():
    v7 = json.loads((T / "screen_v7.json").read_text(encoding="utf-8"))
    wb = load_workbook(OUT)
    if "S40_v7_hierarchy_consensus" in wb.sheetnames:
        del wb["S40_v7_hierarchy_consensus"]
    ws = wb.create_sheet("S40_v7_hierarchy_consensus")
    ws.append(["block", "condition", "item", "value", "value2"])
    for c in C:
        e = v7["conditions"][c]
        s = e["spectrum"]
        for k in ["top1_share", "top10_share", "top50_share", "top300_share", "participation_ratio", "n_genes"]:
            ws.append(["spectrum", c, k, s[k], None])
        a = e["agreement"]
        for k in ["obs_raw", "obs_mod", "pred_raw", "pred_mod", "r_pairs_raw", "r_pairs_mod", "rmse_raw", "rmse_mod"]:
            ws.append(["agreement", c, k, a[k], None])
        vd = e["variance_decomposition"]
        for w in ["raw", "module"]:
            for k in ["top1", "top10", "top50"]:
                for i, x in enumerate(vd[w]["share"][k]):
                    ws.append(["variance_decomposition", c, f"{w}|{k}|sig{i+1}", x, None])
        ws.append(["variance_decomposition", c, "whitened_obs_mean_tau0.3", vd["whitened_obs_mean"], None])
        r = e["reliability"]
        for k in ["J_fisher_hat", "se_fisher", "z_fisher", "J_fold_sd", "J_mod_fisher_hat", "se_mod",
                  "boot_sd_raw", "boot_sd_mod"]:
            ws.append(["reliability", c, k, r[k], None])
        ws.append(["reliability", c, "boot_ci_raw", r["boot_ci_raw"][0], r["boot_ci_raw"][1]])
        ws.append(["reliability", c, "boot_ci_mod", r["boot_ci_mod"][0], r["boot_ci_mod"][1]])
        for pn, pj, ps in zip(r["pair_names"], r["pair_J"], r["pair_se"]):
            ws.append(["reliability_pair", c, pn, pj, ps])
        eb = e["eb"]
        for k in ["zcons_anchor", "mod_zcons_anchor", "zcons_vs_sources"]:
            ws.append(["eb_baseline", c, k, str(eb["baseline"][k]), None])
        for k in ["best_lam_anchor", "best_lam_anchor_mod", "raw_pred_mean", "mod_pred_mean"]:
            ws.append(["eb", c, k, eb[k], None])
        for lam, l in eb["lam"].items():
            for k in ["anchor_mean", "anchor_cons", "anchor_mod_cons", "pred_mean_raw", "obs_mean_single_raw",
                      "pred_mean_cons_raw", "obs_cons_vs_single_raw", "top50_cons", "top50_mod_cons"]:
                ws.append(["eb_lam", c, f"lam={lam}|{k}", l[k], None])
            ws.append(["eb_lam", c, f"lam={lam}|lam_i", str(l["lam_i"]), None])
            ws.append(["eb_lam", c, f"lam={lam}|anchor_single", str(l["anchor_single"]), None])
        for bs, g in e["gse179609_anchor"].items():
            for k in ["n", "cons_z", "cons_z_p", "cons_mod_z", "cons_mod_p", "mean_single_raw", "mean_single_mod"]:
                ws.append(["gse179609_anchor", c, f"{bs}|{k}", g[k], None])
    for r in v7["simulation"]["rows"]:
        for k in ["J_true", "J_pop", "J_hat", "bias_hat_pop", "se_wald", "corr_truth_single", "corr_truth_zmean",
                  "corr_truth_eb", "corr_truth_eb_lam05", "corr_truth_oracle", "opt_lam"]:
            ws.append(["simulation", f"tau0={r['tau0']}|het={r['het']}|align={r['align']}", k, r[k], None])
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    bold = Font(bold=True, size=10)
    fill = PatternFill("solid", fgColor="E8EEF7")
    for cc in ws[1]:
        cc.font = bold
        cc.fill = fill
        cc.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"
    for i, w in enumerate([22, 12, 34, 16, 16], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for cc in row:
            if isinstance(cc.value, float):
                cc.number_format = "0.0000"
    wb.save(OUT)
    print("xlsx: S40_v7_hierarchy_consensus written,", ws.max_row - 1, "rows; sheets", len(wb.sheetnames))


if __name__ == "__main__":
    main()
