# ProB — v8 结果表追加脚本（S41_v8_robustness）
# 读取 04_results/tables/screen_v8.json，不重算任何数值；由 43_tables_xlsx.py 末尾调用。
import json
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "04_results" / "tables"
OUT = T / "ProB_summary_tables.xlsx"
C = ["Rest", "Stim8hr", "Stim48hr"]
SHEET = "S41_v8_robustness"


def main():
    v8 = json.loads((T / "screen_v8.json").read_text(encoding="utf-8"))
    wb = load_workbook(OUT)
    if SHEET in wb.sheetnames:
        del wb[SHEET]
    ws = wb.create_sheet(SHEET)
    ws.append(["block", "condition_or_panel", "item", "value", "value2"])
    m = v8["meta"]
    for k in ["note"]:
        ws.append(["meta", "", k, str(m[k]), None])
    ws.append(["meta", "", "age6", ";".join(m["age6"]), None])
    ws.append(["meta", "", "halfA", ";".join(m["halfA"]), None])
    ws.append(["meta", "", "halfB", ";".join(m["halfB"]), None])

    for c in C:
        e = v8["conditions"][c]
        for kind in ["loss_raw", "loss_mod"]:
            d = e[kind]
            for s, v in d["loss_out"].items():
                ws.append([kind, c, f"loss_out|{s}", v, None])
            ws.append([kind, c, "per_source_min", d["per_source_min"], None])
            ws.append([kind, c, "per_source_max", d["per_source_max"], None])
            for s, v in zip(m["age6"], d["per_source_mean"]):
                ws.append([kind, c, f"per_source_mean|{s}", v, None])
            for k in ["pair_min", "pair_max", "mean", "n_neg_pairs", "eff_n_sources", "halfA", "halfB"]:
                ws.append([kind, c, k, d[k], None])
        for kind in ["pairs_raw", "pairs_mod"]:
            for pn, v in e[kind].items():
                ws.append([kind, c, pn, v, None])
        r = e["rank1_module_svd"]
        for k, v in r["obs"].items():
            ws.append(["rank1_module_svd", c, f"obs_k={k}", v, None])
        for i, v in enumerate(r["sv"]):
            ws.append(["rank1_module_svd", c, f"sv_{i+1}", v, None])
        ws.append(["rank1_module_svd", c, "note", str(r["note"]), None])
        ws.append(["svd_module_proj", c, "singular_values", str(e["svd_module_proj"]), None])
        for q, d in e["weight_threshold"].items():
            ws.append(["weight_threshold", c, f"q={q}|raw", d["raw"], None])
            ws.append(["weight_threshold", c, f"q={q}|mod", d["mod"], None])
        g = e["gene_half_random"]
        for k in ["n_draws", "raw_mean", "raw_sd", "mod_mean", "mod_sd"]:
            ws.append(["gene_half_random", c, k, g[k], None])
        ws.append(["gene_half_random", c, "raw_range", g["raw_range"][0], g["raw_range"][1]])
        ws.append(["gene_half_random", c, "mod_range", g["mod_range"][0], g["mod_range"][1]])
        lw = e["module_lowweight_genes"]
        for k in ["mod", "n_genes_kept"]:
            ws.append(["module_lowweight_genes", c, k, lw[k], None])
        ws.append(["module_lowweight_genes", c, "note", str(lw["note"]), None])
        for sv, d in e["gse179609_sensitivity"].items():
            for k in ["n", "cons_z", "cons_mod", "mean_single"]:
                ws.append(["gse179609_sensitivity", c, f"{sv}|{k}", d[k], None])
            for i, v in enumerate(d["sig_rho"]):
                ws.append(["gse179609_sensitivity", c, f"{sv}|sig{i+1}_rho", v, None])

    for r in v8["panel_leave_one_source_out"]:
        pn = r["panel"]
        kind = r["kind"]
        for s, v in r["loss_out"].items():
            ws.append(["panel_leave_one_source_out", pn, f"{kind}|loss_out|{s}", v, None])
        ws.append(["panel_leave_one_source_out", pn, f"{kind}|per_source_min", r["per_source_min"], None])
        ws.append(["panel_leave_one_source_out", pn, f"{kind}|per_source_max", r["per_source_max"], None])
        for s, v in zip(m["age6"], r["per_source_mean"]):
            ws.append(["panel_leave_one_source_out", pn, f"{kind}|per_source_mean|{s}", v, None])
        for k in ["pair_min", "pair_max", "mean", "n_neg_pairs", "eff_n_sources", "halfA", "halfB"]:
            ws.append(["panel_leave_one_source_out", pn, f"{kind}|{k}", r[k], None])

    for kind, d in [("split_half_raw", v8["split_half_raw"]), ("split_half_mod", v8["split_half_mod"])]:
        for k in ["panel_level_spearman", "panel_level_pearson", "halfA_mean", "halfB_mean"]:
            ws.append([kind, "all", k, d[k], None])
        ws.append([kind, "all", "halfA_range", d["halfA_range"][0], d["halfA_range"][1]])
        ws.append([kind, "all", "halfB_range", d["halfB_range"][0], d["halfB_range"][1]])
        for pn in d["halfA"]:
            ws.append([kind, pn, "halfA", d["halfA"][pn], d["halfB"][pn]])
        for k, v in d["pair_block_means"].items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    ws.append([kind + "_pair_block", k, k2, v2, None])
            elif isinstance(v, list):
                for i, v2 in enumerate(v):
                    ws.append([kind + "_pair_block", k, f"block{i+1}", v2, None])
            else:
                ws.append([kind + "_pair_block", k, "", v, None])

    ee = v8["envelope_ext"]
    ws.append(["envelope_ext_design", "", "design", str(ee["design"]), None])
    for r in ee["rows"]:
        lab = f"tau0={r['tau0']}|het={r['het']}|align={r['align']}"
        for k in ["J_true", "J_pop", "J_hat", "c_z", "c_or", "oracle_gain", "n"]:
            ws.append(["envelope_ext", lab, k, r[k], None])

    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    bold = Font(bold=True, size=10)
    fill = PatternFill("solid", fgColor="E8EEF7")
    for cc in ws[1]:
        cc.font = bold
        cc.fill = fill
        cc.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"
    for i, w in enumerate([24, 22, 40, 16, 16], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for cc in row:
            if isinstance(cc.value, float):
                cc.number_format = "0.0000"
    wb.save(OUT)
    print("xlsx: S41_v8_robustness written,", ws.max_row - 1, "rows; sheets", len(wb.sheetnames))


if __name__ == "__main__":
    main()
