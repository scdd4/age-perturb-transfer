#!/usr/bin/env python3
"""V16-4: Extract concrete Top-20 anti-aging (score < 0) and Top-20 pro-aging (score > 0)
high-confidence candidate T-cell perturbation regulators under Unified-PerturbGLS (both
unadjusted UGLS_OffDiag_HB and 6-state C-Oblique UGLS_OffDiag_CObl6).

For every candidate gene, reports:
  - Cross-condition mean rank percentile & rank-product across Rest / Stim8hr / Stim48hr
  - Per-condition z-scores and rank percentiles
  - 4-donor 2-vs-2 stability (sign concordance & mean percentile across all 6 two-donor subsets)
  - External biological annotations (30g T-cell regulators + subgroup, Arce 2025 108g CRISPR,
    Reactome TCR / PD-1 / Cellular Senescence, GenAge Human, CellAge)
  - Rank jump from Raw C0 to Unified-PerturbGLS (illustrating concrete rescues from DC-offset bias!)

Output: 04_results/tables/v16/v16_4_top_candidates.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
sys.path.insert(0, str(ROOT / "02_code/v16"))
import v12_common as V
import perturb_gls as PG
import v14_2_cmetric_oblique as V142
import v14_4_power_and_subgroups as V144
import unified_gls as UG

OUT_DIR = ROOT / "04_results/tables/v16"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v16_4_top_candidates.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
POSCTRL_CSV = ROOT / "04_results/tables/v11/D/FROZEN_positive_control_programs.csv"
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"
BYD = Path("/home/sine/oa35/02_data/cache/by_donors_cache.npz")


def zscore(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def c1_unit(w):
    wc = np.asarray(w, dtype=np.float64)
    wc = wc - wc.mean()
    return wc / max(np.linalg.norm(wc), 1e-12)


def main():
    t0 = time.time()
    z12, _ = V.load_v12()
    sym2, z_axis = V.C.load_axis()
    ens2 = [str(x).split(".")[0] for x in z_axis["ens2"]]
    sym2ix = {s: i for i, s in enumerate(sym2)}
    G_dim = len(sym2)
    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    X, M = V.C.load_screen()

    # Genome-wide ENSG -> geneSymbol map for donor-pair cache
    g609 = pd.read_csv(ROOT / "01_data/raw_ext/gse179609/GSE179609_CD4bulk_log2bc.csv.gz", usecols=["id", "geneSymbol"])
    ens2sym = dict(zip(g609["id"].astype(str).str.split(".").str[0], g609["geneSymbol"].astype(str)))
    for e, s in zip(ens2, sym2):
        ens2sym[e] = s

    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym2)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    # Annotations
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    sg_map = {}
    for sgn, (gs, _) in V144.SUBGROUPS.items():
        for g in gs:
            sg_map[g] = sgn
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = set(arce_df["id"].dropna().astype(str).str.strip().tolist())
    react = V142.read_gmt("Reactome_Pathways_2024.gmt")
    tcr_genes = set(react.get("TCR Signaling", react.get("TCR signaling", [])))
    pd1_genes = set(react.get("PD-1 Signaling", react.get("PD-1 signaling", [])))
    sen_genes = set(react.get("Cellular Senescence", []))
    gh_genes = set(pd.read_csv(FRZ / "FROZEN_genage_human.csv").gene.tolist())
    ca_genes = set(pd.read_csv(FRZ / "FROZEN_cellage.csv").gene.tolist())

    # Expanded6 nuisance basis
    df_pc = pd.read_csv(POSCTRL_CSV)
    progs = {}
    for (pname, sname), sub in df_pc.groupby(["program", "source"]):
        w = np.zeros(G_dim, dtype=np.float64)
        for g, wt in zip(sub["gene"], sub["weight"]):
            if g in sym2ix:
                w[sym2ix[g]] = float(wt)
        progs.setdefault(pname, {})[sname] = w
    v_treg, _ = V142.build_treg_vs_conv_gse179609(sym2, ens2)
    gobp = V142.read_gmt("GO_Biological_Process_2023.gmt")
    cyto_genes = set()
    for term in ["T Cell Mediated Cytotoxicity (GO:0001913)",
                 "Natural Killer Cell Mediated Cytotoxicity (GO:0042267)",
                 "Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912)"]:
        cyto_genes.update(gobp.get(term, []))
    v_cyto = c1_unit(np.array([1.0 if g in cyto_genes else 0.0 for g in sym2], dtype=np.float64))
    V_exp6 = np.column_stack([
        c1_unit(progs["Naive_Memory"]["GSE179609_NaiveMinusNonNaive"]),
        c1_unit(progs["Naive_Memory"]["Markers_NaiveMinusMemory"]),
        c1_unit(progs["Activation"]["Hallmark_IL2_STAT5"]),
        c1_unit(progs["Activation"]["Hallmark_TNFA_NFKB"]),
        v_treg, v_cyto,
    ])

    # Score full 3 conditions under Raw C0, UGLS_OffDiag_HB, and UGLS_OffDiag_CObl6
    cond_maps = {}
    for ci, cn in enumerate(V.C.CONDS):
        A, tn = V.C.cond_matrix(X, M, ci)
        A_h1 = UG.hb_project_matrix(A, expr_axis, 1)
        A_hb = UG.hb_project_matrix(A, expr_axis, 25)
        _, C_h1 = UG.compute_cov_from_projected(A_h1, eps=1e-4)
        _, C_hb = UG.compute_cov_from_projected(A_hb, eps=1e-4)

        s_c0 = zscore(np.column_stack([zscore(A @ W0_11[k]) for k in range(11)]).mean(axis=1))
        W_hb = UG.hb_project_weights(W1_11, expr_axis, 25)
        ug_hb = UG.fit_unified_gls(W_hb, C_hb, mode="offdiag")
        s_ug = zscore(A_hb @ ug_hb["w_cons"])

        W_c6 = PG.c_oblique_project(W1_11, C_h1, V_exp6)
        ug_c6 = UG.fit_unified_gls(W_c6, C_h1, mode="offdiag")
        s_c6 = zscore(A_h1 @ ug_c6["w_cons"])

        # Rank 1 = lowest (most anti-aging) score; rank_pro 1 = highest (most pro-aging)
        n = len(tn)
        cond_maps[cn] = {
            "tn": tn,
            "t2i": {t: i for i, t in enumerate(tn)},
            "n": n,
            "s_c0": s_c0, "s_ug": s_ug, "s_c6": s_c6,
            "rk_anti_c0": rankdata(s_c0), "rk_pro_c0": rankdata(-s_c0),
            "rk_anti_ug": rankdata(s_ug), "rk_pro_ug": rankdata(-s_ug),
            "rk_anti_c6": rankdata(s_c6), "rk_pro_c6": rankdata(-s_c6),
        }

    # Common targets across all 3 conditions
    common_t = sorted(set(cond_maps["Rest"]["tn"]) & set(cond_maps["Stim8hr"]["tn"]) & set(cond_maps["Stim48hr"]["tn"]))
    print(f"  Common targets across all 3 conditions: {len(common_t)}", flush=True)

    # Also compute 6 two-donor subset scores for UGLS_OffDiag_HB & UGLS_OffDiag_CObl6 to audit donor consistency!
    zb = np.load(BYD, allow_pickle=True)
    PAIRS = ["CE0006864_CE0008162", "CE0006864_CE0008678", "CE0006864_CE0010866",
             "CE0008162_CE0008678", "CE0008162_CE0010866", "CE0008678_CE0010866"]
    donor_scores_ug = {g: [] for g in common_t}
    donor_scores_c6 = {g: [] for g in common_t}
    common_set = set(common_t)
    for p in PAIRS:
        lf = zb[p + "__log_fc"]
        tc_arr = np.array([str(x) for x in zb[p + "__target_contrast"]])
        cc_arr = np.array([str(x) for x in zb[p + "__culture_condition"]])
        gid = np.array([str(x) for x in zb[p + "__var_gene_ids"]])
        gmap = {g: i for i, g in enumerate(gid)}
        gcol = np.array([gmap.get(e, -1) for e in ens2])
        okg = gcol >= 0
        for cn in V.C.CONDS:
            m = cc_arr == cn
            tg = tc_arr[m]
            E = np.zeros((len(tg), G_dim), dtype=np.float64)
            E[:, okg] = lf[m][:, gcol[okg]].astype(np.float64)
            E_h1 = UG.hb_project_matrix(E, expr_axis, 1)
            E_hb = UG.hb_project_matrix(E, expr_axis, 25)
            _, C_h1 = UG.compute_cov_from_projected(E_h1, eps=1e-4)
            _, C_hb = UG.compute_cov_from_projected(E_hb, eps=1e-4)
            W_hb = UG.hb_project_weights(W1_11, expr_axis, 25)
            s_u = zscore(E_hb @ UG.fit_unified_gls(W_hb, C_hb, mode="offdiag")["w_cons"])
            W_c6 = PG.c_oblique_project(W1_11, C_h1, V_exp6)
            s_6 = zscore(E_h1 @ UG.fit_unified_gls(W_c6, C_h1, mode="offdiag")["w_cons"])
            for i_t, raw_t in enumerate(tg):
                sym = ens2sym.get(str(raw_t).split(".")[0], str(raw_t))
                if sym in common_set:
                    donor_scores_ug[sym].append(float(s_u[i_t]))
                    donor_scores_c6[sym].append(float(s_6[i_t]))
        del lf

    def annotate(g):
        tags = []
        if g in sg_map:
            tags.append(f"30g:{sg_map[g].split('_')[0]}")
        if g in arce_genes:
            tags.append("Arce2025")
        if g in tcr_genes:
            tags.append("Reactome_TCR")
        if g in pd1_genes:
            tags.append("Reactome_PD1")
        if g in sen_genes:
            tags.append("Reactome_Sen")
        if g in gh_genes:
            tags.append("GenAge_H")
        if g in ca_genes:
            tags.append("CellAge")
        return tags

    def extract_top20(score_key, rk_key, rk_c0_key, donor_dict, direction):
        # Geometric mean of normalized rank percentiles across Rest / Stim8hr / Stim48hr (rank-product)
        recs = []
        for g in common_t:
            rks = []
            pcts = []
            zs = []
            c0_rks = []
            for cn in V.C.CONDS:
                cm = cond_maps[cn]
                ix = cm["t2i"][g]
                rk = float(cm[rk_key][ix])
                rks.append(rk)
                pcts.append(rk / cm["n"])
                zs.append(float(cm[score_key][ix]))
                c0_rks.append(float(cm[rk_c0_key][ix]))
            rp = float(np.exp(np.mean(np.log(np.maximum(pcts, 1e-9)))))
            mean_rk = float(np.mean(rks))
            mean_c0_rk = float(np.mean(c0_rks))
            dvals = donor_dict.get(g, [])
            if direction == "anti":
                sign_conc = float(np.mean([v < 0 for v in dvals])) if dvals else None
            else:
                sign_conc = float(np.mean([v > 0 for v in dvals])) if dvals else None
            recs.append({
                "gene": g,
                "rank_product_pct": round(100.0 * rp, 4),
                "mean_rank_3cond": round(mean_rk, 1),
                "raw_C0_mean_rank_3cond": round(mean_c0_rk, 1),
                "rank_rescue_from_C0": round(mean_c0_rk - mean_rk, 1),
                "z_Rest_8hr_48hr": [round(x, 2) for x in zs],
                "rank_Rest_8hr_48hr": [int(round(x)) for x in rks],
                "donor_pair_sign_concordance": round(sign_conc, 3) if sign_conc is not None else None,
                "n_donor_pair_obs": len(dvals),
                "annotations": annotate(g),
            })
        recs.sort(key=lambda r: r["rank_product_pct"])
        for i, r in enumerate(recs[:20]):
            r["top_rank"] = i + 1
        return recs[:20]

    out = {
        "meta": {"n_common_3cond_targets": len(common_t), "elapsed_sec": round(time.time() - t0, 1)},
        "UGLS_OffDiag_HB_top20_anti_aging": extract_top20("s_ug", "rk_anti_ug", "rk_anti_c0", donor_scores_ug, "anti"),
        "UGLS_OffDiag_HB_top20_pro_aging": extract_top20("s_ug", "rk_pro_ug", "rk_pro_c0", donor_scores_ug, "pro"),
        "UGLS_CObl6_top20_anti_aging": extract_top20("s_c6", "rk_anti_c6", "rk_anti_c0", donor_scores_c6, "anti"),
        "UGLS_CObl6_top20_pro_aging": extract_top20("s_c6", "rk_pro_c6", "rk_pro_c0", donor_scores_c6, "pro"),
    }
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("=== V16-4 TOP-10 ANTI-AGING (UGLS_OffDiag_HB) ===")
    for r in out["UGLS_OffDiag_HB_top20_anti_aging"][:10]:
        print(f"  #{r['top_rank']:2d} {r['gene']:10s} rk={r['mean_rank_3cond']:6.1f} (C0={r['raw_C0_mean_rank_3cond']:6.1f}, jump={r['rank_rescue_from_C0']:+6.1f}) "
              f"donor_conc={r['donor_pair_sign_concordance']} {r['annotations']}")
    print("=== V16-4 TOP-10 ANTI-AGING (UGLS_CObl6) ===")
    for r in out["UGLS_CObl6_top20_anti_aging"][:10]:
        print(f"  #{r['top_rank']:2d} {r['gene']:10s} rk={r['mean_rank_3cond']:6.1f} (C0={r['raw_C0_mean_rank_3cond']:6.1f}, jump={r['rank_rescue_from_C0']:+6.1f}) "
              f"donor_conc={r['donor_pair_sign_concordance']} {r['annotations']}")
    print("V16-4 DONE", out["meta"]["elapsed_sec"], "s ->", OUT, flush=True)


if __name__ == "__main__":
    main()
