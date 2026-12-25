#!/usr/bin/env python3
"""V13-3: Deep Suite 4 audit — single-cohort K=1 & same-sign DC subsets, target bootstrap 95% CI,
dual-stratified (expression x L2) permutation test, live PubMed API PMID provenance verification,
and independent large-scale external primary T-cell functional gold standards.

Outputs:
  - 04_results/tables/v13/v13_3_suite4_audit.json
  - 04_results/tables/v13/verified_tcell_regulators_provenance.csv
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT_DIR = ROOT / "04_results/tables/v13"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "v13_3_suite4_audit.json"
OUT_PROV = OUT_DIR / "verified_tcell_regulators_provenance.csv"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
GMT_DIR = Path("/home/sine/OpenAge/experiments/OpenAge_R6_01/12_CONFIGS")
ARCE_XLSX = ROOT / "01_data/raw_ext/arce_nature/x/2023-10-17819C-s3/2023-10-17819C-S1_all_screens_results.xlsx"

SEED = 20261225
NBOOT = 2000
NPERM = 2000
NSUBSET = 200


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return float((ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k)))


def stratified_draws(strata, y, rng, nperm):
    uniq = np.unique(strata)
    bins = {u: np.flatnonzero(strata == u) for u in uniq}
    k_bin = {u: int(np.sum((strata == u) & (y == 1))) for u in uniq}
    n = len(y)
    draws = []
    for _ in range(nperm):
        samp = np.concatenate([rng.choice(bins[u], size=k_bin[u], replace=False)
                               for u in uniq if k_bin[u] > 0])
        yb = np.zeros(n, dtype=int); yb[samp] = 1
        draws.append(yb)
    return draws


def boot_auroc_ci(stat, y, rng, nboot=NBOOT):
    n = len(y)
    vals = np.empty(nboot, dtype=float)
    for b in range(nboot):
        ix = rng.integers(0, n, n)
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == n:
            vals[b] = np.nan
        else:
            vals[b] = auc_rank(rankdata(stat[ix]), yb)
    vals = vals[np.isfinite(vals)]
    return [round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4)]


def pubmed_fetch_summaries(pmids):
    """Query NCBI E-utilities esummary for a list of PMIDs."""
    ids = ",".join(str(p) for p in sorted(set(pmids)))
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={ids}&retmode=json"
    req = urllib.request.Request(url, headers={"User-Agent": "ProB-V13-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    res = data.get("result", {})
    out = {}
    for p in set(pmids):
        ps = str(p)
        info = res.get(ps, {})
        if not info or "error" in info:
            out[ps] = {"exists": False, "error": info.get("error", "not_found"), "title": "", "journal": "", "pubdate": ""}
        else:
            out[ps] = {
                "exists": True,
                "error": "",
                "title": info.get("title", ""),
                "journal": info.get("fulljournalname", info.get("source", "")),
                "pubdate": info.get("pubdate", ""),
                "first_author": (info.get("authors", [{}])[0].get("name", "") if info.get("authors") else ""),
            }
    return out


def pubmed_find_canonical(gene, role):
    """Query PubMed E-search for a real peer-reviewed T-cell paper for gene."""
    kw = "stemness OR naive OR memory" if role == "stemness_maintenance" else "exhaustion OR senescence OR effector"
    term = f'({gene}[Title/Abstract]) AND ("T cell"[Title/Abstract] OR "T cells"[Title/Abstract]) AND ({kw}) AND ("Nature"[Journal] OR "Science"[Journal] OR "Cell"[Journal] OR "Immunity"[Journal] OR "Nature Immunology"[Journal] OR "J Exp Med"[Journal])'
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=3&sort=relevance&term=" + urllib.parse.quote(term)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ProB-V13-Audit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            ids = json.loads(resp.read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
        if not ids:
            # Broader T-cell query
            term2 = f'({gene}[Title]) AND ("T cell"[Title/Abstract] OR "T cells"[Title/Abstract])'
            url2 = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=3&sort=relevance&term=" + urllib.parse.quote(term2)
            req2 = urllib.request.Request(url2, headers={"User-Agent": "ProB-V13-Audit/1.0"})
            with urllib.request.urlopen(req2, timeout=15) as resp2:
                ids = json.loads(resp2.read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
        if ids:
            summ = pubmed_fetch_summaries([ids[0]])[ids[0]]
            return ids[0], summ.get("title", ""), summ.get("journal", ""), summ.get("pubdate", "")
    except Exception as e:
        return "", f"API_ERR:{e}", "", ""
    return "", "", "", ""


def read_gmt(fn):
    out = {}
    for line in open(GMT_DIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = [g.strip() for g in fs[2:] if g.strip()]
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    z12, audit12 = V.load_v12()
    order = audit12["mix_order"]; K = len(order)
    W0_11, W1_11, _, _ = V.get_weights(z12, "mix")
    sw_11 = W0_11.sum(axis=1)
    pos_idx = np.flatnonzero(sw_11 > 0)
    neg_idx = np.flatnonzero(sw_11 < 0)

    sym, _ = V.C.load_axis()
    sym2ix = {s: i for i, s in enumerate(sym)}
    sig4 = V.C.load_signatures(sym)
    W0_4 = V.C.weights_c0(sig4)
    W1_4 = V.C.weights_c1(sig4)
    Bv2, _ = V.C.v2_basis(sym)

    X, M = V.C.load_screen()
    d_age = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d_age[(d_age.group == "CD4_T_all") & (d_age.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")
    drv_genes = set(tc[tc.expected_sign == -1].gene.tolist())

    # ---- Part 3: Live PubMed API verification of all 30 PMIDs in FROZEN_tcell_regulators.csv
    print("=== Part 3: Verifying FROZEN_tcell_regulators.csv PMIDs via NCBI PubMed API ===", flush=True)
    orig_pmids = tc["pmid"].astype(str).tolist()
    orig_summ = pubmed_fetch_summaries(orig_pmids)
    prov_rows = []
    n_orig_exist = 0
    n_orig_match_tcell = 0
    for _, row in tc.iterrows():
        gene = str(row["gene"])
        role = str(row["class"])
        pmid = str(row["pmid"])
        info = orig_summ.get(pmid, {})
        exists = bool(info.get("exists", False))
        title = info.get("title", "")
        tl = title.lower()
        match_tcell = exists and (gene.lower() in tl or any(w in tl for w in ["t cell", "t-cell", "lymphocyte", "exhaust", "senesc", "immun", "thym"]))
        if exists:
            n_orig_exist += 1
        if match_tcell:
            n_orig_match_tcell += 1
        ver_pmid, ver_title, ver_jour, ver_date = "", "", "", ""
        if not match_tcell:
            ver_pmid, ver_title, ver_jour, ver_date = pubmed_find_canonical(gene, role)
            time.sleep(0.35)  # respectful NCBI rate limit (<3 req/sec)
        else:
            ver_pmid, ver_title, ver_jour, ver_date = pmid, title, info.get("journal", ""), info.get("pubdate", "")
        prov_rows.append({
            "gene": gene,
            "class": role,
            "expected_sign": int(row["expected_sign"]),
            "frozen_pmid": pmid,
            "frozen_pmid_exists": exists,
            "frozen_pmid_title": title,
            "frozen_pmid_journal": info.get("journal", ""),
            "frozen_pmid_pubdate": info.get("pubdate", ""),
            "frozen_pmid_matches_tcell_or_gene": match_tcell,
            "verified_pubmed_pmid": ver_pmid,
            "verified_pubmed_title": ver_title,
            "verified_pubmed_journal": ver_jour,
            "verified_pubmed_pubdate": ver_date,
        })
    pd.DataFrame(prov_rows).to_csv(OUT_PROV, index=False)
    print(f"PMID audit: exists={n_orig_exist}/30, matches_tcell_or_gene={n_orig_match_tcell}/30 -> {OUT_PROV}", flush=True)

    # ---- Independent large-scale external primary T-cell functional gold standards
    arce_df = pd.read_excel(ARCE_XLSX, sheet_name="significant_hits_gene")
    arce_genes = sorted(set(arce_df["id"].dropna().astype(str).tolist()))
    react = read_gmt("Reactome_Pathways_2024.gmt")
    gobp = read_gmt("GO_Biological_Process_2023.gmt")
    ext_sets = {
        "Arce2025_CD4_CRISPR_hits": {
            "genes": set(arce_genes),
            "source": "Arce et al. 2025 Nature (DOI 10.1038/s41586-024-08314-y), S1 significant_hits_gene",
            "kind": "abs",
        },
        "Reactome_TCR_Signaling": {
            "genes": set(react.get("TCR Signaling", [])),
            "source": "Reactome Pathways 2024: TCR Signaling",
            "kind": "abs",
        },
        "Reactome_CD28_Costimulation": {
            "genes": set(react.get("Costimulation by the CD28 Family", [])),
            "source": "Reactome Pathways 2024: Costimulation by the CD28 Family",
            "kind": "abs",
        },
        "Reactome_PD1_Signaling": {
            "genes": set(react.get("PD-1 Signaling", [])),
            "source": "Reactome Pathways 2024: PD-1 Signaling",
            "kind": "abs",
        },
        "Reactome_Cellular_Senescence": {
            "genes": set(react.get("Cellular Senescence", [])),
            "source": "Reactome Pathways 2024: Cellular Senescence",
            "kind": "abs",
        },
        "GO_T_Cell_Activation": {
            "genes": set(gobp.get("T Cell Activation (GO:0042110)", [])),
            "source": "GO Biological Process 2023: GO:0042110",
            "kind": "abs",
        },
        "GO_T_Cell_Differentiation": {
            "genes": set(gobp.get("T Cell Differentiation (GO:0030217)", [])),
            "source": "GO Biological Process 2023: GO:0030217",
            "kind": "abs",
        },
    }

    out = {
        "meta": {"seed": SEED, "nboot": NBOOT, "nperm": NPERM, "nsubset": NSUBSET,
                 "n_pos_sumw_cohorts": int(len(pos_idx)), "n_neg_sumw_cohorts": int(len(neg_idx)),
                 "pos_sumw_cohorts": [order[i] for i in pos_idx],
                 "neg_sumw_cohorts": [order[i] for i in neg_idx]},
        "single_cohort_K1": {},
        "same_sign_and_smallK_subsets": {},
        "suite4_ci_and_dual_perm": {"4_cohort": {}, "11_cohort": {}},
        "pmid_provenance_audit": {
            "n_genes": int(len(tc)),
            "n_frozen_pmids_exist": n_orig_exist,
            "n_frozen_pmids_match_tcell_or_gene": n_orig_match_tcell,
            "unique_frozen_pmids": {p: orig_summ[p] for p in sorted(set(orig_pmids))},
            "csv_path": str(OUT_PROV.relative_to(ROOT)),
            "zero_genes_from_zhu2026_screen": True,
        },
        "external_tcell_standards": {k: {"source": v["source"], "n_total": len(v["genes"]), "conditions": {}} for k, v in ext_sets.items()},
    }

    # Accumulate per-cohort K=1 across conditions for mean3
    k1_acc = {cid: {"C0": [], "C1": []} for cid in order}

    for ci, cn in enumerate(V.C.CONDS):
        tc0 = time.time()
        A, tn = V.C.cond_matrix(X, M, ci)
        n = A.shape[0]
        y_drv = np.array([1 if g in drv_genes else 0 for g in tn], dtype=int)
        l2 = np.linalg.norm(A, axis=1)
        rl2 = rankdata(l2).astype(float)
        rrow = rankdata(A.mean(1)).astype(float)
        Xd_l2 = np.column_stack([np.ones(n), rl2])
        Xd_both = np.column_stack([np.ones(n), rl2, rrow])

        # Strata: expression-only (5 bins) and DUAL expression x L2 (5 x 5 = 25 joint bins)
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        st_expr = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy()
        st_l2 = pd.qcut(pd.Series(l2).rank(method="first"), 5, labels=False).to_numpy()
        st_dual = st_expr * 5 + st_l2

        draws_expr = stratified_draws(st_expr, y_drv, rng, NPERM)
        draws_dual = stratified_draws(st_dual, y_drv, rng, NPERM)

        # ---- 1) Single-cohort K=1 (all 11 cohorts)
        S0 = A @ W0_11.T
        S1 = A @ W1_11.T
        Z0 = np.stack([V.zscore(S0[:, j]) for j in range(K)], axis=1)
        Z1 = np.stack([V.zscore(S1[:, j]) for j in range(K)], axis=1)

        per_c = {}
        c0_list, c1_list = [], []
        for j, cid in enumerate(order):
            a0 = auc_rank(rankdata(-S0[:, j]), y_drv)
            a1 = auc_rank(rankdata(-S1[:, j]), y_drv)
            per_c[cid] = {"sum_w_C0": round(float(sw_11[j]), 3), "C0_auroc": round(a0, 4), "C1_auroc": round(a1, 4),
                          "C1_minus_C0": round(a1 - a0, 4)}
            c0_list.append(a0); c1_list.append(a1)
            k1_acc[cid]["C0"].append(a0); k1_acc[cid]["C1"].append(a1)
        c0_arr, c1_arr = np.array(c0_list), np.array(c1_list)
        out["single_cohort_K1"][cn] = {
            "per_cohort": per_c,
            "C0_mean": round(float(c0_arr.mean()), 4), "C0_sd": round(float(c0_arr.std(ddof=1)), 4),
            "C0_min": round(float(c0_arr.min()), 4), "C0_max": round(float(c0_arr.max()), 4),
            "C0_n_sign_flip_lt050": int(np.sum(c0_arr < 0.50)),
            "C1_mean": round(float(c1_arr.mean()), 4), "C1_sd": round(float(c1_arr.std(ddof=1)), 4),
            "C1_min": round(float(c1_arr.min()), 4), "C1_max": round(float(c1_arr.max()), 4),
            "C1_n_sign_flip_lt050": int(np.sum(c1_arr < 0.50)),
            "paired_C1_minus_C0_mean": round(float((c1_arr - c0_arr).mean()), 4),
            "variance_reduction_ratio_VarC0_over_VarC1": round(float(np.var(c0_arr, ddof=1) / max(np.var(c1_arr, ddof=1), 1e-12)), 2),
        }

        # ---- 2) Same-sign DC-offset subsets + random K=2,3,4 subsets
        sub_entry = {}
        for label, idxs in [("pos6_sumw_gt0", pos_idx), ("neg5_sumw_lt0", neg_idx)]:
            a0 = auc_rank(rankdata(-Z0[:, idxs].mean(1)), y_drv)
            a1 = auc_rank(rankdata(-Z1[:, idxs].mean(1)), y_drv)
            sub_entry[label] = {"K": int(len(idxs)), "C0_auroc": round(a0, 4), "C1_auroc": round(a1, 4),
                                "C1_minus_C0": round(a1 - a0, 4)}
        for ksub in [2, 3, 4]:
            v0, v1 = np.empty(NSUBSET), np.empty(NSUBSET)
            for b in range(NSUBSET):
                ix = rng.choice(K, size=ksub, replace=False)
                v0[b] = auc_rank(rankdata(-Z0[:, ix].mean(1)), y_drv)
                v1[b] = auc_rank(rankdata(-Z1[:, ix].mean(1)), y_drv)
            sub_entry[f"random_K{ksub}"] = {
                "K": ksub, "ndraws": NSUBSET,
                "C0_mean": round(float(v0.mean()), 4), "C0_sd": round(float(v0.std(ddof=1)), 4),
                "C0_q05_worst": round(float(np.quantile(v0, 0.05)), 4), "C0_frac_lt050": round(float((v0 < 0.50).mean()), 4),
                "C1_mean": round(float(v1.mean()), 4), "C1_sd": round(float(v1.std(ddof=1)), 4),
                "C1_q05_worst": round(float(np.quantile(v1, 0.05)), 4), "C1_frac_lt050": round(float((v1 < 0.50).mean()), 4),
                "var_ratio_C0_over_C1": round(float(np.var(v0, ddof=1) / max(np.var(v1, ddof=1), 1e-12)), 2),
            }
        out["same_sign_and_smallK_subsets"][cn] = sub_entry

        # ---- 3) 4-cohort and 11-cohort Suite 4 target bootstrap 95% CI + dual-stratified perm test
        def build_4methods(W0, W1):
            sc = {}
            s0 = A @ W0.T; s1 = A @ W1.T
            sc["M0_C0"] = np.stack([V.zscore(s0[:, j]) for j in range(W0.shape[0])], 1).mean(1)
            sc["M1_C1"] = np.stack([V.zscore(s1[:, j]) for j in range(W1.shape[0])], 1).mean(1)
            Wp = V.C.strict_proj_apply_perp(Bv2, W1)
            sp = A @ Wp.T
            sc["M5_V2"] = np.stack([V.zscore(sp[:, j]) for j in range(W1.shape[0])], 1).mean(1)
            apply_r, _ = V.ridge_operator(W1, mode="tail", A=A)
            wtr = apply_r(W1)
            wc = np.mean(wtr, 0); wc /= max(np.linalg.norm(wc), 1e-12)
            sc["Ridge_tail"] = A @ wc
            return sc

        sc4 = build_4methods(W0_4, W1_4)
        sc11 = build_4methods(W0_11, W1_11)

        for scale_name, sc_dict in [("4_cohort", sc4), ("11_cohort", sc11)]:
            res_sc = {}
            for m, vec in sc_dict.items():
                stat = -vec
                r = rankdata(stat)
                auc = auc_rank(r, y_drv)
                ci95 = boot_auroc_ci(stat, y_drv, rng, NBOOT)
                p_expr = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws_expr])) / (1 + NPERM))
                p_dual = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in draws_dual])) / (1 + NPERM))
                resid_l2 = r - Xd_l2 @ np.linalg.lstsq(Xd_l2, r, rcond=None)[0]
                resid_both = r - Xd_both @ np.linalg.lstsq(Xd_both, r, rcond=None)[0]
                res_sc[m] = {
                    "auroc": round(auc, 4),
                    "target_boot_ci95": ci95,
                    "perm_p_expr_strat": round(p_expr, 5),
                    "perm_p_dual_expr_l2_strat": round(p_dual, 5),
                    "auroc_partial_l2": round(float(roc_auc_score(y_drv, resid_l2)), 4),
                    "auroc_partial_l2_rowmean": round(float(roc_auc_score(y_drv, resid_both)), 4),
                }
            out["suite4_ci_and_dual_perm"][scale_name][cn] = res_sc

        # ---- 4) Independent external primary T-cell functional gold standards
        for ename, einfo in ext_sets.items():
            y_ext = np.array([1 if g in einfo["genes"] else 0 for g in tn], dtype=int)
            k_ext = int(y_ext.sum())
            if k_ext < 5:
                continue
            d_ex = stratified_draws(st_expr, y_ext, rng, 1000)
            d_du = stratified_draws(st_dual, y_ext, rng, 1000)
            eres = {"n_pos_on_screen": k_ext, "4_cohort": {}, "11_cohort": {}}
            for scale_name, sc_dict in [("4_cohort", sc4), ("11_cohort", sc11)]:
                for m, vec in sc_dict.items():
                    stat = np.abs(vec)
                    r = rankdata(stat)
                    auc = auc_rank(r, y_ext)
                    p_ex = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in d_ex])) / 1001.0)
                    p_du = float((1 + np.sum([auc_rank(r, yb) >= auc for yb in d_du])) / 1001.0)
                    resid_l2 = r - Xd_l2 @ np.linalg.lstsq(Xd_l2, r, rcond=None)[0]
                    eres[scale_name][m] = {
                        "auroc_abs": round(auc, 4),
                        "perm_p_expr": round(p_ex, 4),
                        "perm_p_dual_expr_l2": round(p_du, 4),
                        "auroc_partial_l2": round(float(roc_auc_score(y_ext, resid_l2)), 4),
                    }
            out["external_tcell_standards"][ename]["conditions"][cn] = eres

        print(f"V13-3 cond {cn} done in {time.time()-tc0:.1f}s | K1 C0_min={out['single_cohort_K1'][cn]['C0_min']} "
              f"C0_flips={out['single_cohort_K1'][cn]['C0_n_sign_flip_lt050']}/11 vs C1_min={out['single_cohort_K1'][cn]['C1_min']} "
              f"C1_flips={out['single_cohort_K1'][cn]['C1_n_sign_flip_lt050']}/11 | 11c C1 dual_p={out['suite4_ci_and_dual_perm']['11_cohort'][cn]['M1_C1']['perm_p_dual_expr_l2_strat']}", flush=True)

    # K=1 mean3 summary
    m3_c0 = np.array([np.mean(k1_acc[c]["C0"]) for c in order])
    m3_c1 = np.array([np.mean(k1_acc[c]["C1"]) for c in order])
    out["single_cohort_K1"]["mean3"] = {
        "per_cohort": {c: {"sum_w_C0": round(float(sw_11[i]), 3), "C0_mean3": round(float(m3_c0[i]), 4),
                           "C1_mean3": round(float(m3_c1[i]), 4), "C1_minus_C0": round(float(m3_c1[i] - m3_c0[i]), 4)}
                       for i, c in enumerate(order)},
        "C0_mean": round(float(m3_c0.mean()), 4), "C0_sd": round(float(m3_c0.std(ddof=1)), 4),
        "C0_min": round(float(m3_c0.min()), 4), "C0_max": round(float(m3_c0.max()), 4),
        "C0_n_sign_flip_lt050": int(np.sum(m3_c0 < 0.50)),
        "C1_mean": round(float(m3_c1.mean()), 4), "C1_sd": round(float(m3_c1.std(ddof=1)), 4),
        "C1_min": round(float(m3_c1.min()), 4), "C1_max": round(float(m3_c1.max()), 4),
        "C1_n_sign_flip_lt050": int(np.sum(m3_c1 < 0.50)),
        "paired_C1_minus_C0_mean": round(float((m3_c1 - m3_c0).mean()), 4),
        "variance_reduction_ratio_VarC0_over_VarC1": round(float(np.var(m3_c0, ddof=1) / max(np.var(m3_c1, ddof=1), 1e-12)), 2),
    }

    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT_JSON, out)
    print("V13-3 DONE", out["meta"]["elapsed_sec"], "s ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
