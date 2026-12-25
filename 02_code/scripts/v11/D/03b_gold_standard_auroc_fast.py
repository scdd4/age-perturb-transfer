"""D2-fast (T52/T53): frozen gold-standard gene sets -> AUROC / AUPRC with expression-matched permutation and intensity partial AUROC.

Same estimand and output schema as 03_gold_standard_auroc.py, but the permutation null AUC is computed by the
exact rank-sum identity (AUC = (sum_{i in pos} rank_i - k(k+1)/2) / (k (n-k)) for average ranks), which is
numerically identical to sklearn roc_auc_score (asserted < 1e-9) and ~1000x faster on n = 33,983 targets.
The frozen file was written first by 03_gold_standard_auroc.py (md5 7203dbe86da56406e2167468175435ab,
2026-12-22T17:23:28Z); this script only reads and verifies it, never rewrites it.
Output: 04_results/tables/v11/D/screen_v11_D_gold.json
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C
import pb_paths

t0 = time.time()
SEED = 20261223
rng = np.random.default_rng(SEED)
NPERM = 1000
GMTDIR = pb_paths.GMT_DIR
MARK = ["CDKN1A", "CDKN2A", "GZMB", "PRF1", "GZMH", "NKG7", "TCF7", "LEF1", "CCR7", "CD27", "IL7R", "SELL"]
FROZEN_MD5 = "7203dbe86da56406e2167468175435ab"
FROZEN_AT = "2026-12-22T17:23:28.587650+00:00"

sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig); W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W4 = C.strict_proj_apply_perp(Bv2, W1)


def read_gmt(fn):
    out = {}
    for line in open(GMTDIR / fn, encoding="utf-8", errors="ignore"):
        fs = line.rstrip("\n").split("\t")
        if len(fs) > 2:
            out[fs[0]] = [g for g in fs[2:] if g]
    return out


gobp = read_gmt("GO_Biological_Process_2023.gmt")
react = read_gmt("Reactome_Pathways_2024.gmt")


def exact_key(d, sub):
    for k in d:
        if sub.lower() in k.lower():
            return k
    return None


sets = {}
k1 = exact_key(gobp, "Cellular Senescence (GO:")
k2 = exact_key(react, "Cellular Senescence")
k3 = exact_key(gobp, "Senescence-Associated Secretory Phenotype")
sets["GO_cellular_senescence"] = (gobp.get(k1, []) if k1 else [], "GO_BP:" + str(k1))
sets["Reactome_cellular_senescence"] = (react.get(k2, []) if k2 else [], "Reactome:" + str(k2))
sets["GO_SASP"] = (gobp.get(k3, []) if k3 else [], "GO_BP:" + str(k3))
kr = pd.read_csv(C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv")
known = sorted(set(kr[kr.known_regulators == True]["regulator"].dropna().astype(str)))
sets["known_regulators"] = (known, "Zhu aging anchor known_regulators==True")
sets["markers_12"] = (MARK, "canonical T-cell aging markers (exploratory)")

frp = C.OUT11 / "D" / "FROZEN_gold_standards.csv"
md5_fr = hashlib.md5(frp.read_bytes()).hexdigest()
assert md5_fr == FROZEN_MD5, (md5_fr, FROZEN_MD5)
fr = pd.read_csv(frp)
frozen_at = FROZEN_AT
print("FROZEN(read-only)", frp, len(fr), md5_fr, frozen_at, flush=True)

sym, z = C.load_axis()
X, M = C.load_screen()
d = pd.read_parquet(C.AGE / "CD4_AGE_EFFECTS.parquet")
t1 = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym)
expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    tc = time.time()
    A, tn = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    ti = {t: i for i, t in enumerate(tn)}
    variants = {"C0": A @ W0.T, "C1": A @ W1.T, "C1_Pperp": A @ W4.T}
    for i, k in enumerate(C.AGE6):
        variants[f"C1_src_{k}"] = (A @ W1.T)[:, [i]]
        variants[f"C0_src_{k}"] = (A @ W0.T)[:, [i]]
    l2 = np.linalg.norm(A, axis=1)
    rl2 = rankdata(l2)
    tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
    tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
    strata = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy()
    bin_idx = [np.flatnonzero(strata == q) for q in range(5)]
    entry = {}
    for vn, S in variants.items():
        sc = C.zscore(S).mean(1)
        rsc = rankdata(sc).astype(float)
        Xd = np.column_stack([np.ones(n), rl2])
        resid = rsc - Xd @ np.linalg.lstsq(Xd, rsc, rcond=None)[0]
        stat = np.abs(sc)
        r_stat = rankdata(stat)  # 1-based average ranks
        entry[vn] = {}
        for sname in sets:
            genes = fr[fr.gene_set == sname]["gene"].tolist()
            pos = np.array([ti[g] for g in genes if g in ti])
            if len(pos) < 3:
                entry[vn][sname] = dict(n_in_targets=int(len(pos)), skipped=True)
                continue
            k = len(pos)
            y = np.zeros(n, dtype=int); y[pos] = 1
            auc = float(roc_auc_score(y, stat))
            ap = float(average_precision_score(y, stat))
            try:
                p_mwu = float(mannwhitneyu(stat[y == 1], stat[y == 0], alternative="two-sided",
                                           method="asymptotic").pvalue)
            except Exception:
                p_mwu = None
            # exact rank-sum identity check (numerically identical to roc_auc_score)
            auc_rank = (r_stat[pos].sum() - k * (k + 1) / 2.0) / (k * (n - k))
            assert abs(auc_rank - auc) < 1e-9, (vn, sname, auc_rank, auc)
            # expression-matched permutation (rank-sum AUC)
            bins_pos = np.bincount(strata[pos], minlength=5)
            null = np.empty(NPERM)
            denom = k * (n - k)
            for b in range(NPERM):
                samp = np.concatenate([rng.choice(bin_idx[q], size=int(bins_pos[q]), replace=False)
                                       for q in range(5) if bins_pos[q] > 0])
                null[b] = (r_stat[samp].sum() - k * (k + 1) / 2.0) / denom
            p_perm = float((1 + np.sum(null >= auc)) / (1 + NPERM))
            auc_res = float(roc_auc_score(y, np.abs(resid)))
            sign_conc = None
            if sname == "known_regulators":
                a = kr[kr.dataset_key == C.COEF_KEY[cn]].drop_duplicates("regulator").set_index("regulator")["coef_mean"]
                cc = [(sc[ti[g]], a[g]) for g in genes if g in ti and g in a.index]
                if len(cc) >= 3:
                    sign_conc = round(float(np.mean([np.sign(x) == np.sign(y_) for x, y_ in cc])), 3)
            entry[vn][sname] = dict(n_in_targets=int(len(pos)), auroc=C.rnd(auc), auprc=C.rnd(ap),
                                    mwu_p=p_mwu, perm_p=p_perm, perm_null_mean=C.rnd(null.mean()),
                                    auroc_partial_l2=C.rnd(auc_res), sign_conc_vs_anchor=sign_conc)
        if vn in ["C0", "C1", "C1_Pperp"]:
            print(cn, vn, {s: (entry[vn][s].get("auroc"), entry[vn][s].get("perm_p")) for s in sets}, flush=True)
    out["conditions"][cn] = entry
    print("cond done", cn, round(time.time() - tc, 1), "s", flush=True)

gwas_files = list(C.ZHU_SUPPL.glob("*GWAS*")) + list(C.ZHU_SUPPL.glob("*gwas*")) + list(C.ZHU_SUPPL.glob("*autoimmune*"))
res = dict(meta=C.meta_block("02_code/scripts/v11/D/03b_gold_standard_auroc_fast.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv",
                              GMTDIR / "GO_Biological_Process_2023.gmt", GMTDIR / "Reactome_Pathways_2024.gmt",
                              frp],
                             SEED, t0, note="D2 frozen gold-standard AUROC; nperm=%d; rank-sum null (equiv to roc_auc_score <1e-9)" % NPERM),
           frozen=dict(path=str(frp), md5=md5_fr, frozen_at_utc=frozen_at,
                       sets={k: dict(n_genes_total=len(v[0]), n_on_axis=int((fr.gene_set == k).sum()), source=v[1]) for k, v in sets.items()},
                       terms={"GO_cellular_senescence": k1, "Reactome_cellular_senescence": k2, "GO_SASP": k3},
                       fallback="HAGR GenAge/CellAge unreachable from S1 (curl timeout); MSigDB GO-BP/Reactome senescence sets + Zhu known_regulators used instead"),
           conditions=out["conditions"],
           secondary_gwas=dict(status="NOT RUN" if not any("autoimmune" not in str(f).lower() for f in gwas_files) else "see files",
                               files=[f.name for f in gwas_files],
                               note="only cluster_autoimmune_enrichment_results.suppl_table.csv is present; no target-GWAS table in repo"))
C.save_json(C.OUT11 / "D" / "screen_v11_D_gold.json", res)
print("done", time.time() - t0)
