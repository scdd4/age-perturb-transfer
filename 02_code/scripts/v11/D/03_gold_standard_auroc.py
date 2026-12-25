"""D2 (T52/T53): frozen gold-standard gene sets -> AUROC / AUPRC with expression-matched permutation and intensity partial AUROC.

Freeze-first: FROZEN_gold_standards.csv + md5 + timestamp are written BEFORE any scoring.
Gold sets (fallback because HAGR genomics.senescence.info is unreachable from S1; see DEVIATIONS):
  GO_cellular_senescence   : GO-BP term 'Cellular Senescence' genes (two-sided |score|)
  Reactome_cellular_senescence : Reactome 'Cellular Senescence' genes (two-sided)
  GO_SASP                  : GO-BP 'Senescence-Associated Secretory Phenotype' genes (two-sided)
  known_regulators         : known_regulators==True regulators in the Zhu aging-anchor file (two-sided + sign check)
  markers_12               : 12 canonical T-cell aging markers (exploratory, small)
Output: 04_results/tables/v11/D/screen_v11_D_gold.json
"""
import hashlib
import sys
import time
from datetime import datetime, timezone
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
freeze_names = {"GO_cellular_senescence": k1, "Reactome_cellular_senescence": k2, "GO_SASP": k3}

rows = []
for sname, (genes, src) in sets.items():
    for g in sorted(set(genes)):
        if g in sym2ix:
            rows.append(dict(gene_set=sname, source=src, gene=g, axis_index=sym2ix[g],
                             direction="two_sided_abs_score" if sname != "markers_12" else "two_sided_abs_score"))
fr = pd.DataFrame(rows)
frp = C.OUT11 / "D" / "FROZEN_gold_standards.csv"
frp.parent.mkdir(parents=True, exist_ok=True)
fr.to_csv(frp, index=False)
md5_fr = hashlib.md5(frp.read_bytes()).hexdigest()
frozen_at = datetime.now(timezone.utc).isoformat()
print("FROZEN", frp, len(fr), md5_fr, frozen_at)
print(fr.groupby("gene_set").size().to_dict(), flush=True)

# ---- scoring
X, M = C.load_screen()
d = pd.read_parquet(C.AGE / "CD4_AGE_EFFECTS.parquet")
t1 = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym)
expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)

out = {"conditions": {}}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    n = A.shape[0]
    ti = {t: i for i, t in enumerate(tn)}
    variants = {"C0": A @ W0.T, "C1": A @ W1.T, "C1_Pperp": A @ W4.T}
    for i, k in enumerate(C.AGE6):
        variants[f"C1_src_{k}"] = (A @ W1.T)[:, [i]]
        variants[f"C0_src_{k}"] = (A @ W0.T)[:, [i]]
    l2 = np.linalg.norm(A, axis=1)
    rl2 = rankdata(l2)
    # target gene expression (mean_log2cpm of the perturbed gene) for matching
    tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
    tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
    strata = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy()
    entry = {}
    for vn, S in variants.items():
        sc = C.zscore(S).mean(1)
        rsc = rankdata(sc).astype(float)
        # partial residual on rank(||A||2)
        Xd = np.column_stack([np.ones(n), rl2])
        resid = rsc - Xd @ np.linalg.lstsq(Xd, rsc, rcond=None)[0]
        entry[vn] = {}
        for sname in sets:
            genes = fr[fr.gene_set == sname]["gene"].tolist()
            pos = np.array([ti[g] for g in genes if g in ti])
            if len(pos) < 3:
                entry[vn][sname] = dict(n_in_targets=int(len(pos)), skipped=True)
                continue
            y = np.zeros(n, dtype=int); y[pos] = 1
            stat = np.abs(sc)
            auc = float(roc_auc_score(y, stat))
            ap = float(average_precision_score(y, stat))
            try:
                p_mwu = float(mannwhitneyu(stat[y == 1], stat[y == 0], alternative="two-sided").pvalue)
            except Exception:
                p_mwu = None
            # expression-matched permutation
            bins_pos = np.bincount(strata[pos], minlength=5)
            null = np.empty(NPERM)
            for b in range(NPERM):
                samp = np.concatenate([rng.choice(np.flatnonzero(strata == q), size=int(bins_pos[q]), replace=False)
                                       for q in range(5) if bins_pos[q] > 0])
                yb = np.zeros(n, dtype=int); yb[samp] = 1
                null[b] = roc_auc_score(yb, stat)
            p_perm = float((1 + np.sum(null >= auc)) / (1 + NPERM))
            auc_res = float(roc_auc_score(y, np.abs(resid)))
            # sign concordance for known regulators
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

# secondary GWAS table check
gwas_files = list(C.ZHU_SUPPL.glob("*GWAS*")) + list(C.ZHU_SUPPL.glob("*gwas*")) + list(C.ZHU_SUPPL.glob("*autoimmune*"))
res = dict(meta=C.meta_block("02_code/scripts/v11/D/03_gold_standard_auroc.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv",
                              GMTDIR / "GO_Biological_Process_2023.gmt", GMTDIR / "Reactome_Pathways_2024.gmt"],
                             SEED, t0, note="D2 frozen gold-standard AUROC; nperm=%d" % NPERM),
           frozen=dict(path=str(frp), md5=md5_fr, frozen_at_utc=frozen_at,
                       sets={k: dict(n_genes_total=len(v[0]), n_on_axis=int((fr.gene_set == k).sum()), source=v[1]) for k, v in sets.items()},
                       terms=freeze_names,
                       fallback="HAGR GenAge/CellAge unreachable from S1 (curl timeout); MSigDB GO-BP/Reactome senescence sets + Zhu known_regulators used instead"),
           conditions=out["conditions"],
           secondary_gwas=dict(status="NOT RUN" if not any("autoimmune" not in str(f).lower() for f in gwas_files) else "see files",
                               files=[f.name for f in gwas_files],
                               note="only cluster_autoimmune_enrichment_results.suppl_table.csv is present; no target-GWAS table in repo"))
C.save_json(C.OUT11 / "D" / "screen_v11_D_gold.json", res)
print("done", time.time() - t0)
