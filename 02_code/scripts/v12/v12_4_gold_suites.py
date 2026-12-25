#!/usr/bin/env python3
"""V12-4: K_total consensus blind test against frozen v11b gold standards Suites 2-4 + Zhu anchor."""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
import v12_common as V

OUT = V.V12 / "v12_4_gold_suites.json"
FRZ = ROOT / "04_results/tables/v11b/FROZEN_v11b_standards"
SEED = V.SEED
NPERM = 1000
NBOOT = 1000
METHODS = ["M0_C0", "M1_C1", "M1_rel_wt", "M5_V2", "Soft_Multi_CV",
           "M_Ridge_SVD_GD", "M_Ridge_SVD_tail"]


def build_tests(tn, zh, gm, ca, sm, gw, dr, tc):
    ti = {g: i for i, g in enumerate(tn)}
    n = len(tn); all_ix = np.arange(n); tests = []
    def add(name, suite, kind, pos_genes, neg_genes=None, sign=1, universe="all", note=""):
        pos = np.array([ti[g] for g in pos_genes if g in ti], dtype=int)
        pos = np.unique(pos)
        if len(pos) < 3:
            return
        if universe == "all":
            univ = all_ix
        else:
            assert universe == "twoclass", ("unsupported universe", universe)
            neg = np.array([ti[g] for g in (neg_genes or []) if g in ti], dtype=int)
            neg = np.unique(neg)
            if len(neg) < 3:
                return
            assert len(np.intersect1d(pos, neg)) == 0, ("pos/neg overlap", name)
            univ = np.sort(np.concatenate([pos, neg]))
            assert len(univ) == len(pos) + len(neg), ("universe != pos U neg", name, len(univ), len(pos), len(neg))
            assert len(np.unique(univ)) == len(univ), ("duplicate universe indices", name)
        if kind == "twoclass":
            assert universe == "twoclass", ("twoclass must use universe='twoclass'", name)
        y = np.zeros(len(univ), dtype=int)
        if kind == "twoclass":
            idx = np.searchsorted(univ, pos); y[idx] = 1
            tests.append(dict(name=name, suite=suite, kind=kind, univ=univ, y=y, sign=None, note=note))
        elif kind == "signed_bg":
            idx = np.searchsorted(univ, pos); y[idx] = 1
            tests.append(dict(name=name, suite=suite, kind=kind, univ=univ, y=y, sign=float(sign), note=note))
        elif kind == "abs":
            idx = np.searchsorted(univ, pos); y[idx] = 1
            tests.append(dict(name=name, suite=suite, kind=kind, univ=univ, y=y, sign=None, note=note))
    add("genage_human|abs", "S2", "abs", zh.gene.tolist(), note="GenAge human |score| enrichment")
    gmn = gm[~gm.conflict.astype(bool)].copy()
    pro = gmn[gmn.expected_sign == 1].human_symbol.tolist()
    anti = gmn[gmn.expected_sign == -1].human_symbol.tolist()
    add("genage_models|twoclass_pro_vs_anti", "S2", "twoclass", pro, anti, universe="twoclass", note="Pro-Longevity vs Anti-Longevity; raw score higher in Pro")
    add("genage_models|pro_vs_bg", "S2", "signed_bg", pro, sign=+1, note="Pro-Longevity knockdown expected pro-aging (>0)")
    add("genage_models|anti_vs_bg", "S2", "signed_bg", anti, sign=-1, note="Anti-Longevity knockdown expected younger (<0)")
    ind = ca[ca.expected_sign == -1].gene.tolist()
    inh = ca[ca.expected_sign == 1].gene.tolist()
    add("cellage|twoclass_inhibits_vs_induces", "S2", "twoclass", inh, ind, universe="twoclass", note="Inhibits vs Induces; raw score higher in Inhibits")
    add("cellage|inhibits_vs_bg", "S2", "signed_bg", inh, sign=+1, note="Inhibits knockdown expected pro-aging (>0)")
    add("cellage|induces_vs_bg", "S2", "signed_bg", ind, sign=-1, note="Induces knockdown expected younger (<0)")
    add("senmayo|abs", "S2", "abs", sm.gene.tolist(), note="SenMayo |score| enrichment")
    add("gwas_union|abs", "S3", "abs", gw.gene.tolist(), note="Longevity GWAS union |score| enrichment")
    for st, nm in [("Timmers2019_eLife", "gwas_timmers|abs"), ("Deelen2019_NatCommun", "gwas_deelen|abs"), ("Zenin2019_CommunBiol", "gwas_zenin|abs")]:
        gs = gw[gw.study.str.contains(st, regex=False)].gene.tolist()
        add(nm, "S3", "abs", gs, note=f"{st} |score| enrichment")
    drt = dr.drop_duplicates("target")
    add("drug_targets|dir_neg", "S3", "signed_bg", drt.target.tolist(), sign=-1, note="inhibitor targets knockdown expected younger (<0)")
    add("drug_targets|abs", "S3", "abs", drt.target.tolist(), note="drug targets |score| enrichment")
    stem = tc[tc.expected_sign == 1].gene.tolist()
    drv = tc[tc.expected_sign == -1].gene.tolist()
    add("tcell|twoclass_stem_vs_driver", "S4", "twoclass", stem, drv, universe="twoclass", note="stemness-maintenance vs exhaustion/senescence drivers; raw score higher in stem")
    add("tcell|stem_vs_bg", "S4", "signed_bg", stem, sign=+1, note="stem regulator knockdown expected pro-aging (>0)")
    add("tcell|driver_vs_bg", "S4", "signed_bg", drv, sign=-1, note="driver knockdown expected younger (<0)")
    add("tcell|abs", "S4", "abs", tc.gene.tolist(), note="T-cell regulator |score| enrichment")
    return tests


def stat_of(sc, tst):
    v = sc[tst["univ"]]
    if tst["kind"] == "abs": return np.abs(v)
    if tst["kind"] == "signed_bg": return tst["sign"] * v
    return v


def auc_rank(ranks, y):
    k = int(y.sum()); n = len(y)
    return (ranks[y == 1].sum() - k * (k + 1) / 2.0) / (k * (n - k))


def bh(pvals):
    p = np.asarray(pvals, float); m = len(p)
    if m == 0: return np.array([])
    order = np.argsort(p); q = np.empty(m); prev = 1.0
    for r in range(m - 1, -1, -1):
        val = min(prev, p[order[r]] * m / (r + 1)); q[order[r]] = val; prev = val
    return q


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    z, audit = V.load_v12()
    order = audit["mix_order"]; K = len(order)
    W0, W1, _, _ = V.get_weights(z, "mix")
    rel, _, _ = V.load_reliability(audit, order)
    sym, _ = V.C.load_axis()
    Bv2, _ = V.C.v2_basis(sym)
    X, M = V.C.load_screen()
    # expression covariate
    d = pd.read_parquet(V.C.AGE / "CD4_AGE_EFFECTS.parquet")
    t1 = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    expr_axis = t1.set_index("gene")["mean_log2cpm"].reindex(sym)
    expr_axis = expr_axis.fillna(expr_axis.median()).to_numpy(float)
    sym2ix = {s: i for i, s in enumerate(sym)}
    zh = pd.read_csv(FRZ / "FROZEN_genage_human.csv")
    gm = pd.read_csv(FRZ / "FROZEN_genage_models_human.csv")
    ca = pd.read_csv(FRZ / "FROZEN_cellage.csv")
    sm = pd.read_csv(FRZ / "FROZEN_senmayo.csv")
    gw = pd.read_csv(FRZ / "FROZEN_longevity_gwas_union.csv")
    dr = pd.read_csv(FRZ / "FROZEN_drug_targets.csv")
    tc = pd.read_csv(FRZ / "FROZEN_tcell_regulators.csv")

    out = {"conditions": {}, "tests": {}, "anchors": {}, "meta": dict(seed=SEED, nperm=NPERM, nboot=NBOOT, elapsed_sec=0)}
    all_p = []
    for ci, cn in enumerate(V.C.CONDS):
        tc0 = time.time()
        A, tn = V.C.cond_matrix(X, M, ci)
        n = A.shape[0]
        # build methods
        sc = {}
        S0 = A @ W0.T; S1 = A @ W1.T
        sc["M0_C0"] = np.stack([V.zscore(S0[:, j]) for j in range(K)], 1).mean(1)
        sc["M1_C1"] = np.stack([V.zscore(S1[:, j]) for j in range(K)], 1).mean(1)
        rw = np.maximum(rel, 0.01); rw = rw / rw.sum()
        sc["M1_rel_wt"] = np.stack([V.zscore(S1[:, j]) for j in range(K)], 1) @ rw
        Wp = V.C.strict_proj_apply_perp(Bv2, W1)
        Sp = A @ Wp.T
        Spz = (Sp - Sp.mean(0)) / np.maximum(Sp.std(0), 1e-12)
        sc["M5_V2"] = Spz.mean(1)
        best_a, cvcurve = V.auto_alpha(W1, A)
        Q = V.q_from_basis(V.multi_basis_from_signatures(W1, 200))
        Wsh = np.stack([V.shrink_vec(w, Q, best_a) for w in W1])
        Ssh = A @ Wsh.T
        Sshz = (Ssh - Ssh.mean(0)) / np.maximum(Ssh.std(0), 1e-12)
        sc["Soft_Multi_CV"] = Sshz.mean(1)
        for mode, nm in [("gd", "M_Ridge_SVD_GD"), ("tail", "M_Ridge_SVD_tail")]:
            apply, pm = V.ridge_operator(W1, mode=mode, A=A)
            wtr = apply(W1)
            wc = np.mean(wtr, 0); wc /= max(np.linalg.norm(wc), 1e-12)
            sc[nm] = A @ wc
            out.setdefault("ridge_params", {}).setdefault(cn, {})[nm] = pm
        # Zhu anchor
        coef, crank = V.C.anchor_regulator(cn)
        anc = {}
        for m in METHODS:
            v = sc[m]
            # direct Spearman on common target names
            ti = {g: i for i, g in enumerate(tn)}
            common = [g for g in coef.index if g in ti]
            ii = np.array([ti[g] for g in common])
            cv = coef.loc[common].to_numpy(float)
            anc[m] = dict(spearman=round(float(spearmanr(v[ii], cv).statistic), 4), n=int(len(common))) if len(ii) >= 5 else None
        out["anchors"][cn] = anc
        # tests
        tests = build_tests(tn, zh, gm, ca, sm, gw, dr, tc)
        l2 = np.linalg.norm(A, axis=1); rl2 = rankdata(l2).astype(float); rrow = rankdata(A.mean(1)).astype(float)
        tg_expr = np.array([expr_axis[sym2ix[t]] if t in sym2ix else np.nan for t in tn])
        tg_expr = np.where(np.isfinite(tg_expr), tg_expr, np.nanmedian(tg_expr))
        strata = pd.qcut(pd.Series(tg_expr).rank(method="first"), 5, labels=False).to_numpy()
        for tst in tests:
            univ = tst["univ"]; y = tst["y"]; nu = len(univ); k = int(y.sum())
            st_u = strata[univ]
            bins = [np.flatnonzero(st_u == q) for q in range(5)]
            k_per_bin = np.bincount(st_u[y == 1], minlength=5)
            # pre-generate permutation draws shared across methods
            draws = []
            for b in range(NPERM):
                samp = np.concatenate([rng.choice(bins[q], size=int(k_per_bin[q]), replace=False)
                                       for q in range(5) if k_per_bin[q] > 0])
                yb = np.zeros(nu, dtype=int); yb[samp] = 1
                draws.append(yb)
            stat_m = {m: stat_of(sc[m], tst) for m in METHODS}
            rank_m = {m: rankdata(stat_m[m]) for m in METHODS}
            Xd = np.column_stack([np.ones(nu), rl2[univ], rrow[univ]])
            Xd_l2 = np.column_stack([np.ones(nu), rl2[univ]])
            res_entry = {}
            for m in METHODS:
                r = rank_m[m]; auc = auc_rank(r, y)
                null = np.array([auc_rank(r, yb) for yb in draws])
                p_perm = float((1 + np.sum(null >= auc)) / (1 + NPERM))
                rsc = rankdata(stat_m[m]).astype(float)
                resid = rsc - Xd @ np.linalg.lstsq(Xd, rsc, rcond=None)[0]
                auc_part = float(roc_auc_score(y, np.abs(resid) if tst["kind"] == "abs" else resid))
                resid2 = rsc - Xd_l2 @ np.linalg.lstsq(Xd_l2, rsc, rcond=None)[0]
                auc_part_l2 = float(roc_auc_score(y, np.abs(resid2) if tst["kind"] == "abs" else resid2))
                res_entry[m] = dict(auroc=round(float(auc), 4), perm_p=round(p_perm, 5),
                                    perm_null_mean=round(float(null.mean()), 4),
                                    auroc_partial_l2_rowmean=round(auc_part, 4),
                                    auroc_partial_l2=round(auc_part_l2, 4))
                all_p.append((tst["suite"], m, tst["name"], cn, p_perm))
            # paired bootstrap
            boot = {m: np.empty(NBOOT) for m in METHODS}
            for b in range(NBOOT):
                ix = rng.integers(0, nu, nu); yb = y[ix]
                if yb.sum() == 0 or yb.sum() == nu:
                    for m in METHODS: boot[m][b] = np.nan
                    continue
                for m in METHODS:
                    boot[m][b] = auc_rank(rankdata(stat_m[m][ix]), yb)
            comp = {}
            for m in METHODS:
                d0 = boot[m] - boot["M0_C0"]; d1 = boot[m] - boot["M1_C1"]
                def summ(dv):
                    dv = dv[np.isfinite(dv)]
                    if len(dv) == 0: return None
                    p = 2 * min(float(np.mean(dv <= 0)), float(np.mean(dv >= 0)))
                    return dict(mean=round(float(dv.mean()), 4),
                                ci95=[round(float(np.quantile(dv, .025)), 4), round(float(np.quantile(dv, .975)), 4)],
                                p_two_sided=round(min(p, 1.0), 4))
                comp[m] = dict(vs_M0=summ(d0), vs_M1=summ(d1))
            out["tests"].setdefault(tst["name"], {"suite": tst["suite"], "kind": tst["kind"], "note": tst["note"], "conditions": {}})
            out["tests"][tst["name"]]["conditions"][cn] = dict(n_pos=k, n_universe=nu, methods=res_entry, bootstrap=comp)
            print(cn, tst["name"], "M0", res_entry["M0_C0"]["auroc"], "M1", res_entry["M1_C1"]["auroc"],
                  "RidgeGD", res_entry["M_Ridge_SVD_GD"]["auroc"], flush=True)
        out["conditions"][cn] = dict(n_targets=int(n), auto_alpha=best_a, auto_alpha_curve=cvcurve)
        print("cond done", cn, round(time.time() - tc0, 1), "s", flush=True)
    # BH
    bh_res = {}
    for suite in ["S2", "S3", "S4"]:
        rows = [(m, t, c, p) for (s, m, t, c, p) in all_p if s == suite]
        if rows:
            q = bh([r[3] for r in rows])
            for (m, t, c, p), qv in zip(rows, q):
                bh_res.setdefault(suite, {})[f"{t}|{c}|{m}"] = dict(p=round(p, 5), q=round(float(qv), 5))
            out.setdefault("bh_summary", {})[suite] = dict(n_tests=len(rows), n_q_lt_05=int((q < 0.05).sum()),
                                                            min_q=round(float(q.min()), 5))
    out["bh"] = bh_res
    out["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
    V.save_json(OUT, out)
    print("DONE", out["meta"], flush=True)


if __name__ == "__main__":
    main()
