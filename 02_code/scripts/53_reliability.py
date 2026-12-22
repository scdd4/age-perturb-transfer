"""Step 53 — cross-condition reliability per signature, reliability-weighted consensus, and anchor alignment.

Reads  04_results/tables/screen_method_extra.npz (per-condition scores + targets), screen_method.json,
       aging_prediction_condition_comparison_regulator_coefficients.csv
Fills  screen_method.json  conditions[c].reliability_cross_cond / reliability_weights /
       anchor.reliability_weighted_cons / reliability_weighted_cons_vs_sources  for ALL conditions
       (step 52 computed them only for conditions after the first).
Writes 04_results/tables/screen_method.json (in place), plus screen_reliability.json summary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402
T = ROOT / "04_results" / "tables"
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
COEF_KEY = {"Rest": "CD4T_Rest", "Stim8hr": "CD4T_Stim8hr", "Stim48hr": "CD4T_Stim48hr"}


def main():
    m = json.loads((T / "screen_method.json").read_text())
    ex = np.load(T / "screen_method_extra.npz", allow_pickle=True)
    kcoef = pd.read_csv(pb_paths.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv")
    summ = {}
    for cname in CONDS:
        S = ex[f"{cname}_scores"].astype(np.float64)
        tn = [str(x) for x in ex[f"{cname}_targets"]]
        rel = {}
        for j, nm in enumerate(AGE6):
            vals = []
            for cother in CONDS:
                if cother == cname:
                    continue
                to = ex[f"{cother}_scores"].astype(np.float64)
                tno = [str(x) for x in ex[f"{cother}_targets"]]
                ib = {x: k for k, x in enumerate(tno)}
                pr = [(k, ib[x]) for k, x in enumerate(tn) if x in ib]
                ia_ = [x[0] for x in pr]
                ib_ = [x[1] for x in pr]
                vals.append(float(spearmanr(S[ia_, j], to[ib_, j]).statistic))
            rel[nm] = round(float(np.mean(vals)), 3)
        wv = np.array([max(rel[n], 0.0) for n in AGE6])
        wv = wv / wv.sum()
        Z6 = (S - S.mean(0)) / S.std(0)
        rwc = Z6 @ wv
        r_ = m["conditions"][cname]
        r_["reliability_cross_cond"] = rel
        r_["reliability_weights"] = np.round(wv, 3).tolist()
        r_["reliability_weighted_cons_vs_sources"] = [round(float(spearmanr(rwc, S[:, j]).statistic), 3) for j in range(6)]
        kk = kcoef[kcoef.dataset_key == COEF_KEY[cname]].dropna(subset=["coef_mean"]).drop_duplicates("regulator")
        tidx = {t: i for i, t in enumerate(tn)}
        common = [x for x in kk.regulator if x in tidx]
        ii = np.array([tidx[x] for x in common])
        cv = kk.set_index("regulator").loc[common, "coef_mean"].to_numpy(float)
        r_["anchor"]["reliability_weighted_cons"] = round(float(spearmanr(rwc[ii], cv).statistic), 3)
        croute = kk.set_index("regulator").loc[common, "coef_rank"].to_numpy(float)
        top50 = set(np.argsort(croute)[:50].tolist())
        r_["anchor"]["top50_overlap"]["reliability_weighted_cons"] = int(len(set(np.argsort(-rwc[ii])[:50].tolist()) & top50))
        # cross-condition reliability of the consensus itself (vs consensus in other conditions)
        vals = []
        for cother in CONDS:
            if cother == cname:
                continue
            zo = ex[f"{cother}_zcons"].astype(np.float64)
            tno = [str(x) for x in ex[f"{cother}_targets"]]
            ib = {x: k for k, x in enumerate(tno)}
            pr = [(k, ib[x]) for k, x in enumerate(tn) if x in ib]
            vals.append(float(spearmanr(rwc[[x[0] for x in pr]], zo[[x[1] for x in pr]]).statistic))
        summ[cname] = dict(reliability=rel, weights=r_["reliability_weights"], rwc_anchor=r_["anchor"]["reliability_weighted_cons"],
                           rwc_vs_sources=r_["reliability_weighted_cons_vs_sources"], cons_cross_condition_rho=round(float(np.mean(vals)), 3))
        print(cname, summ[cname], flush=True)
    (T / "screen_method.json").write_text(json.dumps(m, indent=2))
    (T / "screen_reliability.json").write_text(json.dumps(summ, indent=2))
    print("updated")


if __name__ == "__main__":
    main()
