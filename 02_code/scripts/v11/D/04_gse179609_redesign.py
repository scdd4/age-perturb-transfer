"""D3 (T54): GSE179609 external age-cohort redesign (C0/C1, TF/regulator subset, sign concordance) + power analysis.

GSE179609 age coefficients (per decade, adjusted for sex, batch, location) from C.load_gse179609.
TF/regulator subset = 11 convergence TFs (screen_v5.json GSE218985 x Zhu) + Zhu anchor known_regulators (operationalisation).
Power: donor split-half reliability of the GSE179609 age coefficients (Spearman-Brown) -> minimal detectable |rho| at 80% power.
Output: 04_results/tables/v11/D/screen_v11_D_gse179609.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
TFS11 = ["MYB", "HIC1", "FOXD2", "NR1D1", "NFATC3", "BATF3", "GABPA", "BATF", "JUN", "BHLHE40", "KLF2"]
sym, z = C.load_axis()
G = len(sym)
sym2ix = {s: i for i, s in enumerate(sym)}
sig = C.load_signatures(sym)
W0 = C.weights_c0(sig); W1 = C.weights_c1(sig)
Bv2, _ = C.v2_basis(sym)
W4 = C.strict_proj_apply_perp(Bv2, W1)
b609 = C.load_gse179609(sym)
kr = pd.read_csv(C.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv")
known = sorted(set(kr[kr.known_regulators == True]["regulator"].dropna().astype(str)))
REG_SUB = sorted(set(TFS11) | set(known))
reg_idx = np.array([sym2ix[g] for g in REG_SUB if g in sym2ix])

X, M = C.load_screen()
out = {"conditions": {}, "subsets": ["CD4_BulkNaive", "CD4_BulkNonNaive", "CD4_Treg"]}
for ci, cn in enumerate(C.CONDS):
    A, tn = C.cond_matrix(X, M, ci)
    ok = np.array([t in sym2ix for t in tn])
    gi = np.array([sym2ix[t] for t in tn[ok]])
    is_reg = np.array([t in REG_SUB for t in tn[ok]])
    variants = {"C0": A @ W0.T, "C1": A @ W1.T, "C1_Pperp": A @ W4.T}
    for i, k in enumerate(C.AGE6):
        variants[f"C1_src_{k}"] = (A @ W1.T)[:, [i]]
    e = {}
    for vn, S in variants.items():
        cons = C.zscore(S).mean(1)
        v = {}
        for sub, bv in b609.items():
            b = bv[gi]
            v[sub] = dict(all=C.rnd(float(spearmanr(cons[ok], b).statistic)),
                          abs_all=C.rnd(abs(float(spearmanr(cons[ok], b).statistic))),
                          tf_regulator=C.rnd(float(spearmanr(cons[ok][is_reg], b[is_reg]).statistic)) if is_reg.sum() > 5 else None,
                          sign_concordance_all=C.rnd(float(np.mean(np.sign(cons[ok]) == np.sign(b)))),
                          n_common=int(ok.sum()), n_reg=int(is_reg.sum()))
        e[vn] = v
    out["conditions"][cn] = e
    print(cn, "C0", {s: e["C0"][s]["all"] for s in b609}, "C1", {s: e["C1"][s]["all"] for s in b609},
          "C1_Pperp", {s: e["C1_Pperp"][s]["all"] for s in b609}, flush=True)

# ---------------- power analysis: donor split-half reliability of GSE179609 age coefficients
d609 = pd.read_csv(C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz").dropna(subset=["geneSymbol"]).drop_duplicates("geneSymbol").set_index("geneSymbol")
m609 = pd.read_csv(C.EXT / "gse179609" / "cd4_meta_clean.tsv", sep="\t")
m609["age"] = m609["age"].astype(float)


def age_coef(mm):
    Dm = d609.reindex(sym)
    Y = Dm[mm["title"]].fillna(0).to_numpy(float).T
    age = mm["age"].to_numpy() / 10.0
    sex = (mm["Sex"].to_numpy() == "Male").astype(float)
    batch = pd.get_dummies(mm["library preparation group"].astype(str), drop_first=True).to_numpy(float)
    loc = (mm["sample acquisition location"].to_numpy() == "NIA").astype(float)
    Xd = np.column_stack([np.ones(len(age)), age, sex, batch, loc])
    return np.linalg.lstsq(Xd, Y, rcond=None)[0][1]


power = {}
for sub in out["subsets"]:
    mm = m609[m609["cell subset"] == sub]
    donors = sorted(mm["donor id"].astype(str).unique())
    h1 = donors[0::2]; h2 = donors[1::2]
    b1 = age_coef(mm[mm["donor id"].astype(str).isin(h1)])
    b2 = age_coef(mm[mm["donor id"].astype(str).isin(h2)])
    r_half = float(spearmanr(b1, b2).statistic)
    r_full = 2 * r_half / (1 + r_half)
    n = 5100
    rho_min_obs = (1.959964 + 0.841621) / np.sqrt(n - 3)
    power[sub] = dict(n_samples=int(len(mm)), n_donors=len(donors), n_donors_half=[len(h1), len(h2)],
                      r_half_donor_split=round(r_half, 4), r_full_sb=round(r_full, 4),
                      rho_min_observed_80pct=round(float(rho_min_obs), 4),
                      rho_min_disattenuated_80pct=round(float(rho_min_obs / np.sqrt(max(r_full, 1e-6))), 4),
                      observed_C1_all=out["conditions"]["Rest"]["C1"][sub]["all"],
                      observed_C1_tf=out["conditions"]["Rest"]["C1"][sub]["tf_regulator"])
    print("power", sub, power[sub], flush=True)

res = dict(meta=C.meta_block("02_code/scripts/v11/D/04_gse179609_redesign.py",
                             [C.D / "screen_logfc_5116.npy", C.D / "screen_logfc_5116_meta.npz", C.D / "arrays.npz",
                              C.AGE / "CD4_AGE_MODULES_V2.parquet", C.AGE / "CD4_AGE_EFFECTS.parquet",
                              C.AGE / "CD4_AGE_REPLICATION.parquet", C.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet",
                              C.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv",
                              C.EXT / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz", C.EXT / "gse179609" / "cd4_meta_clean.tsv"],
                             SEED, t0, note="D3 GSE179609 redesign + power"),
           tf_regulator_subset=REG_SUB, tf11=TFS11, conditions=out["conditions"], power=power)
C.save_json(C.OUT11 / "D" / "screen_v11_D_gse179609.json", res)
print("done", time.time() - t0)
