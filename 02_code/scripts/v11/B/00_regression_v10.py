"""Module 0: freeze v10 published reference numbers into regression_v10.json (read-only extraction).

Output: 04_results/tables/v11/B/regression_v10.json
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
T = C.OUT
seed = 20261223
out = {}


def J(name):
    return json.load(open(T / name))


sm = J("screen_method.json")
s10 = J("screen_v10_sources.json")
il = J("screen_v10_infoloss.json")
lo = J("screen_v10_loco.json")
cf = J("screen_v9_closedform.json")
pr = J("screen_v9_projection.json")
rel = J("screen_reliability.json")

# ---- Table 1 / Table 2 headline
t1 = {}
for cn in C.CONDS:
    r = s10["conditions"][cn]["raw"]
    m = s10["conditions"][cn]["module"]
    t1[cn] = dict(raw={k: r[k] for k in ["mean", "within_mean", "between_mean", "pair_min", "pair_max"]},
                  module={k: m[k] for k in ["mean", "within_mean", "between_mean", "pair_min", "pair_max"]})
out["table1_raw_module"] = t1

t2 = {}
for cn in C.CONDS:
    t2[cn] = dict(
        raw={k: il["conditions"][cn]["raw"][k] for k in il["conditions"][cn]["raw"] if not isinstance(il["conditions"][cn]["raw"][k], (list, dict))},
        module={k: il["conditions"][cn]["module"][k] for k in il["conditions"][cn]["module"] if not isinstance(il["conditions"][cn]["module"][k], (list, dict))},
        anchor=sm["conditions"][cn]["anchor"],
        random_basis_null=sm["conditions"][cn]["random_basis_null"],
    )
out["table2_infoloss_anchor"] = t2
out["weights_geometry"] = il["weights"]

# ---- S40 projection audit
s40 = {}
for cn in C.CONDS:
    s40[cn] = {}
    for k in ["raw", "frame_BtB", "strict_pinv", "qr_basis", "disjoint_maxw", "unique_only", "top10_pcs", "top10_pcs_std",
              "random_subspace10", "random_modules_BtB", "random_modules_strict"]:
        v = pr["conditions"][cn][k]
        s40[cn][k] = {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}
out["tableS40_projection"] = s40
out["tableS40_geometry"] = {k: v for k, v in pr["geometry"].items() if not isinstance(v, (list, dict))}

# ---- S41 source-level
s41 = {}
for cn in C.CONDS:
    c = s10["conditions"][cn]
    s41[cn] = {}
    for k in ["raw", "module"]:
        v = c[k]
        keep = {}
        for kk, vv in v.items():
            if isinstance(vv, list) and len(vv) and isinstance(vv[0], (int, float)):
                keep[kk] = vv
            elif isinstance(vv, (int, float)):
                keep[kk] = vv
            elif kk in ("leave_out_OneK1K/Yazar2022", "leave_out_GSE78840/Kasela2017", "leave_out_SoundLife", "leave_out_CIMA/Yin2026", "cohort_bootstrap", "signature_resampling_sensitivity"):
                keep[kk] = vv
        s41[cn][k] = keep
out["tableS41_sources"] = s41

# ---- S46 LOCO
out["tableS46_loco"] = dict(rounds=lo["rounds"], bases=lo["bases"],
                             sensitivity=lo["sensitivity_significance_filtered"])

# ---- S48 non-SoundLife triple
out["tableS48_non_soundlife"] = lo["non_soundlife"]

# ---- S49 information loss full
out["tableS49_infoloss_full"] = dict(weights=il["weights"], conditions=il["conditions"])

# ---- closed-form (text numbers)
out["closedform"] = dict(
    transfer={k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))} for k, v in cf["cross_condition_transfer"].items()},
    identity_max_abs_diff={cn: {k: cf["conditions"][cn][k]["identity_max_abs_diff_rC_vs_pearson_scores"] for k in ["raw", "module"]} for cn in C.CONDS},
)

# ---- reliability (old J_fisher, for audit comparison)
out["reliability_v10_old"] = rel

# ---- headline assertions against v10 published numbers (tol 5e-4)
checks = [
    ("raw Rest mean", t1["Rest"]["raw"]["mean"], 0.1514),
    ("raw Stim8hr mean", t1["Stim8hr"]["raw"]["mean"], 0.1335),
    ("raw Stim48hr mean", t1["Stim48hr"]["raw"]["mean"], 0.1677),
    ("module Rest mean", t1["Rest"]["module"]["mean"], 0.6471),
    ("module Stim8hr mean", t1["Stim8hr"]["module"]["mean"], 0.5732),
    ("module Stim48hr mean", t1["Stim48hr"]["module"]["mean"], 0.5837),
    ("w_erank raw", il["weights"]["raw"]["w_erank_pr"], 4.348),
    ("w_erank module", il["weights"]["module"]["w_erank_pr"], 1.465),
    ("anchor raw Rest", sm["conditions"]["Rest"]["anchor"]["cons_z"], 0.402),
    ("anchor mod Rest", sm["conditions"]["Rest"]["anchor"]["module_proj_cons_z"], 0.408),
    ("neff raw Rest", il["conditions"]["Rest"]["raw"]["neff_spearman_pr"], 3.334),
    ("neff mod Rest", il["conditions"]["Rest"]["module"]["neff_spearman_pr"], 1.771),
]
chk = []
for name, got, exp in checks:
    chk.append(dict(name=name, got=got, expected=exp, abs_dev=round(abs(got - exp), 6), ok=bool(abs(got - exp) <= 5e-4)))
out["assertions"] = chk

res = dict(meta=C.meta_block("02_code/scripts/v11/B/00_regression_v10.py",
                             [T / f for f in ["screen_method.json", "screen_v10_sources.json", "screen_v10_infoloss.json",
                                              "screen_v10_loco.json", "screen_v9_closedform.json", "screen_v9_projection.json",
                                              "screen_reliability.json"]], seed, t0,
                             note="v10 published-number freeze (read-only)"),
           regression=out, all_assertions_ok=all(c["ok"] for c in chk))
C.save_json(C.OUT11 / "B" / "regression_v10.json", res)
print("all ok:", res["all_assertions_ok"], [c for c in chk if not c["ok"]])
print("closedform transfer keys:", list(out["closedform"]["transfer"].keys())[:6])
print("done", time.time() - t0)
