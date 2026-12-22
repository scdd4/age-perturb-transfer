"""Step 20 — reproduction of the trial results from arrays.npz + paired bootstrap CIs.

Reads only /home/sine/ProB/01_data/derived/arrays.npz.
Outputs 04_results/tables/trial_repro.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import age, gram, part, split, summary, unit  # noqa: E402

OUT = ROOT / "04_results" / "tables"
CONDS = ["Rest", "Stim8hr", "Stim48hr"]


def main():
    z = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    R, C = z["raw"]
    Z1, Z2 = z["Z1"], z["Z2"]
    K = z["common"]
    Y2 = z["Y2"]

    outs = {}
    outs["Freimer"] = summary(R, C)
    outs["predict"] = split(R, C)
    outs["filters"] = summary(*z["Q"], reps=0)
    outs["depth"] = summary(*z["adj"], reps=0)
    outs["without_targets"] = summary(z["R0"], C, reps=0)
    outs["age"] = age(Y2, Z1, Z2)

    # per-donor-pair detail for age: 3 donors x 2 refs -> 6 directed pairs
    t = []
    for h in [Z1, Z2]:
        v = Y2 @ (h / np.linalg.norm(h))
        t.append(v.argsort(axis=1).argsort(axis=1))
    X, Y = unit(t[0]), unit(t[1])
    M = X @ Y.T
    outs["age"]["matrix"] = M.tolist()

    # ------- target-level bootstrap over 22 targets for the cross-donor age rho -------
    rng = np.random.default_rng(20261218)
    n_t = Y2.shape[1]
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, n_t, n_t)
        v1 = Y2[:, idx, :] @ (Z1 / np.linalg.norm(Z1))
        v2 = Y2[:, idx, :] @ (Z2 / np.linalg.norm(Z2))
        t1 = v1.argsort(axis=1).argsort(axis=1)
        t2 = v2.argsort(axis=1).argsort(axis=1)
        xs, ys = unit(t1), unit(t2)
        mm = xs @ ys.T
        boots.append(mm[~np.eye(len(xs), dtype=bool)].mean())
    outs["age"]["boot_ci95"] = np.quantile(boots, [0.025, 0.975]).tolist()
    outs["age"]["boot_sd"] = float(np.std(boots))
    # gene-subsample sensitivity: 90% of signature genes drawn without replacement
    gboots = []
    n_g = Y2.shape[2]
    for _ in range(100):
        gi = rng.choice(n_g, int(0.9 * n_g), replace=False)
        v1 = Y2[:, :, gi] @ (Z1[gi] / np.linalg.norm(Z1[gi]))
        v2 = Y2[:, :, gi] @ (Z2[gi] / np.linalg.norm(Z2[gi]))
        xs = unit(v1.argsort(axis=1).argsort(axis=1))
        ys = unit(v2.argsort(axis=1).argsort(axis=1))
        mm = xs @ ys.T
        gboots.append(mm[~np.eye(len(xs), dtype=bool)].mean())
    outs["age"]["gene_subsample90_ci95"] = np.quantile(gboots, [0.025, 0.975]).tolist()

    for key in CONDS:
        t_ = z[key + "idx"]
        E = z[key + "rna"]
        outs[key] = dict(external=summary(gram(E), part(C, t_), False),
                         internal=summary(part(R, t_), part(C, t_), reps=0),
                         age=age(E, Z1, Z2),
                         predict=split(gram(E), part(C, t_), False))
    loo = []
    for k in range(len(K)):
        tt = np.delete(np.arange(len(K)), k)
        loo.append(summary(part(R, tt), part(C, tt), reps=0)["average"])
    outs["remove_one"] = [float(min(loo)), float(max(loo))]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trial_repro.json").write_text(json.dumps(outs, indent=2))
    for k, v in outs.items():
        print(k, str(v)[:400])


if __name__ == "__main__":
    main()
