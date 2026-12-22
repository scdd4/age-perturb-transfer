"""Step 64 — export the shipped example data for the `apt` toolkit (06_delivery/ismb_package/apt/examples/):
  - example_real/.npz: the 22-target Freimer panel (three donors x 22 targets x 5,116 genes as a target-level effect matrix),
    the six published age signatures used in the paper (unit-normalised weights over the 5,116-gene axis) and the
    10-module CD4 age module table;
  - example_rest/.npz: target-level pseudobulk effect matrices for the six signatures on the Zhu Rest condition
    (targets x 5,116: mean signed DE log-fold-change of each target's downstream genes; actually the signature score
    is E @ w with E = the target x gene DE matrix stored in screen_logfc_5116.npy) — too large for a repo, so the
    example ships the 22-target panel only plus a 300-target x 5,116 slice (first 300 targets in alphabetical order)
    to keep the file below ~2 MB.
  - meta.json: column names, source names, provenance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths  # noqa: E402
D = ROOT / "01_data" / "derived"
AGE = pb_paths.AGE
RAW = pb_paths.ZHU_SUPPL
OUT = ROOT / "06_delivery" / "ismb_package" / "apt" / "examples" / "example_real"
AGE6 = ["Zhu_OneK1K", "GSE78840", "GSE275067_disc", "GSE271896_rep", "CIMA_CD4", "SoundLife_frozen"]


def build_sig(sym):
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sig = {"Zhu_OneK1K": z["Z1"].astype(float), "GSE78840": z["Z2"].astype(float)}
    d = pd.read_parquet(AGE / "CD4_AGE_EFFECTS.parquet")
    t = d[(d.group == "CD4_T_all") & (d.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE275067_disc"] = t.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    r = pd.read_parquet(AGE / "CD4_AGE_REPLICATION.parquet")
    t2 = r[(r.subset == "CD4_T_all") & (r.model == "age10+sex+cmv+batch")].drop_duplicates("gene")
    sig["GSE271896_rep"] = t2.set_index("gene")["beta_per_decade"].reindex(sym).fillna(0).to_numpy(float)
    c = pd.read_parquet(AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet").drop_duplicates("gene_symbol")
    sig["CIMA_CD4"] = c.set_index("gene_symbol")["V2B_beta"].reindex(sym).fillna(0).to_numpy(float)
    f = pd.read_csv(pb_paths.FROZEN_CSV, usecols=["symbol", "beta"]).groupby("symbol")["beta"].mean()
    sig["SoundLife_frozen"] = f.reindex(sym).fillna(0).to_numpy(float)
    return sig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(D / "arrays.npz", allow_pickle=True)
    sym = [str(x) for x in z["sym2"]]
    sig = build_sig(sym)
    Y2 = z["Y2"].astype(np.float32)                       # (3 donors, 22 targets, 5116)
    E22 = Y2.mean(0)                                      # (22, 5116) donor-mean effect
    W = np.stack([sig[k] / np.linalg.norm(sig[k]) for k in AGE6])
    targets22 = [str(x) for x in z["common"]]
    np.savez_compressed(OUT / "panel22_effects.npz", E=E22, genes=np.array(sym), targets=np.array(targets22),
                        donors_Y2=Y2)
    np.savez_compressed(OUT / "signatures6.npz", genes=np.array(sym), names=np.array(AGE6),
                        **{f"s{i + 1}": W[i].astype(np.float32) for i in range(6)})
    mod = pd.read_parquet(AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
    mod = mod[mod.gene.isin(set(sym))][["gene", "module"]]
    mod.to_csv(OUT / "modules_cd4_v2.csv", index=False)
    # Zhu Rest slice: 300 targets x 5,116 genes (used by the quick-start for the genome-scale default numbers)
    X = np.load(D / "screen_logfc_5116.npy", mmap_mode="r")
    M = np.load(D / "screen_logfc_5116_meta.npz", allow_pickle=True)
    cc = M["cond_codes"]
    sel = np.flatnonzero(cc == 0)[:300]
    tnames = np.array([str(x) for x in M["target_cats"][M["target_codes"][sel]]])
    np.savez_compressed(OUT / "zhu_rest_300targets.npz", E=np.asarray(X[sel], dtype=np.float32), genes=np.array(sym), targets=tnames)
    meta = {"axis_genes": "5,116-gene shared axis (sym2 of arrays.npz)",
            "panel22": "Freimer 2022 CD4 Perturb-seq, 3 donors x 22 targets; E = donor-mean signed log-fold-change vs control; "
                       "donors_Y2 = per-donor matrices; targets = common (22 TF names)",
            "signatures6": "six age signatures used in the paper, unit-normalised over the axis (columns s1..s6 = names)",
            "modules_cd4_v2": "OpenAge CD4 age modules (module,gene): frozen CD4_AGE_MODULES_V2 table from the OpenAge pipeline (GSE275067 discovery / GSE271896 replication); 10 modules, 44-126 genes on the 5,116-gene axis (874 gene-module memberships, 614 distinct genes; docs/module_provenance.md)",
            "zhu_rest_300targets": "first 300 targets (alphabetical) of the Zhu 2026 Rest DE matrix (signed effect = perturbation effect "
                                   "on gene expression); for a quick run of the genome-scale statistics only; the full 11,287-target "
                                   "matrix is available from the paper's data repository",
            "provenance": "Freimer 2022 (GSE171677/GSE171736); Zhu 2026 (GSE314342); CD4 age modules from the OpenAge pipeline (GSE275067/GSE271896); built by 02_code/scripts/64_apt_examples.py"}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for f in OUT.iterdir():
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
