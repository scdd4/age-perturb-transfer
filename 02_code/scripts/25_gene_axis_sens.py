"""Step 25 — gene-axis sensitivity: does the external (GSE78840) coverage requirement drive the primary result?

Recomputes the Freimer RNA response tensor (3 donors x 22 targets x genes) from the raw
counts on three nested feature axes defined by the trial:
  g   (7,422 genes): detected in >=half controls, unique symbol, in Zhu signature table
  ix  (5,653 genes): g genes also present in the Zhu RNA matrix (ENSG id)
  ix2 (5,116 genes): ix genes also mapped on the GSE78840 array (the main axis)

For each axis reports:
  * same-source cross-donor Spearman (Zhu signature alone, 6 directed donor pairs)
  * cross-source cross-donor Spearman (Zhu vs GSE78840; GSE78840 weights set to 0 on genes
    outside ix2 so the comparison is defined on the larger axis)
  * the Pearson correlation of the two weight vectors on the genes where both are defined
Outputs 04_results/tables/gene_axis_sens.json
"""
import gzip  # noqa: F401
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
from pb_core import unit  # noqa: E402

RAW = Path("/home/sine/oa35/02_data/raw")
OUT = ROOT / "04_results" / "tables"


def rank_rows(v):
    return v.argsort(axis=-1).argsort(axis=-1)


def primary(y, z1, z2):
    """Same-source (z1) and cross-source (z1 vs z2) cross-donor mean Spearman on tensor y (D,T,G)."""
    def rho_mat(w1, w2):
        s1 = y @ (w1 / np.linalg.norm(w1))
        s2 = y @ (w2 / np.linalg.norm(w2))
        return unit(rank_rows(s1)) @ unit(rank_rows(s2)).T
    M11 = rho_mat(z1, z1)
    M12 = rho_mat(z1, z2)
    off = ~np.eye(y.shape[0], dtype=bool)
    return dict(same_source_zhu=float(M11[off].mean()), cross_source=float(M12[off].mean()),
                within_donor_cross=float(np.diag(M12).mean()),
                mat_cross=np.round(M12, 4).tolist())


def main():
    file = RAW / "GSE171677" / "GSE171677_RNA_UMI_dedup_counts.txt.gz"
    a = pd.read_csv(file, sep="\t", usecols=lambda x: x == "Geneid" or x.startswith("Donor_"))
    genes = a.pop("Geneid").str.split(".").str[0]
    r = a.to_numpy(dtype=float)
    c = r / r.sum(axis=0) * 1e6
    cid = [i for i, x in enumerate(a) if "_AAVS1_" in x and x != "Donor_4_AAVS1_6"]
    keep = ((c[:, cid] >= 1).sum(axis=1) >= int(np.ceil(len(cid) / 2))) & ~genes.duplicated(keep=False).to_numpy()

    sig = pd.read_csv(RAW / "GSE314342_czi/suppl_tables/CD4T_aging_signature_DE_results_full.suppl_table.csv")
    zb = np.load(ROOT / "01_data/derived/arrays.npz", allow_pickle=False)
    ens2 = [str(x) for x in zb["ens2"]]
    sym2 = [str(x) for x in zb["sym2"]]
    Z2_full = zb["Z2"].astype(float)
    z2_by_sym = dict(zip(sym2, Z2_full))
    zhu = sig.set_index("variable")["zscore"]
    # Zhu RNA gene set (ENSG ids available in the Zhu matrix): the 5,116 axis is a subset of it.
    with np.load("/home/sine/ProA/01_data/derived/responses.npz", allow_pickle=False) as zp:
        ens_axis = set(str(x) for x in zp["zhu_gene_" + str(zp["zhu_pair"][0])])
    # g: in Zhu table, excluding target pool genes; ix: g in Zhu RNA ENSG set; ix2: on GSE78840 array
    uko = json.loads((ROOT / "01_data/derived/build_audit.json").read_text())["stats"]["union_ko"]
    name_by_id = sig.set_index("variable")["gene_name"]
    ok_sym = ~genes.map(name_by_id).isin(set(uko)).to_numpy()
    keep_g = keep & genes.isin(zhu.index.to_numpy()).to_numpy() & ok_sym
    g_genes = genes[keep_g]
    zhu_sym = sig.set_index("variable")["gene_name"]
    g_sym = zhu_sym.loc[g_genes].to_numpy()
    g_ens = g_genes.to_numpy()
    ix = np.array([e in ens_axis for e in g_ens])
    # ix2 requires a unique symbol that is present on the GSE78840 array (arrays.npz sym2 gives the 5,116 symbols)
    sym_ok = pd.Series(g_sym).isin(z2_by_sym).to_numpy()
    sym_uniq = ~pd.Series(g_sym).duplicated(keep=False).to_numpy()
    ix2 = ix & sym_ok & sym_uniq

    ds = ["1", "3", "4"]
    common = list(zb["common"])
    x = np.log2(1 + c[keep_g])
    Y = np.stack([x[:, [a.columns.get_loc("Donor_" + dd + "_" + t) for t in common]].T for dd in ds])
    Y -= Y.mean(axis=1, keepdims=True)
    print("axis sizes", int(keep_g.sum()), len(g_genes), int(ix.sum()), int(ix2.sum()), Y.shape, flush=True)

    z1_full = zhu.loc[g_ens].to_numpy(float)
    z2_sym_aligned = np.array([z2_by_sym.get(s, 0.0) for s in g_sym])
    out = {"n_g": int(len(g_ens)), "n_ix": int(ix.sum()), "n_ix2": int(ix2.sum())}
    for label, sel in [("g_7422", np.ones(len(g_ens), bool)), ("ix_5653", ix), ("ix2_5116", ix2)]:
        y = Y[:, :, sel]
        z1 = z1_full[sel].copy()
        z2 = np.zeros(len(g_ens))[sel] if label == "g_7422" else z2_sym_aligned[sel].copy()
        # for g_7422 z2 is undefined outside ix2; use zero padding is meaningless there, so skip cross
        res = {"n_genes": int(sel.sum())}
        if label == "g_7422":
            s1 = y @ (z1 / np.linalg.norm(z1))
            res["same_source_zhu"] = float((unit(rank_rows(s1)) @ unit(rank_rows(s1)).T)[~np.eye(3, dtype=bool)].mean())
        else:
            res.update(primary(y, z1, z2))
        if label == "ix_5653":
            m = sel & (np.abs(z2_sym_aligned) > 0)  # both defined (the 5,116 axis)
            res["pearson_defined"] = float(np.corrcoef(z1_full[m], z2_sym_aligned[m])[0, 1])
        out[label] = res
        print(label, {k: v for k, v in res.items() if k != "mat_cross"}, flush=True)

    (OUT / "gene_axis_sens.json").write_text(json.dumps(out, indent=2))
    print("saved", OUT / "gene_axis_sens.json")


if __name__ == "__main__":
    main()
