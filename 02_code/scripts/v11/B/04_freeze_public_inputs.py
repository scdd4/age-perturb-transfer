"""B5: export frozen public inputs for apt_v11 (signatures6_5116.csv, modules_cd4_v2_5116.csv) + md5 metadata."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
OUTD = C.ROOT / "06_delivery" / "ismb_package" / "apt_v11" / "data_frozen"
OUTD.mkdir(parents=True, exist_ok=True)
sym, z = C.load_axis()
sig = C.load_signatures(sym)
TRANSFORM = {
    "Zhu_OneK1K": "signed zscore of age_bin contrast (Z1 in arrays.npz)",
    "GSE78840": "signed t statistic df=127 (Z2 in arrays.npz, expression-controlled)",
    "GSE275067_disc": "beta_per_decade, model age10+sex+cmv+batch (CD4_T_all)",
    "GSE271896_rep": "beta_per_decade, model age10+sex+cmv+batch (CD4_T_all, replication)",
    "CIMA_CD4": "V2B_beta (age + covariates)",
    "SoundLife_frozen": "frozen multi-cohort symbol-mean beta (OPENAGE_FROZEN_AGE_GENE_SET.csv)",
}
df = pd.DataFrame({"gene": sym})
for k in C.AGE6:
    df[k] = np.asarray(sig[k], float)
p1 = OUTD / "signatures6_5116.csv"
df.to_csv(p1, index=False, float_format="%.8g")
mod = pd.read_parquet(C.AGE / "CD4_AGE_MODULES_V2.parquet").drop_duplicates(["module", "gene"])
symset = set(sym)
mod = mod[mod.gene.isin(symset)][["module", "gene"]].sort_values(["module", "gene"])
p2 = OUTD / "modules_cd4_v2_5116.csv"
mod.to_csv(p2, index=False)
meta = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_genes=len(sym),
            signatures=dict(file="signatures6_5116.csv", md5=hashlib.md5(p1.read_bytes()).hexdigest(),
                            columns={k: dict(source=C.COHORTS[C.COHORT_ID[i]] if k != "SoundLife_frozen" else "SoundLife (frozen multi-cohort set)",
                                             transform=TRANSFORM[k], md5=hashlib.md5(pd.util.hash_pandas_object(df[k]).values.tobytes()).hexdigest())
                                     for i, k in enumerate(C.AGE6)}),
            modules=dict(file="modules_cd4_v2_5116.csv", md5=hashlib.md5(p2.read_bytes()).hexdigest(),
                         n_modules=int(mod.module.nunique()), n_rows=int(len(mod)),
                         provenance="frozen CD4_AGE_MODULES_V2 (OpenAge pipeline; SoundLife GSE275067 discovery + GSE271896 replication)"),
            note="Weights are raw aligned vectors; C0 = unit-normalise each row, C1 = subtract gene mean then unit-normalise (apt --center weights).")
(OUTD / "signatures6_5116_meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
print("done", time.time() - t0)
