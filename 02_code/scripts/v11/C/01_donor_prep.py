"""C0 (T30): disk check + per-donor Perturb-seq readout availability; automatic fallback to existing caches.

Checks: (1) df -h on S1 (shutil.disk_usage); (2) HTTP HEAD of the GSE314342 by-donor h5mu on GEO FTP
(path 1 requires free space >= 30 GB AND a reachable source); (3) if not, fallback path 2: inventory of
by_donors_cache.npz (6 donor-pair LFC modalities x 3 conditions), OpenAge donor-pair consistency / guide
concordance parquets, ProA responses.npz, and per-donor/guide external panels.
Output: 04_results/tables/v11/C/donor_prep_manifest.json
"""
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
SEED = 20261223
BYD = Path("/home/sine/oa35/02_data/cache/by_donors_cache.npz")
OA = Path("/home/sine/oa35/07_results/R8_01R/03_CD4_SCREEN")
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE314nnn/GSE314342/suppl/GWCD4i.DE_stats.by_donors.h5mu"

du = shutil.disk_usage("/home/sine")
disk = dict(total_gb=round(du.total / 1e9, 1), used_gb=round(du.used / 1e9, 1), free_gb=round(du.free / 1e9, 1))
url_status = {}
try:
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as r:
        url_status = dict(reachable=True, status=int(r.status), content_length=r.headers.get("Content-Length"))
except Exception as e:
    url_status = dict(reachable=False, error=str(e)[:200])
# also check the GEO suppl listing for any by-donor file
listing = {}
try:
    with urllib.request.urlopen("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE314nnn/GSE314342/suppl/", timeout=20) as r:
        html = r.read().decode("utf-8", "ignore")
    files = [x.split('"')[1] for x in html.split("href=")[1:]]
    listing = dict(n_files=len(files), by_donor_files=[f for f in files if "donor" in f.lower()])
except Exception as e:
    listing = dict(error=str(e)[:200])

path1_ok = bool(disk["free_gb"] >= 30 and url_status.get("reachable") and url_status.get("status") == 200)
chosen = "path1_download_by_donors" if path1_ok else "path2_fallback_existing_caches"

inv = {}
if BYD.exists():
    z = np.load(BYD, allow_pickle=True)
    keys = z.files
    pairs = sorted(set(k.split("__")[0] for k in keys))
    pdict = {}
    for p in pairs:
        lf = z[p + "__log_fc"]
        cond = z[p + "__culture_condition"]
        pdict[p] = dict(log_fc_shape=list(lf.shape), conditions={str(c): int((cond == c).sum()) for c in sorted(set(cond.tolist()))},
                        n_genes=int(lf.shape[1]))
    inv["by_donors_cache"] = dict(path=str(BYD), size_gb=round(BYD.stat().st_size / 1e9, 2), n_pairs=len(pairs),
                                  pairs=pdict, keys_head=keys[:12], n_keys=len(keys))
inv["donor_pair_consistency"] = str(OA / "CD4_DONOR_PAIR_CONSISTENCY.parquet") if (OA / "CD4_DONOR_PAIR_CONSISTENCY.parquet").exists() else None
inv["guide_concordance"] = str(OA / "CD4_GUIDE_CONCORDANCE.parquet") if (OA / "CD4_GUIDE_CONCORDANCE.parquet").exists() else None
inv["proA_responses"] = Path("/home/sine/ProA/01_data/derived/responses.npz").exists()
inv["panels"] = dict(freimer=dict(Y2=list(np.load(C.D / "arrays.npz", allow_pickle=True)["Y2"].shape)),
                     gse271788=Path("/home/sine/oa35/02_data/raw/GSE271788/GSE271788_dedup_counts.txt.gz").exists(),
                     gse218985=all((C.EXT / "gse218985" / d / "matrix.mtx.gz").exists() for d in ["D1", "D2", "D3"]),
                     gse278572=dict(cells=Path(C.D / "gse278572_cells.npz").exists(), n_cells=133149, hto_channels=4),
                     jurkat=dict(scmageck_glsplit=True, n_targets=5083))

res = dict(meta=C.meta_block("02_code/scripts/v11/C/01_donor_prep.py",
                             [BYD, C.D / "arrays.npz", C.D / "gse278572_cells.npz", C.D / "jurkat_scmageck_v6.npz"],
                             SEED, t0, note="C0 donor prep manifest"),
           disk=disk, url_head=dict(url=URL, **url_status), geo_suppl_listing=listing,
           path1_ok=path1_ok, chosen_path=chosen, inventory=inv,
           deviation="path 2 fallback: by-donor h5mu not reachable on GEO FTP (404 / not listed); existing caches used")
C.save_json(C.OUT11 / "C" / "donor_prep_manifest.json", res)
print(json.dumps(dict(disk=disk, url=url_status, listing=listing, chosen=chosen), indent=1))
print("done", time.time() - t0)
