"""Step 01 - input manifest and checksum check for the ProB analysis scripts.

Every external input is located through 02_code/src/pb_paths.py (environment
variables with defaults matching the analysis host).  This script verifies that each
input exists, reports its size, and compares its SHA-256 prefix (first 16 hex digits)
or MD5 with the value recorded when the analyses were frozen.  It also prints the
public source of each input (GEO accession / publication) so the data can be
re-downloaded.

Usage
    python 02_code/scripts/01_check_inputs.py            # check everything
    python 02_code/scripts/01_check_inputs.py --list     # manifest + sources only
    python 02_code/scripts/01_check_inputs.py --no-hash  # existence and size only

Exit code 0 when all required inputs are present and match; 1 otherwise.
Large files (> 2 GB, e.g. the 16.8 GB Zhu h5ad) are checked for existence and size
only unless --full is given.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "02_code" / "src"))
import pb_paths as P  # noqa: E402

GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
H5AD_URL = "https://cellxgene.cziscience.com/ (Zhu 2026 CZI Virtual Cell Models release; see GSE314342)"

# (group, path, required, hash_kind, expected, source, note)
INPUTS = [
    ("Freimer 2022 Perturb-seq", P.RAW_ROOT / "GSE171677" / "GSE171677_RNA_UMI_dedup_counts.txt.gz", True, "sha16",
     "676a245f0a2a94b9", GEO + "GSE171677", "CD4 Perturb-seq RNA counts"),
    ("Freimer 2022 Perturb-seq", P.RAW_ROOT / "GSE171736" / "GSE171736_ATAC_counts.txt.gz", True, "sha16",
     "5ad0c1e4cd4ddf6b", GEO + "GSE171736", "CD4 Perturb-seq ATAC counts (trial reproduction only)"),
    ("Zhu 2026", P.ZHU_SUPPL / "CD4T_aging_signature_DE_results_full.suppl_table.csv", True, "sha16",
     "dafe362cab04045d", GEO + "GSE314342", "Zhu age signature (OneK1K/Yaza2022 Discovery contrast)"),
    ("Zhu 2026", P.ZHU_SUPPL / "aging_prediction_condition_comparison_regulator_coefficients.csv", True, "sha16",
     "77fbb57951258365", GEO + "GSE314342", "aging-prediction regulator coefficients (external anchor)"),
    ("Zhu 2026", P.ZHU_SUPPL / "Th2_Th1_polarization_signature_DE_results_full.suppl_table.csv", True, "none",
     None, GEO + "GSE314342", "Th2/Th1 polarization signatures (non-age reference)"),
    ("Zhu 2026", P.H5AD, True, "none", None, H5AD_URL, "GWCD4i DE statistics (16.8 GB; screen cache source)"),
    ("Zhu 2026", P.PROA_RESPONSES, True, "sha16", "b0049972705fbdf9", "ProA derived (from GSE314342)",
     "Zhu donor-pair log fold changes (trial reproduction)"),
    ("GSE78840 / Kasela 2017", ROOT / "01_data" / "raw_download" / "GSE78840_series_matrix.txt.gz", True, "sha16",
     "8a3571255f3ddbb4", GEO + "GSE78840", "CD4 T-cell array series matrix (214 MB)"),
    ("GSE78840 / Kasela 2017", ROOT / "01_data" / "raw_download" / "GPL10558.annot.gz", True, "sha16",
     "c914fdbe1130906c", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10558", "Illumina HumanHT-12 v4 annotation"),
    ("GSE78840 / Kasela 2017", ROOT / "01_data" / "raw_download" / "GSE59065_series_matrix.txt.gz", True, "sha16",
     "d91faf8a8c582b33", GEO + "GSE59065", "overlap-exclusion series matrix"),
    ("OpenAge R8_01R", P.AGE / "CD4_AGE_EFFECTS.parquet", True, "md5", "64f877a357fba9b6770cbcf7cc29c115",
     "OpenAge pipeline (GSE275067 discovery)", "SoundLife discovery age effects"),
    ("OpenAge R8_01R", P.AGE / "CD4_AGE_REPLICATION.parquet", True, "md5", "4f1176cc9ec4b5acdfac25b74894af03",
     "OpenAge pipeline (GSE271896 replication)", "SoundLife replication age effects"),
    ("OpenAge R8_01R", P.AGE / "CD4_CIMA_AGE_EFFECTS_R2.parquet", True, "none", None,
     "OpenAge pipeline (CIMA, Yin 2026)", "CIMA CD4 pseudobulk age effects"),
    ("OpenAge R8_01R", P.AGE / "CD4_AGE_MODULES_V2.parquet", True, "md5", "24fc0baf3519ad9a7c522d83a886cd40",
     "OpenAge pipeline (GSE275067 / GSE271896)", "10 CD4 age modules (frozen 2026-12-03)"),
    ("OpenAge R8_01R", P.AGE / "CD4_MODULES_RECORD.json", True, "none", None,
     "OpenAge pipeline", "module construction record (parameters, sizes, md5s)"),
    ("OpenAge", P.FROZEN_CSV, True, "none", None, "OpenAge pipeline", "SoundLife frozen age gene set"),
    ("OpenAge R8_01R", P.SCREEN_DIR / "CD4_DONOR_PAIR_CONSISTENCY.parquet", False, "none", None,
     "OpenAge R8_01R", "donor-pair consistency (QC)"),
    ("OpenAge R8_01R", P.SCREEN_DIR / "CD4_GUIDE_CONCORDANCE.parquet", False, "none", None,
     "OpenAge R8_01R", "guide concordance (QC)"),
    ("GSE271788", P.GSE271788_COUNTS, True, "none", None, GEO + "GSE271788",
     "Weinstock 2024 bulk CRISPR-KO counts"),
    ("GSE241933", P.GSE241933_DIR, False, "none", None, GEO + "GSE241933",
     "McCutcheon 2023 CCR7 FACS counts directory"),
    ("MSigDB GMT", P.GMT_DIR / "MSigDB_Hallmark_2020.gmt", True, "none", None,
     "MSigDB / OpenAge R6_01 12_CONFIGS", "Hallmark gene sets"),
    ("MSigDB GMT", P.GMT_DIR / "Reactome_Pathways_2024.gmt", True, "none", None,
     "MSigDB / OpenAge R6_01 12_CONFIGS", "Reactome gene sets"),
    ("MSigDB GMT", P.GMT_DIR / "GO_Biological_Process_2023.gmt", True, "none", None,
     "MSigDB / OpenAge R6_01 12_CONFIGS", "GO-BP gene sets"),
    ("derived", ROOT / "01_data" / "derived" / "arrays.npz", True, "none", None, "10_prepare.py",
     "5,116-gene axis, signatures, 22-target panel"),
    ("derived", ROOT / "01_data" / "derived" / "build_audit.json", True, "none", None, "10_prepare.py", "build audit"),
    ("derived", ROOT / "01_data" / "derived" / "screen_logfc_5116.npy", True, "sha16", "29ba7bfc0aa18bca",
     "35_external_screen.py", "screen cache (33,983 x 5,116 float32, 695 MB)"),
    ("derived", ROOT / "01_data" / "derived" / "screen_logfc_5116_meta.npz", True, "sha16", "ab149180f1086b45",
     "35_external_screen.py", "screen cache metadata"),
    ("derived", ROOT / "01_data" / "derived" / "jurkat_logfc_5116.npz", False, "none", None,
     "56_jurkat_parse.py (GSE249595)", "Jurkat log fold-change matrices (1.3 GB)"),
    ("derived", ROOT / "01_data" / "derived" / "gse278572_cells.npz", False, "none", None,
     "60_gse278572_parse.py (GSE278572)", "GSE278572 single-cell matrix"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse179609" / "GSE179609_CD4bulk_log2bc.csv.gz", False, "none", None,
     GEO + "GSE179609", "external age cohort anchor (Giles 2022)"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse179609" / "cd4_meta_clean.tsv", False, "none", None,
     GEO + "GSE179609", "GSE179609 sample metadata"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse218985", False, "none", None, GEO + "GSE218985",
     "McCutcheon 2023 CD8 CRISPRi Perturb-seq"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse314342_geo", False, "none", None, GEO + "GSE314342",
     "Zhu 2026 arrayed bulk validation"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse276097", False, "none", None, GEO + "GSE276097",
     "IL2RA FACS screen"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse249595", False, "none", None, GEO + "GSE249595",
     "Song 2025 Jurkat CROP-seq"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse278572", False, "none", None, GEO + "GSE278572",
     "Arce 2025 Perturb-CITE-seq"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse143214", False, "none", None, GEO + "GSE143214",
     "Kared naive CD4 age cohort"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse181005", False, "none", None, GEO + "GSE181005",
     "Lo memory CD4 age cohort"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse218986", False, "none", None, GEO + "GSE218986",
     "BATF3 overexpression"),
    ("raw_ext", ROOT / "01_data" / "raw_ext" / "gse174809", False, "none", None, GEO + "GSE174809",
     "BATF knockdown"),
]


def digest(path: Path, kind: str) -> str | None:
    if kind == "sha16":
        h = hashlib.sha256()
    elif kind == "md5":
        h = hashlib.md5()
    else:
        return None
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    out = h.hexdigest()
    return out[:16] if kind == "sha16" else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print the manifest only")
    ap.add_argument("--no-hash", action="store_true", help="skip checksum computation")
    ap.add_argument("--full", action="store_true", help="hash files larger than 2 GB too")
    args = ap.parse_args()

    if args.list:
        for grp, path, req, kind, exp, src, note in INPUTS:
            print(f"{grp:24s} {'required' if req else 'optional':8s} {kind:5s} {str(exp):16s} {src}\n    {path}  ({note})")
        return 0

    n_bad = 0
    for grp, path, req, kind, exp, src, note in INPUTS:
        exists = path.exists()
        if not exists:
            status = "MISSING" if req else "absent(optional)"
            if req:
                n_bad += 1
            print(f"[{status:16s}] {grp:24s} {path}")
            continue
        if path.is_dir():
            print(f"[{'dir ok':16s}] {grp:24s} {path}")
            continue
        size = path.stat().st_size
        got = None
        if kind != "none" and not args.no_hash and (size < 2 * 1024 ** 3 or args.full):
            got = digest(path, kind)
        if kind == "none":
            status = "ok"
        elif got is None:
            status = "ok(size only)"
        elif got == exp:
            status = "ok"
        else:
            status = "HASH MISMATCH"
            n_bad += 1
        print(f"[{status:16s}] {grp:24s} {size:>12,d} B  {kind}={got}  {path}")
    print(f"\n{n_bad} required input(s) missing or mismatched")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
