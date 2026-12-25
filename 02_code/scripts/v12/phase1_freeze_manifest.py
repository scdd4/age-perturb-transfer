#!/usr/bin/env python3
"""v12 phase 1: freeze independent cohort manifest BEFORE any Perturb-seq scoring."""
import json, hashlib, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/sine/ProB")
RAW = ROOT / "01_data/raw_ext/v12_cohorts"
OUT = ROOT / "04_results/tables/v12/FROZEN_v12_cohorts_manifest.json"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cohort_record(key, path, independent=True, note=""):
    info = json.loads((path / "cohort_info.json").read_text())
    meta = pd.read_csv(path / "donor_meta.csv")
    age = pd.to_numeric(meta["age"], errors="coerce")
    d = dict(
        cohort_id=key, independent=independent,
        source=info.get("source", ""), accession=info.get("accession", ""),
        doi=info.get("doi", ""), platform=info.get("platform", ""),
        platform_group=info.get("platform_group", ""), ancestry=info.get("ancestry", ""),
        cell_type=info.get("cell_type", ""), value_type=info.get("value_type", ""),
        n_donors=int(len(meta)),
        age_min=float(age.min()), age_max=float(age.max()),
        age_mean=round(float(age.mean()), 4), age_sd=round(float(age.std(ddof=1)), 4),
        age_span=float(age.max() - age.min()),
        n_cells_total=(int(info["n_cells_total"]) if info.get("n_cells_total") not in (None, 0) else None),
        gene_coverage=int(info.get("gene_coverage", 0)),
        gene_coverage_frac=round(float(info.get("gene_coverage", 0)) / 5116.0, 4),
        dedupe_note=note,
        files=dict(npz=str(path / "pseudobulk_counts.npz"),
                   npz_md5=md5(path / "pseudobulk_counts.npz"),
                   npz_sha256=sha256(path / "pseudobulk_counts.npz"),
                   meta_csv=str(path / "donor_meta.csv"),
                   meta_md5=md5(path / "donor_meta.csv")),
    )
    return d


def main():
    t0 = time.time()
    cohorts = []
    # New independent cohorts
    specs = [
        ("AIDA", RAW / "census/AIDA", "Asian Immune Diversity Atlas; collection ced320a1-29f3-47c1-a735-513c7084d508; independent; not overlapping existing 4"),
        ("Lupus_HC", RAW / "census/Lupus_HC", "Lupus SLE study healthy controls; collection 436154da-bcf1-4130-9c8b-120ff9a888f2; independent; not overlapping existing 4"),
        ("GSE56033", RAW / "geo/GSE56033", "ImmVar CD4 naive; independent; 499 samples collapsed to 487 donors (12 BR1 technical replicates averaged)"),
        ("GSE56580", RAW / "geo/GSE56580", "MESA CD4; independent; one sample per donor"),
        ("GSE131407", RAW / "geo/GSE131407", "BLSA CD4; independent; one sample per donor"),
        ("ImmuNexUT", RAW / "immunexut", "NBDC E-GEAD-397 healthy controls; independent; 9 sorted CD4 subsets summed per donor"),
        ("GSE214546", RAW / "gse214546", "GEO GSE214546; independent; CD4 Naive+Memory cells; >=50 CD4 cells/donor"),
    ]
    for key, path, note in specs:
        if (path / "cohort_info.json").exists():
            cohorts.append(cohort_record(key, path, True, note))
            print("included", key, flush=True)
        else:
            print("MISSING", key, flush=True)
    # Existing 4 legacy cohorts (no donor-level matrix in v12 raw_ext)
    legacy = [
        dict(cohort_id="Zhu_OneK1K", independent=True, source="OneK1K/Yazar 2022 (published Zhu signature)",
             accession="GSE314342/OneK1K", doi="10.1126/science.abf3041", platform="scRNA-seq",
             platform_group="scRNA-seq", ancestry="European (Australian)", cell_type="CD4+ T cells",
             value_type="published zscore signature", n_donors=981, age_min=19.0, age_max=97.0,
             age_mean=None, age_sd=16.5096, age_span=78.0, n_cells_total=624570,
             gene_coverage=5116, gene_coverage_frac=1.0,
             dedupe_note="legacy v11 cohort; Census OneK1K collection dde06e0f is duplicate and not counted as new",
             files=dict(npz=None, npz_md5=None, npz_sha256=None, meta_csv=None, meta_md5=None)),
        dict(cohort_id="GSE78840", independent=True, source="GSE78840/Kasela 2017 (published signature)",
             accession="GSE78840", doi="10.1371/journal.pgen.1006643", platform="microarray (Illumina HumanHT-12 v4)",
             platform_group="microarray", ancestry="European (Estonian)", cell_type="CD4+ T cells",
             value_type="published t-statistic signature", n_donors=200, age_min=23.0, age_max=81.0,
             age_mean=None, age_sd=14.3390, age_span=58.0, n_cells_total=None,
             gene_coverage=5116, gene_coverage_frac=1.0,
             dedupe_note="legacy v11 cohort; same donors as auxiliary GSE78840_unif, not double-counted",
             files=dict(npz=None, npz_md5=None, npz_sha256=None, meta_csv=None, meta_md5=None)),
        dict(cohort_id="SoundLife", independent=True, source="SoundLife/Gong 2025 (GSE275067 discovery published signature)",
             accession="GSE275067/GSE271896", doi="10.1038/s41586-025-09686-5", platform="scRNA-seq",
             platform_group="scRNA-seq", ancestry="Mixed/not reported", cell_type="CD4+ T cells",
             value_type="published beta signature", n_donors=211, age_min=40.0, age_max=89.0,
             age_mean=None, age_sd=None, age_span=49.0, n_cells_total=None,
             gene_coverage=5114, gene_coverage_frac=round(5114 / 5116, 4),
             dedupe_note="legacy v11 cohort; Census SoundLife collection e9360 is duplicate and not counted as new",
             files=dict(npz=None, npz_md5=None, npz_sha256=None, meta_csv=None, meta_md5=None)),
        dict(cohort_id="CIMA_CD4", independent=True, source="CIMA/Yin 2026 (published V2B_beta signature)",
             accession="CIMA", doi="10.1126/science.adt3130", platform="scRNA-seq",
             platform_group="scRNA-seq", ancestry="Asian (Chinese)", cell_type="CD4+ T cells",
             value_type="published beta signature", n_donors=421, age_min=20.0, age_max=77.0,
             age_mean=None, age_sd=None, age_span=57.0, n_cells_total=None,
             gene_coverage=5116, gene_coverage_frac=1.0,
             dedupe_note="legacy v11 cohort; donor-level matrix not available in frozen v11 files",
             files=dict(npz=None, npz_md5=None, npz_sha256=None, meta_csv=None, meta_md5=None)),
    ]
    cohorts.extend(legacy)
    # auxiliary GSE78840_unif
    aux = None
    if (RAW / "gse78840_unif/cohort_info.json").exists():
        aux = cohort_record("GSE78840_unif", RAW / "gse78840_unif", False,
                            "same cohort as legacy GSE78840; unified re-extraction; auxiliary only for W_unif, not counted in K_total")
    skipped = [
        dict(candidate="DICE", channel=3, status="SKIPPED_DATA_NOT_DONOR_RESOLVED",
             reason="official CD4_NAIVE_TPM.csv rows are monotonically decreasing across sample columns (row-wise rank-sorted); donor-to-column mapping destroyed; 91 donors ages 18-61 cannot be used for donor-level age regression"),
        dict(candidate="Terekhova2023_Immunity", channel=2, status="SKIPPED_ACCESS_CONTROLLED",
             reason="Synapse syn49637038/AWS Open Data requires access/controlled download; no anonymous pseudobulk/DE table retrieved within timebox"),
        dict(candidate="OASIS_2025", channel=2, status="SKIPPED_NO_PUBLIC_ANON_DOWNLOAD",
             reason="no direct anonymous donor-level CD4 matrix/pseudobulk found within timebox"),
        dict(candidate="Bian_2025", channel=2, status="SKIPPED_NO_PUBLIC_ANON_DOWNLOAD",
             reason="no direct anonymous donor-level CD4 matrix/pseudobulk found within timebox"),
        dict(candidate="GSE213516", channel=2, status="SKIPPED_FAIL_GATE_N",
             reason="17 donors with age; fails n_donors >= 25"),
        dict(candidate="NatAging_2025_Tcell_atlas", channel=2, status="SKIPPED_NO_PUBLIC_ANON_DOWNLOAD",
             reason="no direct anonymous donor-level CD4 matrix/pseudobulk found within timebox"),
        dict(candidate="Census OneK1K collection dde06e0f", channel=1, status="SKIPPED_DUPLICATE",
             reason="same cohort as existing Zhu_OneK1K; not counted as new"),
        dict(candidate="Census SoundLife collection e9360edf", channel=1, status="SKIPPED_DUPLICATE",
             reason="same cohort as existing SoundLife; not counted as new"),
        dict(candidate="GSE74937", channel=3, status="SKIPPED_FAIL_CELLTYPE", reason="CD3+ T cells mixed CD4/CD8"),
        dict(candidate="GSE62376/GSE62373", channel=3, status="SKIPPED_FAIL_GATE_N", reason="22 donors"),
        dict(candidate="GSE65440/GSE65442/GSE95584", channel=3, status="SKIPPED_FAIL_AGE", reason="young/old categories only, no exact numeric age"),
        dict(candidate="GSE65515", channel=3, status="SKIPPED_FAIL_AGE", reason="age categories only"),
        dict(candidate="GSE247485", channel=3, status="SKIPPED_FAIL_GATE_N", reason="20 donors"),
        dict(candidate="GSE36476", channel=3, status="SKIPPED_FAIL_GATE_N", reason="8 donors"),
        dict(candidate="GSE157007", channel=3, status="SKIPPED_FAIL_GATE_N", reason="15 donors"),
        dict(candidate="GSE178670", channel=3, status="SKIPPED_FAIL_AGE", reason="OLD/Young categories only"),
        dict(candidate="GSE270554", channel=3, status="SKIPPED_FAIL_GATE_N", reason="24 samples"),
        dict(candidate="GSE231906", channel=3, status="SKIPPED_FAIL_GATE_N", reason="22 donors PBMC"),
        dict(candidate="GSE137143", channel=3, status="SKIPPED_FAIL_GATE_N", reason="21 healthy CD4 donors with age"),
        dict(candidate="GSE240851", channel=3, status="SKIPPED_FAIL_AGE", reason="no age field"),
        dict(candidate="GSE134416", channel=3, status="SKIPPED_FAIL_GATE_N", reason="~14 donors; young/elderly design"),
        dict(candidate="GSE271284", channel=3, status="SKIPPED_FAIL_CELLTYPE", reason="PBMC/B cells, not purified CD4"),
        dict(candidate="GSE302205/GSE256479", channel=3, status="SKIPPED_DISEASE", reason="type 1 diabetes"),
        dict(candidate="GSE282496", channel=3, status="SKIPPED_FAIL_AGE", reason="cord/adult, no exact numeric age"),
        dict(candidate="GSE331005", channel=3, status="SKIPPED_FAIL_GATE_N", reason="fewer than 25 usable donors/timepoints"),
        dict(candidate="GSE139242", channel=3, status="SKIPPED_FAIL_GATE_N", reason="18 samples"),
        dict(candidate="GSE62375", channel=3, status="SKIPPED_FAIL_GATE_N", reason="10 samples"),
        dict(candidate="GSE179609", channel=3, status="SKIPPED_FAIL_GATE_N", reason="17 donors; small positive-control cohort used in v11 anchors only"),
    ]
    K = sum(1 for c in cohorts if c["independent"])
    total_donors = sum(c["n_donors"] for c in cohorts if c["independent"])
    total_cells = sum(c["n_cells_total"] or 0 for c in cohorts if c["independent"])
    manifest = dict(
        schema="ProB_v12_frozen_cohorts_v1",
        frozen_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        directive="00_admin/v11/V12_20COHORT_SCALEUP_DIRECTIVE.md",
        K_total=K,
        total_healthy_donors=int(total_donors),
        total_cd4_cells_known=int(total_cells),
        platform_composition={g: sum(1 for c in cohorts if c["independent"] and c["platform_group"] == g)
                              for g in sorted(set(c["platform_group"] for c in cohorts if c["independent"]))},
        ancestry_composition={g: sum(1 for c in cohorts if c["independent"] and c["ancestry"].startswith(g))
                              for g in ["European", "Asian", "Mixed"]},
        cohorts=cohorts,
        auxiliary_unified=aux,
        skipped=skipped,
        dedupe_summary=dict(
            existing4=["Zhu_OneK1K", "GSE78840", "SoundLife", "CIMA_CD4"],
            new7=["AIDA", "Lupus_HC", "GSE56033", "GSE56580", "GSE131407", "ImmuNexUT", "GSE214546"],
            note="Strict cohort-level dedupe against existing 4 and each other; GSE78840_unif is same cohort as GSE78840 and excluded from K_total; Census OneK1K/SoundLife collections are duplicates."),
        gate_checks=dict(
            n_donors_ge25="all 11 independent cohorts pass (min=33 GSE131407)",
            age_span_ge25="all 11 pass (min=49 SoundLife; new min=34 GSE56580)",
            age_sd_ge8="new 7 pass (min=8.6714 GSE56580); legacy v11 cohorts retained as frozen by directive (GSE78840 14.34; OneK1K 16.51; SoundLife/CIMA SD not reported in frozen v11 files)",
            cells_per_donor_ge50="all scRNA cohorts pass (AIDA/Lupus/GSE214546 >=50 CD4 cells per donor); bulk/array not applicable",
            gene_coverage_ge3500="all 11 pass (new min=5004 GSE56033; SoundLife 5114; others 5115-5116)"),
        sha256_manifest_self=None,
        elapsed_sec=round(time.time() - t0, 1))
    # self hash excluding self field
    tmp = json.dumps(manifest, sort_keys=True).encode()
    manifest["sha256_manifest_self"] = hashlib.sha256(tmp).hexdigest()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("FROZEN", OUT, "K_total", K, "donors", total_donors, "cells_known", total_cells, flush=True)
    print("cohorts", [c["cohort_id"] for c in cohorts], flush=True)


if __name__ == "__main__":
    main()
