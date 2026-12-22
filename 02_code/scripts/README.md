# Analysis scripts

These scripts were run on the author's Linux workstation with the project root as working
directory. They read inputs from two places:

1. **In this repository:** `01_data/derived/` (derived matrices) and `04_results/tables/`
   (stored result tables). `01_data/derived/arrays.npz` (the 5,116-gene axis plus the 22-target
   panel) is rebuilt by the upstream preparation steps; the large screen cache
   `01_data/derived/screen_logfc_5116.npy` (33,983 targets × 5,116 genes, float32, about 0.7 GB)
   is written by `35_external_screen.py` from the public Zhu 2026 h5ad file.
2. **External inputs**, located through `02_code/src/pb_paths.py`. Each root or directory is read
   from an environment variable and falls back to the analysis host's default location. Override
   the roots to run on another machine:

```bash
export OA35_ROOT=/data/oa35 OA34_ROOT=/data/oa34 PROA_ROOT=/data/ProA PROB_ROOT=/data/ProB OPENAGE_ROOT=/data/OpenAge
# finer-grained overrides: PROB_AGE_DIR, PROB_SCREEN_DIR, PROB_FROZEN_CSV, PROB_ZHU_RAW_DIR,
# PROB_ZHU_SUPPL_DIR, PROB_ZHU_H5AD, PROB_RAW_ROOT, PROB_GSE271788_COUNTS, PROB_GSE241933_DIR,
# PROA_RESPONSES, PROB_GMT_DIR
python 02_code/scripts/01_check_inputs.py     # verify inputs: existence, size, checksum, public source
```

| variable in `pb_paths.py` | what it is | public source |
|---|---|---|
| `AGE` (`.../05_AGE/CD4_AGE_EFFECTS.parquet`, `CD4_AGE_REPLICATION.parquet`, `CD4_CIMA_AGE_EFFECTS_R2.parquet`, `CD4_AGE_MODULES_V2.parquet`) | age-effect tables and the 10 CD4 age modules | GSE275067, GSE271896, CIMA (Yin 2026); see `docs/module_provenance.md` |
| `FROZEN_CSV` (`.../OPENAGE_FROZEN_AGE_GENE_SET.csv`) | SoundLife frozen age gene set | public |
| `ZHU_SUPPL` (`.../GSE314342_czi/suppl_tables/`) | Zhu 2026 regulator coefficients, Th2/Th1 contrasts | GSE314342 supplementary tables |
| `H5AD` (`.../GWCD4i.DE_stats.h5ad`) | Zhu 2026 DE statistics (all targets) | GSE314342 / CZI Virtual Cell Models |
| `RAW_ROOT` (`.../02_data/raw/`), and the project-relative `01_data/raw_ext/` | downloaded supplementary tables of the further panels | GEO |

The example data in `examples/example_real/` already contain the six signatures, the module table
and a 300-target slice of the screen, so every statistic in the paper's main table can be checked
with `apt.py` without rebuilding these inputs.

## Script order

| script | output |
|---|---|
| `01_check_inputs.py` | console report: existence, size, checksum and public source of every external input (exit code 1 if a required input is missing or mismatched) |
| `35_external_screen.py` | `01_data/derived/screen_logfc_5116.npy`, `04_results/tables/screen_scores.npz`, `screen_summary.json` |
| `50_screen_protocol.py` | `screen_protocol.json` (nulls, weight schemes, QC strata, metric alignment) |
| `52_screen_method.py` | `screen_method.json` (module projection and controls, consensus, anchor) |
| `53_reliability.py` | fills cross-condition reliability fields in `screen_method.json`, `screen_reliability.json` |
| `54_v3_upgrades.py` | `screen_v3.json` (arcsin prediction, basis variants, replication strata, GSE271788 panel) |
| `55_v4_panels.py` | `screen_v4.json` (GSE218985 pooled panel, arrayed bulk GSE314342, FACS screens GSE276097 / GSE241933, cross-screen target transfer) |
| `57_v5_analysis.py` | `screen_v5.json` (Jurkat GSE249595 panel, cross-screen convergence, extra age sources GSE143214 / GSE181005) |
| `59_v6_analysis.py` | `screen_v6.json` (Jurkat estimators, GSE179609 anchor, seventh-source test, single-target checks) |
| `61_gse278572_panel.py` | `screen_v6_gse278572.json` (primary CD4 Perturb-CITE-seq GSE278572 panel, four states) |
| `62_hier_eb.py` | `screen_v7.json` (spectrum, variance decomposition, 24-fold reliability, EB consensus, GSE179609 anchor, envelope simulation) |
| `68_v8_robustness.py` | `screen_v8.json` (leave-one-source-out, split-half sources, rank/threshold/gene-subset sensitivity, anchor subsets, extended envelope grid) |
| `71_projection_audit.py` | `screen_v9_projection.json` (frame operator `BᵀB` vs orthogonal projection `P = Bᵀ(BBᵀ)⁺B` vs QR basis, overlap removal, unique-module genes, top-PC and random-subspace controls) |
| `72_source_level.py` | `screen_v10_sources.json` (four independent cohorts, 3 within / 12 between-cohort pairs, cohort centroids, leave-one-cohort-out means, target bootstrap, cohort bootstrap, signature-resampling sensitivity, two-stage bootstrap, panel signature-resampling intervals, study-level summary of the 13 panels) |
| `73_closed_form_diag.py` | `screen_v9_closedform.json` (score tails, copula check, held-out-target prediction, linear calibration, cross-condition transfer) |
| `74_loco_modules.py` | `screen_v10_loco.json` (independent modules per cohort, leave-one-cohort-out rounds, test-involved/test-free pairs, significance-filtered sensitivity, non-SoundLife triple, random-subspace and random-module controls) |
| `75_info_loss.py` | `screen_v10_infoloss.json` (weight effective rank, pairwise angles, retained energy, rotation angle, effective number of sources, anchors, projection-strength continuum) |
| `63_fig10_v7.py` | `04_results/figures/fig10_v7.{png,pdf}` |
| `65_ismb_figs.py` | `04_results/figures/ismb_fig1.{png,pdf}`, `ismb_fig2.{png,pdf}` |
| `69_fig11_v8.py` | `04_results/figures/ismb_fig3.{png,pdf}` (robustness figure; reads `screen_v7.json` and `screen_v8.json`) |
| `64_apt_examples.py` | rebuilds `examples/example_real/` from the derived data |
| `66_ismb_supp.py` | `05_manuscript/ismb2027/supp_tables.tex` (Tables S1–S51 generated from the stored result tables, including the v10 tables S41–S42 and S45–S51; S52–S53 are hand-written in the supplement) |
| `67_xlsx_v7.py` | sheet `S40_v7_hierarchy_consensus` of the summary workbook |
| `70_xlsx_v8.py` | sheet `S41_v8_robustness` of the summary workbook (called from `43_tables_xlsx.py`) |
