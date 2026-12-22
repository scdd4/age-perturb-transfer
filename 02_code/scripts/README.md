# Analysis scripts

These scripts were run on the author's Linux workstation with the project root as working
directory. They read inputs from two places:

1. **In this repository:** `01_data/derived/` (derived matrices) and `04_results/tables/`
   (stored result tables). `01_data/derived/arrays.npz` (the 5,116-gene axis plus the 22-target
   panel) is rebuilt by the upstream preparation steps; the large screen cache
   `01_data/derived/screen_logfc_5116.npy` (33,983 targets × 5,116 genes, float32, about 0.7 GB)
   is written by `35_external_screen.py` from the public Zhu 2026 h5ad file.
2. **Sibling OpenAge project outputs**, referenced by absolute paths at the top of the scripts.
   Edit these constants to your own locations before running:

| constant in scripts | what it is | public source |
|---|---|---|
| `AGE` (`.../05_AGE/CD4_AGE_EFFECTS.parquet`, `CD4_AGE_REPLICATION.parquet`, `CD4_CIMA_AGE_EFFECTS_R2.parquet`, `CD4_AGE_MODULES_V2.parquet`) | age-effect tables and the 10 CD4 age modules | GSE275067, GSE271896, CIMA (Yin 2026) |
| `FROZEN` (`.../OPENAGE_FROZEN_AGE_GENE_SET.csv`) | SoundLife frozen age gene set | public | 
| `RAW` (`.../GSE314342_czi/suppl_tables/`) | Zhu 2026 regulator coefficients, Th2/Th1 contrasts | GSE314342 supplementary tables |
| `H5` (`.../GWCD4i.DE_stats.h5ad`) | Zhu 2026 DE statistics (all targets) | GSE314342 / CZI Virtual Cell Models |
| `EXT` (`01_data/raw_ext/`) | downloaded supplementary tables of the further panels | GEO |

The example data in `examples/example_real/` already contain the six signatures, the module table
and a 300-target slice of the screen, so every statistic in the paper's main table can be checked
with `apt.py` without rebuilding these inputs.

## Script order

| script | output |
|---|---|
| `35_external_screen.py` | `01_data/derived/screen_logfc_5116.npy`, `04_results/tables/screen_scores.npz`, `screen_summary.json` |
| `50_screen_protocol.py` | `screen_protocol.json` (nulls, weight schemes, QC strata, metric alignment) |
| `52_screen_method.py` | `screen_method.json` (module projection and controls, consensus, anchor) |
| `53_reliability.py` | fills cross-condition reliability fields in `screen_method.json`, `screen_reliability.json` |
| `54_v3_upgrades.py` | `screen_v3.json` (arcsin prediction, basis variants, replication strata, GSE271788 panel) |
| `62_hier_eb.py` | `screen_v7.json` (spectrum, variance decomposition, 24-fold reliability, EB consensus, GSE179609 anchor, envelope simulation) |
| `68_v8_robustness.py` | `screen_v8.json` (leave-one-source-out, split-half sources, rank/threshold/gene-subset sensitivity, anchor subsets, extended envelope grid) |
| `63_fig10_v7.py` | `04_results/figures/fig10_v7.{png,pdf}` |
| `65_ismb_figs.py` | `04_results/figures/ismb_fig1.{png,pdf}`, `ismb_fig2.{png,pdf}` |
| `69_fig11_v8.py` | `04_results/figures/ismb_fig3.{png,pdf}` (robustness figure; reads `screen_v7.json` and `screen_v8.json`) |
| `64_apt_examples.py` | rebuilds `examples/example_real/` from the derived data |
| `66_ismb_supp.py` | `05_manuscript/ismb2027/supp_tables.tex` (Tables S1–S39 generated from the stored result tables; S40–S41 are hand-written in the supplement) |
| `67_xlsx_v7.py` | sheet `S40_v7_hierarchy_consensus` of the summary workbook |
| `70_xlsx_v8.py` | sheet `S41_v8_robustness` of the summary workbook (called from `43_tables_xlsx.py`) |
