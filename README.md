# age-perturb-transfer — reproducibility and transferability of age-program perturbation scores

Code, derived result tables and manuscript source for the ISMB/ECCB 2027 proceedings paper
*"Reproducibility and transferability of age-program perturbation scores across molecular
signatures and experimental platforms"* (Zhengxian Yang, Southeast University).

Question: when population age-associated gene signatures are projected onto a genome-scale
perturbation screen to rank interventions ("age-program scores"), how reproducible is that ranking
across signature sources, what governs the agreement, can it be repaired, and does agreement
transfer to external evidence? This repository contains the evaluation protocol, the closed-form
prediction of the agreement matrix from the response covariance, the orthogonal module-basis
projection and its provenance, the source-level inference (four cohorts; cohort-level quantities
primary, signature-resampling sensitivity), the leave-one-cohort-out module construction, the
information-loss analysis of the projection (effective sources, weight effective rank, angles,
anchors, projection-strength continuum), the empirical-Bayes consensus / external-anchor tests,
the design-envelope simulation, the robustness analyses (leave-one-source-out, split-half sources,
weight-subspace rank, weight truncation, gene subsets, anchor subsets, extended envelope grid) and
the `apt` command-line toolkit that implements them.

## Quick start (no data download needed)

```bash
pip install numpy scipy                      # the toolkit needs only these
python apt.py selftest                       # built-in check
E=examples/example_real/zhu_rest_300targets.npz
W=examples/example_real/signatures6.npz
M=examples/example_real/modules_cd4_v2.csv
python apt.py matrix $E $W --modules $M      # raw vs module-projected cross-source mean Spearman
python apt.py arcsin $E $W                   # closed-form prediction (6/pi) arcsin(r/2) from C = cov(A)
python apt.py null   $E $W --n 200           # gene-permutation null
python apt.py eb     $E $W --anchor examples/example_real/panel22_anchor.csv
python tests/test_apt.py                     # unit tests (or: pytest tests/)
```

On the 300-target realistic slice: raw mean 0.157 (predicted 0.131, pair r 0.998), strict
module-projected 0.648 (predicted 0.628). See `apt.py --help` and `examples/example_real/meta.json`
for formats and provenance of the example matrices.

| subcommand | statistic |
|---|---|
| `matrix` | pairwise Spearman matrix between source score vectors `s_k = E w_k`; mean over the 15 pairs; with `--modules`, after projecting each weight with the orthogonal projection `P = Bᵀ(BBᵀ)⁺B` onto the module subspace: `w -> P w` |
| `arcsin` | `r_ij = w_iᵀCw_j / sqrt((w_iᵀCw_i)(w_jᵀCw_j))`, `C = cov(A)`, `A = E − mean(E)`; predicts `E[ρ_ij] = (6/π) arcsin(r_ij/2)` |
| `module` | observed and predicted mean agreement before and after module projection |
| `null` | random gene permutations applied to all weight vectors simultaneously |
| `eb` | empirical-Bayes consensus across sources (`g_i = (1−λ_i)e_i + λ_i ē`, `λ_i = min(λ σ_i²/mean σ², 1)`); λ grid 0…1; optional anchor correlation |
| `reliability` | target-sampling reliability: 24 target folds, Fisher-z of the cross-source mean per fold, `SE = sd/√24` |
| `envelope` | design-envelope simulation on a covariance spectrum |
| `selftest` | built-in toy check |

## Repository layout

```
apt.py, pyproject.toml, tests/, examples/     the apt toolkit
02_code/scripts/                              analysis scripts (see 02_code/scripts/README.md for inputs)
02_code/src/pb_paths.py                       input-path configuration (environment variables)
02_code/src/pb_core.py                        small shared helpers
03_runs/reproduce_all.sh                      one-command pipeline (STAGE=core|ext|v2 … v10|figures|tables)
03_runs/rebuild_figures.sh                    rebuild the manuscript figures
04_results/tables/                            derived result tables (screen_v3.json … screen_v10_infoloss.json, …)
04_results/figures/                           figures of the paper (ismb_fig1/2/3, fig10_v7; PNG + PDF)
05_manuscript/ismb2027/                       LaTeX source of the proceedings paper and supplement
docs/module_provenance.md                     provenance of the CD4 age modules (CD4_AGE_MODULES_V2)
requirements-analysis.txt                     Python packages used by the full analysis pipeline
```

## Reproducing the paper's screen-level numbers

The full pipeline starts from public data:

| dataset | uses |
|---|---|
| GSE314342 (Zhu 2026, CD4⁺ T-cell genome-scale CRISPRi Perturb-seq; DE statistics `GWCD4i.DE_stats.h5ad` and supplementary tables) | main screen (11,287 / 11,415 / 11,281 targets), Zhu signature, external anchor, arrayed bulk panel |
| GSE78840 (Kasela 2017), GSE275067, GSE271896 (SoundLife), CIMA (Yin 2026), SoundLife frozen baseline | the other five age signatures; the ten CD4 age modules are the frozen `CD4_AGE_MODULES_V2` table built by the OpenAge pipeline from GSE275067 (discovery) and GSE271896 (replication) — see `docs/module_provenance.md` |
| GSE171677 / GSE171736 (Freimer 2022) | 22-target panel |
| GSE271788 (Weinstock 2024), GSE218985 (McCutcheon 2023), GSE249595 (Song 2025), GSE278572 (Arce 2025), GSE179609 (Giles 2022) | further panels and the external age anchor |

Run `python 02_code/scripts/01_check_inputs.py` first: it checks that every external input
exists, reports its size and compares its checksum with the value recorded when the analyses were
frozen (paths are configured through the environment variables in `02_code/src/pb_paths.py`).
Then `bash 03_runs/reproduce_all.sh` runs the whole pipeline on a Linux workstation; individual
stages are selected with `STAGE=core|ext|v2|v3|v4|v5|v6|v6b|v7|v8|v9|v10|figures|tables`
(see the header of the script).

`35_external_screen.py` builds the 5,116-gene × target log-fold-change matrix from the h5ad file;
`50_screen_protocol.py`, `52_screen_method.py`, `53_reliability.py`, `54_v3_upgrades.py` produce
`screen_protocol.json`, `screen_method.json`, `screen_v3.json`; `62_hier_eb.py` produces
`screen_v7.json` (covariance spectrum, variance decomposition, reliability, EB consensus,
GSE179609 anchor, design-envelope simulation); `68_v8_robustness.py` produces `screen_v8.json`
(leave-one-source-out, split-half source subsets, module-rank / weight-threshold / gene-subset
sensitivity, anchor-subset sensitivity, extended envelope); `71_projection_audit.py` and
`73_closed_form_diag.py` produce `screen_v9_projection.json` and `screen_v9_closedform.json`
(projection-operator audit, closed-form diagnostics); `72_source_level.py`,
`74_loco_modules.py` and `75_info_loss.py` produce `screen_v10_sources.json`,
`screen_v10_loco.json` and `screen_v10_infoloss.json` (four-cohort source-level inference,
leave-one-cohort-out modules, agreement gain versus information loss); `63_fig10_v7.py`,
`65_ismb_figs.py` and `69_fig11_v8.py` draw the figures; `66_ismb_supp.py` writes the LaTeX
supplementary tables (Tables S1–S51, including the v10 tables S41–S42 and S45–S51; S52–S53 are
hand-written in the supplement); `67_xlsx_v7.py` and `70_xlsx_v8.py` write the workbook sheets.
All scripts read results from `04_results/tables/` relative to the repository root.

## Data and code availability

Derived matrices, result tables and the manuscript source are in this repository. Primary data are
public (GEO accessions above). The pre-computed genome-scale cache files
(`screen_logfc_5116.npy`, about 0.7 GB, and the Jurkat/primary-CD4 derived arrays) are produced by
the scripts from the public GEO deposits and are not stored here.

## License

MIT (see `LICENSE`). The manuscript text is released under CC BY 4.0.
