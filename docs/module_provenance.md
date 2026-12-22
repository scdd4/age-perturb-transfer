# Provenance of the CD4 age-module basis (`CD4_AGE_MODULES_V2`)

This note records exactly how the ten-module basis used for the orthogonal module
projection in this repository was built, from which cohorts, and with which frozen
parameters. It also records the provenance of the independent modules built from the
other three cohorts for the leave-one-cohort-out (LOCO) validation in
`02_code/scripts/74_loco_modules.py`.

## 1. What the basis is (and is not)

`CD4_AGE_MODULES_V2` is a frozen product of the **OpenAge** analysis pipeline
(script `R8_01R/r8_01r_d3_cd4_age_modules.py`), not of Zhu et al. 2026. Its two
source cohorts are **GSE275067** (discovery) and **GSE271896** (replication), both
from the **SoundLife** study. It does not use OneK1K/Yazar 2022, GSE78840 (Kasela
2017) or CIMA (Yin 2026).

Consequently, three of the six age signatures scored in the screen
(`GSE275067_disc`, `GSE271896_rep`, `SoundLife_frozen`) come from the same SoundLife
cohorts that define the modules. The module basis is therefore **not independent of
those signatures**. Section S10 of the supplement and `74_loco_modules.py` quantify
this dependence by rebuilding modules without each cohort in turn.

## 2. Frozen record

| item | value |
| --- | --- |
| table | `CD4_AGE_MODULES_V2.parquet` (1,864 rows; columns `module, tier, direction, gene, weight_beta_std, discovery_*, replication_*, source, frozen_at, status`) |
| md5 | `24fc0baf3519ad9a7c522d83a886cd40` |
| frozen at | 2026-12-03T01:31:17Z (`status = frozen_v2`) |
| record | `CD4_MODULES_RECORD.json` (same directory) |
| discovery cohort | GSE275067, 211 donors, age 40-89, pseudobulk (1 sample per donor) |
| replication cohort | GSE271896, 60 donors, visit "Flu Year 2 Day 0", age 27-67, 0 donor overlap with discovery |
| discovery model | `log2CPM ~ age10 + sex + C(batch) + cmv` (age per decade; `age10`) |
| replication model | `log2CPM ~ age10 + sex + cmv + C(batch_id, rare<3 collapsed to OTHER)` |
| normalization | `log2(CPM+1)` |
| gene filter | detected in >=20% of donors with count >=5; min 20 cells per subset |
| discovery test | batch-restricted age permutation, B=1000, statistic lambda (OLS age coefficient after nuisance residualization), `perm_p = (1 + sum(|lam_perm| >= |lam_obs|)) / (B+1)`, BH q across genes |
| discovery threshold | `perm_q < 0.05` (for `CD4_Treg` only: `perm_p <= 0.005` and `q_bh < 0.05`) |
| replication test | one-sided t test in the discovery-sign direction, `stats.t.sf(t * sign, df)` |
| tiers | `REPLICATED_DIR_P05` (replication one-sided p < 0.05 and same sign) or `DISCOVERY_PERM_Q05` |
| ranking | `|beta_std|` (standardized discovery effect), separately within each direction and group |
| module size | `TOPN = 200` genes per direction per group (fewer if the tiered set is smaller) |
| groups | `CD4_Naive`, `CD4_Memory`, `CD4_T_all` (shared and CD4-specific), `CD8_T_all` (CD8-specific) |
| source label | "GSE275067 discovery / GSE271896 replication" |
| tier totals | 982 replicated, 882 discovery-only rows |

## 3. The ten modules

| module | group | direction | genes (record) | replicated | discovery-only | genes on 5,116 axis |
| --- | --- | --- | --- | --- | --- | --- |
| `R8R_CD4_NAIVE_UP` | CD4_Naive | UP | 200 | 108 | 92 | 99 |
| `R8R_CD4_NAIVE_DOWN` | CD4_Naive | DOWN | 200 | 148 | 52 | 93 |
| `R8R_CD4_MEMORY_UP` | CD4_Memory | UP | 200 | 62 | 138 | 70 |
| `R8R_CD4_MEMORY_DOWN` | CD4_Memory | DOWN | 200 | 80 | 120 | 115 |
| `R8R_CD4_CD8_SHARED_UP` | CD4_T_all / CD8_T_all | UP | 134 | 46 | 88 | 64 |
| `R8R_CD4_CD8_SHARED_DOWN` | CD4_T_all / CD8_T_all | DOWN | 200 | 115 | 85 | 80 |
| `R8R_CD4_SPECIFIC_UP` | CD4_T_all only | UP | 130 | 48 | 82 | 44 |
| `R8R_CD4_SPECIFIC_DOWN` | CD4_T_all only | DOWN | 200 | 78 | 122 | 112 |
| `R8R_CD8_SPECIFIC_UP` | CD8_T_all only | UP | 200 | 126 | 74 | 126 |
| `R8R_CD8_SPECIFIC_DOWN` | CD8_T_all only | DOWN | 200 | 171 | 29 | 71 |

On the 5,116-gene Perturb-seq analysis axis: 874 gene-module memberships, 614
distinct genes, 213 genes in more than one module (at most 3), 15 overlapping module
pairs; eigenvalues of `B B^T` range 0.340-1.889. Because rows overlap, the basis
matrix `B` (row `i` = `1/sqrt(|m_i|)` on member genes) has non-orthogonal rows and
`B^T B` is a frame operator; the projection used in the paper is the orthogonal
projection `P = B^T (B B^T)^+ B`.

## 4. Modules built independently from the other three cohorts (LOCO)

For the leave-one-cohort-out validation the same ranking rule (top 200 genes per
direction by absolute effect on the 5,116-gene axis) is applied to each of the other
three cohorts, with the rule fixed in advance and no tuning on the held-out cohort:

| cohort | source of the effect | effect column | primary rule | significant-gene count on axis (sensitivity rule) |
| --- | --- | --- | --- | --- |
| OneK1K/Yazar 2022 | `CD4T_aging_signature_DE_results_full.suppl_table.csv`, contrast `age_bin (Yaza2022 Discovery)` | `zscore` | top 200 UP / 200 DOWN by `|zscore|` | `adj_p_value < 0.05`: 1,093 on axis (967 UP, 126 DOWN); UP 200, DOWN 126 |
| GSE78840 (Kasela 2017) | `arrays.npz["Z2"]`: signed t statistic, age coefficient adjusted for gender, Sentrix barcode and sample section (200 donors, 73 predictors, df = 127) | `t` | top 200 UP / 200 DOWN by `|t|` | nominal two-sided p < 0.05: 269 (144 UP, 125 DOWN); no gene reaches BH q < 0.05 (min q = 0.43) |
| CIMA (Yin 2026) | `CD4_CIMA_AGE_EFFECTS_R2.parquet` (421 donors, age 20-77, V2B model) | `V2B_beta_std` | top 200 UP / 200 DOWN by `|beta_std|` | `V2B_perm_q < 0.05`: 1,757 on the 5,116-gene axis (200 UP, 200 DOWN); full table (all genes): 5,313 (3,989 UP, 1,324 DOWN) |
| SoundLife | `CD4_AGE_MODULES_V2.parquet` | `weight_beta_std` | frozen V2 modules (10) | n/a |

The GSE78840 effect is a weak age contrast on a 5,116-gene axis (max |t| = 3.66),
so a genome-wide significance threshold cannot define its modules; the pre-specified
top-200 ranking rule is used for all three cohorts, with the significance-filtered
lists reported as a sensitivity analysis in `screen_v10_loco.json`.

## 5. How the basis enters the analyses

- `71_projection_audit.py` and later scripts read `CD4_AGE_MODULES_V2.parquet` and
  build `B` on the 5,116-gene axis (`arrays.npz["sym2"]`); genes absent from the axis
  are dropped and rows renormalized.
- `74_loco_modules.py` builds the cohort-specific bases from the sources listed in
  Section 4, runs the four leave-one-cohort-out rounds, and evaluates the frozen V2
  basis on the three non-SoundLife signatures.
- `75_info_loss.py` quantifies what the projection does to the weight geometry
  (effective rank, effective number of sources, weight angles, external anchor).
