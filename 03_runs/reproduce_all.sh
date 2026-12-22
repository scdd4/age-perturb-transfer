#!/usr/bin/env bash
# ProB — one-command reproduction (run on S1, from the project root).
#
#   bash 03_runs/reproduce_all.sh              # everything
#   STAGE=core bash 03_runs/reproduce_all.sh   # 10/15/16/20/25
#   STAGE=ext  bash 03_runs/reproduce_all.sh   # 30/32/33/35/37/38
#   STAGE=v2   bash 03_runs/reproduce_all.sh   # 50/52/53 (protocol + constructive methods)
#   STAGE=v3   bash 03_runs/reproduce_all.sh   # 54 (analytical prediction, basis variants, replication strata, GSE271788)
#   STAGE=v4   bash 03_runs/reproduce_all.sh   # 55 (GSE218985, arrayed bulk, GSE276097, GSE241933)
#   STAGE=v5   bash 03_runs/reproduce_all.sh   # 56 + 57 (GSE249595 Jurkat parse + v5 analysis; needs extracted tar in $JURKAT_DIR, default /dev/shm/jurkat)
#   STAGE=v6   bash 03_runs/reproduce_all.sh   # 58 + 59 (Jurkat scMAGeCK-exact capsule + guide-level deconvolution; needs /dev/shm/jurkat_work channel files from STAGE=v5, default $JURKAT_TMP)
#   STAGE=figures bash 03_runs/reproduce_all.sh
#   STAGE=tables  bash 03_runs/reproduce_all.sh   # 43 (xlsx incl. v7 sheet S40 via 67)
#   STAGE=v7     bash 03_runs/reproduce_all.sh    # 62/63/64/65/66/67 (covariance geometry, reliability, EB consensus, design envelope, apt examples, ISMB figures + supplement tables, xlsx S40)
#   STAGE=v8     bash 03_runs/reproduce_all.sh    # 68/69/70 (robustness, Fig. 3, xlsx S41)
#   STAGE=v9     bash 03_runs/reproduce_all.sh    # 71/72/73 + 65/66 (projection audit, source-level inference, closed-form diagnostics; ISMB figures + Tables S1-S51)
#   STAGE=v10    bash 03_runs/reproduce_all.sh    # 72/74/75 + 65/66/69 (four-cohort source-level inference, leave-one-cohort-out modules, information loss; ISMB figures + Tables S1-S51)
#
# Requires the 5,116-gene screen cache 01_data/derived/screen_logfc_5116.npy (+ meta npz),
# which 35_external_screen.py builds if absent (reads GWCD4i.DE_stats.h5ad, ~2 min).
# PY defaults to the interpreter on S1 (~/anaconda3/bin/python).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$HOME/anaconda3/bin/python}"
STAGE="${STAGE:-all}"
mkdir -p 04_results/logs 04_results/tables 04_results/figures 01_data/derived
export PYTHONPATH="$ROOT/02_code:$ROOT/02_code/src"

run() { echo "[$(date +%H:%M:%S)] $*"; "$PY" "$@" 2>&1 | tee -a "04_results/logs/${1##*/}" >/dev/null; }

if [[ "$STAGE" == "all" || "$STAGE" == "core" ]]; then
  run 02_code/scripts/10_prepare.py
  run 02_code/scripts/15_gse78840_audit.py
  run 02_code/scripts/16_gse78840_design.py
  run 02_code/scripts/20_check.py
  run 02_code/scripts/25_gene_axis_sens.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "ext" ]]; then
  run 02_code/scripts/30_extensions.py
  run 02_code/scripts/32_external_ext.py
  run 02_code/scripts/33_direction_audit.py
  run 02_code/scripts/35_external_screen.py
  run 02_code/scripts/37_extra.py
  run 02_code/scripts/38_nulls.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "v2" ]]; then
  run 02_code/scripts/50_screen_protocol.py
  run 02_code/scripts/52_screen_method.py
  run 02_code/scripts/53_reliability.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "v3" ]]; then
  run 02_code/scripts/54_v3_upgrades.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "v4" ]]; then
  run 02_code/scripts/55_v4_panels.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "v5" ]]; then
  # GSE249595 tar must be extracted to $JURKAT_DIR (default /dev/shm/jurkat; ~3.75 GB, tmpfs)
  export JURKAT_TMP="${JURKAT_TMP:-/dev/shm/jurkat_work}"
  mkdir -p "$JURKAT_TMP"
  pids=""
  for ch in $(seq 1 16); do
    "$PY" 02_code/scripts/56_jurkat_parse.py --chan "$ch" > "04_results/logs/56_jurkat_parse_ch${ch}.log" 2>&1 &
    pids="$pids $!"
  done
  wait $pids
  run 02_code/scripts/56_jurkat_parse.py --merge
  run 02_code/scripts/57_v5_analysis.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "v6" ]]; then
  export JURKAT_TMP="${JURKAT_TMP:-/dev/shm/jurkat_work}"
  run 02_code/scripts/58_jurkat_scmageck.py --merge
  run 02_code/scripts/59_v6_analysis.py
fi

# v6b: GSE278572 primary CD4 panel (needs raw_ext/gse278572/GSE278572_matrix.mtx.gz, ~2.4 GB /dev/shm and ~2 min)
if [[ "$STAGE" == "all" || "$STAGE" == "v6b" ]]; then
  run 02_code/scripts/60_gse278572_parse.py --prep
  mkdir -p /dev/shm/g278572
  bash -c "pigz -dc 01_data/raw_ext/gse278572/GSE278572_matrix.mtx.gz | 02_code/c/mtx_parse 01_data/derived/gse278572_prep/rowmap.bin 01_data/derived/gse278572_prep/cand_cols.bin 140641 /dev/shm/g278572/out"
  run 02_code/scripts/60_gse278572_parse.py --post /dev/shm/g278572/out
  run 02_code/scripts/61_gse278572_panel.py
  rm -rf /dev/shm/g278572
fi

if [[ "$STAGE" == "all" || "$STAGE" == "figures" ]]; then
  run 02_code/scripts/40_fig1_sources.py
  run 02_code/scripts/41_fig2_stability.py
  run 02_code/scripts/42_fig3_external.py
  run 02_code/scripts/44_fig4_protocol.py
  run 02_code/scripts/45_fig5_method.py
  run 02_code/scripts/46_fig6_v3.py
  run 02_code/scripts/47_fig7_v4.py
  run 02_code/scripts/48_fig8_v5.py
  run 02_code/scripts/49_fig9_v6.py
fi

if [[ "$STAGE" == "all" || "$STAGE" == "tables" ]]; then
  run 02_code/scripts/43_tables_xlsx.py
fi

# v7: covariance geometry / target-sampling reliability / EB consensus / design envelope / apt toolkit / ISMB 2027 package
# (62 needs the screen cache + screen_v3..v6.json; 67 appends sheet S40 to the xlsx written by 43_tables_xlsx.py)
if [[ "$STAGE" == "all" || "$STAGE" == "v7" ]]; then
  run 02_code/scripts/62_hier_eb.py
  run 02_code/scripts/63_fig10_v7.py
  run 02_code/scripts/64_apt_examples.py
  run 02_code/scripts/65_ismb_figs.py
  # 66 writes Tables S1-S51 (reads screen_v8.json, screen_v9_*.json and screen_v10_*.json)
  [[ -f 04_results/tables/screen_v8.json ]] || run 02_code/scripts/68_v8_robustness.py
  run 02_code/scripts/66_ismb_supp.py
  if [[ -f 04_results/tables/ProB_summary_tables.xlsx ]]; then
    run 02_code/scripts/67_xlsx_v7.py
  fi
fi

# v8: robustness and sensitivity (leave-one-source-out, split-half sources, weight subspace/truncation, gene subsets,
# anchor subsets, extended envelope) -> screen_v8.json, ismb_fig3, xlsx S41; 66_ismb_supp.py then rebuilds supp_tables.tex (S1-S39)
if [[ "$STAGE" == "all" || "$STAGE" == "v8" ]]; then
  run 02_code/scripts/68_v8_robustness.py
  run 02_code/scripts/69_fig11_v8.py
  if [[ -f 04_results/tables/ProB_summary_tables.xlsx ]]; then
    run 02_code/scripts/70_xlsx_v8.py
  fi
fi

# v9: projection-operator audit, source-level inference, closed-form diagnostics -> screen_v9_projection/sources/closedform.json;
# 65/66 rebuild the ISMB figures and Tables S1-S51
if [[ "$STAGE" == "all" || "$STAGE" == "v9" ]]; then
  run 02_code/scripts/71_projection_audit.py
  run 02_code/scripts/72_source_level.py
  run 02_code/scripts/73_closed_form_diag.py
  run 02_code/scripts/65_ismb_figs.py
  run 02_code/scripts/66_ismb_supp.py
fi

# v10: four-cohort source-level inference (72), leave-one-cohort-out modules (74), information loss (75)
# -> screen_v10_sources.json, screen_v10_loco.json, screen_v10_infoloss.json; 65/66/69 rebuild figures and Tables S1-S51
if [[ "$STAGE" == "all" || "$STAGE" == "v10" ]]; then
  run 02_code/scripts/72_source_level.py
  run 02_code/scripts/74_loco_modules.py
  run 02_code/scripts/75_info_loss.py
  run 02_code/scripts/65_ismb_figs.py
  run 02_code/scripts/66_ismb_supp.py
  run 02_code/scripts/69_fig11_v8.py
fi

echo "done: STAGE=$STAGE"
