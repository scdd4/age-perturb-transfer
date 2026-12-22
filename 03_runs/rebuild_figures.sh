#!/usr/bin/env bash
# One-click rebuild of the main-text Figures 1-3 (ISMB/ECCB 2027) and their copies in
# 05_manuscript/ismb2027/figures/.
#
#   bash 03_runs/rebuild_figures.sh
#
# Figure 1-2: 02_code/scripts/65_ismb_figs.py  (reads screen_v7.json, screen_v8.json, screen_v9_*.json)
# Figure 3:   02_code/scripts/69_fig11_v8.py   (reads screen_v7.json, screen_v8.json)
# Requires the stored result tables in 04_results/tables/ (shipped in the repository).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$HOME/anaconda3/bin/python}"
export PYTHONPATH="$ROOT/02_code:$ROOT/02_code/src"
mkdir -p 04_results/logs 04_results/figures 05_manuscript/ismb2027/figures

"$PY" 02_code/scripts/65_ismb_figs.py 2>&1 | tee 04_results/logs/65_ismb_figs.log
"$PY" 02_code/scripts/69_fig11_v8.py 2>&1 | tee 04_results/logs/69_fig11_v8.log

for f in ismb_fig1 ismb_fig2 ismb_fig3; do
  cp "04_results/figures/${f}.png" "04_results/figures/${f}.pdf" 05_manuscript/ismb2027/figures/
done
echo "rebuilt Figures 1-3 -> 04_results/figures/ismb_fig{1,2,3}.{png,pdf} and 05_manuscript/ismb2027/figures/"
