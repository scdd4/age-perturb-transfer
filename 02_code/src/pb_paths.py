"""Central input-path configuration for the ProB analysis scripts.

Every external input is resolved from an environment variable; the defaults match
the analysis host used for the paper.  Override any root to run on another machine:

    export OA35_ROOT=/data/oa35 OA34_ROOT=/data/oa34
    export PROA_ROOT=/data/ProA PROB_ROOT=/data/ProB

Analysis scripts import the resolved ``Path`` objects from here instead of
hard-coding machine-specific locations.
"""
from __future__ import annotations

import os
from pathlib import Path


def _p(env: str, default) -> Path:
    v = os.environ.get(env)
    return Path(v) if v else Path(default)


# ---- top-level roots ---------------------------------------------------------
OA35 = _p("OA35_ROOT", "/home/sine/oa35")
OA34 = _p("OA34_ROOT", "/home/sine/oa34")
PROA = _p("PROA_ROOT", "/home/sine/ProA")
PROB = _p("PROB_ROOT", "/home/sine/ProB")
OPENAGE = _p("OPENAGE_ROOT", "/home/sine/OpenAge")

# ---- OpenAge R8_01R outputs (age effects, replication, frozen modules) ------
AGE = _p("PROB_AGE_DIR", OA35 / "07_results" / "R8_01R" / "05_AGE")
SCREEN_DIR = _p("PROB_SCREEN_DIR", OA35 / "07_results" / "R8_01R" / "03_CD4_SCREEN")
FROZEN_CSV = _p("PROB_FROZEN_CSV", OA34 / "out" / "OPENAGE_FROZEN_AGE_GENE_SET.csv")

# ---- Zhu 2026 Perturb-seq inputs --------------------------------------------
ZHU_RAW = _p("PROB_ZHU_RAW_DIR", OA35 / "02_data" / "raw" / "GSE314342_czi")
ZHU_SUPPL = _p("PROB_ZHU_SUPPL_DIR", ZHU_RAW / "suppl_tables")
H5AD = _p("PROB_ZHU_H5AD", ZHU_RAW / "GWCD4i.DE_stats.h5ad")
RAW_ROOT = _p("PROB_RAW_ROOT", OA35 / "02_data" / "raw")

# ---- other raw inputs -------------------------------------------------------
GSE271788_COUNTS = _p("PROB_GSE271788_COUNTS",
                      RAW_ROOT / "GSE271788" / "GSE271788_dedup_counts.txt.gz")
GSE241933_DIR = _p("PROB_GSE241933_DIR", RAW_ROOT / "GSE241933")

# ---- ProA derived responses (Zhu donor-pair log fold changes) ---------------
PROA_RESPONSES = _p("PROA_RESPONSES", PROA / "01_data" / "derived" / "responses.npz")

# ---- MSigDB GMT libraries used by 52_screen_method.py -----------------------
GMT_DIR = _p("PROB_GMT_DIR", OPENAGE / "experiments" / "OpenAge_R6_01" / "12_CONFIGS")
