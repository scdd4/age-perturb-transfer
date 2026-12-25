#!/usr/bin/env python3
"""V15-5: Build 04_results/tables/v15/v15_FREEZE_MANIFEST.json with byte sizes, MD5, and SHA256."""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path("/home/sine/ProB")
V15_DIR = ROOT / "04_results/tables/v15"
OUT = V15_DIR / "v15_FREEZE_MANIFEST.json"

FILES = [
    "04_results/tables/v15/v15_1_heldout_cov_and_eps.json",
    "04_results/tables/v15/v15_2_spectral_eta_calibration.json",
    "04_results/tables/v15/v15_3_subgroup_sensitivity.json",
    "04_results/tables/v15/v15_4_hb_scan_ci_and_stdbeta.json",
]


def main():
    entries = []
    for rel in FILES:
        p = ROOT / rel
        assert p.exists(), f"Missing V15 artifact: {p}"
        b = p.read_bytes()
        entries.append({
            "path": rel,
            "bytes": len(b),
            "md5": hashlib.md5(b).hexdigest(),
            "sha256": hashlib.sha256(b).hexdigest(),
        })
    out = {
        "schema": "projB.v15.freeze_manifest.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_files": len(entries),
        "files": entries,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"V15 FREEZE MANIFEST WRITTEN: {len(entries)} files -> {OUT}")


if __name__ == "__main__":
    main()
