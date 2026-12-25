"""B3 (T14): audit compiled PDFs (main + supplement) for known rendering defects.

Checks: (1) Table S40 TAB character in B^T B (what does it render as in the PDF text?);
(2) main-text `>11,000` rendering; (3) running header `Volume , Issue` blank; (4) `??`, placeholders,
garbled words; (5) control characters < 32 in extracted text.
Output: 04_results/tables/v11/B/screen_v11_B_pdfaudit.json
"""
import json
import re
import sys
import time
from pathlib import Path

import fitz  # pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v11_common as C

t0 = time.time()
M = C.ROOT / "05_manuscript" / "ismb2027"
out = {}
for name, fn in [("main", "ismb2027_main.pdf"), ("supplement", "ismb2027_supplement.pdf")]:
    p = M / fn
    doc = fitz.open(str(p))
    pages = [pg.get_text("text") for pg in doc]
    txt = "\n".join(pages)
    lines = txt.split("\n")
    ctrl = [ch for ch in txt if ord(ch) < 32 and ch not in "\n\r\t"]
    d = dict(path=str(p), n_pages=len(pages), n_chars=len(txt),
             control_chars_lt32_excl_ws=len(ctrl),
             ctrl_codepoints=sorted(set(ord(c) for c in ctrl))[:20],
             n_question_pairs=txt.count("??"),
             n_replacement_char=txt.count("�"),
             header_lines=sorted(set(l.strip() for l in lines if "Volume" in l or "Bioinformatics, 2027" in l))[:10],
             lines_with_11k=[l.strip() for l in lines if "11,000" in l][:10],
             lines_with_11000=[l.strip() for l in lines if "11000" in l][:10])
    # TAB-looking lines (B^T B): lines mentioning idempotency or B^T or BT B near S40
    d["tab_suspect_lines"] = [l for l in lines if ("idempotency" in l.lower() or "TAB" in l or "BtB" in l or "B B" in l)][:20]
    # raw repr of lines containing '11,000' or 'Volume'
    d["repr_11k"] = [repr(l) for l in lines if "11,000" in l][:5]
    d["repr_header"] = [repr(l) for l in lines if "Volume" in l][:5]
    # pages containing S40
    s40_pages = [i + 1 for i, pg in enumerate(pages) if "idempotency" in pg.lower() or "S40" in pg]
    d["pages_with_S40_or_idempotency"] = s40_pages
    if s40_pages:
        pg = pages[s40_pages[0] - 1]
        idx = pg.lower().find("idempotency")
        d["s40_excerpt"] = repr(pg[max(0, idx - 400): idx + 400]) if idx >= 0 else None
    # suspicious words
    d["suspicious_words"] = sorted(set(re.findall(r"\b\w*[¿ÃÂ]\w*\b", txt)))[:20]
    out[name] = d
    print(name, d["n_pages"], "ctrl", d["control_chars_lt32_excl_ws"], "??", d["n_question_pairs"],
          "header", d["header_lines"][:2], "11k", d["lines_with_11k"][:2], flush=True)
    print("   tab suspect:", d["tab_suspect_lines"][:5])

res = dict(meta=C.meta_block("02_code/scripts/v11/B/03_pdf_audit.py",
                             [M / "ismb2027_main.pdf", M / "ismb2027_supplement.pdf"], 20261223, t0,
                             note="B3 compiled-PDF text audit"), pdfs=out)
C.save_json(C.OUT11 / "B" / "screen_v11_B_pdfaudit.json", res)
print("done", time.time() - t0)
