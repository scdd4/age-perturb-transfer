# ProB ISMB/ECCB 2027 v18-final Submission Audit Report

Generated: 2026-12-25T18:34:26Z

## Executive Summary

- **Audit verdict: 48/48 PASS** (0 FAIL)
- **Main manuscript**: **9 pages** (strict limit $\le 9$); structured abstract: **243 words** (EasyChair plain text: **228 words**, limit $\le 250$)
- **Supplementary material**: **15 pages**, **42 tables** (Part I: Notes S1--S22; Part II: Tables S1--S42; limits $\le 16$ pages / 42 tables)
- **Traceability**: **2720 JSON-verified macros** (`v18_numbers.tex`, $<10^-4$ assertions) across **88 frozen files** (`v18_FINAL_FREEZE_MANIFEST.json`); **41 verified references** (`refs.bib`, 0 uncited, 0 BibTeX warnings)
- **Official template**: `oup-authoring-template.cls` MD5 `a5f94b5d380e91e38d834f6a9653e8c7` (unmodified)
- **Software**: `apt` v0.6.0 (`age-perturb-transfer` / `apt-transfer`: Exact NNQP Cholesky + Lawson--Hanson NNLS in `unified_gls_nnqp.py`, KKT $<10^-15$, switch-free `perturb-gls --mode offdiag/comm --bins 25`, `c-oblique`, `ctrl-bin`, `fit-ols`, `audit`, `matrix`, `null`, `arcsin`, `module`, `eb`, `reliability`, `envelope`, `selftest`), all 14 unit + 7 E2E CLI tests PASS
- **Submission package**: `/home/sine/ProB/06_delivery/ismb2027_v18_final_submission`
- **Submission zip**: `/home/sine/ProB/06_delivery/ISMB2027_ProB_v18_final_submission_package.zip` (`SHA256: d5d6b172ed3dae2b5e078da045f0d9b62d47fedb590f1d5231c7ab2c22c95c6b`)
- **Overleaf source zip**: `/home/sine/ProB/06_delivery/ISMB2027_ProB_v18_final_Overleaf.zip` (`SHA256: 5ac309ed26df909da45305dd66b3ee88d1ec4f36941b1a8b193458276fc2a46d`)
- **Rendered visual inspection PNGs**: `/home/sine/ProB/05_manuscript/ismb2027/rendered_pages_v18` (`ismb_fig1..3.png` at 300 DPI + `page-1..9.png` at 150 DPI + last 4 supplement pages `supp_tail-*.png`)

## 48-Gate Automated & Visual Verification Table

| # | Gate | Status | Observed |
|---:|---|---|---|
| 1 | Pure compile (main) | **PASS** | pdflatex/bibtex rc=[0, 0, 0, 0]; LaTeX errors=0; BibTeX warnings/errors=0 |
| 2 | Pure compile (supplement) | **PASS** | pdflatex rc=[0, 0]; LaTeX errors=0 |
| 3 | Main page count == 9 (strict <= 9) | **PASS** | 9 pages |
| 4 | Supplement <=16 pages and 42 tables | **PASS** | 15 pages; 42 tables |
| 5 | Rendered & EasyChair abstract <=250 words | **PASS** | rendered=243 words; easychair=228 words (hard cap <=250) |
| 6 | No undefined citations/references | **PASS** | undefined markers=0 |
| 7 | No mojibake/control chars/TAB | **PASS** | source control/TAB=0; PDF control/TAB=0; mojibake=0 |
| 8 | No placeholders | **PASS** | source=0; PDF=0 |
| 9 | No stale values/phrases | **PASS** | hits={} |
| 10 | No severe content Overfull hbox >10pt | **PASS** | main content severe=0; supplement severe=0; template output boxes=8 |
| 11 | Template class MD5 unchanged | **PASS** | MD5=a5f94b5d380e91e38d834f6a9653e8c7 (official=a5f94b5d380e91e38d834f6a9653e8c7) |
| 12 | Main-supplement numbering consistent (22 Notes, 42 Tables) | **PASS** | cited_t=30/42; cited_notes=8/22; missing_t=[]; missing_n=[] |
| 13 | References 0 uncited, 0 missing | **PASS** | bib=41; cited=41; uncited=[]; missing=[] |
| 14 | Macro traceability <1e-4 | **PASS** | rc=0; macros=2720; PASS=True |
| 15 | Figures vector PDF + >=300 DPI PNG | **PASS** | fig1: vec=True, dpi=300x300; fig2: vec=True, dpi=300x300; fig3: vec=True, dpi=300x300 |
| 16 | All pages rendered to rendered_pages_v18 | **PASS** | rendered=9/9; nonwhite=0.110-0.141; min_margin_px=34 |
| 17 | Numeric internal consistency (main & supp) | **PASS** | missing_main=[]; missing_supp=[] |
| 18 | Scientific honesty statements present | **PASS** | Tier C nulls + power=True; Adult-only sensitivity=True; U-stat 75.8% vs 96.6%=True; No wet-lab validation=True; Shared parent studies CD8=True; Non-aging Sex control=True; L2-only caveat=True; Correlated-noise boundary=True |
| 19 | apt v0.6.0 clean-env pytest (14 tests) and CLI | **PASS** | pytest rc=0; CLI=selftest:True,ctrl-bin:True,perturb-gls(offdiag):True,perturb-gls(comm):True,audit:True,matrix:True,arcsin:True |
| 20 | Code-paper consistency (apt v0.6.0 / apt-transfer) | **PASS** | ALL 21 TOKENS MATCH |
| 21 | Submission package assembled (88 frozen files) | **PASS** | files=138; frozen=88; path=/home/sine/ProB/06_delivery/ismb2027_v18_final_submission |
| 22 | Submission zip and Overleaf zip built | **PASS** | zip=15250776B sha256=d5d6b172ed3dae2b; overleaf=212882B sha256=5ac309ed26df909d |
| 23 | Fresh unzip independent recompile | **PASS** | main rc=[0, 0, 0, 0] pages=9 err=0; supp rc=[0, 0] pages=15 err=0 |
| 24 | Red lines: 88 frozen files & v10-v17 zips intact | **PASS** | changed_frozen=0; v10..v17=True/True/True/True/True/True/True/True |
| 25 | Local sync and report artifacts ready | **PASS** | all_paths_exist=True |
| 26 | Gate 26: Math formulas & forbidden-phrase kill-switch | **PASS** | banned_hits={}; exact_equations_and_lomo=True |
| 27 | Gate 27: v12 statistical integrity & 7-cohort QC | **PASS** | boot_distinct=True; mean3_CI_gt0=True; qc7_bad=[]; tabS2_12mk=True |
| 28 | Gate 28: Fig 3b external validation consistency (Exact NNQP) | **PASS** | Arce_UGLS=0.6310; Drv_UGLS=0.6772 |
| 29 | Gate 29: Figure & page border zero-clipping check | **PASS** | checked=12 PNGs in rendered_pages_v18; border_ink_violations=[] |
| 30 | Gate 30: Two-part supplement (S1-S22 < S1-S42) & CLI | **PASS** | Notes=22; Tables=42; order_1_to_42=True; cli_ok=True |
| 31 | Gate 31: Systema <1e-12, efron2010 EB, zero overclaims | **PASS** | sys_ok=True; efron2010=True; overclaim_hits={} |
| 32 | Gate 32: V13-2 subpop & specificity traceability <1e-4 | **PASS** | max_err=0.00e+00; Naive_C1=0.5153; Mem_C1=0.1385 |
| 33 | Gate 33: V13-3 pos6/neg5 & 30/30 PMIDs <1e-4 | **PASS** | max_err=0.00e+00; pmid_30_of_30=True |
| 34 | Gate 34: V13-4 OOS G-theory & 96.6%/75.8% coverage <1e-4 | **PASS** | max_err=0.00e+00; oos_min=0.0080; cov_diff=96.6%; cov_C1=75.8% |
| 35 | Gate 35: V13-5 Song & CD8+ <1e-4 & historical zips intact | **PASS** | max_err=0.00e+00; Song_C1=0.2099; CD8_McC_4R=0.8701 |
| 36 | Gate 36: Zero internal jargon in main text/tables/captions | **PASS** | jargon_hits=[] |
| 37 | Gate 37: Eq. (1)-(5) numbering & supplement Note S8 Eq. (S1) refs | **PASS** | eq_labels=['eq:offset', 'eq:perturbgls', 'eq:coblique', 'eq:copula', 'eq:gtheory']; supp_eq_s1=True; no_stale_eq6=True; s3_q=True |
| 38 | Gate 38: V14-1/1b/2 C-Oblique, H_B & spectrum <1e-4 | **PASS** | cob_max0=5.23e-15; max_err=0.00e+00; H_B_K5=0.7735; CD8_McC_PG=0.9065 |
| 39 | Gate 39: V14-3/4 age-perm, donor 2v2 & 2^K traceability <1e-4 | **PASS** | max_err=0.00e+00; 2v2_PG_v14=0.4277; p_mix=0.000488 |
| 40 | Gate 40: apt v0.6.0 E2E + 88/88 SHA256 + clean recompile | **PASS** | apt_ok=True; frozen88=True; recompile_main=9p/0e; supp=15p/0e |
| 41 | Gate 41: V15 notation (N_1<N_B, no Thm 2/3), zero 34.6%, V15-1..4 <1e-4 | **PASS** | old_not=[]; typo346=[]; max_err=0.00e+00; ho_dAUC=0.0015 |
| 42 | Gate 42: V17 Exact NNQP UGLS, Sex/L2, 27-test max-T & candidates <1e-4 | **PASS** | max_err=0.00e+00; K5_UG=0.7672; CD8_UG=0.8915; Sen8_UG=0.8135; maxT_p8=0.0100; cands=True |
| 43 | Gate 43: Grand Unification cleanliness (0 eta* switch, 0 reviewer/rescue, Thm1+Prop1) | **PASS** | eta_switch=[]; rev_rescue=[]; thm1_prop1=True; det_K5=True |
| 44 | Gate 44: V17 Exact NNQP KKT <1e-12, 100% S40 match, 0 anti/pro-aging, 0 routing conflict | **PASS** | kkt_ok=True (comp=5.64e-16); missing_S40=[]; anti_pro=[]; routing_conflict=[]; minimax=True |
| 45 | Gate 45: V17 Correlated-noise boundary & Oracle 4c CD8+ traceability <1e-4 | **PASS** | max_err=0.00e+00; wN_Off(0.8)=0.0883; wN_Com(0.8)=0.1653; Orac_Zhu_HB=0.8281 |
| 46 | Gate 46: 88/88 SHA256, v10-v17 zips, <=250w abs, 0 \\% & 0 clip | **PASS** | dbl_pct=0; abs=243/228w; border_bad=0; frozen88=True; recompile=9p/15p |
| 47 | Gate 47: V18 6-contradiction kills, hotfix precision, Table 2B UGLS & Supp completeness | **PASS** | contradictions={}; required_tokens=True |
| 48 | Gate 48: V18-1..4 audits <1e-4, Tier C UGLS & supp tail renders | **PASS** | max_err=0.00e+00; selfmask_ov=15/15; 8st_8h=0.7872; kasela_w=0.0385; supp_tail_pngs=4 |

## Historical Assets & Red-Line Compliance
- v10, v11, v12, v13, v14, v15, v16, and v17 historical submission zips preserved intact; v17 manuscript archived under `05_manuscript/ismb2027/archive_v17_final/`.
- All 88 frozen files verified with SHA256 against `03_results/v18_polish/v18_FINAL_FREEZE_MANIFEST.json`; zero historical frozen files modified.
- Zero `git push` executed; zero EasyChair upload executed.
