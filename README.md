# `apt` v0.6.0 (`age-perturb-transfer` / `apt-transfer`)

Reference implementation, frozen results, and manuscript source accompanying:

> **Unified response-metric factor consensus and oblique deconfounding for cross-cohort T-cell age-program perturbation scoring**  
> Zhengxian Yang (Southeast University, Nanjing, Jiangsu, China; `220256509@seu.edu.cn`)  
> *ISMB/ECCB 2027 Proceedings (Bioinformatics)*

Requires Python >= 3.9 and only `numpy >= 1.22`, `scipy >= 1.8`, and `pandas >= 1.5`.  
To avoid command-name collision with Debian/Ubuntu `apt`, the installed package provides the primary CLI alias `apt-transfer` alongside the compatible `apt` entry point.

---

## Install & Verify

```bash
pip install -e .
apt-transfer selftest
pytest -q
```

All 14 unit and end-to-end CLI tests verify exact KKT optimality ($<10^{-12}$), the Lipschitz perturbation bound (Theorem 1(iv)), exact noise-cohort zeroing (Theorem 1(iii)), FWL `c-oblique` score-space orthogonality, `ctrl-bin` ($H_B$), and donor OLS signature fitting (`fit-ols`).

---

## End-to-End Workflow (`pseudobulk -> fit-ols -> audit -> ctrl-bin / c-oblique / perturb-gls`)

```bash
# 1. Fit donor-level OLS aging signature from pseudobulk counts + donor metadata
apt-transfer fit-ols donor_pseudobulk.csv donor_meta.csv --counts --age-col age --sex-col sex \
    --name cohortA --out cohortA_sig.npz

# 2. Audit DC-offset confounding (sum w, row-mean rho, C0 vs C1 agreement)
apt-transfer audit perturb_effects.npz multi_cohort_weights.npz

# 3. Unified-PerturbGLS (Theorem 1): exact strictly convex NNQP multi-factor ridge-BLUP
#    with B=25 expression-stratified H_B centering, zero-leakage internal LOO-CV lambda,
#    and optional Frisch-Waugh-Lovell C-Oblique score-space deconfounding
apt-transfer perturb-gls perturb_effects.npz multi_cohort_weights.npz \
    --mode offdiag --bins 25 --expr-axis baseline_expr.csv \
    --nuisance cell_state_nuisance.npz --out consensus_ugls.npz

# Alternative multi-factor communality reliability (--mode comm) or standalone operators:
apt-transfer ctrl-bin perturb_effects.npz multi_cohort_weights.npz --expr-axis baseline_expr.csv --n-bins 25
apt-transfer c-oblique perturb_effects.npz multi_cohort_weights.npz cell_state_nuisance.npz --eps 1e-4
```

### Exact Strictly Convex Non-Negative Ridge-BLUP (`unified_gls_nnqp.py`)
- Solves $\alpha^*_\lambda(\hat\theta) = \arg\min_{\alpha \in \mathbb{R}_+^K} \{\frac{1}{2}\alpha^\top (G + \lambda I_K)\alpha - \alpha^\top \hat\theta\}$ to machine precision ($<10^{-15}$ KKT residual) via Cholesky factorization + Lawson–Hanson active-set NNLS on the $K \times K$ training response Gram matrix $G = \tilde W C_\epsilon \tilde W^\top$, selecting $\lambda$ via strictly zero-leakage internal LOO-CV on $G$ (recomputing $\hat\theta^{(-h)}$ inside each fold) with **zero regime-switching threshold**.
- Primary recommended mode: `--mode offdiag` (parameter-free mean off-diagonal reliability $\hat\theta_k = \max(0, \frac{1}{K-1}\sum_{j\neq k} G_{kj})$); eigenmode Kaiser communality variant available via `--mode comm`.
- Automatically zeroes uncorrelated noisy cohorts (exact $\alpha^*_{\lambda,k} = 0$ for all $\lambda > 0$ in the population limit; controlled by the unnormalized Lipschitz bound in finite samples) while decorrelating redundant cohort clusters in multi-factor panels.

---

## Repository Contents & Reproducibility

| Path | Description |
|---|---|
| `apt.py`, `unified_gls_nnqp.py`, `perturb_gls.py`, `unified_gls.py` | Core `apt` v0.6.0 Python package (`apt-transfer`) |
| `tests/test_apt.py` | 14 unit and end-to-end CLI tests (KKT, Lipschitz bound, noise zeroing, FWL `c-oblique`) |
| `examples/` | Toy and real-subset `.npz`/`.csv` inputs for immediate local CLI execution |
| `05_manuscript/ismb2027/` | Camera-ready ISMB/ECCB 2027 main manuscript (`ismb2027_main.{tex,pdf}`, 9 pp.), supplement (`ismb2027_supplement.{tex,pdf}`, 15 pp., Notes S1–S22, Tables S1–S42), vector figures (`ismb_fig1..3.{pdf,png}`), `v18_numbers.tex` (2,720 verified macros), `refs.bib`, and unmodified official `oup-authoring-template.cls` (MD5 `a5f94b5d380e91e38d834f6a9653e8c7`) |
| `03_results/v18_polish/v18_FINAL_FREEZE_MANIFEST.json` | 88-file SHA256 reproducibility manifest covering all frozen JSON/CSV results (`v11`–`v18`) and `02_code/v17/unified_gls_nnqp.py` |
| `03_results/{v17_closure,v18_polish}/`, `04_results/tables/` | All 88 SHA256-verified frozen experimental tables and audits |
| `02_code/` | End-to-end analysis, figure, macro-injection, supplement-builder, and 48-gate audit scripts (`v11`–`v18`) |
| `docs/AUDIT_V18_FINAL_SUBMISSION.md` | Complete 48/48 PASS automated and visual submission audit report |

### Rebuilding the Manuscript from Source

```bash
cd 05_manuscript/ismb2027
pdflatex -interaction=nonstopmode ismb2027_main.tex
bibtex ismb2027_main
pdflatex -interaction=nonstopmode ismb2027_main.tex
pdflatex -interaction=nonstopmode ismb2027_main.tex

pdflatex -interaction=nonstopmode ismb2027_supplement.tex
pdflatex -interaction=nonstopmode ismb2027_supplement.tex
```

### Input Formats & Runtime
- **Effects (`effects.npz`)**: `E` (`n_targets x n_genes`), `genes` (`n_genes`), `targets` (`n_targets`).
- **Weights (`weights.npz` or `.csv`)**: aligned by gene symbol; genes missing from a cohort are imputed to 0 prior to centering (`fit-ols` retains genes with >=80% finite values and non-zero variance).
- **Performance**: On a genome-scale Perturb-seq screen (`11,415 targets x 5,116 genes`, `K=11` cohorts), computing $C$, $H_B$, `c-oblique`, and `Unified-PerturbGLS` takes ~2.5 s and <1.2 GB RAM on a standard workstation CPU.
- **Full Subcommand Suite**: `fit-ols`, `ctrl-bin`, `c-oblique`, `perturb-gls`, `audit`, `matrix`, `null`, `arcsin`, `module`, `eb`, `reliability`, `envelope`, `selftest` (gene-centering via `--center {none,weights,rows}`; spectral ridge helper `ridge_svd` implements Supplementary Note S8).
