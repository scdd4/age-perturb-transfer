"""Tests for apt v0.6.0 (run: pytest tests/ or python tests/test_apt.py)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import apt  # noqa: E402


def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "apt.py"), *args], capture_output=True, text=True)


def test_predicted_matches_simulation():
    """For jointly normal scores, the rank correlation equals (6/pi) arcsin(r/2)."""
    rng = np.random.default_rng(1)
    C = np.diag([4.0, 1.0, 1.0])
    W = np.array([[1.0, 0.5, 0.0], [0.0, 0.3, 1.0]])
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    P, r = apt.predicted(W, C)
    A = rng.multivariate_normal(np.zeros(3), C, size=200000)
    obs = apt.rho_mat(A @ W.T)
    assert abs(obs[0, 1] - P[0, 1]) < 0.01, (obs[0, 1], P[0, 1])


def test_strict_proj_idempotent_and_perp():
    rng = np.random.default_rng(0)
    G = 300
    B = np.zeros((10, G))
    for i in range(10):
        ix = rng.choice(G, size=40, replace=False)
        B[i, ix] = 1.0 / np.sqrt(40)
    P = B.T @ np.linalg.pinv(B @ B.T, hermitian=True) @ B
    assert np.abs(P @ P - P).max() < 1e-12
    Bp = apt.perp_basis(B)
    Pp = Bp.T @ np.linalg.pinv(Bp @ Bp.T, hermitian=True) @ Bp
    assert np.abs(Pp @ Pp - Pp).max() < 1e-12
    assert np.abs(Pp @ np.ones(G)).max() < 1e-10
    W = rng.normal(size=(6, G))
    assert np.abs(apt.strict_proj_apply(B, W) @ P - apt.strict_proj_apply(B, W)).max() < 1e-9
    assert np.abs(apt.strict_proj_apply_perp(B, W) @ Pp - apt.strict_proj_apply_perp(B, W)).max() < 1e-9


def test_eb_weights_formula():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(50, 6))
    se2 = np.array([1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    sc0, G0 = apt.eb_weights(Z, se2, 0.0)
    assert np.allclose(sc0.mean(1), Z.mean(1)) and np.allclose(G0, np.eye(6))
    sc, G = apt.eb_weights(Z, se2, 0.5)
    li = np.minimum(0.5 * se2 / se2.mean(), 1.0)
    assert np.allclose(G.sum(1), 1.0) and np.allclose(sc, Z @ G.T)
    assert abs(G[0, 0] - 0.8214285714) < 1e-4 and abs(G[0, 1] - 0.0357142857) < 1e-4


def test_eb_noisy_source_downweighted():
    rng = np.random.default_rng(3)
    n = 600
    c = rng.normal(size=n)
    S = np.column_stack([c + 0.2 * rng.normal(size=n) for _ in range(5)] + [rng.normal(size=n)])
    se2 = apt.se2_split(S, n_splits=60, seed=1)
    assert se2[5] > np.median(se2[:5]), se2
    Z = apt.zscore_cols(S)
    sc, G = apt.eb_weights(Z, se2, 0.5)
    eff = G.sum(0) / G.shape[0]   # effective weight of each source in the consensus mean
    assert eff[5] < 1.0 / 6.0, eff
    assert abs(eff.sum() - 1.0) < 1e-12
    loo = apt.se2_loo(S)
    assert loo[5] > np.median(loo[:5]), loo


def test_center_weights_rows_equivalence():
    rng = np.random.default_rng(5)
    n, G = 80, 120
    E = rng.normal(size=(n, G)) + 0.4 * rng.normal(size=(n, 1))
    W = rng.normal(size=(6, G))
    Ew, Ww = apt.apply_center(E, W, "weights")
    Wc = apt.unit_rows(apt.center_weights(W))
    Er, Wr = apt.apply_center(E, Wc, "rows")
    S1 = Ew @ Ww.T
    S2 = Er @ Wr.T
    assert np.abs(S1 - S2).max() < 1e-10


def test_selftest_cli():
    r = _run("selftest")
    assert r.returncode == 0, r.stderr
    assert '"ok": true' in r.stdout


def test_real_example_cli():
    ex = ROOT / "examples" / "example_real"
    if not (ex / "zhu_rest_300targets.npz").exists():
        print("skip: example_real not present")
        return
    E, W, M = str(ex / "zhu_rest_300targets.npz"), str(ex / "signatures6.npz"), str(ex / "modules_cd4_v2.csv")
    r = _run("matrix", E, W, "--modules", M)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert 0.10 < d["raw_mean"] < 0.22 and 0.55 < d["mod_mean"] < 0.75, d
    r = _run("arcsin", E, W)
    d = json.loads(r.stdout)
    assert d["pair_r"] > 0.95, d
    r = _run("matrix", E, W, "--center", "weights")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["raw_mean"] > 0.30
    r = _run("matrix", E, W, "--center", "rows")
    assert r.returncode == 0, r.stderr
    r = _run("audit", E, W, "--modules", M, "--n-perm", "5")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["modules"]["P_idempotency_err"] < 1e-10 and d["modules"]["Pperp_ones_maxabs"] < 1e-10
    assert d["C1"]["mean15"] > d["C0"]["mean15"]
    r = _run("null", E, W, "--n", "20", "--center", "weights")
    assert r.returncode == 0 and "p_gene_perm" in json.loads(r.stdout)
    r = _run("module", E, W, M, "--center", "weights")
    assert r.returncode == 0 and "module_perp_mean" in json.loads(r.stdout)
    r = _run("eb", E, W, "--anchor", str(ex / "panel22_anchor.csv"), "--n-splits", "10", "--n-sub", "10")
    assert r.returncode == 0 and "se2" in json.loads(r.stdout)
    r = _run("reliability", E, W, "--splits", "8", "--n-boot", "50")
    d = json.loads(r.stdout)
    assert r.returncode == 0 and d["mean_in_ci"] and abs(d["J_bar"] - d["obs_mean"]) < 0.01, d


def test_envelope_cli():
    rng = np.random.default_rng(0)
    ev = np.sort(rng.gamma(2.0, 1.0, 200))[::-1]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "spec.npy"
        np.save(p, ev)
        r = _run("envelope", str(p), "--n-rep", "2")
        assert r.returncode == 0, r.stderr
        d = json.loads(r.stdout)
        assert "tau0.7_align0.6" in d


def test_ridge_svd_formula():
    """Spectral ridge shrinkage uses the smallest squared singular value as the noise floor."""
    rng = np.random.default_rng(7)
    W = rng.normal(size=(4, 60))
    out = apt.ridge_svd(W)
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    sigma2 = s[-1] ** 2
    lam = np.maximum(0.0, 1.0 - sigma2 / (s ** 2))
    assert abs(out["sigma_noise2"] - sigma2) < 1e-12
    assert np.allclose(out["lam"], lam, atol=1e-12)
    assert out["r"] == 4 and out["lam_perp"] == 0.0
    expected = (U * (lam * s)) @ Vt
    assert np.allclose(out["W_shrunk"], expected, atol=1e-12)
    assert out["W_shrunk"].shape == W.shape


def test_ridge_svd_truncation():
    """Retaining r components gives rank <= r and a length-r shrinkage vector."""
    rng = np.random.default_rng(11)
    W = rng.normal(size=(5, 80))
    out = apt.ridge_svd(W, r=2)
    assert out["r"] == 2 and len(out["lam"]) == 2
    assert out["W_shrunk"].shape == W.shape
    assert np.linalg.matrix_rank(out["W_shrunk"]) <= 2
    assert all(x >= 0.0 for x in out["lam"])
    # the smallest singular component is shrunk to lambda = 0 by construction
    W2 = np.vstack([np.ones((1, 30)), np.zeros((2, 30)) + 1e-3 * rng.normal(size=(2, 30))])
    out2 = apt.ridge_svd(W2)
    assert all(x >= 0.0 for x in out2["lam"]) and out2["lam"][-1] == 0.0


def test_v04_fit_ols_and_end_to_end():
    """End-to-end CLI workflow: pseudobulk -> fit-ols -> ctrl-bin -> c-oblique -> perturb-gls."""
    rng = np.random.default_rng(123)
    n_d, G, n_t = 60, 100, 200
    genes = np.array([f"G{i}" for i in range(G)])
    targets = np.array([f"T{i}" for i in range(n_t)])
    ages = rng.uniform(20, 80, size=n_d)
    sex = rng.choice(["F", "M"], size=n_d)
    true_w = rng.normal(0, 1, G)
    expr = np.outer((ages - 50.0) / 10.0, true_w) + rng.normal(0, 1.5, (n_d, G))
    # Correlated perturbation matrix + nuisance vectors
    F = rng.normal(0, 1, (n_t, 8))
    B = rng.normal(0, 1, (8, G))
    A = F @ B + 0.4 * rng.normal(0, 1, (n_t, G)) + rng.normal(0, 1, (n_t, 1)) * 0.7
    V_nuis = rng.normal(0, 1, (2, G))
    # 4 signal cohorts + 1 pure-noise cohort (single-factor regime: eta < 0.35!)
    W_5 = np.vstack([true_w + 0.35 * rng.normal(0, 1, G) for _ in range(4)] + [rng.normal(0, 2.5, G)])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        df_e = pd.DataFrame(expr, index=[f"D{i}" for i in range(n_d)], columns=genes)
        df_e.to_csv(td / "expr.csv")
        pd.DataFrame({"donor_id": [f"D{i}" for i in range(n_d)], "age": ages, "sex": sex}).to_csv(td / "meta.csv", index=False)
        r_ols = _run("fit-ols", str(td / "expr.csv"), str(td / "meta.csv"), "--name", "c1", "--out", str(td / "sig1.npz"))
        assert r_ols.returncode == 0, r_ols.stderr
        d_ols = json.loads(r_ols.stdout)
        assert d_ols["n_donors"] == n_d and d_ols["n_genes"] == G

        eff_p = td / "eff.npz"; w_p = td / "w5.npz"; v_p = td / "v2.npz"
        np.savez(eff_p, E=A, genes=genes, targets=targets)
        np.savez(w_p, W=W_5.T, genes=genes, names=np.array(["c1", "c2", "c3", "c4", "noise"]))
        np.savez(v_p, W=V_nuis.T, genes=genes, names=np.array(["nuis1", "nuis2"]))

        r_cb = _run("ctrl-bin", str(eff_p), str(w_p), "--n-bins", "10", "--out", str(td / "cb.npz"))
        assert r_cb.returncode == 0, r_cb.stderr
        assert json.loads(r_cb.stdout)["n_bins"] == 10

        r_ob = _run("c-oblique", str(eff_p), str(w_p), str(v_p), "--out", str(td / "ob.npz"))
        assert r_ob.returncode == 0, r_ob.stderr
        d_ob = json.loads(r_ob.stdout)
        assert d_ob["max_abs_score_corr_c_oblique_exact"] < 1e-10, d_ob
        assert d_ob["max_abs_score_corr_euclidean"] > 0.05, d_ob

        r_pg = _run("perturb-gls", str(eff_p), str(w_p), "--mode", "offdiag", "--bins", "10", "--out", str(td / "pg.npz"))
        assert r_pg.returncode == 0, r_pg.stderr
        d_pg = json.loads(r_pg.stdout)
        assert d_pg["version"] == "0.6.0" and d_pg["mode"] == "offdiag" and d_pg["n_bins"] == 10, d_pg
        assert d_pg["kkt_max_dual_viol"] < 1e-12 and d_pg["kkt_max_comp_slack"] < 1e-12, d_pg
        assert d_pg["alpha_weights"]["noise"] < 0.05, d_pg

        r_pg2 = _run("perturb-gls", str(eff_p), str(w_p), "--mode", "comm", "--bins", "1", "--nuisance", str(v_p))
        assert r_pg2.returncode == 0, r_pg2.stderr
        d_pg2 = json.loads(r_pg2.stdout)
        assert d_pg2["mode"] == "comm" and d_pg2["kkt_max_comp_slack"] < 1e-12 and d_pg2["alpha_weights"]["noise"] < 0.15, d_pg2


def test_v06_nnqp_kkt_conditions():
    """Exact NNQP solver satisfies all KKT conditions to <1e-12 across random PSD G, lam > 0, and theta."""
    import unified_gls_nnqp as ugn
    rng = np.random.default_rng(202701)
    for trial in range(50):
        K = int(rng.integers(3, 15))
        X = rng.normal(size=(K, K + 3))
        G = X @ X.T
        d = np.sqrt(np.diag(G))
        G = G / np.outer(d, d)
        np.fill_diagonal(G, 1.0)
        lam = float(10.0 ** rng.uniform(-3, 3))
        theta = rng.normal(loc=0.2, scale=0.6, size=K)
        alpha, kkt = ugn.solve_nnqp_exact(G, theta, lam)
        assert np.all(alpha >= -1e-15), f"primal violation on trial {trial}"
        r = (G + lam * np.eye(K)) @ alpha - theta
        assert float(np.min(r)) >= -1e-12, f"dual violation {np.min(r)}"
        assert float(np.max(np.abs(alpha * r))) <= 1e-12, f"comp slack violation {np.max(np.abs(alpha * r))}"
        assert kkt["primal_viol"] <= 1e-12 and kkt["dual_viol"] <= 1e-12 and kkt["comp_slack"] <= 1e-12


def test_v06_nnqp_nonexpansive_bound():
    """Exact NNQP satisfies ||alpha*(theta+delta) - alpha*(theta)||_2 <= ||delta||_2 / (lam_min(G) + lam)."""
    import unified_gls_nnqp as ugn
    rng = np.random.default_rng(202702)
    for trial in range(50):
        K = int(rng.integers(3, 14))
        X = rng.normal(size=(K, K + 2))
        G = X @ X.T
        d = np.sqrt(np.diag(G))
        G = G / np.outer(d, d)
        np.fill_diagonal(G, 1.0)
        lam_min_G = float(np.min(np.linalg.eigvalsh(G)))
        lam = float(10.0 ** rng.uniform(-2, 2))
        theta = rng.normal(loc=0.3, scale=0.5, size=K)
        delta = rng.normal(loc=0.0, scale=0.25, size=K)
        a1, _ = ugn.solve_nnqp_exact(G, theta, lam)
        a2, _ = ugn.solve_nnqp_exact(G, theta + delta, lam)
        lhs = float(np.linalg.norm(a2 - a1))
        rhs = float(np.linalg.norm(delta)) / (lam_min_G + lam)
        assert lhs <= rhs + 1e-12, f"non-expansive bound failed: {lhs} > {rhs}"


def test_v06_nnqp_exact_noise_zeroing():
    """An uncorrelated noisy cohort (G_{kj}=0 for j!=k, theta_k <= 0) gets exact alpha_k == 0 for all lam > 0."""
    import unified_gls_nnqp as ugn
    rng = np.random.default_rng(202703)
    for trial in range(25):
        K = int(rng.integers(4, 12))
        X = rng.normal(size=(K - 1, K + 4))
        G_sub = X @ X.T
        d = np.sqrt(np.diag(G_sub))
        G_sub = G_sub / np.outer(d, d)
        np.fill_diagonal(G_sub, 1.0)
        G = np.zeros((K, K), dtype=np.float64)
        G[:K - 1, :K - 1] = G_sub
        G[K - 1, K - 1] = 1.0
        theta = np.concatenate([rng.uniform(0.1, 0.9, size=K - 1), [rng.uniform(-0.5, 0.0)]])
        for lam in (1e-4, 0.05, 1.0, 20.0, 1e6):
            alpha, kkt = ugn.solve_nnqp_exact(G, theta, lam)
            assert alpha[K - 1] == 0.0, f"noisy cohort not exactly zeroed: {alpha[K-1]} at lam={lam}"
            assert kkt["comp_slack"] <= 1e-12


if __name__ == "__main__":
    test_predicted_matches_simulation()
    test_strict_proj_idempotent_and_perp()
    test_eb_weights_formula()
    test_eb_noisy_source_downweighted()
    test_center_weights_rows_equivalence()
    test_selftest_cli()
    test_real_example_cli()
    test_envelope_cli()
    test_ridge_svd_formula()
    test_ridge_svd_truncation()
    test_v04_fit_ols_and_end_to_end()
    test_v06_nnqp_kkt_conditions()
    test_v06_nnqp_nonexpansive_bound()
    test_v06_nnqp_exact_noise_zeroing()
    print("all tests passed")
