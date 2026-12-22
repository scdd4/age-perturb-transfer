"""Minimal tests for apt (run: python tests/test_apt.py or pytest tests/)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import apt  # noqa: E402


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


def test_eb_weights():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(50, 6))
    se2 = np.array([1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    sc0, G0 = apt.eb_weights(Z, se2, 0.0)            # lam = 0: plain z-mean
    assert np.allclose(sc0.mean(1), Z.mean(1)) and np.allclose(G0, np.eye(6))
    sc, G = apt.eb_weights(Z, se2, 0.5)              # g_i = (1-lam_i) e_i + lam_i * 1
    li = np.minimum(0.5 * se2 / se2.mean(), 1.0)
    assert np.allclose(G.sum(1), 1.0) and np.allclose(sc, Z @ G.T)
    # lam = 0.5, mean(se2) = 2.333: lam_1 = 0.5*1/2.333 = 0.2143 -> G[0,0] = 1 - lam_1 + lam_1/6 = 0.8214
    assert abs(G[0, 0] - 0.8214285714) < 1e-4 and abs(G[0, 1] - 0.0357142857) < 1e-4


def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "apt.py"), *args], capture_output=True, text=True)


def test_selftest_cli():
    r = _run("selftest")
    assert r.returncode == 0, r.stderr
    assert '"ok": true' in r.stdout


def test_real_example_cli():
    ex = ROOT / "examples" / "example_real"
    if not (ex / "zhu_rest_300targets.npz").exists():
        print("skip: example_real not present")
        return
    import json
    r = _run("matrix", str(ex / "zhu_rest_300targets.npz"), str(ex / "signatures6.npz"), "--modules", str(ex / "modules_cd4_v2.csv"))
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert 0.10 < d["raw_mean"] < 0.22 and 0.65 < d["mod_mean"] < 0.85, d
    r = _run("arcsin", str(ex / "zhu_rest_300targets.npz"), str(ex / "signatures6.npz"))
    d = json.loads(r.stdout)
    assert d["pair_r"] > 0.95, d


if __name__ == "__main__":
    test_predicted_matches_simulation()
    test_eb_weights()
    test_selftest_cli()
    test_real_example_cli()
    print("all tests passed")
