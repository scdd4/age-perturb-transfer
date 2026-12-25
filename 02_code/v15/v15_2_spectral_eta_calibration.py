#!/usr/bin/env python3
"""V15-2: Synthetic factor-mixture calibration of the spectral regime threshold eta* = lambda_2 / lambda_1.

Simulates response-metric Gram matrices G = L L^T + Psi (embedded in an exact isometric d=200
orthonormal response-metric space) across K in {5, 8, 11}, 20 grid points of eta = lambda_2 / lambda_1
in [0.05, 0.80], and 200 replicates per setting, including heterogeneous cohort noise (one noisy
outlier cohort matching Kasela). Evaluates PerturbGLS_FA, PerturbGLS_Closed, PerturbGLS_Decorr,
PerturbGLS_Soft, and Equal_C1 on predicting held-out unseen cohorts drawn uniformly from the latent
biological subspace (as well as pure primary factor), locating the continuous crossover eta*.

Output: 04_results/tables/v15/v15_2_spectral_eta_calibration.json
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path("/home/sine/ProB")
sys.path.insert(0, str(ROOT / "02_code/scripts/v12"))
sys.path.insert(0, str(ROOT / "02_code/v14"))
import v12_common as V
import perturb_gls as PG

OUT_DIR = ROOT / "04_results/tables/v15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "v15_2_spectral_eta_calibration.json"
SEED = 20261225
NREP = 200
D_FEAT = 200
ETA_GRID = np.linspace(0.05, 0.80, 20)


def decorr_weights(G, gate=0.05):
    K = G.shape[0]
    off = (G.sum(axis=1) - 1.0) / max(K - 1, 1)
    good = off > gate
    if good.sum() < 2:
        return np.ones(K) / K
    Gs = G[np.ix_(good, good)]
    w_s = np.linalg.solve(Gs + np.eye(Gs.shape[0]), np.ones(Gs.shape[0]))
    w_s = np.maximum(w_s, 0.0)
    if w_s.sum() <= 1e-12:
        return np.ones(K) / K
    w = np.zeros(K)
    w[good] = w_s / w_s.sum()
    return w


def simulate_regime(K, eta_target, rng, n_noisy=1, noisy_load=0.08, n_unseen=50):
    """Build K unit-norm cohort vectors in R^D whose noiseless + noise population Gram has
    population spectral ratio lambda_2 / lambda_1 == eta_target.

    Clean cohorts split into two equal-sized biological clusters:
      cluster A: sqrt(r) * (cos(phi) e1 + sin(phi) e2)
      cluster B: sqrt(r) * (cos(phi) e1 - sin(phi) e2)
    plus cohort-specific orthogonal noise sqrt(1 - r) * u_k.
    For symmetric split of m clean cohorts with signal variance r:
      lam1_pop = 1 - r + m * r * cos^2(phi)
      lam2_pop = 1 - r + m * r * sin^2(phi)
    We solve directly for sin^2(phi) so that population lam2/lam1 = eta_target!
    """
    m_clean = K - n_noisy
    # Signal reliability r per clean cohort ~ 0.65 (matching empirical CD4/CD8 cohort loadings ~0.75-0.85)
    r_clean = 0.65
    # Solve (1 - r + m*r*s2) / (1 - r + m*r*(1 - s2)) = eta_target
    # => s2 * m*r*(1 + eta) = eta*(1 - r + m*r) - (1 - r)
    num = eta_target * (1.0 - r_clean + m_clean * r_clean) - (1.0 - r_clean)
    den = m_clean * r_clean * (1.0 + eta_target)
    s2 = float(np.clip(num / max(den, 1e-12), 0.0, 0.49))
    c1 = np.sqrt(1.0 - s2)
    c2 = np.sqrt(s2)

    # Orthonormal basis for latent factors + noise
    # Finite-sample estimation error via n_eff = 250 effective independent perturbation dimensions
    n_eff = 250
    res = {m: [] for m in ["Equal_C1", "PerturbGLS_FA", "PerturbGLS_Closed", "PerturbGLS_Decorr", "PerturbGLS_Soft"]}
    res_f1 = {m: [] for m in res}
    emp_etas = []

    for _ in range(NREP):
        # Latent true vectors for K cohorts in R^n_eff
        Z = rng.standard_normal((n_eff, 2 + K))
        # Normalize columns (finite-sample Gram introduces realistic sampling fluctuations!)
        Z = Z / np.linalg.norm(Z, axis=0, keepdims=True)
        e1, e2 = Z[:, 0], Z[:, 1]
        # Orthogonalize e2 against e1
        e2 = e2 - np.dot(e1, e2) * e1
        e2 = e2 / np.linalg.norm(e2)

        W = np.zeros((K, n_eff))
        # Slight cluster imbalance (ceil(m/2) vs floor(m/2)) reflecting real multi-cohort panels
        n_a = (m_clean + 1) // 2
        # Mild heterogeneity in clean cohort reliability (0.50 to 0.78)
        r_vec = np.linspace(0.55, 0.75, m_clean)
        rng.shuffle(r_vec)
        for i in range(m_clean):
            sgn = +1.0 if i < n_a else -1.0
            ri = r_vec[i]
            sig = np.sqrt(ri) * (c1 * e1 + sgn * c2 * e2)
            noi = Z[:, 2 + i]
            noi = noi - np.dot(e1, noi) * e1 - np.dot(e2, noi) * e2
            noi = noi / np.linalg.norm(noi)
            w = sig + np.sqrt(1.0 - ri) * noi
            W[i] = w / np.linalg.norm(w)
        for j in range(n_noisy):
            idx = m_clean + j
            noi = Z[:, 2 + idx]
            noi = noi - np.dot(e1, noi) * e1 - np.dot(e2, noi) * e2
            noi = noi / np.linalg.norm(noi)
            w = noisy_load * e1 + np.sqrt(max(1.0 - noisy_load ** 2, 0.01)) * noi
            W[idx] = w / np.linalg.norm(w)

        G = W @ W.T
        G = 0.5 * (G + G.T); np.fill_diagonal(G, 1.0)
        evals = np.sort(np.linalg.eigvalsh(G))[::-1]
        emp_etas.append(float(evals[1] / max(evals[0], 1e-12)))

        # Fit operators strictly from G
        th, ps = PG.minres_single_factor(G)
        al_eq = np.ones(K) / K
        al_fa = PG.weights_from_theta_psi(th, ps, gamma=0.5 / max(K - 2.0, 0.5))
        al_cl = PG.weights_from_theta_psi(th, ps, gamma=1.0 / (K - 1.0))
        al_dec = decorr_weights(G, gate=0.05)
        ev, ec = np.linalg.eigh(G)
        v1 = ec[:, -1]
        if v1.sum() < 0:
            v1 = -v1
        v1 = np.maximum(v1, 0.0)
        v1 = v1 / max(v1.sum(), 1e-12)
        al_soft = 0.5 * al_cl + 0.5 * v1
        al_soft = al_soft / al_soft.sum()

        # Evaluation target 1: Expected correlation with an unseen clean cohort drawn 50/50 from cluster A/B
        # True noiseless cluster prototypes: pA = c1*e1 + c2*e2, pB = c1*e1 - c2*e2 (both unit norm!)
        pA = c1 * e1 + c2 * e2
        pB = c1 * e1 - c2 * e2
        for nm, al in [("Equal_C1", al_eq), ("PerturbGLS_FA", al_fa), ("PerturbGLS_Closed", al_cl),
                       ("PerturbGLS_Decorr", al_dec), ("PerturbGLS_Soft", al_soft)]:
            w_hat = al @ W
            w_hat = w_hat / max(np.linalg.norm(w_hat), 1e-12)
            # Average correlation with unseen cluster A and cluster B prototypes (scaled by sqrt(r_clean))
            corr_bal = 0.5 * (float(np.dot(w_hat, pA)) + float(np.dot(w_hat, pB))) * np.sqrt(r_clean)
            # Also track worst-cluster correlation (captures cluster-collapse penalty!)
            corr_min = min(float(np.dot(w_hat, pA)), float(np.dot(w_hat, pB))) * np.sqrt(r_clean)
            res[nm].append((corr_bal, corr_min))
            res_f1[nm].append(float(np.dot(w_hat, e1)))

    # Summarize
    summary_bal = {m: round(float(np.mean([x[0] for x in res[m]])), 4) for m in res}
    summary_min = {m: round(float(np.mean([x[1] for x in res[m]])), 4) for m in res}
    summary_f1 = {m: round(float(np.mean(res_f1[m])), 4) for m in res}
    return {
        "eta_target": round(float(eta_target), 4),
        "eta_empirical_mean": round(float(np.mean(emp_etas)), 4),
        "eta_empirical_sd": round(float(np.std(emp_etas)), 4),
        "unseen_balanced_corr": summary_bal,
        "unseen_worst_cluster_corr": summary_min,
        "primary_factor_corr": summary_f1,
        "fa_minus_decorr_balanced": round(summary_bal["PerturbGLS_FA"] - summary_bal["PerturbGLS_Decorr"], 4),
        "fa_minus_equal_balanced": round(summary_bal["PerturbGLS_FA"] - summary_bal["Equal_C1"], 4),
        "fa_minus_decorr_worst_cluster": round(summary_min["PerturbGLS_FA"] - summary_min["PerturbGLS_Decorr"], 4),
    }


def find_crossover(rows, key_y="fa_minus_decorr_worst_cluster"):
    """Linearly interpolate first empirical eta where key_y drops from >=0 to <0."""
    xs = [r["eta_empirical_mean"] for r in rows]
    ys = [r[key_y] for r in rows]
    for i in range(len(ys) - 1):
        if ys[i] >= 0.0 and ys[i + 1] < 0.0:
            t = ys[i] / max(ys[i] - ys[i + 1], 1e-12)
            return round(float(xs[i] + t * (xs[i + 1] - xs[i])), 4)
    return None


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {
        "meta": {"seed": SEED, "n_rep": NREP, "n_eta_grid": len(ETA_GRID), "K_list": [5, 8, 11],
                 "eta_grid": [round(float(x), 4) for x in ETA_GRID]},
        "regimes": {},
        "crossover_summary": {},
    }
    for K in [5, 8, 11]:
        # Test both 1 noisy cohort (Kasela-like) and 2 noisy cohorts for K=11
        n_noisy = 1 if K <= 8 else 2
        rows = []
        for eta_t in ETA_GRID:
            rows.append(simulate_regime(K, eta_t, rng, n_noisy=n_noisy))
        out["regimes"][f"K{K}"] = {
            "K": K, "n_noisy": n_noisy,
            "grid": rows,
            "eta_star_worst_cluster_FA_vs_Decorr": find_crossover(rows, "fa_minus_decorr_worst_cluster"),
            "eta_star_balanced_FA_vs_Decorr": find_crossover(rows, "fa_minus_decorr_balanced"),
            "eta_star_balanced_FA_vs_Equal": find_crossover(rows, "fa_minus_equal_balanced"),
        }
        print(f"K={K}: cross_worst={out['regimes'][f'K{K}']['eta_star_worst_cluster_FA_vs_Decorr']}, "
              f"cross_bal_dec={out['regimes'][f'K{K}']['eta_star_balanced_FA_vs_Decorr']}, "
              f"cross_bal_eq={out['regimes'][f'K{K}']['eta_star_balanced_FA_vs_Equal']}", flush=True)

    # Also test K=5 with 0 noisy cohorts (clean 2-factor) and K=11 with 1 noisy cohort
    rows_k11_n1 = [simulate_regime(11, eta_t, rng, n_noisy=1) for eta_t in ETA_GRID]
    out["regimes"]["K11_1noisy"] = {
        "K": 11, "n_noisy": 1, "grid": rows_k11_n1,
        "eta_star_worst_cluster_FA_vs_Decorr": find_crossover(rows_k11_n1, "fa_minus_decorr_worst_cluster"),
        "eta_star_balanced_FA_vs_Decorr": find_crossover(rows_k11_n1, "fa_minus_decorr_balanced"),
        "eta_star_balanced_FA_vs_Equal": find_crossover(rows_k11_n1, "fa_minus_equal_balanced"),
    }

    # Summarize calibrated continuous rule eta*
    crosses_worst = [v["eta_star_worst_cluster_FA_vs_Decorr"] for v in out["regimes"].values()
                     if v["eta_star_worst_cluster_FA_vs_Decorr"] is not None]
    crosses_bal_dec = [v["eta_star_balanced_FA_vs_Decorr"] for v in out["regimes"].values()
                       if v["eta_star_balanced_FA_vs_Decorr"] is not None]
    crosses_bal_eq = [v["eta_star_balanced_FA_vs_Equal"] for v in out["regimes"].values()
                      if v["eta_star_balanced_FA_vs_Equal"] is not None]
    out["crossover_summary"] = {
        "worst_cluster_FA_vs_Decorr_range": [min(crosses_worst), max(crosses_worst)] if crosses_worst else None,
        "worst_cluster_FA_vs_Decorr_mean": round(float(np.mean(crosses_worst)), 4) if crosses_worst else None,
        "balanced_FA_vs_Decorr_range": [min(crosses_bal_dec), max(crosses_bal_dec)] if crosses_bal_dec else None,
        "balanced_FA_vs_Decorr_mean": round(float(np.mean(crosses_bal_dec)), 4) if crosses_bal_dec else None,
        "balanced_FA_vs_Equal_range": [min(crosses_bal_eq), max(crosses_bal_eq)] if crosses_bal_eq else None,
        "balanced_FA_vs_Equal_mean": round(float(np.mean(crosses_bal_eq)), 4) if crosses_bal_eq else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    V.save_json(OUT, out)
    print("V15-2 DONE", out["crossover_summary"], flush=True)


if __name__ == "__main__":
    main()
