#!/usr/bin/env python3
"""Generate the small synthetic example dataset shipped in examples/.

Six noisy 'age-program' signatures (6 x 1,200 genes) and a signed perturbation effect matrix
(600 targets x 1,200 genes) drawn from a latent-factor model with a few dominant directions.
No real data are included; see the paper for the real analyses.
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main(seed=0):
    rng = np.random.default_rng(seed)
    G, T = 1200, 600
    genes = np.array([f"G{i:04d}" for i in range(G)])
    targets = np.array([f"T{i:04d}" for i in range(T)])
    F = rng.normal(0, 1, (40, G)); F[:5] *= 4.0          # 40 latent gene programs, 5 dominant
    load = rng.normal(0, 1, (T, 40))
    E = load @ F + 0.5 * rng.normal(0, 1, (T, G))         # perturbation effects
    names = np.array(["source_1", "source_2", "source_3", "source_4", "source_5", "source_6"])
    Wtrue = (rng.normal(0, 1, (6, 40)) * np.r_[np.ones(5) * 3.0, np.ones(35)]) @ F
    W = Wtrue + 0.4 * rng.normal(0, 1, (6, G))
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    np.savez(HERE / "toy_effects.npz", E=E.astype(np.float32), genes=genes, targets=targets)
    np.savez(HERE / "toy_weights.npz", genes=genes, names=names, **{f"s{i + 1}": W[i] for i in range(6)})
    with open(HERE / "toy_modules.csv", "w") as f:
        f.write("gene,module\n")
        for i, g in enumerate(genes):
            f.write(f"{g},M{i * 12 // G + 1:02d}\n")
    # an anchor vector on the targets for the 'eb' subcommand demo
    anchor = rng.normal(0, 1, T) + 0.6 * load.mean(1)
    with open(HERE / "toy_anchor.csv", "w") as f:
        f.write("target,coef\n")
        for t, v in zip(targets, anchor):
            f.write(f"{t},{v:.5f}\n")
    print("wrote toy files to", HERE)


if __name__ == "__main__":
    main()
