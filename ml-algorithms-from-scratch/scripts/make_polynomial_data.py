"""Generate datasets/synthetic_polynomial.csv: noisy samples from a known cubic.

The true curve is

    y = 400 + 6 (x - 15) - 2.5 (x - 15)^2 + 0.4 (x - 15)^3

sampled at 300 evenly spaced points on [5, 25], with Gaussian noise
(standard deviation 40) added to y. Because the true degree is known (3),
the notebook can check whether model selection recovers it.

Run from the repository root:
    python scripts/make_polynomial_data.py
"""

from pathlib import Path

import numpy as np

TRUE_COEFFICIENTS = (400.0, 6.0, -2.5, 0.4)  # constant, linear, quadratic, cubic terms in (x - 15)
NOISE_STD = 40.0
N_SAMPLES = 300
SEED = 2026


def true_polynomial(x):
    t = np.asarray(x) - 15.0
    return sum(c * t ** k for k, c in enumerate(TRUE_COEFFICIENTS))


def main():
    rng = np.random.default_rng(SEED)
    x = np.linspace(5, 25, N_SAMPLES)
    y = true_polynomial(x) + rng.normal(0, NOISE_STD, N_SAMPLES)

    out = Path(__file__).resolve().parent.parent / "datasets" / "synthetic_polynomial.csv"
    np.savetxt(out, np.c_[x, y], delimiter=",", header="X,y", comments="", fmt="%.6f")
    print(f"Wrote {N_SAMPLES} rows to {out}")


if __name__ == "__main__":
    main()
