"""Stage 4 — EF3M: EM-based 2-component Gaussian mixture (de Prado AFML §2)."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class GaussianMixtureParams:
    p: float       # weight of component 1  (p in [0, 1])
    mu1: float     # mean of component 1
    mu2: float     # mean of component 2
    sigma1: float  # std of component 1
    sigma2: float  # std of component 2

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """P(component 1 | x) via Bayes."""
        r1 = self.p * _pdf(x, self.mu1, self.sigma1)
        r2 = (1 - self.p) * _pdf(x, self.mu2, self.sigma2)
        return r1 / (r1 + r2 + 1e-300)

    def sample(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        mask = rng.random(n) < self.p
        out = np.where(
            mask,
            rng.normal(self.mu1, self.sigma1, n),
            rng.normal(self.mu2, self.sigma2, n),
        )
        return out


# ── PDF helper ────────────────────────────────────────────────────────────────

def _pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


# ── EM fit ────────────────────────────────────────────────────────────────────

def fit_ef3m(
    x: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-8,
    seed: int = 42,
) -> GaussianMixtureParams:
    """Fit a 2-component Gaussian mixture via Expectation-Maximisation.

    Initialises using the 25th/75th percentiles so components separate
    naturally on heavy-tailed return distributions.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        s = float(np.std(x)) or 1e-4
        return GaussianMixtureParams(0.5, float(np.mean(x)), float(np.mean(x)), s, s)

    rng = np.random.default_rng(seed)

    p = 0.5
    mu1, mu2 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    sigma1 = sigma2 = max(float(x.std()), 1e-6)
    log_lik = -np.inf

    for _ in range(max_iter):
        # ── E-step ────────────────────────────────────────────────────────────
        r1 = p * _pdf(x, mu1, sigma1)
        r2 = (1 - p) * _pdf(x, mu2, sigma2)
        denom = r1 + r2 + 1e-300
        gamma1 = r1 / denom          # responsibility of component 1
        gamma2 = 1.0 - gamma1

        # ── M-step ────────────────────────────────────────────────────────────
        n1 = gamma1.sum()
        n2 = gamma2.sum()

        p = n1 / len(x)
        p = float(np.clip(p, 1e-4, 1 - 1e-4))

        mu1 = float((gamma1 * x).sum() / (n1 + 1e-12))
        mu2 = float((gamma2 * x).sum() / (n2 + 1e-12))

        sigma1 = float(np.sqrt((gamma1 * (x - mu1) ** 2).sum() / (n1 + 1e-12)))
        sigma2 = float(np.sqrt((gamma2 * (x - mu2) ** 2).sum() / (n2 + 1e-12)))
        sigma1 = max(sigma1, 1e-6)
        sigma2 = max(sigma2, 1e-6)

        new_ll = float(np.log(denom).sum())
        if abs(new_ll - log_lik) < tol:
            break
        log_lik = new_ll

    # Convention: component 1 is the lower-mean component
    if mu1 > mu2:
        p, mu1, mu2, sigma1, sigma2 = 1 - p, mu2, mu1, sigma2, sigma1

    return GaussianMixtureParams(p=p, mu1=mu1, mu2=mu2, sigma1=sigma1, sigma2=sigma2)
