"""Stage 2 — Probabilistic Sharpe Ratio + fractional Kelly sizing."""

import numpy as np
from scipy.stats import norm


# ── Moment helpers ────────────────────────────────────────────────────────────

def _moments(x: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean, std, skewness, excess_kurtosis) of x."""
    mu = float(np.mean(x))
    sigma = float(np.std(x, ddof=1))
    if sigma < 1e-12:
        return mu, sigma, 0.0, 0.0
    z = (x - mu) / sigma
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # raw kurtosis; PSR formula uses raw
    return mu, sigma, skew, kurt


# ── PSR (Lopez de Prado 2012) ─────────────────────────────────────────────────

def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    sr_benchmark: float = 0.0,
) -> float:
    """Probability that the true Sharpe Ratio exceeds sr_benchmark.

    Adjusts for higher moments (skewness, kurtosis) and finite sample size.
    Returns a value in (0, 1).
    """
    T = len(returns)
    if T < 5:
        return 0.5

    mu, sigma, skew, kurt = _moments(returns)
    sr_hat = mu / (sigma + 1e-12)

    numerator = (sr_hat - sr_benchmark) * np.sqrt(T - 1)
    denominator = np.sqrt(1.0 - skew * sr_hat + (kurt - 1.0) / 4.0 * sr_hat ** 2)

    if denominator <= 0:
        return 0.5

    return float(norm.cdf(numerator / denominator))


# ── Deflated Sharpe Ratio (optional diagnostic) ───────────────────────────────

def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 1,
    sr_benchmark: float = 0.0,
) -> float:
    """DSR: PSR adjusted for selection bias from multiple strategy trials."""
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(returns, sr_benchmark)

    T = len(returns)
    euler_mascheroni = 0.5772156649
    expected_max_sr = (
        (1 - euler_mascheroni) * norm.ppf(1 - 1.0 / n_trials)
        + euler_mascheroni * norm.ppf(1 - 1.0 / (n_trials * np.e))
    )
    return probabilistic_sharpe_ratio(returns, expected_max_sr)


# ── Kelly sizing ──────────────────────────────────────────────────────────────

def kelly_size(
    returns: np.ndarray,
    kelly_fraction: float = 0.25,
    max_position: float = 0.20,
) -> float:
    """Fractional Kelly position size as a signed fraction of equity.

    Full Kelly = mu / sigma^2.  Negative Kelly = short signal.
    """
    if len(returns) < 5:
        return 0.0

    mu = float(np.mean(returns))
    sigma2 = float(np.var(returns, ddof=1))

    if sigma2 < 1e-12:
        return 0.0

    full_kelly = mu / sigma2
    sized = kelly_fraction * full_kelly
    return float(np.clip(sized, -max_position, max_position))
