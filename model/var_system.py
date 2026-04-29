"""Stage 3 — VAR(1) system + eigenvalue-based regime detection."""

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller


# ── Stationarity prep ─────────────────────────────────────────────────────────

def _maybe_difference(series: pd.Series, pvalue_threshold: float = 0.05) -> pd.Series:
    """First-difference a series if ADF test suggests non-stationarity."""
    try:
        p = adfuller(series.dropna(), autolag="AIC")[1]
    except Exception:
        p = 1.0
    return series.diff().dropna() if p > pvalue_threshold else series


def prepare_var_data(
    returns: np.ndarray,
    vpin: np.ndarray,
    lookback: int,
) -> pd.DataFrame:
    """Align and trim returns + VPIN into a stationary VAR-ready DataFrame."""
    n = min(lookback, len(returns), len(vpin))
    df = pd.DataFrame(
        {"ret": returns[-n:], "vpin": vpin[-n:]},
        dtype=float,
    ).dropna()

    df["ret"] = _maybe_difference(df["ret"])
    df["vpin"] = _maybe_difference(df["vpin"])
    return df.dropna()


# ── VAR(1) estimation ─────────────────────────────────────────────────────────

def fit_var(data: pd.DataFrame, maxlags: int = 1) -> tuple:
    """Fit VAR(maxlags) model.

    Returns (fitted VARResults, coefficient matrix A of shape (k, k)).
    For VAR(1) the companion matrix is A itself.
    """
    if len(data) < max(10, maxlags + 2):
        k = data.shape[1]
        return None, np.zeros((k, k))

    try:
        result = VAR(data).fit(maxlags=maxlags, ic=None)
        A = result.coefs[0]  # (k, k) for VAR(1)
        return result, A
    except Exception:
        k = data.shape[1]
        return None, np.zeros((k, k))


# ── Eigenvalue regime ─────────────────────────────────────────────────────────

def eigenvalue_regime(A: np.ndarray) -> float:
    """Largest absolute eigenvalue of the VAR companion matrix.

    Values close to 1 indicate a near-unit-root (explosive) regime.
    Values well below 1 indicate a stationary (mean-reverting) regime.
    """
    if A is None or A.size == 0:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def is_stable_regime(A: np.ndarray, threshold: float = 0.95) -> bool:
    """True when the VAR system is stationary and safe to trade."""
    return eigenvalue_regime(A) < threshold


# ── Rolling eigenvalue series (for dashboard / research) ─────────────────────

def rolling_eigenvalue(
    returns: np.ndarray,
    vpin: np.ndarray,
    window: int = 60,
    step: int = 5,
) -> pd.Series:
    """Compute max |eigenvalue| over a rolling VAR(1) window."""
    n = min(len(returns), len(vpin))
    eigs: list[float] = []
    idx: list[int] = []

    for end in range(window, n, step):
        df = prepare_var_data(returns[:end], vpin[:end], window)
        _, A = fit_var(df)
        eigs.append(eigenvalue_regime(A))
        idx.append(end)

    return pd.Series(eigs, index=idx)
