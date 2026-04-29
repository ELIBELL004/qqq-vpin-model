"""Stage 1 — Volume bars + VPIN via Bulk Volume Classification."""

import numpy as np
import pandas as pd
from scipy.stats import norm


# ── Intraday path: build volume-synchronized bars ─────────────────────────────

def build_volume_bars(df: pd.DataFrame, bucket_size: int) -> pd.DataFrame:
    """Aggregate tick/bar data into fixed-volume bars.

    df must contain 'close' and 'volume' columns.
    Returns a DataFrame with columns: open_price, close_price, dp, volume.
    """
    bars: list[dict] = []
    cum_vol = 0.0
    prices: list[float] = []

    for _, row in df.iterrows():
        cum_vol += float(row["volume"])
        prices.append(float(row["close"]))
        if cum_vol >= bucket_size:
            bars.append({
                "open_price": prices[0],
                "close_price": prices[-1],
                "dp": prices[-1] - prices[0],
                "volume": cum_vol,
            })
            cum_vol = 0.0
            prices = []

    return pd.DataFrame(bars)


# ── Core BVC + VPIN ──────────────────────────────────────────────────────────

def _buy_fraction(dp: np.ndarray, sigma_dp: float) -> np.ndarray:
    """Bulk Volume Classification: P(buy) = Φ(ΔP / σ_ΔP)."""
    return norm.cdf(dp / (sigma_dp + 1e-12))


def compute_vpin_from_bars(bars: pd.DataFrame, n_buckets: int = 50) -> pd.Series:
    """VPIN from pre-built volume bars.

    VPIN_t = (1/n) Σ |V_buy_i - V_sell_i| / V_bucket  over last n bars.
    """
    dp = bars["dp"].values
    sigma_dp = float(np.std(dp)) if np.std(dp) > 0 else 1e-6

    buy_frac = _buy_fraction(dp, sigma_dp)
    v_bucket = bars["volume"].values
    oi = np.abs(2 * buy_frac - 1)  # normalised |V_buy - V_sell| / V

    return pd.Series(oi).rolling(n_buckets, min_periods=max(5, n_buckets // 5)).mean()


# ── Daily OHLCV path (default for EOD data) ──────────────────────────────────

def compute_vpin(df: pd.DataFrame, n_buckets: int = 50) -> pd.Series:
    """Compute daily VPIN using BVC on close-to-close returns.

    Each trading day is treated as one volume bucket.  Works directly on
    standard OHLCV DataFrames returned by the data feed.

    Returns a Series aligned to df.index.
    """
    dp = df["close"].diff().values
    rolling_sigma = (
        pd.Series(dp)
        .rolling(n_buckets, min_periods=max(5, n_buckets // 5))
        .std()
        .values
    )

    buy_frac = _buy_fraction(dp, 1.0)  # recomputed per-bar below
    # Per-bar sigma for BVC
    buy_frac = np.where(
        rolling_sigma > 1e-12,
        norm.cdf(dp / (rolling_sigma + 1e-12)),
        0.5,
    )

    oi = np.abs(2 * buy_frac - 1)  # in [0, 1]

    return pd.Series(
        oi,
        index=df.index,
    ).rolling(n_buckets, min_periods=max(5, n_buckets // 5)).mean()
