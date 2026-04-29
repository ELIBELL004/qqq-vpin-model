import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # Universe
    symbol: str = "QQQ"

    # Stage 1 — VPIN
    n_buckets_vpin: int = 50          # rolling window (trading days)
    volume_bucket_size: int = 50_000  # shares per intraday volume bar (future use)

    # Stage 2 — PSR / Kelly
    min_sr_benchmark: float = 0.0
    kelly_fraction: float = 0.25
    max_position_pct: float = 0.20    # max |signal| as fraction of equity

    # Stage 3 — VAR regime
    var_lookback: int = 60            # days fed into VAR(1) estimation
    eigenvalue_threshold: float = 0.95

    # Stage 4 — EF3M
    em_max_iter: int = 300
    em_tol: float = 1e-8

    # Alpaca
    alpaca_api_key: str = field(default_factory=lambda: os.getenv("ALPACA_API_KEY", ""))
    alpaca_secret_key: str = field(default_factory=lambda: os.getenv("ALPACA_SECRET_KEY", ""))
    alpaca_base_url: str = "https://paper-api.alpaca.markets"

    # Runtime
    dashboard_port: int = 8080
    loop_interval_sec: int = 60

    # Signal gate thresholds
    vpin_entry_threshold: float = 0.50   # enter when VPIN < this
    psr_min: float = 0.80                # enter when PSR > this
