"""Live data layer — Yahoo Finance primary, Alpaca fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

_REQUIRED_COLS = ["open", "high", "low", "close", "volume"]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.lower() for c in df.columns]
    return df[_REQUIRED_COLS].dropna()


# ── Yahoo Finance ─────────────────────────────────────────────────────────────

def fetch_ohlcv(
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch daily (or intraday) OHLCV from Yahoo Finance."""
    df = yf.Ticker(symbol).history(period=period, interval=interval)
    return _normalise(df)


def fetch_intraday(
    symbol: str,
    days_back: int = 5,
    interval: str = "1m",
) -> pd.DataFrame:
    """Fetch intraday bars from Yahoo Finance (max 60 days, 1 m resolution)."""
    end = datetime.now()
    start = end - timedelta(days=days_back)
    df = yf.Ticker(symbol).history(start=start, end=end, interval=interval)
    return _normalise(df)


# ── Alpaca fallback ───────────────────────────────────────────────────────────

def fetch_alpaca(
    symbol: str,
    api_key: str,
    secret_key: str,
    start: str,
    end: str,
    timeframe: str = "1Day",
) -> Optional[pd.DataFrame]:
    """Fetch bars from Alpaca Data API v2."""
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, "Minute"),  # type: ignore[arg-type]
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }
        client = StockHistoricalDataClient(api_key, secret_key)
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf_map.get(timeframe, TimeFrame.Day),
            start=start,
            end=end,
        )
        bars = client.get_stock_bars(req)
        df = bars.df
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")
        df.index.name = "timestamp"
        return _normalise(df)
    except Exception as exc:
        log.warning("Alpaca fetch failed: %s", exc)
        return None


# ── Unified entry point ───────────────────────────────────────────────────────

def get_data(
    symbol: str,
    period: str = "1y",
    interval: str = "1d",
    alpaca_key: str = "",
    alpaca_secret: str = "",
) -> pd.DataFrame:
    """Return OHLCV DataFrame. Yahoo Finance first; Alpaca if YF returns < 10 rows."""
    df = fetch_ohlcv(symbol, period=period, interval=interval)

    if df is None or len(df) < 10:
        log.warning("Yahoo Finance returned insufficient data — trying Alpaca")
        end_dt = datetime.now().date().isoformat()
        start_dt = (datetime.now().date() - timedelta(days=365)).isoformat()
        fallback = fetch_alpaca(symbol, alpaca_key, alpaca_secret, start_dt, end_dt)
        if fallback is not None and len(fallback) >= 10:
            return fallback

    return df
