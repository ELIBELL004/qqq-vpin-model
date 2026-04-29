"""QQQ VPIN Model — main entry point.

Usage:
    python run.py                   # live paper trading loop
    python run.py --no-trade        # compute signals only
    python run.py --once            # single iteration then exit
    python run.py --no-dashboard    # suppress HTTP server
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from config import Config
from data.feed import get_data
from model.vpin import compute_vpin
from model.psr import probabilistic_sharpe_ratio, kelly_size
from model.var_system import fit_var, eigenvalue_regime, is_stable_regime, prepare_var_data
from model.ef3m import fit_ef3m

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

STATE_FILE = Path("dashboard/state.json")


# ── Signal computation ────────────────────────────────────────────────────────

def compute_state(cfg: Config) -> dict:
    df = get_data(
        cfg.symbol,
        period="1y",
        interval="1d",
        alpaca_key=cfg.alpaca_api_key,
        alpaca_secret=cfg.alpaca_secret_key,
    )
    if len(df) < 20:
        raise RuntimeError(f"Insufficient data for {cfg.symbol}: {len(df)} rows")

    returns = df["close"].pct_change().dropna().values

    # ── Stage 1: VPIN ────────────────────────────────────────────────────────
    vpin_series = compute_vpin(df, cfg.n_buckets_vpin)
    vpin_vals = vpin_series.dropna().values
    current_vpin = float(vpin_vals[-1]) if len(vpin_vals) else 0.5

    # ── Stage 2: PSR + Kelly ─────────────────────────────────────────────────
    recent_ret = returns[-252:]
    psr = probabilistic_sharpe_ratio(recent_ret, cfg.min_sr_benchmark)
    kelly = kelly_size(recent_ret, cfg.kelly_fraction, cfg.max_position_pct)

    # ── Stage 3: VAR(1) eigenvalue regime ───────────────────────────────────
    var_df = prepare_var_data(returns, vpin_vals, cfg.var_lookback)
    _, A = fit_var(var_df)
    eig = eigenvalue_regime(A)
    stable = is_stable_regime(A, cfg.eigenvalue_threshold)

    # ── Stage 4: EF3M Gaussian mixture ──────────────────────────────────────
    mixture = fit_ef3m(recent_ret, cfg.em_max_iter, cfg.em_tol)

    # ── Signal gate ──────────────────────────────────────────────────────────
    signal = 0.0
    if current_vpin < cfg.vpin_entry_threshold and stable and psr > cfg.psr_min:
        signal = kelly

    return {
        "symbol": cfg.symbol,
        "timestamp": pd.Timestamp.now().isoformat(),
        "vpin": round(current_vpin, 4),
        "psr": round(float(psr), 4),
        "kelly": round(float(kelly), 4),
        "signal": round(float(signal), 4),
        "eigenvalue": round(float(eig), 4),
        "stable_regime": bool(stable),
        "mixture": {
            "p": round(mixture.p, 5),
            "mu1": round(mixture.mu1, 6),
            "mu2": round(mixture.mu2, 6),
            "sigma1": round(mixture.sigma1, 6),
            "sigma2": round(mixture.sigma2, 6),
        },
    }


# ── Dashboard HTTP server ─────────────────────────────────────────────────────

def _serve(port: int) -> None:
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory="dashboard", **kwargs)
        def log_message(self, *_):
            pass

    HTTPServer(("localhost", port), Handler).serve_forever()


# ── Main loop ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="QQQ VPIN Model")
    parser.add_argument("--no-trade", action="store_true", help="Signals only; no orders")
    parser.add_argument("--once", action="store_true", help="Single iteration then exit")
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--symbol", default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.symbol:
        cfg.symbol = args.symbol.upper()

    if not args.no_dashboard:
        threading.Thread(target=_serve, args=(cfg.dashboard_port,), daemon=True).start()
        log.info("Dashboard → http://localhost:%d", cfg.dashboard_port)

    broker = None
    if not args.no_trade and cfg.alpaca_api_key:
        from execution.broker import AlpacaBroker
        broker = AlpacaBroker(cfg.alpaca_api_key, cfg.alpaca_secret_key, paper=True)
        log.info("Alpaca paper trading enabled")

    while True:
        try:
            state = compute_state(cfg)

            if broker:
                acct = broker.get_account()
                pos = broker.get_position(cfg.symbol)
                equity = acct["equity"]
                current_qty = pos["qty"] if pos else 0.0

                # Convert fractional signal → share count (rough QQQ price anchor)
                qqq_price_est = 450.0
                target_qty = int(state["signal"] * equity / qqq_price_est)
                broker.rebalance_to_target(cfg.symbol, target_qty, current_qty)

                state["account"] = acct
                state["position"] = pos

            STATE_FILE.write_text(json.dumps(state, indent=2))
            log.info(
                "VPIN=%.3f  PSR=%.3f  Kelly=%.3f  Eig=%.3f  Signal=%.3f  Regime=%s",
                state["vpin"], state["psr"], state["kelly"],
                state["eigenvalue"], state["signal"],
                "STABLE" if state["stable_regime"] else "UNSTABLE",
            )

            if args.once:
                break

            time.sleep(cfg.loop_interval_sec)

        except KeyboardInterrupt:
            log.info("Shutting down.")
            break
        except Exception as exc:
            log.error("Loop error: %s", exc, exc_info=True)
            if args.once:
                raise
            time.sleep(cfg.loop_interval_sec)


if __name__ == "__main__":
    main()
