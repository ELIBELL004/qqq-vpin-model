"""Alpaca paper trading connector."""

from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)


class AlpacaBroker:
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        from alpaca.trading.client import TradingClient
        self._client = TradingClient(api_key, secret_key, paper=paper)

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account(self) -> dict:
        acct = self._client.get_account()
        return {
            "equity": float(acct.equity),
            "buying_power": float(acct.buying_power),
            "cash": float(acct.cash),
        }

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_position(self, symbol: str) -> Optional[dict]:
        try:
            pos = self._client.get_open_position(symbol)
            return {
                "qty": float(pos.qty),
                "avg_entry": float(pos.avg_entry_price),
                "market_value": float(pos.market_value),
                "unrealized_pl": float(pos.unrealized_pl),
                "unrealized_plpc": float(pos.unrealized_plpc),
            }
        except Exception:
            return None

    def get_all_positions(self) -> list[dict]:
        return [
            {
                "symbol": p.symbol,
                "qty": float(p.qty),
                "market_value": float(p.market_value),
                "unrealized_pl": float(p.unrealized_pl),
            }
            for p in self._client.get_all_positions()
        ]

    # ── Orders ────────────────────────────────────────────────────────────────

    def market_order(self, symbol: str, qty: float, side: str) -> dict:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        req = MarketOrderRequest(
            symbol=symbol,
            qty=abs(qty),
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
        order = self._client.submit_order(req)
        log.info("Submitted %s %g %s — id=%s status=%s", side, qty, symbol, order.id, order.status)
        return {"id": str(order.id), "status": str(order.status)}

    def close_position(self, symbol: str) -> Optional[dict]:
        try:
            result = self._client.close_position(symbol)
            return {"id": str(result.id), "status": "closing"}
        except Exception as exc:
            log.warning("close_position(%s) failed: %s", symbol, exc)
            return None

    def cancel_all_orders(self) -> None:
        self._client.cancel_orders()

    # ── Rebalance helper ──────────────────────────────────────────────────────

    def rebalance_to_target(
        self,
        symbol: str,
        target_qty: int,
        current_qty: float = 0.0,
        min_change: int = 1,
    ) -> Optional[dict]:
        """Issue a single order to move from current_qty to target_qty."""
        delta = target_qty - int(current_qty)
        if abs(delta) < min_change:
            return None
        side = "buy" if delta > 0 else "sell"
        return self.market_order(symbol, abs(delta), side)
