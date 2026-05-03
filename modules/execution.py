"""
HELIOS — Trade Execution Module (ib_insync)

Handles opening, closing, and management of stock orders on European exchanges
via Interactive Brokers using the ib_insync library.

Key differences from TradeLocker:
  - Uses Contract objects (Stock with exchange + currency)
  - Orders placed via ib.placeOrder(contract, order)
  - Market data via ib.reqMktData() or ib.reqHistoricalData()
  - Positions via ib.positions()
  - Account info via ib.accountValues()
"""

import logging
import time
from datetime import datetime
from typing import Optional

log = logging.getLogger(__name__)

# ib_insync import — graceful degradation if not installed
try:
    from ib_insync import IB, Stock, MarketOrder, LimitOrder, StopOrder, BracketOrder
    from ib_insync import util as ib_util
    IB_AVAILABLE = True
except ImportError:
    log.warning("[HELIOS] ib_insync not installed — execution in dry-run mode only")
    IB_AVAILABLE = False
    IB = None


def make_stock_contract(symbol: str, exchange: str, currency: str):
    """
    Build an ib_insync Stock contract for a European equity.

    Args:
        symbol:   Ticker (e.g. 'SAP')
        exchange: IBKR exchange code (e.g. 'XETRA', 'SBF', 'LSE')
        currency: Currency code (e.g. 'EUR', 'GBP', 'CHF')

    Returns:
        ib_insync.Stock contract object
    """
    if not IB_AVAILABLE:
        return None
    return Stock(symbol, exchange, currency)


class IBOrderManager:
    """
    Centralized order execution for European stocks via IBKR (ib_insync).

    Manages:
      - Placing bracket orders (entry + SL + TP) in a single request
      - Closing open positions
      - Updating stop-loss / take-profit
      - Querying account balance for risk sizing
    """

    def __init__(self, ib: Optional[object] = None, risk=None, rate_limiter=None):
        """
        Args:
            ib:           Connected ib_insync.IB instance
            risk:         RiskManager instance (provides calculate_stops)
            rate_limiter: RateLimiter instance (optional throttle)
        """
        self.ib = ib
        self.risk = risk
        self.rate_limiter = rate_limiter
        self._open_orders: dict = {}   # symbol -> {"order_id": int, "contract": ...}

    # ────────────────────────────────────────────────────────────
    # CONNECTION HELPERS
    # ────────────────────────────────────────────────────────────

    def is_connected(self) -> bool:
        """Return True if IB gateway is live."""
        if not IB_AVAILABLE or self.ib is None:
            return False
        try:
            return self.ib.isConnected()
        except Exception:
            return False

    def get_account_value(self, field: str = "NetLiquidation", currency: str = "BASE") -> float:
        """
        Fetch an account value field from IB (e.g. 'NetLiquidation', 'AvailableFunds').

        Returns:
            float value, or 0.0 if unavailable
        """
        if not self.is_connected():
            return 0.0
        try:
            vals = self.ib.accountValues()
            for v in vals:
                if v.tag == field and v.currency == currency:
                    return float(v.value)
            # Fallback: find any match on tag regardless of currency
            for v in vals:
                if v.tag == field:
                    return float(v.value)
        except Exception as e:
            log.error(f"[HELIOS] get_account_value({field}) error: {e}")
        return 0.0

    # ────────────────────────────────────────────────────────────
    # TRADE PLACEMENT
    # ────────────────────────────────────────────────────────────

    def place_trade(
        self,
        symbol: str,
        signal: str,
        confidence: float,
        shares: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        symbol_info: Optional[dict] = None,
    ) -> dict:
        """
        Open a new bracket order on IBKR for a European stock.

        A bracket order = 1 parent market order + 1 SL child + 1 TP child.
        ib_insync handles this natively via BracketOrder.

        Args:
            symbol:      Ticker (e.g. 'SAP')
            signal:      'buy' or 'sell'
            confidence:  Confidence score 0-1
            shares:      Number of shares to trade
            entry_price: Expected entry price (for logging; market order fills at market)
            stop_loss:   Stop loss price
            take_profit: Take profit price
            symbol_info: Dict from constants.SYMBOLS[symbol] — exchange, currency

        Returns:
            {"success": bool, "order_id": str|None, "message": str}
        """
        if not self.is_connected():
            log.warning(f"[HELIOS] Cannot place trade {symbol}: IB not connected")
            return {"success": False, "order_id": None, "message": "IB not connected"}

        if shares <= 0:
            return {"success": False, "order_id": None, "message": f"Invalid shares={shares}"}

        if symbol_info is None:
            return {"success": False, "order_id": None, "message": f"No symbol info for {symbol}"}

        try:
            # Build contract
            contract = make_stock_contract(
                symbol,
                symbol_info["exchange"],
                symbol_info["currency"],
            )
            if contract is None:
                return {"success": False, "order_id": None, "message": "ib_insync unavailable"}

            # Qualify contract with IBKR (resolves conid, sets primaryExch)
            self.ib.qualifyContracts(contract)

            action = "BUY" if signal.lower() == "buy" else "SELL"

            # Build bracket order (market entry + SL + TP)
            bracket = self.ib.bracketOrder(
                action=action,
                quantity=shares,
                limitPrice=round(take_profit, 4),  # TP as limit
                stopLossPrice=round(stop_loss, 4),
            )
            # bracket[0] = parent market order
            # bracket[1] = take-profit limit order
            # bracket[2] = stop-loss stop order

            if self.rate_limiter:
                self.rate_limiter.wait(reason=f"Before placing {symbol} trade")

            # Place all three legs
            parent_trade = None
            for order in bracket:
                trade = self.ib.placeOrder(contract, order)
                if order == bracket[0]:
                    parent_trade = trade

            self.ib.sleep(0.5)  # Let IB process the order

            if parent_trade is None:
                return {"success": False, "order_id": None, "message": "bracketOrder failed"}

            order_id = str(parent_trade.order.orderId)
            self._open_orders[symbol] = {
                "order_id": order_id,
                "contract": contract,
                "bracket": bracket,
            }

            log.info(
                f"[HELIOS] ORDER PLACED {action} {shares}x {symbol}@{entry_price:.4f} "
                f"SL={stop_loss:.4f} TP={take_profit:.4f} id={order_id}"
            )
            return {
                "success": True,
                "order_id": order_id,
                "message": f"Bracket order {order_id} placed for {symbol}",
            }

        except Exception as e:
            log.error(f"[HELIOS] place_trade({symbol}) exception: {e}", exc_info=True)
            return {"success": False, "order_id": None, "message": f"Exception: {e}"}

    # ────────────────────────────────────────────────────────────
    # CLOSE POSITION
    # ────────────────────────────────────────────────────────────

    def close_trade(self, symbol: str, exit_reason: str = "Manual close", symbol_info: Optional[dict] = None) -> dict:
        """
        Close an open position by sending a market order in the opposite direction.

        Also cancels any open child orders (SL/TP) for the position.

        Args:
            symbol:      Ticker
            exit_reason: Reason string for logging
            symbol_info: Dict from constants.SYMBOLS[symbol]

        Returns:
            {"success": bool, "message": str}
        """
        if not self.is_connected():
            return {"success": False, "message": "IB not connected"}

        try:
            # Find current open position for this symbol
            positions = self.ib.positions()
            pos = next(
                (p for p in positions if p.contract.symbol == symbol and p.position != 0),
                None,
            )

            if pos is None:
                log.warning(f"[HELIOS] close_trade: no open position for {symbol}")
                return {"success": False, "message": f"No open position for {symbol}"}

            qty   = abs(pos.position)
            # If long (positive qty) → SELL to close; if short → BUY to cover
            action = "SELL" if pos.position > 0 else "BUY"

            contract = pos.contract
            close_order = MarketOrder(action, qty)
            close_order.transmit = True

            if self.rate_limiter:
                self.rate_limiter.wait(reason=f"Before closing {symbol}")

            # Cancel existing child orders (SL/TP) first
            self._cancel_child_orders(symbol)

            trade = self.ib.placeOrder(contract, close_order)
            self.ib.sleep(0.5)

            order_id = str(trade.order.orderId)
            self._open_orders.pop(symbol, None)

            log.info(f"[HELIOS] POSITION CLOSED {action} {qty}x {symbol} — {exit_reason} (id={order_id})")
            return {"success": True, "message": f"Position closed for {symbol}: {exit_reason}"}

        except Exception as e:
            log.error(f"[HELIOS] close_trade({symbol}) exception: {e}", exc_info=True)
            return {"success": False, "message": f"Exception: {e}"}

    # ────────────────────────────────────────────────────────────
    # UPDATE STOPS
    # ────────────────────────────────────────────────────────────

    def update_stops(self, symbol: str, new_sl: float, new_tp: float) -> dict:
        """
        Modify the stop-loss and take-profit of an open bracket order.

        Cancels the old child orders and places new ones with updated prices.

        Args:
            symbol: Ticker
            new_sl: New stop-loss price
            new_tp: New take-profit price

        Returns:
            {"success": bool, "message": str}
        """
        if not self.is_connected():
            return {"success": False, "message": "IB not connected"}

        try:
            order_info = self._open_orders.get(symbol)
            if not order_info:
                log.warning(f"[HELIOS] update_stops: no tracked order for {symbol}")
                return {"success": False, "message": f"No tracked order for {symbol}"}

            contract = order_info["contract"]
            old_bracket = order_info.get("bracket", [])

            # Cancel old child orders (SL and TP are indices 1 and 2)
            for order in old_bracket[1:]:
                try:
                    self.ib.cancelOrder(order)
                except Exception:
                    pass
            self.ib.sleep(0.3)

            # Find position size for new child orders
            positions = self.ib.positions()
            pos = next(
                (p for p in positions if p.contract.symbol == symbol and p.position != 0),
                None,
            )
            if pos is None:
                return {"success": False, "message": f"No open position for {symbol} to update"}

            qty    = abs(pos.position)
            action = "SELL" if pos.position > 0 else "BUY"

            # New stop-loss
            sl_order = StopOrder(action, qty, round(new_sl, 4))
            sl_order.parentId = order_info["order_id"]
            sl_order.transmit = False

            # New take-profit
            tp_order = LimitOrder(action, qty, round(new_tp, 4))
            tp_order.parentId = order_info["order_id"]
            tp_order.transmit = True

            if self.rate_limiter:
                self.rate_limiter.wait(reason=f"Before updating {symbol} stops")

            sl_trade = self.ib.placeOrder(contract, sl_order)
            tp_trade = self.ib.placeOrder(contract, tp_order)
            self.ib.sleep(0.3)

            log.info(f"[HELIOS] STOPS UPDATED {symbol}: SL={new_sl:.4f} TP={new_tp:.4f}")
            return {"success": True, "message": f"Stops updated for {symbol}"}

        except Exception as e:
            log.error(f"[HELIOS] update_stops({symbol}) exception: {e}", exc_info=True)
            return {"success": False, "message": f"Exception: {e}"}

    # ────────────────────────────────────────────────────────────
    # EXECUTE SIGNAL (main entry called from bot cycle)
    # ────────────────────────────────────────────────────────────

    def execute_signal(
        self,
        symbol: str,
        signal_data: dict,
        filters_result: dict,
        shares: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        symbol_info: Optional[dict] = None,
    ) -> dict:
        """
        Execute a trade if signal passes all filters.

        Args:
            symbol:         Ticker
            signal_data:    {"signal": "buy"|"sell", "confidence": float}
            filters_result: {"approved": bool, "rejection_reasons": [...]}
            shares:         Number of shares to buy/sell
            entry_price:    Current market price (used for logging only)
            stop_loss:      Stop-loss price (pre-calculated by RiskManager)
            take_profit:    Take-profit price (pre-calculated by RiskManager)
            symbol_info:    Dict from constants.SYMBOLS[symbol]

        Returns:
            {"executed": bool, "order_id": str|None, "message": str}
        """
        signal     = signal_data.get("signal", "hold").lower()
        confidence = signal_data.get("confidence", 0.0)

        if signal == "hold":
            return {"executed": False, "order_id": None, "message": "Signal HOLD — no action"}

        if not filters_result.get("approved", False):
            reasons = ", ".join(filters_result.get("rejection_reasons", ["unknown"]))
            log.warning(f"[HELIOS] Signal REJECTED for {symbol}: {reasons}")
            return {"executed": False, "order_id": None, "message": f"Rejected: {reasons}"}

        result = self.place_trade(
            symbol=symbol,
            signal=signal,
            confidence=confidence,
            shares=shares,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            symbol_info=symbol_info,
        )

        return {
            "executed": result["success"],
            "order_id": result.get("order_id"),
            "message":  result["message"],
        }

    # ────────────────────────────────────────────────────────────
    # INTERNAL HELPERS
    # ────────────────────────────────────────────────────────────

    def _cancel_child_orders(self, symbol: str):
        """Cancel all open orders for a symbol (used before manual close)."""
        try:
            open_orders = self.ib.openOrders()
            for order in open_orders:
                # Check contract symbol matches
                trades_for_order = [
                    t for t in self.ib.trades()
                    if t.order.orderId == order.orderId
                    and t.contract.symbol == symbol
                ]
                for t in trades_for_order:
                    self.ib.cancelOrder(t.order)
                    log.debug(f"[HELIOS] Cancelled child order {t.order.orderId} for {symbol}")
        except Exception as e:
            log.warning(f"[HELIOS] _cancel_child_orders({symbol}): {e}")

    def get_open_positions(self) -> list:
        """Return list of current IB positions with symbol, qty, avg cost."""
        if not self.is_connected():
            return []
        try:
            return [
                {
                    "symbol": p.contract.symbol,
                    "qty": p.position,
                    "avg_cost": p.avgCost,
                    "exchange": p.contract.exchange,
                    "currency": p.contract.currency,
                }
                for p in self.ib.positions()
                if p.position != 0
            ]
        except Exception as e:
            log.error(f"[HELIOS] get_open_positions: {e}")
            return []

    def calculate_shares(self, portfolio_value: float, risk_pct: float, entry: float, stop: float) -> int:
        """
        Position sizing: risk a fixed % of portfolio on each trade.

        shares = (portfolio * risk_pct) / |entry - stop|

        Args:
            portfolio_value: Total account equity
            risk_pct:        Fraction to risk (e.g. 0.01 for 1%)
            entry:           Entry price
            stop:            Stop-loss price

        Returns:
            Number of whole shares (minimum 1)
        """
        risk_per_share = abs(entry - stop)
        if risk_per_share < 0.0001:
            log.warning(f"[HELIOS] calculate_shares: entry≈stop, defaulting to 1 share")
            return 1
        risk_amount = portfolio_value * risk_pct
        shares = int(risk_amount / risk_per_share)
        return max(1, shares)
