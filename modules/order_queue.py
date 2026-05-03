"""
Order Queue Module - Session-Aware Async Order Placement
Reduces cycle time from 1.5-2.5s to <1s by decoupling placement from confirmation

Architecture:
- Step 1 (fast): Queue order, return immediately (~<100ms)
- Step 2 (background): Async thread confirms placement + retry logic
- Session-aware: Async during 06:00-22:00 UTC, sync outside trading hours

Thread Safety:
- Queue protected by threading.Lock
- Background worker thread checks queue every 50ms
- Retry logic fully isolated in background to prevent main cycle blocking
"""

import logging
import time
import threading
import queue
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Callable, Optional, Dict

log = logging.getLogger(__name__)


@dataclass
class OrderRequest:
    """Represents a queued order for async processing"""
    symbol: str
    side: str
    lot: float
    sl: float
    tp: float
    timestamp: float
    retry_count: int = 0
    max_retries: int = 3


class OrderQueue:
    """
    Async order queue with background confirmation thread.

    Usage:
        oq = OrderQueue(tl, rate_limiter, send_telegram)
        oq.start()

        # In main trading loop (fast):
        oq.queue_order(symbol, side, lot, sl, tp)  # Returns immediately

        oq.stop()
    """

    def __init__(self, tl, rate_limiter, send_telegram_func, config: Dict):
        """
        Args:
            ib: IBKR ib_insync IB instance
            rate_limiter: Rate limiter for API calls
            send_telegram_func: Function to send Telegram notifications
            config: CONFIG dict with SYMBOLS, LIVE mode, etc.
        """
        self.tl = tl
        self.rate_limiter = rate_limiter
        self.send_telegram = send_telegram_func
        self.config = config

        self.queue = queue.Queue()  # Thread-safe queue
        self.pending_orders = {}    # {symbol: OrderRequest} - tracks what's in flight
        self.lock = threading.Lock()

        self.worker_thread = None
        self.running = False
        self.cycle_time_warnings = {}  # {symbol: last_warning_time}
        self.last_heartbeat = time.time()  # Updated every worker loop iteration

    def start(self):
        """Start background order confirmation thread"""
        if self.running:
            return

        self.running = True
        self.worker_thread = threading.Thread(
            target=self._worker_loop,
            name="OrderQueueWorker",
            daemon=False
        )
        self.worker_thread.start()
        log.info("📦 OrderQueue: Background worker started")

    def stop(self):
        """Stop background worker thread gracefully"""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
        log.info("📦 OrderQueue: Background worker stopped")

    def is_trading_open(self) -> bool:
        """Check if market is currently open (06:00-22:00 UTC, Mon-Fri)"""
        now_utc = datetime.now(timezone.utc)
        weekday = now_utc.weekday()  # 0=Mon, 5=Sat, 6=Sun
        hour = now_utc.hour

        if weekday in [5, 6]:  # Weekend
            return False
        return 6 <= hour < 22

    def queue_order(self, symbol: str, side: str, lot: float, sl: float, tp: float) -> bool:
        """
        Queue an order for async placement. Returns immediately.

        During trading hours (06:00-22:00 UTC): async queue (~<100ms return)
        Outside trading hours: sync placement (validation check)

        Returns: True if queued/placed, False if blocked
        """
        is_trading = self.is_trading_open()

        # Check if already processing this symbol
        with self.lock:
            if symbol in self.pending_orders:
                log.warning(f"Order blocked for {symbol}: already processing previous order")
                self.send_telegram(f"⚠️ {symbol}: Previous order still processing")
                return False

        # Paper trading (instant return)
        if not self.config.get("LIVE", False):
            log.info(f"[PAPER] {side.upper()} {lot} {symbol} | SL={sl} | TP={tp}")
            return True

        # Create order request
        order = OrderRequest(
            symbol=symbol,
            side=side,
            lot=lot,
            sl=sl,
            tp=tp,
            timestamp=time.time(),
            max_retries=3
        )

        if is_trading:
            # ASYNC: During trading hours, queue immediately and return
            with self.lock:
                self.pending_orders[symbol] = order
            self.queue.put(order)
            log.debug(f"📤 Order queued for {symbol} (async, trading hours)")
            return True
        else:
            # SYNC: Outside trading hours, place synchronously
            log.debug(f"📤 Order placed immediately for {symbol} (sync, market closed)")
            return self._place_order_sync(order)

    def _place_order_sync(self, order: OrderRequest) -> bool:
        """Synchronous order placement (used outside trading hours)"""
        try:
            self.rate_limiter.wait(f"before place_order {order.symbol}")
            self.tl.create_order(
                instrument_id    = self.config["SYMBOLS"][order.symbol],
                side             = order.side,
                type_            = "market",
                quantity         = order.lot,
                stop_loss        = order.sl,
                stop_loss_type   = "absolute",
                take_profit      = order.tp,
                take_profit_type = "absolute"
            )
            log.info(f"✅ Order placed: {order.side.upper()} {order.lot} {order.symbol}")
            return True
        except Exception as e:
            log.error(f"❌ Order placement failed for {order.symbol}: {e}")
            self.send_telegram(f"❌ Order FAILED for {order.symbol}: {e}")
            return False

    def is_alive(self) -> bool:
        """Return True if worker thread is healthy (heartbeat <60s ago)."""
        return (
            self.worker_thread is not None
            and self.worker_thread.is_alive()
            and (time.time() - self.last_heartbeat) < 60
        )

    def _worker_loop(self):
        """Background worker: process queued orders with retry logic"""
        log.debug("🔄 OrderQueue worker started")

        while self.running:
            try:
                self.last_heartbeat = time.time()  # Heartbeat every iteration

                # Non-blocking get with timeout
                order = self.queue.get(timeout=0.05)

                # Place order with retry logic
                success = self._attempt_placement(order)

                # Clear from pending tracking
                with self.lock:
                    self.pending_orders.pop(order.symbol, None)

                if success:
                    log.info(f"✅ Order confirmed: {order.side.upper()} {order.lot} {order.symbol}")
                else:
                    if order.retry_count == 0:
                        # Aborted immediately (e.g. stale SL/TP price) — next cycle will retry
                        self.send_telegram(
                            f"⚠️ Order skipped (price moved): {order.symbol} — next cycle will retry"
                        )
                    else:
                        log.error(f"❌ Order failed after {order.retry_count} retries: {order.symbol}")
                        self.send_telegram(
                            f"❌ Order FAILED ({order.retry_count} retries): {order.symbol}"
                        )

            except queue.Empty:
                self.last_heartbeat = time.time()  # Still alive, just idle
                time.sleep(0.01)
            except Exception as e:
                log.error(f"OrderQueue worker error: {e}")
                time.sleep(0.1)

    def _attempt_placement(self, order: OrderRequest) -> bool:
        """
        Attempt to place order with retry logic.
        Returns True if successful, False if exhausted retries.
        """
        while order.retry_count < order.max_retries:
            try:
                # Enforce rate limiting
                self.rate_limiter.wait(f"before place_order {order.symbol}")

                # Place order
                result = self.tl.create_order(
                    instrument_id    = self.config["SYMBOLS"][order.symbol],
                    side             = order.side,
                    type_            = "market",
                    quantity         = order.lot,
                    stop_loss        = order.sl,
                    stop_loss_type   = "absolute",
                    take_profit      = order.tp,
                    take_profit_type = "absolute"
                )

                log.debug(f"Order API result for {order.symbol}: {result}")
                return True  # Success

            except Exception as e:
                err_str = str(e).lower()
                # Price-validity errors mean the SL/TP is stale (price moved).
                # Retrying with the same values will always fail — bail immediately.
                if "price" in err_str and ("not valid" in err_str or "invalid" in err_str):
                    log.error(
                        f"❌ Order aborted (stale SL/TP price) for {order.symbol}: {e}"
                    )
                    return False

                order.retry_count += 1
                log.warning(
                    f"Order retry {order.retry_count}/{order.max_retries} for {order.symbol}: {e}"
                )

                if order.retry_count < order.max_retries:
                    # Exponential backoff: 0.2s, 0.4s, 0.8s
                    backoff = 0.2 * (2 ** (order.retry_count - 1))
                    time.sleep(backoff)
                else:
                    # All retries exhausted
                    return False

        return False

    def get_pending_count(self) -> int:
        """Return number of orders currently being processed"""
        with self.lock:
            return len(self.pending_orders)

    def get_queue_size(self) -> int:
        """Return number of orders in queue"""
        return self.queue.qsize()
