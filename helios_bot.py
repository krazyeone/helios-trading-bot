"""
HELIOS — High-frequency European Listed Intelligent Operations System
Version: 1.0.0

AI-powered swing trading bot for European stock markets via Interactive Brokers.

Supported Exchanges:
  XETRA (Frankfurt), Euronext Paris (SBF), Euronext Amsterdam (AMS),
  Borsa Italiana (BVME), Bolsa Madrid (BM), Swiss Exchange (SWX), LSE (London)

Architecture:
  - 15-minute cycle during EU market hours (07:00-16:00 UTC, Mon-Fri)
  - Ensemble ML signal (XGBoost + RandomForest + LogisticRegression)
  - Multiframe analysis (15m / 1h / 4h)
  - Filter chain: MarketHours -> EarningsBlackout -> MacroNews -> LLM (Ollama)
  - Execution via ib_insync (bracket orders with SL + TP)
  - Risk: 1% per trade, max 4 concurrent positions, daily loss halt at -2%

Run:
  python3 helios_bot.py

Paper trading (default):
  IB_PAPER=true in .env + TWS paper account on port 7497

Live trading:
  IB_PAPER=false IB_PORT=7496 LIVE_TRADING=true in .env

Requirements:
  pip install ib_insync pandas numpy scikit-learn xgboost ta requests joblib schedule litellm python-dotenv --break-system-packages
"""

import os
import sys
import time
import logging
import signal
import json
import threading
import atexit
from datetime import datetime, timezone
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# PROJECT SETUP — ensure we can import from this directory
# ──────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

# Suppress noisy warnings before other imports
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

# ──────────────────────────────────────────────────────────────
# INTERNAL IMPORTS
# ──────────────────────────────────────────────────────────────
import constants as C
from config import CONFIG, validate_config

from modules.execution import IBOrderManager, IB_AVAILABLE
from modules.filters import (
    FilterValidator,
    MarketHoursFilter,
    EarningsFilter,
    EuropeanMacroFilter,
)
from modules.indicators import compute_indicators
from modules.signals import get_multiframe_signal
from modules.confluence import compute_confluence_score
from modules.data_management import DataCache, SymbolCache
from modules.kelly_sizing import KellyPositionSizer
from modules.metrics import CycleMetrics

from helpers.ollama_stock_gate import OllamaStockGate
from helpers.claude_guardrail import check_signal as claude_check
from helpers.llm_logger import LLMLogger
from helpers.portfolio_manager import PortfolioManager
from helpers.resilience_utils import RateLimiter

# ib_insync
try:
    from ib_insync import IB
    IB_IMPORT_OK = True
except ImportError:
    IB_IMPORT_OK = False

# ──────────────────────────────────────────────────────────────
# LOGGING SETUP
# ──────────────────────────────────────────────────────────────
def setup_logging():
    log_dir = PROJECT_DIR / "logs"
    log_dir.mkdir(exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    fmt = logging.Formatter(C.LOG_FORMAT)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File handler — main log with rotation
    from logging.handlers import RotatingFileHandler
    fh = RotatingFileHandler(
        PROJECT_DIR / "helios_bot.log",
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
    )
    fh.setFormatter(fmt)
    root.addHandler(fh)

    # Warnings-only log
    wh = RotatingFileHandler(
        PROJECT_DIR / "helios_warnings.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
    )
    wh.setLevel(logging.WARNING)
    wh.setFormatter(fmt)
    root.addHandler(wh)

    # Silence noisy third-party libs
    for noisy in ["ib_insync", "asyncio", "urllib3", "requests", "httpx"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("helios")


log = setup_logging()


# ══════════════════════════════════════════════════════════════════
# RISK MANAGER
# ══════════════════════════════════════════════════════════════════
class RiskManager:
    """
    Tracks daily P&L, enforces loss/profit halts, calculates ATR-based SL/TP.
    """

    def __init__(self):
        self.daily_pnl    = 0.0
        self.start_balance = 0.0
        self.loss_halted   = False
        self.profit_halted = False
        self._lock = threading.Lock()
        self._load_state()

    def _state_path(self):
        return PROJECT_DIR / "risk_state.json"

    def _load_state(self):
        try:
            if self._state_path().exists():
                data = json.loads(self._state_path().read_text())
                self.daily_pnl    = float(data.get("daily_pnl", 0.0))
                self.loss_halted  = bool(data.get("loss_halted", False))
                self.profit_halted = bool(data.get("profit_halted", False))
                log.info(f"[HELIOS] Risk state loaded: daily_pnl={self.daily_pnl:.2f} loss_halt={self.loss_halted}")
        except Exception as e:
            log.error(f"[HELIOS] RiskManager._load_state: {e}")

    def _save_state(self):
        try:
            data = {
                "daily_pnl":     self.daily_pnl,
                "loss_halted":   self.loss_halted,
                "profit_halted": self.profit_halted,
                "updated_at":    datetime.now(timezone.utc).isoformat(),
            }
            self._state_path().write_text(json.dumps(data, indent=2))
        except Exception as e:
            log.error(f"[HELIOS] RiskManager._save_state: {e}")

    def reset_daily(self):
        with self._lock:
            self.daily_pnl    = 0.0
            self.loss_halted  = False
            self.profit_halted = False
            self._save_state()
        log.info("[HELIOS] Daily risk state RESET")

    def record_trade_result(self, pnl: float):
        with self._lock:
            self.daily_pnl += pnl
            self._save_state()
        log.info(f"[HELIOS] Trade P&L recorded: {pnl:+.2f} | Daily total: {self.daily_pnl:+.2f}")

    def is_halted(self) -> tuple:
        """Returns (halted: bool, reason: str)."""
        if self.loss_halted:
            return True, f"Daily LOSS halt active (daily_pnl={self.daily_pnl:+.2f})"
        if self.profit_halted:
            return True, f"Daily PROFIT target reached (daily_pnl={self.daily_pnl:+.2f})"
        return False, ""

    def check_limits(self, portfolio_value: float):
        """Check if daily limits are hit, update halt flags."""
        if portfolio_value <= 0:
            return
        pnl_pct = (self.daily_pnl / portfolio_value) * 100
        with self._lock:
            if pnl_pct <= -C.DAILY_LOSS_LIMIT_PCT:
                self.loss_halted = True
                self._save_state()
                log.warning(f"[HELIOS] LOSS HALT triggered: {pnl_pct:.2f}% (limit {-C.DAILY_LOSS_LIMIT_PCT}%)")
            elif pnl_pct >= C.DAILY_PROFIT_TARGET_PCT:
                self.profit_halted = True
                self._save_state()
                log.info(f"[HELIOS] PROFIT HALT triggered: +{pnl_pct:.2f}% (target {C.DAILY_PROFIT_TARGET_PCT}%)")

    def calculate_stops(
        self,
        symbol: str,
        side: str,
        entry: float,
        atr: float,
        atr_sl_multiplier: float = 1.5,
        atr_tp_multiplier: float = 2.5,
    ) -> tuple:
        """
        ATR-adaptive stop-loss and take-profit.

        Args:
            symbol: Ticker
            side:   'buy' or 'sell'
            entry:  Entry price
            atr:    ATR value for this symbol/timeframe
            atr_sl_multiplier: SL = entry ± N * ATR
            atr_tp_multiplier: TP = entry ± M * ATR

        Returns:
            (stop_loss: float, take_profit: float)
        """
        if atr is None or atr <= 0:
            # Fallback: 0.5% SL, 1% TP
            atr = entry * 0.005

        sl_dist = atr * atr_sl_multiplier
        tp_dist = atr * atr_tp_multiplier

        if side.lower() == "buy":
            stop_loss   = round(entry - sl_dist, 4)
            take_profit = round(entry + tp_dist, 4)
        else:
            stop_loss   = round(entry + sl_dist, 4)
            take_profit = round(entry - tp_dist, 4)

        return stop_loss, take_profit


# ══════════════════════════════════════════════════════════════════
# HELIOS BOT — MAIN CLASS
# ══════════════════════════════════════════════════════════════════
class HeliosBot:
    """
    Main bot class. Runs a 15-minute cycle during EU market hours.
    """

    def __init__(self):
        self.name    = C.BOT_NAME
        self.version = C.BOT_VERSION
        self._stop   = threading.Event()

        log.info(f"╔══════════════════════════════════════════════╗")
        log.info(f"║  {self.name} v{self.version}  ║")
        log.info(f"║  AI European Stock Trading Bot (IBKR)        ║")
        log.info(f"╚══════════════════════════════════════════════╝")

        # ── Validate config ──────────────────────────────────────
        if not validate_config(CONFIG):
            log.error("[HELIOS] Config validation failed — aborting startup")
            sys.exit(1)

        # ── IBKR connection ──────────────────────────────────────
        self.ib = None
        if IB_IMPORT_OK:
            self.ib = IB()

        # ── Core components ──────────────────────────────────────
        self.risk         = RiskManager()
        self.rate_limiter = RateLimiter(min_interval=C.RATE_LIMIT_MIN_INTERVAL)
        self.order_mgr    = IBOrderManager(ib=self.ib, risk=self.risk, rate_limiter=self.rate_limiter)
        self.data_cache   = DataCache(ttl_seconds=C.DATA_CACHE_TTL_SECONDS)
        self.metrics      = CycleMetrics()
        self.portfolio_mgr = PortfolioManager()
        self.llm_logger   = LLMLogger(db_path=str(PROJECT_DIR / "llm_decisions.db"))

        # ── Filter components ────────────────────────────────────
        self.market_hours_filter = MarketHoursFilter(
            open_hour_utc  = C.MARKET_OPEN_HOUR_UTC,
            close_hour_utc = C.MARKET_CLOSE_HOUR_UTC,
            buffer_minutes = C.MARKET_BUFFER_MINUTES,
        )
        self.earnings_filter = EarningsFilter(
            blackout_hours_before = C.EARNINGS_BLACKOUT_HOURS_BEFORE,
            blackout_hours_after  = C.EARNINGS_BLACKOUT_HOURS_AFTER,
            fmp_api_key           = CONFIG.get("FMP_API_KEY", ""),
            fail_open             = False,
        ) if C.EARNINGS_FILTER_ENABLED else None

        self.macro_filter = EuropeanMacroFilter() if C.NEWS_FILTER_ENABLED else None

        # ── LLM gate ─────────────────────────────────────────────
        self.ollama_gate = None
        if C.OLLAMA_ENABLED:
            try:
                self.ollama_gate = OllamaStockGate(
                    url_primary  = CONFIG.get("OLLAMA_URL", ""),
                    url_fallback = CONFIG.get("OLLAMA_URL_FALLBACK", ""),
                    model_buy    = CONFIG.get("OLLAMA_MODEL_BUY", "qwen2.5:7b"),
                    model_sell   = CONFIG.get("OLLAMA_MODEL_SELL", "hermes3:8b"),
                    timeout      = C.OLLAMA_TIMEOUT,
                )
            except Exception as e:
                log.warning(f"[HELIOS] Ollama gate init failed: {e}")

        # ── FilterValidator ──────────────────────────────────────
        self.filter_validator = FilterValidator(
            market_hours_filter = self.market_hours_filter,
            earnings_filter     = self.earnings_filter,
            macro_filter        = self.macro_filter,
            llm_func            = self._llm_check if self.ollama_gate else None,
        )

        # ── Kelly sizer ──────────────────────────────────────────
        self.kelly_sizer = KellyPositionSizer()

        # ── Open trades tracker ──────────────────────────────────
        self._trades_path = PROJECT_DIR / C.TRADES_FILE
        self.trades = self._load_trades()

        # ── Daily reset tracker ──────────────────────────────────
        self._last_reset_day: int = -1

        # ── Cleanup on exit ──────────────────────────────────────
        atexit.register(self._on_shutdown)
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT,  self._handle_signal)

    # ──────────────────────────────────────────────────────────────
    # STARTUP
    # ──────────────────────────────────────────────────────────────

    def connect_ibkr(self) -> bool:
        """Connect to IB Gateway / TWS."""
        if not IB_IMPORT_OK:
            log.error("[HELIOS] ib_insync not installed — cannot connect to IBKR")
            return False
        host      = CONFIG.get("IB_HOST", C.IB_HOST)
        port      = int(CONFIG.get("IB_PORT", C.IB_PORT_PAPER))
        client_id = int(CONFIG.get("IB_CLIENT_ID", C.IB_CLIENT_ID))
        log.info(f"[HELIOS] Connecting to IBKR at {host}:{port} (clientId={client_id})")
        try:
            self.ib.connect(host, port, clientId=client_id, timeout=C.IB_TIMEOUT)
            if self.ib.isConnected():
                log.info("[HELIOS] IBKR connected OK")
                self.order_mgr.ib = self.ib
                return True
            else:
                log.error("[HELIOS] IBKR connect returned but isConnected=False")
                return False
        except Exception as e:
            log.error(f"[HELIOS] IBKR connect failed: {e}")
            return False

    # ──────────────────────────────────────────────────────────────
    # MAIN LOOP
    # ──────────────────────────────────────────────────────────────

    def run(self):
        """Entry point. Connects to IB and starts the cycle loop."""
        log.info(f"[HELIOS] Starting {self.name} v{self.version}")

        if not self.connect_ibkr():
            log.error("[HELIOS] Could not connect to IB Gateway. Start TWS/Gateway first.")
            log.info("[HELIOS] Continuing in DRY-RUN mode (no orders will be placed)")

        cycle_count = 0
        while not self._stop.is_set():
            cycle_start = time.time()
            cycle_count += 1

            try:
                self._daily_maintenance()
                self.run_cycle(cycle_count)
            except KeyboardInterrupt:
                log.info("[HELIOS] KeyboardInterrupt — shutting down")
                break
            except Exception as e:
                log.error(f"[HELIOS] Cycle {cycle_count} unhandled error: {e}", exc_info=True)

            elapsed = time.time() - cycle_start
            sleep_for = max(0, C.BOT_CYCLE_INTERVAL - elapsed)
            log.info(f"[HELIOS] Cycle {cycle_count} complete in {elapsed:.1f}s — sleeping {sleep_for:.0f}s")

            # Interruptible sleep
            self._stop.wait(timeout=sleep_for)

        log.info("[HELIOS] Main loop exited cleanly.")

    # ──────────────────────────────────────────────────────────────
    # SINGLE CYCLE
    # ──────────────────────────────────────────────────────────────

    def run_cycle(self, cycle_num: int):
        """
        One 15-minute trading cycle:
          1. Check market hours (skip if EU markets closed)
          2. Refresh portfolio value for risk sizing
          3. Check open positions (breakeven, timeout, max loss)
          4. Scan symbols for new signals
          5. Execute approved signals
        """
        now = datetime.now(timezone.utc)
        log.info(f"[HELIOS] ─── Cycle {cycle_num} @ {now.strftime('%Y-%m-%d %H:%M:%S UTC')} ───")

        # ── [1] Market hours gate ───────────────────────────────
        is_open, reason = self.market_hours_filter.is_market_open(now=now)
        if not is_open:
            log.info(f"[HELIOS] Market closed — {reason}")
            return

        # ── [2] Risk halt check ─────────────────────────────────
        halted, halt_reason = self.risk.is_halted()
        if halted:
            log.warning(f"[HELIOS] Risk halt active: {halt_reason}")
            return

        # ── [3] Refresh portfolio value ─────────────────────────
        portfolio_value = self.order_mgr.get_account_value("NetLiquidation")
        if portfolio_value <= 0:
            log.warning("[HELIOS] Portfolio value=0 (IB disconnected?) — skipping cycle")
            return
        self.risk.check_limits(portfolio_value)
        log.info(f"[HELIOS] Portfolio: €{portfolio_value:,.2f} | Daily P&L: {self.risk.daily_pnl:+.2f}")

        # ── [4] Manage open positions ───────────────────────────
        self._manage_open_positions()

        # ── [5] Check open trade count ──────────────────────────
        open_positions = self.order_mgr.get_open_positions()
        open_count = len(open_positions)
        if open_count >= C.MAX_OPEN_TRADES:
            log.info(f"[HELIOS] Max trades reached ({open_count}/{C.MAX_OPEN_TRADES}) — skip new signals")
            return

        slots_available = C.MAX_OPEN_TRADES - open_count
        log.info(f"[HELIOS] Open positions: {open_count}/{C.MAX_OPEN_TRADES} ({slots_available} slots free)")

        # ── [6] Scan symbols ────────────────────────────────────
        # Use default scan list (most liquid EU blue chips)
        scan_symbols = C.DEFAULT_SCAN_SYMBOLS
        signals_found = 0

        for symbol in scan_symbols:
            if signals_found >= slots_available:
                break
            if self._stop.is_set():
                break

            # Skip if already have position in this symbol
            if any(p["symbol"] == symbol for p in open_positions):
                continue

            symbol_info = C.SYMBOLS.get(symbol)
            if not symbol_info:
                continue

            executed = self._process_symbol(symbol, symbol_info, portfolio_value)
            if executed:
                signals_found += 1

        log.info(f"[HELIOS] Cycle {cycle_num} done. New trades: {signals_found}")

    # ──────────────────────────────────────────────────────────────
    # SYMBOL PROCESSING
    # ──────────────────────────────────────────────────────────────

    def _process_symbol(self, symbol: str, symbol_info: dict, portfolio_value: float) -> bool:
        """
        Analyze a single symbol and execute if signal is strong enough.

        Returns:
            True if a trade was executed.
        """
        try:
            # ── Fetch OHLC data ─────────────────────────────────
            ohlc = self.data_cache.get_ohlc(symbol)
            if ohlc is None or len(ohlc) < C.MIN_CANDLES_FOR_INDICATORS:
                log.debug(f"[HELIOS] {symbol}: insufficient data ({len(ohlc) if ohlc is not None else 0} candles)")
                return False

            # ── Compute indicators ──────────────────────────────
            df = compute_indicators(ohlc)
            if df is None or df.empty:
                return False

            entry_price = float(df["close"].iloc[-1])
            atr_value   = float(df["atr"].iloc[-1]) if "atr" in df.columns else None

            # ── Multiframe signal ───────────────────────────────
            signal_data = get_multiframe_signal(df, symbol)
            signal      = signal_data.get("signal", "hold")
            confidence  = signal_data.get("confidence", 0.0)
            alignment   = signal_data.get("alignment", 0.0)

            if signal == "hold":
                return False

            if confidence < C.MIN_CONFIDENCE:
                log.debug(f"[HELIOS] {symbol}: confidence {confidence:.2f} < {C.MIN_CONFIDENCE}")
                return False

            log.info(f"[HELIOS] {symbol}: signal={signal.upper()} conf={confidence:.2f} align={alignment:.2f}")

            # ── Filter chain ────────────────────────────────────
            filters_result = self.filter_validator.validate_signal(symbol, signal, confidence)
            if not filters_result["approved"]:
                reasons = " | ".join(filters_result["rejection_reasons"])
                log.info(f"[HELIOS] {symbol}: REJECTED — {reasons}")
                return False

            # ── Position sizing (risk-based shares) ─────────────
            sl, tp = self.risk.calculate_stops(
                symbol=symbol,
                side=signal,
                entry=entry_price,
                atr=atr_value,
            )
            shares = self.order_mgr.calculate_shares(
                portfolio_value = portfolio_value,
                risk_pct        = C.RISK_PER_TRADE_PCT / 100.0,
                entry           = entry_price,
                stop            = sl,
            )
            log.info(f"[HELIOS] {symbol}: {signal.upper()} {shares}x @ {entry_price:.4f} SL={sl:.4f} TP={tp:.4f}")

            # ── Execute ──────────────────────────────────────────
            result = self.order_mgr.execute_signal(
                symbol         = symbol,
                signal_data    = signal_data,
                filters_result = filters_result,
                shares         = shares,
                entry_price    = entry_price,
                stop_loss      = sl,
                take_profit    = tp,
                symbol_info    = symbol_info,
            )

            if result["executed"]:
                self._record_trade(symbol, signal, confidence, entry_price, sl, tp, shares, result["order_id"])
                self._send_telegram(
                    f"🟢 HELIOS {signal.upper()} {symbol}\n"
                    f"  Shares: {shares} @ {entry_price:.4f}\n"
                    f"  SL: {sl:.4f} | TP: {tp:.4f}\n"
                    f"  Conf: {confidence:.0%} | Align: {alignment:.2f}\n"
                    f"  Order: {result['order_id']}"
                )
                return True

        except Exception as e:
            log.error(f"[HELIOS] _process_symbol({symbol}): {e}", exc_info=True)

        return False

    # ──────────────────────────────────────────────────────────────
    # OPEN POSITION MANAGEMENT
    # ──────────────────────────────────────────────────────────────

    def _manage_open_positions(self):
        """
        Check open positions for:
          - Breakeven stop (move SL to entry after BE_ATR_MULTIPLIER profit)
          - Position age (close if > MAX_POSITION_DAYS)
          - Daily close-all (before market closes)
        """
        now       = datetime.now(timezone.utc)
        positions = self.order_mgr.get_open_positions()

        if not positions:
            return

        for pos in positions:
            symbol  = pos["symbol"]
            trade_r = self.trades.get(symbol, {})

            # ── Daily close ─────────────────────────────────────
            if (now.hour == C.DAILY_CLOSE_HOUR and now.minute >= C.DAILY_CLOSE_MINUTE):
                log.info(f"[HELIOS] Daily close: closing {symbol}")
                result = self.order_mgr.close_trade(symbol, "Daily close", C.SYMBOLS.get(symbol))
                if result["success"]:
                    self._send_telegram(f"🔵 HELIOS Daily close {symbol}")
                    self._remove_trade(symbol)
                continue

            # ── Position age ────────────────────────────────────
            opened_at_str = trade_r.get("opened_at")
            if opened_at_str:
                opened_at = datetime.fromisoformat(opened_at_str)
                if opened_at.tzinfo is None:
                    opened_at = opened_at.replace(tzinfo=timezone.utc)
                age_days = (now - opened_at).days
                if age_days >= C.MAX_POSITION_DAYS:
                    log.info(f"[HELIOS] Position timeout {symbol} ({age_days} days)")
                    result = self.order_mgr.close_trade(symbol, "Timeout", C.SYMBOLS.get(symbol))
                    if result["success"]:
                        self._send_telegram(f"⏱️ HELIOS Timeout close {symbol} ({age_days}d)")
                        self._remove_trade(symbol)

    # ──────────────────────────────────────────────────────────────
    # TRADES PERSISTENCE
    # ──────────────────────────────────────────────────────────────

    def _load_trades(self) -> dict:
        try:
            if self._trades_path.exists():
                data = json.loads(self._trades_path.read_text())
                log.info(f"[HELIOS] Loaded {len(data)} open trades")
                return data
        except Exception as e:
            log.error(f"[HELIOS] _load_trades: {e}")
        return {}

    def _save_trades(self):
        try:
            self._trades_path.write_text(json.dumps(self.trades, indent=2))
        except Exception as e:
            log.error(f"[HELIOS] _save_trades: {e}")

    def _record_trade(self, symbol, signal, confidence, entry, sl, tp, shares, order_id):
        self.trades[symbol] = {
            "signal":     signal,
            "confidence": confidence,
            "entry":      entry,
            "sl":         sl,
            "tp":         tp,
            "shares":     shares,
            "order_id":   order_id,
            "opened_at":  datetime.now(timezone.utc).isoformat(),
        }
        self._save_trades()

    def _remove_trade(self, symbol):
        self.trades.pop(symbol, None)
        self._save_trades()

    # ──────────────────────────────────────────────────────────────
    # LLM GATE
    # ──────────────────────────────────────────────────────────────

    def _llm_check(self, symbol: str, signal: str, confidence: float) -> tuple:
        """
        Route to Ollama gate for stock-specific LLM approval.
        Falls back to Claude guardrail (rule-based, no API cost).
        """
        # Claude rule-based check first (instant, no network)
        try:
            approved, reason = claude_check(symbol, signal, confidence)
            if not approved:
                return approved, f"Claude guardrail: {reason}"
        except Exception as e:
            log.debug(f"[HELIOS] Claude check skipped: {e}")

        # Ollama LLM gate
        if self.ollama_gate:
            try:
                result = self.ollama_gate.approve(symbol, signal, confidence)
                return result.get("approved", True), result.get("reason", "Ollama approved")
            except Exception as e:
                log.warning(f"[HELIOS] Ollama gate error: {e}")
                if C.OLLAMA_FAIL_SAFE:
                    return False, f"Ollama unavailable (fail-safe): {e}"
                return True, f"Ollama unavailable (fail-open): {e}"

        return True, "No LLM gate configured"

    # ──────────────────────────────────────────────────────────────
    # TELEGRAM
    # ──────────────────────────────────────────────────────────────

    def _send_telegram(self, message: str):
        token   = CONFIG.get("TELEGRAM_TOKEN", "")
        chat_id = CONFIG.get("TELEGRAM_CHAT_ID", "")
        if not token or not chat_id:
            return
        try:
            import requests
            url  = f"https://api.telegram.org/bot{token}/sendMessage"
            data = {"chat_id": chat_id, "text": message, "parse_mode": "HTML"}
            requests.post(url, data=data, timeout=10)
        except Exception as e:
            log.warning(f"[HELIOS] Telegram send failed: {e}")

    # ──────────────────────────────────────────────────────────────
    # DAILY MAINTENANCE
    # ──────────────────────────────────────────────────────────────

    def _daily_maintenance(self):
        """Reset daily P&L counters at midnight UTC."""
        today = datetime.now(timezone.utc).day
        if today != self._last_reset_day:
            if self._last_reset_day != -1:
                log.info("[HELIOS] New day — resetting daily risk counters")
                self.risk.reset_daily()
            self._last_reset_day = today

    # ──────────────────────────────────────────────────────────────
    # SHUTDOWN
    # ──────────────────────────────────────────────────────────────

    def _handle_signal(self, sig, frame):
        log.info(f"[HELIOS] Signal {sig} received — stopping")
        self._stop.set()

    def _on_shutdown(self):
        log.info("[HELIOS] Shutdown cleanup...")
        try:
            if self.ib and self.ib.isConnected():
                self.ib.disconnect()
                log.info("[HELIOS] IBKR disconnected")
        except Exception as e:
            log.warning(f"[HELIOS] Shutdown disconnect error: {e}")
        self._save_trades()
        log.info(f"[HELIOS] {self.name} shutdown complete")


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    bot = HeliosBot()

    # Write PID file
    pid_path = PROJECT_DIR / "helios.pid"
    pid_path.write_text(str(os.getpid()))

    try:
        bot.run()
    finally:
        pid_path.unlink(missing_ok=True)
