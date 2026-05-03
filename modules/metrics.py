"""
Prometheus Metrics for Trading Bot

Tracks:
- Trade lifecycle (opened, closed, rejected)
- Signal generation and confidence distribution
- Cycle timing and performance
- Portfolio metrics (open positions, P&L, equity)
- Filter effectiveness (pass/reject by layer)
"""

from prometheus_client import Counter, Gauge, Histogram, start_http_server
import logging
import threading
from typing import Optional

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# COUNTERS (monotonic - only increase)
# ─────────────────────────────────────────────

# Trade counters
trades_opened = Counter(
    'trades_opened_total',
    'Total trades opened',
    labelnames=['symbol', 'side']
)

trades_closed = Counter(
    'trades_closed_total',
    'Total trades closed',
    labelnames=['symbol', 'reason']  # reason: profit, loss, timeout, stop_loss, take_profit
)

trades_rejected = Counter(
    'trades_rejected_total',
    'Total trades rejected by filters',
    labelnames=['symbol', 'filter']  # filter: correlation, sentiment, news, confidence, ollama
)

# Signal counters
signals_generated = Counter(
    'signals_generated_total',
    'Total signals generated',
    labelnames=['symbol', 'action']  # action: buy, sell, hold
)

signals_rejected = Counter(
    'signals_rejected_total',
    'Total signals rejected at each filter stage',
    labelnames=['symbol', 'filter', 'reason']
)

# Cycle counters
cycles_completed = Counter(
    'cycles_completed_total',
    'Total trading cycles completed'
)

cycles_error = Counter(
    'cycles_error_total',
    'Total cycles with errors'
)

# LLM counters
llm_calls = Counter(
    'llm_calls_total',
    'Total LLM (Ollama) calls',
    labelnames=['model', 'decision']  # decision: approved, rejected, timeout
)

# ─────────────────────────────────────────────
# GAUGES (can go up/down)
# ─────────────────────────────────────────────

# Portfolio status
open_positions = Gauge(
    'open_positions',
    'Number of currently open trades'
)

portfolio_equity = Gauge(
    'portfolio_equity',
    'Total account equity (USD)'
)

daily_pnl = Gauge(
    'daily_pnl',
    'Daily profit/loss (USD)'
)

unrealized_pnl = Gauge(
    'unrealized_pnl',
    'Unrealized P&L from open trades (USD)'
)

max_drawdown_pct = Gauge(
    'max_drawdown_pct',
    'Maximum drawdown percentage'
)

# Performance metrics
win_rate = Gauge(
    'win_rate',
    'Win rate percentage (0-1)'
)

profit_factor = Gauge(
    'profit_factor',
    'Profit factor (gross profit / gross loss)'
)

average_win = Gauge(
    'average_win',
    'Average winning trade (USD)'
)

average_loss = Gauge(
    'average_loss',
    'Average losing trade (USD)'
)

# Cache metrics
cache_hit_rate = Gauge(
    'cache_hit_rate',
    'Cache hit percentage (0-1)',
    labelnames=['cache_type']  # data, symbol, signal
)

# Model metrics
model_accuracy = Gauge(
    'model_accuracy',
    'Current model accuracy'
)

signal_confidence_avg = Gauge(
    'signal_confidence_avg',
    'Average signal confidence (0-1)'
)

# ─────────────────────────────────────────────
# HISTOGRAMS (distribution of values)
# ─────────────────────────────────────────────

# Cycle timing
cycle_duration = Histogram(
    'cycle_duration_seconds',
    'Cycle execution time (seconds)',
    buckets=(0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
)

# Signal confidence distribution
signal_confidence_dist = Histogram(
    'signal_confidence_distribution',
    'Distribution of signal confidence scores',
    buckets=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
)

# Trade P&L distribution
trade_pnl_dist = Histogram(
    'trade_pnl_distribution',
    'Distribution of trade P&L (USD)',
    labelnames=['symbol'],
    buckets=(-100, -50, -20, -10, 0, 10, 20, 50, 100, 200)
)

# Trade duration
trade_duration = Histogram(
    'trade_duration_minutes',
    'How long trades stay open (minutes)',
    buckets=(5, 15, 30, 60, 120, 240, 480, 1440)
)

# ─────────────────────────────────────────────
# METRIC FUNCTIONS
# ─────────────────────────────────────────────

class MetricsCollector:
    """Central metrics collection point."""

    def __init__(self):
        self.lock = threading.Lock()
        self.metrics_enabled = True

    def emit_trade_opened(self, symbol: str, side: str):
        """Record when a trade is opened."""
        if not self.metrics_enabled:
            return
        try:
            trades_opened.labels(symbol=symbol, side=side).inc()
            open_positions.inc()
        except Exception as e:
            log.warning(f"Metrics error (trade_opened): {e}")

    def emit_trade_closed(self, symbol: str, reason: str):
        """Record when a trade is closed."""
        if not self.metrics_enabled:
            return
        try:
            trades_closed.labels(symbol=symbol, reason=reason).inc()
            open_positions.dec()
        except Exception as e:
            log.warning(f"Metrics error (trade_closed): {e}")

    def emit_trade_rejected(self, symbol: str, filter_name: str):
        """Record when a trade is rejected by a filter."""
        if not self.metrics_enabled:
            return
        try:
            trades_rejected.labels(symbol=symbol, filter=filter_name).inc()
        except Exception as e:
            log.warning(f"Metrics error (trade_rejected): {e}")

    def emit_signal_generated(self, symbol: str, action: str):
        """Record a signal generation."""
        if not self.metrics_enabled:
            return
        try:
            signals_generated.labels(symbol=symbol, action=action).inc()
        except Exception as e:
            log.warning(f"Metrics error (signal_generated): {e}")

    def emit_signal_rejected(self, symbol: str, filter_name: str, reason: str):
        """Record a signal rejection."""
        if not self.metrics_enabled:
            return
        try:
            signals_rejected.labels(symbol=symbol, filter=filter_name, reason=reason).inc()
        except Exception as e:
            log.warning(f"Metrics error (signal_rejected): {e}")

    def emit_cycle_duration(self, duration_seconds: float):
        """Record cycle execution time."""
        if not self.metrics_enabled:
            return
        try:
            cycle_duration.observe(duration_seconds)
            cycles_completed.inc()
        except Exception as e:
            log.warning(f"Metrics error (cycle_duration): {e}")

    def emit_cycle_error(self):
        """Record a cycle error."""
        if not self.metrics_enabled:
            return
        try:
            cycles_error.inc()
        except Exception as e:
            log.warning(f"Metrics error (cycle_error): {e}")

    def emit_signal_confidence(self, confidence: float):
        """Record signal confidence for distribution."""
        if not self.metrics_enabled:
            return
        try:
            signal_confidence_dist.observe(max(0.0, min(1.0, confidence)))
        except Exception as e:
            log.warning(f"Metrics error (confidence): {e}")

    def emit_llm_decision(self, model: str, decision: str):
        """Record LLM gate decision."""
        if not self.metrics_enabled:
            return
        try:
            llm_calls.labels(model=model, decision=decision).inc()
        except Exception as e:
            log.warning(f"Metrics error (llm_decision): {e}")

    def set_open_positions(self, count: int):
        """Set current open position count."""
        if not self.metrics_enabled:
            return
        try:
            open_positions.set(count)
        except Exception as e:
            log.warning(f"Metrics error (open_positions): {e}")

    def set_portfolio_equity(self, equity: float):
        """Set portfolio equity."""
        if not self.metrics_enabled:
            return
        try:
            portfolio_equity.set(equity)
        except Exception as e:
            log.warning(f"Metrics error (equity): {e}")

    def set_daily_pnl(self, pnl: float):
        """Set daily P&L."""
        if not self.metrics_enabled:
            return
        try:
            daily_pnl.set(pnl)
        except Exception as e:
            log.warning(f"Metrics error (daily_pnl): {e}")

    def set_win_rate(self, rate: float):
        """Set win rate (0-1)."""
        if not self.metrics_enabled:
            return
        try:
            win_rate.set(max(0.0, min(1.0, rate)))
        except Exception as e:
            log.warning(f"Metrics error (win_rate): {e}")

    def set_model_accuracy(self, accuracy: float):
        """Set model accuracy."""
        if not self.metrics_enabled:
            return
        try:
            model_accuracy.set(max(0.0, min(1.0, accuracy)))
        except Exception as e:
            log.warning(f"Metrics error (accuracy): {e}")

    def set_cache_hit_rate(self, cache_type: str, rate: float):
        """Set cache hit rate."""
        if not self.metrics_enabled:
            return
        try:
            cache_hit_rate.labels(cache_type=cache_type).set(max(0.0, min(1.0, rate)))
        except Exception as e:
            log.warning(f"Metrics error (cache_hit_rate): {e}")

    def record_trade_pnl(self, symbol: str, pnl: float):
        """Record closed trade P&L."""
        if not self.metrics_enabled:
            return
        try:
            trade_pnl_dist.labels(symbol=symbol).observe(pnl)
        except Exception as e:
            log.warning(f"Metrics error (trade_pnl): {e}")

    def record_trade_duration(self, duration_minutes: float):
        """Record how long a trade was open."""
        if not self.metrics_enabled:
            return
        try:
            trade_duration.observe(max(0.0, duration_minutes))
        except Exception as e:
            log.warning(f"Metrics error (trade_duration): {e}")


# Global metrics instance
metrics = MetricsCollector()


def start_metrics_server(port: int = 8000) -> Optional[threading.Thread]:
    """
    Start Prometheus metrics HTTP server on specified port.

    Args:
        port: HTTP server port (default 8000)

    Returns:
        Thread running the server, or None if disabled
    """
    try:
        start_http_server(port)
        log.info(f"✅ Prometheus metrics server started on http://localhost:{port}/metrics")
        return True
    except Exception as e:
        log.warning(f"⚠️ Could not start Prometheus server: {e}")
        log.warning(f"   Metrics collection will continue without HTTP export")
        return False


if __name__ == "__main__":
    # Test metrics
    logging.basicConfig(level=logging.INFO)

    print("Testing metrics collection...")

    # Start server
    start_metrics_server(8000)

    # Emit some test metrics
    metrics.emit_trade_opened("EURUSD", "buy")
    metrics.emit_signal_generated("GBPUSD", "sell")
    metrics.set_portfolio_equity(1000.0)
    metrics.set_open_positions(2)
    metrics.emit_cycle_duration(2.5)
    metrics.emit_signal_confidence(0.75)
    metrics.set_win_rate(0.55)

    print("✅ Metrics emitted")
    print("\nVisit http://localhost:8000/metrics to view")

    import time
    time.sleep(2)
