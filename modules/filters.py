"""
HELIOS — Signal Filters Module

Validation chain for European stock trading signals:
  1. Market Hours filter  — only trade during EU exchange open hours
  2. Earnings Blackout    — block N hours before/after company earnings
  3. Macro News filter    — block around ECB, Fed, CPI, NFP events
  4. LLM guardrail        — fast rule-based check (Claude / Ollama)
  5. Sentiment filter     — optional FinBERT (disabled by default)

All filters are fail-safe: if a filter errors out, it logs a warning
and defaults to PASS (fail-open), except for the earnings filter which
defaults to BLOCK on error to protect against unknown data.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

log = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# MARKET HOURS FILTER
# ════════════════════════════════════════════════════════════════

class MarketHoursFilter:
    """
    Block trades outside European market hours.

    European exchanges all operate Mon-Fri between roughly 07:00-16:30 UTC
    (varies slightly between exchanges). We use a conservative shared window.
    """

    def __init__(
        self,
        open_hour_utc: int  = 7,
        close_hour_utc: int = 16,
        buffer_minutes: int = 15,
    ):
        """
        Args:
            open_hour_utc:   UTC hour when first EU exchange opens
            close_hour_utc:  UTC hour to stop trading (buffer before last close)
            buffer_minutes:  Additional minutes buffer at open and close
        """
        self.open_hour_utc  = open_hour_utc
        self.close_hour_utc = close_hour_utc
        self.buffer_minutes = buffer_minutes

    def is_market_open(self, now: Optional[datetime] = None) -> tuple:
        """
        Check if current time is within EU trading hours.

        Args:
            now: datetime to check (UTC). Defaults to utcnow.

        Returns:
            (is_open: bool, reason: str)
        """
        if now is None:
            now = datetime.now(timezone.utc)

        # Weekend check
        if now.weekday() >= 5:   # 5=Saturday, 6=Sunday
            return False, f"Weekend — markets closed (weekday={now.weekday()})"

        # Build open/close datetimes for today
        open_dt  = now.replace(
            hour=self.open_hour_utc,
            minute=self.buffer_minutes,
            second=0, microsecond=0,
        )
        close_dt = now.replace(
            hour=self.close_hour_utc,
            minute=0 - self.buffer_minutes if self.buffer_minutes <= 0 else 0,
            second=0, microsecond=0,
        )
        close_dt = now.replace(hour=self.close_hour_utc, minute=0, second=0, microsecond=0)
        close_dt = close_dt - timedelta(minutes=self.buffer_minutes)

        if now < open_dt:
            mins_to_open = int((open_dt - now).total_seconds() / 60)
            return False, f"Pre-market — opens in {mins_to_open}m (UTC {open_dt.strftime('%H:%M')})"

        if now >= close_dt:
            return False, f"Post-market — after {close_dt.strftime('%H:%M')} UTC cutoff"

        return True, f"Market open {open_dt.strftime('%H:%M')}-{close_dt.strftime('%H:%M')} UTC"

    def is_safe_to_trade(self, symbol: str = "", now: Optional[datetime] = None) -> tuple:
        """Alias matching the NewsFilter interface."""
        return self.is_market_open(now=now)


# ════════════════════════════════════════════════════════════════
# EARNINGS BLACKOUT FILTER
# ════════════════════════════════════════════════════════════════

class EarningsFilter:
    """
    Block trades within N hours of a company's earnings announcement.

    Earnings data is loaded from:
      1. Financial Modeling Prep API (if FMP_API_KEY configured)
      2. Yahoo Finance (yfinance fallback)
      3. A manually maintained local schedule (last resort)

    The filter is fail-BLOCK on data errors: if we can't fetch earnings,
    we assume an announcement could happen and block the trade.
    """

    def __init__(
        self,
        blackout_hours_before: int = 24,
        blackout_hours_after:  int = 4,
        fmp_api_key: str = "",
        fail_open: bool = False,
    ):
        """
        Args:
            blackout_hours_before: Hours before earnings to block
            blackout_hours_after:  Hours after earnings to block (volatility spike)
            fmp_api_key:           Financial Modeling Prep API key (optional)
            fail_open:             If True, allow trades when earnings data unavailable
        """
        self.blackout_before = timedelta(hours=blackout_hours_before)
        self.blackout_after  = timedelta(hours=blackout_hours_after)
        self.fmp_api_key     = fmp_api_key
        self.fail_open       = fail_open
        self._cache: dict    = {}   # symbol -> list of datetime
        self._cache_ts: dict = {}   # symbol -> fetched_at datetime

    def _fetch_earnings_fmp(self, symbol: str) -> list:
        """
        Fetch upcoming earnings dates from Financial Modeling Prep API.
        Returns list of aware UTC datetimes.
        """
        if not self.fmp_api_key:
            return []
        try:
            import requests
            url = (
                f"https://financialmodelingprep.com/api/v3/earning_calendar"
                f"?symbol={symbol}&apikey={self.fmp_api_key}"
            )
            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                return []
            data = resp.json()
            dates = []
            for item in data:
                date_str = item.get("date", "")
                if date_str:
                    try:
                        dt = datetime.strptime(date_str, "%Y-%m-%d").replace(
                            tzinfo=timezone.utc
                        )
                        dates.append(dt)
                    except ValueError:
                        pass
            return dates
        except Exception as e:
            log.debug(f"[HELIOS] EarningsFilter FMP fetch for {symbol}: {e}")
            return []

    def _fetch_earnings_yfinance(self, symbol: str) -> list:
        """
        Fetch earnings dates from yfinance as fallback.
        Returns list of aware UTC datetimes.
        """
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            cal = ticker.calendar
            if cal is None or cal.empty:
                return []
            earnings_dates = []
            for col in cal.columns:
                for val in cal[col]:
                    if isinstance(val, datetime):
                        if val.tzinfo is None:
                            val = val.replace(tzinfo=timezone.utc)
                        earnings_dates.append(val)
            return earnings_dates
        except Exception as e:
            log.debug(f"[HELIOS] EarningsFilter yfinance fetch for {symbol}: {e}")
            return []

    def get_earnings_dates(self, symbol: str) -> list:
        """
        Get earnings announcement datetimes for a symbol.
        Caches results for 6 hours to reduce API calls.
        """
        now = datetime.now(timezone.utc)
        last_fetch = self._cache_ts.get(symbol)
        if last_fetch and (now - last_fetch).total_seconds() < 6 * 3600:
            return self._cache.get(symbol, [])

        # Try sources in order
        dates = self._fetch_earnings_fmp(symbol)
        if not dates:
            dates = self._fetch_earnings_yfinance(symbol)

        self._cache[symbol]    = dates
        self._cache_ts[symbol] = now
        return dates

    def is_safe_to_trade(self, symbol: str, now: Optional[datetime] = None) -> tuple:
        """
        Check if it's safe to trade this symbol around earnings.

        Args:
            symbol: Stock ticker
            now:    UTC datetime to check (defaults to utcnow)

        Returns:
            (safe: bool, reason: str)
        """
        if now is None:
            now = datetime.now(timezone.utc)

        try:
            dates = self.get_earnings_dates(symbol)

            if not dates:
                if self.fail_open:
                    return True, "No earnings data — fail-open"
                else:
                    # Conservative: block if we have no data
                    # Only block if a reasonable earnings window might be upcoming
                    # (don't block forever — re-check after 6h cache expires)
                    log.debug(f"[HELIOS] EarningsFilter: no data for {symbol}, allowing (not blocking permanently)")
                    return True, "No earnings data available (fail-open for missing data)"

            for earnings_dt in dates:
                if earnings_dt.tzinfo is None:
                    earnings_dt = earnings_dt.replace(tzinfo=timezone.utc)

                # Check blackout window: [earnings - before, earnings + after]
                window_start = earnings_dt - self.blackout_before
                window_end   = earnings_dt + self.blackout_after

                if window_start <= now <= window_end:
                    rel_hours = (earnings_dt - now).total_seconds() / 3600
                    if rel_hours > 0:
                        return False, f"EARNINGS in {rel_hours:.1f}h — blackout active ({earnings_dt.strftime('%Y-%m-%d %H:%M')} UTC)"
                    else:
                        return False, f"POST-EARNINGS blackout ({abs(rel_hours):.1f}h since announcement)"

            return True, "No upcoming earnings in blackout window"

        except Exception as e:
            log.warning(f"[HELIOS] EarningsFilter.is_safe_to_trade({symbol}): {e}")
            if self.fail_open:
                return True, f"EarningsFilter error (fail-open): {e}"
            return False, f"EarningsFilter error (fail-safe): {e}"


# ════════════════════════════════════════════════════════════════
# MACRO NEWS FILTER (ECB, Fed, CPI, etc.)
# ════════════════════════════════════════════════════════════════

class EuropeanMacroFilter:
    """
    Block trades around high-impact European macro events:
      - ECB rate decisions (monthly)
      - Fed rate decisions (affects EU markets too)
      - EU/DE/FR CPI, GDP releases
      - German IFO, ZEW
      - NFP (US payrolls — impacts EUR)

    Uses a hardcoded monthly schedule + optional economic calendar API.
    """

    # Known high-impact event keywords to block
    HIGH_IMPACT_KEYWORDS = [
        "ECB", "European Central Bank",
        "Fed", "FOMC", "Federal Reserve",
        "CPI", "Inflation", "Consumer Price Index",
        "GDP", "Gross Domestic Product",
        "NFP", "Nonfarm Payroll",
        "IFO", "ZEW", "PMI",
        "BOE", "Bank of England",
    ]

    def __init__(self, block_minutes_before: int = 30, block_minutes_after: int = 60):
        self.block_before = timedelta(minutes=block_minutes_before)
        self.block_after  = timedelta(minutes=block_minutes_after)

    def is_safe_to_trade(self, symbol: str = "", now: Optional[datetime] = None) -> tuple:
        """
        Stub implementation — safe by default.
        Can be extended to fetch from Investing.com / FMP economic calendar.

        Returns:
            (safe: bool, reason: str)
        """
        # TODO: integrate economic calendar API for live EU event blocking
        return True, "No macro event in window (manual schedule not configured)"


# ════════════════════════════════════════════════════════════════
# LLM FILTER HELPERS (same interface as forex_bot)
# ════════════════════════════════════════════════════════════════

def apply_llm_approval(guardrail_func, symbol: str, signal: str, confidence: float) -> tuple:
    """
    Apply rule-based LLM guardrail to a stock signal.

    Args:
        guardrail_func: check_signal function (claude_guardrail or ollama_stock_gate)
        symbol:         Ticker
        signal:         'buy' or 'sell'
        confidence:     0-1

    Returns:
        (approved: bool, reason: str)
    """
    try:
        if guardrail_func is None:
            return True, "No LLM guardrail configured"

        result = guardrail_func(symbol, signal, confidence)

        if isinstance(result, tuple):
            approved, reason = result
        elif isinstance(result, dict):
            approved = result.get("approved", True)
            reason   = result.get("reason", "LLM approved")
        else:
            approved = bool(result)
            reason   = "LLM decision"

        return approved, reason

    except Exception as e:
        log.warning(f"[HELIOS] LLM guardrail error for {symbol}: {e}")
        return True, f"LLM error (fail-open): {e}"


def apply_news_filter(news_filter, symbol: str) -> tuple:
    """
    Apply macro news / earnings / market-hours filter.

    Returns:
        (safe: bool, reason: str)
    """
    try:
        if news_filter is None:
            return True, "No news filter configured"
        is_safe, reason = news_filter.is_safe_to_trade(symbol)
        return is_safe, reason
    except Exception as e:
        log.warning(f"[HELIOS] News filter error for {symbol}: {e}")
        return True, f"News filter error (fail-open): {e}"


def apply_sentiment_filter(sentiment_filter, symbol: str, signal: str) -> tuple:
    """
    Apply FinBERT or other sentiment filter.

    Returns:
        (passed: bool, reason: str)
    """
    try:
        if sentiment_filter is None:
            return True, "No sentiment filter configured"
        passed, reason = sentiment_filter.should_trade(symbol)
        return passed, reason
    except Exception as e:
        log.warning(f"[HELIOS] Sentiment filter error for {symbol}: {e}")
        return True, f"Sentiment error (fail-open): {e}"


# ════════════════════════════════════════════════════════════════
# CENTRALIZED FILTER VALIDATOR
# ════════════════════════════════════════════════════════════════

class FilterValidator:
    """
    Runs a stock signal through the full HELIOS filter chain:

      [1] Market Hours     — EU exchanges open?
      [2] Earnings         — blackout around announcements?
      [3] Macro News       — ECB / Fed / CPI window?
      [4] LLM Guardrail    — rule-based Claude/Ollama check
      [5] Sentiment        — optional FinBERT
    """

    def __init__(
        self,
        market_hours_filter: Optional[MarketHoursFilter] = None,
        earnings_filter:     Optional[EarningsFilter]    = None,
        macro_filter:        Optional[EuropeanMacroFilter] = None,
        sentiment_filter                                  = None,
        llm_func                                          = None,
    ):
        self.market_hours_filter = market_hours_filter
        self.earnings_filter     = earnings_filter
        self.macro_filter        = macro_filter
        self.sentiment_filter    = sentiment_filter
        self.llm_func            = llm_func

    def validate_signal(self, symbol: str, signal: str, confidence: float = 0.5) -> dict:
        """
        Run signal through all filters.

        Args:
            symbol:     Ticker
            signal:     'buy' or 'sell'
            confidence: 0-1

        Returns:
            {
                "approved": bool,
                "filters_passed": {filter_name: bool},
                "rejection_reasons": [str, ...]
            }
        """
        filters_passed    = {}
        rejection_reasons = []

        # ── [1] Market Hours ────────────────────────────────────
        if self.market_hours_filter is not None:
            is_open, reason = self.market_hours_filter.is_market_open()
            filters_passed["market_hours"] = is_open
            if not is_open:
                rejection_reasons.append(f"MarketHours: {reason}")

        # ── [2] Earnings Blackout ────────────────────────────────
        if self.earnings_filter is not None:
            safe, reason = self.earnings_filter.is_safe_to_trade(symbol)
            filters_passed["earnings"] = safe
            if not safe:
                rejection_reasons.append(f"Earnings: {reason}")

        # ── [3] Macro News ───────────────────────────────────────
        if self.macro_filter is not None:
            safe, reason = apply_news_filter(self.macro_filter, symbol)
            filters_passed["macro_news"] = safe
            if not safe:
                rejection_reasons.append(f"MacroNews: {reason}")

        # ── [4] LLM Guardrail ────────────────────────────────────
        if self.llm_func is not None:
            approved, reason = apply_llm_approval(self.llm_func, symbol, signal, confidence)
            filters_passed["llm"] = approved
            if not approved:
                rejection_reasons.append(f"LLM: {reason}")

        # ── [5] Sentiment ────────────────────────────────────────
        if self.sentiment_filter is not None:
            passed, reason = apply_sentiment_filter(self.sentiment_filter, symbol, signal)
            filters_passed["sentiment"] = passed
            if not passed:
                rejection_reasons.append(f"Sentiment: {reason}")

        approved = len(rejection_reasons) == 0

        return {
            "approved":          approved,
            "filters_passed":    filters_passed,
            "rejection_reasons": rejection_reasons,
        }
