"""
Signal Generation Module
Handles multiframe signal analysis and validation with smart confluence scoring
"""

import logging
import pandas as pd
from .indicators import add_indicators
from .confluence import ConfluenceScorer, score_multiframe_confluence

log = logging.getLogger(__name__)

def get_multiframe_signal(tl, symbol, timeframes=None, symbol_cache=None, config=None):
    """
    Get signal agreement across multiple timeframes.

    Args:
        tl: TradeLocker API instance
        symbol: Trading pair (e.g., "EURUSD")
        timeframes: List of timeframes to analyze (default: ["15m", "1h", "4h"])
        symbol_cache: SymbolCache instance for optimization
        config: CONFIG dict from main module

    Returns:
        (signal, alignment_score) where:
        - signal: "buy", "sell", or "hold"
        - alignment_score: 0-1, where 1.0 = all timeframes agree
    """
    if timeframes is None:
        timeframes = ["15m", "1h", "4h"]
    try:
        if config is None:
            return "hold", 0.0

        inst_id = config["SYMBOLS"].get(symbol)
        if not inst_id:
            return "hold", 0.0

        # Check cache first to avoid triple API calls
        signal_data = {}
        if symbol_cache is not None:
            cached_all = symbol_cache.get_all(symbol)
            if cached_all is not None:
                signal_data = {tf: cached_all[tf] for tf in ["15m", "1h", "4h"]}
                log.debug(f"{symbol}: Using cached multiframe data")
            else:
                for tf in ["15m", "1h", "4h"]:
                    try:
                        signal_data[tf] = tl.get_price_history(inst_id, resolution=tf, lookback_period="60D")
                    except Exception as e:
                        log.debug(f"{symbol}: {tf} fetch failed: {e}")
                        signal_data[tf] = None

                has_any_data = any(v is not None for v in signal_data.values())
                if has_any_data:
                    try:
                        symbol_cache.set_all(symbol, signal_data.get("15m"), signal_data.get("1h"), signal_data.get("4h"))
                        log.debug(f"{symbol}: Cached multiframe data (partial or full)")
                    except Exception as cache_err:
                        log.debug(f"{symbol}: Cache write failed: {cache_err}")
                else:
                    log.warning(f"{symbol}: All multiframe fetches failed, will retry individually")

        # Fetch and analyze each timeframe with full data
        timeframe_dfs = {}
        signals = {}

        for tf in timeframes:
            try:
                # Use cached or fetch fresh
                if tf in signal_data and signal_data[tf] is not None:
                    df = signal_data[tf]
                else:
                    df = tl.get_price_history(inst_id, resolution=tf, lookback_period="60D")

                if df is None or not isinstance(df, pd.DataFrame) or df.empty or len(df) < 30:
                    signals[tf] = "hold"
                    continue

                # Normalize column names
                df = df.rename(columns={"o":"open","h":"high","l":"low","c":"close","v":"volume"})
                df.index = pd.to_datetime(df["t"], unit="ms")
                df = add_indicators(df)

                # Store for confluence scoring
                timeframe_dfs[tf] = df

                # Quick signal determination (buy/sell/hold)
                latest = df.iloc[-1]
                rsi = float(latest.get("rsi", 50))
                adx = float(latest.get("adx", 20))
                buy_score = 0
                sell_score = 0

                # RSI-based scoring
                if rsi < 40:
                    buy_score += 2
                elif rsi < 50:
                    buy_score += 1
                if rsi > 60:
                    sell_score += 2
                elif rsi > 50:
                    sell_score += 1

                # ADX-based scoring (trend strength)
                if adx > 30:
                    buy_score += 1
                    sell_score += 1

                # Determine signal for this timeframe
                if buy_score > sell_score:
                    signals[tf] = "buy"
                elif sell_score > buy_score:
                    signals[tf] = "sell"
                else:
                    signals[tf] = "hold"

            except Exception as e:
                log.debug(f"{symbol} {tf}: multiframe error: {e}")
                signals[tf] = "hold"

        # Check alignment across timeframes
        non_hold = [s for s in signals.values() if s != "hold"]
        if not non_hold:
            return "hold", 0.0

        # Determine primary signal (majority)
        buy_count = sum(1 for s in non_hold if s == "buy")
        sell_count = sum(1 for s in non_hold if s == "sell")

        if buy_count > sell_count:
            primary = "buy"
        elif sell_count > buy_count:
            primary = "sell"
        else:
            return "hold", 0.0

        # SMARTER CONFLUENCE SCORING (Phase 4B Improvement)
        # Build signal dict with DataFrames for confluence calculation
        signals_with_dfs = {
            tf: (signals[tf], timeframe_dfs[tf])
            for tf in timeframes
            if tf in timeframe_dfs
        }

        try:
            # Validate signals_with_dfs before passing to confluence scorer
            clean_signals = {}
            for tf, (sig, df) in signals_with_dfs.items():
                if df is not None and isinstance(df, pd.DataFrame):
                    clean_signals[tf] = (sig, df)

            if not clean_signals:
                # No valid DataFrames for confluence scoring
                alignment = sum(1 for s in signals.values() if s == primary) / len(timeframes)
                log.info(f"{symbol}: Multiframe signals: {signals} → {primary} (alignment={alignment:.0%})")
                return primary, alignment

            # Calculate smart confluence score
            final_signal, confidence, confluence_details = score_multiframe_confluence(
                clean_signals,
                primary,
                config
            )

            # v2.8.1: Threshold redus 50% → 35% (mai multe trades, masuram real P&L)
            if confidence < 35:
                log.info(f"{symbol}: Confluence insufficient ({confidence:.0f}%) — rejecting {primary} signal")
                return "hold", 0.0

            log.info(
                f"{symbol}: Multiframe signals: {signals} → {final_signal} "
                f"(confidence={confidence:.0f}%) "
                f"Details: {confluence_details.get('timeframe_scores', {})}"
            )
            return final_signal, confidence / 100.0  # Return 0-1 scale

        except Exception as e:
            log.debug(f"{symbol}: Confluence scoring error (non-critical): {e}")
            # Fallback to simple alignment
            alignment = sum(1 for s in signals.values() if s == primary) / len(timeframes)
            log.info(f"{symbol}: Multiframe signals: {signals} → {primary} (alignment={alignment:.0%})")
            return primary, alignment

    except Exception as e:
        log.error(f"{symbol}: Multiframe analysis failed: {e}")
        return "hold", 0.0
