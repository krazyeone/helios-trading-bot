"""
Smarter Confluence Scoring Module
Combines multiple indicators with weighted timeframes and volatility adjustment
for improved signal reliability (5-10% improvement expected)

Key improvements:
1. Multi-indicator confirmation (RSI + MACD + EMA + ADX + Bollinger Bands)
2. Timeframe weighting (15m=1x, 1h=1.5x, 4h=2x)
3. Volatility-based threshold adjustment
4. Price action validation (BB extremes, volume confirmation)
"""

import logging
import pandas as pd
import numpy as np
from typing import Tuple, Dict

log = logging.getLogger(__name__)


class ConfluenceScorer:
    """
    Calculate signal confidence based on multi-indicator confluence.

    Scoring breakdown:
    - RSI score (0-30): Oversold/overbought conditions
    - MACD score (0-20): Momentum direction + divergence
    - EMA score (0-20): Trend direction + alignment
    - ADX score (0-15): Trend strength confirmation
    - BB score (0-15): Price extremes and volatility
    - Volume score (0-10): Volume confirmation
    Total: 0-100 points

    Then weighted by timeframe and adjusted for volatility.
    """

    def __init__(self, config=None):
        self.config = config or {}
        self.min_confluence = 50  # Require 50% base confluence

    def score_rsi(self, rsi: float, signal_direction: str) -> float:
        """
        Score RSI for confluence confirmation.

        BUY signals:
        - RSI < 30 (oversold): 30 points
        - RSI 30-40: 20 points
        - RSI 40-50: 10 points

        SELL signals:
        - RSI > 70 (overbought): 30 points
        - RSI 60-70: 20 points
        - RSI 50-60: 10 points
        """
        if pd.isna(rsi):
            return 0

        rsi = float(rsi)

        if signal_direction == "buy":
            if rsi < 30:
                return 30  # Strong oversold
            elif rsi < 40:
                return 20  # Moderate oversold
            elif rsi < 50:
                return 10  # Weak oversold
            else:
                return 0   # Not oversold

        elif signal_direction == "sell":
            if rsi > 70:
                return 30  # Strong overbought
            elif rsi > 60:
                return 20  # Moderate overbought
            elif rsi > 50:
                return 10  # Weak overbought
            else:
                return 0   # Not overbought

        return 0

    def score_macd(self, row: pd.Series, signal_direction: str) -> float:
        """
        Score MACD for momentum confirmation.

        BUY signals:
        - MACD > signal_line: 15 points
        - MACD positive: 10 points
        - MACD above 0 and rising: 5 points

        SELL signals:
        - MACD < signal_line: 15 points
        - MACD negative: 10 points
        - MACD below 0 and falling: 5 points
        """
        macd = float(row.get("macd", 0))
        macd_signal = float(row.get("macd_signal", 0))
        macd_diff = float(row.get("macd_diff", 0))

        if signal_direction == "buy":
            if macd > macd_signal:
                return 15  # MACD above signal line
            elif macd > 0:
                return 10  # MACD positive
            elif macd_diff > 0:  # Divergence improving
                return 5   # MACD starting to rise
            else:
                return 0

        elif signal_direction == "sell":
            if macd < macd_signal:
                return 15  # MACD below signal line
            elif macd < 0:
                return 10  # MACD negative
            elif macd_diff < 0:  # Divergence worsening
                return 5   # MACD starting to fall
            else:
                return 0

        return 0

    def score_ema(self, row: pd.Series, signal_direction: str) -> float:
        """
        Score EMA cross and alignment for trend confirmation.

        BUY signals:
        - EMA10 > EMA20 > EMA50 > EMA200: 20 points (full alignment)
        - EMA10 > EMA20 > EMA50: 15 points
        - EMA10 > EMA20: 10 points
        - Price > EMA200: 5 points

        SELL signals: reverse logic
        """
        ema10 = float(row.get("ema10", 0))
        ema20 = float(row.get("ema20", 0))
        ema50 = float(row.get("ema50", 0))
        ema200 = float(row.get("ema200", 0))
        close = float(row.get("close", 0))

        if signal_direction == "buy":
            # Full alignment: 10 > 20 > 50 > 200
            if ema10 > ema20 > ema50 > ema200:
                return 20
            # Three aligned
            elif ema10 > ema20 > ema50:
                return 15
            # Two aligned
            elif ema10 > ema20:
                return 10
            # At least above 200-EMA
            elif close > ema200:
                return 5
            else:
                return 0

        elif signal_direction == "sell":
            # Full alignment: 10 < 20 < 50 < 200
            if ema10 < ema20 < ema50 < ema200:
                return 20
            # Three aligned
            elif ema10 < ema20 < ema50:
                return 15
            # Two aligned
            elif ema10 < ema20:
                return 10
            # At least below 200-EMA
            elif close < ema200:
                return 5
            else:
                return 0

        return 0

    def score_adx(self, adx: float, signal_direction: str, row: pd.Series = None) -> float:
        """
        Score ADX for trend strength confirmation and Regime detection.
        
        NEW Logic: 
        - ADX > 25: TRENDING Mode. Indicators like RSI lose weight, EMA alignment gains weight.
        - ADX < 25: RANGING Mode. Mean reversion indicators (RSI, BB) gain weight.
        """
        if pd.isna(adx):
            return 0

        adx = float(adx)
        score = 0
        
        if adx > 30:
            score = 15  # Strong trend
        elif adx > 25:
            score = 10  # Moderate trend
        elif adx > 20:
            score = 5   # Weak but developing
            
        return score

    def get_market_regime(self, row: pd.Series) -> str:
        """Determines if the market is trending or ranging."""
        adx = float(row.get("adx", 20))
        if adx > 25:
            return "TREND"
        return "RANGE"

    def score_price_action(self, df: pd.DataFrame, signal_direction: str) -> float:
        """
        Score Price Action (Candle Breakout confirmation).
        Intra-candle filters are risky; we check if the last closed candle
        broke the high/low of the previous 3 candles.
        """
        if len(df) < 5: return 0
        
        latest = df.iloc[-1]
        prev_candles = df.iloc[-4:-1] # Previous 3
        
        score = 0
        if signal_direction == "buy":
            # Breakout confirmation: Close > High of previous 3 candles
            if latest["close"] > prev_candles["high"].max():
                score = 15
        elif signal_direction == "sell":
            # Breakout confirmation: Close < Low of previous 3 candles
            if latest["close"] < prev_candles["low"].min():
                score = 15
        
        return score

    def score_bollinger_bands(self, row: pd.Series, signal_direction: str) -> float:
        """
        Score Bollinger Bands for price extremes and mean reversion/breakout.

        BUY signals:
        - Price near lower band + width expanding: 12 points (mean reversion)
        - Price near lower band: 8 points
        - Price at middle band: 5 points

        SELL signals:
        - Price near upper band + width expanding: 12 points
        - Price near upper band: 8 points
        - Price at middle band: 5 points
        """
        bb_pos = float(row.get("bb_pos", 0.5))  # Position in bands (0=lower, 1=upper)
        bb_width = float(row.get("bb_width", 0.1))  # Band width as % of price

        if signal_direction == "buy":
            if bb_pos < 0.2:  # Near lower band
                if bb_width > 0.05:  # Expanding volatility
                    return 12
                else:
                    return 8
            elif bb_pos < 0.4:  # Lower half
                return 5
            else:
                return 0

        elif signal_direction == "sell":
            if bb_pos > 0.8:  # Near upper band
                if bb_width > 0.05:  # Expanding volatility
                    return 12
                else:
                    return 8
            elif bb_pos > 0.6:  # Upper half
                return 5
            else:
                return 0

        return 0

    def score_volume(self, row: pd.Series, signal_direction: str) -> float:
        """
        Score volume confirmation.

        High volume on signal candle: 10 points
        Normal volume: 5 points
        Low volume: 0 points (weak confirmation)
        """
        vol_ratio = float(row.get("vol_ratio", 1.0))

        if vol_ratio > 1.2:  # High volume
            return 10
        elif vol_ratio > 0.8:  # Normal volume
            return 5
        else:
            return 0  # Low volume (weak)

    def get_volatility_regime(self, df: pd.DataFrame) -> str:
        """
        Determine volatility regime from recent data.

        Returns: "high", "normal", or "low"
        """
        try:
            if df is None or not isinstance(df, pd.DataFrame):
                return "normal"
            if df.empty or len(df) < 20:
                return "normal"
        except (TypeError, ValueError, AttributeError):
            return "normal"

        try:
            recent_vol = df.iloc[-20:]["close"].pct_change().std()
            overall_vol = df["close"].pct_change().std()

            # Handle NaN or missing values
            if pd.isna(recent_vol) or pd.isna(overall_vol):
                return "normal"

            recent_volatility = float(recent_vol)
            overall_volatility = float(overall_vol)

            if recent_volatility > overall_volatility * 1.5:
                return "high"
            elif recent_volatility < overall_volatility * 0.7:
                return "low"
            else:
                return "normal"
        except (ValueError, TypeError):
            return "normal"

    def calculate_confluence_score(
        self,
        df: pd.DataFrame,
        signal_direction: str,
        timeframe: str = "1h"
    ) -> Tuple[float, Dict]:
        """
        Calculate overall confluence score for a signal.
        NOW with Market Regime Detection and Price Action.
        """
        try:
            if df is None or not isinstance(df, pd.DataFrame):
                return 0.0, {}
            if df.empty or len(df) < 1:
                return 0.0, {}
        except (TypeError, ValueError):
            return 0.0, {}

        latest = df.iloc[-1]
        regime = self.get_market_regime(latest)

        # Score individual components
        rsi_score = self.score_rsi(latest.get("rsi"), signal_direction)
        macd_score = self.score_macd(latest, signal_direction)
        ema_score = self.score_ema(latest, signal_direction)
        adx_score = self.score_adx(latest.get("adx"), signal_direction)
        bb_score = self.score_bollinger_bands(latest, signal_direction)
        vol_score = self.score_volume(latest, signal_direction)
        pa_score  = self.score_price_action(df, signal_direction)

        # REGIME WEIGHTING:
        # If TREND: EMA and ADX are prioritized, RSI/BB are de-weighted.
        # If RANGE: RSI and BB are prioritized, EMA alignment is de-weighted.
        if regime == "TREND":
            rsi_score *= 0.5
            bb_score *= 0.5
            ema_score *= 1.5
            adx_score *= 1.5
        else: # RANGE
            rsi_score *= 1.5
            bb_score *= 1.5
            ema_score *= 0.5
            adx_score *= 0.5

        # Raw score (out of 115 max now with PA)
        raw_score = rsi_score + macd_score + ema_score + adx_score + bb_score + vol_score + pa_score

        # Meta-Filter: EMA 200 alignment (The "Trend is your Friend" rule)
        # 1.0 multiplier if aligned with 200 EMA, 0.7 if against it.
        ema200_filter = 1.0
        ema200 = float(latest.get("ema200", 0))
        if ema200 > 0:
            if signal_direction == "buy" and latest["close"] < ema200:
                ema200_filter = 0.7
            elif signal_direction == "sell" and latest["close"] > ema200:
                ema200_filter = 0.7

        # Timeframe weighting
        timeframe_weights = {"15m": 1.0, "1h": 1.5, "4h": 2.0}
        weight = timeframe_weights.get(timeframe, 1.0)

        # Volatility adjustment
        volatility = self.get_volatility_regime(df)
        volatility_boost = {"low": 1.1, "normal": 1.0, "high": 0.8}
        boost = volatility_boost.get(volatility, 1.0)

        # Final confidence (0-100)
        confidence = min(100, raw_score * weight * boost * ema200_filter)

        details = {
            "raw_score": raw_score,
            "regime": regime,
            "ema200_filter": ema200_filter,
            "timeframe": timeframe,
            "confidence": confidence,
            "components": {
                "rsi": rsi_score, "macd": macd_score, "ema": ema_score,
                "adx": adx_score, "bb": bb_score, "vol": vol_score, "pa": pa_score
            }
        }

        return confidence, details


def score_multiframe_confluence(
    signals_with_dfs: Dict[str, Tuple[str, pd.DataFrame]],
    signal_direction: str,
    config: Dict = None
) -> Tuple[str, float, Dict]:
    """
    Calculate weighted confluence score across multiple timeframes.

    Args:
        signals_with_dfs: {
            "15m": ("buy", df_15m),
            "1h": ("buy", df_1h),
            "4h": ("sell", df_4h)
        }
        signal_direction: Expected direction ("buy" or "sell")
        config: Optional configuration dict

    Returns:
        (final_signal, confidence, details)
    """
    scorer = ConfluenceScorer(config)

    timeframe_scores = {}
    timeframe_details = {}

    for tf, (tf_signal, df) in signals_with_dfs.items():
        # v2.8.1 FIX: Score ALL timeframes, nu doar cele care agree cu direction.
        # Daca un timeframe e HOLD sau SELL pe un BUY signal, inca putem extrage
        # indicator scores (RSI, MACD, EMA etc.) ca context partial.
        # Timeframe-urile care agree primesc scor complet; cele care nu agree
        # primesc scor partial (jumatate), dar nu sunt excluse complet.
        conf, details = scorer.calculate_confluence_score(df, signal_direction, tf)
        if tf_signal == signal_direction:
            timeframe_scores[tf] = conf          # Scor complet
        else:
            timeframe_scores[tf] = conf * 0.5    # Scor partial (nu agree)
        timeframe_details[tf] = details

    if not timeframe_scores:
        return "hold", 0.0, {}

    # Weighted average across timeframes
    weights = {"15m": 1.0, "1h": 1.5, "4h": 2.0}
    total_weight = sum(weights.get(tf, 1.0) for tf in timeframe_scores.keys())
    weighted_score = sum(
        timeframe_scores[tf] * weights.get(tf, 1.0)
        for tf in timeframe_scores.keys()
    ) / total_weight if total_weight > 0 else 0

    return signal_direction, weighted_score, {
        "timeframe_scores": timeframe_scores,
        "timeframe_details": timeframe_details,
        "weighted_confidence": weighted_score,
        "passed_threshold": weighted_score >= 50
    }
