"""
Technical Indicators Module
Handles all technical indicator calculations
"""

import logging
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator, ROCIndicator
from ta.momentum import WilliamsRIndicator
try:
    from ta.momentum import CCIIndicator
except ImportError:
    CCIIndicator = None
from ta.trend import MACD, EMAIndicator, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange

log = logging.getLogger(__name__)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all technical indicators for a DataFrame.

    Input: df with columns [open, high, low, close, volume, t]
    Output: df with 30+ indicator columns
    """
    df = df.copy()

    # RSI variations
    df["rsi"]          = RSIIndicator(df["close"], window=14).rsi()
    df["rsi_fast"]     = RSIIndicator(df["close"], window=7).rsi()
    df["rsi_slow"]     = RSIIndicator(df["close"], window=21).rsi()
    df["rsi_diff"]     = df["rsi_fast"] - df["rsi_slow"]

    # Stochastic (momentum oscillator, good for oversold/overbought detection)
    stoch              = StochasticOscillator(df["high"], df["low"], df["close"])
    df["stoch_k"]      = stoch.stoch()
    df["stoch_d"]      = stoch.stoch_signal()
    df["stoch_divergence"] = df["stoch_k"] - df["stoch_d"]  # K-D divergence (momentum signal)

    # Williams %R (Phase 5: Accuracy improvement — better for reversals)
    try:
        df["williams_r"]   = WilliamsRIndicator(df["high"], df["low"], df["close"]).williams_r()
    except Exception as e:
        log.debug(f"Williams %R calculation failed: {e}")
        df["williams_r"]   = 0.0

    # CCI - Commodity Channel Index (Phase 5: Accuracy improvement — good for reversals/momentum)
    if CCIIndicator is not None:
        try:
            df["cci"]          = CCIIndicator(df["high"], df["low"], df["close"]).cci()
        except Exception as e:
            log.debug(f"CCI calculation failed: {e}")
            df["cci"]          = 0.0
    else:
        log.debug("CCIIndicator not available in ta library")
        df["cci"]          = 0.0

    # MACD
    macd               = MACD(df["close"])
    df["macd"]         = macd.macd()
    df["macd_signal"]  = macd.macd_signal()
    df["macd_diff"]    = macd.macd_diff()

    # EMA variations
    df["ema10"]        = EMAIndicator(df["close"], window=10).ema_indicator()
    df["ema20"]        = EMAIndicator(df["close"], window=20).ema_indicator()
    df["ema50"]        = EMAIndicator(df["close"], window=50).ema_indicator()
    df["ema200"]       = EMAIndicator(df["close"], window=200).ema_indicator()
    df["ema_dist_20"]  = (df["close"] - df["ema20"]) / df["ema20"]
    df["ema_dist_50"]  = (df["close"] - df["ema50"]) / df["ema50"]
    df["ema_dist_200"] = (df["close"] - df["ema200"]) / df["ema200"]
    df["ema_cross"]    = df["ema10"] - df["ema20"]

    # ADX
    adx                = ADXIndicator(df["high"], df["low"], df["close"])
    df["adx"]          = adx.adx()
    df["adx_pos"]      = adx.adx_pos()
    df["adx_neg"]      = adx.adx_neg()

    # Bollinger Bands
    bb                 = BollingerBands(df["close"])
    df["bb_width"]     = (bb.bollinger_hband() - bb.bollinger_lband()) / df["close"]
    df["bb_pos"]       = (df["close"] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband() + 1e-10)

    # ATR & volatility
    df["atr"]          = AverageTrueRange(df["high"], df["low"], df["close"]).average_true_range()
    df["atr_pct"]      = df["atr"] / df["close"]

    # Price position (20-bar high/low)
    df["highest_20"]   = df["high"].rolling(20).max()
    df["lowest_20"]    = df["low"].rolling(20).min()
    df["price_pos"]    = (df["close"] - df["lowest_20"]) / (df["highest_20"] - df["lowest_20"] + 1e-10)

    # Price changes
    df["close_pct"]    = df["close"].pct_change()
    df["close_pct_3"]  = df["close"].pct_change(3)
    df["close_pct_5"]  = df["close"].pct_change(5)
    df["close_pct_10"] = df["close"].pct_change(10)

    # Candle body & shadows
    df["body_size"]    = abs(df["close"] - df["open"]) / df["open"]
    df["upper_shadow"] = (df["high"] - df[["open","close"]].max(axis=1)) / (df["close"] + 1e-10)
    df["lower_shadow"] = (df[["open","close"]].min(axis=1) - df["low"]) / (df["close"] + 1e-10)
    df["is_bullish"]   = (df["close"] > df["open"]).astype(int)

    # Temporal features
    df["month"]        = df.index.month
    df["week"]         = df.index.isocalendar().week.astype(int)

    # Rate of Change
    df["roc_5"]        = df["close"].pct_change(5)
    df["roc_10"]       = df["close"].pct_change(10)
    df["roc_20"]       = df["close"].pct_change(20)

    # Volatility measures
    df["volatility_10"] = df["close"].pct_change().rolling(10).std()
    df["volatility_20"] = df["close"].pct_change().rolling(20).std()

    # Volume ratio
    if "volume" in df.columns:
        df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-10)
    else:
        df["vol_ratio"] = 1.0

    # Note: Don't drop NaN here - let caller decide.
    # Early rows will have NaN for lookback indicators, but later rows are valid.
    # Dropping here causes data loss in short datasets.
    return df


def add_candlestick_patterns(df: pd.DataFrame, apply_context_filters: bool = True) -> pd.DataFrame:
    """
    Add candlestick pattern features to DataFrame.

    This is called AFTER add_indicators() to ensure EMA/RSI/ADX are available for context filtering.

    Args:
        df: DataFrame with OHLC + indicators already computed
        apply_context_filters: If True, filter patterns by trend context (higher precision)
                              If False, include all patterns (higher recall)

    Returns:
        DataFrame with 7 new pattern columns added

    Usage in signals/ensemble:
        df = add_indicators(df)  # 30+ indicator features
        df = add_candlestick_patterns(df, apply_context_filters=True)  # +7 pattern features
        # Now df has 37+ features for ensemble model
    """
    from .candlestick_patterns import detect_all_patterns

    try:
        df = detect_all_patterns(df, apply_context=apply_context_filters)
        return df
    except Exception as e:
        log.error(f"Error adding candlestick patterns: {e}")
        # Return df without patterns if detection fails
        for col in ['engulfing_bull', 'engulfing_bear', 'hammer', 'inverted_hammer', 'doji', 'three_line_bull', 'three_line_bear']:
            df[col] = 0
        return df


def add_correlation_features(df_all: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Add rolling correlation features between each symbol and reference symbols.

    - For EURUSD itself, uses GBPUSD as reference.
    - For other symbols, uses EURUSD as reference.
    - Feature: corr_vs_eurusd_20 = rolling correlation of returns (20-bar window)

    Values close to +1 = synchronized movement, close to -1 = divergent movement
    """
    if df_all.empty:
        df_all["corr_vs_eurusd_20"] = 0.0
        return df_all

    df_all = df_all.copy()

    # Ensure we have close_pct column
    if "close_pct" not in df_all.columns:
        df_all["close_pct"] = df_all["close"].pct_change()

    # Initialize the correlation column
    df_all["corr_vs_eurusd_20"] = 0.0

    # Get unique symbols
    symbols = df_all["symbol"].unique()
    if len(symbols) < 2:
        return df_all

    # Create a pivot table of returns
    try:
        # First, make sure index is datetime
        df_all.index = pd.to_datetime(df_all.index)

        # Create returns pivot
        returns_pivot = df_all.pivot_table(
            index=df_all.index,
            columns="symbol",
            values="close_pct",
            aggfunc='first'
        )

        # Handle missing and inf values
        # Replace inf with NaN first, then forward fill and fill remaining with 0
        returns_pivot = returns_pivot.replace([np.inf, -np.inf], np.nan)
        returns_pivot = returns_pivot.ffill().fillna(0)

        # Define reference symbols
        ref_primary = "EURUSD"
        ref_secondary = "GBPUSD"

        # For each symbol, compute correlation
        for symbol in symbols:
            # Determine reference symbol
            if symbol == ref_primary:
                ref_symbol = ref_secondary
            else:
                ref_symbol = ref_primary

            # Check if both symbols are in the pivot
            if symbol not in returns_pivot.columns or ref_symbol not in returns_pivot.columns:
                continue

            # Get the returns series
            sym_returns = returns_pivot[symbol]
            ref_returns = returns_pivot[ref_symbol]

            # Compute rolling correlation
            rolling_corr = sym_returns.rolling(window=window, min_periods=5).corr(ref_returns)

            # Fill the correlation values in the original dataframe
            mask = df_all["symbol"] == symbol
            # Align indices
            corr_series = rolling_corr.reindex(df_all.index[mask])
            # Replace inf with 0 before assigning
            corr_values = corr_series.fillna(0).values
            corr_values = np.where(np.isinf(corr_values), 0.0, corr_values)
            df_all.loc[mask, "corr_vs_eurusd_20"] = corr_values

    except Exception as e:
        log.warning(f"add_correlation_features error: {e}")
        df_all["corr_vs_eurusd_20"] = 0.0

    return df_all


def compute_corr_for_signal(symbol: str, target_returns: pd.Series, ref_returns: pd.Series, window: int = 20) -> float:
    """
    Calculate the last value of rolling correlation for signal inference.

    Args:
        symbol: Trading pair name
        target_returns: Series of returns for the target symbol
        ref_returns: Series of returns for the reference symbol
        window: Rolling window size

    Returns:
        float: Last rolling correlation value (0.0 if calculation fails)
    """
    try:
        # Check if series have enough data
        if len(target_returns) < window or len(ref_returns) < window:
            return 0.0

        # Align series on common index
        aligned = pd.concat([target_returns, ref_returns], axis=1, join="inner")
        if len(aligned) < window:
            return 0.0

        aligned.columns = ["target", "ref"]
        corr_series = aligned["target"].rolling(window).corr(aligned["ref"])

        # Check if corr_series has elements
        if len(corr_series) == 0:
            return 0.0

        # Get last value
        last_val = corr_series.iloc[-1]
        if pd.isna(last_val):
            return 0.0

        return float(last_val)
    except Exception as e:
        log.debug(f"compute_corr_for_signal error for {symbol}: {e}")
        return 0.0


def detect_volatility_regime(df, lookback=50):
    """
    Classify current volatility vs historical average.

    Returns: "low" (<70% of mean), "normal" (70-130%), or "high" (>130%)
    """
    if "atr" not in df.columns or len(df) < lookback:
        return "normal"

    atr_current = float(df["atr"].iloc[-1])
    atr_mean = float(df["atr"].tail(lookback).mean())

    if atr_mean == 0:
        return "normal"

    ratio = atr_current / atr_mean
    if ratio < 0.70:
        return "low"
    elif ratio > 1.30:
        return "high"
    return "normal"


def get_volume_score(df, lookback=20):
    """
    Score volume strength: 0-1.0

    Returns: >0.8 if volume is high relative to average
    """
    if "volume" not in df.columns or len(df) < lookback:
        return 0.5

    vol_current = float(df["volume"].iloc[-1])
    vol_mean = float(df["volume"].tail(lookback).mean())

    if vol_mean == 0:
        return 0.5

    ratio = vol_current / vol_mean
    return min(ratio, 1.0)


def clean_inf_values(df: pd.DataFrame, fill_method: str = "zero") -> pd.DataFrame:
    """
    Remove or replace infinite values from DataFrame.

    Args:
        df: DataFrame to clean
        fill_method: How to handle inf values
            "zero" - replace with 0.0
            "mean" - replace with column mean (excluding inf)
            "forward_fill" - forward fill then replace remaining with 0

    Returns:
        DataFrame with inf values cleaned
    """
    df = df.copy()

    # Find columns with inf values
    inf_mask = np.isinf(df.select_dtypes(include=[np.number])).any()
    inf_cols = inf_mask[inf_mask].index.tolist()

    if not inf_cols:
        return df

    log.debug(f"Cleaning inf values from {len(inf_cols)} columns: {inf_cols}")

    for col in inf_cols:
        if col not in df.columns:
            continue

        if fill_method == "zero":
            df[col] = df[col].replace([np.inf, -np.inf], 0.0)
        elif fill_method == "mean":
            col_mean = df[col].replace([np.inf, -np.inf], np.nan).mean()
            fill_val = col_mean if not np.isnan(col_mean) else 0.0
            df[col] = df[col].replace([np.inf, -np.inf], fill_val)
        elif fill_method == "forward_fill":
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            df[col] = df[col].ffill().fillna(0.0)

    return df
