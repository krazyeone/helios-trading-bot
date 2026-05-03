"""
HELIOS - High-frequency European Listed Intelligent Operations System
Global Constants

All hardcoded values and configuration constants for European stock markets via IBKR.
No secrets here — use .env + config.py for credentials.
"""

# ═══════════════════════════════════════════════════════════════
# BOT IDENTITY
# ═══════════════════════════════════════════════════════════════
BOT_NAME        = "HELIOS"
BOT_VERSION     = "1.0.0"
BOT_DESCRIPTION = "AI-powered European equities trading bot (IBKR, ib_insync)"

# ═══════════════════════════════════════════════════════════════
# IBKR CONNECTION
# ═══════════════════════════════════════════════════════════════
IB_HOST         = "127.0.0.1"   # TWS / IB Gateway localhost
IB_PORT_PAPER   = 7497          # TWS paper trading port
IB_PORT_LIVE    = 7496          # TWS live trading port
IB_CLIENT_ID    = 10            # Unique client ID for this bot
IB_TIMEOUT      = 30            # seconds to wait for IB connection
IB_READONLY     = False         # Set True for data-only mode

# ═══════════════════════════════════════════════════════════════
# RISK MANAGEMENT
# ═══════════════════════════════════════════════════════════════
RISK_PER_TRADE_PCT      = 1.0   # Risk 1% of portfolio per trade
DAILY_LOSS_LIMIT_PCT    = 2.0   # Halt if down 2% today
DAILY_PROFIT_TARGET_PCT = 2.0   # Halt if up 2% today (lock in gains)
MIN_CONFIDENCE          = 0.65  # Only trade signals >= 65% confidence
MAX_OPEN_TRADES         = 4     # Max concurrent positions (EU diversification)
MIN_MODEL_ACCURACY      = 0.54  # Min ML accuracy before fallback to saved model
BE_ATR_MULTIPLIER       = 0.5   # Move SL to breakeven after N*ATR in profit
TRAILING_LOCK_PCT       = 0.80  # Lock 80% of peak profit
MAX_POSITION_DAYS       = 5     # Close positions after 5 trading days (no overnight risk beyond week)

# Daily close — before EU markets close (Paris/Frankfurt close at 17:30 CET = 16:30 UTC)
DAILY_CLOSE_HOUR   = 16   # UTC — 30min before most EU markets close
DAILY_CLOSE_MINUTE = 0

# ═══════════════════════════════════════════════════════════════
# EUROPEAN MARKET HOURS (UTC)
# ═══════════════════════════════════════════════════════════════
# Markets close locally at 17:30 CET (winter) / 16:30 UTC
# or 17:30 CEST (summer) / 15:30 UTC
# We use the conservative UTC window: 07:00 - 16:00
MARKET_OPEN_HOUR_UTC  = 7    # 07:00 UTC = 08:00 CET = 09:00 CEST
MARKET_CLOSE_HOUR_UTC = 16   # 16:00 UTC = 17:00 CET (30min before close)
MARKET_TIMEZONE       = "Europe/Berlin"   # Reference timezone

# Exchange-specific open/close in LOCAL time (for display only)
EXCHANGE_HOURS = {
    "XETRA": {"open": "09:00", "close": "17:30", "tz": "Europe/Berlin"},    # Frankfurt
    "SBF":   {"open": "09:00", "close": "17:35", "tz": "Europe/Paris"},     # Euronext Paris
    "AMS":   {"open": "09:00", "close": "17:30", "tz": "Europe/Amsterdam"}, # Euronext Amsterdam
    "BVME":  {"open": "09:00", "close": "17:30", "tz": "Europe/Rome"},      # Borsa Italiana Milan
    "BM":    {"open": "09:00", "close": "17:35", "tz": "Europe/Madrid"},    # Bolsa Madrid
    "VSE":   {"open": "09:00", "close": "17:30", "tz": "Europe/Vienna"},    # Vienna
    "SWX":   {"open": "09:00", "close": "17:30", "tz": "Europe/Zurich"},    # Swiss Exchange
    "LSE":   {"open": "08:00", "close": "16:30", "tz": "Europe/London"},    # London Stock Exchange
}

# No-trade buffer around market open/close (minutes)
MARKET_BUFFER_MINUTES = 15   # Avoid first/last 15 min (high spread / volatility)

# ═══════════════════════════════════════════════════════════════
# EUROPEAN SYMBOLS — IBKR conid (Contract IDs)
# Format: { "TICKER": {"conid": int, "exchange": str, "currency": str, "sector": str} }
# ═══════════════════════════════════════════════════════════════
SYMBOLS = {
    # === GERMANY (XETRA) ===
    "SAP":   {"conid": 38709539,  "exchange": "XETRA", "currency": "EUR", "sector": "Technology"},
    "SIE":   {"conid": 38709540,  "exchange": "XETRA", "currency": "EUR", "sector": "Industrials"},
    "ALV":   {"conid": 38709541,  "exchange": "XETRA", "currency": "EUR", "sector": "Financials"},
    "BAS":   {"conid": 38709542,  "exchange": "XETRA", "currency": "EUR", "sector": "Materials"},
    "BAYN":  {"conid": 38709543,  "exchange": "XETRA", "currency": "EUR", "sector": "Healthcare"},
    "VOW3":  {"conid": 38709544,  "exchange": "XETRA", "currency": "EUR", "sector": "Consumer"},
    "BMW":   {"conid": 38709545,  "exchange": "XETRA", "currency": "EUR", "sector": "Consumer"},
    "MBG":   {"conid": 38709546,  "exchange": "XETRA", "currency": "EUR", "sector": "Consumer"},
    "DTE":   {"conid": 38709547,  "exchange": "XETRA", "currency": "EUR", "sector": "Telecom"},
    "EOAN":  {"conid": 38709548,  "exchange": "XETRA", "currency": "EUR", "sector": "Utilities"},

    # === FRANCE (Euronext Paris / SBF) ===
    "MC":    {"conid": 38710001,  "exchange": "SBF",   "currency": "EUR", "sector": "Consumer"},
    "OR":    {"conid": 38710002,  "exchange": "SBF",   "currency": "EUR", "sector": "Consumer"},
    "TTE":   {"conid": 38710003,  "exchange": "SBF",   "currency": "EUR", "sector": "Energy"},
    "SAN":   {"conid": 38710004,  "exchange": "SBF",   "currency": "EUR", "sector": "Healthcare"},
    "BNP":   {"conid": 38710005,  "exchange": "SBF",   "currency": "EUR", "sector": "Financials"},
    "ACA":   {"conid": 38710006,  "exchange": "SBF",   "currency": "EUR", "sector": "Financials"},
    "AIR":   {"conid": 38710007,  "exchange": "SBF",   "currency": "EUR", "sector": "Industrials"},
    "CAP":   {"conid": 38710008,  "exchange": "SBF",   "currency": "EUR", "sector": "Technology"},

    # === NETHERLANDS (Euronext Amsterdam) ===
    "ASML":  {"conid": 38711001,  "exchange": "AMS",   "currency": "EUR", "sector": "Technology"},
    "INGA":  {"conid": 38711002,  "exchange": "AMS",   "currency": "EUR", "sector": "Financials"},
    "PHIA":  {"conid": 38711003,  "exchange": "AMS",   "currency": "EUR", "sector": "Technology"},
    "HEIA":  {"conid": 38711004,  "exchange": "AMS",   "currency": "EUR", "sector": "Consumer"},
    "RAND":  {"conid": 38711005,  "exchange": "AMS",   "currency": "EUR", "sector": "Technology"},

    # === ITALY (Borsa Italiana / BVME) ===
    "ENI":   {"conid": 38712001,  "exchange": "BVME",  "currency": "EUR", "sector": "Energy"},
    "ENEL":  {"conid": 38712002,  "exchange": "BVME",  "currency": "EUR", "sector": "Utilities"},
    "ISP":   {"conid": 38712003,  "exchange": "BVME",  "currency": "EUR", "sector": "Financials"},
    "UCG":   {"conid": 38712004,  "exchange": "BVME",  "currency": "EUR", "sector": "Financials"},
    "STM":   {"conid": 38712005,  "exchange": "BVME",  "currency": "EUR", "sector": "Technology"},

    # === SPAIN (Bolsa Madrid / BM) ===
    "BBVA":  {"conid": 38713001,  "exchange": "BM",    "currency": "EUR", "sector": "Financials"},
    "SAN_ES":{"conid": 38713002,  "exchange": "BM",    "currency": "EUR", "sector": "Financials"},
    "ITX":   {"conid": 38713003,  "exchange": "BM",    "currency": "EUR", "sector": "Consumer"},
    "REP":   {"conid": 38713004,  "exchange": "BM",    "currency": "EUR", "sector": "Energy"},

    # === SWITZERLAND (SWX) ===
    "NESN":  {"conid": 38714001,  "exchange": "SWX",   "currency": "CHF", "sector": "Consumer"},
    "NOVN":  {"conid": 38714002,  "exchange": "SWX",   "currency": "CHF", "sector": "Healthcare"},
    "ROG":   {"conid": 38714003,  "exchange": "SWX",   "currency": "CHF", "sector": "Healthcare"},
    "ABBN":  {"conid": 38714004,  "exchange": "SWX",   "currency": "CHF", "sector": "Industrials"},
    "UBSG":  {"conid": 38714005,  "exchange": "SWX",   "currency": "CHF", "sector": "Financials"},

    # === UK (LSE) ===
    "SHEL":  {"conid": 38715001,  "exchange": "LSE",   "currency": "GBP", "sector": "Energy"},
    "AZN":   {"conid": 38715002,  "exchange": "LSE",   "currency": "GBP", "sector": "Healthcare"},
    "HSBA":  {"conid": 38715003,  "exchange": "LSE",   "currency": "GBP", "sector": "Financials"},
    "BP":    {"conid": 38715004,  "exchange": "LSE",   "currency": "GBP", "sector": "Energy"},
    "ULVR":  {"conid": 38715005,  "exchange": "LSE",   "currency": "GBP", "sector": "Consumer"},
    "GSKG":  {"conid": 38715006,  "exchange": "LSE",   "currency": "GBP", "sector": "Healthcare"},
    "RIO":   {"conid": 38715007,  "exchange": "LSE",   "currency": "GBP", "sector": "Materials"},
    "BARC":  {"conid": 38715008,  "exchange": "LSE",   "currency": "GBP", "sector": "Financials"},
}

# Default symbols to scan each cycle (subset — top liquidity)
DEFAULT_SCAN_SYMBOLS = [
    "SAP", "SIE", "ASML", "MC", "TTE",
    "NESN", "NOVN", "ROG", "AZN", "SHEL",
    "BAYN", "ENEL", "ENI", "BBVA", "BMW",
]

# Reference symbol for correlation (liquid blue chip)
REFERENCE_SYMBOL_PRIMARY   = "SAP"
REFERENCE_SYMBOL_SECONDARY = "ASML"

# ═══════════════════════════════════════════════════════════════
# EARNINGS BLACKOUT FILTER
# ═══════════════════════════════════════════════════════════════
# Block trading N hours before/after earnings announcement
EARNINGS_BLACKOUT_HOURS_BEFORE = 24   # 24h before earnings
EARNINGS_BLACKOUT_HOURS_AFTER  = 4    # 4h after earnings (volatility spike)

# Earnings data source preference order
EARNINGS_SOURCE = "openbb"   # options: openbb | yahoo | manual

# ═══════════════════════════════════════════════════════════════
# FILTER FLAGS
# ═══════════════════════════════════════════════════════════════
EARNINGS_FILTER_ENABLED  = True    # Block trades around earnings
NEWS_FILTER_ENABLED      = True    # Block trades around macro news (ECB, Fed)
SENTIMENT_ENABLED        = False   # FinBERT sentiment — disabled by default
OLLAMA_ENABLED           = True    # LLM approval gate
OLLAMA_FAIL_SAFE         = True    # Block trade if LLM unavailable
OLLAMA_TIMEOUT           = 8       # seconds

# ═══════════════════════════════════════════════════════════════
# MODEL TRAINING
# ═══════════════════════════════════════════════════════════════
RETRAIN_EVERY          = 6    # Every 6 cycles (~90 min on 15min cycle)
MODEL_ENSEMBLE_TYPE    = "VotingClassifier"
XGB_N_ESTIMATORS       = 300
XGB_MAX_DEPTH          = 4
XGB_LEARNING_RATE      = 0.03
XGB_SUBSAMPLE          = 0.8
XGB_COLSAMPLE_BYTREE   = 0.8
RF_N_ESTIMATORS        = 200
RF_MAX_DEPTH           = 6
RF_MIN_SAMPLES_LEAF    = 5
LR_MAX_ITER            = 500

# ═══════════════════════════════════════════════════════════════
# TECHNICAL INDICATORS
# ═══════════════════════════════════════════════════════════════
RSI_WINDOW      = 14
RSI_FAST_WINDOW = 7
RSI_SLOW_WINDOW = 21
RSI_OVERSOLD    = 35    # Stocks slightly tighter than forex
RSI_OVERBOUGHT  = 65

EMA_SHORT  = 10
EMA_MEDIUM = 20
EMA_LONG   = 50
EMA_TREND  = 200

ADX_THRESHOLD = 25    # Strong trend threshold

BB_WINDOW  = 20
ATR_WINDOW = 14

STOCH_K_WINDOW = 14
STOCH_D_WINDOW = 3

MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

# ═══════════════════════════════════════════════════════════════
# MULTIFRAME ANALYSIS
# ═══════════════════════════════════════════════════════════════
CORRELATION_WINDOW            = 20
MULTIFRAME_TIMEFRAMES         = ["15m", "1h", "4h"]
MULTIFRAME_ALIGNMENT_THRESHOLD = 1.0

# ═══════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════
LOOKBACK_PERIOD           = "90D"
TRAINING_LOOKBACK_PERIOD  = "365D"  # More data for stocks (slower trends)
MIN_CANDLES_FOR_INDICATORS = 30
MIN_CANDLES_FOR_TRAINING   = 250

HTTP_RETRY_MAX_ATTEMPTS    = 4
HTTP_RETRY_BACKOFF_SECONDS = 5.0
RATE_LIMIT_MIN_INTERVAL    = 1.0   # IB has generous rate limits vs TradeLocker

# ═══════════════════════════════════════════════════════════════
# CACHING & PERFORMANCE
# ═══════════════════════════════════════════════════════════════
DATA_CACHE_TTL_SECONDS    = 3600   # 1 hour
SYMBOL_CACHE_TTL_SECONDS  = 60
SIGNAL_CACHE_TTL_SECONDS  = 300
CYCLE_PRELOADER_TTL_SECONDS = 600

# ═══════════════════════════════════════════════════════════════
# FILE PATHS
# ═══════════════════════════════════════════════════════════════
TRADES_FILE          = "trades.json"
TRADES_ARCHIVE_FILE  = "trades_archive.jsonl"
TRADE_ID_FILE        = "trade_id.txt"
MODEL_SAVE_PATH      = "ensemble_model.joblib"
MODEL_SCALER_PATH    = "scaler.joblib"
HEALTH_STATUS_FILE   = "/tmp/helios.status"

# ═══════════════════════════════════════════════════════════════
# TIMEOUTS & RETRIES
# ═══════════════════════════════════════════════════════════════
BOT_CYCLE_INTERVAL       = 15 * 60   # 15 minutes
TRAINING_TIMEOUT         = 300       # 5 min max for model training
API_CALL_TIMEOUT         = 30
GRACEFUL_SHUTDOWN_TIMEOUT = 10

# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════
LOG_FORMAT        = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL_DEFAULT = "INFO"

# ═══════════════════════════════════════════════════════════════
# VALIDATION & SAFETY
# ═══════════════════════════════════════════════════════════════
POSITION_RECONCILIATION_ENABLED = True
HEALTH_CHECK_ENABLED            = True
VALIDATE_CONFIG_ON_STARTUP      = True

# ═══════════════════════════════════════════════════════════════
# FEATURE LIST FOR ML MODEL
# ═══════════════════════════════════════════════════════════════
FEATURES = [
    "rsi", "rsi_diff", "rsi_fast", "rsi_slow",
    "stoch_k", "stoch_d",
    "macd", "macd_signal", "macd_diff",
    "ema_dist_20", "ema_dist_50", "ema_cross",
    "ema_dist_200",
    "adx", "adx_pos", "adx_neg",
    "bb_width", "bb_pos", "atr_pct",
    "price_pos", "close_pct", "close_pct_3", "close_pct_5", "close_pct_10",
    "roc_5", "roc_10", "roc_20",
    "volatility_10", "volatility_20",
    "body_size", "upper_shadow", "lower_shadow", "is_bullish",
    "vol_ratio", "doji", "hammer",
    "month", "week",
    "corr_vs_ref_20",   # Correlation vs reference symbol
]
