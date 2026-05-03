"""
Data Management Module
Handles caching, data persistence, and trade storage

Thread Safety:
- All cache classes use threading.Lock to prevent race conditions
- Critical for concurrent symbol processing (multiple threads accessing cache simultaneously)
- TradeStore uses lock for file I/O to prevent corruption
"""

import logging
import json
import os
import time
import threading
import pandas as pd
from datetime import datetime

log = logging.getLogger(__name__)


class DataCache:
    """
    Phase 4A Optimization #1 & #3: Cache price histories + DataFrames
    - Avoid re-fetching same 15m/1h/4h data multiple times per cycle
    - Cache DataFrames with indicators to avoid recomputation
    - TTL = 1 hour (or ~1 candle for 15m data)
    - Thread-safe: Uses lock to prevent concurrent access issues
    """
    def __init__(self, ttl_seconds=3600):
        self.cache = {}  # {(symbol, resolution): df}
        self.cache_time = {}  # {(symbol, resolution): timestamp}
        self.ttl = ttl_seconds
        self.lock = threading.Lock()  # Protect cache dict

    def get(self, symbol, resolution):
        """Return cached DataFrame if fresh, else None (thread-safe)"""
        key = (symbol, resolution)
        with self.lock:
            if key in self.cache:
                age = time.time() - self.cache_time[key]
                if age < self.ttl:
                    return self.cache[key].copy()  # Return fresh copy
        return None

    def set(self, symbol, resolution, df):
        """Cache DataFrame with timestamp (thread-safe)"""
        key = (symbol, resolution)
        with self.lock:
            self.cache[key] = df.copy()
            self.cache_time[key] = time.time()

    def clear_old(self):
        """Remove expired entries (thread-safe)"""
        with self.lock:
            now = time.time()
            expired = [k for k, t in self.cache_time.items() if now - t > self.ttl]
            for k in expired:
                del self.cache[k]
                del self.cache_time[k]


class SymbolCache:
    """
    Phase 4A Optimization #1: Cache multiframe data per symbol
    Store 15m, 1h, 4h for each symbol to avoid triple API calls
    - Thread-safe: Uses lock to prevent concurrent access issues
    - TTL: 300s (5 minutes) for better cache hit rate (Phase 4C optimization)
    """
    def __init__(self, ttl_seconds=300):
        self.data = {}  # {symbol: {"15m": df, "1h": df, "4h": df, "timestamp": t}}
        self.lock = threading.Lock()  # Protect cache dict
        self.ttl = ttl_seconds

    def get_all(self, symbol):
        """Return all timeframes for symbol if fresh (thread-safe)"""
        with self.lock:
            if symbol in self.data:
                if time.time() - self.data[symbol].get("timestamp", 0) < self.ttl:
                    return self.data[symbol]
        return None

    def set_all(self, symbol, df_15m, df_1h, df_4h):
        """Cache all timeframes for a symbol (thread-safe)"""
        with self.lock:
            self.data[symbol] = {
                "15m": df_15m,
                "1h": df_1h,
                "4h": df_4h,
                "timestamp": time.time()
            }

    def clear_old(self):
        """Remove stale symbols (thread-safe)"""
        with self.lock:
            now = time.time()
            expired = [s for s, d in self.data.items() if now - d["timestamp"] > self.ttl]
            for s in expired:
                del self.data[s]


class SignalCache:
    """
    Phase 4B Optimization #2: Cache reference symbol data for correlation features
    Avoid duplicate API calls for the same reference symbol within 5 minutes
    - Thread-safe: Uses lock to prevent concurrent API fetch + cache write collisions
    """
    def __init__(self, ttl_seconds=300):  # 5-min TTL
        self.cache = {}  # {(ref_id, resolution): df}
        self.timestamps = {}  # {(ref_id, resolution): timestamp}
        self.ttl = ttl_seconds
        self.lock = threading.Lock()  # Protect cache dict

    def get_ref_data(self, tl, ref_id, resolution="15m"):
        """
        Return cached reference symbol data or fetch fresh (thread-safe).

        Args:
            ib: IBKR ib_insync IB instance
            ref_id: Instrument ID of reference symbol
            resolution: "15m", "1h", "4h"

        Returns:
            DataFrame with reference data, or None if fetch fails
        """
        key = (ref_id, resolution)
        now = time.time()

        # Check cache (thread-safe read)
        with self.lock:
            if key in self.cache and now - self.timestamps[key] < self.ttl:
                log.debug(f"SignalCache hit for ref_id={ref_id}, resolution={resolution}")
                return self.cache[key]

        # Cache miss — fetch fresh (API call outside lock to avoid blocking others)
        try:
            log.debug(f"SignalCache miss for ref_id={ref_id} — fetching {resolution} data")
            df = tl.get_price_history(ref_id, resolution=resolution, lookback_period="60D")
            if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
                # Store in cache (thread-safe write)
                with self.lock:
                    self.cache[key] = df
                    self.timestamps[key] = now
                return df
            else:
                return None
        except Exception as e:
            log.warning(f"SignalCache fetch failed for ref_id={ref_id}: {e}")
            return None

    def clear_old(self):
        """Remove expired cache entries (thread-safe)"""
        with self.lock:
            now = time.time()
            expired = [k for k, t in self.timestamps.items() if now - t > self.ttl]
            for k in expired:
                del self.cache[k]
                del self.timestamps[k]


class CyclePreloader:
    """
    Phase 4B Optimization #3: Preload all symbols' multiframe data at cycle start
    Batch fetch 15m/1h/4h for all symbols to maximize cache hit rate (~95% vs ~30%)
    - Thread-safe: Uses lock to protect cache during preload operations
    """
    def __init__(self, tl, symbols, ttl_seconds=900):  # 15-min TTL (matches cycle interval)
        self.tl = tl
        self.symbols = symbols
        self.symbol_cache = {}  # {symbol: {"15m": df, "1h": df, "4h": df, "timestamp": t}}
        self.fetch_time = {}    # {symbol: last_fetch_time}
        self.ttl = ttl_seconds
        self.lock = threading.Lock()  # Protect cache during preload

    def preload_all_timeframes(self):
        """
        Fetch all symbols' 15m/1h/4h data at cycle start (thread-safe).
        Only re-fetches if data is older than TTL.
        """
        now = time.time()
        preload_count = 0
        cache_hit_count = 0

        with self.lock:
            for symbol, inst_id in self.symbols.items():
                # Check if already fresh
                if symbol in self.fetch_time and now - self.fetch_time[symbol] < self.ttl:
                    cache_hit_count += 1
                    continue  # Already fresh

                # Fetch all three timeframes
                try:
                    log.debug(f"Preloading {symbol} multiframe data...")
                    self.symbol_cache[symbol] = {
                        "15m": self.tl.get_price_history(inst_id, "15m", "20D"),
                        "1h":  self.tl.get_price_history(inst_id, "1h", "20D"),
                        "4h":  self.tl.get_price_history(inst_id, "4h", "20D"),
                    }
                    self.fetch_time[symbol] = now
                    preload_count += 1
                except Exception as e:
                    log.debug(f"Preload failed for {symbol}: {e}")

            if preload_count > 0 or cache_hit_count > 0:
                hit_rate = cache_hit_count / len(self.symbols) * 100 if len(self.symbols) > 0 else 0
                log.debug(f"Preload: fetched {preload_count}, cache hits {cache_hit_count} ({hit_rate:.0f}%)")

    def get_timeframe(self, symbol, resolution):
        """Retrieve preloaded data for a symbol and timeframe (thread-safe)"""
        with self.lock:
            if symbol in self.symbol_cache:
                return self.symbol_cache[symbol].get(resolution)
        return None


class TradeStore:
    """
    Centralized trade persistence layer (thread-safe).
    Handles loading, saving, and archiving trades to disk.

    CRITICAL: Uses lock to prevent:
    - Two threads writing to trades.json simultaneously (file corruption)
    - One thread reading while another writes (stale data)
    - Race conditions in trade state management
    """
    def __init__(self, trades_file="trades.json", archive_file="trades_archive.jsonl"):
        self.trades_file = trades_file
        self.archive_file = archive_file
        self.trades = {}  # In-memory trades dict
        self.lock = threading.Lock()  # Protect trades dict and file I/O
        self._load()

    def _load(self):
        """Load trades from disk on initialization (thread-safe)"""
        with self.lock:
            if os.path.exists(self.trades_file):
                try:
                    with open(self.trades_file) as f:
                        self.trades = json.load(f)
                    log.info(f"Loaded {len(self.trades)} open trades from {self.trades_file}")
                except Exception as e:
                    log.warning(f"Could not load trades: {e}")
                    self.trades = {}

    def save(self, symbol, trade_data):
        """Save/update a trade in memory and persist to disk (thread-safe)"""
        with self.lock:
            self.trades[symbol] = trade_data
            self._persist()
        log.info(f"Trade saved: {symbol}")

    def delete(self, symbol):
        """Remove a trade from memory and disk (thread-safe)"""
        with self.lock:
            if symbol in self.trades:
                del self.trades[symbol]
                self._persist()
        log.info(f"Trade deleted: {symbol}")

    def archive(self, trade_data):
        """Append a closed trade to archive file (JSONL format, thread-safe)"""
        try:
            trade_data["archived_at"] = datetime.now().isoformat()
            # Lock for file append operation
            with self.lock:
                with open(self.archive_file, "a") as f:
                    f.write(json.dumps(trade_data) + "\n")
            log.info(f"Trade archived to {self.archive_file}")
        except Exception as e:
            log.warning(f"Could not archive trade: {e}")

    def get_all(self):
        """Return in-memory trades dictionary (thread-safe copy)"""
        with self.lock:
            return self.trades.copy()

    def get(self, symbol):
        """Get a specific trade (thread-safe)"""
        with self.lock:
            return self.trades.get(symbol)

    def _persist(self):
        """Sync trades to disk (MUST be called within lock)"""
        try:
            with open(self.trades_file, "w") as f:
                json.dump(self.trades, f, indent=2)
        except Exception as e:
            log.error(f"Could not persist trades to disk: {e}")
