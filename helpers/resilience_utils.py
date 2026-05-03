"""
Resilience utilities for forex/stock trading bots
- Retry logic with exponential backoff
- Data caching with fallback
- Graceful error handling
"""

import time
import logging
import json
import os
from pathlib import Path
from functools import wraps
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def retry_with_backoff(max_retries=5, base_delay=2, max_delay=60):
    """
    Decorator: retry function with exponential backoff

    Usage:
        @retry_with_backoff(max_retries=3, base_delay=2)
        def fetch_data():
            return requests.get(url).json()
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.error(f"[{func.__name__}] Failed after {max_retries} attempts: {e}")
                        raise

                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.warning(
                        f"[{func.__name__}] Attempt {attempt + 1}/{max_retries} failed. "
                        f"Retrying in {delay}s... Error: {e}"
                    )
                    time.sleep(delay)
        return wrapper
    return decorator


class DataCache:
    """
    Simple disk-based cache with TTL

    Usage:
        cache = DataCache("/tmp/bot_cache", ttl_hours=1)
        data = cache.get("nasdaq_data")
        if data is None:
            data = fetch_new_data()
            cache.set("nasdaq_data", data)
    """
    def __init__(self, cache_dir: str, ttl_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_hours * 3600

    def get(self, key: str) -> Optional[dict]:
        """Get cached data if fresh, else None"""
        cache_file = self.cache_dir / f"{key}.json"
        if not cache_file.exists():
            return None

        try:
            stat = cache_file.stat()
            age = time.time() - stat.st_mtime

            if age > self.ttl_seconds:
                logger.info(f"[Cache] {key} expired (age: {age:.0f}s, TTL: {self.ttl_seconds}s)")
                return None

            with open(cache_file) as f:
                data = json.load(f)
                logger.debug(f"[Cache] HIT: {key} (age: {age:.0f}s)")
                return data
        except Exception as e:
            logger.warning(f"[Cache] Failed to read {key}: {e}")
            return None

    def set(self, key: str, data: dict):
        """Cache data with timestamp"""
        cache_file = self.cache_dir / f"{key}.json"
        try:
            with open(cache_file, 'w') as f:
                json.dump(data, f)
            logger.debug(f"[Cache] SET: {key}")
        except Exception as e:
            logger.warning(f"[Cache] Failed to write {key}: {e}")

    def clear(self, key: str = None):
        """Clear specific cache or all cache"""
        try:
            if key:
                (self.cache_dir / f"{key}.json").unlink(missing_ok=True)
            else:
                for f in self.cache_dir.glob("*.json"):
                    f.unlink()
        except Exception as e:
            logger.warning(f"[Cache] Failed to clear: {e}")


class HealthCheck:
    """
    Simple health check reporter
    Writes status to a file that can be monitored by systemd or external tools
    """
    def __init__(self, status_file: str):
        self.status_file = Path(status_file)

    def report(self, status: str, details: str = ""):
        """Report bot status"""
        try:
            payload = {
                "timestamp": time.time(),
                "status": status,  # "healthy", "degraded", "error"
                "details": details,
                "pid": os.getpid()
            }
            with open(self.status_file, 'w') as f:
                json.dump(payload, f)
        except Exception as e:
            logger.warning(f"[HealthCheck] Failed to report: {e}")


def handle_gracefully(error_description: str, on_error_callback=None):
    """
    Decorator: catch exceptions and log, don't crash

    Usage:
        @handle_gracefully("fetch market data")
        def fetch_data():
            return requests.get(url).json()
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(f"[Graceful] {error_description} failed: {e}")
                if on_error_callback:
                    on_error_callback(e)
                return None  # Return None instead of crashing
        return wrapper
    return decorator
