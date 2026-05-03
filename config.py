"""
HELIOS Configuration

Reads .env and builds CONFIG dict for the bot.
All secrets (API keys, passwords) live in .env — never committed to Git.
"""

import os
import logging
from dotenv import load_dotenv

log = logging.getLogger(__name__)

load_dotenv()


def validate_config(config: dict) -> bool:
    """Validate that all required config values are set."""
    required = [
        "TELEGRAM_TOKEN",
        "TELEGRAM_CHAT_ID",
    ]
    missing = [k for k in required if not config.get(k)]
    if missing:
        log.error(f"[HELIOS] Missing required config: {missing}")
        return False
    return True


def build_config() -> dict:
    """Build and return the runtime config dict."""
    config = {
        # ── IBKR connection ──────────────────────────────────────
        "IB_HOST":      os.getenv("IB_HOST", "127.0.0.1"),
        "IB_PORT":      int(os.getenv("IB_PORT", "7497")),      # 7497=paper, 7496=live
        "IB_CLIENT_ID": int(os.getenv("IB_CLIENT_ID", "10")),
        "IB_PAPER":     os.getenv("IB_PAPER", "true").lower() == "true",

        # ── Telegram ─────────────────────────────────────────────
        "TELEGRAM_TOKEN":   os.getenv("TELEGRAM_TOKEN", ""),
        "TELEGRAM_CHAT_ID": os.getenv("TELEGRAM_CHAT_ID", ""),

        # ── Anthropic (Claude guardrail) ─────────────────────────
        "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", ""),

        # ── MLX LLM gate (OpenAI-compatible, port 8080) ───────────
        "OLLAMA_URL":         os.getenv("OLLAMA_URL", "http://192.168.0.242:8080"),
        "OLLAMA_URL_FALLBACK": os.getenv("OLLAMA_URL_FALLBACK", "http://100.107.29.124:8080"),
        "OLLAMA_MODEL":      os.getenv("OLLAMA_MODEL", "/Users/opreageorge/mlx_models/qwen3.5-9b-4bit"),

        # ── Earnings data ─────────────────────────────────────────
        # Optional: Financial Modeling Prep API key for EU earnings calendar
        "FMP_API_KEY": os.getenv("FMP_API_KEY", ""),

        # ── Email (optional) ──────────────────────────────────────
        "EMAIL_FROM":     os.getenv("EMAIL_FROM", ""),
        "EMAIL_TO":       os.getenv("EMAIL_TO", ""),
        "EMAIL_PASSWORD": os.getenv("EMAIL_PASSWORD", ""),
        "SMTP_SERVER":    os.getenv("SMTP_SERVER", "smtp.gmail.com"),
        "SMTP_PORT":      int(os.getenv("SMTP_PORT", "587")),

        # ── Runtime flags ─────────────────────────────────────────
        "LIVE_TRADING": os.getenv("LIVE_TRADING", "false").lower() == "true",
        "DRY_RUN":      os.getenv("DRY_RUN", "false").lower() == "true",
    }

    if config["LIVE_TRADING"]:
        log.warning("[HELIOS] *** LIVE TRADING ENABLED — real money at risk! ***")
    else:
        log.info("[HELIOS] Paper trading mode (IB paper account).")

    return config


# Module-level singleton for easy import
CONFIG = build_config()
