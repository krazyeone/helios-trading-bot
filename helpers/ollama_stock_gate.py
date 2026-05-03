"""
HELIOS — MLX LLM Gate for European Stocks

LLM approval gate for stock signals via Mac Mini MLX server (OpenAI-compatible, port 8080):
  - Single model (Qwen3.5-9B) handles both BUY and SELL signals

Primary: Mac Mini LAN (192.168.0.242:8080)
Fallback: Mac Mini Tailscale (100.107.29.124:8080)
"""

import logging
import requests
import json

log = logging.getLogger(__name__)

MLX_MODEL = "/Users/opreageorge/mlx_models/qwen3.5-9b-4bit"


class OllamaStockGate:
    """LLM-based approval gate for HELIOS stock signals."""

    # Context template for European stock analysis
    PROMPT_TEMPLATE = """You are a professional European equities trader.
Evaluate this trading signal:

Symbol: {symbol}
Exchange: {exchange}
Signal: {signal}
Confidence: {confidence:.0%}

Rules for APPROVAL:
- Confidence >= 65% for BUY, >= 60% for SELL
- Not a weekend or public holiday
- Signal direction aligns with basic momentum

Respond with exactly: APPROVE or REJECT, followed by one short reason.
Example: APPROVE - Strong momentum on XETRA blue chip
Example: REJECT - Confidence too low for current volatility
"""

    def __init__(
        self,
        url_primary:  str = "http://192.168.0.242:8080",   # Mac Mini LAN
        url_fallback: str = "http://100.107.29.124:8080",   # Mac Mini Tailscale
        model:        str = MLX_MODEL,
        timeout:      int = 8,
    ):
        self.url_primary  = url_primary.rstrip("/")
        self.url_fallback = url_fallback.rstrip("/")
        self.model        = model
        self.timeout      = timeout

    def _call_mlx(self, url: str, prompt: str) -> str | None:
        """Send a prompt to MLX server (OpenAI-compatible) and return the response text."""
        try:
            resp = requests.post(
                f"{url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            log.debug(f"[HELIOS] MLX call to {url} failed: {e}")
        return None

    def approve(self, symbol: str, signal: str, confidence: float, exchange: str = "") -> dict:
        """
        Ask MLX LLM whether to approve this stock signal.

        Args:
            symbol:     Ticker (e.g. 'SAP')
            signal:     'buy' or 'sell'
            confidence: 0-1
            exchange:   Exchange name (e.g. 'XETRA')

        Returns:
            {"approved": bool, "reason": str, "model": str}
        """
        prompt = self.PROMPT_TEMPLATE.format(
            symbol     = symbol,
            exchange   = exchange or "EU Exchange",
            signal     = signal.upper(),
            confidence = confidence,
        )

        # Try primary (Mac Mini LAN), then fallback (Tailscale)
        for url, label in [
            (self.url_primary,  "LAN"),
            (self.url_fallback, "Tailscale"),
        ]:
            response = self._call_mlx(url, prompt)
            if response:
                approved = response.upper().startswith("APPROVE")
                reason   = response.split("-", 1)[-1].strip() if "-" in response else response
                log.info(
                    f"[HELIOS] MLX ({label}): {symbol} {signal.upper()} -> "
                    f"{'APPROVED' if approved else 'REJECTED'} — {reason}"
                )
                return {"approved": approved, "reason": reason, "model": f"{label}/{self.model}"}

        log.warning(f"[HELIOS] MLX unavailable for {symbol} {signal.upper()}")
        return {"approved": False, "reason": "MLX unavailable", "model": "none"}
