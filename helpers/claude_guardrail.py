import logging
log = logging.getLogger(__name__)

def check_signal(symbol, side, confidence, indicators):
    try:
        rsi      = float(indicators.get("rsi", 50))
        adx      = float(indicators.get("adx", 20))
        macd     = float(indicators.get("macd", 0))
        macd_sig = float(indicators.get("macd_signal", 0))

        # MACD relative divergence — how strongly does MACD conflict?
        # < 20% = weak signal, treat as neutral
        macd_ref = max(abs(macd), abs(macd_sig), 1e-10)
        macd_div = abs(macd - macd_sig) / macd_ref

        # Commodities trend strongly and don't reverse just because RSI is extreme;
        # require higher confidence and don't let overbought/oversold excuse MACD conflicts.
        is_commodity = symbol in ("XAUUSD", "USOIL")
        min_conf = 0.60 if is_commodity else 0.48  # QUICK_WINS: 48% for forex (lowered by 2%), 60% for commodities

        if adx < 12:  # QUICK_WINS: Allow weaker trends; require ADX >= 12 instead of 20
            return False, f"ADX {adx:.1f} prea slab — piață laterală"
        if confidence < min_conf:
            return False, f"Confidence {confidence:.1%} sub minim ({min_conf:.0%} for {symbol})"

        if side == "buy":
            if rsi > 72:
                return False, f"RSI {rsi:.1f} overbought — risc reversal"
            if macd < macd_sig:
                # For commodities: RSI oversold does NOT excuse a conflicting MACD
                rsi_exemption = rsi <= 35 and not is_commodity
                if macd_div >= 0.20 and not rsi_exemption:
                    return False, f"MACD bearish (div={macd_div:.0%}, RSI={rsi:.1f}) — contra semnalului BUY"
            return True, f"BUY valid: RSI={rsi:.1f} ADX={adx:.1f} MACD={'confirmat' if macd >= macd_sig else f'slab contra (div={macd_div:.0%})'}"

        if side == "sell":
            if rsi < 28:
                return False, f"RSI {rsi:.1f} oversold — risc reversal"
            if rsi < 45:
                return False, f"RSI {rsi:.1f} sub 45 — momentum insuficient pentru SELL"
            if macd > macd_sig:
                # For commodities: RSI overbought does NOT excuse a conflicting MACD
                rsi_exemption = rsi >= 65 and not is_commodity
                if macd_div >= 0.20 and not rsi_exemption:
                    return False, f"MACD bullish (div={macd_div:.0%}, RSI={rsi:.1f}) — contra semnalului SELL"
            return True, f"SELL valid: RSI={rsi:.1f} ADX={adx:.1f} MACD={'confirmat' if macd <= macd_sig else f'slab contra (div={macd_div:.0%})'}"

        return False, "Semnal necunoscut"

    except Exception as e:
        log.warning(f"Guardrail error: {e}")
        return False, f"Eroare guardrail — respins implicit ({e})"

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Test 1: SELL with weak MACD conflict — should APPROVE
    approved, reason = check_signal("GBPUSD", "sell", 0.66, {
        "rsi": 55.5, "adx": 28.0, "macd": 0.0010, "macd_signal": 0.0009  # div=10% < 20%
    })
    print(f"[weak MACD] {'APPROVE' if approved else 'REJECT'}: {reason}")

    # Test 2: SELL with strong MACD conflict, neutral RSI — should REJECT
    approved, reason = check_signal("GBPUSD", "sell", 0.66, {
        "rsi": 55.5, "adx": 28.0, "macd": 0.0020, "macd_signal": 0.0005  # div=75%
    })
    print(f"[strong MACD, neutral RSI] {'APPROVE' if approved else 'REJECT'}: {reason}")

    # Test 3: SELL with strong MACD conflict but RSI overbought — should APPROVE
    approved, reason = check_signal("GBPUSD", "sell", 0.66, {
        "rsi": 68.0, "adx": 28.0, "macd": 0.0020, "macd_signal": 0.0005  # RSI > 65
    })
    print(f"[strong MACD, RSI overbought] {'APPROVE' if approved else 'REJECT'}: {reason}")
