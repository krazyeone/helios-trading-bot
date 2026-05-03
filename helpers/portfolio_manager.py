"""
Portfolio Manager — evită tranzacții corelate
"""

import logging
log = logging.getLogger(__name__)

# Corelații cunoscute între perechi
CORRELATIONS = {
    ("EURUSD", "GBPUSD"):  0.85,
    ("EURUSD", "EURGBP"):  0.72,
    ("GBPUSD", "EURGBP"):  0.78,
    ("EURUSD", "EURJPY"):  0.45,
    ("GBPUSD", "EURJPY"):  0.40,
    ("EURGBP", "EURJPY"):  0.35,
    ("EURUSD", "XAUUSD"):  0.15,
    ("GBPUSD", "XAUUSD"):  0.10,
    ("EURJPY", "XAUUSD"):  0.20,
}

MAX_CORRELATION = 0.60  # SAFETY: blocat dacă corelație > 60% (reduced from 70%)

def get_correlation(sym1: str, sym2: str) -> float:
    """Returnează corelația dintre două simboluri."""
    key1 = (sym1, sym2)
    key2 = (sym2, sym1)
    if key1 in CORRELATIONS:
        return CORRELATIONS[key1]
    if key2 in CORRELATIONS:
        return CORRELATIONS[key2]
    return 0.0  # necunoscut = nu corelate

def can_open_trade(symbol: str, side: str, open_trades: dict) -> tuple[bool, str]:
    """
    Verifică dacă putem deschide un trade nou.
    open_trades: dict {symbol: {side: 'buy'/'sell', ...}}
    """
    if not open_trades:
        return True, "No open trades — OK"

    for open_sym, trade in open_trades.items():
        if open_sym == symbol:
            continue

        open_side = trade.get("side", "")
        corr      = get_correlation(symbol, open_sym)

        if corr < MAX_CORRELATION:
            continue

        # Corelație mare — verificăm direcția
        if side == open_side:
            # Aceeași direcție + corelație mare = risc dublu
            return False, (
                f"Corelație {corr:.0%} cu {open_sym} ({open_side.upper()}) "
                f"— risc dublu, blocat"
            )
        else:
            # Direcții opuse + corelație mare = hedging natural
            log.info(f"Hedge detectat: {symbol} {side} vs {open_sym} {open_side}")

    return True, "Corelație OK"

def get_portfolio_stats(open_trades: dict) -> str:
    """Statistici portofoliu curent."""
    if not open_trades:
        return "Portofoliu gol"

    buys  = [s for s, t in open_trades.items() if t.get("side") == "buy"]
    sells = [s for s, t in open_trades.items() if t.get("side") == "sell"]

    msg = f"Portofoliu: {len(open_trades)} trades\n"
    if buys:
        msg += f"  BUY: {', '.join(buys)}\n"
    if sells:
        msg += f"  SELL: {', '.join(sells)}\n"
    return msg

def rank_symbols_by_diversification(candidates: list, open_trades: dict) -> list:
    """
    Ordonează simbolurile după diversificare față de portofoliul existent.
    Simbolurile mai puțin corelate primesc prioritate.
    """
    if not open_trades:
        return candidates

    scores = []
    for symbol in candidates:
        max_corr = 0.0
        for open_sym in open_trades:
            corr     = get_correlation(symbol, open_sym)
            max_corr = max(max_corr, corr)
        scores.append((symbol, 1.0 - max_corr))  # scor mai mare = mai puțin corelat

    scores.sort(key=lambda x: x[1], reverse=True)
    return [s[0] for s in scores]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test
    open_trades = {
        "EURUSD": {"side": "buy", "entry": 1.15}
    }

    print("Test Portfolio Manager:")
    print("=" * 40)

    tests = [
        ("GBPUSD", "buy"),   # corelat, aceeași direcție → blocat
        ("GBPUSD", "sell"),  # corelat, direcție opusă → permis (hedge)
        ("XAUUSD", "buy"),   # necorelat → permis
        ("EURJPY", "buy"),   # moderat corelat → permis
        ("EURGBP", "buy"),   # corelat → blocat
    ]

    for symbol, side in tests:
        ok, reason = can_open_trade(symbol, side, open_trades)
        status = "✅ PERMIS" if ok else "❌ BLOCAT"
        print(f"{symbol} {side.upper()}: {status} — {reason}")

    print("\n" + get_portfolio_stats(open_trades))

    ranked = rank_symbols_by_diversification(
        ["EURUSD","GBPUSD","EURJPY","XAUUSD"], open_trades
    )
    print(f"Prioritate diversificare: {ranked}")
