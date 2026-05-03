# CLAUDE.md — HELIOS European Stock Bot

## Quick Commands

```bash
cd "/home/george/Stock Europe Bot"

# Start / stop
python3 helios_bot.py
kill $(cat helios.pid)

# Logs
tail -n 100 logs/helios_bot.log
grep "REJECTED\|APPROVED" logs/helios_bot.log | tail -30
grep "EARNINGS" logs/helios_bot.log | tail -20

# Test IBKR connection
python3 -c "from ib_insync import IB; ib=IB(); ib.connect('127.0.0.1',7497,clientId=99); print(ib.isConnected()); ib.disconnect()"

# Install dependencies
pip install -r requirements.txt --break-system-packages
```

---

## Project Identity

- **Name:** HELIOS (High-frequency European Listed Intelligent Operations System)
- **Version:** 1.0.0
- **Entry point:** `helios_bot.py` (class `HeliosBot`)
- **Broker:** Interactive Brokers via `ib_insync`
- **No dependency on TradeLocker or forex_bot**

---

## Architecture

### Entry Point
`helios_bot.py` — `HeliosBot` class. `run()` starts the cycle loop.
`run_cycle()` is called every 15 minutes. Checks market hours first.

### Key Modules (adapted)

| Module | What changed vs original |
|---|---|
| `modules/execution.py` | Full rewrite — ib_insync bracket orders, Stock contracts, shares not lots |
| `modules/filters.py` | Full rewrite — MarketHoursFilter, EarningsFilter, EuropeanMacroFilter |
| `constants.py` | Full rewrite — EU symbols (XETRA, SBF, AMS, BVME, BM, SWX, LSE), market hours UTC |
| `config.py` | Full rewrite — IBKR config (no TradeLocker), FMP earnings key |
| `helpers/ollama_stock_gate.py` | New — dual-model gate adapted for equity prompts |

### Unchanged modules (copied from forex_bot)

`indicators.py`, `signals.py`, `confluence.py`, `kelly_sizing.py`,
`data_management.py`, `metrics.py`, `order_queue.py`,
`candlestick_patterns.py`, `smart_hedging.py`,
`helpers/claude_guardrail.py`, `helpers/llm_logger.py`,
`helpers/portfolio_manager.py`, `helpers/resilience_utils.py`,
`database/` (all files)

---

## IBKR specifics

- **Paper port:** 7497 (TWS paper) or 4002 (IB Gateway paper)
- **Live port:** 7496 (TWS live) or 4001 (IB Gateway live)
- **Contracts:** `Stock(symbol, exchange, currency)` — must call `ib.qualifyContracts()`
- **Orders:** `ib.bracketOrder(action, quantity, limitPrice, stopLossPrice)` — returns 3-order tuple
- **Positions:** `ib.positions()` → list of Position objects
- **Account:** `ib.accountValues()` → filter by tag="NetLiquidation"

## Earnings Filter

- Source priority: FMP API (if key set) → yfinance fallback
- Blackout: 24h before, 4h after announcement
- Fail behavior: fail-open for missing data (don't block permanently)
- Cache: 6h per symbol

## Market Hours

- Trading window: 07:00 UTC (with 15min buffer) to 16:00 UTC (minus 15min buffer)
- = effectively 07:15–15:45 UTC
- No weekend trading
- All EU exchanges are within this window

## Adding a New Symbol

1. Find IBKR conid: TWS > Contract Details OR `ib.qualifyContracts(Stock(...))`
2. Add to `SYMBOLS` dict in `constants.py`
3. Optionally add to `DEFAULT_SCAN_SYMBOLS` for inclusion in default cycle

## Model Selection

- **Sonnet:** trading logic, IBKR API, filter chains, risk management
- **Haiku:** test scripts, boilerplate, minor fixes
