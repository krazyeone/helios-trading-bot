# 🇪🇺 HELIOS — European Stock Trading Bot

> AI-powered algorithmic trading system for European equity markets via Interactive Brokers

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![IBKR](https://img.shields.io/badge/Broker-Interactive%20Brokers-red)
![AI](https://img.shields.io/badge/AI-Dual%20LLM%20Gate-purple)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)

HELIOS (**H**igh-frequency **E**uropean **L**isted **I**ntelligent **O**perations **S**ystem) is a fully automated trading bot covering **45 European blue-chip stocks** across **7 exchanges**. A dual-LLM gate validates every signal before execution. Multi-layer filters block trading around earnings, macro events, and outside market hours.

**Version:** 1.0.0  
**Broker:** IBKR (Interactive Brokers) via `ib_insync`  
**Markets:** XETRA · Euronext Paris · Euronext Amsterdam · Borsa Italiana · Bolsa Madrid · SIX Swiss Exchange · LSE

---

## Exchanges Covered

| Exchange | Country | Code | Hours (local) |
|---|---|---|---|
| XETRA / Deutsche Börse | Germany | XETRA | 09:00–17:30 CET |
| Euronext Paris | France | SBF | 09:00–17:35 CET |
| Euronext Amsterdam | Netherlands | AMS | 09:00–17:30 CET |
| Borsa Italiana | Italy | BVME | 09:00–17:30 CET |
| Bolsa de Madrid | Spain | BM | 09:00–17:35 CET |
| SIX Swiss Exchange | Switzerland | SWX | 09:00–17:30 CET |
| London Stock Exchange | UK | LSE | 08:00–16:30 GMT |

---

## Quick Start

```bash
cd /home/george/stock_bot_eu

# 1. Install dependencies
pip install -r requirements.txt --break-system-packages

# 2. Configure
cp .env.example .env
nano .env   # fill in IB port, Telegram token, etc.

# 3. Start TWS or IB Gateway (paper account, port 7497)

# 4. Run
python3 helios_bot.py

# 5. Background daemon
nohup python3 helios_bot.py > /dev/null 2>&1 &
echo $! > helios.pid
```

---

## Architecture — 15-Minute Cycle

```
┌─ Market Hours Check (07:00–16:00 UTC, Mon–Fri)
│  └─ Skip if closed
├─ Risk Halt Check (daily loss/profit limits)
├─ Portfolio Value refresh (IBKR account equity)
├─ Open Position Management (breakeven, timeout, daily close)
└─ Symbol Scan (DEFAULT_SCAN_SYMBOLS)
   ├─ Fetch OHLC (ib_insync reqHistoricalData)
   ├─ Compute 30+ indicators (RSI, MACD, ADX, EMA, BB, ATR, Stoch)
   ├─ Multiframe signal (15m / 1h / 4h alignment)
   ├─ Ensemble ML predict (XGBoost + RF + LR, soft vote)
   └─ Filter Chain:
      1. MarketHoursFilter  — EU open?
      2. EarningsFilter     — earnings blackout? (±24h/±4h)
      3. EuropeanMacroFilter — ECB / CPI / NFP window?
      4. LLM (Ollama)       — qwen2.5:7b (BUY) / hermes3:8b (SELL)
      └─ Execute via IBOrderManager (bracket order: market + SL + TP)
```

---

## Configuration

**Key constants** (edit `constants.py`):

| Setting | Default | Description |
|---|---|---|
| `MIN_CONFIDENCE` | 0.65 | Min ML confidence to trade |
| `RISK_PER_TRADE_PCT` | 1.0 | % of portfolio at risk per trade |
| `DAILY_LOSS_LIMIT_PCT` | 2.0 | Halt if daily loss exceeds this |
| `MAX_OPEN_TRADES` | 4 | Max concurrent positions |
| `EARNINGS_BLACKOUT_HOURS_BEFORE` | 24 | Block before earnings |
| `EARNINGS_BLACKOUT_HOURS_AFTER` | 4 | Block after earnings |
| `MARKET_OPEN_HOUR_UTC` | 7 | Trading window start |
| `MARKET_CLOSE_HOUR_UTC` | 16 | Trading window end |

**Secrets** (`.env`):
- `IB_PORT` — 7497 (paper) or 7496 (live)
- `LIVE_TRADING` — set `true` only for real money
- `TELEGRAM_TOKEN` / `TELEGRAM_CHAT_ID`
- `ANTHROPIC_API_KEY` — Claude guardrail
- `FMP_API_KEY` — Financial Modeling Prep for earnings calendar

---

## Adding Symbols

Edit `SYMBOLS` dict in `constants.py`:

```python
SYMBOLS = {
    "ADS": {"conid": 12345678, "exchange": "XETRA", "currency": "EUR", "sector": "Consumer"},
    ...
}
```

**Finding conid:** Use IBKR TWS Contract Search or:
```python
from ib_insync import IB, Stock
ib = IB(); ib.connect('127.0.0.1', 7497, clientId=99)
contracts = ib.qualifyContracts(Stock('ADS', 'XETRA', 'EUR'))
print(contracts[0].conId)
```

---

## File Structure

```
stock_bot_eu/
├── helios_bot.py          ← Main entry point
├── constants.py           ← All thresholds + EU symbols
├── config.py              ← .env reader, CONFIG dict
├── modules/
│   ├── execution.py       ← IBOrderManager (ib_insync bracket orders)
│   ├── filters.py         ← MarketHours + EarningsFilter + MacroFilter
│   ├── indicators.py      ← 30+ technical indicators
│   ├── signals.py         ← Multiframe alignment score
│   ├── confluence.py      ← Confluence scoring
│   ├── data_management.py ← OHLC cache
│   └── kelly_sizing.py    ← Position sizing
├── helpers/
│   ├── ollama_stock_gate.py ← LLM dual-model gate
│   ├── claude_guardrail.py  ← Rule-based fast filter
│   ├── portfolio_manager.py ← Correlation-based position limits
│   └── llm_logger.py        ← SQLite LLM decision log
├── database/              ← SQLAlchemy trade history
├── logs/                  ← helios_bot.log, helios_warnings.log
├── models/                ← Saved ensemble models (.joblib)
├── .env.example           ← Config template
├── requirements.txt
└── README.md
```

---

## Monitoring

```bash
# Live logs
tail -n 100 helios_bot.log

# Today's signals
grep "signal=" helios_bot.log | grep "$(date +%Y-%m-%d)"

# Filter rejections
grep "REJECTED" helios_bot.log | tail -30

# IBKR connection status
grep "IBKR" helios_bot.log | tail -10

# Earnings filter activity
grep "EARNINGS\|EarningsFilter" helios_bot.log | tail -20
```

---

## Safety Notes

- Default is **paper trading** (port 7497)
- Set `LIVE_TRADING=true` + `IB_PORT=7496` in `.env` only for live account
- Daily loss halt at -2% prevents runaway losses
- Earnings blackout (±24h / ±4h) prevents trading into announcements
- Market hours filter ensures no pre/post-market fills
- Max 4 concurrent positions with correlation check

---

## Signal Pipeline

```
Market Data → Technical Indicators → Multi-timeframe Confluence
                                              ↓
                                  Earnings Blackout (±24h, FMP API)
                                  Market Hours (07:15–15:45 UTC)
                                  Macro Events (ECB/Fed/CPI/NFP/IFO)
                                              ↓
                                  Dual-LLM Gate
                                  ├── BUY  → qwen2.5:7b validates
                                  └── SELL → hermes3:8b validates
                                              ↓
                                  Kelly Sizing → Bracket Order (SL + TP)
                                              ↓
                                  IBKR Execution via ib_insync
```

## Key Features

- **Dual-LLM validation** — separate AI models for BUY and SELL, running locally via Ollama/MLX
- **Bracket orders** — every trade entered with automatic Stop Loss + Take Profit
- **Earnings blackout** — no trading ±24h around earnings (FMP API + yfinance fallback, 6h cache)
- **Macro filter** — blocks entries around ECB, Fed, CPI, NFP, IFO announcements
- **Kelly criterion** — dynamic position sizing based on historical edge
- **Full audit trail** — every LLM decision logged to SQLite via SQLAlchemy
- **Telegram notifications** — real-time trade alerts

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Broker | `ib_insync` (IBKR TWS/Gateway API) |
| LLM inference | Ollama (local) / MLX (Apple Silicon) |
| Database | SQLAlchemy + SQLite |
| Technical analysis | Custom (EMA, RSI, ATR, MACD, Bollinger, candlestick patterns) |
| ML | LSTM price prediction |
| Data sources | IBKR live data, FMP API, yfinance |

## Quick Start

```bash
git clone https://github.com/yourusername/helios-trading-bot.git
cd helios-trading-bot

pip install -r requirements.txt
cp .env.example .env   # fill in your API keys

# IBKR TWS or Gateway must be running on localhost
python3 helios_bot.py
```

## Configuration

All secrets in `.env` — never committed:

```env
IB_HOST=127.0.0.1
IB_PORT=7497          # 7497=paper, 7496=live
IB_PAPER=true
TELEGRAM_TOKEN=...
TELEGRAM_CHAT_ID=...
FMP_API_KEY=...
OLLAMA_URL=http://localhost:11434
```

---

*7 exchanges · 45 stocks · AI-validated signals · Production-grade risk management*
