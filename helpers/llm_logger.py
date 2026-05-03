"""
LLM Decision Logger — SQLite persistence for LLM gate decisions.

Each row captures:
  - The full context when LLM made its decision (indicators, confidence, reason)
  - Whether a trade was placed afterward
  - The final P&L outcome (updated when trade closes)

Mac Mini 14b analysis uses this to evaluate:
  - Is LLM consistent? (approved but lost vs rejected but would have won)
  - Which reasoning patterns correlate with profitable trades?
  - Which prompts / models need tuning?
"""

import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent / "llm_decisions.db"


def _connect():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS llm_decisions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT    NOT NULL,
                symbol          TEXT    NOT NULL,
                side            TEXT    NOT NULL,
                ensemble_conf   REAL,
                llm_model       TEXT,
                approved        INTEGER NOT NULL,
                reason          TEXT,
                override        INTEGER DEFAULT 0,
                rsi             REAL,
                macd            REAL,
                adx             REAL,
                indicators_json TEXT,
                trade_placed    INTEGER DEFAULT 0,
                trade_id        TEXT,
                outcome_pnl     REAL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_symbol ON llm_decisions(symbol)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_trade_id ON llm_decisions(trade_id)")
        conn.commit()


def log_decision(symbol: str, side: str, conf: float, indicators: dict,
                 llm_model: str, approved: bool, reason: str,
                 override: bool = False) -> int:
    """
    Log one LLM gate decision. Returns row id for later outcome update.

    Args:
        symbol:      Forex pair (EURUSD, GBPUSD, ...)
        side:        'buy' or 'sell'
        conf:        Ensemble model confidence (0-1)
        indicators:  Dict with rsi, macd, adx, etc.
        llm_model:   Model tag ('qwen2.5:7b' or 'hermes3:8b')
        approved:    LLM decision
        reason:      LLM reasoning text
        override:    True if HIGH_CONF_OVERRIDE fired
    """
    try:
        init_db()
        with _connect() as conn:
            cur = conn.execute("""
                INSERT INTO llm_decisions
                    (timestamp, symbol, side, ensemble_conf, llm_model,
                     approved, reason, override,
                     rsi, macd, adx, indicators_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                symbol, side, round(conf, 4), llm_model,
                1 if approved else 0,
                reason,
                1 if override else 0,
                indicators.get("rsi"),
                indicators.get("macd"),
                indicators.get("adx"),
                json.dumps({k: round(float(v), 6) if isinstance(v, float) else v
                            for k, v in indicators.items()})
            ))
            row_id = cur.lastrowid
            conn.commit()
        return row_id
    except Exception as e:
        log.warning(f"LLM logger: could not save decision: {e}")
        return -1


def update_outcome(row_id: int, trade_placed: bool,
                   trade_id: str = None, pnl: float = None):
    """
    Update a logged decision with the actual trade outcome.
    Called when trade is saved (trade_placed=True) or rejected (trade_placed=False).
    Called again when trade closes (pnl=actual P&L).
    """
    if row_id < 0:
        return
    try:
        init_db()
        with _connect() as conn:
            conn.execute("""
                UPDATE llm_decisions
                SET trade_placed = ?,
                    trade_id     = COALESCE(?, trade_id),
                    outcome_pnl  = COALESCE(?, outcome_pnl)
                WHERE id = ?
            """, (1 if trade_placed else 0, trade_id, pnl, row_id))
            conn.commit()
    except Exception as e:
        log.warning(f"LLM logger: could not update outcome: {e}")


def export_for_analysis(days_back: int = 30) -> list:
    """
    Export recent decisions as list of dicts for Mac Mini 14b analysis.
    Includes outcome_pnl where available.
    """
    try:
        init_db()
        from datetime import timedelta
        cutoff = (datetime.now() - timedelta(days=days_back)).isoformat()
        with _connect() as conn:
            rows = conn.execute("""
                SELECT * FROM llm_decisions
                WHERE timestamp >= ?
                ORDER BY timestamp DESC
            """, (cutoff,)).fetchall()
        return [dict(r) for r in rows]
    except Exception as e:
        log.warning(f"LLM logger: export failed: {e}")
        return []
