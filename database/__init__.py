"""
Trading Bot Database Module

Provides SQLAlchemy ORM models and repository pattern for database operations.

Usage:
    from database import init_db, get_db, TradeRepository, Analytics

    # Initialize
    db = init_db("sqlite:///trading_bot.db")

    # Use repository
    with db as session:
        trade_repo = TradeRepository(session)
        trade = trade_repo.create(
            symbol="EURUSD",
            side="buy",
            entry_price=1.0850,
            lot_size=1.0,
            stop_loss=1.0820,
            take_profit=1.0900,
        )

        # Close trade
        trade_repo.close(trade.id, exit_price=1.0900, exit_reason="TP_HIT")

        # Analytics
        analytics = Analytics(session)
        metrics = analytics.get_performance_metrics()
"""

from database.base import Database, DatabaseConfig, init_db, get_db
from database.models import Trade, Signal, TradeExecution, DailyStats, TradeStatus, TradeAction, SignalType
from database.repositories import TradeRepository, SignalRepository, ExecutionRepository, Analytics

__all__ = [
    "Database",
    "DatabaseConfig",
    "init_db",
    "get_db",
    "Trade",
    "Signal",
    "TradeExecution",
    "DailyStats",
    "TradeStatus",
    "TradeAction",
    "SignalType",
    "TradeRepository",
    "SignalRepository",
    "ExecutionRepository",
    "Analytics",
]
