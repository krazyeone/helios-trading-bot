"""
SQLAlchemy ORM Models for Trading Bot

Defines the database schema for trades, signals, and execution logs.
"""

from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, JSON, ForeignKey, Text, Enum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
import enum
from database.base import Base


class TradeStatus(str, enum.Enum):
    """Trade lifecycle status."""
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"
    ERROR = "error"


class TradeAction(str, enum.Enum):
    """API actions performed on a trade."""
    OPEN = "open"
    CLOSE = "close"
    UPDATE_STOPS = "update_stops"
    CANCEL = "cancel"


class SignalType(str, enum.Enum):
    """Trading signal types."""
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


class Trade(Base):
    """
    Main trade record.

    Stores all information about a trade from open to close,
    including entry/exit points, stop loss, take profit, and P&L.
    """
    __tablename__ = "trades"

    # Primary Key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Trade Identity
    symbol = Column(String(20), nullable=False, index=True)  # e.g., "EURUSD"
    trade_id = Column(String(50), unique=True, nullable=True)  # e.g., "#0001"

    # Entry Information
    side = Column(String(10), nullable=False)  # "buy" or "sell"
    entry_price = Column(Float, nullable=False)
    lot_size = Column(Float, nullable=False)
    opened_at = Column(DateTime, nullable=False, default=func.now(), index=True)

    # Risk Management
    stop_loss = Column(Float, nullable=False)
    take_profit = Column(Float, nullable=False)
    initial_sl = Column(Float, nullable=True)  # Track SL changes
    initial_tp = Column(Float, nullable=True)

    # Exit Information
    exit_price = Column(Float, nullable=True)
    closed_at = Column(DateTime, nullable=True, index=True)
    exit_reason = Column(String(100), nullable=True)  # e.g., "TP_HIT", "SL_HIT", "MANUAL"

    # P&L Calculation
    pnl = Column(Float, nullable=True)  # Absolute P&L in currency
    pnl_pct = Column(Float, nullable=True)  # Percentage P&L

    # Status & Metadata
    status = Column(String(20), nullable=False, default="open", index=True)
    confidence = Column(Float, nullable=True)  # Entry signal confidence (0-1)
    notes = Column(Text, nullable=True)
    bot_version = Column(String(50), nullable=True)

    # Timestamps
    created_at = Column(DateTime, nullable=False, default=func.now(), index=True)
    updated_at = Column(DateTime, nullable=False, default=func.now(), onupdate=func.now())

    # Relationships
    executions = relationship("TradeExecution", back_populates="trade", cascade="all, delete-orphan")
    signals = relationship("Signal", back_populates="trade")

    def __repr__(self):
        return f"<Trade {self.trade_id or self.id}: {self.symbol} {self.side.upper()} @ {self.entry_price}>"

    def calculate_pnl(self):
        """Calculate P&L if trade is closed."""
        if self.exit_price is None:
            return None

        if self.side == "buy":
            pnl = (self.exit_price - self.entry_price) * self.lot_size
        else:  # sell
            pnl = (self.entry_price - self.exit_price) * self.lot_size

        pnl_pct = (pnl / (self.entry_price * self.lot_size)) * 100 if self.entry_price else 0
        return pnl, pnl_pct

    def update_stops(self, new_sl: float, new_tp: float):
        """Update stop loss and take profit."""
        self.stop_loss = new_sl
        self.take_profit = new_tp
        self.updated_at = func.now()


class Signal(Base):
    """
    Trading signal record.

    Stores signals that trigger trades, including analysis data
    and reasoning for debugging/backtesting.
    """
    __tablename__ = "signals"

    # Primary Key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Signal Identity
    symbol = Column(String(20), nullable=False, index=True)
    signal_type = Column(String(10), nullable=False)  # "buy", "sell", "hold"
    timeframe = Column(String(10), nullable=False)  # "15m", "1h", "4h"

    # Signal Strength
    confidence = Column(Float, nullable=False)  # 0-1
    alignment_score = Column(Float, nullable=True)  # Multiframe alignment

    # Analysis Data
    indicators_data = Column(JSON, nullable=True)  # RSI, MACD, EMA, etc. as JSON
    rsi = Column(Float, nullable=True)
    macd = Column(Float, nullable=True)
    adx = Column(Float, nullable=True)
    ema_dist_200 = Column(Float, nullable=True)

    # Source Information
    model_version = Column(String(50), nullable=True)
    sentiment_score = Column(Float, nullable=True)  # FinBERT sentiment
    news_relevant = Column(Boolean, default=True)

    # Relationship to Trade
    trade_id = Column(Integer, ForeignKey("trades.id"), nullable=True)
    trade = relationship("Trade", back_populates="signals")

    # Timestamps
    created_at = Column(DateTime, nullable=False, default=func.now(), index=True)

    def __repr__(self):
        return f"<Signal {self.symbol} {self.signal_type}: {self.confidence:.2f}>"


class TradeExecution(Base):
    """
    Trade execution log.

    Records every API call and action performed on a trade
    for audit trail, debugging, and compliance.
    """
    __tablename__ = "trade_executions"

    # Primary Key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Relationship
    trade_id = Column(Integer, ForeignKey("trades.id"), nullable=False, index=True)
    trade = relationship("Trade", back_populates="executions")

    # Action Details
    action = Column(String(20), nullable=False)  # "open", "close", "update_stops"
    status = Column(String(20), nullable=False)  # "pending", "success", "failed"

    # Request/Response
    request_data = Column(JSON, nullable=True)
    response_data = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)

    # Timestamps
    created_at = Column(DateTime, nullable=False, default=func.now(), index=True)
    executed_at = Column(DateTime, nullable=True)

    def __repr__(self):
        return f"<Execution trade_{self.trade_id} {self.action}: {self.status}>"


class DailyStats(Base):
    """
    Daily trading statistics.

    Pre-calculated metrics for performance monitoring and analysis.
    """
    __tablename__ = "daily_stats"

    # Primary Key
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Date
    date = Column(DateTime, nullable=False, unique=True, index=True)

    # Trading Activity
    trades_opened = Column(Integer, default=0)
    trades_closed = Column(Integer, default=0)
    trades_total = Column(Integer, default=0)

    # P&L
    daily_pnl = Column(Float, default=0.0)
    daily_pnl_pct = Column(Float, default=0.0)
    win_count = Column(Integer, default=0)
    loss_count = Column(Integer, default=0)
    win_rate = Column(Float, nullable=True)  # win_count / (win_count + loss_count)

    # Risk Metrics
    max_dd = Column(Float, nullable=True)  # Maximum drawdown
    avg_trade_pnl = Column(Float, nullable=True)

    # Timestamps
    created_at = Column(DateTime, nullable=False, default=func.now())

    def __repr__(self):
        return f"<DailyStats {self.date.date()}: PnL {self.daily_pnl_pct:.2f}%, {self.win_rate*100:.1f}% WR>"
