"""
Repository Pattern for Database Operations

Provides clean, high-level CRUD operations for all entities.
Abstracts away SQLAlchemy details from business logic.
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Tuple
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, and_

from database.models import Trade, Signal, TradeExecution, DailyStats, TradeStatus

log = logging.getLogger(__name__)


class TradeRepository:
    """CRUD operations for trades."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        confidence: float = 0.5,
        trade_id: str = None,
        bot_version: str = None,
    ) -> Trade:
        """Create and save a new trade."""
        if bot_version is None:
            bot_version = "unknown"
        trade = Trade(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            lot_size=lot_size,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            trade_id=trade_id,
            bot_version=bot_version,
            status="open",
        )
        self.session.add(trade)
        self.session.commit()
        log.info(f"Trade created: {trade}")
        return trade

    def get_by_id(self, trade_id: int) -> Optional[Trade]:
        """Get trade by database ID."""
        return self.session.query(Trade).filter(Trade.id == trade_id).first()

    def get_by_trade_id(self, trade_id: str) -> Optional[Trade]:
        """Get trade by trade ID (e.g., '#0001')."""
        return self.session.query(Trade).filter(Trade.trade_id == trade_id).first()

    def get_open_trades(self) -> List[Trade]:
        """Get all open trades."""
        return self.session.query(Trade).filter(
            Trade.status == "open"
        ).order_by(desc(Trade.opened_at)).all()

    def get_by_symbol(self, symbol: str) -> List[Trade]:
        """Get all trades for a symbol (open + closed)."""
        return self.session.query(Trade).filter(
            Trade.symbol == symbol
        ).order_by(desc(Trade.opened_at)).all()

    def get_by_symbol_open(self, symbol: str) -> Optional[Trade]:
        """Get the open trade for a symbol (max 1)."""
        return self.session.query(Trade).filter(
            and_(Trade.symbol == symbol, Trade.status == "open")
        ).first()

    def close(
        self,
        trade_id: int,
        exit_price: float,
        exit_reason: str = "manual",
    ) -> Trade:
        """Close a trade and calculate P&L."""
        trade = self.get_by_id(trade_id)
        if not trade:
            raise ValueError(f"Trade {trade_id} not found")

        trade.exit_price = exit_price
        trade.closed_at = func.now()
        trade.exit_reason = exit_reason
        trade.status = "closed"

        # Calculate P&L
        pnl, pnl_pct = trade.calculate_pnl()
        trade.pnl = pnl
        trade.pnl_pct = pnl_pct

        self.session.commit()
        log.info(f"Trade closed: {trade} | P&L: {pnl:.2f} ({pnl_pct:.2f}%)")
        return trade

    def update_stops(self, trade_id: int, new_sl: float, new_tp: float) -> Trade:
        """Update stop loss and take profit for a trade."""
        trade = self.get_by_id(trade_id)
        if not trade:
            raise ValueError(f"Trade {trade_id} not found")

        if trade.initial_sl is None:
            trade.initial_sl = trade.stop_loss
        if trade.initial_tp is None:
            trade.initial_tp = trade.take_profit

        trade.update_stops(new_sl, new_tp)
        self.session.commit()
        log.info(f"Trade stops updated: {trade} | SL: {new_sl}, TP: {new_tp}")
        return trade

    def get_all(self, limit: int = 100, offset: int = 0) -> List[Trade]:
        """Get all trades with pagination."""
        return self.session.query(Trade).order_by(
            desc(Trade.opened_at)
        ).limit(limit).offset(offset).all()

    def get_closed_between(self, start_date: datetime, end_date: datetime) -> List[Trade]:
        """Get closed trades between two dates."""
        return self.session.query(Trade).filter(
            and_(
                Trade.status == "closed",
                Trade.closed_at >= start_date,
                Trade.closed_at <= end_date,
            )
        ).order_by(desc(Trade.closed_at)).all()

    def get_stats_by_symbol(self, symbol: str) -> Dict:
        """Get trading statistics for a symbol."""
        trades = self.session.query(Trade).filter(Trade.symbol == symbol).all()

        if not trades:
            return {}

        closed_trades = [t for t in trades if t.status == "closed"]
        if not closed_trades:
            return {"symbol": symbol, "trades_total": len(trades), "note": "No closed trades yet"}

        pnls = [t.pnl for t in closed_trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        return {
            "symbol": symbol,
            "trades_total": len(trades),
            "trades_closed": len(closed_trades),
            "trades_open": len(trades) - len(closed_trades),
            "total_pnl": sum(pnls),
            "win_count": len(wins),
            "loss_count": len(losses),
            "win_rate": len(wins) / len(closed_trades) if closed_trades else 0,
            "avg_win": sum(wins) / len(wins) if wins else 0,
            "avg_loss": sum(losses) / len(losses) if losses else 0,
            "largest_win": max(wins) if wins else 0,
            "largest_loss": min(losses) if losses else 0,
        }

    def delete(self, trade_id: int):
        """Delete a trade (use with caution)."""
        trade = self.get_by_id(trade_id)
        if trade:
            self.session.delete(trade)
            self.session.commit()
            log.warning(f"Trade deleted: {trade}")


class SignalRepository:
    """CRUD operations for signals."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        symbol: str,
        signal_type: str,
        confidence: float,
        timeframe: str = "15m",
        alignment_score: float = None,
        indicators_data: Dict = None,
        trade_id: int = None,
    ) -> Signal:
        """Create and save a signal."""
        signal = Signal(
            symbol=symbol,
            signal_type=signal_type,
            confidence=confidence,
            timeframe=timeframe,
            alignment_score=alignment_score,
            indicators_data=indicators_data,
            trade_id=trade_id,
        )
        self.session.add(signal)
        self.session.commit()
        return signal

    def get_recent(self, symbol: str, limit: int = 10) -> List[Signal]:
        """Get recent signals for a symbol."""
        return self.session.query(Signal).filter(
            Signal.symbol == symbol
        ).order_by(desc(Signal.created_at)).limit(limit).all()

    def get_all_by_date(self, date: datetime) -> List[Signal]:
        """Get all signals from a specific date."""
        start = date.replace(hour=0, minute=0, second=0)
        end = start + timedelta(days=1)
        return self.session.query(Signal).filter(
            and_(Signal.created_at >= start, Signal.created_at < end)
        ).order_by(desc(Signal.created_at)).all()


class ExecutionRepository:
    """CRUD operations for trade executions."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        trade_id: int,
        action: str,
        status: str = "pending",
        request_data: Dict = None,
        response_data: Dict = None,
    ) -> TradeExecution:
        """Log a trade execution."""
        execution = TradeExecution(
            trade_id=trade_id,
            action=action,
            status=status,
            request_data=request_data,
            response_data=response_data,
        )
        self.session.add(execution)
        self.session.commit()
        return execution

    def mark_success(self, execution_id: int, response_data: Dict = None) -> TradeExecution:
        """Mark an execution as successful."""
        execution = self.session.query(TradeExecution).get(execution_id)
        if execution:
            execution.status = "success"
            execution.executed_at = func.now()
            if response_data:
                execution.response_data = response_data
            self.session.commit()
        return execution

    def mark_failed(self, execution_id: int, error_message: str) -> TradeExecution:
        """Mark an execution as failed."""
        execution = self.session.query(TradeExecution).get(execution_id)
        if execution:
            execution.status = "failed"
            execution.executed_at = func.now()
            execution.error_message = error_message
            self.session.commit()
        return execution

    def get_by_trade(self, trade_id: int) -> List[TradeExecution]:
        """Get all executions for a trade."""
        return self.session.query(TradeExecution).filter(
            TradeExecution.trade_id == trade_id
        ).order_by(desc(TradeExecution.created_at)).all()


class Analytics:
    """High-level analytics queries."""

    def __init__(self, session: Session):
        self.session = session

    def get_daily_pnl(self, days: int = 30) -> List[Tuple[datetime, float]]:
        """Get daily P&L for the last N days."""
        cutoff = datetime.now() - timedelta(days=days)
        trades = self.session.query(Trade).filter(
            and_(Trade.status == "closed", Trade.closed_at >= cutoff)
        ).all()

        # Group by day
        daily = {}
        for trade in trades:
            day = trade.closed_at.date()
            if day not in daily:
                daily[day] = 0.0
            daily[day] += trade.pnl

        return sorted(daily.items())

    def get_performance_metrics(self) -> Dict:
        """Get overall performance metrics."""
        all_trades = self.session.query(Trade).filter(Trade.status == "closed").all()

        if not all_trades:
            return {"error": "No closed trades"}

        pnls = [t.pnl for t in all_trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        return {
            "total_trades": len(all_trades),
            "total_pnl": sum(pnls),
            "win_rate": len(wins) / len(all_trades) if all_trades else 0,
            "win_count": len(wins),
            "loss_count": len(losses),
            "avg_win": sum(wins) / len(wins) if wins else 0,
            "avg_loss": sum(losses) / len(losses) if losses else 0,
            "profit_factor": (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 0,
            "largest_win": max(wins) if wins else 0,
            "largest_loss": min(losses) if losses else 0,
        }

    def get_symbol_stats(self) -> Dict[str, Dict]:
        """Get trading stats for all symbols."""
        symbols = self.session.query(Trade.symbol.distinct()).all()
        symbols = [s[0] for s in symbols]

        stats = {}
        for symbol in symbols:
            trade_repo = TradeRepository(self.session)
            stats[symbol] = trade_repo.get_stats_by_symbol(symbol)

        return stats
