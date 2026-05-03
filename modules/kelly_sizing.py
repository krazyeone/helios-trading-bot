"""
Kelly Criterion Position Sizing Module

Calculates optimal position size based on win rate and profit/loss ratio.
Uses conservative Kelly (Kelly/2 to Kelly/4) for safety.

Formula: f* = (b*p - q) / b
  f* = fraction of bankroll to risk
  b = avg_win / avg_loss (win/loss ratio)
  p = win_rate (0-1)
  q = 1 - p (loss rate)
"""

import logging
from typing import Dict, Tuple, Optional
from pathlib import Path
import json
from datetime import datetime

log = logging.getLogger(__name__)


class KellySizer:
    """Calculates Kelly Criterion position sizing."""

    def __init__(self, trades_history_file: str = None):
        """
        Initialize Kelly Sizer.

        Args:
            trades_history_file: Path to trades.json or trades_archive.jsonl
        """
        self.trades_file = trades_history_file
        self.kelly_history = []  # Track Kelly changes over time

    def calculate_kelly(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        kelly_fraction: float = 0.5
    ) -> float:
        """
        Calculate Kelly Criterion optimal bet sizing.

        Args:
            win_rate: Win percentage (0-1), e.g., 0.55 = 55%
            avg_win: Average winning trade ($), e.g., 150
            avg_loss: Average losing trade ($, absolute value), e.g., 100
            kelly_fraction: Conservative multiplier
                1.0 = Pure Kelly (risky)
                0.5 = Kelly/2 (balanced, recommended)
                0.25 = Kelly/4 (very safe, best for live)

        Returns:
            Fraction of bankroll to risk per trade (0-1)
        """
        # Validate inputs
        if avg_loss <= 0:
            log.warning("No losses in history, defaulting to 2% risk")
            return 0.02

        if win_rate <= 0 or win_rate >= 1:
            log.warning(f"Invalid win rate {win_rate}, clamping to 0.01-0.99")
            win_rate = max(0.01, min(0.99, win_rate))

        # Calculate win/loss ratio
        b = avg_win / avg_loss

        # Calculate raw Kelly
        p = win_rate
        q = 1 - p
        kelly_raw = (b * p - q) / b

        # Apply conservative multiplier
        kelly_conservative = kelly_raw * kelly_fraction

        # Safety bounds: never below 0.5% or above 10%
        kelly_bounded = max(0.005, min(kelly_conservative, 0.10))

        log.debug(
            f"Kelly calculation: win_rate={win_rate:.1%}, "
            f"b={b:.3f}, raw={kelly_raw:.1%}, "
            f"conservative={kelly_conservative:.1%}, bounded={kelly_bounded:.1%}"
        )

        return kelly_bounded

    def get_position_size(
        self,
        account_equity: float,
        kelly_fraction: float,
        sl_pips: float,
        pip_value: float = 10.0
    ) -> float:
        """
        Calculate position size from Kelly fraction.

        Args:
            account_equity: Current account balance ($)
            kelly_fraction: Fraction from calculate_kelly() (0.02 to 0.10)
            sl_pips: Stop loss distance (pips)
            pip_value: Value per pip (usually 10 for standard lot)

        Returns:
            Position size in lots
        """
        if sl_pips <= 0 or pip_value <= 0:
            log.warning("Invalid SL or pip value, defaulting to 0.05 lot")
            return 0.05

        # Money to risk
        risk_amount = account_equity * kelly_fraction

        # Lot size = risk_amount / (SL_pips × pip_value)
        lot_size = risk_amount / (sl_pips * pip_value)

        # Bound: between 0.01 and 1.0 lot
        lot_size_bounded = max(0.01, min(lot_size, 1.0))

        log.debug(
            f"Position sizing: equity={account_equity:.0f}, "
            f"kelly={kelly_fraction:.1%}, sl={sl_pips}pips, "
            f"risk=${risk_amount:.0f}, lot={lot_size_bounded:.3f}"
        )

        return lot_size_bounded

    def get_statistics_from_trades(
        self,
        trades: Dict
    ) -> Tuple[float, float, float, int]:
        """
        Calculate win rate and avg win/loss from trade history.

        Args:
            trades: Dictionary of closed trades
                {
                    "symbol": {
                        "entry": 1.15,
                        "exit": 1.16,
                        "side": "buy",
                        "pnl": 100.0,
                        "closed_at": "2026-04-05T10:30:00"
                    }
                }

        Returns:
            (win_rate, avg_win, avg_loss, num_trades)
        """
        if not trades:
            log.warning("No trades in history")
            return 0.55, 100.0, 100.0, 0  # Defaults

        # Extract closed trades
        closed_trades = [
            t for t in trades.values()
            if isinstance(t, dict) and "pnl" in t
        ]

        if not closed_trades:
            log.warning("No closed trades found")
            return 0.55, 100.0, 100.0, 0

        # Calculate metrics
        wins = [t["pnl"] for t in closed_trades if t.get("pnl", 0) > 0]
        losses = [abs(t["pnl"]) for t in closed_trades if t.get("pnl", 0) < 0]

        if not wins or not losses:
            log.warning("Insufficient win/loss history")
            return 0.55, 100.0, 100.0, len(closed_trades)

        win_count = len(wins)
        loss_count = len(losses)
        total = win_count + loss_count

        win_rate = win_count / total if total > 0 else 0.5
        avg_win = sum(wins) / win_count if wins else 100.0
        avg_loss = sum(losses) / loss_count if losses else 100.0

        log.info(
            f"Trade statistics: {total} trades, "
            f"win_rate={win_rate:.1%}, avg_win=${avg_win:.0f}, avg_loss=${avg_loss:.0f}"
        )

        return win_rate, avg_win, avg_loss, total

    def adaptive_kelly(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        num_trades: int = 0
    ) -> Tuple[float, str]:
        """
        Adaptively choose Kelly fraction based on data quality.

        With less data, use more conservative Kelly.
        With more data and consistent performance, use less conservative Kelly.

        Args:
            win_rate: Calculated win rate (0-1)
            avg_win: Average winning trade ($)
            avg_loss: Average losing trade ($)
            num_trades: Number of trades in history

        Returns:
            (kelly_fraction, recommendation)
        """
        # Data quality assessment - OPTIMIZED TIERS (FIX: was too conservative early)
        # Start more aggressive with Kelly/3 from trade 5 (proved 55% win rate)
        # Then Kelly/2 from trade 20 (higher confidence)
        if num_trades < 5:
            kelly_fraction = 0.25  # Kelly/4 - ultra safe for minimal data
            recommendation = "Minimal data (N<5): Using Kelly/4 (ultra-safe)"
        elif num_trades < 20:
            kelly_fraction = 0.33  # Kelly/3 - CHANGED: was Kelly/4, now more aggressive
            recommendation = "Limited data (5≤N<20): Using Kelly/3 (optimized)"
        elif num_trades < 50:
            kelly_fraction = 0.5   # Kelly/2 - CHANGED: was Kelly/3, now Kelly/2 for faster growth
            recommendation = "Moderate data (20≤N<50): Using Kelly/2 (balanced)"
        else:
            kelly_fraction = 0.66  # Kelly/1.5 - CHANGED: was Kelly/2, now more aggressive when mature
            recommendation = "Sufficient data (N≥50): Using Kelly/1.5 (optimized)"

        # Win rate check: if below profitable threshold, be more conservative
        if win_rate < 0.52:
            kelly_fraction *= 0.5  # Half the kelly
            recommendation += " [WARNING: Win rate <52%, halving Kelly]"
        elif win_rate > 0.65:
            # Win rate is strong, can be slightly more aggressive
            kelly_fraction = min(kelly_fraction / 0.9, 0.5)  # Increase by 10%, cap at Kelly/2
            recommendation += " [Strong win rate >65%: Increasing Kelly slightly]"

        log.info(recommendation)
        return kelly_fraction, recommendation

    def compare_sizing(
        self,
        account_equity: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        fixed_risk_pct: float = 0.02
    ) -> Dict:
        """
        Compare different position sizing methods.

        Args:
            account_equity: Account balance
            win_rate: Win rate (0-1)
            avg_win: Avg win ($)
            avg_loss: Avg loss ($)
            fixed_risk_pct: Current fixed risk % (e.g., 0.02 for 2%)

        Returns:
            Comparison dictionary
        """
        # Fixed sizing
        fixed_risk = account_equity * fixed_risk_pct
        fixed_expected_value = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        fixed_expect_after_100 = fixed_expected_value * 100

        # Kelly/4
        kelly4 = self.calculate_kelly(win_rate, avg_win, avg_loss, kelly_fraction=0.25)
        kelly4_risk = account_equity * kelly4
        kelly4_expected_value = (win_rate * (avg_win * kelly4 / fixed_risk_pct)) - (
            (1 - win_rate) * (avg_loss * kelly4 / fixed_risk_pct)
        ) if fixed_risk_pct > 0 else 0
        kelly4_expect_after_100 = kelly4_expected_value * 100 if fixed_risk_pct > 0 else 0

        # Kelly/2
        kelly2 = self.calculate_kelly(win_rate, avg_win, avg_loss, kelly_fraction=0.5)
        kelly2_risk = account_equity * kelly2

        comparison = {
            "fixed_2pct": {
                "risk_per_trade": fixed_risk,
                "kelly_fraction": fixed_risk_pct,
                "expected_value": fixed_expected_value,
                "expected_after_100_trades": fixed_expect_after_100,
            },
            "kelly_4": {
                "risk_per_trade": kelly4_risk,
                "kelly_fraction": kelly4,
                "scale_vs_fixed": kelly4_risk / fixed_risk if fixed_risk > 0 else 0,
            },
            "kelly_2": {
                "risk_per_trade": kelly2_risk,
                "kelly_fraction": kelly2,
                "scale_vs_fixed": kelly2_risk / fixed_risk if fixed_risk > 0 else 0,
            },
            "account_equity": account_equity,
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
        }

        return comparison


class KellyOptimizer:
    """Optimize Kelly sizing over time."""

    @staticmethod
    def kelly_growth_projection(
        starting_equity: float,
        kelly_fraction: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        num_trades: int = 100
    ) -> Dict:
        """
        Project account growth with Kelly sizing.

        Args:
            starting_equity: Initial account balance
            kelly_fraction: Kelly to use (0.02 to 0.10)
            win_rate: Win rate (0-1)
            avg_win: Avg win per trade ($)
            avg_loss: Avg loss per trade ($)
            num_trades: Number of trades to project

        Returns:
            Projection with key metrics
        """
        equity = starting_equity
        equity_curve = [equity]
        wins = 0
        losses = 0

        for i in range(num_trades):
            # Risk amount scales with equity (Kelly magic)
            risk = equity * kelly_fraction

            # Simulate trade outcome
            if __import__('random').random() < win_rate:
                # Win: gain proportional to risk
                equity += risk * (avg_win / avg_loss) if avg_loss > 0 else risk
                wins += 1
            else:
                # Loss: lose risk amount
                equity -= risk
                losses += 1

            equity_curve.append(equity)

        total_profit = equity - starting_equity
        total_return = (total_profit / starting_equity) * 100

        return {
            "starting_equity": starting_equity,
            "ending_equity": equity,
            "total_profit": total_profit,
            "total_return": total_return,
            "max_equity": max(equity_curve),
            "min_equity": min(equity_curve),
            "max_drawdown": (
                (min(equity_curve) - starting_equity) / starting_equity
            ) * 100,
            "wins": wins,
            "losses": losses,
            "actual_win_rate": wins / num_trades,
            "num_trades": num_trades,
        }


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)

    print("=" * 80)
    print("KELLY CRITERION DEMONSTRATION")
    print("=" * 80)
    print()

    sizer = KellySizer()

    # Example bot statistics
    win_rate = 0.55
    avg_win = 150.0
    avg_loss = 100.0
    account = 1000.0

    print(f"Bot Statistics:")
    print(f"  Win Rate: {win_rate:.1%}")
    print(f"  Avg Win: ${avg_win:.0f}")
    print(f"  Avg Loss: ${avg_loss:.0f}")
    print(f"  Account: ${account:.0f}")
    print()

    # Calculate Kelly
    kelly_raw = sizer.calculate_kelly(win_rate, avg_win, avg_loss, kelly_fraction=1.0)
    kelly_2 = sizer.calculate_kelly(win_rate, avg_win, avg_loss, kelly_fraction=0.5)
    kelly_4 = sizer.calculate_kelly(win_rate, avg_win, avg_loss, kelly_fraction=0.25)

    print(f"Kelly Fractions:")
    print(f"  Pure Kelly:  {kelly_raw:.1%} (risky)")
    print(f"  Kelly/2:     {kelly_2:.1%} (balanced)")
    print(f"  Kelly/4:     {kelly_4:.1%} (safe)")
    print()

    # Position sizing
    sl_pips = 100
    lot_fixed = sizer.get_position_size(account, 0.02, sl_pips)
    lot_kelly2 = sizer.get_position_size(account, kelly_2, sl_pips)
    lot_kelly4 = sizer.get_position_size(account, kelly_4, sl_pips)

    print(f"Position Sizes (SL={sl_pips} pips):")
    print(f"  Fixed 2%: {lot_fixed:.3f} lot")
    print(f"  Kelly/2:  {lot_kelly2:.3f} lot ({lot_kelly2/lot_fixed:.1f}x larger)")
    print(f"  Kelly/4:  {lot_kelly4:.3f} lot ({lot_kelly4/lot_fixed:.1f}x larger)")
    print()

    # Growth projection
    optimizer = KellyOptimizer()

    print("100-Trade Growth Projection:")
    for name, fraction in [("Fixed 2%", 0.02), ("Kelly/4", kelly_4), ("Kelly/2", kelly_2)]:
        proj = optimizer.kelly_growth_projection(
            account, fraction, win_rate, avg_win, avg_loss, num_trades=100
        )
        print(
            f"  {name:12} → ${proj['ending_equity']:,.0f} "
            f"(+{proj['total_return']:.0f}%, DD: {proj['max_drawdown']:.1f}%)"
        )

    print()
    print("=" * 80)
    print("✅ Kelly Criterion implementation ready")
    print("=" * 80)
