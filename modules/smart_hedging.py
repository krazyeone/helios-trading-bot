"""
Smart Correlation Hedging Module

Features:
1. Smart lot sizing: Reduce hedge size based on correlation
2. Hedge tracking: Track which trades are hedges
3. Hedge unwinding: Auto-close cheaper leg when profitable
4. Multi-leg P&L: Track hedge pairs separately
"""

import logging
import json
from typing import Dict, Tuple, Optional
from pathlib import Path

log = logging.getLogger(__name__)


class SmartHedgeManager:
    """Manages intelligent hedge operations."""

    def __init__(self, trades_file: str = "/home/george/trading_bot/trades.json"):
        self.trades_file = Path(trades_file)
        self.hedge_state_file = Path(trades_file).parent / "hedge_state.json"
        self.load_hedge_state()

    def load_hedge_state(self):
        """Load hedge tracking state from disk."""
        if self.hedge_state_file.exists():
            try:
                with open(self.hedge_state_file, 'r') as f:
                    self.hedge_state = json.load(f)
            except Exception as e:
                log.warning(f"Could not load hedge state: {e}")
                self.hedge_state = {}
        else:
            self.hedge_state = {}

    def save_hedge_state(self):
        """Save hedge state to disk."""
        try:
            with open(self.hedge_state_file, 'w') as f:
                json.dump(self.hedge_state, f, indent=2)
        except Exception as e:
            log.warning(f"Could not save hedge state: {e}")

    def calculate_hedge_lot_size(
        self,
        base_lot: float,
        correlation: float,
        market_volatility: str = "NORMAL"
    ) -> float:
        """
        Calculate lot size for a hedge trade based on correlation strength.

        Higher correlation → smaller hedge (tighter risk control)
        Lower correlation → larger hedge (fuller position)

        Args:
            base_lot: Base lot size (e.g., 0.1)
            correlation: Absolute correlation (-1.0 to 1.0)
            market_volatility: "LOW_VOL", "NORMAL_VOL", "HIGH_VOL"

        Returns:
            Adjusted lot size for hedge trade
        """
        correlation = abs(correlation)  # Use absolute correlation

        # Base scaling by correlation
        if correlation >= 0.80:
            lot_scale = 0.50  # High correlation → 50% of base (0.05 lot)
        elif correlation >= 0.70:
            lot_scale = 0.60  # Strong correlation → 60% of base (0.06 lot)
        elif correlation >= 0.60:
            lot_scale = 0.70  # Moderate correlation → 70% of base (0.07 lot)
        elif correlation >= 0.50:
            lot_scale = 0.80  # Weak correlation → 80% of base (0.08 lot)
        else:
            lot_scale = 1.00  # Very low correlation → 100% of base (full size)

        # Volatility adjustment
        if market_volatility == "HIGH_VOL":
            lot_scale *= 0.85  # Reduce by 15% in high vol
        elif market_volatility == "LOW_VOL":
            lot_scale *= 1.10  # Increase by 10% in low vol (safer environment)

        hedge_lot = base_lot * lot_scale
        log.debug(
            f"Hedge lot sizing: base={base_lot}, corr={correlation:.2f}, "
            f"vol={market_volatility}, scale={lot_scale:.2f}, hedge_lot={hedge_lot:.3f}"
        )

        return hedge_lot

    def mark_trade_as_hedge(
        self,
        main_symbol: str,
        hedge_symbol: str,
        hedge_direction: str,
        hedge_lot: float,
        correlation: float
    ):
        """
        Mark a trade as a hedge of another trade.

        Args:
            main_symbol: The main trade being hedged (e.g., "EURUSD")
            hedge_symbol: The hedging trade symbol (e.g., "GBPUSD")
            hedge_direction: "buy" or "sell"
            hedge_lot: Lot size of the hedge
            correlation: Correlation between main and hedge
        """
        if main_symbol not in self.hedge_state:
            self.hedge_state[main_symbol] = {}

        self.hedge_state[main_symbol] = {
            "hedge_symbol": hedge_symbol,
            "hedge_direction": hedge_direction,
            "hedge_lot": hedge_lot,
            "correlation": correlation,
            "opened_at": self._now(),
            "main_pnl": 0.0,
            "hedge_pnl": 0.0,
            "combined_pnl": 0.0,
            "status": "open"
        }

        log.info(
            f"Hedge marked: {main_symbol} hedged by {hedge_symbol} "
            f"({hedge_direction}, lot={hedge_lot:.3f}, corr={correlation:.2f})"
        )
        self.save_hedge_state()

    def unmark_hedge(self, symbol: str):
        """Remove hedge tracking for a symbol."""
        if symbol in self.hedge_state:
            del self.hedge_state[symbol]
            self.save_hedge_state()

    def should_unwind_hedge(
        self,
        main_symbol: str,
        main_pnl: float,
        hedge_pnl: float,
        portfolio_pnl: float,
        portfolio_pnl_limit: float = -20.0  # Stop at -20 USD
    ) -> Tuple[bool, str]:
        """
        Determine if hedge should be unwound (cheaper leg closed).

        Unwind logic:
        1. If main trade +$5 profit → close hedge (lock gains)
        2. If portfolio -$20 → close both (stop loss)
        3. If hedge reaches 50% profit → close 50% of hedge (partial)

        Args:
            main_symbol: Main trade symbol
            main_pnl: P&L of main trade (USD)
            hedge_pnl: P&L of hedge trade (USD)
            portfolio_pnl: Total portfolio P&L (USD)
            portfolio_pnl_limit: Portfolio stop loss level

        Returns:
            (should_unwind, reason)
        """
        if main_symbol not in self.hedge_state:
            return False, "Not a hedge pair"

        hedge_data = self.hedge_state[main_symbol]
        hedge_symbol = hedge_data["hedge_symbol"]

        # Stop loss: close both if portfolio loses too much
        if portfolio_pnl < portfolio_pnl_limit:
            return True, f"Portfolio stop loss triggered ({portfolio_pnl:.0f} < {portfolio_pnl_limit:.0f})"

        # Lock gains: close hedge when main trade is profitable
        if main_pnl > 5.0 and hedge_pnl < 0:
            return True, f"Lock gains: main +${main_pnl:.0f}, hedge losing -${abs(hedge_pnl):.0f}"

        # Hedge at profit: consider closing 50% of hedge
        if hedge_pnl > 5.0:
            return True, f"Hedge profitable: ${hedge_pnl:.0f}, partial close"

        return False, "Hedge performing as intended"

    def get_hedge_pair_info(self, symbol: str) -> Optional[Dict]:
        """Get hedge pair information for a symbol."""
        if symbol in self.hedge_state:
            return self.hedge_state[symbol]
        return None

    def update_hedge_pnl(self, symbol: str, main_pnl: float, hedge_pnl: float):
        """Update P&L tracking for hedge pair."""
        if symbol not in self.hedge_state:
            return

        self.hedge_state[symbol]["main_pnl"] = main_pnl
        self.hedge_state[symbol]["hedge_pnl"] = hedge_pnl
        self.hedge_state[symbol]["combined_pnl"] = main_pnl + hedge_pnl
        self.save_hedge_state()

    def get_all_hedges(self) -> Dict:
        """Get all active hedge pairs."""
        return {k: v for k, v in self.hedge_state.items() if v.get("status") == "open"}

    @staticmethod
    def _now() -> str:
        """Get current timestamp."""
        from datetime import datetime
        return datetime.utcnow().isoformat()


class HedgeAnalyzer:
    """Analyze hedge effectiveness."""

    @staticmethod
    def calculate_combined_metrics(main_pnl: float, hedge_pnl: float) -> Dict:
        """
        Calculate combined P&L metrics for hedge pair.

        A good hedge should:
        - Reduce total drawdown
        - Lower volatility of combined position
        - Limit losses when main trades are wrong

        Args:
            main_pnl: Main trade P&L (USD)
            hedge_pnl: Hedge trade P&L (USD)

        Returns:
            Metrics dictionary
        """
        combined_pnl = main_pnl + hedge_pnl
        hedge_effectiveness = 0.0

        if main_pnl < 0:
            # Hedge reduced loss by X%
            hedge_effectiveness = abs(hedge_pnl) / abs(main_pnl) if main_pnl != 0 else 0

        return {
            "main_pnl": main_pnl,
            "hedge_pnl": hedge_pnl,
            "combined_pnl": combined_pnl,
            "hedge_cost": abs(hedge_pnl) if hedge_pnl < 0 else 0,
            "loss_reduction": 1.0 - abs(combined_pnl) / abs(main_pnl) if main_pnl != 0 else 0,
            "hedge_effectiveness": hedge_effectiveness
        }

    @staticmethod
    def hedge_is_profitable(hedge_pnl: float, threshold: float = 5.0) -> bool:
        """Determine if hedge is profitable enough to close."""
        return hedge_pnl > threshold

    @staticmethod
    def hedge_is_costly(hedge_pnl: float, main_pnl: float, cost_threshold: float = 0.5) -> bool:
        """
        Determine if hedge is too costly relative to main trade loss reduction.

        If hedge costs more than 50% of main loss reduction, it's not worth keeping.
        """
        if main_pnl >= 0:
            return False  # Main trade is winning, keep hedge

        loss_reduction = main_pnl + hedge_pnl - main_pnl  # = hedge_pnl
        hedge_cost = abs(hedge_pnl)

        return hedge_cost > (abs(main_pnl) * cost_threshold)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    print("Testing Smart Hedge Manager...")
    print("=" * 60)

    manager = SmartHedgeManager()

    # Test lot sizing
    print("\n1. HEDGE LOT SIZING")
    print("-" * 60)
    test_cases = [
        (0.1, 0.85, "NORMAL_VOL", "High correlation"),
        (0.1, 0.65, "NORMAL_VOL", "Moderate correlation"),
        (0.1, 0.40, "NORMAL_VOL", "Low correlation"),
        (0.1, 0.80, "HIGH_VOL", "High corr + high vol"),
        (0.1, 0.80, "LOW_VOL", "High corr + low vol"),
    ]

    for base_lot, corr, vol, desc in test_cases:
        hedge_lot = manager.calculate_hedge_lot_size(base_lot, corr, vol)
        print(f"  {desc:30} → {hedge_lot:.3f} lot")

    # Test hedge unwinding
    print("\n2. HEDGE UNWINDING LOGIC")
    print("-" * 60)

    manager.mark_trade_as_hedge("EURUSD", "GBPUSD", "sell", 0.05, 0.85)

    unwind_cases = [
        (50.0, -5.0, 45.0, -20.0, "Main winning, hedge losing"),
        (-30.0, 15.0, -15.0, -20.0, "Main losing, hedge recovers"),
        (10.0, -20.0, -10.0, -25.0, "Portfolio stop loss"),
        (-5.0, 10.0, 5.0, -10.0, "Hedge at profit"),
    ]

    for main, hedge, portfolio, limit, desc in unwind_cases:
        should_unwind, reason = manager.should_unwind_hedge("EURUSD", main, hedge, portfolio, limit)
        status = "YES" if should_unwind else "NO"
        print(f"  {desc:35} → {status}: {reason}")

    # Test hedge analytics
    print("\n3. HEDGE EFFECTIVENESS ANALYSIS")
    print("-" * 60)

    analyzer = HedgeAnalyzer()
    metrics = analyzer.calculate_combined_metrics(-50.0, 20.0)
    print(f"  Main trade loss:      -$50.00")
    print(f"  Hedge recovery:       +$20.00")
    print(f"  Combined P&L:         ${metrics['combined_pnl']:.2f}")
    print(f"  Hedge cost:           ${metrics['hedge_cost']:.2f}")
    print(f"  Loss reduction:       {metrics['loss_reduction']:.1%}")
    print(f"  Effectiveness:        {metrics['hedge_effectiveness']:.1%}")

    print("\n" + "=" * 60)
    print("✅ Smart Hedge Manager tests complete")
