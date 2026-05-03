"""
Trading Bot Modules Package
Organized for maintainability and testability
"""

from .indicators import (
    add_indicators,
    add_correlation_features,
    detect_volatility_regime,
    get_volume_score
)

from .signals import (
    get_multiframe_signal,
)

from .data_management import (
    DataCache,
    SymbolCache,
    SignalCache,
    TradeStore,
    CyclePreloader
)

from .filters import (
    apply_sentiment_filter,
    apply_news_filter,
    apply_llm_approval
)

from .execution import (
    IBOrderManager
)

from .confluence import (
    ConfluenceScorer,
    score_multiframe_confluence,
)

__all__ = [
    # indicators
    'add_indicators',
    'add_correlation_features',
    'detect_volatility_regime',
    'get_volume_score',
    # signals
    'get_multiframe_signal',
    # data management
    'DataCache',
    'SymbolCache',
    'SignalCache',
    'TradeStore',
    'CyclePreloader',
    # filters
    'apply_sentiment_filter',
    'apply_news_filter',
    'apply_llm_approval',
    # execution
    'IBOrderManager',
    # confluence
    'ConfluenceScorer',
    'score_multiframe_confluence',
]
