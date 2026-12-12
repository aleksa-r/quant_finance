"""spreadlab - research and backtest mean-reverting spreads (pairs, crack spreads, ...)."""

from .backtest import BacktestResult, StrategyParams, backtest, generate_positions, zscore
from .datasets import load_brent_wti, load_csv
from .metrics import drawdown, format_metrics, performance
from .research import sweep, walk_forward
from .spread import Diagnostics, build_spread, combine, diagnose, half_life, hedge_ratio

__all__ = [
    "BacktestResult",
    "Diagnostics",
    "StrategyParams",
    "backtest",
    "build_spread",
    "combine",
    "diagnose",
    "drawdown",
    "format_metrics",
    "generate_positions",
    "half_life",
    "hedge_ratio",
    "load_brent_wti",
    "load_csv",
    "performance",
    "sweep",
    "walk_forward",
    "zscore",
]
__version__ = "1.0.0"
