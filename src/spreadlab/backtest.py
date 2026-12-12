"""Z-score signals and an event-driven spread backtest.

Signal (classic Bollinger-style mean reversion on the spread):

* ``z_t = (spread_t - rolling mean) / rolling std`` over ``z_window`` periods;
* **enter short** the spread when ``z > entry``, **enter long** when ``z < -entry``
  (but not if ``|z|`` is already beyond the stop: such jumps are usually data events);
* **exit** when ``z`` returns within ``±exit``; a **stop** closes the trade if ``|z| > stop``.

Decisions use data up to the close of day *t* and are executed at the close of *t*, so
P&L starts accruing on *t + 1*: no look-ahead. The hedge ratio is frozen at entry for
the life of a trade (as a real desk would do), and returns are measured on the gross
notional of both legs at entry. Transaction costs are charged in basis points of the
notional traded, on entry and on exit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import performance


@dataclass(frozen=True)
class StrategyParams:
    """Parameters of the z-score mean-reversion rule.

    Attributes:
        z_window: Look-back (periods) of the rolling mean / std.
        entry: Open a trade when ``|z|`` exceeds this.
        exit: Close when ``|z|`` falls back below this.
        stop: Close at a loss when ``|z|`` exceeds this (``None`` = no stop).
        cost_bps: Transaction cost per side, in basis points of gross notional.
        delay: Execute signals this many periods late. ``delay=1`` (trade at the next close)
            is a useful robustness check: an edge that disappears with a one-day delay usually
            came from data timing rather than from something tradable.
    """

    z_window: int = 60
    entry: float = 2.0
    exit: float = 0.5
    stop: float | None = 4.0
    cost_bps: float = 5.0
    delay: int = 0

    def __post_init__(self) -> None:
        if self.z_window < 5:
            raise ValueError("z_window must be at least 5")
        if not 0 <= self.exit < self.entry:
            raise ValueError("need 0 <= exit < entry")
        if self.stop is not None and self.stop <= self.entry:
            raise ValueError("stop must be larger than entry")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be non-negative")
        if self.delay < 0:
            raise ValueError("delay must be non-negative")


def zscore(spread: pd.Series, window: int) -> pd.Series:
    """Rolling z-score using only past and current observations."""
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return (spread - mean) / std.replace(0, np.nan)


def generate_positions(z: pd.Series, p: StrategyParams) -> pd.Series:
    """Turn z-scores into a position path in {-1, 0, +1} (state machine)."""
    pos = np.zeros(len(z))
    state = 0
    for i, v in enumerate(z.to_numpy()):
        if np.isnan(v):
            state = 0
        elif state == 0:
            beyond_stop = p.stop is not None and abs(v) > p.stop  # never open a trade past its stop
            if v > p.entry and not beyond_stop:
                state = -1
            elif v < -p.entry and not beyond_stop:
                state = 1
        else:
            stopped = p.stop is not None and abs(v) > p.stop
            reverted = (state == 1 and v > -p.exit) or (state == -1 and v < p.exit)
            if stopped or reverted:
                state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index, name="position")


@dataclass
class BacktestResult:
    data: pd.DataFrame  # y, x, beta, alpha, spread, z, position, pnl, returns, equity
    trades: pd.DataFrame
    params: StrategyParams

    @property
    def returns(self) -> pd.Series:
        return self.data["returns"]

    @property
    def equity(self) -> pd.Series:
        return self.data["equity"]

    def metrics(self, periods_per_year: int = 252) -> dict[str, float]:
        m = performance(self.returns, periods_per_year)
        t = self.trades
        m["trades"] = len(t)
        m["win_rate"] = float((t["return"] > 0).mean()) if len(t) else float("nan")
        m["avg_holding_days"] = float(t["days"].mean()) if len(t) else float("nan")
        m["time_in_market"] = float((self.data["position"] != 0).mean())
        return m


def backtest(spread_df: pd.DataFrame, params: StrategyParams | None = None) -> BacktestResult:
    """Run the strategy on the output of :func:`spreadlab.spread.build_spread`.

    Args:
        spread_df: Must contain ``y``, ``x``, ``beta``, ``alpha`` and ``spread``.
        params: Strategy parameters.
    """
    p = params or StrategyParams()
    df = spread_df[["y", "x", "beta", "alpha", "spread"]].copy()
    df["z"] = zscore(df["spread"], p.z_window)
    df["position"] = generate_positions(df["z"], p).shift(p.delay).fillna(0.0)

    y, x, beta = df["y"].to_numpy(), df["x"].to_numpy(), df["beta"].to_numpy()
    pos = df["position"].to_numpy()
    n = len(df)
    ret = np.zeros(n)
    trades = []
    held, b0, notional, entry_i, trade_pnl = 0.0, 0.0, 0.0, 0, 0.0
    cost = p.cost_bps / 1e4

    for t in range(1, n):
        if held != 0:  # mark-to-market of the open trade
            pnl = held * ((y[t] - y[t - 1]) - b0 * (x[t] - x[t - 1]))
            ret[t] += pnl / notional
            trade_pnl += pnl
        if pos[t] != held:  # trade at today's close
            if held != 0:  # close
                ret[t] -= cost
                trade_pnl -= cost * notional
                trades.append({
                    "entry": df.index[entry_i], "exit": df.index[t],
                    "side": "long" if held > 0 else "short",
                    "return": trade_pnl / notional, "days": t - entry_i,
                })
            held = pos[t]
            if held != 0:  # open
                b0 = beta[t]
                notional = abs(y[t]) + abs(b0 * x[t])
                if notional <= 0:
                    held = 0.0
                    continue
                ret[t] -= cost
                trade_pnl = -cost * notional
                entry_i = t

    df["returns"] = ret
    df["equity"] = (1 + df["returns"]).cumprod()
    cols = ["entry", "exit", "side", "return", "days"]
    return BacktestResult(df, pd.DataFrame(trades, columns=cols), p)

