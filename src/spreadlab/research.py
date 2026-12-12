"""Parameter sweeps and walk-forward testing.

A single backtest with hand-picked parameters is easy to overfit. Two tools help:

* :func:`sweep` shows how sensitive results are to the parameters (a robust idea works
  across a neighbourhood of settings, not on one lucky cell);
* :func:`walk_forward` re-selects parameters on a rolling *training* window and only
  reports performance on the following, unseen *test* window. That is the honest number.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import pandas as pd

from .backtest import StrategyParams, backtest
from .metrics import performance


def sweep(
    spread_df: pd.DataFrame,
    windows=(20, 40, 60, 120, 250),
    entries=(1.0, 1.5, 2.0, 2.5, 3.0),
    base: StrategyParams | None = None,
    metric: str = "sharpe",
) -> pd.DataFrame:
    """Grid of ``metric`` over z-score window (rows) and entry threshold (columns)."""
    base = base or StrategyParams()
    out = pd.DataFrame(index=pd.Index(windows, name="z_window"),
                       columns=pd.Index(entries, name="entry"), dtype=float)
    for w, e in product(windows, entries):
        exit_ = min(base.exit, e / 2)
        stop = None if base.stop is None else max(base.stop, e + 1)
        p = replace(base, z_window=w, entry=e, exit=exit_, stop=stop)
        out.loc[w, e] = backtest(spread_df, p).metrics()[metric]
    return out


def walk_forward(
    spread_df: pd.DataFrame,
    train_years: int = 4,
    test_years: int = 1,
    windows=(20, 40, 60, 120),
    entries=(1.5, 2.0, 2.5),
    base: StrategyParams | None = None,
    metric: str = "sharpe",
) -> tuple[pd.Series, pd.DataFrame]:
    """Rolling re-optimisation; returns the stitched out-of-sample returns and a log of
    the chosen parameters per test period."""
    base = base or StrategyParams()
    idx = spread_df.index
    start, end = idx[0], idx[-1]
    oos, log = [], []
    t0 = start
    warmup = max(windows)
    while True:
        train_end = t0 + pd.DateOffset(years=train_years)
        test_end = train_end + pd.DateOffset(years=test_years)
        if train_end >= end:
            break
        train = spread_df.loc[t0:train_end]
        grid = sweep(train, windows, entries, base, metric)
        if grid.isna().all().all():
            t0 += pd.DateOffset(years=test_years)
            continue
        w, e = grid.stack().idxmax()
        p = replace(base, z_window=int(w), entry=float(e), exit=min(base.exit, e / 2),
                    stop=None if base.stop is None else max(base.stop, e + 1))
        # include warm-up history so the z-score is defined from the first test day
        hist_start = idx[max(0, idx.searchsorted(train_end) - warmup)]
        res = backtest(spread_df.loc[hist_start:test_end], p)
        test_ret = res.returns.loc[res.returns.index > train_end]
        if len(test_ret):
            oos.append(test_ret)
            log.append({"test_start": test_ret.index[0], "test_end": test_ret.index[-1],
                        "z_window": int(w), "entry": float(e), "train_" + metric: float(grid.loc[w, e]),
                        "test_" + metric: performance(test_ret)[metric]})
        t0 += pd.DateOffset(years=test_years)
    if not oos:
        raise ValueError("not enough data for a single train/test split")
    returns = pd.concat(oos)
    returns = returns[~returns.index.duplicated()]
    return returns, pd.DataFrame(log)

