"""Performance statistics for a series of periodic returns (no external dependencies)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown(returns: pd.Series) -> pd.Series:
    """Drawdown path: equity relative to its running peak, minus 1 (0 = at a new high)."""
    equity = (1 + returns.fillna(0)).cumprod()
    return equity / equity.cummax() - 1


def performance(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    """Standard summary statistics.

    ``sharpe`` and ``sortino`` assume a zero risk-free rate (the strategy is self-financing:
    long one leg, short the other). ``var_95`` / ``cvar_95`` are daily historical
    Value-at-Risk / expected shortfall, reported as positive losses.
    """
    r = returns.fillna(0).astype(float)
    n = len(r)
    if n == 0:
        raise ValueError("no returns")
    equity = (1 + r).cumprod()
    total = float(equity.iloc[-1] - 1)
    years = n / periods_per_year
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else float("nan")
    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year))
    downside = float(np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(periods_per_year))
    mean_ann = float(r.mean() * periods_per_year)
    mdd = float(drawdown(r).min())
    q = np.quantile(r, 0.05)
    return {
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": mean_ann / vol if vol > 0 else float("nan"),
        "sortino": mean_ann / downside if downside > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
        "var_95": float(-q),
        "cvar_95": float(-r[r <= q].mean()),
    }


def format_metrics(m: dict[str, float]) -> pd.DataFrame:
    """Human-friendly table of :func:`performance` output (plus trade stats if present)."""
    pct = {"total_return", "cagr", "volatility", "max_drawdown", "var_95", "cvar_95", "win_rate",
           "time_in_market"}
    labels = {
        "total_return": "Total return", "cagr": "CAGR", "volatility": "Volatility (ann.)",
        "sharpe": "Sharpe ratio", "sortino": "Sortino ratio", "max_drawdown": "Max drawdown",
        "calmar": "Calmar ratio", "var_95": "VaR 95% (daily)", "cvar_95": "CVaR 95% (daily)",
        "trades": "Trades", "win_rate": "Win rate", "avg_holding_days": "Avg. holding (days)",
        "time_in_market": "Time in market",
    }
    rows = []
    for k, v in m.items():
        if k in pct:
            s = f"{v:.1%}" if np.isfinite(v) else "-"
        elif k == "trades":
            s = f"{int(v)}"
        else:
            s = f"{v:.2f}" if np.isfinite(v) else "-"
        rows.append((labels.get(k, k), s))
    return pd.DataFrame(rows, columns=["metric", "value"]).set_index("metric")
