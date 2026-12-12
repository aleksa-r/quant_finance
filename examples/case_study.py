"""Case study behind the README: is there a tradable edge in the Brent-WTI spread?

    python examples/case_study.py

Runs the same rule under increasingly honest assumptions:
1. in-sample, same-day execution;
2. walk-forward (parameters chosen only on the past 4 years, tested on the next year);
3. both again with a one-day execution delay and higher costs.
"""

from __future__ import annotations

import pandas as pd

from spreadlab import StrategyParams, backtest, build_spread, load_brent_wti, performance, walk_forward


def row(name: str, r: pd.Series, trades: int | None = None) -> dict:
    m = performance(r)
    return {"scenario": name, "CAGR": m["cagr"], "Sharpe": m["sharpe"], "max DD": m["max_drawdown"],
            "trades": trades if trades is not None else "-"}


def main() -> None:
    prices = load_brent_wti()
    spread = build_spread(prices, "brent", "wti", "rolling", 250)
    print(f"Data: {spread.index[0]:%Y-%m-%d} to {spread.index[-1]:%Y-%m-%d}, {len(spread)} days\n")

    rows = []
    for delay, cost in ((0, 5), (1, 5), (1, 20)):
        p = StrategyParams(z_window=60, entry=2.0, exit=0.5, stop=4.0, cost_bps=cost, delay=delay)
        res = backtest(spread, p)
        rows.append(row(f"fixed params, delay {delay}d, {cost} bps", res.returns, len(res.trades)))
        oos, _ = walk_forward(spread, base=p)
        rows.append(row(f"walk-forward, delay {delay}d, {cost} bps", oos))

    table = pd.DataFrame(rows)
    print(table.to_string(index=False, formatters={
        "CAGR": "{:.1%}".format, "Sharpe": "{:.2f}".format, "max DD": "{:.1%}".format}))


if __name__ == "__main__":
    main()
