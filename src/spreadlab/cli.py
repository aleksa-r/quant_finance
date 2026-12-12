"""Command line interface.

    spreadlab diagnose                       # bundled Brent vs WTI
    spreadlab backtest --entry 2 --delay 1 --plot bt.png
    spreadlab sweep --start 2010
    spreadlab backtest prices.csv --y AAA --x BBB
"""

from __future__ import annotations

import argparse

from .backtest import StrategyParams, backtest
from .datasets import load_brent_wti, load_csv
from .metrics import format_metrics, performance
from .research import sweep, walk_forward
from .spread import build_spread, diagnose


def _load(args):
    prices = load_csv(args.prices) if args.prices else load_brent_wti()
    y = args.y or prices.columns[0]
    x = args.x or prices.columns[1]
    prices = prices.loc[args.start: args.end]
    return prices, y, x


def _params(args) -> StrategyParams:
    return StrategyParams(z_window=args.window, entry=args.entry, exit=args.exit,
                          stop=args.stop or None, cost_bps=args.cost, delay=args.delay)


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("prices", nargs="?", help="CSV of prices (default: bundled Brent/WTI)")
    common.add_argument("--y", help="column bought when buying the spread (default: 1st column)")
    common.add_argument("--x", help="hedge column (default: 2nd column)")
    common.add_argument("--start", help="first date, e.g. 2010-01-01")
    common.add_argument("--end", help="last date")
    common.add_argument("--hedge", choices=["rolling", "static", "difference"], default="rolling")
    common.add_argument("--hedge-window", type=int, default=250)
    common.add_argument("--window", type=int, default=60, help="z-score window")
    common.add_argument("--entry", type=float, default=2.0)
    common.add_argument("--exit", type=float, default=0.5)
    common.add_argument("--stop", type=float, default=4.0, help="0 disables the stop")
    common.add_argument("--cost", type=float, default=5.0, help="cost per side in bps")
    common.add_argument("--delay", type=int, default=0, help="execution delay in periods")

    p = argparse.ArgumentParser(prog="spreadlab", description="Mean-reverting spread research.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("diagnose", parents=[common], help="cointegration / half-life checks")
    bt = sub.add_parser("backtest", parents=[common], help="run the z-score strategy")
    bt.add_argument("--plot", help="save chart to PNG")
    bt.add_argument("--trades", help="save trade list to CSV")
    sub.add_parser("sweep", parents=[common], help="Sharpe ratio over a parameter grid")
    sub.add_parser("walkforward", parents=[common], help="rolling re-optimisation, out-of-sample only")
    args = p.parse_args(argv)

    prices, y, x = _load(args)
    if args.cmd == "diagnose":
        print(f"{y} vs {x}, {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
        print(diagnose(prices[y], prices[x]).summary())
        return 0

    s = build_spread(prices, y, x, args.hedge, args.hedge_window)
    if args.cmd == "backtest":
        res = backtest(s, _params(args))
        print(format_metrics(res.metrics()).to_string())
        if args.plot:
            from .plotting import plot_backtest

            plot_backtest(res, f"{y} - β·{x}", names=(y, x)).savefig(args.plot, dpi=120)
            print(f"saved {args.plot}")
        if args.trades:
            res.trades.to_csv(args.trades, index=False)
            print(f"saved {args.trades}")
    elif args.cmd == "sweep":
        print(sweep(s, base=_params(args)).round(2).to_string())
    elif args.cmd == "walkforward":
        oos, log = walk_forward(s, base=_params(args))
        print(log.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("\nOut-of-sample only:")
        print(format_metrics(performance(oos)).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
