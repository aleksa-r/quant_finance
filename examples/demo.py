"""Quick tour on 40 years of public Brent and WTI prices.  Run:  python examples/demo.py

Writes charts to demo_output/.
"""

from pathlib import Path

from spreadlab import StrategyParams, backtest, build_spread, diagnose, format_metrics, load_brent_wti, sweep
from spreadlab.plotting import plot_backtest, plot_heatmap

out = Path("demo_output")
out.mkdir(exist_ok=True)

prices = load_brent_wti().loc["2010":]
print("Brent vs WTI since 2010")
print(diagnose(prices["brent"], prices["wti"]).summary(), "\n")

spread = build_spread(prices, y="brent", x="wti", method="rolling", window=250)

for delay in (0, 1):
    params = StrategyParams(z_window=60, entry=2.0, exit=0.5, stop=4.0, cost_bps=5, delay=delay)
    res = backtest(spread, params)
    print(f"--- execution delay: {delay} day(s)")
    print(format_metrics(res.metrics()).to_string(), "\n")
    fig = plot_backtest(res, f"Brent − β·WTI, delay {delay}", names=("Brent", "WTI"))
    fig.savefig(out / f"backtest_delay{delay}.png", dpi=110)

heatmap = plot_heatmap(sweep(spread), "Sharpe ratio by parameter (same-day execution)")
heatmap.savefig(out / "sweep.png", dpi=110)
print(f"Charts saved to {out}/")
