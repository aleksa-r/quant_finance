"""3:2:1 crack spread vs. a refiner's share price (needs internet + yfinance).

    pip install -e ".[yahoo]"
    python examples/crack_spread.py

The 3:2:1 crack spread approximates a refinery's gross margin: 3 barrels of crude in,
2 barrels of gasoline and 1 barrel of heating oil out. NYMEX quotes crude in USD per
**barrel** but gasoline (RB) and heating oil (HO) in USD per **gallon**, so the products
are multiplied by 42 gallons/barrel before combining. Refiners' equity should co-move with
this margin; the script tests whether the gap between the two mean-reverts.
"""

from spreadlab import StrategyParams, backtest, build_spread, combine, diagnose, format_metrics
from spreadlab.datasets import CRACK_TICKERS, download_prices

GALLONS_PER_BARREL = 42
REFINER = "PSX"  # Phillips 66; try VLO or MPC as well

prices = download_prices({**CRACK_TICKERS, "refiner": REFINER}, start="2015-01-01").dropna()
prices["gasoline"] *= GALLONS_PER_BARREL
prices["heating_oil"] *= GALLONS_PER_BARREL
prices["crack"] = combine(prices, {"gasoline": 2, "heating_oil": 1, "crude": -3}) / 3  # USD per barrel

print(diagnose(prices["refiner"], prices["crack"]).summary(), "\n")
spread = build_spread(prices, y="refiner", x="crack", method="rolling", window=250)
result = backtest(spread, StrategyParams(z_window=40, entry=2.0, exit=0.5, cost_bps=5, delay=1))
print(format_metrics(result.metrics()).to_string())
