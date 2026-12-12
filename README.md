# 🛢️ Spread Lab

[![CI](https://github.com/aleksa-r/quant_finance/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/quant_finance/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://spread-lab.streamlit.app)

**Research and backtest mean-reverting spreads** (pairs of related prices such as Brent vs
WTI crude, or a refiner's stock vs the crack spread) with checks that stop you from fooling
yourself: no look-ahead, transaction costs, execution delay, parameter maps and walk-forward
testing.

It comes with **40 years of public-domain Brent and WTI prices** so everything runs offline,
plus a web app, a CLI and a small Python API.

**▶ Try it online, no installation: [spread-lab.streamlit.app](https://spread-lab.streamlit.app)**

![Web app](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/quant_finance.git
cd quant_finance
pip install -e ".[app]"              # or: conda env create -f environment.yml
streamlit run app/streamlit_app.py   # web app
python examples/demo.py              # scripted tour -> demo_output/
```

### Python

```python
from spreadlab import StrategyParams, backtest, build_spread, diagnose, load_brent_wti

prices = load_brent_wti().loc["2010":]
print(diagnose(prices.brent, prices.wti).summary())      # cointegration, half-life

spread = build_spread(prices, y="brent", x="wti", method="rolling", window=250)
result = backtest(spread, StrategyParams(z_window=60, entry=2.0, exit=0.5, stop=4.0,
                                         cost_bps=5, delay=1))
print(result.metrics())       # CAGR, Sharpe, Sortino, max drawdown, CVaR, win rate, ...
print(result.trades.head())   # entry/exit dates, side, return, holding days
```

### Command line

```bash
spreadlab diagnose --start 2010
spreadlab backtest --entry 2 --delay 1 --plot backtest.png --trades trades.csv
spreadlab sweep                       # Sharpe ratio over a window x threshold grid
spreadlab walkforward --delay 1       # out-of-sample only
spreadlab backtest my_prices.csv --y AAA --x BBB
```

## How it works

1. **Spread.** `spread = Y − β·X − α`, with the hedge ratio β from a *rolling* regression
   that only uses past data (static OLS and a simple 1:1 difference are also available).
2. **Diagnostics.** Engle–Granger cointegration test, ADF test, and the half-life of mean
   reversion from an Ornstein–Uhlenbeck / AR(1) fit.
3. **Signal.** Rolling z-score. Go short the spread above `+entry`, long below `−entry`,
   exit inside `±exit`, stop out beyond `±stop`, and never open a trade that is already
   past its stop.
4. **Execution.** Decisions at the close of day *t*, P&L from *t+1* (or later with `delay`).
   β is frozen at entry, returns are measured on the gross notional of both legs, and costs
   are charged per side in basis points.
5. **Research tools.** `sweep()` maps Sharpe over a parameter grid. `walk_forward()`
   re-picks parameters on the past 4 years and reports only the following, unseen year.

## Case study: is the Brent–WTI edge real?

`python examples/case_study.py` runs the same rule (60-day z-score, entry 2, exit 0.5,
stop 4) on 1988–2026 daily data under increasingly honest assumptions:

| scenario | CAGR | Sharpe | max drawdown |
|---|---|---|---|
| fixed parameters, same-day execution, 5 bps | 13.3 % | 1.20 | −18.5 % |
| walk-forward, same-day execution, 5 bps | 24.7 % | 1.08 | −14.2 % |
| fixed parameters, **1-day delay**, 5 bps | 2.7 % | 0.30 | −35.9 % |
| walk-forward, **1-day delay**, 5 bps | 1.9 % | 0.24 | −38.0 % |
| walk-forward, 1-day delay, 20 bps | 0.2 % | 0.07 | −37.0 % |

The spread is strongly cointegrated (Engle–Granger p ≈ 0.001, half-life 10–13 trading days), and a
same-day backtest looks excellent even out of sample. **But almost all of it disappears if
you trade one day later.** The likely reason: EIA spot prices for Brent and WTI are assessed
at different times (London vs New York close), so part of the day-to-day "mean reversion"
is a timing artifact that nobody could actually trade. The execution-delay check exists
to catch exactly this kind of result.

<p align="center"><img src="docs/backtest_delay0.png" width="49%"> <img src="docs/backtest_delay1.png" width="49%"></p>
<p align="center"><em>Same strategy since 2010: same-day execution (left) vs one-day delay (right).</em></p>

Other things worth knowing about this data:
* On 20 Apr 2020 WTI settled at **−$37/bbl**. The z-score jumped to +7. The rule refuses
  to open trades beyond the stop level, which keeps that single print from producing a
  fake +100 % day.
* Late March 2020 saw genuine, very large Brent/WTI dislocations, which show up as
  the biggest daily moves in the backtest.

## Data

| dataset | used for | source / licence |
|---|---|---|
| `src/spreadlab/data/brent_wti_daily.csv` | default dataset, tests, case study | Europe Brent and Cushing WTI spot prices, daily, USD/bbl, May 1987 → Dec 2026. U.S. Energy Information Administration, via the [`datasets/oil-prices`](https://github.com/datasets/oil-prices) data package. Public domain / PDDL. Refresh with `spreadlab.datasets.refresh_brent_wti()`. |
| NYMEX crude, gasoline, heating-oil futures; any stock | `examples/crack_spread.py`, your own pairs | Yahoo Finance via `yfinance` (`pip install -e ".[yahoo]"`), needs internet |
| your CSV | CLI and app | first column dates, one price column per instrument |

`examples/crack_spread.py` rebuilds the original idea from this repository: a refiner's
share price against the 3:2:1 crack spread. It converts gasoline and heating oil from
$/gallon to $/barrel (×42) before combining them with crude; the original notebook mixed the units.

## Project layout

```
src/spreadlab/
    spread.py     hedge ratios, spread construction, cointegration / half-life diagnostics
    backtest.py   z-score signal state machine and event-driven backtest
    metrics.py    CAGR, Sharpe, Sortino, drawdown, Calmar, VaR / CVaR
    research.py   parameter sweep and walk-forward evaluation
    datasets.py   bundled EIA data, CSV loader, optional Yahoo download
    plotting.py   backtest panels and parameter heatmap
    cli.py        `spreadlab` command
app/streamlit_app.py   web app
examples/              demo.py, case_study.py, crack_spread.py
tests/                 16 tests (synthetic cointegrated pairs with known answers, no-look-ahead checks, app test)
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
```

## Disclaimer

Educational and research software. Backtests describe the past under simplifying
assumptions and are not predictions; nothing in this repository is investment advice.

## License

[MIT](LICENSE)
