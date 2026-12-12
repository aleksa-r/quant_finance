import numpy as np
import pandas as pd
import pytest

from spreadlab import (
    StrategyParams,
    backtest,
    build_spread,
    combine,
    diagnose,
    generate_positions,
    half_life,
    hedge_ratio,
    load_brent_wti,
    performance,
    sweep,
    walk_forward,
    zscore,
)
from spreadlab.cli import main


def ou_pair(n=1500, beta=1.5, theta=0.1, seed=0):
    """x: random walk; y = beta * x + Ornstein-Uhlenbeck noise (a perfect pair)."""
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 1, n))
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = e[t - 1] - theta * e[t - 1] + rng.normal(0, 1)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"y": 10 + beta * x + e, "x": x}, index=idx)


def test_bundled_data():
    p = load_brent_wti()
    assert list(p.columns) == ["brent", "wti"]
    assert p.index.is_monotonic_increasing and len(p) > 8000
    assert p.index[0].year == 1987


def test_hedge_ratio_recovers_beta():
    df = ou_pair()
    beta, alpha = hedge_ratio(df["y"], df["x"])
    assert beta == pytest.approx(1.5, abs=0.05)


def test_half_life_matches_theory():
    df = ou_pair(n=5000, theta=0.1)
    s = df["y"] - 1.5 * df["x"]
    assert half_life(s) == pytest.approx(np.log(2) / 0.1, rel=0.25)
    assert half_life(pd.Series(np.cumsum(np.ones(100)))) == float("inf")


def test_diagnose_detects_cointegration():
    df = ou_pair()
    assert diagnose(df["y"], df["x"]).mean_reverting
    rng = np.random.default_rng(1)
    walk = pd.Series(np.cumsum(rng.normal(size=1500)), index=df.index)
    assert not diagnose(walk, df["x"]).mean_reverting


def test_rolling_hedge_has_no_lookahead():
    df = ou_pair()
    a = build_spread(df, "y", "x", "rolling", 100)
    b = build_spread(df.iloc[:800], "y", "x", "rolling", 100)
    common = b.index
    pd.testing.assert_series_equal(a.loc[common, "beta"], b["beta"])


def test_zscore_uses_past_only():
    s = pd.Series(np.arange(50, dtype=float))
    z_full = zscore(s, 10)
    z_cut = zscore(s.iloc[:30], 10)
    pd.testing.assert_series_equal(z_full.iloc[:30], z_cut)


def test_position_state_machine():
    z = pd.Series([0, 2.5, 1.5, 0.4, 0, -2.6, -3, -0.2, 3, 5, 1, 7, 2.5])
    p = StrategyParams(z_window=5, entry=2, exit=0.5, stop=4)
    # ... stop-out at 5, then no entry at 7 (beyond the stop), re-entry at 2.5
    assert generate_positions(z, p).tolist() == [0, -1, -1, 0, 0, 1, 1, 0, -1, 0, 0, 0, -1]


def test_backtest_profits_on_perfect_pair_and_costs_hurt():
    s = build_spread(ou_pair(), "y", "x", "rolling", 120)
    fast = {"z_window": 20, "entry": 1.5}  # half-life is ~7 days, so react quickly
    cheap = backtest(s, StrategyParams(cost_bps=0, **fast)).metrics()
    pricey = backtest(s, StrategyParams(cost_bps=50, **fast)).metrics()
    assert cheap["sharpe"] > 1 and cheap["trades"] > 10
    assert pricey["total_return"] < cheap["total_return"]


def test_backtest_flat_when_no_signal():
    s = build_spread(ou_pair(), "y", "x", "rolling", 120)
    r = backtest(s, StrategyParams(entry=50, exit=0.5, stop=None))
    assert r.metrics()["trades"] == 0 and (r.returns == 0).all()


def test_delay_shifts_positions():
    s = build_spread(ou_pair(), "y", "x", "rolling", 120)
    a = backtest(s, StrategyParams(delay=0)).data["position"]
    b = backtest(s, StrategyParams(delay=2)).data["position"]
    pd.testing.assert_series_equal(a.shift(2).fillna(0.0), b, check_names=False)


def test_performance_known_values():
    r = pd.Series([0.1, -0.5, 0.2])
    m = performance(r, periods_per_year=3)
    assert m["total_return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)
    assert m["max_drawdown"] == pytest.approx(-0.5)


def test_combine_crack_spread():
    df = pd.DataFrame({"crude": [70.0], "gasoline": [2.2 * 42], "heating_oil": [2.5 * 42]})
    s = combine(df, {"gasoline": 2, "heating_oil": 1, "crude": -3})
    assert s.iloc[0] == pytest.approx(2 * 92.4 + 105 - 210)
    with pytest.raises(KeyError):
        combine(df, {"diesel": 1})


def test_sweep_and_walk_forward():
    s = build_spread(ou_pair(n=2000), "y", "x", "rolling", 120)
    grid = sweep(s, windows=(20, 60), entries=(1.5, 2.0))
    assert grid.shape == (2, 2) and grid.notna().all().all()
    oos, log = walk_forward(s, train_years=3, test_years=1, windows=(20, 60), entries=(1.5, 2.0))
    assert len(log) >= 2 and oos.index.is_unique
    assert oos.index[0] > s.index[0] + pd.DateOffset(years=3)


def test_invalid_params():
    with pytest.raises(ValueError):
        StrategyParams(entry=1, exit=2)
    with pytest.raises(ValueError):
        StrategyParams(entry=2, stop=1)


def test_cli(capsys, tmp_path):
    assert main(["diagnose", "--start", "2015"]) == 0
    assert "half-life" in capsys.readouterr().out
    plot = tmp_path / "bt.png"
    assert main(["backtest", "--start", "2018", "--plot", str(plot)]) == 0
    assert "Sharpe" in capsys.readouterr().out and plot.exists()
