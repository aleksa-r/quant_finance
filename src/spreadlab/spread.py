"""Building and diagnosing spreads.

A *spread* is a combination of two (or more) prices that is expected to wander around
a stable level, for example Brent minus WTI crude, or the 3:2:1 crack spread
(gasoline + heating oil vs. crude). Typical construction:

    spread_t = y_t - beta * x_t - alpha

where ``beta`` (the *hedge ratio*) is estimated by least squares, either once or on a
rolling window. Before trading a spread it is worth checking that it actually mean-reverts:

* **Engle-Granger cointegration test**: is ``y - beta * x`` stationary?
* **ADF test** on the spread itself.
* **Half-life of mean reversion**: how many periods a deviation needs to halve, from
  an AR(1)/Ornstein-Uhlenbeck fit. Very long half-lives mean capital is tied up for a
  long time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """OLS fit ``y = alpha + beta * x``; returns ``(beta, alpha)``."""
    df = pd.concat([y, x], axis=1).dropna()
    yy, xx = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    beta, alpha = np.polyfit(xx, yy, 1)
    return float(beta), float(alpha)


def rolling_hedge_ratio(y: pd.Series, x: pd.Series, window: int) -> pd.DataFrame:
    """Rolling OLS ``beta`` and ``alpha`` using only data up to and including each date."""
    cov = y.rolling(window).cov(x)
    var = x.rolling(window).var()
    beta = cov / var
    alpha = y.rolling(window).mean() - beta * x.rolling(window).mean()
    return pd.DataFrame({"beta": beta, "alpha": alpha})


def build_spread(
    prices: pd.DataFrame,
    y: str,
    x: str,
    method: str = "rolling",
    window: int = 250,
) -> pd.DataFrame:
    """Construct a two-leg spread.

    Args:
        prices: Price table containing columns ``y`` and ``x``.
        y: Name of the leg that is bought when the spread is bought.
        x: Name of the hedge leg.
        method: ``"rolling"`` (rolling OLS, no look-ahead), ``"static"`` (one OLS fit on the
            whole sample: simpler, but uses future data) or ``"difference"`` (beta = 1, alpha = 0).
        window: Rolling window length in periods.

    Returns:
        DataFrame with ``y``, ``x``, ``beta``, ``alpha`` and ``spread`` columns.
    """
    df = prices[[y, x]].dropna().rename(columns={y: "y", x: "x"})
    if method == "rolling":
        hr = rolling_hedge_ratio(df["y"], df["x"], window)
        df["beta"], df["alpha"] = hr["beta"], hr["alpha"]
    elif method == "static":
        df["beta"], df["alpha"] = hedge_ratio(df["y"], df["x"])
    elif method == "difference":
        df["beta"], df["alpha"] = 1.0, 0.0
    else:
        raise ValueError("method must be 'rolling', 'static' or 'difference'")
    df["spread"] = df["y"] - df["beta"] * df["x"] - df["alpha"]
    return df.dropna()


def combine(prices: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Fixed-weight combination, e.g. a 3:2:1 crack spread
    ``{"gasoline": 2, "heating_oil": 1, "crude": -3}``."""
    missing = set(weights) - set(prices.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    return sum(w * prices[c] for c, w in weights.items()).rename("spread")


def half_life(spread: pd.Series) -> float:
    """Half-life (in periods) of mean reversion from ``ds_t = a + b * s_{t-1} + e``.

    Returns ``inf`` if the series does not mean-revert (``b >= 0``).
    """
    s = spread.dropna()
    lag, delta = s.shift(1).iloc[1:], s.diff().iloc[1:]
    b = np.polyfit(lag.to_numpy(), delta.to_numpy(), 1)[0]
    # a slope within rounding error of zero means no mean reversion
    return float(-np.log(2) / b) if b < -1e-9 else float("inf")


@dataclass(frozen=True)
class Diagnostics:
    beta: float
    alpha: float
    coint_pvalue: float
    adf_pvalue: float
    half_life: float
    n_obs: int

    @property
    def mean_reverting(self) -> bool:
        return self.coint_pvalue < 0.05 and np.isfinite(self.half_life)

    def summary(self) -> str:
        verdict = "looks mean-reverting" if self.mean_reverting else "no strong evidence of mean reversion"
        return (
            f"hedge ratio {self.beta:.3f}, intercept {self.alpha:.3f} ({self.n_obs} obs)\n"
            f"Engle-Granger cointegration p-value: {self.coint_pvalue:.4f}\n"
            f"ADF p-value of the spread:           {self.adf_pvalue:.4f}\n"
            f"half-life of mean reversion:         {self.half_life:.1f} periods\n"
            f"=> {verdict}"
        )


def diagnose(y: pd.Series, x: pd.Series) -> Diagnostics:
    """Cointegration, stationarity and half-life checks for ``y`` vs. ``x``."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, coint

    df = pd.concat([y, x], axis=1).dropna()
    yy, xx = df.iloc[:, 0], df.iloc[:, 1]
    beta, alpha = hedge_ratio(yy, xx)
    spread = yy - beta * xx - alpha
    with warnings.catch_warnings():  # statsmodels announces a future return-type change
        warnings.simplefilter("ignore", FutureWarning)
        adf_p = float(adfuller(spread, autolag="AIC")[1])
    return Diagnostics(
        beta=beta,
        alpha=alpha,
        coint_pvalue=float(coint(yy, xx)[1]),
        adf_pvalue=adf_p,
        half_life=half_life(spread),
        n_obs=len(df),
    )
