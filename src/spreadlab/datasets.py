"""Data access: bundled public-domain oil prices, CSV files, optional Yahoo Finance."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import pandas as pd

OIL_URL = "https://raw.githubusercontent.com/datasets/oil-prices/main/data/{}-daily.csv"

#: Yahoo Finance tickers for the classic 3:2:1 crack spread (NYMEX futures, front month)
CRACK_TICKERS = {"crude": "CL=F", "gasoline": "RB=F", "heating_oil": "HO=F"}


def load_brent_wti() -> pd.DataFrame:
    """Daily Brent and WTI spot prices (USD/bbl), May 1987 onwards.

    Source: U.S. Energy Information Administration, via the ``datasets/oil-prices`` data
    package on GitHub (public domain / PDDL). Bundled so everything works offline; call
    :func:`refresh_brent_wti` for the latest data.
    """
    with resources.files("spreadlab.data").joinpath("brent_wti_daily.csv").open() as f:
        return pd.read_csv(f, index_col=0, parse_dates=True)


def refresh_brent_wti() -> pd.DataFrame:
    """Download the latest Brent and WTI daily prices from the EIA-based data package."""
    series = []
    for name in ("brent", "wti"):
        s = pd.read_csv(OIL_URL.format(name), parse_dates=["Date"], index_col="Date")["Price"]
        series.append(s.rename(name))
    return pd.concat(series, axis=1, sort=True).dropna()


def load_csv(path: str | Path) -> pd.DataFrame:
    """Prices from a CSV: first column dates, one numeric column per instrument."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.apply(pd.to_numeric, errors="coerce").sort_index().dropna(how="all")


def download_prices(tickers: dict[str, str] | list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily closes from Yahoo Finance (``pip install 'spreadlab[yahoo]'``).

    ``tickers`` may be a list or a ``{column_name: ticker}`` mapping, e.g.
    :data:`CRACK_TICKERS`.
    """
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("install yfinance: pip install 'spreadlab[yahoo]'") from e
    mapping = tickers if isinstance(tickers, dict) else {t: t for t in tickers}
    data = yf.download(list(mapping.values()), start=start, end=end, auto_adjust=True,
                       progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame()
    return data.rename(columns={v: k for k, v in mapping.items()}).dropna(how="all")
