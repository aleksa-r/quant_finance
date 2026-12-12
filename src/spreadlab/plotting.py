"""Charts for spreads and backtests (matplotlib)."""

from __future__ import annotations

import pandas as pd

from .backtest import BacktestResult
from .metrics import drawdown


def plot_backtest(
    res: BacktestResult,
    title: str = "",
    benchmark: pd.Series | None = None,
    names: tuple[str, str] = ("Y", "X"),
):
    """Four stacked panels: prices, z-score with signals, equity curve, drawdown.

    ``names`` labels the two legs in the legend, e.g. ``("Brent", "WTI")``.
    """
    import matplotlib.pyplot as plt

    d = res.data
    p = res.params
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True,
                           gridspec_kw={"height_ratios": [2, 2, 2, 1]})

    ax[0].plot(d.index, d["y"], lw=0.8, label=names[0])
    ax[0].plot(d.index, d["beta"] * d["x"] + d["alpha"], lw=0.8, label=f"β·{names[1]} + α")
    ax[0].set_ylabel("price")
    ax[0].legend(frameon=False, loc="upper left")

    ax[1].plot(d.index, d["z"], lw=0.6, color="#4c566a")
    for lvl, ls in ((p.entry, "--"), (-p.entry, "--"), (p.exit, ":"), (-p.exit, ":")):
        ax[1].axhline(lvl, color="#bf616a", ls=ls, lw=0.8)
    long_ = d["position"] > 0
    short = d["position"] < 0
    ax[1].fill_between(d.index, -6, 6, where=long_, color="#a3be8c", alpha=0.25, lw=0, label="long spread")
    ax[1].fill_between(d.index, -6, 6, where=short, color="#d08770", alpha=0.25, lw=0, label="short spread")
    ax[1].set_ylim(-5, 5)
    ax[1].set_ylabel("z-score")
    ax[1].legend(frameon=False, loc="upper left", ncol=2)

    ax[2].plot(d.index, d["equity"], color="#5e81ac", lw=1.2, label="strategy")
    if benchmark is not None:
        ax[2].plot(benchmark.index, benchmark, color="#999", lw=1, label="comparison")
        ax[2].legend(frameon=False, loc="upper left")
    ax[2].set_yscale("log")
    ax[2].set_ylabel("growth of 1")

    dd = drawdown(d["returns"])
    ax[3].fill_between(dd.index, dd, 0, color="#bf616a", alpha=0.5, lw=0)
    ax[3].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax[3].set_ylabel("drawdown")

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
    if title:
        ax[0].set_title(title, loc="left")
    fig.tight_layout()
    return fig


def plot_heatmap(grid: pd.DataFrame, title: str = "Sharpe ratio by parameter"):
    """Heatmap of a :func:`spreadlab.research.sweep` grid."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(grid.to_numpy(dtype=float), cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [f"{c:g}" for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [str(i) for i in grid.index])
    ax.set_xlabel("entry threshold |z|")
    ax.set_ylabel("z-score window (days)")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig
