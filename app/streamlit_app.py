"""Spread Lab web app - run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spreadlab import StrategyParams, backtest, build_spread, diagnose, format_metrics, sweep  # noqa: E402
from spreadlab.datasets import load_brent_wti, load_csv  # noqa: E402
from spreadlab.plotting import plot_backtest, plot_heatmap  # noqa: E402

st.set_page_config(page_title="Spread Lab", page_icon="🛢️", layout="wide")
st.title("🛢️ Spread Lab")
st.write(
    "Test a classic **mean-reversion** idea: when two related prices drift unusually far apart, "
    "bet that the gap closes. Use the bundled 40 years of **Brent vs WTI crude oil** prices or "
    "upload your own pair."
)
st.info("Educational backtesting tool. Backtests are not predictions and nothing here is investment advice.",
        icon="ℹ️")


@st.cache_data
def _oil():
    return load_brent_wti()


with st.sidebar:
    st.header("1 · Data")
    source = st.radio("Prices", ["Brent vs WTI (EIA, daily)", "Upload CSV"])
    if source == "Upload CSV":
        up = st.file_uploader("CSV: date column + price columns", type="csv")
        if up is None:
            st.stop()
        prices = load_csv(up)
    else:
        prices = _oil()
    cols = list(prices.columns)
    y = st.selectbox("Buy this when the spread is cheap", cols, index=0)
    x = st.selectbox("…and hedge with this", [c for c in cols if c != y], index=0)
    years = sorted(set(prices.index.year))
    y0, y1 = st.select_slider("Years", options=years, value=(years[0], years[-1]))

    st.header("2 · Spread")
    hedge = st.selectbox("Hedge ratio", ["rolling", "static", "difference"],
                         format_func={"rolling": "Rolling regression (no look-ahead)",
                                      "static": "One regression on all data",
                                      "difference": "Simple difference (1:1)"}.get)
    hedge_window = st.slider("Regression window (days)", 60, 750, 250, 10, disabled=hedge != "rolling")

    st.header("3 · Trading rule")
    z_window = st.slider("Z-score window (days)", 10, 250, 60, 5)
    entry = st.slider("Enter when |z| above", 0.5, 4.0, 2.0, 0.1)
    exit_ = st.slider("Exit when |z| below", 0.0, float(entry) - 0.1, min(0.5, entry - 0.1), 0.1)
    stop = st.slider("Stop-loss at |z| (0 = off)", 0.0, 8.0, 4.0, 0.5)
    cost = st.slider("Cost per trade side (bps)", 0.0, 50.0, 5.0, 1.0)
    delay = st.slider("Execution delay (days)", 0, 5, 0,
                      help="Trade N days after the signal. If results collapse with a 1-day delay, "
                           "the 'edge' probably came from data timing, not from a tradable effect.")

data = prices.loc[str(y0): str(y1)]
if stop and stop <= entry:
    st.warning("Stop-loss must be above the entry threshold; it was switched off.")
    stop = 0.0
params = StrategyParams(z_window=z_window, entry=entry, exit=exit_, stop=stop or None,
                        cost_bps=cost, delay=delay)
spread = build_spread(data, y, x, hedge, hedge_window)
if len(spread) < z_window + 20:
    st.error("Not enough data for these settings; widen the year range or shorten the windows.")
    st.stop()
res = backtest(spread, params)
m = res.metrics()

k = st.columns(5)
k[0].metric("Yearly return (CAGR)", f"{m['cagr']:.1%}")
k[1].metric("Sharpe ratio", f"{m['sharpe']:.2f}")
k[2].metric("Worst drawdown", f"{m['max_drawdown']:.1%}")
k[3].metric("Trades", f"{m['trades']}")
k[4].metric("Winning trades", f"{m['win_rate']:.0%}" if m["trades"] else "-")

tab_bt, tab_diag, tab_sweep, tab_trades = st.tabs(
    ["📈 Backtest", "🔬 Is it mean-reverting?", "🗺️ Parameter map", "🧾 Trades"])

with tab_bt:
    st.pyplot(plot_backtest(res, f"{y} − β·{x}", names=(y, x)), use_container_width=True)
    st.dataframe(format_metrics(m), use_container_width=False)

with tab_diag:
    d = diagnose(data[y], data[x])
    c1, c2, c3 = st.columns(3)
    c1.metric("Cointegration p-value", f"{d.coint_pvalue:.4f}",
              help="Below 0.05 suggests a stable relationship.")
    c2.metric("Half-life", f"{d.half_life:.1f} days", help="Typical time for a gap to halve.")
    c3.metric("Hedge ratio β", f"{d.beta:.3f}")
    (st.success if d.mean_reverting else st.warning)(
        "The spread looks mean-reverting over this period." if d.mean_reverting
        else "No strong statistical evidence that this spread mean-reverts.")
    st.caption("Engle-Granger test on the full selected period (in-sample, for diagnosis only).")

with tab_sweep:
    st.write("Sharpe ratio for many settings at once. A robust idea works across a *region*, "
             "not in one lucky cell.")
    if st.button("Compute parameter map"):
        with st.spinner("Running 25 backtests..."):
            st.pyplot(plot_heatmap(sweep(spread, base=params)), use_container_width=False)

with tab_trades:
    t = res.trades.copy()
    st.dataframe(t.style.format({"return": "{:.2%}"}), use_container_width=True)
    st.download_button("⬇️ Download trades (CSV)", t.to_csv(index=False), "trades.csv", "text/csv")
