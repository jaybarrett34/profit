"""Profit: limit placement and prop-rule-aware brackets for MNQ.

The hosted app only does two things with data: a 2025 demo in relative ticks, and running the
saved model on a CSV of 1-minute bars someone uploads. Getting bars (Databento, TopstepX)
is local tooling and stays out of here: see `python -m profit.fetch`.

Run:  uv run streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from profit.config import DEFAULT  # noqa: E402
from profit.overlay import DEFAULT_SCRIPT, OverlayError, Script  # noqa: E402
from profit.rules import DayPolicy, monte_carlo, trade_days  # noqa: E402

ART = ROOT / "artifacts"
MODELS = ART / "models"

st.set_page_config(page_title="Profit: MNQ limit placement", layout="wide")


@st.cache_resource
def brain():
    from profit.signals import Brain
    return Brain.load(MODELS)


@st.cache_data
def synth_bars(seed: int) -> pd.DataFrame:
    from profit.feed import SynthFeed
    day = pd.Timestamp("2026-11-30").date()
    return SynthFeed(str(day), seed).session(day)


@st.cache_data
def report(name: str) -> dict:
    p = ART / name
    return json.loads(p.read_text()) if p.exists() else {}


def draw(bars: pd.DataFrame | None, table: pd.DataFrame, items: list[dict], relative: bool) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    if bars is not None:
        fig.add_trace(go.Candlestick(x=bars["local"], open=bars["o"], high=bars["h"], low=bars["l"],
                                     close=bars["c"], name="MNQ 1m", increasing_line_width=1,
                                     decreasing_line_width=1, opacity=0.55), row=1, col=1)
    tz = DEFAULT.session.tz
    span = pd.Timedelta(minutes=DEFAULT.labels.fill_horizon)
    for it in items:
        t = pd.to_datetime(it["t"], utc=True).tz_convert(tz)
        if it["type"] == "marker":
            fig.add_trace(go.Scatter(x=t, y=it["y"], mode="markers", name="limit",
                                     marker=dict(symbol="diamond", size=9, color=it["color"] or "#2563eb"),
                                     hovertext=it.get("text"), hoverinfo="text+x"), row=1, col=1)
        elif it["type"] in ("band", "level"):
            for x0, y, y2 in zip(t, it["y"], it.get("y2", it["y"])):
                for level, color in ((y, "#16a34a"), (y2, "#dc2626")):
                    fig.add_shape(type="line", x0=x0, x1=x0 + span, y0=level, y1=level,
                                  line=dict(color=it["color"] or color, width=1.5), row=1, col=1)
        elif it["type"] == "series":
            fig.add_trace(go.Scatter(x=t, y=it["y"], mode="lines", name="series",
                                     line=dict(color=it["color"] or "#64748b")), row=2, col=1)
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=30, b=10), xaxis_rangeslider_visible=False,
                      showlegend=False, template="plotly_white")
    fig.update_yaxes(title_text="ticks from decision close" if relative else "price", row=1, col=1)
    fig.update_yaxes(title_text="fill prob.", row=2, col=1, range=[0, 1])
    return fig


def chart_tab():
    left, right = st.columns([1, 3])
    with left:
        src = st.radio("Bars", ["Upload a CSV", "Synthetic session (Monte Carlo)"],
                       help="CSV: a chart export, or a rough CSV read off a chart screenshot.")
        with st.expander("Overlay script"):
            script_text = st.text_area("YAML", DEFAULT_SCRIPT, height=300, label_visibility="collapsed")
    bars, relative, now = None, False, None
    try:
        from profit.signals import latest, signals
        if src.startswith("Synthetic"):
            seed = left.number_input("Session seed", 0, 10_000, 7,
                                     help="Bars are a made-up Monte Carlo session; each seed is a different day.")
            day = pd.Timestamp("2026-11-30").date()
            bars = synth_bars(int(seed))
            table = signals(bars, day, brain())
            bars = bars[bars["day"] == day]
            note = "Bars are synthetic (fat tails, volatility clustering, intraday U shape), not market data."
        else:
            from profit.feed import CSVFeed
            up = left.file_uploader("CSV: time, open, high, low, close, volume", type="csv")
            tz = left.selectbox("Times in the file are", ["America/Phoenix", "America/Chicago", "America/New_York", "UTC"],
                                help="TopstepX shows your computer's local time.")
            rough = left.checkbox("Rough input (screenshot): allow 5-min bars, make up warm-up history", value=True)
            if not up:
                st.info("Upload bars to place limits on them. A CSV read off a chart screenshot is fine.")
                return
            feed = CSVFeed(up, tz=tz, allow_coarse=rough, pad=1800 if rough else 0)
            full = feed.bars
            now = latest(full, brain())
            day = full["day"].iloc[-1]
            table = signals(full, day, brain())
            real = full[~full["padded"]] if "padded" in full else full
            bars = real[real["day"] == day]
            table = table[table["t"] >= bars["t"].iloc[0]] if len(table) else table
            note = ("Warm-up history before your first bar is made up; the bars you uploaded are drawn."
                    if rough else "Bars as uploaded.")
        items = Script.parse(script_text).run(table) if len(table) else []
    except OverlayError as e:
        st.error(f"Overlay script: {e}")
        return
    except Exception as e:  # feed problems are shown, not raised
        st.error(f"{type(e).__name__}: {e}")
        return
    with right:
        if now is not None:
            show_now(now)
        st.plotly_chart(draw(bars, table, items, relative), use_container_width=True)
        trades = table[table["trade"]] if "trade" in table else table
        st.caption(f"{len(table)} decisions on the 5-minute grid, {len(trades)} called long or short. {note} "
                   "The limits, fill odds and TP/SL come from the trained model.")
        cols = [c for c in ["t", "dir", "regime", "p_long", "p_short", "side", "offset", "p_fill", "mu", "ev", "tp", "sl",
                             "realised"] if c in table]
        st.dataframe(trades[cols].round({c: 3 for c in cols if c != "t"}), use_container_width=True, hide_index=True)
        if not relative and len(trades):
            explain(trades)
        with st.expander("Model results (walk-forward and 2025 holdout)"):
            results_tab()


def show_now(r: pd.Series):
    """The call for the last bar on the uploaded chart."""
    call = {1: "LONG", -1: "SHORT", 0: "FLAT (no trade)"}[int(r["dir"])]
    st.subheader(f"Right now: {call}")
    c = st.columns(5)
    if int(r["dir"]) == 0:
        c[0].metric("Last close", f"{r['close']:.2f}")
        c[1].metric("P(long) / P(short)", f"{r['p_long']:.0%} / {r['p_short']:.0%}")
        st.caption("The tree calls this flat. Nearest setup if you forced it: "
                   f"{'buy' if r['side'] > 0 else 'sell'} limit {r['price']:.2f}.")
        return
    c[0].metric("Limit", f"{r['price']:.2f}", f"{r['offset']:.0f} ticks from {r['close']:.2f}")
    c[1].metric("Fill chance (15 min)", f"{r['p_fill']:.0%}")
    c[2].metric("Take profit", f"{r['tp_price']:.2f}", f"{r['tp']:.0f} ticks")
    c[3].metric("Stop", f"{r['sl_price']:.2f}", f"-{r['sl']:.0f} ticks")
    c[4].metric("Expected", f"{r['ev']:+.2f} ticks")
    st.caption("Expected value is negative for nearly every setup after fees. Treat this as the model's "
               "opinion, not a trade recommendation.")


def explain(trades: pd.DataFrame):
    import shap
    from profit.models import design
    with st.expander("Why this limit? (SHAP, fill model)"):
        i = st.selectbox("Signal", trades.index, format_func=lambda k: str(trades.loc[k, "t"]))
        pipe = brain().fill["models"]["xgb"]
        X = pipe[:-1].transform(design(trades.loc[[i]]))
        names = [n.split("__", 1)[1] for n in pipe[:-1].get_feature_names_out()]
        sv = shap.TreeExplainer(pipe[-1]).shap_values(X)[0]
        s = pd.Series(sv, index=names).sort_values(key=np.abs, ascending=False).head(10)[::-1]
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                               marker_color=np.where(s.values > 0, "#16a34a", "#dc2626")))
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white",
                          xaxis_title="push on log-odds of filling")
        st.plotly_chart(fig, use_container_width=True)


def rules_tab():
    st.subheader("Would it pass a 50K Combine?")
    r = DEFAULT.rules
    st.caption(f"Target ${r.profit_target:,.0f}, trailing max loss ${r.max_loss:,.0f} on open P&L, "
               f"daily loss ${r.daily_loss:,.0f}, best day under {r.consistency:.0%} of target, flat by 15:05 CT.")
    rep = report("plug_report.json")
    path = MODELS / "trades_holdout_model.parquet"
    if not path.exists():
        st.info("Run the pipeline to produce holdout trades.")
        return
    trades = pd.read_parquet(path)
    chosen = DayPolicy()
    c = st.columns(4)
    pol = DayPolicy(
        contracts=c[0].slider("Micros", 1, 10, chosen.contracts),
        daily_stop=c[1].slider("Daily stop $", 100, 1000, int(chosen.daily_stop), 50),
        daily_take=c[2].slider("Daily take $", 100, 1500, int(chosen.daily_take), 50),
        max_trades=c[3].slider("Max trades / day", 1, 12, chosen.max_trades),
    )
    mc = monte_carlo(trade_days(trades), pol, n_paths=1500, seed=DEFAULT.seed)
    m = st.columns(4)
    m[0].metric("Pass", f"{mc['p_pass']:.0%}")
    m[1].metric("Blown", f"{mc['p_fail']:.0%}")
    m[2].metric("Still open after 60 days", f"{mc['p_open']:.0%}")
    m[3].metric("Median days to pass", mc["median_days_to_pass"] or "n/a")
    st.caption(f"{len(trades)} non-overlapping 2025 trades, mean {trades['pnl'].mean():+.2f} ticks net, "
               f"win rate {(trades['pnl'] > 0).mean():.0%}. Days are resampled with replacement. "
               f"Trades are 2025 calls by the direction tree that filled, with the model's TP/SL. "
               f"Defaults are a fixed policy set before looking at 2025.")


def results_tab():
    for name, title in (("fill_report.json", "Fill classifier"), ("markout_report.json", "Return-given-fill regressor")):
        rep = report(name)
        if not rep:
            continue
        st.subheader(title)
        rows = [{"model": k, "split": s, **v} for s in ("oos", "holdout") for k, v in rep[s].items()]
        st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True, hide_index=True)
    for f in ("fill_curves.png", "markout_curves.png", "shap_fill.png", "shap_markout.png"):
        p = ART / "figures" / f
        if p.exists():
            st.image(str(p))
    d = report("direction_report.json")
    if d:
        st.subheader(f"Direction over {d['horizon_min']} min (regimes: {d['k']} clusters)")
        rows = [{"model": k, "split": s, **v} for s in ("oos", "holdout") for k, v in d[s].items()]
        st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True, hide_index=True)
        p = ART / "strategies_tree.txt"
        if p.exists():
            st.caption("The tree's rules, i.e. the strategies (1 = long, -1 = short, 0 = flat):")
            st.code(p.read_text(), language="text")
    plug = report("plug_report.json")
    if plug:
        st.subheader("End to end on 2025")
        st.json(plug)


st.title("Profit")
st.caption("Where to rest an MNQ limit, how likely it fills, and whether the resulting trades would pass "
           "a Topstep 50K Combine. MIS 545, team Profit.")
tabs = st.tabs(["Topstep Combine", "Limits on a chart"])
with tabs[0]:
    rules_tab()
with tabs[1]:
    chart_tab()
