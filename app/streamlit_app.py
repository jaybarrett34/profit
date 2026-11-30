"""Profit: limit placement and prop-rule-aware brackets for MNQ.

Run locally:  uv run streamlit run app/streamlit_app.py
Public mode (no raw prices, e.g. Streamlit Community Cloud): set PROFIT_PUBLIC=1
or let it fall back automatically when the local bar extract is absent.
"""
from __future__ import annotations

import json
import os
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
BARS = ART / "cache" / "bars.parquet"
PUBLIC = os.environ.get("PROFIT_PUBLIC") == "1" or not BARS.exists()

st.set_page_config(page_title="Profit: MNQ limit placement", layout="wide")


@st.cache_resource
def brain():
    from profit.signals import Brain
    return Brain.load(MODELS)


@st.cache_resource
def replay_feed():
    from profit.feed import ReplayFeed
    return ReplayFeed(BARS, since=DEFAULT.splits.holdout_start)


@st.cache_data
def public_signals() -> pd.DataFrame:
    return pd.read_parquet(MODELS / "public_signals.parquet")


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
        sources = (["Public demo (2025, relative ticks)", "Upload chart CSV"] if PUBLIC else
                   ["Replay 2025 holdout", "Upload chart CSV", "TopstepX via local broker"])
        src = st.radio("Chart feed", sources)
        script_text = st.text_area("Overlay script", DEFAULT_SCRIPT, height=300,
                                   help="YAML. Expressions can use any signal column and the inputs.")
    bars, relative = None, False
    try:
        if src.startswith("Public"):
            sig = public_signals()
            day = left.selectbox("Trading day", sorted(sig["day"].unique())[::-1])
            table = sig[sig["day"] == day].copy()
            table = table.assign(price=table["limit_rel"], tp_price=table["tp_rel"], sl_price=table["sl_rel"])
            relative = True
        else:
            from profit.signals import signals
            if src.startswith("Replay"):
                feed = replay_feed()
            elif src.startswith("Upload"):
                from profit.feed import CSVFeed
                up = left.file_uploader("CSV with t,o,h,l,c,v (UTC)", type="csv")
                if not up:
                    st.info("Upload 1-minute bars (t,o,h,l,c,v, UTC) to run the model. Make one locally with "
                            "`uv run python -m profit.fetch --day YYYY-MM-DD --out mnq.csv`; include the "
                            "30 hours before the session.")
                    return
                feed = CSVFeed(up)
            else:
                from profit.feed import BrokerFeed
                feed = BrokerFeed()
            day = left.selectbox("Trading day", feed.days()[::-1])
            bars = feed.session(day)
            table = signals(bars, day, brain())
            bars = bars[bars["day"] == day]
        items = Script.parse(script_text).run(table) if len(table) else []
    except OverlayError as e:
        st.error(f"Overlay script: {e}")
        return
    except Exception as e:  # feed problems are shown, not raised
        st.error(f"{type(e).__name__}: {e}")
        return
    with right:
        st.plotly_chart(draw(bars, table, items, relative), use_container_width=True)
        trades = table[table["trade"]] if "trade" in table else table
        st.caption(f"{len(table)} decisions, {len(trades)} above the EV threshold. "
                   "EV is fill probability x expected ticks after fees, from the walk-forward-tuned models.")
        cols = [c for c in ["t", "dir", "regime", "p_long", "p_short", "side", "offset", "p_fill", "mu", "ev", "tp", "sl",
                             "realised"] if c in table]
        st.dataframe(trades[cols].round({c: 3 for c in cols if c != "t"}), use_container_width=True, hide_index=True)
        if not relative and len(trades):
            explain(trades)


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
st.caption("Where to rest an MNQ limit, how likely it fills, and which bracket keeps a prop account alive. "
           "Bars come from any parsed chart feed; only our model's output is drawn on top.")
tabs = st.tabs(["Chart", "Prop rules", "Results"])
with tabs[0]:
    chart_tab()
with tabs[1]:
    rules_tab()
with tabs[2]:
    results_tab()
