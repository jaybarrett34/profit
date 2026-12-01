"""Turn whatever a feed hands us into canonical 1-minute bars: t (UTC), o, h, l, c, v.

Deliberately forgiving ("hacky-fixed"), because chart exports disagree on everything:
- column names: time/timestamp/date+time, open/high/low/close/volume, any case;
- timestamps: ISO strings, epoch seconds/ms/ns, naive (assumed UTC unless `tz` is given);
- prices: floats, or Databento fixed-point integers (1e-9 units);
- frequency: anything finer than 1 minute (seconds, trades) is resampled up to 1-minute bars;
- junk: duplicate stamps, unsorted rows, highs below the body, NaN rows.
Coarser bars than 1 minute are refused: the model's features are defined on 1-minute bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALIASES = {
    "t": ("t", "time", "timestamp", "datetime", "date_time", "ts_event", "ts", "start"),
    "o": ("o", "open", "open_price"),
    "h": ("h", "high", "high_price"),
    "l": ("l", "low", "low_price"),
    "c": ("c", "close", "close_price", "last", "price"),
    "v": ("v", "volume", "vol", "size", "qty", "quantity"),
}


def _pick(cols: dict[str, str], key: str) -> str | None:
    for a in ALIASES[key]:
        if a in cols:
            return cols[a]
    return None


def _to_utc(raw: pd.Series, tz: str | None) -> pd.Series:
    if pd.api.types.is_numeric_dtype(raw):
        x = raw.astype("float64")
        unit = "ns" if x.abs().max() > 1e17 else "ms" if x.abs().max() > 1e11 else "s"
        return pd.to_datetime(x, unit=unit, utc=True)
    t = pd.to_datetime(raw, utc=False, format="mixed")
    if t.dt.tz is None:
        t = t.dt.tz_localize(tz or "UTC")
    return t.dt.tz_convert("UTC")


def to_bars(obj, tz: str | None = None, allow_coarse: bool = False) -> pd.DataFrame:
    """Canonical bars from a DataFrame, a list of dicts (e.g. ProjectX `bars`), or a CSV path/buffer."""
    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
    elif isinstance(obj, (list, tuple)):
        df = pd.DataFrame(list(obj))
    else:
        df = pd.read_csv(obj)
    cols = {str(c).strip().lower(): c for c in df.columns}
    if _pick(cols, "t") is None and {"date", "time"} <= set(cols):        # split date / time columns
        df["__t"] = df[cols["date"]].astype(str) + " " + df[cols["time"]].astype(str)
        cols["t"] = "__t"
    tcol, ccol = _pick(cols, "t"), _pick(cols, "c")
    if tcol is None or ccol is None:
        raise ValueError(f"need a time and a close/price column; got {list(df.columns)}")
    out = pd.DataFrame({"t": _to_utc(df[tcol], tz)})
    for k in "ohlc":
        src = _pick(cols, k) or ccol                      # trades: o=h=l=c=price
        out[k] = pd.to_numeric(df[src], errors="coerce")
    vcol = _pick(cols, "v")
    out["v"] = pd.to_numeric(df[vcol], errors="coerce").fillna(0) if vcol else 0.0
    if out["c"].abs().median() > 1e8:                     # Databento fixed-point prices
        out[list("ohlc")] = out[list("ohlc")] * 1e-9
    out = out.dropna(subset=list("ohlc")).sort_values("t").drop_duplicates("t", keep="last")

    step = out["t"].diff().dt.total_seconds().median() if len(out) > 1 else 60.0
    if step > 60 and not allow_coarse:
        raise ValueError(f"bars are {step / 60:.0f}-minute; the model needs 1-minute bars")
    if step > 60:
        out = upsample(out, int(round(step / 60)))
    if step < 60:                                          # seconds or trades -> 1-minute bars
        g = out.set_index("t").resample("1min", label="left", closed="left")
        out = pd.DataFrame({"o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(),
                            "c": g["c"].last(), "v": g["v"].sum()}).dropna(subset=["c"]).reset_index()
    body_hi, body_lo = out[["o", "c"]].max(axis=1), out[["o", "c"]].min(axis=1)
    out["h"] = np.maximum(out["h"], body_hi)
    out["l"] = np.minimum(out["l"], body_lo)
    out["instrument_id"] = 0
    return out.reset_index(drop=True)[["t", "o", "h", "l", "c", "v", "instrument_id"]]


def upsample(bars: pd.DataFrame, n: int, tick: float = 0.25) -> pd.DataFrame:
    """Naive: split each n-minute bar into n one-minute bars walking open -> nearer extreme ->
    farther extreme -> close. Totals (high, low, volume) match; the path inside is a guess."""
    rows = []
    for r in bars.itertuples(index=False):
        first, second = (r.l, r.h) if abs(r.o - r.l) < abs(r.o - r.h) else (r.h, r.l)
        knots = np.array([r.o, first, second, r.c])
        path = np.interp(np.linspace(0, 3, n + 1), np.arange(4), knots)
        path = np.round(path / tick) * tick
        hit = {min(n - 1, n // 3): first, min(n - 1, (2 * n) // 3): second}   # where each extreme is touched
        for k in range(n):
            o, c = path[k], path[k + 1]
            ext = hit.get(k)
            hi, lo = max(o, c), min(o, c)
            if ext is not None:
                hi, lo = max(hi, ext), min(lo, ext)
            rows.append((r.t + pd.Timedelta(minutes=k), o, hi, lo, c, r.v / n))
    out = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v"])
    return out


def pad_history(bars: pd.DataFrame, minutes: int = 1800, seed: int = 0, tick: float = 0.25) -> pd.DataFrame:
    """Prepend a made-up random walk so a short chart (e.g. a screenshot) has the warm-up the
    features need. Its volatility matches the input's typical 1-minute range and it ends exactly at
    the first real open. Rows it adds are flagged padded=True."""
    rng = np.random.default_rng(seed)
    rng_ticks = max(2.0, float(((bars["h"] - bars["l"]) / tick).median()))
    steps = rng.normal(0, rng_ticks * 0.6, minutes).round() * tick
    c = bars["o"].iloc[0] - steps[::-1].cumsum()[::-1]           # walks back from the first open
    c = np.r_[c[1:], bars["o"].iloc[0]]
    o = np.r_[c[0], c[:-1]]
    wick = np.abs(rng.normal(0, rng_ticks * 0.3, (2, minutes))).round() * tick
    t = bars["t"].iloc[0] - pd.to_timedelta(np.arange(minutes, 0, -1), unit="min")
    pad = pd.DataFrame({"t": t, "o": o, "h": np.maximum(o, c) + wick[0], "l": np.minimum(o, c) - wick[1], "c": c,
                        "v": float(bars["v"].median() or 1), "instrument_id": bars["instrument_id"].iloc[0]})
    out = pd.concat([pad, bars], ignore_index=True)
    out["padded"] = np.r_[np.ones(minutes, bool), np.zeros(len(bars), bool)]
    return out
