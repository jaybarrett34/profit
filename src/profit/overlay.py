"""A small chart-overlay language, our own take on a Pine-style script.

A script is YAML. `inputs` are named constants, `plots` say what to draw.
Expressions are evaluated over the signal table with a whitelisted AST:
arithmetic, comparisons, and/or/not, `x if c else y`, and the functions
abs, min, max, clip, where. No attribute access, imports or other calls.

    name: limit-ladder
    inputs: {min_ev: 0.0, min_fill: 0.3}
    plots:
      - type: marker          # marker | level | band | series
        when: trade and p_fill > min_fill and ev > min_ev
        y: price
        label: "{side_name} {offset}t  p={p_fill:.0%}  ev={ev:+.1f}"
      - type: band
        when: trade
        y: tp_price
        y2: sl_price
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

FUNCS = {"abs": np.abs, "min": np.minimum, "max": np.maximum, "clip": np.clip, "where": np.where}
TYPES = {"marker", "level", "band", "series"}
_OPS = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.Mod: np.mod, ast.Pow: np.power,
    ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
    ast.Eq: np.equal, ast.NotEq: np.not_equal,
}


class OverlayError(ValueError):
    pass


def evaluate(expr: str | float | int | bool, env: dict) -> np.ndarray:
    if not isinstance(expr, str):
        return np.asarray(expr)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise OverlayError(f"bad expression {expr!r}: {e.msg}") from None
    return np.asarray(_eval(tree.body, env))


def _eval(n, env):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool)):
        return n.value
    if isinstance(n, ast.Name):
        if n.id not in env:
            raise OverlayError(f"unknown name {n.id!r}; available: {sorted(env)}")
        return env[n.id]
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_eval(n.left, env), _eval(n.right, env))
    if isinstance(n, ast.UnaryOp):
        v = _eval(n.operand, env)
        if isinstance(n.op, ast.USub):
            return np.negative(v)
        if isinstance(n.op, ast.Not):
            return np.logical_not(v)
    if isinstance(n, ast.BoolOp):
        vals = [np.asarray(_eval(v, env), bool) for v in n.values]
        fn = np.logical_and if isinstance(n.op, ast.And) else np.logical_or
        out = vals[0]
        for v in vals[1:]:
            out = fn(out, v)
        return out
    if isinstance(n, ast.Compare):
        left, out = _eval(n.left, env), True
        for op, right in zip(n.ops, n.comparators):
            if type(op) not in _OPS:
                break
            r = _eval(right, env)
            out = np.logical_and(out, _OPS[type(op)](left, r))
            left = r
        else:
            return out
    if isinstance(n, ast.IfExp):
        return np.where(_eval(n.test, env), _eval(n.body, env), _eval(n.orelse, env))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS and not n.keywords:
        return FUNCS[n.func.id](*[_eval(a, env) for a in n.args])
    raise OverlayError(f"not allowed in overlay expressions: {ast.dump(n)[:60]}")


@dataclass
class Plot:
    type: str
    y: str
    when: str | bool = True
    y2: str | None = None
    label: str | None = None
    color: str | None = None


@dataclass
class Script:
    name: str
    plots: list[Plot]
    inputs: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str) -> "Script":
        raw = yaml.safe_load(text) or {}
        plots = []
        for p in raw.get("plots", []):
            if p.get("type") not in TYPES:
                raise OverlayError(f"plot type must be one of {sorted(TYPES)}, got {p.get('type')!r}")
            if p["type"] == "band" and not p.get("y2"):
                raise OverlayError("band needs y and y2")
            plots.append(Plot(**p))
        return cls(raw.get("name", "overlay"), plots, raw.get("inputs", {}) or {})

    def run(self, table: pd.DataFrame) -> list[dict]:
        """Return drawable items: {type, t, y, y2?, text?, color?} with only selected rows."""
        env = {c: table[c].to_numpy() for c in table.columns}
        env.update({k: v for k, v in self.inputs.items()})
        env["side_name"] = np.where(table["side"].to_numpy() > 0, "BUY", "SELL") if "side" in table else None
        out = []
        for p in self.plots:
            mask = np.broadcast_to(np.asarray(evaluate(p.when, env), bool), (len(table),))
            if not mask.any():
                continue
            y = np.broadcast_to(evaluate(p.y, env), (len(table),))[mask]
            item = {"type": p.type, "t": table["t"].to_numpy()[mask], "y": y, "color": p.color}
            if p.y2:
                item["y2"] = np.broadcast_to(evaluate(p.y2, env), (len(table),))[mask]
            if p.label:
                rows = table[mask].assign(side_name=np.asarray(env["side_name"])[mask])
                item["text"] = [p.label.format(**r) for r in rows.to_dict("records")]
            out.append(item)
        return out


DEFAULT_SCRIPT = """\
name: profit-limit-ladder
inputs:
  min_fill: 0.25
plots:
  - type: marker
    when: trade and p_fill > min_fill
    y: price
    label: "{side_name} {offset}t  fill {p_fill:.0%}  ev {ev:+.2f}t  TP {tp} / SL {sl}"
  - type: band
    when: trade and p_fill > min_fill
    y: tp_price
    y2: sl_price
  - type: series
    y: p_fill
"""
