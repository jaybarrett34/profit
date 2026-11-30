"""End-to-end run. `python -m profit.pipeline [step ...]`

Steps: dataset, fill, markout, policy, tpsl, shap. Each step reads the previous
step's artifacts from artifacts/ so a step can be rerun alone.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, learning_curve, validation_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import DEFAULT, Config  # noqa: E402
from .data import load_bars  # noqa: E402
from .evaluate import by_strata, calibration, clf_metrics, reg_metrics  # noqa: E402
from .labels import bracket_outcomes, build_fill_table  # noqa: E402
from .models import classifiers, design, regressors  # noqa: E402
from .rules import DayPolicy, best_policy, monte_carlo, trade_days  # noqa: E402
from .splits import Regimes, WalkForward, holdout_mask, strata  # noqa: E402
from .tpsl import bracket_design, bracket_path, choose, long_table, non_overlapping, score_grid  # noqa: E402

CFG = DEFAULT
MEMBERS = ["logit", "rf", "xgb"]      # soft-vote members; "naive" is a baseline only
ART = CFG.artifacts
CACHE = ART / "cache"
FIG = ART / "figures"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_json(obj, name: str):
    (ART / name).write_text(json.dumps(obj, indent=2, default=str))


def _sample(frame: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Sample whole decisions (all sides and offsets of a bar stay together)."""
    bars = frame["bar"].unique()
    keep = np.random.default_rng(seed).choice(bars, int(len(bars) * frac), replace=False)
    return frame[frame["bar"].isin(keep)].reset_index(drop=True)


# ---------------------------------------------------------------- dataset
def step_dataset(cfg: Config = CFG):
    CACHE.mkdir(parents=True, exist_ok=True)
    bars = load_bars(cfg=cfg)
    bars.to_parquet(CACHE / "bars.parquet")
    fills = build_fill_table(bars, cfg)
    fills.to_parquet(CACHE / "fills.parquet")
    log("dataset", bars.shape, fills.shape)


def _load():
    return pd.read_parquet(CACHE / "bars.parquet"), pd.read_parquet(CACHE / "fills.parquet")


# ---------------------------------------------------------------- generic tuned walk-forward
def tune_and_walk(frame, y_col, zoo, scoring, kind, tag, frac, cfg=CFG):
    """GridSearchCV on the last 4 dev folds, then expanding walk-forward OOS over all folds,
    then a single fit on all dev data scored once on the 2025 holdout."""
    hold = holdout_mask(frame, cfg)
    dev, test = frame[~hold].reset_index(drop=True), frame[hold].reset_index(drop=True)
    tune = _sample(dev, frac, cfg.seed)
    Xd, yd = design(tune), tune[y_col].to_numpy()
    regimes = Regimes().fit(dev.loc[pd.to_datetime(dev["day"]) < pd.Timestamp(cfg.splits.first_test), "rv30"])

    best, cv_tables = {}, {}
    for name, (pipe, grid) in zoo(Xd, cfg.seed).items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=WalkForward(tune["day"].to_numpy(), last=4),
                          scoring=scoring, n_jobs=1, refit=False)
        gs.fit(Xd, yd)
        best[name] = clone(pipe).set_params(**gs.best_params_)
        cv_tables[name] = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
        log(tag, name, gs.best_params_, round(gs.best_score_, 5), f"{time.time() - t0:.0f}s")

    oos = []
    for fold, (tr, te) in enumerate(WalkForward(tune["day"].to_numpy()).split()):
        te_days = pd.to_datetime(tune["day"].iloc[te]).agg(["min", "max"])
        te_full = dev[(pd.to_datetime(dev["day"]) >= te_days["min"]) & (pd.to_datetime(dev["day"]) <= te_days["max"])]
        Xtr, ytr, Xte = Xd.iloc[tr], yd[tr], design(te_full)
        pred = pd.DataFrame(index=te_full.index)
        for name, m in best.items():
            m = clone(m).fit(Xtr, ytr)
            pred[name] = m.predict_proba(Xte)[:, 1] if kind == "clf" else m.predict(Xte)
        if kind == "clf":
            pred["vote"] = pred[MEMBERS].mean(axis=1)         # equal-weight soft vote
        pred["fold"] = fold
        oos.append(pred)
        log(tag, "fold", fold, len(tr), len(te_full))
    oos = pd.concat(oos)
    oos_frame = dev.loc[oos.index]
    y_oos = oos_frame[y_col].to_numpy()
    groups = strata(oos_frame, regimes, cfg)
    fn = clf_metrics if kind == "clf" else reg_metrics
    cols = [c for c in oos.columns if c != "fold"]
    contenders = [c for c in cols if c != "naive"]
    report = {"oos": {c: fn(y_oos, oos[c].to_numpy()) for c in cols}}
    pick = max(contenders, key=lambda c: report["oos"][c]["auroc"] if kind == "clf" else -report["oos"][c]["mae"])
    by_strata(y_oos, oos[pick].to_numpy(), groups, kind).to_csv(ART / f"{tag}_strata_{pick}.csv", index=False)

    final = {name: clone(m).fit(Xd, yd) for name, m in best.items()}
    Xh = design(test)
    hp = pd.DataFrame(index=test.index)
    for name, m in final.items():
        hp[name] = m.predict_proba(Xh)[:, 1] if kind == "clf" else m.predict(Xh)
    if kind == "clf":
        hp["vote"] = hp[MEMBERS].mean(axis=1)                 # same equal-weight soft vote
    yh = test[y_col].to_numpy()
    report["holdout"] = {c: fn(yh, hp[c].to_numpy()) for c in hp.columns}
    report["picked_on_oos"] = pick
    report["tuning"] = {k: v.to_dict("records") for k, v in cv_tables.items()}
    by_strata(yh, hp[pick].to_numpy(), strata(test, regimes, cfg), kind).to_csv(
        ART / f"{tag}_holdout_strata_{pick}.csv", index=False)
    if kind == "clf":
        calibration(yh, hp[pick].to_numpy()).to_csv(ART / f"{tag}_calibration.csv", index=False)
    joblib.dump({"models": final, "regimes": regimes, "pick": pick}, CACHE / f"{tag}_models.joblib")
    pd.concat([oos.add_prefix("oos_"), oos_frame[["bar", "side", "offset"]]], axis=1).to_parquet(CACHE / f"{tag}_oos.parquet")
    hp.to_parquet(CACHE / f"{tag}_holdout.parquet")
    save_json(report, f"{tag}_report.json")
    curves(best["xgb"], Xd, yd, tune["day"].to_numpy(), scoring, tag)
    return report


def curves(model, X, y, days, scoring, tag):
    """Validation curve over tree depth and a learning curve, course style (mean +/- 1 std)."""
    FIG.mkdir(parents=True, exist_ok=True)
    step = [k for k in model.get_params() if k.endswith("__max_depth")][0]
    cv = WalkForward(days, last=2)
    depths = [2, 4, 6, 8]
    tr, va = validation_curve(model, X, y, param_name=step, param_range=depths, cv=cv, scoring=scoring, n_jobs=1)
    sizes, ltr, lva = learning_curve(model, X, y, train_sizes=[0.2, 0.4, 0.7, 1.0], cv=cv, scoring=scoring,
                                     n_jobs=1, shuffle=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, xs, a_tr, a_va, lab in ((ax[0], depths, tr, va, "max_depth"), (ax[1], sizes, ltr, lva, "training rows")):
        for arr, name in ((a_tr, "train"), (a_va, "walk-forward validation")):
            m, s = arr.mean(1), arr.std(1)
            a.plot(xs, m, marker="o", label=name)
            a.fill_between(xs, m - s, m + s, alpha=0.15)
        a.set_xlabel(lab)
        a.set_ylabel(scoring)
        a.legend()
    fig.suptitle(f"{tag}: XGBoost diagnostics")
    fig.tight_layout()
    fig.savefig(FIG / f"{tag}_curves.png", dpi=130)
    plt.close(fig)


def step_fill(cfg=CFG):
    _, fills = _load()
    return tune_and_walk(fills, "filled", classifiers, "neg_log_loss", "clf", "fill", 0.30, cfg)


def step_markout(cfg=CFG):
    _, fills = _load()
    filled = fills[fills["filled"] == 1].dropna(subset=["markout"]).reset_index(drop=True)
    return tune_and_walk(filled, "markout", regressors, "neg_mean_absolute_error", "reg", "markout", 0.30, cfg)


# ---------------------------------------------------------------- policy: where to place the limit
def expected_value(fills: pd.DataFrame, p_fill: np.ndarray, mu: np.ndarray) -> pd.DataFrame:
    out = fills[["bar", "t", "day", "side", "offset", "price", "filled", "markout", "fill_bar", "rv30", "atr14"]].copy()
    out["p_fill"], out["mu"] = p_fill, mu
    out["ev"] = p_fill * mu                                   # unfilled limits earn zero
    out["realised"] = np.where(out["filled"] == 1, out["markout"].fillna(0), 0.0)
    return out


def best_per_decision(ev: pd.DataFrame) -> pd.DataFrame:
    i = ev.groupby("bar")["ev"].idxmax()
    return ev.loc[i].sort_values("bar")


def policy_table(chosen: pd.DataFrame, thresholds) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        sel = chosen[chosen["ev"] > th]
        f = sel[sel["filled"] == 1]
        rows.append({"threshold": th, "decisions": len(sel), "fills": len(f),
                     "ticks_per_fill": f["realised"].mean() if len(f) else np.nan,
                     "total_ticks": sel["realised"].sum()})
    return pd.DataFrame(rows)


def _model_preds(fills, cfg=CFG):
    """Fill probability and markout for every (decision, side, offset), from saved models."""
    fm, mm = joblib.load(CACHE / "fill_models.joblib"), joblib.load(CACHE / "markout_models.joblib")
    X = design(fills)
    pf = np.mean([fm["models"][k].predict_proba(X)[:, 1] for k in MEMBERS], axis=0) if fm["pick"] == "vote" \
        else fm["models"][fm["pick"]].predict_proba(X)[:, 1]
    mu = mm["models"][mm["pick"]].predict(X)
    return pf, mu


def step_policy(cfg=CFG):
    bars, fills = _load()
    fo, mo = pd.read_parquet(CACHE / "fill_oos.parquet"), pd.read_parquet(CACHE / "markout_oos.parquet")
    frep, mrep = json.loads((ART / "fill_report.json").read_text()), json.loads((ART / "markout_report.json").read_text())
    fpick, mpick = frep["picked_on_oos"], mrep["picked_on_oos"]
    # EV needs a markout prediction on every OOS row, filled or not. Refit the chosen markout
    # model per walk-forward fold on earlier filled rows only, so dev EV stays out-of-sample.
    dev = fills.loc[fo.index].copy()
    mm = joblib.load(CACHE / "markout_models.joblib")
    mu = np.full(len(dev), np.nan)
    hold = holdout_mask(fills, cfg)
    devall = fills[~hold].reset_index(drop=True)
    filled_dev = devall[(devall["filled"] == 1) & devall["markout"].notna()]
    model = mm["models"][mpick]
    for tr, te in WalkForward(devall["day"].to_numpy()).split():
        lo, hi = pd.to_datetime(devall["day"].iloc[te]).agg(["min", "max"])
        tr_rows = filled_dev[pd.to_datetime(filled_dev["day"]) < lo]
        tr_rows = _sample(tr_rows, 0.3, cfg.seed)
        m = clone(model).fit(design(tr_rows), tr_rows["markout"].to_numpy())
        sel = (pd.to_datetime(dev["day"]) >= lo) & (pd.to_datetime(dev["day"]) <= hi)
        mu[sel.to_numpy()] = m.predict(design(dev[sel]))
    ev_dev = expected_value(dev, fo[f"oos_{fpick}"].to_numpy(), mu)
    chosen_dev = best_per_decision(ev_dev)
    ths = [-np.inf, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    tab_dev = policy_table(chosen_dev, ths)
    # threshold with the best total ticks on walk-forward OOS, at least 200 fills
    ok = tab_dev[tab_dev["fills"] >= 200]
    th = float(ok.loc[ok["total_ticks"].idxmax(), "threshold"]) if len(ok) else 0.0

    # baseline: the fixed (side, offset) with the best mean realised value on OOS dev
    fixed = ev_dev.groupby(["side", "offset"])["realised"].mean()
    fside, foff = fixed.idxmax()

    test = fills[hold].reset_index(drop=True)
    pf, mu_h = _model_preds(test, cfg)
    ev_h = expected_value(test, pf, mu_h)
    chosen_h = best_per_decision(ev_h)
    tab_h = policy_table(chosen_h, ths)
    base_h = ev_h[(ev_h["side"] == fside) & (ev_h["offset"] == foff)]
    both = ev_h[ev_h["offset"] == foff]
    summary = {
        "threshold_from_oos": th,
        "fixed_baseline": {"side": int(fside), "offset": int(foff)},
        "holdout_model": policy_table(chosen_h, [th]).iloc[0].to_dict(),
        "holdout_fixed_baseline": {"decisions": len(base_h), "fills": int(base_h["filled"].sum()),
                                   "ticks_per_fill": float(base_h.loc[base_h["filled"] == 1, "realised"].mean()),
                                   "total_ticks": float(base_h["realised"].sum())},
        "holdout_fixed_offset_both_sides_ticks_per_fill": float(both.loc[both["filled"] == 1, "realised"].mean()),
        "oos_table": tab_dev.to_dict("records"),
        "holdout_table": tab_h.to_dict("records"),
    }
    save_json(summary, "policy_report.json")
    ev_dev.to_parquet(CACHE / "ev_dev.parquet")
    ev_h.to_parquet(CACHE / "ev_holdout.parquet")
    log("policy", json.dumps({k: summary[k] for k in ("threshold_from_oos", "holdout_model", "holdout_fixed_baseline")}, default=str))
    return summary


# ---------------------------------------------------------------- TP/SL under prop rules
def step_tpsl(cfg=CFG, n_entries=40_000):
    bars, fills = _load()
    hold = holdout_mask(fills, cfg)
    dev = fills[~hold & (fills["filled"] == 1) & fills["offset"].isin([16, 48, 96])]
    dev = dev.sample(n=min(n_entries, len(dev)), random_state=cfg.seed).sort_values("t")
    outc = bracket_outcomes(bars, dev, cfg)
    lt = long_table(dev, outc, cfg)
    split = pd.Timestamp("2024-01-01")
    tr = lt[pd.to_datetime(lt["day"]) < split]
    va = lt[pd.to_datetime(lt["day"]) >= split]
    _, (pipe, _) = list(regressors(bracket_design(tr.head(1000)), cfg.seed).items())[2]
    model = clone(pipe).fit(bracket_design(tr), tr["pnl"].to_numpy())

    # validation: per-trade chosen pair vs one fixed pair chosen on train
    va_entries = dev[pd.to_datetime(dev["day"]) >= split]
    pred = score_grid(model, va_entries, cfg)
    tp, sl, _ = choose(pred, cfg=cfg)
    realised_model = np.array([outc.loc[i, f"pnl_{a}_{b}"] for i, a, b in zip(va_entries.index, tp, sl)])
    fixed_mean = tr.groupby(["tp", "sl"])["pnl"].mean()
    ftp, fsl = fixed_mean.idxmax()
    realised_fixed = outc.loc[va_entries.index, f"pnl_{ftp}_{fsl}"].to_numpy()
    grid_va = va.groupby(["tp", "sl"])["pnl"].mean().unstack()
    val = {"model_mean_ticks": float(realised_model.mean()), "fixed_pair": [int(ftp), int(fsl)],
           "fixed_mean_ticks": float(realised_fixed.mean()), "n_val_entries": int(len(va_entries)),
           "grid_mean_val": grid_va.round(3).to_dict()}
    final = clone(pipe).fit(bracket_design(lt), lt["pnl"].to_numpy())
    joblib.dump({"model": final, "fixed": (int(ftp), int(fsl))}, CACHE / "tpsl_model.joblib")

    # policy trades -> brackets -> account Monte Carlo
    ev_dev = pd.read_parquet(CACHE / "ev_dev.parquet")
    ev_h = pd.read_parquet(CACHE / "ev_holdout.parquet")
    th = json.loads((ART / "policy_report.json").read_text())["threshold_from_oos"]
    full = fills.set_index(["bar", "side", "offset"])

    def trades_for(ev, model_for_tpsl, fixed_pair):
        ch = best_per_decision(ev)
        ch = ch[(ch["ev"] > th) & (ch["filled"] == 1)]
        e = full.loc[list(zip(ch["bar"], ch["side"], ch["offset"]))].reset_index()
        out = {}
        if model_for_tpsl is not None:
            a, b, _ = choose(score_grid(model_for_tpsl, e, cfg), cfg=cfg)
            out["model"] = a, b
        out["fixed"] = (np.full(len(e), fixed_pair[0]), np.full(len(e), fixed_pair[1]))
        res = {}
        for k, (a, b) in out.items():
            path = bracket_path(bars, e, a.astype(float), b.astype(float), cfg)
            t = pd.concat([e[["bar", "t", "day", "side", "offset"]], path], axis=1)
            t["tp"], t["sl"] = a, b
            res[k] = non_overlapping(t.sort_values("bar"))
        return res

    dev24 = ev_dev[pd.to_datetime(ev_dev["day"]) >= split]
    tr_dev = trades_for(dev24, model, (ftp, fsl))
    mc = {}
    for k, t in tr_dev.items():
        pol, res, table = best_policy(trade_days(t), seed=cfg.seed)
        table.to_csv(ART / f"rules_policy_grid_{k}.csv", index=False)
        mc[k] = {"chosen_on_2024": res}
    tr_h = trades_for(ev_h, final, (ftp, fsl))
    for k, t in tr_h.items():
        t.to_parquet(CACHE / f"trades_holdout_{k}.parquet")
        pol = DayPolicy(**mc[k]["chosen_on_2024"]["policy"])
        mc[k]["holdout_2025"] = monte_carlo(trade_days(t), pol, n_paths=3000, seed=cfg.seed + 1)
        mc[k]["holdout_trade_stats"] = {"n": len(t), "mean_ticks": float(t["pnl"].mean()),
                                        "win_rate": float((t["pnl"] > 0).mean())}
    rep = {"validation_2024": val, "account": mc}
    save_json(rep, "tpsl_report.json")
    log("tpsl", json.dumps(val, default=str)[:400])
    log("account", json.dumps(mc, default=str)[:900])
    return rep


# ---------------------------------------------------------------- SHAP
def step_shap(cfg=CFG, n=4000):
    import shap
    FIG.mkdir(parents=True, exist_ok=True)
    _, fills = _load()
    test = fills[holdout_mask(fills, cfg)].sample(n, random_state=cfg.seed)
    out = {}
    for tag, key, frame in (("fill", "fill_models.joblib", test),
                            ("markout", "markout_models.joblib", test[test["filled"] == 1])):
        pipe = joblib.load(CACHE / key)["models"]["xgb"]
        X = design(frame)
        pre, est = pipe[:-1], pipe[-1]
        Xt = pre.transform(X)
        names = [s.split("__", 1)[1] for s in pre.get_feature_names_out()]
        sv = shap.TreeExplainer(est).shap_values(Xt)
        imp = pd.Series(np.abs(sv).mean(0), index=names)
        imp = imp.groupby(lambda s: "dow" if s.startswith("dow") else s).sum().sort_values(ascending=False)
        out[tag] = imp.round(5).to_dict()
        plt.figure()
        shap.summary_plot(sv, pd.DataFrame(Xt, columns=names), show=False, max_display=14)
        plt.title(f"SHAP, {tag} model (XGBoost, 2025 holdout sample)")
        plt.tight_layout()
        plt.savefig(FIG / f"shap_{tag}.png", dpi=130)
        plt.close("all")
    save_json(out, "shap_importance.json")
    log("shap", {k: list(v)[:5] for k, v in out.items()})
    return out


# ---------------------------------------------------------------- export for the app
def score_end_to_end(sig: pd.DataFrame, bars: pd.DataFrame, fills: pd.DataFrame, cfg=CFG) -> dict:
    """2025 signals -> did the limit fill -> model bracket -> one position at a time -> account simulator."""
    out = ART / "models"
    real = fills.set_index(["t", "side", "offset"])
    r = real.reindex(list(zip(sig["t"], sig["side"], sig["offset"])))
    sig = sig.copy()
    sig["filled"] = r["filled"].fillna(0).to_numpy()
    sig["realised"] = np.where(sig["filled"] == 1, r["markout"].fillna(0).to_numpy(), 0.0)
    sig["fill_bar"], sig["gbar"] = r["fill_bar"].to_numpy(), r["bar"].to_numpy()   # global bar indices
    sig["price"] = r["price"].to_numpy()
    keep = ["day", "t", "side", "offset", "dir", "regime", "p_long", "p_flat", "p_short", "p_fill", "mu", "ev",
            "tp", "sl", "bracket_ev", "trade", "limit_rel", "tp_rel", "sl_rel", "realised"]
    sig[keep].to_parquet(out / "public_signals.parquet")
    e = sig[sig["trade"] & (sig["filled"] == 1)].copy()
    e["fill_bar"], e["bar"] = e["fill_bar"].astype(int), e["gbar"].astype(int)
    path = bracket_path(bars, e, e["tp"].astype(float).to_numpy(), e["sl"].astype(float).to_numpy(), cfg)
    trades = non_overlapping(pd.concat([e[["bar", "t", "day", "side", "offset", "tp", "sl"]], path], axis=1)
                             .sort_values("bar"))
    trades[["t", "day", "side", "offset", "tp", "sl", "pnl", "mae"]].to_parquet(out / "trades_holdout_model.parquet")
    rep = {"decisions": len(sig), "calls": int(sig["trade"].sum()), "filled_calls": int(len(e)),
           "markout_ticks_per_filled_call": float(e["realised"].mean()),
           "trades_non_overlapping": len(trades), "bracket_ticks_per_trade": float(trades["pnl"].mean()),
           "win_rate": float((trades["pnl"] > 0).mean()),
           "account_fixed_policy": monte_carlo(trade_days(trades), DayPolicy(), n_paths=3000, seed=cfg.seed)}
    _, best_res, _ = best_policy(trade_days(trades), seed=cfg.seed)
    rep["account_best_policy_in_sample_2025_for_reference"] = best_res
    return rep


def step_export(cfg=CFG):
    """Ship the plug-and-play bundle and score it end to end on 2025.

    brain.joblib = direction tree (with its regime clusterer), fill models, per-(side, offset)
    markout averages, TP/SL model. No raw prices leave artifacts/cache."""
    from .feed import FrameFeed
    from .signals import Brain, signals
    out = ART / "models"
    out.mkdir(parents=True, exist_ok=True)
    fm, mm = joblib.load(CACHE / "fill_models.joblib"), joblib.load(CACHE / "markout_models.joblib")
    dm = joblib.load(CACHE / "direction_models.joblib")
    tp = joblib.load(CACHE / "tpsl_model.joblib")
    fills = pd.read_parquet(CACHE / "fills.parquet")
    dev_f = fills[~holdout_mask(fills, cfg) & (fills["filled"] == 1)]
    mu_table = {(int(a), int(b)): float(v) for (a, b), v in dev_f.groupby(["side", "offset"])["markout"].mean().items()}
    brain = {"fill": {"models": {k: fm["models"][k] for k in MEMBERS}, "pick": fm["pick"]},
             "markout": {"models": {mm["pick"]: mm["models"][mm["pick"]]}, "pick": mm["pick"]},
             "tpsl": tp, "threshold": 0.0, "direction": dm["models"]["tree"], "mu_table": mu_table}
    joblib.dump(brain, out / "brain.joblib", compress=3)
    b = Brain(**brain)
    bars = pd.read_parquet(CACHE / "bars.parquet")
    feed = FrameFeed(bars[pd.to_datetime(bars["day"]) >= pd.Timestamp(cfg.splits.holdout_start) - pd.Timedelta(days=4)]
                     .reset_index(drop=True), cfg)
    rows = []
    for day in feed.days():
        if pd.Timestamp(day) < pd.Timestamp(cfg.splits.holdout_start):
            continue
        sig = signals(feed.session(day), day, b, cfg)
        if len(sig):
            sig["day"] = str(day)
            rows.append(sig)
    sig = pd.concat(rows, ignore_index=True)
    sig.to_parquet(CACHE / "signals_2025.parquet")
    rep = score_end_to_end(sig, bars, fills, cfg)
    save_json(rep, "plug_report.json")
    log("export", json.dumps(rep, default=str)[:600])


STEPS = {"dataset": step_dataset, "fill": step_fill, "markout": step_markout,
         "policy": step_policy, "tpsl": step_tpsl, "shap": step_shap,
         "export": step_export}



# ---------------------------------------------------------------- direction (clusters -> tree, plus Darts)
def _direction_scores(y, proba, pred, fwd, fee):
    from sklearn.metrics import accuracy_score, f1_score, log_loss
    act = pred != 0
    pnl = np.where(act, pred * fwd - fee, 0.0)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "f1_macro": float(f1_score(y, pred, average="macro")),
            "log_loss": float(log_loss(y, proba, labels=[-1, 0, 1])) if proba is not None else None,
            "acts": int(act.sum()), "ticks_per_act": float(pnl[act].mean()) if act.any() else 0.0,
            "hit_rate": float((pnl[act] > 0).mean()) if act.any() else 0.0}


def darts_direction(train: pd.DataFrame, test: pd.DataFrame, h: int, cfg=CFG):
    """Darts LightGBM forecaster on the decision-point return series with past covariates.
    Forecasts the next h/5 five-minute returns; their sum's sign is the direction."""
    from darts import TimeSeries
    from darts.models import LightGBMModel
    from .direction import CORE, ICT
    steps = max(1, h // cfg.labels.decision_every)
    both = pd.concat([train, test]).reset_index(drop=True)
    ret = both["r5"].fillna(0.0).to_numpy(dtype="float32")
    cov = both[CORE + ICT].fillna(0.0).to_numpy(dtype="float32")
    target = TimeSeries.from_values(ret)
    covs = TimeSeries.from_values(cov)
    n_tr = len(train)
    model = LightGBMModel(lags=12, lags_past_covariates=[-1], output_chunk_length=steps,
                          random_state=cfg.seed, verbose=-1, n_estimators=200, learning_rate=0.05)
    model.fit(target[:n_tr], past_covariates=covs[:n_tr])
    fc = model.historical_forecasts(target, past_covariates=covs, start=n_tr, forecast_horizon=steps,
                                    stride=1, retrain=False, last_points_only=False, verbose=False)
    sums = np.array([f.values().sum() for f in fc])
    # forecast made at point i covers i..i+steps-1, i.e. the move AFTER decision i-1
    out = np.full(len(test), np.nan)
    m = min(len(sums), len(test) - 1)
    out[:m] = sums[1:m + 1] if len(sums) > m else np.r_[sums[1:], np.nan][:m]
    return out


def step_direction(cfg=CFG, h=15, k=None):
    from sklearn.metrics import f1_score
    from .direction import choose_k, direction_models, tree_rules
    from .direction import direction_table
    direction_table(pd.read_parquet(CACHE / "bars.parquet"), cfg).to_parquet(CACHE / "direction.parquet")
    d = pd.read_parquet(CACHE / "direction.parquet").dropna(subset=[f"y{h}"]).reset_index(drop=True)
    y_col, fwd_col = f"y{h}", f"fwd{h}"
    fee = cfg.contract.fee_round_trip / cfg.contract.tick_value
    hold = holdout_mask(d, cfg)
    dev, test = d[~hold].reset_index(drop=True), d[hold].reset_index(drop=True)
    pre = dev[pd.to_datetime(dev["day"]) < pd.Timestamp(cfg.splits.first_test)]
    ks = choose_k(pre)
    k = k or int(ks.loc[ks["silhouette"].idxmax(), "k"])
    log("direction k", k, ks.round(3).to_dict("records"))
    y = dev[y_col].astype(int).to_numpy()
    best, tuning = {}, {}
    for name, (pipe, grid) in direction_models(k, cfg.seed).items():
        if grid:
            gs = GridSearchCV(pipe, grid, cv=WalkForward(dev["day"].to_numpy(), last=4), scoring="f1_macro",
                              n_jobs=1, refit=False).fit(dev, y)
            best[name] = clone(pipe).set_params(**gs.best_params_)
            tuning[name] = {"best": gs.best_params_, "cv": pd.DataFrame(gs.cv_results_)[
                ["params", "mean_test_score", "std_test_score"]].to_dict("records")}
        else:
            best[name] = pipe
        log("direction tuned", name, tuning.get(name, {}).get("best"))
    oos = {n: [] for n in list(best) + ["darts_lgbm"]}
    idx_all = []
    for fold, (tr, te) in enumerate(WalkForward(dev["day"].to_numpy()).split()):
        idx_all.append(te)
        for name, m in best.items():
            m = clone(m).fit(dev.iloc[tr], y[tr])
            oos[name].append((m.predict(dev.iloc[te]), m.predict_proba(dev.iloc[te])))
        s = darts_direction(dev.iloc[tr], dev.iloc[te], h, cfg)
        pred = np.where(np.isnan(s), 0, np.sign(s)).astype(int)
        oos["darts_lgbm"].append((pred, None))
        log("direction fold", fold, len(tr), len(te))
    te_all = np.concatenate(idx_all)
    y_oos, fwd_oos = y[te_all], dev[fwd_col].to_numpy()[te_all]
    rep = {"horizon_min": h, "k": k, "silhouette": ks.to_dict("records"), "tuning": tuning, "oos": {}, "holdout": {}}
    for name, parts in oos.items():
        pred = np.concatenate([p for p, _ in parts])
        proba = None if parts[0][1] is None else np.vstack([q for _, q in parts])
        rep["oos"][name] = _direction_scores(y_oos, proba, pred, fwd_oos, fee)
    yh, fh = test[y_col].astype(int).to_numpy(), test[fwd_col].to_numpy()
    final = {n: clone(m).fit(dev, y) for n, m in best.items()}
    for name, m in final.items():
        rep["holdout"][name] = _direction_scores(yh, m.predict_proba(test), m.predict(test), fh, fee)
    s = darts_direction(dev, test, h, cfg)
    rep["holdout"]["darts_lgbm"] = _direction_scores(yh, None, np.where(np.isnan(s), 0, np.sign(s)).astype(int), fh, fee)
    # regime table: what each cluster does next, on training data vs 2025
    reg = final["tree"].named_steps["regime"]
    for part, frame in (("dev", dev), ("holdout", test)):
        g = pd.DataFrame({"regime": reg.regime(frame), "fwd": frame[fwd_col].to_numpy()})
        rep[f"regimes_{part}"] = g.groupby("regime")["fwd"].agg(["count", "mean", "std"]).round(2).reset_index().to_dict("records")
    sfx = "" if h == 15 else f"_{h}m"               # 15 min is the shipped horizon
    (ART / f"strategies_tree{sfx}.txt").write_text(tree_rules(final["tree"]))
    joblib.dump({"models": final, "k": k, "h": h}, CACHE / f"direction_models{sfx}.joblib")
    save_json(rep, f"direction_report{sfx}.json")
    log("direction oos", {n: (round(v["f1_macro"], 3), round(v["ticks_per_act"], 2)) for n, v in rep["oos"].items()})
    log("direction holdout", {n: (round(v["f1_macro"], 3), round(v["ticks_per_act"], 2)) for n, v in rep["holdout"].items()})
    return rep


STEPS["direction"] = step_direction
STEPS["direction5"] = lambda cfg=CFG: step_direction(cfg, h=5)
STEPS["direction30"] = lambda cfg=CFG: step_direction(cfg, h=30)

if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    for s in sys.argv[1:] or list(STEPS):
        log("==>", s)
        STEPS[s]()
