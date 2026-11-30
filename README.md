# Profit

MIS 545 final project, team Profit (Section 2, Group 5).

The question: when you rest a limit order in MNQ (Micro E-mini Nasdaq-100 futures), how far from the price should it sit, and which take-profit and stop should go with it, so that a prop-firm account (Topstep 50K Combine) passes instead of blowing up?

It's a direction model, two placement models, a bracket model and an account simulator:

0. The direction model. It turns ICT-style flags (fair value gaps, sweeps, displacement, premium/discount, killzones) and core bar features into a call. It first sorts the last 30 bars into one of 6 K-means regimes. A shallow decision tree then says long, short or flat over 15 minutes. The tree's rules are the strategies (`artifacts/strategies_tree.txt`). On the same folds it's compared against always-majority, logistic, XGBoost and a Darts LightGBM forecaster.
1. The fill model. For 9 limit distances (0 to 128 ticks), both sides, at each 5-minute decision point from 08:30 to 14:30 CT, it predicts whether the limit fills within 15 minutes. The label counts a fill only when price trades one tick through the limit.
2. The return model. Given a fill, it predicts the 10-minute markout in ticks, net of fees. Limits are placed by expected value = P(fill) x E[ticks | fill].
3. The bracket model. It predicts the P&L of each pair on a 6 x 6 grid of TP and SL distances. Per trade it picks the best pair; a single fixed pair is the baseline.
4. The account simulator replays the trades against Combine rules:
   - trailing max loss, checked on open P&L;
   - daily loss limit;
   - consistency;
   - flat by 15:05 CT.

   Daily stop, daily take, size and trade cap are tuned on 2024 to maximise the pass probability, then scored on 2025.

## Data and out-of-sample design

- Data: Databento GLBX.MDP3 1-minute OHLCV for MNQ, 2021-01-03 to 2025-12-31 (1,768,689 bars), front month by daily volume.
- Raw bars are licensed and not in this repo; put the extract at `data/mnq_history_full.csv.gz`.
- No label looks across a contract roll or past the flatten time.
- 2025 is a holdout, scored once.
- Model selection uses an expanding walk-forward: 8 test quarters over 2023 and 2024, with a purged trading day between train and test (`splits.WalkForward`).
  - GridSearchCV runs on the last 4 of those folds.
  - Every result is broken out by session bucket, volatility regime (terciles fitted on pre-2023 rows only), year and side.

## Models

- Naive distance-only baseline.
- Logistic regression and ridge.
- Random forest.
- XGBoost.
- Equal-weight soft vote over logistic, random forest and XGBoost.

All of them run inside sklearn Pipelines, so scaling and encoding are fit per fold. The run also produces validation and learning curves, and SHAP for the XGBoost models.

## Run

```sh
uv sync
uv run python -m profit.pipeline            # dataset fill markout policy tpsl shap export
uv run pytest
uv run streamlit run app/streamlit_app.py
```

The pipeline writes these to `artifacts/`:
- reports: `*_report.json`;
- strata tables: `*_strata_*.csv`;
- figures: `figures/`;
- the shipped model bundle: `models/`.

## The chart and the overlay script

The app takes bars from any feed (`profit.feed`):
- the local replay;
- an uploaded chart CSV;
- the TopstepX / ProjectX REST bars endpoint, read-only.

It draws only our model's output on top. The overlay is a small YAML script language (`profit.overlay`). Expressions run over signal columns through a whitelisted AST, so a script can't run code.

## Plug and play

All the fitted parts sit in one file, `artifacts/models/brain.joblib`. Running them takes two calls:

```python
from profit.signals import Brain, signals
rows = signals(bars, day, Brain.load())
```

- Input: 1-minute bars (t, o, h, l, c, v) for the trading day plus the 30 hours before it.
- Output: one row per 5-minute decision. Each row has the direction call and its probabilities, the regime, side, limit price, P(fill), expected ticks, TP/SL prices, and whether to trade.

## Getting bars, and keeping tokens safe

- Hosted app: upload a CSV of bars. Nothing there holds a key, and we never redistribute exchange data.
- Make the CSV on your own machine with `uv run python -m profit.fetch --day 2026-11-30 --out mnq.csv`. It reads from the local broker or from the Databento replay.
- `profit.broker` is a read-only token broker that only listens on localhost:
  - it reads the ProjectX key from macOS Keychain (`security add-generic-password -a <user> -s projectx-api -w`);
  - it keeps the session token in memory only;
  - it requires a per-run secret (stored in `~/.profit/broker.secret`, mode 0600);
  - it has no order route.

  Start it with `uv run python -m profit.broker --user <username>`.

## Deploying to Streamlit Community Cloud

1. Push the repo, including `artifacts/models` and `artifacts/*.json`, but not `data/` or `artifacts/cache`.
2. New app, entry point `app/streamlit_app.py`, Python 3.12. Cloud installs `app/requirements.txt`.
3. With no raw bars present, the app runs in public mode: the 2025 demo plus CSV upload.

## The hosted app

`app/streamlit_app.py` is deliberately thin. It holds no keys, has no feed code, and reads no raw extract. It offers:
- the 2025 demo, in ticks relative to the decision price;
- running the saved model on an uploaded CSV of bars;
- the prop-rules and results tabs.

Fetching data and live wiring are local tools (`profit.fetch`, `profit.broker`).
