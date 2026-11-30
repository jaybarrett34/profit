# Notes for the next session (2026-11-30)

## Intent (Jay)

- The model picks direction as well as placement. Direction comes from unsupervised learning: cluster recent bar windows into micro-trend regimes and setups.
- Think of it as an overfit, overdone version of ICT on purpose.
- Strategies should come out as decision trees, readable as rules.
- If it worked on Level 1 data, even delayed, we would take it to a real market. We know it won't.
- Report framing: this is gambling with extra prayers. The honest best case is "we did what we could; if this did what it claims, we'd be at Jane Street on a $700k base."

## Where it stands (first full run)

- **Fill model works.** On the 2025 holdout, AUROC is 0.85 and log loss is 0.429, against 0.443 for a baseline that only knows distance. SHAP says offset/ATR dominates, then ATR, rv30 and room_with. The market-state features add about 3%.
- **Return after a fill is unpredictable.** At a 10-bar markout, R² is about 0, and no model beats the per-offset mean on MAE. Adverse selection is visible: fills come when price runs against you, costing 1 to 3 ticks before fees.
- **The EV-threshold policy overfit.** The threshold picked on 2023-24 walk-forward (5.0) lost 4.07 ticks per fill in 2025. That is the winner's curse from taking the argmax over noisy mu.
- **The only 2025 winner was a fixed long limit 64 ticks below price.** That is beta from the 2025 uptrend, not edge.
- **No TP/SL pair has positive mean after fees.** The best fixed pair is TP 48 / SL 8 at -2.74 ticks.
- **The account Monte Carlo gives 0% pass.** The tie-break in `rules.best_policy` is now fixed (lowest blow-up wins) but has not been rerun.

## Next steps

1. Add ICT-style features in `features.py`, past-only, all from bars:
   - fair value gap (3-bar imbalance, open or filled);
   - sweep of the prior day high/low and the overnight high/low, then a reclaim;
   - displacement (range above k x ATR);
   - premium/discount (position in the day's range);
   - killzone time windows;
   - an order-block proxy (last opposite bar before displacement).
2. New `clusters.py`: KMeans and GaussianMixture on standardized windows of the last 30 to 60 bars, built from returns, OFI, CLV, VWAP distance and the ICT flags.
   - Fit on train rows only.
   - Pick K by silhouette or BIC (course week 10).
   - Cluster id becomes a feature and a strata key.
3. Direction: for each cluster, the forward-move sign on train. Then a shallow `DecisionTreeClassifier` on cluster id plus features predicts long, short or flat.
   - Export the rules with `export_text` / `plot_tree` as "the strategies".
   - Tune depth with walk-forward and show the validation curve.
4. Feed the direction into placement. The model picks the offset; score it against entering at market on the same direction. Then brackets, then the prop Monte Carlo.
5. Fix the policy overfit:
   - shrink mu toward the per-offset train mean;
   - require a minimum number of fills and stability across folds when picking the threshold;
   - pick the markout model on mean-based value (top vs bottom quintile), not MAE.
6. Optional: Level 1 test with a small Databento `tbbo`/`mbp-1` pull, or the ProjectX quote stream.
7. Then the report (CS229, 5 pages), slides (12 min), and Streamlit Community Cloud in public mode.

## Housekeeping

- Run with `uv run python -m profit.pipeline`, about 25 minutes on 2 cores. `export` alone takes about 6 minutes.
- RF depth 8 and XGB depth 4 sit on the edge of their grids; extend both grids.
- Raw bars are not committed (Databento license). The app runs in public mode without them.
- Deadlines: presentation submission Dec 1, 11:59 PM AZ (presenting 12/1 or 12/3, still to confirm). Report Dec 11.

## Update 2026-11-30, 11:40

- **Built:**
  - `direction.py`: ICT flags, PCA plus KMeans regimes (k=6, silhouette 0.13), a decision tree for long/short/flat, and contenders (majority, logistic, XGBoost, Darts LightGBM).
  - The plug-and-play `brain.joblib`.
  - `fetch.py`: bars to CSV.
  - `broker.py`: read-only localhost token broker.
  - Hosting files: `app/requirements.txt`, `.streamlit/config.toml`.
  - 36 tests, all passing.
- **Direction over 15 min:**
  - The tree has the best macro-F1 (OOS 0.376, 2025 0.382, against 0.207 for majority). Its rules are just ATR bands: low volatility is flat, mid is long, high is short.
  - Every model loses money per call after fees.
  - Regime forward means sit near 0 and flip sign in 2025.
- **End to end on 2025** (tree direction, fill-model offset, model TP/SL, one position at a time):
  - 3,646 trades at -1.28 ticks each, 29% wins.
  - With a fixed policy the account passes 0% of the time (3% blown, the rest still open after 60 days).
- **Still open:** periodic splines, MiniRocket, LIME, Darts statistical models and ensembles, the Databento vs ProjectX parity test, and running the 5/30-minute horizons through the models (their labels already exist).
