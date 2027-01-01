# Weekly Demand Forecasting & Inventory Optimization
Independent liquor / specialty beverage retail. Forecasts store × SKU unit demand
8 weeks ahead (P50/P80/P90) to cut stockouts and tied-up working capital.

## Run everything
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.run_pipeline   # data -> backtest/ablation -> forecast -> PO
.venv/bin/python -m pytest tests/ -q
```
Outputs: `data/weekly.csv`, `outputs/backtest_summary.csv`,
`outputs/backtest_breakdown.csv`, `outputs/forecasts.csv`,
`outputs/purchase_orders.csv`, `outputs/summary.json`.

## Design
- **Grain/censoring** (`sql/`, `src/data_gen.py`): weekly store×SKU×week_start,
  POS + on-hand/on-order + lead time + cost/price + category. Stockout rows
  (`on_hand=0`, truncated sales) flagged `censored_flag` and masked in training
  so the model never learns false zero demand. 3 years synthetic data included.
- **Leakage-safe features** (`src/features.py`): at origin t, horizon ≤8 —
  demand lags/rolling shifted ≥8w, deterministic calendar/holiday windows
  (pre-ramp/event/post-dip), pay cycle, scheduled promo + price vs base +
  category promo count (cannibalization), *forecast* weather proxies (noisy,
  never actuals) interacted with cold/warm categories, macro lagged 4–8w.
- **Validation** (`src/backtest.py`): rolling-origin, 6 sliding 8-week windows,
  no random splits. wMAPE, bias, pinball, P80 coverage by horizon (1 vs 8),
  top-20% revenue SKUs, promo weeks, intermittent and cold-start SKUs.
  Ablation: Seasonal Naive → LightGBM calendar → +promo/pricing → +weather/macro.
- **Model** (`src/train_lgb.py`): global LightGBM quantile regressors P50/P80/P90,
  monotonicity enforced, tidy output with model_version/run_ts/horizon.
- **Inventory policy** (`src/policy_po.py`): weekly review; safety stock from
  P80−P50 spread × √(lead+review); reorder point and order-up-to on P80 cover;
  order qty net of on-hand/on-order, rounded to case pack, with order cost,
  cash tied on hand, weeks of cover and stockout-risk flag.

## Production notes
Swap `data_gen` for `sql/weekly_grain.sql` against POS/inventory tables; schedule
weekly; monitor wMAPE/bias/coverage drift and retrain; human-approve POs above a
cost threshold; keep forecast weather feeds (not actuals) in backtests.
