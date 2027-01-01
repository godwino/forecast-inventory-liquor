-- Weekly store x SKU grain (store-local Monday week_start)
CREATE TABLE IF NOT EXISTS weekly_sales_inventory (
  store_id TEXT NOT NULL, sku_id TEXT NOT NULL, category TEXT NOT NULL,
  week_start DATE NOT NULL, units_sold INT NOT NULL,
  on_hand NUMERIC NOT NULL, on_order NUMERIC NOT NULL DEFAULT 0,
  lead_time_weeks INT NOT NULL, unit_cost NUMERIC NOT NULL,
  unit_price NUMERIC NOT NULL, base_price NUMERIC NOT NULL,
  promo_flag INT NOT NULL DEFAULT 0, case_pack INT NOT NULL DEFAULT 12,
  temp_forecast NUMERIC, precip_forecast NUMERIC, macro_index NUMERIC,
  holiday_flag INT NOT NULL DEFAULT 0,
  stockout_flag INT GENERATED ALWAYS AS
    (CASE WHEN on_hand = 0 AND units_sold = 0 THEN 1 ELSE 0 END) STORED,
  censored_flag INT GENERATED ALWAYS AS
    (CASE WHEN on_hand = 0 THEN 1 ELSE 0 END) STORED,
  PRIMARY KEY (store_id, sku_id, week_start)
);
CREATE TABLE IF NOT EXISTS forecasts (
  model_version TEXT, run_ts TIMESTAMPTZ, store_id TEXT, sku_id TEXT,
  target_week DATE, horizon INT, p50 NUMERIC, p80 NUMERIC, p90 NUMERIC,
  PRIMARY KEY (model_version, run_ts, store_id, sku_id, target_week)
);
