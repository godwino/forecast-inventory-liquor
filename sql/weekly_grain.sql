-- Aggregate daily POS + inventory snapshots to weekly store x SKU grain.
-- Censored demand: zero/low sales while on_hand = 0 is a stockout, not true
-- zero demand; downstream training masks censored_flag = 1 rows.
WITH pos AS (
  SELECT store_id, sku_id,
         date_trunc('week', sold_at AT TIME ZONE store_tz)::date AS week_start,
         SUM(units) AS units_sold, AVG(price) AS unit_price
  FROM pos_transactions GROUP BY 1,2,3
), inv AS (
  SELECT store_id, sku_id,
         date_trunc('week', snapshot_at AT TIME ZONE store_tz)::date AS week_start,
         AVG(on_hand) AS on_hand, MAX(on_order) AS on_order
  FROM inventory_snapshots GROUP BY 1,2,3
)
SELECT p.store_id, p.sku_id, s.category, p.week_start, p.units_sold,
       COALESCE(i.on_hand,0) AS on_hand, COALESCE(i.on_order,0) AS on_order,
       v.lead_time_weeks, s.unit_cost, p.unit_price, s.base_price,
       CASE WHEN p.unit_price < s.base_price*0.92 THEN 1 ELSE 0 END AS promo_flag,
       CASE WHEN COALESCE(i.on_hand,0)=0 AND p.units_sold=0 THEN 1 ELSE 0 END AS stockout_flag,
       CASE WHEN COALESCE(i.on_hand,0)=0 THEN 1 ELSE 0 END AS censored_flag
FROM pos p
JOIN sku_master s USING (sku_id)
JOIN vendor_lead_times v USING (sku_id)
LEFT JOIN inv i USING (store_id, sku_id, week_start);
