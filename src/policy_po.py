"""Forecast -> purchase orders: reorder point, safety stock, cash tied up.

Policy: weekly review, service target via P80 demand over (lead+review).
safety_stock = (P80-P50 weekly) * sqrt(lead+review)
order_up_to  = P80 weekly*(lead+review) + safety_stock
order_qty    = max(0, order_up_to - on_hand - on_order), rounded up to case pack.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def purchase_orders(forecasts: pd.DataFrame, df: pd.DataFrame, review_weeks=1) -> pd.DataFrame:
    latest=df.sort_values("week_start").groupby(["store_id","sku_id"]).tail(1)[
        ["store_id","sku_id","category","on_hand","on_order","lead_time_weeks","unit_cost","case_pack"]]
    wk=forecasts.groupby(["store_id","sku_id"]).agg(p50_wk=("p50","mean"),p80_wk=("p80","mean"),p90_wk=("p90","mean")).reset_index()
    po=latest.merge(wk,on=["store_id","sku_id"])
    cover=po.lead_time_weeks+review_weeks
    po["safety_stock"]=(po.p80_wk-po.p50_wk)*np.sqrt(cover)
    po["reorder_point"]=po.p80_wk*po.lead_time_weeks+po.safety_stock
    po["order_up_to"]=po.p80_wk*cover+po.safety_stock
    raw=np.maximum(po.order_up_to-po.on_hand-po.on_order,0)
    po["order_qty"]=np.ceil(raw/po.case_pack)*po.case_pack
    po["order_cost"]=po.order_qty*po.unit_cost
    po["cash_tied_on_hand"]=po.on_hand*po.unit_cost
    po["stockout_risk"]=np.where(po.on_hand<po.p50_wk*po.lead_time_weeks,"high",
                          np.where(po.on_hand<po.reorder_point,"medium","low"))
    po["weeks_of_cover"]=po.on_hand/np.maximum(po.p50_wk,0.1)
    return po.sort_values("order_cost",ascending=False).reset_index(drop=True)
