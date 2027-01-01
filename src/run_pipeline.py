"""End-to-end: data -> features -> backtest/ablation -> forecast -> PO."""
import json, os
import pandas as pd
from .data_gen import generate
from .features import add_features
from .backtest import run_backtest, ablation_report
from .train_lgb import forecast
from .policy_po import purchase_orders

def main():
    os.makedirs("data",exist_ok=True); os.makedirs("outputs",exist_ok=True)
    raw=generate(); raw.to_csv("data/weekly.csv",index=False)
    df=add_features(raw)
    summary,breakdown,_=run_backtest(df)
    summary.to_csv("outputs/backtest_summary.csv",index=False)
    breakdown.to_csv("outputs/backtest_breakdown.csv",index=False)
    print(ablation_report(summary)); print("\nBreakdown (full model):\n",breakdown.to_string(index=False))
    fc=forecast(df); fc.to_csv("outputs/forecasts.csv",index=False)
    po=purchase_orders(fc,df); po.to_csv("outputs/purchase_orders.csv",index=False)
    result=dict(rows=int(len(raw)),stockout_rate=float(raw.stockout_flag.mean()),
        summary=summary.round(4).to_dict("records"),
        forecast_rows=int(len(fc)),po_lines=int((po.order_qty>0).sum()),
        po_total_cost=float(po.order_cost.sum()),cash_tied=float(po.cash_tied_on_hand.sum()))
    json.dump(result,open("outputs/summary.json","w"),indent=2,default=str)
    print(f"\nForecast rows={len(fc)}  PO lines={result['po_lines']}  PO cost=${result['po_total_cost']:,.0f}  cash tied=${result['cash_tied']:,.0f}")
    return result
if __name__=="__main__": main()
