"""Rolling-origin backtest (6 x 8-week windows) + ablation."""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb
from .features import FEATURE_SETS

def wmape(y,p): return float(np.abs(y-p).sum()/max(np.abs(y).sum(),1))
def bias(y,p): return float((p-y).sum()/max(np.abs(y).sum(),1))
def pinball(y,p,q): return float(np.mean(np.maximum(q*(y-p),(q-1)*(y-p))))

def _fit_predict(train, test, feats, alpha):
    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=250,
        learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.9,
        colsample_bytree=0.9, random_state=42, verbose=-1)
    # mask censored stockout rows so model does not learn false zero demand
    tr = train[(train.censored_flag==0) & train[feats].notna().all(axis=1)]
    m.fit(tr[feats], tr.units_sold)
    return np.maximum(m.predict(test[feats].fillna(0)), 0)

def run_backtest(df: pd.DataFrame, windows=6, horizon=8):
    weeks = sorted(df.week_start.unique())
    origins = weeks[-horizon*windows::horizon]  # 6 origins, each tests next 8w
    preds=[]
    for origin in origins:
        train = df[df.week_start < origin]
        test = df[(df.week_start>=origin)].copy()
        test = test[test.week_start < origin + pd.Timedelta(weeks=horizon)]
        test["horizon"]=((test.week_start-origin).dt.days//7+1)
        test["origin"]=origin
        test["pred_seasonal_naive"]=test.lag_52w.fillna(test.lag_8w).fillna(0)
        for name, feats in FEATURE_SETS.items():
            test[f"pred_{name}"]=_fit_predict(train,test,feats,0.5)
            test[f"pred80_{name}"]=_fit_predict(train,test,feats,0.8)
        preds.append(test)
    p = pd.concat(preds, ignore_index=True)
    models = ["seasonal_naive"]+list(FEATURE_SETS)
    rows=[]
    for m in models:
        col=f"pred_{m}"; y=p.units_sold.values; pr=p[col].values
        r=dict(model=m, wMAPE=wmape(y,pr), bias=bias(y,pr), pinball50=pinball(y,pr,0.5))
        if m!="seasonal_naive":
            p80=p[f"pred80_{m}"].values
            r.update(pinball80=pinball(y,p80,0.8), coverage80=float(np.mean(y<=p80)))
        rows.append(r)
    summary=pd.DataFrame(rows)
    # breakdowns for full model
    p["revenue"]=p.units_sold*p.unit_price
    top = p.groupby("sku_id").revenue.sum().nlargest(max(1,int(p.sku_id.nunique()*0.2))).index
    p["segment_top20"]=np.where(p.sku_id.isin(top),"top20_revenue","other")
    stats=p.groupby(["store_id","sku_id"]).units_sold.agg(["mean",lambda x:(x==0).mean()])
    p["cold_start"]=(p.week_index-p.launch_week<26)
    breakdown=[]
    full="pred_lgbm_weather_macro"
    for label, sub in [("horizon_1",p[p.horizon==1]),("horizon_8",p[p.horizon==8]),
                       ("top20_revenue",p[p.segment_top20=="top20_revenue"]),
                       ("promo_weeks",p[p.promo_flag==1]),("cold_start",p[p.cold_start]),
                       ("intermittent",p[p.groupby(['store_id','sku_id']).units_sold.transform('mean')<5])]:
        if len(sub): breakdown.append(dict(segment=label,n=len(sub),
            wMAPE=wmape(sub.units_sold.values,sub[full].values),
            bias=bias(sub.units_sold.values,sub[full].values),
            coverage80=float(np.mean(sub.units_sold<=sub.pred80_lgbm_weather_macro))))
    return summary, pd.DataFrame(breakdown), p

def ablation_report(summary: pd.DataFrame) -> str:
    lines=["Ablation (out-of-sample wMAPE, lower is better):"]
    prev=None
    for _,r in summary.iterrows():
        delta = "" if prev is None else f"  ({'improves' if r.wMAPE<prev else 'does NOT improve'} vs previous, {prev-r.wMAPE:+.4f})"
        lines.append(f"  {r.model:24s} wMAPE={r.wMAPE:.4f} bias={r.bias:+.4f}{delta}")
        prev=r.wMAPE
    return "\n".join(lines)
