"""Train global LightGBM quantile models P50/P80/P90, forecast next 8 weeks."""
from __future__ import annotations
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from .features import FEATURE_SETS, add_features

FEATS = FEATURE_SETS["lgbm_weather_macro"]

def train_quantiles(df, alphas=(0.5,0.8,0.9)):
    tr = df[(df.censored_flag==0) & df[FEATS].notna().all(axis=1)]
    models={}
    for a in alphas:
        m=lgb.LGBMRegressor(objective="quantile",alpha=a,n_estimators=350,learning_rate=0.05,
            num_leaves=31,min_child_samples=20,subsample=0.9,colsample_bytree=0.9,
            random_state=42,verbose=-1)
        m.fit(tr[FEATS],tr.units_sold); models[a]=m
    return models

def make_future(df, horizon=8):
    """Future frame: no promo assumed, price=base, weather = same week last year
    forecast proxy, macro carried forward (lagged in features)."""
    last = df.sort_values("week_start").groupby(["store_id","sku_id"]).tail(1)
    max_week = df.week_start.max(); rng=np.random.default_rng(7); rows=[]
    for h in range(1,horizon+1):
        f=last.copy(); f["week_start"]=max_week+pd.Timedelta(weeks=h)
        f["week_index"]=f.week_index+h; f["units_sold"]=np.nan; f["true_demand"]=np.nan
        f["promo_flag"]=0; f["unit_price"]=f.base_price; f["holiday_flag"]=0
        f.loc[f.week_start.dt.month==12,"holiday_flag"]=1
        ly = df[df.week_start==max_week+pd.Timedelta(weeks=h-52)]
        wmap = ly.drop_duplicates("week_start").set_index("week_start")
        if len(wmap):
            f["temp_forecast"]=float(wmap.temp_forecast.iloc[0])+rng.normal(0,1)
            f["precip_forecast"]=float(wmap.precip_forecast.iloc[0])
        rows.append(f)
    future=pd.concat(rows,ignore_index=True)
    combined=add_features(pd.concat([df,future],ignore_index=True))
    return combined[combined.week_start>max_week].copy()

def forecast(df, horizon=8, model_version="lgbm-q-v1"):
    models=train_quantiles(df); fut=make_future(df,horizon)
    fut["horizon"]=((fut.week_start-df.week_start.max()).dt.days//7)
    q=np.column_stack([np.maximum(models[a].predict(fut[FEATS].fillna(0)),0) for a in (0.5,0.8,0.9)])
    q=np.sort(q,axis=1)  # enforce monotonic quantiles
    out=pd.DataFrame(dict(model_version=model_version,
        run_ts=datetime.now(timezone.utc).isoformat(), store_id=fut.store_id.values,
        sku_id=fut.sku_id.values, target_week=fut.week_start.values, horizon=fut.horizon.values,
        p50=q[:,0],p80=q[:,1],p90=q[:,2]))
    return out.sort_values(["store_id","sku_id","horizon"]).reset_index(drop=True)
