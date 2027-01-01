"""Leakage-safe features.

Forecast origin t, horizon 1..8: lags/rolling use data at <= t (lag >=8 relative
to target week), calendar is deterministic, promos are scheduled, weather uses
forecast proxies (never actuals), macro is lagged >=4 weeks.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

BASE = ["store_code","sku_code","category_code","weekofyear","month","sin52","cos52",
        "holiday_flag","pre_event_ramp","event_day","post_event_dip","pay_cycle","is_december",
        "lag_8w","lag_52w","sku_age_weeks","lag8_missing","roll_mean_8_8","roll_std_8_8","roll_mean_8_26","units_lag8_x_season"]
PROMO = ["promo_flag","price_pct_change_vs_base","category_promo_count","promo_x_holiday"]
WEATHER_MACRO = ["temp_forecast","precip_forecast","temp_vs_30d_normal","temp_x_cold_cat",
                 "temp_x_warm_cat","precip_x_cold_cat","weather_demand_index","macro_lag4","macro_lag8","macro_change_4w"]
FEATURE_SETS = {"lgbm_calendar": BASE, "lgbm_promo": BASE+PROMO,
                "lgbm_weather_macro": BASE+PROMO+WEATHER_MACRO}

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["store_id","sku_id","week_start"]).reset_index(drop=True)
    df["week_start"] = pd.to_datetime(df["week_start"])
    for col, name in [("store_id","store_code"),("sku_id","sku_code"),("category","category_code")]:
        df[name] = pd.factorize(df[col])[0]
    woy = df.week_start.dt.isocalendar().week.astype(int)
    df["weekofyear"]=woy; df["month"]=df.week_start.dt.month
    df["sin52"]=np.sin(2*np.pi*woy/52); df["cos52"]=np.cos(2*np.pi*woy/52)
    df["is_december"]=(df.month==12).astype(int)
    # event windows from holiday flag within each series calendar (deterministic)
    hol = df.drop_duplicates("week_start").set_index("week_start")["holiday_flag"].sort_index()
    pre = hol.shift(-1).fillna(0); post = hol.shift(1).fillna(0)
    df["pre_event_ramp"]=df.week_start.map(pre).fillna(0)
    df["event_day"]=df.holiday_flag
    df["post_event_dip"]=df.week_start.map(post).fillna(0)
    df["pay_cycle"]=((df.week_start.dt.day<=7)|(df.week_start.dt.day>=22)).astype(int)
    # promo / pricing (scheduled, known at origin)
    df["price_pct_change_vs_base"]=df.unit_price/df.base_price-1
    cnt = df.groupby(["store_id","category","week_start"])["promo_flag"].transform("sum")
    df["category_promo_count"]=cnt-df.promo_flag
    df["promo_x_holiday"]=df.promo_flag*df.holiday_flag
    # weather forecast proxies + anomaly vs trailing 30d (~4w) normal of forecasts
    wk = df.drop_duplicates("week_start").set_index("week_start").sort_index()
    normal = wk["temp_forecast"].rolling(4, min_periods=1).mean()
    df["temp_vs_30d_normal"]=df.temp_forecast-df.week_start.map(normal)
    cold = df.category.isin(["beer","rtd","cider"]).astype(int)
    df["temp_x_cold_cat"]=df.temp_vs_30d_normal*cold
    df["temp_x_warm_cat"]=df.temp_vs_30d_normal*(1-cold)
    df["precip_x_cold_cat"]=df.precip_forecast*cold
    df["weather_demand_index"]=df.temp_vs_30d_normal*(cold*1.0+(1-cold)*-0.5)-0.3*df.precip_forecast
    # lagged macro (weekly series mapped by date, lagged 4/8 weeks)
    macro = wk["macro_index"]
    for lag in (4,8):
        df[f"macro_lag{lag}"]=df.week_start.map(macro.shift(lag))
    df["macro_change_4w"]=df.macro_lag4-df.macro_lag8
    # leakage-safe demand lags/rolling: shift >=8 weeks (max horizon)
    g = df.groupby(["store_id","sku_id"])["units_sold"]
    df["lag_8w"]=g.shift(8); df["lag_52w"]=g.shift(52)
    shifted = g.shift(8)
    df["roll_mean_8_8"]=shifted.groupby([df.store_id,df.sku_id]).transform(lambda x: x.rolling(8,min_periods=1).mean())
    df["roll_std_8_8"]=shifted.groupby([df.store_id,df.sku_id]).transform(lambda x: x.rolling(8,min_periods=1).std()).fillna(0)
    df["roll_mean_8_26"]=shifted.groupby([df.store_id,df.sku_id]).transform(lambda x: x.rolling(26,min_periods=1).mean())
    df["units_lag8_x_season"]=df.lag_8w*df.sin52
    df["sku_age_weeks"]=df.week_index-df.launch_week
    df["lag8_missing"]=df.lag_8w.isna().astype(int)
    return df
