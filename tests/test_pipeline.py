import numpy as np, pandas as pd
from src.data_gen import generate
from src.features import add_features, FEATURE_SETS
from src.backtest import wmape, pinball
from src.train_lgb import forecast
from src.policy_po import purchase_orders

def small():
    return add_features(generate(n_stores=2,n_skus=10,weeks=130))

def test_censoring_flagged():
    df=generate(n_stores=2,n_skus=10,weeks=60)
    assert df.stockout_flag.mean()>0
    assert ((df.censored_flag==1)>=(df.stockout_flag==1)).all()

def test_lags_leakage_safe():
    df=small().sort_values(["store_id","sku_id","week_start"])
    g=df.groupby(["store_id","sku_id"])
    assert np.allclose(df.lag_8w.dropna(), g.units_sold.shift(8).dropna())
    assert "temp_max" not in sum(FEATURE_SETS.values(),[])  # no actual weather

def test_metrics():
    assert wmape(np.array([10.,10]),np.array([10.,10]))==0
    assert pinball(np.array([10.]),np.array([10.]),0.8)==0

def test_forecast_monotonic_and_po():
    df=small(); fc=forecast(df)
    assert len(fc)==2*10*8 and (fc.p50<=fc.p80).all() and (fc.p80<=fc.p90).all()
    po=purchase_orders(fc,df)
    assert (po.order_qty>=0).all() and (po.order_qty%po.case_pack==0).all()
