"""Synthetic 3-year weekly store x SKU data for liquor/specialty retail."""
from __future__ import annotations
import numpy as np
import pandas as pd

CATEGORIES = ["beer", "wine", "spirits", "rtd", "cider"]
HOLIDAYS = {(1,1),(2,14),(5,24),(7,1),(9,30),(10,31),(12,24),(12,25),(12,31)}

def generate(n_stores=4, n_skus=40, weeks=156, seed=42, start="2023-01-02"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=weeks, freq="W-MON")
    stores = [f"S{i+1:02d}" for i in range(n_stores)]
    store_factor = {s: rng.uniform(0.7, 1.5) for s in stores}
    skus = []
    for i in range(n_skus):
        cat = CATEGORIES[i % len(CATEGORIES)]
        skus.append(dict(sku_id=f"SKU{i+1:03d}", category=cat,
            base=float(rng.lognormal(2.6, 0.7)), base_price=float(rng.uniform(8, 65)),
            launch_week=int(rng.choice([0,0,0,0,110,125])), lead=int(rng.integers(1,4)),
            case_pack=int(rng.choice([6,12,24]))))
    # weekly external series (actuals + noisy forecast proxies known in advance)
    t = np.arange(weeks); doy = dates.day_of_year.values
    temp = 8 + 16*np.sin(2*np.pi*(doy-105)/365) + rng.normal(0,3,weeks)
    precip = np.maximum(0, rng.gamma(1.2, 4, weeks))
    macro = 100 + 0.04*t + 3*np.sin(2*np.pi*t/52) + rng.normal(0,1,weeks).cumsum()*0.15
    holiday = np.array([1.0 if (d.month,d.day) in HOLIDAYS or d.month==12 and d.day>=18 else 0.0 for d in dates])
    rows=[]
    for s in stores:
        for k in skus:
            on_hand = rng.uniform(20,80)
            for w, d in enumerate(dates):
                if w < k["launch_week"]: continue
                promo = int(rng.random() < 0.14)
                price = k["base_price"] * (rng.uniform(0.78,0.9) if promo else rng.uniform(0.97,1.04))
                seas = {"beer":1+0.35*np.sin(2*np.pi*(doy[w]-105)/365),
                        "rtd":1+0.45*np.sin(2*np.pi*(doy[w]-105)/365),
                        "cider":1+0.25*np.sin(2*np.pi*(doy[w]-120)/365),
                        "wine":1+0.2*np.cos(2*np.pi*(doy[w]-350)/365),
                        "spirits":1+0.15*np.cos(2*np.pi*(doy[w]-350)/365)}[k["category"]]
                weather_eff = 1 + (0.025*(temp[w]-8) if k["category"] in ("beer","rtd","cider") else -0.012*(temp[w]-8)) - 0.004*precip[w]
                lam = k["base"]*store_factor[s]*seas*weather_eff*(1+0.55*holiday[w])*(1+0.65*promo)*(price/k["base_price"])**-1.4*(macro[w]/100)**2
                true_demand = rng.poisson(max(lam,0.05))
                # inventory / censoring: occasional low stock truncates observed sales
                if rng.random() < 0.04: on_hand = rng.uniform(0, max(true_demand*0.4,1))
                sold = int(min(true_demand, np.floor(on_hand)))
                on_hand_after = max(on_hand - sold, 0)
                on_order = float(rng.choice([0,0,12,24,48]))
                stockout = int(sold < true_demand)  # demand censored by available stock
                rows.append(dict(store_id=s, sku_id=k["sku_id"], category=k["category"], week_start=d,
                    units_sold=sold, true_demand=int(true_demand), on_hand=float(on_hand_after), on_order=on_order,
                    lead_time_weeks=k["lead"], unit_cost=round(k["base_price"]*0.62,2), unit_price=round(price,2),
                    base_price=round(k["base_price"],2), promo_flag=promo, case_pack=k["case_pack"],
                    launch_week=k["launch_week"], week_index=w,
                    temp_max=float(temp[w]), precip=float(precip[w]),
                    temp_forecast=float(temp[w]+rng.normal(0,1.5)), precip_forecast=float(max(0,precip[w]+rng.normal(0,2))),
                    macro_index=float(macro[w]), holiday_flag=float(holiday[w]), stockout_flag=stockout,
                    censored_flag=int(stockout or (sold==0 and on_hand_after==0))))
                # replenish toward cover
                on_hand = on_hand_after + (rng.uniform(25,90) if on_hand_after < lam*1.2 else rng.uniform(0,20))
    df = pd.DataFrame(rows).sort_values(["store_id","sku_id","week_start"]).reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = generate(); df.to_csv("data/weekly.csv", index=False); print(df.shape, df.stockout_flag.mean())
