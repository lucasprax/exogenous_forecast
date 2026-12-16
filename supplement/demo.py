"""Seeded synthetic school counts, lag construction, model fitting, scoring and paired interval."""
import numpy as np
import pandas as pd
from availability_models import fit_one, GAP
from evaluate_gaps import score
from summarize import interval
from panel import KEYS

def toy():
    rng=np.random.default_rng(43)
    rows=[]
    for school in range(80):
        size=rng.integers(15,95)
        obs=[]; level=0.
        for year in range(2018,2026):
            # No change to the observed history if a count is unavailable.
            if year not in (2018,2025) and rng.random()<.16:continue
            target=0 if rng.random()<.2 else rng.poisson(size)
            if obs:
                years,values=zip(*obs[-5:])
                gap=year-years[-1]
                rows.append(dict(zip(KEYS,[school,14,year]),stage='14',target=target,
                    ses_065=level,last_target=values[-1],target_mean_5=np.mean(values),
                    target_lag_2=values[-2] if len(values)>1 else np.nan,
                    target_lag_3=values[-3] if len(values)>2 else np.nan,
                    target_trend_5=np.polyfit(years,values,1)[0] if len(values)>1 else 0,
                    gap=gap,recent=int(gap==1),previous_zero=int(gap==1 and values[-1]==0)))
            level=.65*target+.35*level if obs else target
            obs.append((year,target))
    return pd.DataFrame(rows)

if __name__=='__main__':
    d=toy()
    tr=d[d.prediction_year<2025]
    te=d[d.prediction_year==2025].copy()
    assert te.previous_zero.sum()>0 and (te.gap>1).any()
    te['zero']=te.last_target.where(te.recent==1,0.)
    te['history']=fit_one(tr,te,'history',GAP)
    print('Synthetic example only. Training rows',len(tr))
    print(pd.DataFrame([score(te,m) for m in ['last_target','zero','history']]).round(3).to_string(index=False))
    print('Paired school bootstrap',interval(te,'zero','history'))
