"""Additional experiments. No 2025 outcomes enter model training or blend selection."""
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from lightgbm import LGBMClassifier
from panel import KEYS, COMPACT, HISTORY, EXT, COHORT, HERE
from refit import boosting

GAP=['gap','recent','previous_zero']

def support_vector(tr,te):
    imp=PoissonRegressor(alpha=0,max_iter=1000)
    obs=tr.previous_cohort.notna()
    imp.fit(np.log1p(tr.loc[obs,['ses_065']]),tr.loc[obs,'previous_cohort'])
    def numeric(rows):
        c=rows.previous_cohort.to_numpy()
        return np.log1p(np.column_stack((rows.ses_065,np.where(np.isfinite(c),c,imp.predict(np.log1p(rows[['ses_065']]))))))
    scl=StandardScaler().fit(numeric(tr))
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(tr[['stage']])
    def matrix(rows):return np.column_stack([scl.transform(numeric(rows)),enc.transform(rows[['stage']])])
    model=SVR(C=5,gamma=.3,epsilon=.05,cache_size=1024)
    model.fit(matrix(tr),np.log1p(tr.target))
    return np.maximum(np.expm1(model.predict(matrix(te))),0)

def fit_one(tr,te,mode,availability):
    assert tr.prediction_year.max()<te.prediction_year.min()
    fields=[f for f in COMPACT if f!='archived_prediction']
    if mode=='history':fields=HISTORY
    if mode in ('cohort','no_share','no_adult'):fields=[f for f in fields if f not in EXT]
    if mode=='no_share':fields.remove('engineered_cohort_share_of_school')
    fields=[(('fixed_' if mode=='fixed' else 'dated_')+f if f in EXT else f) for f in fields]
    columns=fields+availability+['stage']
    X,Z=[a[columns].copy() for a in (tr,te)]
    levels=sorted(tr.stage.astype(str).unique())
    for a in [X,Z]:
        a['stage']=pd.Categorical(a.stage.astype(str).where(a.stage.astype(str).isin(levels)),categories=levels)
        if mode=='no_adult': a.loc[a.stage.isin(['69','70','71']),COHORT]=np.nan
    if mode=='two_part':
        pos=tr.target>0
        clf=LGBMClassifier(n_estimators=150,learning_rate=.025,num_leaves=15,min_child_samples=35,
                           reg_lambda=10,random_state=10,n_jobs=4,verbosity=-1)
        clf.fit(X,pos.astype(int))
        quantity=boosting().set_params(objective='regression')
        quantity.fit(X.loc[pos],tr.target.loc[pos])
        return clf.predict_proba(Z)[:,1]*np.maximum(quantity.predict(Z),0)
    offset=0 if mode=='direct' else tr.ses_065
    learner=boosting()
    learner.fit(X,tr.target-offset)
    return np.maximum(learner.predict(Z)+(0 if mode=='direct' else te.ses_065),0)

def run(h,r):
    pieces=[]; weights=[]
    for label,data in [('supplied',h),('reconciled',r)]:
        for year in ([2025] if label=='supplied' else [2024,2025]):
            tr=data[data.prediction_year<year]
            te=data[data.prediction_year==year].copy()
            te['design']=label
            av=GAP[:2] if label=='supplied' else GAP
            print(label,year,'training rows',len(tr),'gaps',sum(tr.gap>1),'zeros',sum(tr.target==0))
            for mode in ['history','cohort','no_share','no_adult','fixed','dated','direct']:
                te[mode]=fit_one(tr,te,mode,av)
            te['no_indicators']=fit_one(tr,te,'dated',[])
            if label=='reconciled':
                short=tr[tr.prediction_year>=2023]
                for mode in ['history','cohort','fixed','dated','direct','two_part']:
                    te['short_'+mode]=fit_one(short,te,mode,av)
                te['matched_svr']=support_vector(short,te)
                grid=np.linspace(0,1,21)
                for w in grid:
                    forecast=(1-w)*te.short_dated+w*te.matched_svr
                    weights.append(dict(year=year,w=w,n=len(te),train_rows=len(short),mae=abs(te.target-forecast).mean()))
                if year==2024: chosen=min(weights,key=lambda x:x['mae'])['w']
                te['matched_blend']=(1-chosen)*te.short_dated+chosen*te.matched_svr
                print('weight selected in 2024',chosen)
            pieces.append(te)
    pd.DataFrame(weights).to_csv(HERE/'matched_weights.csv',index=False)
    return pd.concat(pieces,ignore_index=True)

if __name__=='__main__':
    run(pd.read_csv(sys.argv[1]),pd.read_csv(sys.argv[2])).to_csv(sys.argv[3],index=False)
